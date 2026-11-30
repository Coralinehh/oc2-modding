"""Gymnasium 环境：通过 RLBridge 按步驱动游戏。

- 观测：编码器的输出（文档 13.1 节），一个 Dict，每项对应 Observation 的一个数组
- 动作：MultiDiscrete([9, 2, 2, 2] × 厨师数)，每位厨师一组（方向、J、K、L），文档第 8 节
- 奖励：这一步的分数增量（文档 12.5 节）
- 回合结束：游戏回合结束（生存模式时间耗尽）时 terminated = True
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .bridge import DEFAULT_HOST, DEFAULT_PORT, RAPIDS_2_1, SUSHI_1_2, SUSHI_1_3, GameBridge
from .encoder import (
    CHEF_CODE_COLS,
    CHEF_DIM,
    GLOBAL_DIM,
    ITEM_CODE_COLS,
    ITEM_DIM,
    MAX_CHEFS,
    MAX_LOOSE,
    MAX_ORDERS,
    MAX_STATIONS,
    ORDER_CODE_COLS,
    ORDER_DIM,
    STATION_CODE_COLS,
    STATION_DIM,
    Observation,
    encode,
)

TARGET_LEVELS = (SUSHI_1_2, SUSHI_1_3, RAPIDS_2_1)
CODE_LIMIT = 64  # 编码字段取值上限（不含）。编码表只追加，留足余量
NUM_DIRECTIONS = 9


def _part_space(rows: int, dim: int, code_cols: tuple[int, ...]) -> dict[str, spaces.Box]:
    n_codes = len(code_cols)
    return {
        "codes": spaces.Box(0, CODE_LIMIT - 1, (rows, n_codes), np.int64),
        "nums": spaces.Box(-np.inf, np.inf, (rows, dim - n_codes), np.float32),
        "mask": spaces.Box(0.0, 1.0, (rows,), np.float32),
    }


def observation_space() -> spaces.Dict:
    """和 Observation 的字段一一对应（去掉 warnings）。"""
    parts = {
        "order": _part_space(MAX_ORDERS, ORDER_DIM, ORDER_CODE_COLS),
        "chef": _part_space(MAX_CHEFS, CHEF_DIM, CHEF_CODE_COLS),
        "station": _part_space(MAX_STATIONS, STATION_DIM, STATION_CODE_COLS),
        "loose": _part_space(MAX_LOOSE, ITEM_DIM, ITEM_CODE_COLS),
    }
    entries: dict[str, spaces.Space] = {"global_nums": spaces.Box(-np.inf, np.inf, (GLOBAL_DIM,), np.float32)}
    for name, part in parts.items():
        for key, space in part.items():
            entries[f"{name}_{key}"] = space
    return spaces.Dict(entries)


_OBS_FIELDS = tuple(f.name for f in dataclasses.fields(Observation) if f.name != "warnings")


def to_dict(obs: Observation) -> dict[str, np.ndarray]:
    return {name: getattr(obs, name) for name in _OBS_FIELDS}


class OC2Env(gym.Env):
    """连接一个正在运行的游戏（已装好 mod，本地双人，已在地图上选好生存模式）。

    reset(options={"level": 3}) 指定关卡；不指定时从 levels 里随机选。
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        levels: Sequence[int] = TARGET_LEVELS,
        n_chefs: int = 2,
        frames_per_step: int = 6,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
    ):
        if not 1 <= n_chefs <= MAX_CHEFS:
            raise ValueError(f"n_chefs must be 1..{MAX_CHEFS}")
        self.levels = tuple(levels)
        self.n_chefs = n_chefs
        self.frames_per_step = frames_per_step
        self.host, self.port = host, port

        self.observation_space = observation_space()
        self.action_space = spaces.MultiDiscrete([NUM_DIRECTIONS, 2, 2, 2] * n_chefs)

        self._bridge: GameBridge | None = None
        self._score = 0
        self._last_obs: dict[str, np.ndarray] | None = None

    # ---------- Gymnasium 接口 ----------

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        level = (options or {}).get("level")
        if level is None:
            level = int(self.np_random.choice(self.levels))

        reply = self._connect().reset(level)
        if reply.get("chefs", 0) < self.n_chefs:
            raise RuntimeError(f"game has {reply.get('chefs')} chefs wired, env expects {self.n_chefs}")
        snapshot = reply["snapshot"]
        self._score = _total_score(snapshot)
        obs, info = self._observe(reply)
        info["level"] = level
        return obs, info

    def step(self, action):
        acts = np.asarray(action, dtype=np.int64).reshape(self.n_chefs, 4)
        reply = self._connect().step(acts.tolist(), self.frames_per_step)

        if reply.get("snapshot") is None:
            # 已经离开厨房（不该发生）：回合按结束处理
            assert self._last_obs is not None
            return self._last_obs, 0.0, True, False, {"warnings": ["no snapshot: not in a kitchen"]}

        score = _total_score(reply["snapshot"])
        reward = float(score - self._score)
        self._score = score
        obs, info = self._observe(reply)
        return obs, reward, bool(reply["done"]), False, info

    def close(self):
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None

    # ---------- 内部 ----------

    def _connect(self) -> GameBridge:
        if self._bridge is None:
            self._bridge = GameBridge(self.host, self.port)
        return self._bridge

    def _observe(self, reply: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        encoded = encode(reply["snapshot"])
        self._last_obs = to_dict(encoded)
        info = {
            "score": self._score,
            "step": reply.get("step"),
            "frame": reply.get("frame"),
            "time": reply.get("time"),
            "warnings": encoded.warnings,
        }
        return self._last_obs, info


def _total_score(snapshot: dict[str, Any]) -> int:
    return int((snapshot.get("score") or {}).get("total", 0))
