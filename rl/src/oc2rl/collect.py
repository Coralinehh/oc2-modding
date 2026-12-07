"""同时驱动多个游戏、录下策略的操作（scripts/record_policy.py），见 doc/rl_recording.zh-CN.md 第 6 节。

录制本身在每个游戏的环境里做（make_env 的 record_dir → recording.RecordEpisodes），这里只负责
出动作、数局数、打印进度。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import inspect
from typing import Any, Protocol

import gymnasium as gym
import numpy as np

from .env import _last_step_info


class StepPolicy(Protocol):
    """collect() 支持的策略接口：可不接参数（随机策略）或接收单环境观测 dict。"""

    def reset(self) -> None: ...
    def __call__(self, *args: Any, **kwargs: Any) -> np.ndarray: ...


def _policy_takes_obs(policy: Any) -> bool:
    try:
        sig = inspect.signature(policy)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return True
    return False


class StickyRandomPolicy:
    """每位厨师各自随机，选中的动作平均保持 hold 步再换。

    每步都重新均匀采样的话，方向每 0.1 秒换一次，厨师基本在原地抖动，走不到厨房的另一头；
    J、K 每步都有一半概率换状态，也就没有“按住 K 瞄准、松开投掷”这类要按住几步的操作。
    保持几步再换，覆盖的状态多得多，而且仍然是和状态无关的随机动作。
    """

    def __init__(self, n_chefs: int, hold: float, rng: np.random.Generator):
        self.n_chefs = n_chefs
        self.p_change = 1.0 / max(hold, 1.0)
        self.rng = rng
        self.actions = np.zeros((n_chefs, 4), dtype=np.int64)

    def reset(self) -> None:
        self.actions[:] = 0

    def __call__(self, obs: dict[str, np.ndarray] | None = None) -> np.ndarray:
        del obs
        for k in range(self.n_chefs):
            if self.rng.random() < self.p_change:
                self.actions[k] = [self.rng.integers(9), *self.rng.integers(2, size=3)]
        return self.actions.reshape(-1).copy()


@dataclass
class EpisodeSummary:
    env: int
    steps: int
    score: float
    end: str  # done / truncated


def collect(
    envs: gym.vector.VectorEnv,
    policies: Sequence[StepPolicy],
    episodes: int,
    seed: int | None = None,
    on_episode: Callable[[EpisodeSummary, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[EpisodeSummary]:
    """一直跑到完整地打完 episodes 局（回合结束或截断，所有游戏加起来）为止；episodes <= 0 表示
    不限局数，跑到 should_stop() 为真（每走完一步检查一次）。

    envs 要用 make_vector_env(..., record_dir=...) 建，录制在各个环境里进行。加载中、掉线时的占位步
    不算步数；掉线中断的那一局（录像里 end 为 error）不算完整的一局。到数以后，其他游戏上
    正在进行的局在 envs.close() 时以 stopped 结束，也会留下录像。
    """
    n = envs.num_envs
    if len(policies) != n:
        raise ValueError(f"need one policy per env ({n}), got {len(policies)}")
    takes_obs = [_policy_takes_obs(p) for p in policies]
    obs, _ = envs.reset(seed=seed)
    steps = np.zeros(n, dtype=np.int64)
    score = np.zeros(n, dtype=np.float64)
    done: list[EpisodeSummary] = []

    while episodes <= 0 or len(done) < episodes:
        if should_stop is not None and should_stop():
            break
        act_rows = []
        for i, policy in enumerate(policies):
            if takes_obs[i] and isinstance(obs, dict):
                obs_i = {k: v[i] for k, v in obs.items()}
                act_rows.append(policy(obs_i))
            else:
                act_rows.append(policy())
        actions = np.stack(act_rows)
        obs, reward, terminated, truncated, info = envs.step(actions)
        ended = terminated | truncated
        placeholder = _last_step_info(info, ended, "placeholder") > 0
        steps[~placeholder] += 1
        score[~placeholder] += reward[~placeholder]
        for i in np.flatnonzero(ended):
            if not placeholder[i]:
                summary = EpisodeSummary(int(i), int(steps[i]), float(score[i]),
                                         "done" if terminated[i] else "truncated")
                done.append(summary)
                if on_episode is not None:
                    on_episode(summary, len(done))
            steps[i], score[i] = 0, 0.0
            policies[i].reset()
    return done
