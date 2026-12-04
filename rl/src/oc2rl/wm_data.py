"""World Model 离线数据集：录像加载、按局划分、跨帧实体对齐与向量化批采样。

核心设计：
- 按整局（episode-level）并按关卡分层划分训练/验证集，杜绝同一局相邻帧跨集泄露。
- 利用 Observation.loose_ids 和 chef_held_ids 做 O(1) 精确跨帧对齐：
  - loose_stay / next_loose_codes / next_loose_nums：留存散放物品原地对齐到第 t 帧槽位
  - spawn_mask / spawn_codes / spawn_nums：第 t 帧厨师手持物品在 t+1 帧变成散放物品时对齐到该厨师
- 帧缓冲压缩存储：把多局的 [T+1, ...] 拼接为连续数组 frames，用 step_to_frame[m] 索引
  O_t = frames[f] 与 O_{t+1} = frames[f+1]，免去 O_t/O_{t+1} 重复存储，并支持直接向量化取 batch。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .encoder import NO_ENTITY_ID
from .env import ONEHOT_ACTION_DIM
from .recording import Episode, episode_arrays, find_episodes, load_episode
from .schema import LOOSE_SCHEMA, MAX_CHEFS, MAX_LOOSE


@dataclass
class EncodedEpisode:
    """单局编码与对齐后的紧凑数组（codes 用 uint8 省内存，取 batch 时转 int64）。"""

    name: str
    level: str
    source: str
    n_steps: int
    obs: dict[str, np.ndarray]          # 每项 [T + 1, ...]
    actions_onehot: np.ndarray          # [T, MAX_CHEFS, 12] float32
    rewards: np.ndarray                 # [T] float32
    terminated: np.ndarray              # [T] float32
    loose_stay: np.ndarray              # [T, 64] float32
    next_loose_codes: np.ndarray        # [T, 64, 8] uint8
    next_loose_nums: np.ndarray         # [T, 64, 20] float32
    spawn_mask: np.ndarray              # [T, 4] float32
    spawn_codes: np.ndarray             # [T, 4, 8] uint8
    spawn_nums: np.ndarray              # [T, 4, 20] float32


def align_loose_and_spawn(
    obs: dict[str, np.ndarray],
    loose_ids: np.ndarray,
    chef_held_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    """根据相邻两帧的 loose_ids 与 chef_held_ids 计算散放物品留存与厨师释放对齐目标。"""
    n_steps = loose_ids.shape[0] - 1
    lc_dim = LOOSE_SCHEMA.n_codes
    ln_dim = LOOSE_SCHEMA.n_nums

    loose_stay = np.zeros((n_steps, MAX_LOOSE), dtype=np.float32)
    next_loose_codes = np.zeros((n_steps, MAX_LOOSE, lc_dim), dtype=np.uint8)
    next_loose_nums = np.zeros((n_steps, MAX_LOOSE, ln_dim), dtype=np.float32)

    spawn_mask = np.zeros((n_steps, MAX_CHEFS), dtype=np.float32)
    spawn_codes = np.zeros((n_steps, MAX_CHEFS, lc_dim), dtype=np.uint8)
    spawn_nums = np.zeros((n_steps, MAX_CHEFS, ln_dim), dtype=np.float32)

    all_lc = obs["loose_codes"]
    all_ln = obs["loose_nums"]

    for t in range(n_steps):
        next_ids = loose_ids[t + 1]
        next_slot: dict[int, int] = {}
        for j, eid in enumerate(next_ids):
            if eid != NO_ENTITY_ID:
                next_slot[int(eid)] = j

        if not next_slot:
            continue

        for i, eid in enumerate(loose_ids[t]):
            if eid != NO_ENTITY_ID:
                j = next_slot.get(int(eid))
                if j is not None:
                    loose_stay[t, i] = 1.0
                    next_loose_codes[t, i] = all_lc[t + 1, j]
                    next_loose_nums[t, i] = all_ln[t + 1, j]

        for k, held_eid in enumerate(chef_held_ids[t]):
            if held_eid != NO_ENTITY_ID:
                j = next_slot.get(int(held_eid))
                if j is not None:
                    spawn_mask[t, k] = 1.0
                    spawn_codes[t, k] = all_lc[t + 1, j]
                    spawn_nums[t, k] = all_ln[t + 1, j]

    return {
        "loose_stay": loose_stay,
        "next_loose_codes": next_loose_codes,
        "next_loose_nums": next_loose_nums,
        "spawn_mask": spawn_mask,
        "spawn_codes": spawn_codes,
        "spawn_nums": spawn_nums,
    }


def encode_episode(ep: Episode) -> EncodedEpisode:
    """把一局原始录像编码并完成跨帧对齐。"""
    arrays = episode_arrays(ep)
    obs = {
        k: (v.astype(np.uint8) if k.endswith("_codes") else v.astype(np.float32))
        for k, v in arrays["obs"].items()
    }
    aligned = align_loose_and_spawn(obs, arrays["loose_ids"], arrays["chef_held_ids"])

    act_oh = arrays["actions_onehot"]  # [T, n_chefs, 12]
    n_chefs = act_oh.shape[1]
    padded_act = np.zeros((ep.n_steps, MAX_CHEFS, ONEHOT_ACTION_DIM), dtype=np.float32)
    padded_act[:, : min(n_chefs, MAX_CHEFS)] = act_oh[:, :MAX_CHEFS]

    lvl_info = ep.meta.get("level") or (ep.snapshots[0].get("level") if ep.snapshots else None) or {}
    level_name = str(lvl_info.get("name") or lvl_info.get("levelConfig") or "unknown")

    return EncodedEpisode(
        name=ep.path.name,
        level=level_name,
        source=ep.source,
        n_steps=ep.n_steps,
        obs=obs,
        actions_onehot=padded_act,
        rewards=arrays["rewards"].astype(np.float32),
        terminated=arrays["terminated"].astype(np.float32),
        **aligned,
    )


def load_encoded_episodes(
    roots: Sequence[Path],
    cache_path: Path | None = None,
    max_episodes: int | None = None,
) -> list[EncodedEpisode]:
    """扫描一个或多个录像目录并编码；提供 cache_path 时自动读写本地缓存。"""
    if cache_path is not None and cache_path.is_file():
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        eps: list[EncodedEpisode] = data["episodes"]
        return eps[:max_episodes] if max_episodes else eps

    paths: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for p in find_episodes(root):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                paths.append(p)
    paths.sort(key=lambda p: p.name)
    if max_episodes is not None:
        paths = paths[:max_episodes]

    episodes: list[EncodedEpisode] = []
    for p in paths:
        ep = load_episode(p)
        if ep.n_steps > 0:
            episodes.append(encode_episode(ep))

    if cache_path is not None and max_episodes is None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"episodes": episodes}, cache_path)
    return episodes


def split_episodes(
    episodes: Sequence[EncodedEpisode],
    val_ratio: float = 0.15,
    seed: int = 0,
) -> tuple[list[EncodedEpisode], list[EncodedEpisode]]:
    """按关卡分层、按整局划分训练/验证集（同局绝不跨集）。"""
    if len(episodes) <= 1 or val_ratio <= 0.0:
        return list(episodes), []

    by_level: dict[str, list[EncodedEpisode]] = defaultdict(list)
    for ep in episodes:
        by_level[ep.level].append(ep)

    rng = np.random.default_rng(seed)
    train: list[EncodedEpisode] = []
    val: list[EncodedEpisode] = []
    for level in sorted(by_level):
        group = list(by_level[level])
        order = rng.permutation(len(group))
        if len(group) == 1:
            train.append(group[0])
            continue
        n_val = max(1, min(len(group) - 1, int(round(len(group) * val_ratio))))
        val.extend(group[i] for i in order[:n_val])
        train.extend(group[i] for i in order[n_val:])

    # 极端情况兜底：所有关卡都只有 1 局
    if not val and len(train) > 1:
        val.append(train.pop())
    return train, val


class WMTransitionStore:
    """扁平向量化转移存储：零拷贝索引 O_t / O_{t+1}，Windows 单进程下批采样极快。"""

    def __init__(self, episodes: Sequence[EncodedEpisode]):
        if not episodes:
            raise ValueError("WMTransitionStore 需要至少 1 局录像")
        self.n_episodes = len(episodes)
        self.episode_names = [e.name for e in episodes]

        obs_keys = tuple(episodes[0].obs.keys())
        self.frames: dict[str, np.ndarray] = {
            k: np.concatenate([e.obs[k] for e in episodes], axis=0) for k in obs_keys
        }

        starts: list[np.ndarray] = []
        offset = 0
        for e in episodes:
            starts.append(np.arange(offset, offset + e.n_steps, dtype=np.int64))
            offset += e.n_steps + 1
        self.step_to_frame = np.concatenate(starts, axis=0)
        self.n_steps = int(self.step_to_frame.shape[0])

        self.actions_onehot = np.concatenate([e.actions_onehot for e in episodes], axis=0)
        self.rewards = np.concatenate([e.rewards for e in episodes], axis=0)
        self.terminated = np.concatenate([e.terminated for e in episodes], axis=0)
        self.loose_stay = np.concatenate([e.loose_stay for e in episodes], axis=0)
        self.next_loose_codes = np.concatenate([e.next_loose_codes for e in episodes], axis=0)
        self.next_loose_nums = np.concatenate([e.next_loose_nums for e in episodes], axis=0)
        self.spawn_mask = np.concatenate([e.spawn_mask for e in episodes], axis=0)
        self.spawn_codes = np.concatenate([e.spawn_codes for e in episodes], axis=0)
        self.spawn_nums = np.concatenate([e.spawn_nums for e in episodes], axis=0)

    def __len__(self) -> int:
        return self.n_steps

    def get_batch(
        self,
        indices: np.ndarray,
        device: torch.device | str = "cpu",
    ) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
        """按转移下标批量取出 (obs_t, actions_onehot, targets) 并移到目标设备。"""
        f0 = self.step_to_frame[indices]
        f1 = f0 + 1

        def to_dev(arr: np.ndarray, is_code: bool = False) -> Tensor:
            t = torch.from_numpy(arr)
            t = t.long() if is_code else t.float()
            return t.to(device, non_blocking=True)

        obs = {k: to_dev(v[f0], k.endswith("_codes")) for k, v in self.frames.items()}
        actions = to_dev(self.actions_onehot[indices])
        targets = {
            "next_global_nums": to_dev(self.frames["global_nums"][f1]),
            "next_order_codes": to_dev(self.frames["order_codes"][f1], True),
            "next_order_nums": to_dev(self.frames["order_nums"][f1]),
            "next_order_mask": to_dev(self.frames["order_mask"][f1]),
            "next_chef_codes": to_dev(self.frames["chef_codes"][f1], True),
            "next_chef_nums": to_dev(self.frames["chef_nums"][f1]),
            "next_station_codes": to_dev(self.frames["station_codes"][f1], True),
            "next_station_nums": to_dev(self.frames["station_nums"][f1]),
            "loose_stay": to_dev(self.loose_stay[indices]),
            "next_loose_codes": to_dev(self.next_loose_codes[indices], True),
            "next_loose_nums": to_dev(self.next_loose_nums[indices]),
            "spawn_mask": to_dev(self.spawn_mask[indices]),
            "spawn_codes": to_dev(self.spawn_codes[indices], True),
            "spawn_nums": to_dev(self.spawn_nums[indices]),
            "reward": to_dev(self.rewards[indices]),
            "terminated": to_dev(self.terminated[indices]),
        }
        return obs, actions, targets

    def iter_batches(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        *,
        shuffle: bool = True,
        rng: np.random.Generator | None = None,
    ) -> Iterator[tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]]:
        order = np.arange(self.n_steps, dtype=np.int64)
        if shuffle:
            (rng or np.random.default_rng()).shuffle(order)
        for start in range(0, self.n_steps, batch_size):
            yield self.get_batch(order[start : start + batch_size], device=device)
