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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import threading
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .encoder import NO_ENTITY_ID
from .env import ONEHOT_ACTION_DIM, actions_to_onehot, observation_space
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


def align_slots(
    loose_ids: np.ndarray,
    chef_held_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """计算紧致跨帧槽位索引（用于 Memmap 零冗余存储）。

    返回：
    - loose_next_slot: [T, 64] int8，-1 表示下一帧消失，0..63 表示该散放物品在 t+1 帧的槽位
    - spawn_next_slot: [T, 4]  int8，-1 表示无释放，0..63 表示厨师 k 手持物品在 t+1 帧变成散放物品的槽位
    """
    n_steps = loose_ids.shape[0] - 1
    loose_next_slot = np.full((n_steps, MAX_LOOSE), -1, dtype=np.int8)
    spawn_next_slot = np.full((n_steps, MAX_CHEFS), -1, dtype=np.int8)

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
                    loose_next_slot[t, i] = j

        for k, held_eid in enumerate(chef_held_ids[t]):
            if held_eid != NO_ENTITY_ID:
                j = next_slot.get(int(held_eid))
                if j is not None:
                    spawn_next_slot[t, k] = j

    return loose_next_slot, spawn_next_slot


def align_loose_and_spawn(
    obs: dict[str, np.ndarray],
    loose_ids: np.ndarray,
    chef_held_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    """根据相邻两帧的 loose_ids 与 chef_held_ids 计算散放物品留存与厨师释放对齐目标。"""
    n_steps = loose_ids.shape[0] - 1
    lc_dim = LOOSE_SCHEMA.n_codes
    ln_dim = LOOSE_SCHEMA.n_nums

    loose_next_slot, spawn_next_slot = align_slots(loose_ids, chef_held_ids)
    all_lc = obs["loose_codes"]
    all_ln = obs["loose_nums"]

    loose_stay = (loose_next_slot >= 0).astype(np.float32)
    next_loose_codes = np.zeros((n_steps, MAX_LOOSE, lc_dim), dtype=np.uint8)
    next_loose_nums = np.zeros((n_steps, MAX_LOOSE, ln_dim), dtype=np.float32)

    spawn_mask = (spawn_next_slot >= 0).astype(np.float32)
    spawn_codes = np.zeros((n_steps, MAX_CHEFS, lc_dim), dtype=np.uint8)
    spawn_nums = np.zeros((n_steps, MAX_CHEFS, ln_dim), dtype=np.float32)

    if n_steps > 0:
        t_idx = np.arange(n_steps)[:, None]
        l_valid = loose_next_slot >= 0
        l_safe = np.where(l_valid, loose_next_slot, 0)
        next_loose_codes = np.where(l_valid[:, :, None], all_lc[1:][t_idx, l_safe], 0).astype(np.uint8)
        next_loose_nums = np.where(l_valid[:, :, None], all_ln[1:][t_idx, l_safe], 0.0).astype(np.float32)

        s_valid = spawn_next_slot >= 0
        s_safe = np.where(s_valid, spawn_next_slot, 0)
        spawn_codes = np.where(s_valid[:, :, None], all_lc[1:][t_idx, s_safe], 0).astype(np.uint8)
        spawn_nums = np.where(s_valid[:, :, None], all_ln[1:][t_idx, s_safe], 0.0).astype(np.float32)

    return {
        "loose_stay": loose_stay,
        "next_loose_codes": next_loose_codes,
        "next_loose_nums": next_loose_nums,
        "spawn_mask": spawn_mask,
        "spawn_codes": spawn_codes,
        "spawn_nums": spawn_nums,
    }


def encode_episode_compact(ep: Episode) -> dict[str, Any]:
    """把一局原始录像编码为紧凑字典（专供 MemmapWriter 流式落盘，零冗余存储）。"""
    arrays = episode_arrays(ep)
    obs = {
        k: (v.astype(np.uint8) if k.endswith("_codes") else v.astype(np.float32))
        for k, v in arrays["obs"].items()
    }
    loose_next_slot, spawn_next_slot = align_slots(arrays["loose_ids"], arrays["chef_held_ids"])

    raw_act = ep.actions  # [T, n_chefs, 4]
    n_chefs = raw_act.shape[1]
    padded_act = np.zeros((ep.n_steps, MAX_CHEFS, 4), dtype=np.uint8)
    padded_act[:, : min(n_chefs, MAX_CHEFS)] = raw_act[:, :MAX_CHEFS].astype(np.uint8)

    lvl_info = ep.meta.get("level") or (ep.snapshots[0].get("level") if ep.snapshots else None) or {}
    level_name = str(lvl_info.get("name") or lvl_info.get("levelConfig") or "unknown")

    return {
        "name": ep.path.name,
        "level": level_name,
        "source": ep.source,
        "n_steps": ep.n_steps,
        "n_frames": ep.n_steps + 1,
        "obs": obs,
        "actions": padded_act,
        "rewards": arrays["rewards"].astype(np.float32),
        "terminated": arrays["terminated"].astype(np.uint8),
        "loose_next_slot": loose_next_slot,
        "spawn_next_slot": spawn_next_slot,
        "warnings": arrays["warnings"],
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
        rank: int = 0,
        world_size: int = 1,
        max_steps: int | None = None,
        **_unused: Any,
    ) -> Iterator[tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]]:
        order = np.arange(self.n_steps, dtype=np.int64)
        if shuffle:
            (rng or np.random.default_rng()).shuffle(order)
        if max_steps is not None and max_steps < len(order):
            order = order[:max_steps]
        if world_size > 1:
            n_per_rank = len(order) // world_size
            order = order[rank * n_per_rank : (rank + 1) * n_per_rank]
        for start in range(0, len(order), batch_size):
            yield self.get_batch(order[start : start + batch_size], device=device)


# ---------- 大规模 Memmap 数据集（千万步级，只读共享页缓存） ----------


def _obs_memmap_specs() -> dict[str, tuple[list[int], str]]:
    space = observation_space()
    return {
        k: (list(sub.shape), "uint8" if k.endswith("_codes") else "float32")
        for k, sub in space.spaces.items()
    }


STEP_MEMMAP_SPECS: dict[str, tuple[list[int], str]] = {
    "step_to_frame": ([], "int64"),
    "actions": ([MAX_CHEFS, 4], "uint8"),
    "rewards": ([], "float32"),
    "terminated": ([], "uint8"),
    "loose_next_slot": ([MAX_LOOSE], "int8"),
    "spawn_next_slot": ([MAX_CHEFS], "int8"),
}


class MemmapWriter:
    """单遍流式写入 Memmap 二进制数据集目录（构建峰值内存 < 100 MB）。"""

    def __init__(self, out_dir: str | Path, buffer_bytes: int = 4 * 1024 * 1024):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.obs_specs = _obs_memmap_specs()
        self.step_specs = STEP_MEMMAP_SPECS
        self._files: dict[str, Any] = {}
        for k in (*self.obs_specs.keys(), *self.step_specs.keys()):
            self._files[k] = (self.out_dir / f"{k}.bin").open("wb", buffering=buffer_bytes)
        self.n_frames = 0
        self.n_steps = 0
        self.episodes: list[dict[str, Any]] = []
        self._closed = False

    def append(self, compact: dict[str, Any]) -> None:
        n_steps = int(compact["n_steps"])
        n_frames = int(compact["n_frames"])
        if n_steps <= 0:
            return
        frame_start = self.n_frames
        step_start = self.n_steps

        for k, (_, dtype_s) in self.obs_specs.items():
            arr = np.ascontiguousarray(compact["obs"][k], dtype=np.dtype(dtype_s))
            self._files[k].write(arr.tobytes())

        step_to_frame = np.arange(frame_start, frame_start + n_steps, dtype=np.int64)
        self._files["step_to_frame"].write(step_to_frame.tobytes())
        for k in ("actions", "rewards", "terminated", "loose_next_slot", "spawn_next_slot"):
            dtype_s = self.step_specs[k][1]
            arr = np.ascontiguousarray(compact[k], dtype=np.dtype(dtype_s))
            self._files[k].write(arr.tobytes())

        self.episodes.append({
            "name": compact["name"],
            "level": compact["level"],
            "source": compact["source"],
            "frame_start": frame_start,
            "step_start": step_start,
            "n_steps": n_steps,
        })
        self.n_frames += n_frames
        self.n_steps += n_steps

    def close(self) -> Path:
        if self._closed:
            return self.out_dir / "meta.json"
        for f in self._files.values():
            f.flush()
            f.close()
        meta = {
            "version": 1,
            "n_frames": self.n_frames,
            "n_steps": self.n_steps,
            "n_episodes": len(self.episodes),
            "obs_specs": self.obs_specs,
            "step_specs": self.step_specs,
            "episodes": self.episodes,
        }
        meta_path = self.out_dir / "meta.json"
        tmp = self.out_dir / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(meta_path)
        self._closed = True
        return meta_path

    def __enter__(self) -> MemmapWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            for f in self._files.values():
                f.close()
            self._closed = True


def load_memmap_meta(dataset_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(dataset_dir) / "meta.json").read_text(encoding="utf-8"))


def split_memmap_episodes(
    meta: dict[str, Any],
    val_ratio: float = 0.15,
    seed: int = 0,
    max_episodes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """按关卡分层、整局划分 Memmap 数据集，返回 (train_steps, val_steps, train_eps, val_eps)。"""
    episodes: list[dict[str, Any]] = list(meta["episodes"])
    if max_episodes is not None:
        episodes = episodes[:max_episodes]
    if len(episodes) <= 1 or val_ratio <= 0.0:
        train_eps, val_eps = episodes, []
    else:
        by_level: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ep in episodes:
            by_level[ep["level"]].append(ep)
        rng = np.random.default_rng(seed)
        train_eps, val_eps = [], []
        for level in sorted(by_level):
            group = by_level[level]
            order = rng.permutation(len(group))
            if len(group) == 1:
                train_eps.append(group[0])
                continue
            n_val = max(1, min(len(group) - 1, int(round(len(group) * val_ratio))))
            val_eps.extend(group[i] for i in order[:n_val])
            train_eps.extend(group[i] for i in order[n_val:])
        if not val_eps and len(train_eps) > 1:
            val_eps.append(train_eps.pop())

    def _to_indices(eps: list[dict[str, Any]]) -> np.ndarray:
        if not eps:
            return np.zeros((0,), dtype=np.int64)
        return np.concatenate([
            np.arange(e["step_start"], e["step_start"] + e["n_steps"], dtype=np.int64) for e in eps
        ])

    return _to_indices(train_eps), _to_indices(val_eps), train_eps, val_eps


def _actions_uint8_to_onehot(actions_u8: np.ndarray, chef_mask: np.ndarray) -> np.ndarray:
    """[B, 4, 4] uint8 → [B, 4, 12] float32（无效厨师槽清零，与 WMTransitionStore 逐位一致）。"""
    oh = actions_to_onehot(actions_u8.reshape(actions_u8.shape[0], -1))
    return oh * chef_mask[:, :, None]


class WMMemmapStore:
    """基于只读 np.memmap 的千万步级转移存储：1 秒启动、共享页缓存、块打乱 + 后台预取。"""

    def __init__(
        self,
        dataset_dir: str | Path,
        step_indices: np.ndarray | None = None,
        episode_metas: list[dict[str, Any]] | None = None,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.meta = load_memmap_meta(self.dataset_dir)
        n_frames = int(self.meta["n_frames"])
        n_steps_total = int(self.meta["n_steps"])
        if n_steps_total <= 0:
            raise ValueError(f"Memmap 数据集为空：{self.dataset_dir}")

        self.frames: dict[str, np.memmap] = {
            k: np.memmap(
                self.dataset_dir / f"{k}.bin",
                dtype=np.dtype(dtype_s),
                mode="r",
                shape=(n_frames, *tail),
            )
            for k, (tail, dtype_s) in self.meta["obs_specs"].items()
        }
        step_maps = {
            k: np.memmap(
                self.dataset_dir / f"{k}.bin",
                dtype=np.dtype(dtype_s),
                mode="r",
                shape=(n_steps_total, *tail),
            )
            for k, (tail, dtype_s) in self.meta["step_specs"].items()
        }
        self.step_to_frame = step_maps["step_to_frame"]
        self.actions = step_maps["actions"]
        self.rewards = step_maps["rewards"]
        self.terminated = step_maps["terminated"]
        self.loose_next_slot = step_maps["loose_next_slot"]
        self.spawn_next_slot = step_maps["spawn_next_slot"]

        self.step_indices = (
            np.arange(n_steps_total, dtype=np.int64)
            if step_indices is None
            else np.asarray(step_indices, dtype=np.int64)
        )
        self.n_steps = int(self.step_indices.shape[0])
        self.n_episodes = len(episode_metas) if episode_metas is not None else int(self.meta["n_episodes"])

    def __len__(self) -> int:
        return self.n_steps

    def _build_cpu_batch(
        self,
        raw_indices: np.ndarray,
        *,
        pin_memory: bool = False,
    ) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
        f0 = np.asarray(self.step_to_frame[raw_indices], dtype=np.int64)
        f1 = f0 + 1
        b = len(raw_indices)

        def to_cpu(arr: np.ndarray, is_code: bool = False) -> Tensor:
            t = torch.from_numpy(np.array(arr, copy=True))
            t = t.long() if is_code else t.float()
            return t.pin_memory() if pin_memory else t

        obs_np = {k: np.asarray(v[f0]) for k, v in self.frames.items()}
        obs = {k: to_cpu(v, k.endswith("_codes")) for k, v in obs_np.items()}

        act_oh = _actions_uint8_to_onehot(np.asarray(self.actions[raw_indices]), obs_np["chef_mask"])
        actions = to_cpu(act_oh)

        # 利用 int8 槽位索引从 frames[f1] 实时恢复 next_loose 与 spawn 目标
        next_lc_raw = np.asarray(self.frames["loose_codes"][f1])
        next_ln_raw = np.asarray(self.frames["loose_nums"][f1])
        b_idx = np.arange(b)[:, None]

        ls = np.asarray(self.loose_next_slot[raw_indices])
        l_valid = ls >= 0
        l_safe = np.where(l_valid, ls, 0)
        next_lc = np.where(l_valid[:, :, None], next_lc_raw[b_idx, l_safe], 0)
        next_ln = np.where(l_valid[:, :, None], next_ln_raw[b_idx, l_safe], 0.0)

        sp = np.asarray(self.spawn_next_slot[raw_indices])
        s_valid = sp >= 0
        s_safe = np.where(s_valid, sp, 0)
        spawn_c = np.where(s_valid[:, :, None], next_lc_raw[b_idx, s_safe], 0)
        spawn_n = np.where(s_valid[:, :, None], next_ln_raw[b_idx, s_safe], 0.0)

        targets = {
            "next_global_nums": to_cpu(self.frames["global_nums"][f1]),
            "next_order_codes": to_cpu(self.frames["order_codes"][f1], True),
            "next_order_nums": to_cpu(self.frames["order_nums"][f1]),
            "next_order_mask": to_cpu(self.frames["order_mask"][f1]),
            "next_chef_codes": to_cpu(self.frames["chef_codes"][f1], True),
            "next_chef_nums": to_cpu(self.frames["chef_nums"][f1]),
            "next_station_codes": to_cpu(self.frames["station_codes"][f1], True),
            "next_station_nums": to_cpu(self.frames["station_nums"][f1]),
            "loose_stay": to_cpu(l_valid.astype(np.float32)),
            "next_loose_codes": to_cpu(next_lc, True),
            "next_loose_nums": to_cpu(next_ln),
            "spawn_mask": to_cpu(s_valid.astype(np.float32)),
            "spawn_codes": to_cpu(spawn_c, True),
            "spawn_nums": to_cpu(spawn_n),
            "reward": to_cpu(self.rewards[raw_indices]),
            "terminated": to_cpu(self.terminated[raw_indices]),
        }
        return obs, actions, targets

    @staticmethod
    def _move_batch(
        batch: tuple[dict[str, Tensor], Tensor, dict[str, Tensor]],
        device: torch.device | str,
    ) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
        obs, actions, targets = batch
        return (
            {k: v.to(device, non_blocking=True) for k, v in obs.items()},
            actions.to(device, non_blocking=True),
            {k: v.to(device, non_blocking=True) for k, v in targets.items()},
        )

    def get_batch(
        self,
        local_indices: np.ndarray,
        device: torch.device | str = "cpu",
    ) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
        """按本 store 的局部下标批量取出 (obs_t, actions_onehot, targets)。"""
        raw_indices = self.step_indices[local_indices]
        return self._move_batch(self._build_cpu_batch(raw_indices), device)

    def _iter_index_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool,
        rng: np.random.Generator | None,
        block_size: int,
        buffer_blocks: int,
        rank: int,
        world_size: int,
        max_steps: int | None,
    ) -> Iterator[np.ndarray]:
        indices = self.step_indices
        if not shuffle:
            if max_steps is not None and max_steps < len(indices):
                indices = indices[:max_steps]
            if world_size > 1:
                n_per_rank = len(indices) // world_size
                indices = indices[rank * n_per_rank : (rank + 1) * n_per_rank]
            for start in range(0, len(indices), batch_size):
                yield indices[start : start + batch_size]
            return

        gen = rng or np.random.default_rng()
        # 切成长度为 block_size 的连续块，块间打乱 + 池内彻底打乱：
        # 既保持共享存储高速顺序读，又让每个 mini-batch 混合数百个不同对局。
        n_total = len(indices)
        if world_size > 1 and n_total >= block_size * world_size:
            # 丢弃不足 1 块的零头，确保每个块长度严格为 block_size、各 DDP rank 的 batch 数绝对一致
            n_blocks = n_total // block_size
        else:
            n_blocks = (n_total + block_size - 1) // block_size
        block_order = gen.permutation(n_blocks)
        if world_size > 1:
            usable_blocks = (n_blocks // world_size) * world_size
            block_order = block_order[:usable_blocks][rank::world_size]

        yielded = 0
        limit = max_steps if max_steps is None else (max_steps // max(world_size, 1))
        for b_start in range(0, len(block_order), buffer_blocks):
            chunk_ids = block_order[b_start : b_start + buffer_blocks]
            pool_parts = [
                indices[cid * block_size : min((cid + 1) * block_size, n_total)]
                for cid in chunk_ids
            ]
            if not pool_parts:
                continue
            pool = np.concatenate(pool_parts)
            gen.shuffle(pool)
            for start in range(0, len(pool), batch_size):
                batch_idx = pool[start : start + batch_size]
                if world_size > 1 and len(batch_idx) < batch_size:
                    continue
                yield batch_idx
                yielded += len(batch_idx)
                if limit is not None and yielded >= limit:
                    return

    def _load_pool(self, blocks: Sequence[np.ndarray]) -> dict[str, Any]:
        """按连续片段顺序读取一批块到纯内存缓冲池（消除共享存储随机缺页，且相邻帧 O_t/O_{t+1} 一次读出）。"""
        runs: list[tuple[int, int, int, int]] = []
        for blk in blocks:
            if len(blk) == 0:
                continue
            f0_blk = np.asarray(self.step_to_frame[blk], dtype=np.int64)
            # 在步下标不连续或跨局（frame 跳变 > 1）处切分为严格连续片段
            breaks = np.nonzero((np.diff(blk) != 1) | (np.diff(f0_blk) != 1))[0] + 1
            starts = np.concatenate(([0], breaks))
            ends = np.concatenate((breaks, [len(blk)]))
            for s, e in zip(starts, ends):
                r_s = int(blk[s])
                r_e = int(blk[e - 1]) + 1
                f_s = int(f0_blk[s])
                f_e = int(f0_blk[e - 1]) + 1
                runs.append((r_s, r_e, f_s, f_e))

        local_f0_parts: list[np.ndarray] = []
        frame_offset = 0
        for r_s, r_e, f_s, f_e in runs:
            m = r_e - r_s
            local_f0_parts.append(np.arange(frame_offset, frame_offset + m, dtype=np.int64))
            frame_offset += m + 1
        local_f0 = np.concatenate(local_f0_parts) if local_f0_parts else np.zeros((0,), dtype=np.int64)

        # 并发读取各 .bin 文件（NumPy 拷贝释放 GIL，可把共享存储的多文件延迟并行掩盖）
        def _read_frame_key(item: tuple[str, np.memmap]) -> tuple[str, np.ndarray]:
            k, v = item
            return k, np.concatenate([np.asarray(v[f_s : f_e + 1]) for _, _, f_s, f_e in runs], axis=0)

        def _read_step_key(item: tuple[str, np.memmap]) -> tuple[str, np.ndarray]:
            k, v = item
            return k, np.concatenate([np.asarray(v[r_s:r_e]) for r_s, r_e, _, _ in runs], axis=0)

        step_items = [
            ("actions", self.actions),
            ("rewards", self.rewards),
            ("terminated", self.terminated),
            ("loose_next_slot", self.loose_next_slot),
            ("spawn_next_slot", self.spawn_next_slot),
        ]
        with ThreadPoolExecutor(max_workers=8) as io_pool:
            frame_futs = [io_pool.submit(_read_frame_key, it) for it in self.frames.items()]
            step_futs = [io_pool.submit(_read_step_key, it) for it in step_items]
            pool_frames = dict(f.result() for f in frame_futs)
            pool_steps = dict(f.result() for f in step_futs)

        return {
            "n": len(local_f0),
            "f0": local_f0,
            "frames": pool_frames,
            **pool_steps,
        }

    @staticmethod
    def _slice_pool_to_cpu_batch(
        pool: dict[str, Any],
        pool_idx: np.ndarray,
        *,
        pin_memory: bool = False,
    ) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
        f0 = pool["f0"][pool_idx]
        f1 = f0 + 1
        b = len(pool_idx)
        frames = pool["frames"]

        def to_cpu(arr: np.ndarray, is_code: bool = False) -> Tensor:
            t = torch.from_numpy(np.ascontiguousarray(arr))
            t = t.long() if is_code else t.float()
            return t.pin_memory() if pin_memory else t

        obs_np = {k: v[f0] for k, v in frames.items()}
        obs = {k: to_cpu(v, k.endswith("_codes")) for k, v in obs_np.items()}

        act_oh = _actions_uint8_to_onehot(pool["actions"][pool_idx], obs_np["chef_mask"])
        actions = to_cpu(act_oh)

        next_lc_raw = frames["loose_codes"][f1]
        next_ln_raw = frames["loose_nums"][f1]
        b_idx = np.arange(b)[:, None]

        ls = pool["loose_next_slot"][pool_idx]
        l_valid = ls >= 0
        l_safe = np.where(l_valid, ls, 0)
        next_lc = np.where(l_valid[:, :, None], next_lc_raw[b_idx, l_safe], 0)
        next_ln = np.where(l_valid[:, :, None], next_ln_raw[b_idx, l_safe], 0.0)

        sp = pool["spawn_next_slot"][pool_idx]
        s_valid = sp >= 0
        s_safe = np.where(s_valid, sp, 0)
        spawn_c = np.where(s_valid[:, :, None], next_lc_raw[b_idx, s_safe], 0)
        spawn_n = np.where(s_valid[:, :, None], next_ln_raw[b_idx, s_safe], 0.0)

        targets = {
            "next_global_nums": to_cpu(frames["global_nums"][f1]),
            "next_order_codes": to_cpu(frames["order_codes"][f1], True),
            "next_order_nums": to_cpu(frames["order_nums"][f1]),
            "next_order_mask": to_cpu(frames["order_mask"][f1]),
            "next_chef_codes": to_cpu(frames["chef_codes"][f1], True),
            "next_chef_nums": to_cpu(frames["chef_nums"][f1]),
            "next_station_codes": to_cpu(frames["station_codes"][f1], True),
            "next_station_nums": to_cpu(frames["station_nums"][f1]),
            "loose_stay": to_cpu(l_valid.astype(np.float32)),
            "next_loose_codes": to_cpu(next_lc, True),
            "next_loose_nums": to_cpu(next_ln),
            "spawn_mask": to_cpu(s_valid.astype(np.float32)),
            "spawn_codes": to_cpu(spawn_c, True),
            "spawn_nums": to_cpu(spawn_n),
            "reward": to_cpu(pool["rewards"][pool_idx]),
            "terminated": to_cpu(pool["terminated"][pool_idx]),
        }
        return obs, actions, targets

    def _iter_pools_double_buffered(
        self,
        block_groups: Sequence[list[np.ndarray]],
        *,
        max_steps: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """双缓冲池预读：切片与计算当前池的同时后台加载下一池，掩盖共享存储读盘空窗。"""
        if not block_groups:
            return
        loader = ThreadPoolExecutor(max_workers=1)
        next_fut = loader.submit(self._load_pool, block_groups[0])
        seen_steps = 0
        try:
            for idx in range(len(block_groups)):
                pool = next_fut.result()
                seen_steps += pool["n"]
                has_more = idx + 1 < len(block_groups) and (max_steps is None or seen_steps < max_steps)
                if has_more:
                    next_fut = loader.submit(self._load_pool, block_groups[idx + 1])
                yield pool
                if not has_more:
                    break
        finally:
            loader.shutdown(wait=False, cancel_futures=True)

    def _iter_cpu_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool,
        rng: np.random.Generator | None,
        block_size: int,
        buffer_blocks: int,
        rank: int,
        world_size: int,
        max_steps: int | None,
        pin_memory: bool,
    ) -> Iterator[tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]]:
        indices = self.step_indices
        if not shuffle:
            if max_steps is not None and max_steps < len(indices):
                indices = indices[:max_steps]
            if world_size > 1:
                n_per_rank = len(indices) // world_size
                indices = indices[rank * n_per_rank : (rank + 1) * n_per_rank]
            pool_chunk = max(batch_size * 16, 4096)
            block_groups = [
                [indices[p_start : p_start + pool_chunk]]
                for p_start in range(0, len(indices), pool_chunk)
            ]
            for pool in self._iter_pools_double_buffered(block_groups):
                for start in range(0, pool["n"], batch_size):
                    yield self._slice_pool_to_cpu_batch(
                        pool, np.arange(start, min(start + batch_size, pool["n"]), dtype=np.int64), pin_memory=pin_memory
                    )
            return

        gen = rng or np.random.default_rng()
        n_total = len(indices)
        if world_size > 1 and n_total >= block_size * world_size:
            n_blocks = n_total // block_size
        else:
            n_blocks = (n_total + block_size - 1) // block_size
        block_order = gen.permutation(n_blocks)
        if world_size > 1:
            usable_blocks = (n_blocks // world_size) * world_size
            block_order = block_order[:usable_blocks][rank::world_size]

        limit = max_steps if max_steps is None else (max_steps // max(world_size, 1))
        block_groups: list[list[np.ndarray]] = []
        for b_start in range(0, len(block_order), buffer_blocks):
            chunk_ids = block_order[b_start : b_start + buffer_blocks]
            blocks = [
                indices[cid * block_size : min((cid + 1) * block_size, n_total)]
                for cid in chunk_ids
            ]
            if blocks:
                block_groups.append(blocks)

        yielded = 0
        for pool in self._iter_pools_double_buffered(block_groups, max_steps=limit):
            perm = gen.permutation(pool["n"])
            for start in range(0, pool["n"], batch_size):
                p_idx = perm[start : start + batch_size]
                if world_size > 1 and len(p_idx) < batch_size:
                    continue
                yield self._slice_pool_to_cpu_batch(pool, p_idx, pin_memory=pin_memory)
                yielded += len(p_idx)
                if limit is not None and yielded >= limit:
                    return

    def iter_batches(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        *,
        shuffle: bool = True,
        rng: np.random.Generator | None = None,
        block_size: int = 4096,
        buffer_blocks: int = 8,
        rank: int = 0,
        world_size: int = 1,
        prefetch: bool = True,
        pin_memory: bool | None = None,
        max_steps: int | None = None,
    ) -> Iterator[tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]]:
        dev = torch.device(device)
        use_pin = (dev.type == "cuda") if pin_memory is None else pin_memory
        cpu_iter = self._iter_cpu_batches(
            batch_size,
            shuffle=shuffle,
            rng=rng,
            block_size=block_size,
            buffer_blocks=buffer_blocks,
            rank=rank,
            world_size=world_size,
            max_steps=max_steps,
            pin_memory=use_pin,
        )
        if not prefetch:
            for cpu_batch in cpu_iter:
                yield self._move_batch(cpu_batch, dev)
            return

        q: queue.Queue[Any] = queue.Queue(maxsize=4)
        sentinel = object()
        stop_evt = threading.Event()

        def _worker() -> None:
            try:
                for cpu_batch in cpu_iter:
                    if stop_evt.is_set():
                        return
                    while not stop_evt.is_set():
                        try:
                            q.put(cpu_batch, timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                q.put(exc)
            finally:
                while True:
                    try:
                        q.put(sentinel, timeout=0.2)
                        break
                    except queue.Full:
                        if stop_evt.is_set():
                            return

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield self._move_batch(item, dev)
        finally:
            stop_evt.set()
            t.join(timeout=2.0)
