"""离线模仿学习（Behavioral Cloning）训练 OC2Net 策略网络。

特性：
- 直接复用 build_wm_dataset.py 生成的 Memmap 数据集目录（支持传入多个目录合并训练，无缝衔接 DAgger 迭代）；
- 仅读取单帧 obs_t 与 uint8 actions_t，双缓冲池顺序块读 + 后台线程预取，IO 减半；
- 支持 --init-backbone 从 World Model（如 runs/wm_E7_ft/best.pt）热启动 OC2Backbone，
  并支持差分学习率（--backbone-lr-scale）与可选前 N 轮冻结骨干预热（--freeze-backbone-epochs）；
- 支持 --init-from 从上一轮 BC 权重继续微调（DAgger 增量迭代）；
- 针对 Overcooked 2 稀疏按键（J/K/L）支持正例加权交叉熵，并逐轮输出 dir/J/K/L 精确率/召回率/F1
  以及单厨师/双厨师完全命中率（chef_exact_acc / step_exact_acc）。

用法示例：
  # 从 wm_E7_ft 骨干热启动做 BC（推荐）
  uv run python scripts/train_bc.py \
      --dataset /path/to/oc2_bc_fifo_memmap \
      --init-backbone runs/wm_E7_ft/best.pt \
      --backbone-lr-scale 0.3 --lr 3e-4 --epochs 20 --batch-size 1024 --amp bf16 \
      --run-dir runs/bc_E7ft_bb

  # 同架构随机初始化对照（消融 World Model 预训练收益）
  uv run python scripts/train_bc.py \
      --dataset /path/to/oc2_bc_fifo_memmap \
      --d-model 256 --n-layers 4 --n-heads 8 --d-ff 512 \
      --lr 3e-4 --epochs 20 --batch-size 1024 --amp bf16 \
      --run-dir runs/bc_scratch_d256
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import queue
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

RL_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = RL_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from oc2rl.codes import BURNT, EXTINGUISHER
from oc2rl.model import ACTION_SIZES, OC2Net
from oc2rl.schema import STATION_SCHEMA
from oc2rl.wm_data import load_memmap_meta, split_memmap_episodes

_ST_ON_FIRE_IDX = STATION_SCHEMA.num_slice("on_fire").start


def _autocast_ctx(device: torch.device, amp: str):
    if device.type != "cuda" or amp == "none":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


class BCMemmapStore:
    """面向模仿学习的轻量只读 Memmap 存储（只读 obs_t 与 uint8 actions_t）。

    支持跨多个 Memmap 目录合并（例如原始 fifo 演示 + 多轮 DAgger 纠偏库）。
    """

    def __init__(
        self,
        shards: Sequence[tuple[Path, np.ndarray, list[dict[str, Any]]]],
        *,
        io_threads: int = 4,
    ) -> None:
        self.io_threads = max(1, int(io_threads))
        self.shards: list[dict[str, Any]] = []
        self.episodes: list[dict[str, Any]] = []
        self.obs_keys: list[str] = []

        # 全局统一索引：每条样本编码为 (shard_id, local_step_idx)
        shard_ids: list[np.ndarray] = []
        local_steps: list[np.ndarray] = []

        for sid, (data_dir, step_idx, eps) in enumerate(shards):
            meta = load_memmap_meta(data_dir)
            n_frames = int(meta["n_frames"])
            n_steps = int(meta["n_steps"])
            obs_specs = meta["obs_specs"]
            step_specs = meta["step_specs"]
            if not self.obs_keys:
                self.obs_keys = list(obs_specs.keys())

            obs_mm = {
                k: np.memmap(data_dir / f"{k}.bin", dtype=np.dtype(dtype_s), mode="r", shape=(n_frames, *shape))
                for k, (shape, dtype_s) in obs_specs.items()
            }
            s2f_shape, s2f_dt = step_specs["step_to_frame"]
            act_shape, act_dt = step_specs["actions"]
            step_to_frame = np.memmap(
                data_dir / "step_to_frame.bin", dtype=np.dtype(s2f_dt), mode="r", shape=(n_steps, *s2f_shape)
            )
            actions = np.memmap(
                data_dir / "actions.bin", dtype=np.dtype(act_dt), mode="r", shape=(n_steps, *act_shape)
            )
            self.shards.append({
                "dir": data_dir,
                "obs": obs_mm,
                "step_to_frame": step_to_frame,
                "actions": actions,
            })
            self.episodes.extend(eps)
            idx_arr = np.asarray(step_idx, dtype=np.int64)
            shard_ids.append(np.full(len(idx_arr), sid, dtype=np.int32))
            local_steps.append(idx_arr)

        if shard_ids:
            self.shard_ids = np.concatenate(shard_ids, axis=0)
            self.local_steps = np.concatenate(local_steps, axis=0)
        else:
            self.shard_ids = np.zeros(0, dtype=np.int32)
            self.local_steps = np.zeros(0, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.local_steps))

    def _load_block(self, sid: int, steps: np.ndarray) -> dict[str, Any]:
        sh = self.shards[sid]
        f0 = np.asarray(sh["step_to_frame"][steps], dtype=np.int64)
        obs_dict = sh["obs"]
        # 顺序块内 f0 几乎单调连续，按范围一次性读入避免重复切片开销
        f_min = int(f0.min())
        f_max = int(f0.max())
        contiguous_span = (f_max - f_min + 1) <= max(int(len(f0) * 1.25), 64)

        def _read_obs(k: str) -> tuple[str, np.ndarray]:
            if contiguous_span:
                sub = np.array(obs_dict[k][f_min : f_max + 1], copy=True)
                return k, sub[f0 - f_min]
            return k, np.array(obs_dict[k][f0], copy=True)

        if self.io_threads > 1 and len(f0) >= 512:
            with ThreadPoolExecutor(max_workers=self.io_threads) as ex:
                obs_arrs = dict(ex.map(_read_obs, self.obs_keys))
        else:
            obs_arrs = dict(_read_obs(k) for k in self.obs_keys)

        acts = np.array(sh["actions"][steps], copy=True)
        return {"obs": obs_arrs, "actions": acts, "n": len(steps)}

    def _load_pool(self, blocks: Sequence[tuple[int, np.ndarray]]) -> dict[str, Any]:
        parts = [self._load_block(sid, st) for sid, st in blocks if len(st) > 0]
        if len(parts) == 1:
            return parts[0]
        return {
            "obs": {k: np.concatenate([p["obs"][k] for p in parts], axis=0) for k in self.obs_keys},
            "actions": np.concatenate([p["actions"] for p in parts], axis=0),
            "n": sum(p["n"] for p in parts),
        }

    @staticmethod
    def _slice_pool_to_cpu_batch(
        pool: dict[str, Any],
        idx: np.ndarray,
        *,
        pin_memory: bool,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        def to_cpu(arr: np.ndarray, is_code: bool = False) -> torch.Tensor:
            t = torch.from_numpy(np.ascontiguousarray(arr))
            t = t.long() if is_code else t.float()
            return t.pin_memory() if pin_memory else t

        obs = {k: to_cpu(v[idx], k.endswith("_codes")) for k, v in pool["obs"].items()}
        act = to_cpu(pool["actions"][idx], is_code=True)
        return obs, act

    @staticmethod
    def _move_batch(
        batch: tuple[dict[str, torch.Tensor], torch.Tensor],
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        non_blocking = device.type == "cuda"
        obs, act = batch
        return (
            {k: v.to(device, non_blocking=non_blocking) for k, v in obs.items()},
            act.to(device, non_blocking=non_blocking),
        )

    def _iter_pools_double_buffered(
        self,
        block_groups: Sequence[list[tuple[int, np.ndarray]]],
    ) -> Iterator[dict[str, Any]]:
        if not block_groups:
            return
        loader = ThreadPoolExecutor(max_workers=1)
        next_fut = loader.submit(self._load_pool, block_groups[0])
        try:
            for idx in range(len(block_groups)):
                pool = next_fut.result()
                if idx + 1 < len(block_groups):
                    next_fut = loader.submit(self._load_pool, block_groups[idx + 1])
                yield pool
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
        max_steps: int | None,
        pin_memory: bool,
    ) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor]]:
        # 按 shard 切分连续块，保证每块都在同一 shard 内高效顺序读
        blocks: list[tuple[int, np.ndarray]] = []
        for sid in range(len(self.shards)):
            mask = self.shard_ids == sid
            st = self.local_steps[mask]
            for start in range(0, len(st), block_size):
                blocks.append((sid, st[start : start + block_size]))

        if not blocks:
            return

        gen = rng or np.random.default_rng()
        if shuffle:
            order = gen.permutation(len(blocks))
            blocks = [blocks[int(i)] for i in order]

        block_groups = [
            blocks[i : i + buffer_blocks]
            for i in range(0, len(blocks), buffer_blocks)
        ]

        yielded = 0
        for pool in self._iter_pools_double_buffered(block_groups):
            n = pool["n"]
            perm = gen.permutation(n) if shuffle else np.arange(n, dtype=np.int64)
            for start in range(0, n, batch_size):
                p_idx = perm[start : start + batch_size]
                if max_steps is not None and yielded + len(p_idx) > max_steps:
                    p_idx = p_idx[: max_steps - yielded]
                if len(p_idx) == 0:
                    return
                yield self._slice_pool_to_cpu_batch(pool, p_idx, pin_memory=pin_memory)
                yielded += len(p_idx)
                if max_steps is not None and yielded >= max_steps:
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
        prefetch: bool = True,
        max_steps: int | None = None,
    ) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor]]:
        dev = torch.device(device)
        use_pin = dev.type == "cuda"
        cpu_iter = self._iter_cpu_batches(
            batch_size,
            shuffle=shuffle,
            rng=rng,
            block_size=block_size,
            buffer_blocks=buffer_blocks,
            max_steps=max_steps,
            pin_memory=use_pin,
        )
        if not prefetch:
            for b in cpu_iter:
                yield self._move_batch(b, dev)
            return

        q: queue.Queue[Any] = queue.Queue(maxsize=4)
        sentinel = object()
        stop_evt = threading.Event()

        def _worker() -> None:
            try:
                for b in cpu_iter:
                    if stop_evt.is_set():
                        return
                    while not stop_evt.is_set():
                        try:
                            q.put(b, timeout=0.2)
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


def _concat_bc_batches(
    b1: tuple[dict[str, torch.Tensor], torch.Tensor],
    b2: tuple[dict[str, torch.Tensor], torch.Tensor],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    obs = {k: torch.cat([b1[0][k], b2[0][k]], dim=0) for k in b1[0]}
    act = torch.cat([b1[1], b2[1]], dim=0)
    return obs, act


def _iter_mixed_bc_batches(
    base_store: BCMemmapStore,
    extra_store: BCMemmapStore,
    *,
    batch_size: int,
    extra_ratio: float,
    n_batches: int,
    device: torch.device,
    seed: int,
    block_size: int,
    buffer_blocks: int,
    prefetch: bool,
) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor]]:
    """双源混采：每 batch 拼接 (1 - extra_ratio) 主库防遗忘样本与 extra_ratio 纠偏样本（DAgger）。"""
    extra_bs = max(1, min(batch_size - 1, int(round(batch_size * extra_ratio))))
    base_bs = batch_size - extra_bs

    def _cycle(store: BCMemmapStore, bs: int, salt: int):
        cycle_idx = 0
        while True:
            rng = np.random.default_rng(seed + salt + cycle_idx * 997)
            yield from store.iter_batches(
                bs,
                device=device,
                shuffle=True,
                rng=rng,
                block_size=block_size,
                buffer_blocks=buffer_blocks,
                prefetch=prefetch,
            )
            cycle_idx += 1

    it_base = _cycle(base_store, base_bs, 0)
    it_extra = _cycle(extra_store, extra_bs, 7919)
    try:
        for _ in range(n_batches):
            yield _concat_bc_batches(next(it_base), next(it_extra))
    finally:
        it_base.close()
        it_extra.close()


def _fire_step_weights(obs: dict[str, torch.Tensor], fire_weight: float) -> torch.Tensor | None:
    if fire_weight <= 1.0:
        return None
    on_fire = (obs["station_nums"][..., _ST_ON_FIRE_IDX] > 0.5).any(dim=-1)
    has_burnt = (obs["station_codes"] == BURNT).any(dim=(-1, -2))
    has_ext = (obs["chef_codes"] == EXTINGUISHER).any(dim=(-1, -2))
    emerg = on_fire | has_burnt | has_ext
    w = torch.ones_like(emerg, dtype=torch.float32)
    return torch.where(emerg, w * float(fire_weight), w)


def compute_bc_loss(
    logits: torch.Tensor,
    actions: torch.Tensor,
    present: torch.Tensor,
    *,
    pos_weights: tuple[float, float, float],
    head_weights: tuple[float, float, float, float],
    label_smoothing: float = 0.0,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """计算四头（dir/J/K/L）加权交叉熵损失与无权重 NLL。

    logits:  [B, n_chefs, 15]
    actions: [B, n_chefs, 4] (int64)
    present: [B, n_chefs] (bool)
    sample_weights: 可选 [B] 步级权重（例如火灾/烧糊/持灭火器帧加权）
    """
    n_chefs = logits.shape[1]
    acts = actions[:, :n_chefs]
    mask = present[:, :n_chefs]
    flat_mask = mask.reshape(-1)
    if not flat_mask.any():
        zero = logits.sum() * 0.0
        return zero, {"loss": zero, "nll": zero, "dir": zero, "j": zero, "k": zero, "l": zero}

    dir_l, j_l, k_l, l_l = torch.split(logits, ACTION_SIZES, dim=-1)
    dir_t = acts[..., 0].reshape(-1)[flat_mask]
    j_t = acts[..., 1].reshape(-1)[flat_mask]
    k_t = acts[..., 2].reshape(-1)[flat_mask]
    l_t = acts[..., 3].reshape(-1)[flat_mask]

    dir_l_m = dir_l.reshape(-1, 9)[flat_mask]
    j_l_m = j_l.reshape(-1, 2)[flat_mask]
    k_l_m = k_l.reshape(-1, 2)[flat_mask]
    l_l_m = l_l.reshape(-1, 2)[flat_mask]

    w_j_cls = torch.tensor([1.0, pos_weights[0]], device=logits.device, dtype=torch.float32)
    w_k_cls = torch.tensor([1.0, pos_weights[1]], device=logits.device, dtype=torch.float32)
    w_l_cls = torch.tensor([1.0, pos_weights[2]], device=logits.device, dtype=torch.float32)

    if sample_weights is not None:
        sw = sample_weights[:, None].expand(-1, n_chefs).reshape(-1)[flat_mask]
        sw_norm = sw / sw.mean().clamp_min(1e-6)
        loss_dir = (F.cross_entropy(dir_l_m.float(), dir_t, label_smoothing=label_smoothing, reduction="none") * sw_norm).mean()
        loss_j = (F.cross_entropy(j_l_m.float(), j_t, weight=w_j_cls, reduction="none") * sw_norm).mean()
        loss_k = (F.cross_entropy(k_l_m.float(), k_t, weight=w_k_cls, reduction="none") * sw_norm).mean()
        loss_l = (F.cross_entropy(l_l_m.float(), l_t, weight=w_l_cls, reduction="none") * sw_norm).mean()
    else:
        loss_dir = F.cross_entropy(dir_l_m.float(), dir_t, label_smoothing=label_smoothing)
        loss_j = F.cross_entropy(j_l_m.float(), j_t, weight=w_j_cls)
        loss_k = F.cross_entropy(k_l_m.float(), k_t, weight=w_k_cls)
        loss_l = F.cross_entropy(l_l_m.float(), l_t, weight=w_l_cls)

    w_dir, w_j, w_k, w_l = head_weights
    total = w_dir * loss_dir + w_j * loss_j + w_k * loss_k + w_l * loss_l

    with torch.no_grad():
        nll = (
            F.cross_entropy(dir_l_m.float(), dir_t)
            + F.cross_entropy(j_l_m.float(), j_t)
            + F.cross_entropy(k_l_m.float(), k_t)
            + F.cross_entropy(l_l_m.float(), l_t)
        )

    return total, {
        "loss": total.detach(),
        "nll": nll.detach(),
        "dir": loss_dir.detach(),
        "j": loss_j.detach(),
        "k": loss_k.detach(),
        "l": loss_l.detach(),
    }


def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    prec = tp / max(tp + fp, 1.0)
    rec = tp / max(tp + fn, 1.0)
    f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    return prec, rec, f1


@torch.no_grad()
def evaluate_bc(
    model: OC2Net,
    store: BCMemmapStore,
    batch_size: int,
    device: torch.device,
    *,
    pos_weights: tuple[float, float, float],
    head_weights: tuple[float, float, float, float],
    amp: str = "none",
    max_steps: int | None = None,
    prefetch: bool = True,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    n_samples = 0

    chef_tot = 0.0
    dir_hit = 0.0
    chef_exact = 0.0
    step_tot = 0.0
    step_exact = 0.0

    # Binary stats for J, K, L: [tp, fp, fn, hit]
    bin_stats = {name: [0.0, 0.0, 0.0, 0.0] for name in ("j", "k", "l")}

    for obs, act in store.iter_batches(
        batch_size, device=device, shuffle=False, prefetch=prefetch, max_steps=max_steps
    ):
        bs = int(act.shape[0])
        present = obs["chef_mask"][:, : model.n_chefs] > 0.5
        with _autocast_ctx(device, amp):
            logits, _ = model(obs)
            _, parts = compute_bc_loss(
                logits, act, present, pos_weights=pos_weights, head_weights=head_weights, label_smoothing=0.0
            )
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + float(v.item()) * bs
        n_samples += bs

        heads = torch.split(logits.float(), ACTION_SIZES, dim=-1)
        preds = [h.argmax(dim=-1) for h in heads]  # 4 x [B, C]
        trues = [act[:, : model.n_chefs, i] for i in range(4)]

        m_cnt = float(present.sum().item())
        chef_tot += m_cnt
        dir_ok = (preds[0] == trues[0]) & present
        dir_hit += float(dir_ok.sum().item())

        all_ok = preds[0] == trues[0]
        for idx, name in ((1, "j"), (2, "k"), (3, "l")):
            p_on = (preds[idx] == 1) & present
            t_on = (trues[idx] == 1) & present
            ok = (preds[idx] == trues[idx]) & present
            st = bin_stats[name]
            st[0] += float((p_on & t_on).sum().item())
            st[1] += float((p_on & ~t_on).sum().item())
            st[2] += float((~p_on & t_on).sum().item())
            st[3] += float(ok.sum().item())
            all_ok = all_ok & (preds[idx] == trues[idx])

        chef_exact += float((all_ok & present).sum().item())
        # 整步完全命中：所有在场厨师的 4 维动作同时预测正确
        step_ok = (all_ok | ~present).all(dim=-1)
        step_exact += float(step_ok.sum().item())
        step_tot += float(bs)

    out: dict[str, float] = {f"val_{k}": v / max(n_samples, 1) for k, v in sums.items()}
    out["dir_acc"] = dir_hit / max(chef_tot, 1.0)
    out["chef_exact_acc"] = chef_exact / max(chef_tot, 1.0)
    out["step_exact_acc"] = step_exact / max(step_tot, 1.0)
    for name in ("j", "k", "l"):
        tp, fp, fn, hit = bin_stats[name]
        prec, rec, f1 = _prf(tp, fp, fn)
        out[f"{name}_acc"] = hit / max(chef_tot, 1.0)
        out[f"{name}_prec"] = prec
        out[f"{name}_rec"] = rec
        out[f"{name}_f1"] = f1
    return out


def _set_step_lr(
    opt: torch.optim.Optimizer,
    base_lrs: list[float],
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> None:
    if warmup_steps > 0 and step <= warmup_steps:
        scale = float(step) / float(max(warmup_steps, 1))
    else:
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        prog = min(max(prog, 0.0), 1.0)
        scale = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
    for pg, base_lr in zip(opt.param_groups, base_lrs):
        pg["lr"] = base_lr * scale


def _extract_backbone_state(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    if "backbone_state_dict" in ckpt:
        return ckpt["backbone_state_dict"]
    if "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
        return {k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")}
    if "net" in ckpt:
        sd = ckpt["net"]
        return {k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")}
    raise KeyError("Checkpoint does not contain backbone_state_dict, model_state_dict, or net")


def save_bc_checkpoint(
    path: Path,
    model: OC2Net,
    opt: torch.optim.Optimizer,
    epoch: int,
    val_metric: float,
    best_val: float,
    args_dict: dict[str, Any],
) -> None:
    torch.save({
        "epoch": epoch,
        "val_loss": val_metric,
        "best_val": best_val,
        "model_state_dict": model.state_dict(),
        "backbone_state_dict": model.backbone.state_dict(),
        "net": model.state_dict(),  # 兼容 PPO Trainer 权重键名
        "optimizer_state_dict": opt.state_dict(),
        "config": args_dict,
    }, path)


def main() -> None:
    p = argparse.ArgumentParser(description="离线模仿学习（BC）训练 OC2Net（支持 WM 骨干热启动与多数据集 DAgger 合并）")
    p.add_argument("--dataset", type=Path, nargs="+", required=True, help="一个或多个主 Memmap 数据集目录")
    p.add_argument("--extra-dataset", type=Path, nargs="+", help="DAgger 纠偏 Memmap 目录（与主库按 --extra-ratio 混采）")
    p.add_argument("--extra-ratio", type=float, default=0.5, help="双源混采时每 batch 来自 --extra-dataset 的比例")
    p.add_argument("--fire-loss-weight", type=float, default=1.0, help="着火/焦锅/持灭火器步的额外损失倍率（如 3.0~5.0）")
    p.add_argument("--max-episodes", type=int, help="每个数据集最多加载前 N 局（冒烟测试用）")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--init-backbone", type=Path, help="从 World Model（如 wm_E7_ft/best.pt）加载 backbone_state_dict")
    p.add_argument("--init-from", type=Path, help="从已有 BC 权重加载完整 OC2Net（用于 DAgger 增量微调）")
    p.add_argument("--resume", type=Path, help="断点续训（保留优化器与轮次）")

    # 优化与调度
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone-lr-scale", type=float, default=1.0, help="骨干学习率倍率（0 = 冻结，0.3 = 差分微调）")
    p.add_argument("--freeze-backbone-epochs", type=int, default=0, help="前 N 轮冻结骨干，仅预热策略头")
    p.add_argument("--warmup-steps", type=int, default=300, help="按步线性 warmup 步数")
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.0, help="方向头 label smoothing")

    # 动作头权重（稀疏按键正例加权）
    p.add_argument("--j-pos-weight", type=float, default=2.0, help="J=1 分类正例权重")
    p.add_argument("--k-pos-weight", type=float, default=2.0, help="K=1 分类正例权重")
    p.add_argument("--l-pos-weight", type=float, default=1.5, help="L=1 分类正例权重")
    p.add_argument("--w-dir", type=float, default=1.0)
    p.add_argument("--w-j", type=float, default=1.0)
    p.add_argument("--w-k", type=float, default=1.0)
    p.add_argument("--w-l", type=float, default=0.5)

    # 数据划分与 IO
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--train-max-steps", type=int, help="每轮训练最多跑 N 步（冒烟测试用）")
    p.add_argument("--val-max-steps", type=int, help="每轮验证最多跑 N 步")
    p.add_argument("--block-size", type=int, default=4096)
    p.add_argument("--buffer-blocks", type=int, default=8)
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", choices=("none", "bf16", "fp16"), default="none")
    p.add_argument("--log-every", type=int, default=250)

    # 网络结构
    p.add_argument("--n-chefs", type=int, default=2)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=512)
    args = p.parse_args()

    init_flags = sum(x is not None for x in (args.init_backbone, args.init_from, args.resume))
    if init_flags > 1:
        p.error("--init-backbone / --init-from / --resume 至多指定一个")
    if args.extra_dataset is not None and not (0.0 < args.extra_ratio < 1.0):
        p.error("--extra-ratio 必须在 (0, 1) 之间")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 自动同步预训练 checkpoint 中的网络结构维度
    ckpt_loaded: dict[str, Any] | None = None
    src_ckpt_path = args.init_backbone or args.init_from or args.resume
    if src_ckpt_path is not None:
        ckpt_loaded = torch.load(src_ckpt_path, map_location="cpu", weights_only=False)
        src_cfg = ckpt_loaded.get("config", {})
        if "d_model" in src_cfg:
            args.d_model = int(src_cfg["d_model"])
        if "backbone_layers" in src_cfg:
            args.n_layers = int(src_cfg["backbone_layers"])
        elif "n_layers" in src_cfg:
            args.n_layers = int(src_cfg["n_layers"])
        if "n_heads" in src_cfg:
            args.n_heads = int(src_cfg["n_heads"])
        if "d_ff" in src_cfg:
            args.d_ff = int(src_cfg["d_ff"])
        if "n_chefs" in src_cfg and args.init_backbone is None:
            args.n_chefs = int(src_cfg["n_chefs"])

    t0 = time.perf_counter()
    tr_shards: list[tuple[Path, np.ndarray, list[dict[str, Any]]]] = []
    va_shards: list[tuple[Path, np.ndarray, list[dict[str, Any]]]] = []
    for ds_dir in args.dataset:
        meta = load_memmap_meta(ds_dir)
        tr_idx, va_idx, tr_eps, va_eps = split_memmap_episodes(
            meta, val_ratio=args.val_ratio, seed=args.seed, max_episodes=args.max_episodes
        )
        tr_shards.append((ds_dir, tr_idx, tr_eps))
        if len(va_idx) > 0:
            va_shards.append((ds_dir, va_idx, va_eps))

    train_store = BCMemmapStore(tr_shards)
    val_store = BCMemmapStore(va_shards) if va_shards else None
    print(
        f"Loaded {len(args.dataset)} dataset(s) in {time.perf_counter() - t0:.1f}s | "
        f"train: {len(train_store.episodes):,} eps ({len(train_store):,} steps), "
        f"val: {len(val_store.episodes) if val_store else 0:,} eps ({len(val_store) if val_store else 0:,} steps)",
        flush=True,
    )

    extra_train_store: BCMemmapStore | None = None
    extra_val_store: BCMemmapStore | None = None
    if args.extra_dataset is not None:
        ex_tr: list[tuple[Path, np.ndarray, list[dict[str, Any]]]] = []
        ex_va: list[tuple[Path, np.ndarray, list[dict[str, Any]]]] = []
        for ds_dir in args.extra_dataset:
            ex_meta = load_memmap_meta(ds_dir)
            etr_idx, eva_idx, etr_eps, eva_eps = split_memmap_episodes(
                ex_meta, val_ratio=args.val_ratio, seed=args.seed, max_episodes=args.max_episodes
            )
            ex_tr.append((ds_dir, etr_idx, etr_eps))
            if len(eva_idx) > 0:
                ex_va.append((ds_dir, eva_idx, eva_eps))
        extra_train_store = BCMemmapStore(ex_tr)
        extra_val_store = BCMemmapStore(ex_va) if ex_va else None
        print(
            f"Loaded {len(args.extra_dataset)} extra dataset(s) | "
            f"train: {len(extra_train_store.episodes):,} eps ({len(extra_train_store):,} steps), "
            f"val: {len(extra_val_store.episodes) if extra_val_store else 0:,} eps "
            f"({len(extra_val_store) if extra_val_store else 0:,} steps), "
            f"extra_ratio={args.extra_ratio:.2f}, fire_loss_weight={args.fire_loss_weight:.1f}",
            flush=True,
        )

    model = OC2Net(
        n_chefs=args.n_chefs,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
    ).to(device)

    if args.init_backbone is not None and ckpt_loaded is not None:
        bb_sd = _extract_backbone_state(ckpt_loaded)
        model.backbone.load_state_dict(bb_sd, strict=True)
        print(
            f"Initialized OC2Backbone from {args.init_backbone} "
            f"(d={args.d_model}, L={args.n_layers}, h={args.n_heads}, ff={args.d_ff})",
            flush=True,
        )
    elif args.init_from is not None and ckpt_loaded is not None:
        sd = ckpt_loaded.get("model_state_dict") or ckpt_loaded["net"]
        model.load_state_dict(sd, strict=True)
        print(f"Initialized full OC2Net from {args.init_from}", flush=True)

    n_bb = sum(x.numel() for x in model.backbone.parameters())
    n_pol = sum(x.numel() for x in model.policy_head.parameters())
    n_all = sum(x.numel() for x in model.parameters())
    print(
        f"OC2Net on {device} (amp={args.amp}, n_chefs={args.n_chefs}) | "
        f"backbone: {n_bb / 1e9:.5f}B ({n_bb:,}), policy_head: {n_pol / 1e9:.5f}B ({n_pol:,}), "
        f"total: {n_all / 1e9:.5f}B ({n_all:,})",
        flush=True,
    )

    # 参数分组（头 vs 骨干）
    bb_params = list(model.backbone.parameters())
    bb_ids = {id(x) for x in bb_params}
    head_params = [x for x in model.parameters() if id(x) not in bb_ids]

    permanently_frozen = args.backbone_lr_scale <= 0.0
    if permanently_frozen:
        for param in bb_params:
            param.requires_grad_(False)
        param_groups = [{"params": head_params, "lr": args.lr}]
        base_lrs = [args.lr]
        print("Backbone is FROZEN (backbone_lr_scale <= 0.0); training heads only.", flush=True)
    else:
        param_groups = [
            {"params": head_params, "lr": args.lr},
            {"params": bb_params, "lr": args.lr * args.backbone_lr_scale},
        ]
        base_lrs = [args.lr, args.lr * args.backbone_lr_scale]

    opt = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16" and device.type == "cuda"))

    start_epoch = 1
    best_val = float("inf")
    resumed = False
    if args.resume is not None and ckpt_loaded is not None:
        sd = ckpt_loaded.get("model_state_dict") or ckpt_loaded["net"]
        model.load_state_dict(sd, strict=True)
        if "optimizer_state_dict" in ckpt_loaded:
            opt.load_state_dict(ckpt_loaded["optimizer_state_dict"])
        start_epoch = int(ckpt_loaded.get("epoch", 0)) + 1
        best_val = float(ckpt_loaded.get("best_val", ckpt_loaded.get("val_loss", float("inf"))))
        resumed = True
        print(f"Resumed from {args.resume} at epoch {start_epoch - 1} (best_val={best_val:.4f})", flush=True)

    run_dir = args.run_dir or (
        args.resume.parent if args.resume is not None else RL_ROOT / "runs" / f"bc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    args_dict = {
        k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
        for k, v in vars(args).items()
    }
    (run_dir / "config.json").write_text(json.dumps(args_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = run_dir / "log.csv"
    append_mode = resumed and csv_path.is_file() and csv_path.stat().st_size > 0
    csv_file = csv_path.open("a" if append_mode else "w", newline="", encoding="utf-8")
    writer: csv.DictWriter | None = None
    if append_mode:
        with csv_path.open("r", encoding="utf-8") as rf:
            hdr = next(csv.reader(rf), None)
        if hdr:
            writer = csv.DictWriter(csv_file, fieldnames=hdr)

    pos_weights = (args.j_pos_weight, args.k_pos_weight, args.l_pos_weight)
    head_weights = (args.w_dir, args.w_j, args.w_k, args.w_l)
    use_prefetch = not args.no_prefetch

    if extra_train_store is not None:
        default_steps = int(round(len(extra_train_store) / max(args.extra_ratio, 1e-6)))
        steps_per_ep = args.train_max_steps or default_steps
        est_batches = max(1, steps_per_ep // args.batch_size)
    else:
        steps_per_ep = min(len(train_store), args.train_max_steps) if args.train_max_steps else len(train_store)
        est_batches = max(1, (steps_per_ep + args.batch_size - 1) // args.batch_size)
    total_opt_steps = est_batches * args.epochs
    global_step = (start_epoch - 1) * est_batches

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            t_ep = time.perf_counter()
            if not permanently_frozen:
                freeze_now = epoch <= args.freeze_backbone_epochs
                for param in bb_params:
                    param.requires_grad_(not freeze_now)
                if epoch == 1 and freeze_now:
                    print(f"Freezing backbone for warmup epochs 1..{args.freeze_backbone_epochs}", flush=True)
                elif args.freeze_backbone_epochs > 0 and epoch == args.freeze_backbone_epochs + 1:
                    print(f"Unfreezing backbone at epoch {epoch} (scale={args.backbone_lr_scale})", flush=True)

            model.train()
            tr_sums: dict[str, float] = {}
            tr_samples = 0
            n_batches = 0
            ep_seed = args.seed + epoch * 10007
            ep_rng = np.random.default_rng(ep_seed)

            if extra_train_store is not None:
                batch_iter = _iter_mixed_bc_batches(
                    train_store,
                    extra_train_store,
                    batch_size=args.batch_size,
                    extra_ratio=args.extra_ratio,
                    n_batches=est_batches,
                    device=device,
                    seed=ep_seed,
                    block_size=args.block_size,
                    buffer_blocks=args.buffer_blocks,
                    prefetch=use_prefetch,
                )
            else:
                batch_iter = train_store.iter_batches(
                    args.batch_size,
                    device=device,
                    shuffle=True,
                    rng=ep_rng,
                    block_size=args.block_size,
                    buffer_blocks=args.buffer_blocks,
                    prefetch=use_prefetch,
                    max_steps=args.train_max_steps,
                )

            for obs, act in batch_iter:
                global_step += 1
                _set_step_lr(opt, base_lrs, global_step, total_opt_steps, args.warmup_steps)

                bs = int(act.shape[0])
                present = obs["chef_mask"][:, : args.n_chefs] > 0.5
                sw = _fire_step_weights(obs, args.fire_loss_weight)
                opt.zero_grad(set_to_none=True)
                with _autocast_ctx(device, args.amp):
                    logits, _ = model(obs)
                    loss, parts = compute_bc_loss(
                        logits,
                        act,
                        present,
                        pos_weights=pos_weights,
                        head_weights=head_weights,
                        label_smoothing=args.label_smoothing,
                        sample_weights=sw,
                    )

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step()

                for k, v in parts.items():
                    tr_sums[k] = tr_sums.get(k, 0.0) + float(v.item()) * bs
                tr_samples += bs
                n_batches += 1

                if args.log_every > 0 and n_batches % args.log_every == 0:
                    dt = time.perf_counter() - t_ep
                    sps = tr_samples / max(dt, 1e-6)
                    print(
                        f"  ep {epoch:03d} [{n_batches:4d}/{est_batches}] "
                        f"loss={tr_sums['loss'] / tr_samples:.4f} nll={tr_sums['nll'] / tr_samples:.4f} | "
                        f"{sps:,.0f} steps/s ({dt:.1f}s)",
                        flush=True,
                    )

            row: dict[str, float | int] = {
                "epoch": epoch,
                "lr": opt.param_groups[0]["lr"],
                "bb_lr": opt.param_groups[1]["lr"] if len(opt.param_groups) > 1 else 0.0,
                "sec": round(time.perf_counter() - t_ep, 2),
                **{f"train_{k}": v / max(tr_samples, 1) for k, v in tr_sums.items()},
            }

            if val_store is not None:
                val_m = evaluate_bc(
                    model,
                    val_store,
                    args.batch_size,
                    device,
                    pos_weights=pos_weights,
                    head_weights=head_weights,
                    amp=args.amp,
                    max_steps=args.val_max_steps,
                    prefetch=use_prefetch,
                )
                row.update(val_m)
                val_metric = float(val_m["val_loss"])
            else:
                val_metric = float(row["train_loss"])

            if extra_val_store is not None:
                ex_m = evaluate_bc(
                    model,
                    extra_val_store,
                    args.batch_size,
                    device,
                    pos_weights=pos_weights,
                    head_weights=head_weights,
                    amp=args.amp,
                    max_steps=args.val_max_steps,
                    prefetch=use_prefetch,
                )
                for k, v in ex_m.items():
                    row[f"ex_{k}"] = v
                if val_store is not None:
                    val_metric = 0.5 * float(row["val_loss"]) + 0.5 * float(ex_m["val_loss"])
                else:
                    val_metric = float(ex_m["val_loss"])

            if writer is None:
                writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
            csv_file.flush()

            if val_metric < best_val:
                best_val = val_metric
                save_bc_checkpoint(run_dir / "best.pt", model, opt, epoch, val_metric, best_val, args_dict)
            save_bc_checkpoint(run_dir / "latest.pt", model, opt, epoch, val_metric, best_val, args_dict)

            if val_store is not None:
                msg = (
                    f"ep {epoch:03d}/{args.epochs} ({row['sec']:.1f}s) | "
                    f"tr={row['train_loss']:.4f} val={row['val_loss']:.4f} nll={row['val_nll']:.4f} | "
                    f"dir={row['dir_acc']:.2%} J_F1={row['j_f1']:.2%}(P={row['j_prec']:.1%}/R={row['j_rec']:.1%}) "
                    f"K_F1={row['k_f1']:.2%}(P={row['k_prec']:.1%}/R={row['k_rec']:.1%}) L_F1={row['l_f1']:.2%} | "
                    f"chefEx={row['chef_exact_acc']:.2%} stepEx={row['step_exact_acc']:.2%}"
                )
                if extra_val_store is not None:
                    msg += (
                        f"\n    [dagger_val] val={row['ex_val_loss']:.4f} nll={row['ex_val_nll']:.4f} | "
                        f"dir={row['ex_dir_acc']:.2%} J_F1={row['ex_j_f1']:.2%} K_F1={row['ex_k_f1']:.2%} "
                        f"L_F1={row['ex_l_f1']:.2%} | chefEx={row['ex_chef_exact_acc']:.2%} "
                        f"stepEx={row['ex_step_exact_acc']:.2%} | comb={val_metric:.4f}"
                    )
                print(msg, flush=True)
            else:
                print(f"ep {epoch:03d}/{args.epochs} ({row['sec']:.1f}s) | tr={row['train_loss']:.4f}", flush=True)
    finally:
        csv_file.close()

    print(f"Done. Best BC checkpoint saved to {run_dir / 'best.pt'} (val_loss={best_val:.4f})", flush=True)


if __name__ == "__main__":
    main()
