"""用离线录像或大规模 Memmap 数据集训练单步 World Model（OC2Backbone + OC2Dynamics + OC2Decoder）。

用法示例：
    # 小数据集（直接读录像 / .pt 缓存）
    uv run python scripts/train_wm.py --cache runs/wm_cache.pt --epochs 40 --batch-size 256

    # 千万步大规模 Memmap 数据集（单卡 H100 + bf16）
    python scripts/train_wm.py --dataset /path/to/oc2_wm_memmap --amp bf16 --batch-size 1024 --epochs 15

    # 多卡 DDP（例如 4×H100）
    torchrun --nproc_per_node=4 scripts/train_wm.py --dataset /path/to/oc2_wm_memmap --amp bf16 --batch-size 1024 --epochs 15

    # 断点续训
    python scripts/train_wm.py --dataset /path/to/oc2_wm_memmap --resume runs/wm_exp/latest.pt --epochs 25

输出到 --run-dir（默认 runs/wm_<时间>/）：config.json、log.csv、latest.pt、best.pt（含 backbone_state_dict，可直接迁移给 OC2Net）。
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import nullcontext
import csv
import dataclasses
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from oc2rl.schema import CHEF_SCHEMA, STATION_SCHEMA
from oc2rl.wm_data import (
    WMMemmapStore,
    WMTransitionStore,
    load_encoded_episodes,
    load_memmap_meta,
    split_episodes,
    split_memmap_episodes,
)
from oc2rl.world_model import (
    _CHEF_CODE_IDX,
    _ST_CODE_IDX,
    _ST_J_SLICE,
    _ST_K_SLICE,
    LossConfig,
    OC2WorldModel,
)

RL_ROOT = Path(__file__).resolve().parents[1]
HUMAN_RECORDINGS = Path(os.environ.get("USERPROFILE", "~")) / "AppData/LocalLow/Team17/Overcooked2/OC2Modding/recordings"

_CHEF_POS = CHEF_SCHEMA.num_slice("pos")
_CHEF_VEL = CHEF_SCHEMA.num_slice("vel")
# 在 chef_cont（前 10 维为 pos(2), facing(2), vel(2), j_rel(2), k_rel(2)）里的偏移
_CONT_POS_SL = slice(0, 2)
_CONT_VEL_SL = slice(4, 6)


def default_recording_roots() -> list[Path]:
    roots: list[Path] = []
    if (RL_ROOT / "recordings").is_dir():
        roots.append(RL_ROOT / "recordings")
    runs_dir = RL_ROOT / "runs"
    if runs_dir.is_dir():
        for sub in sorted(runs_dir.glob("*/recordings")):
            if sub.is_dir():
                roots.append(sub)
    if HUMAN_RECORDINGS.is_dir():
        roots.append(HUMAN_RECORDINGS)
    return roots


def _autocast_ctx(device: torch.device, amp: str):
    if amp == "none" or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def evaluate(
    model: OC2WorldModel,
    store: WMTransitionStore | WMMemmapStore,
    batch_size: int,
    device: torch.device,
    loss_cfg: LossConfig,
    *,
    amp: str = "none",
    max_steps: int | None = None,
    prefetch: bool = True,
) -> dict[str, float]:
    """在验证集上计算分项损失与可读物理指标。"""
    model.eval()
    sum_losses: dict[str, float] = {}
    n_batches = 0

    pos_err_sum, vel_err_sum, chef_cnt = 0.0, 0.0, 0.0
    c_chg_hit, c_chg_tot = 0.0, 0.0
    s_chg_hit, s_chg_tot = 0.0, 0.0
    jk_tp, jk_fp, jk_fn = 0.0, 0.0, 0.0
    sp_tp, sp_fp, sp_fn = 0.0, 0.0, 0.0
    r_err_sum, r_cnt = 0.0, 0.0
    r_nz_err_sum, r_nz_cnt = 0.0, 0.0

    for obs, act, tgt in store.iter_batches(
        batch_size, device=device, shuffle=False, max_steps=max_steps, prefetch=prefetch
    ):
        with _autocast_ctx(device, amp):
            pred, _ = model(obs, act)
            _, parts = model.loss_from_pred(pred, obs, tgt, cfg=loss_cfg)
        for k, v in parts.items():
            sum_losses[k] = sum_losses.get(k, 0.0) + float(v.float().item())
        n_batches += 1

        cm = obs["chef_mask"] > 0.5
        if cm.any():
            pos_err_sum += float((pred.chef_cont.float()[..., _CONT_POS_SL] - tgt["next_chef_nums"][..., _CHEF_POS]).abs()[cm].mean(-1).sum().item())
            vel_err_sum += float((pred.chef_cont.float()[..., _CONT_VEL_SL] - tgt["next_chef_nums"][..., _CHEF_VEL]).abs()[cm].mean(-1).sum().item())
            chef_cnt += float(cm.sum().item())

        # 厨师手持物品发生变化的步的编码完全命中率
        prev_cc = obs["chef_codes"][..., _CHEF_CODE_IDX]
        next_cc = tgt["next_chef_codes"][..., _CHEF_CODE_IDX]
        c_chg = cm & (prev_cc != next_cc).any(dim=-1)
        if c_chg.any():
            c_hit = (pred.chef_code_logits.argmax(-1) == next_cc).all(dim=-1)
            c_chg_hit += float((c_hit & c_chg).sum().item())
            c_chg_tot += float(c_chg.sum().item())

        # 工作台物品发生变化的步的编码完全命中率
        sm = obs["station_mask"] > 0.5
        prev_sc = obs["station_codes"][..., _ST_CODE_IDX]
        next_sc = tgt["next_station_codes"][..., _ST_CODE_IDX]
        s_chg = sm & (prev_sc != next_sc).any(dim=-1)
        if s_chg.any():
            s_hit = (pred.station_code_logits.argmax(-1) == next_sc).all(dim=-1)
            s_chg_hit += float((s_hit & s_chg).sum().item())
            s_chg_tot += float(s_chg.sum().item())

        # 工作台 J/K 目标边 F1
        st_pair = sm.unsqueeze(-1) & cm.unsqueeze(1)
        for logits, true_f in (
            (pred.st_j_logits, tgt["next_station_nums"][..., _ST_J_SLICE] > 0.5),
            (pred.st_k_logits, tgt["next_station_nums"][..., _ST_K_SLICE] > 0.5),
        ):
            p_on = (logits > 0.0) & st_pair
            t_on = true_f & st_pair
            jk_tp += float((p_on & t_on).sum().item())
            jk_fp += float((p_on & ~t_on).sum().item())
            jk_fn += float((~p_on & t_on).sum().item())

        # 厨师释放散放物品 F1
        sp_p = (pred.spawn_logit > 0.0) & cm
        sp_t = (tgt["spawn_mask"] > 0.5) & cm
        sp_tp += float((sp_p & sp_t).sum().item())
        sp_fp += float((sp_p & ~sp_t).sum().item())
        sp_fn += float((~sp_p & sp_t).sum().item())

        # 奖励 MAE（全量 & 非零步）
        r_abs = (pred.reward.float() - tgt["reward"]).abs()
        r_err_sum += float(r_abs.sum().item())
        r_cnt += float(r_abs.numel())
        nz = tgt["reward"].abs() > 1e-4
        if nz.any():
            r_nz_err_sum += float(r_abs[nz].sum().item())
            r_nz_cnt += float(nz.sum().item())

    metrics = {f"val_{k}": v / max(n_batches, 1) for k, v in sum_losses.items()}
    metrics["chef_pos_mae"] = pos_err_sum / max(chef_cnt, 1.0)
    metrics["chef_vel_mae"] = vel_err_sum / max(chef_cnt, 1.0)
    metrics["chef_item_chg_acc"] = c_chg_hit / max(c_chg_tot, 1.0) if c_chg_tot > 0 else float("nan")
    metrics["st_item_chg_acc"] = s_chg_hit / max(s_chg_tot, 1.0) if s_chg_tot > 0 else float("nan")
    metrics["jk_f1"] = (2 * jk_tp) / max(2 * jk_tp + jk_fp + jk_fn, 1.0)
    metrics["spawn_f1"] = (2 * sp_tp) / max(2 * sp_tp + sp_fp + sp_fn, 1.0)
    metrics["reward_mae"] = r_err_sum / max(r_cnt, 1.0)
    metrics["reward_nz_mae"] = r_nz_err_sum / max(r_nz_cnt, 1.0) if r_nz_cnt > 0 else float("nan")
    return metrics


def save_checkpoint(
    path: Path,
    model: OC2WorldModel,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    val_loss: float,
    best_val: float,
    args_dict: dict,
) -> None:
    torch.save({
        "epoch": epoch,
        "val_loss": val_loss,
        "best_val": best_val,
        "model_state_dict": model.state_dict(),
        "backbone_state_dict": model.backbone.state_dict(),  # 可直接加载到 OC2Net.backbone
        "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": sched.state_dict(),
        "config": args_dict,
    }, path)


def _init_distributed(device_arg: str) -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        use_cuda = torch.cuda.is_available() and device_arg.startswith("cuda")
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend)
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_arg)
    return rank, local_rank, world_size, device


def _concat_batches(
    b1: tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]],
    b2: tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]],
) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
    obs = {k: torch.cat([b1[0][k], b2[0][k]], dim=0) for k in b1[0]}
    act = torch.cat([b1[1], b2[1]], dim=0)
    tgt = {k: torch.cat([b1[2][k], b2[2][k]], dim=0) for k in b1[2]}
    return obs, act, tgt


def _iter_mixed_batches(
    base_store: WMTransitionStore | WMMemmapStore,
    extra_store: WMTransitionStore | WMMemmapStore,
    *,
    batch_size: int,
    extra_ratio: float,
    n_batches: int,
    device: torch.device,
    seed: int,
    block_size: int,
    buffer_blocks: int,
    rank: int,
    world_size: int,
    prefetch: bool,
) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]]:
    """按固定比例从主库（防遗忘重放）与增广库（补盲数据）各抽一批拼成单个 batch。"""
    extra_bs = max(1, min(batch_size - 1, int(round(batch_size * extra_ratio))))
    base_bs = batch_size - extra_bs

    def _cycle(store: WMTransitionStore | WMMemmapStore, bs: int, salt: int):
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
                rank=rank,
                world_size=world_size,
                prefetch=prefetch,
            )
            cycle_idx += 1

    it_base = _cycle(base_store, base_bs, 0)
    it_extra = _cycle(extra_store, extra_bs, 7919)
    try:
        for _ in range(n_batches):
            yield _concat_batches(next(it_base), next(it_extra))
    finally:
        it_base.close()
        it_extra.close()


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


def main() -> None:
    p = argparse.ArgumentParser(description="离线训练 OC2WorldModel（支持 Memmap / bf16 / DDP / 续训 / 双源微调）")
    p.add_argument("--dataset", type=Path, help="Memmap 只读数据集目录（由 build_wm_dataset.py 生成）")
    p.add_argument("--extra-dataset", type=Path, help="微调增广 Memmap 数据集目录（与 --dataset 按比例混采）")
    p.add_argument("--extra-ratio", type=float, default=0.5, help="双源混采时每个 batch 来自 --extra-dataset 的比例")
    p.add_argument("--recordings", type=Path, nargs="*", help="录像目录列表（未传 --dataset 时使用）")
    p.add_argument("--cache", type=Path, help="小数据集预编码缓存文件（.pt）")
    p.add_argument("--max-episodes", type=int, help="最多加载前 N 局（冒烟测试用）")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--resume", type=Path, help="从 checkpoint（如 latest.pt）断点续训（保留优化器与轮次）")
    p.add_argument("--init-from", type=Path, help="仅从预训练 checkpoint 加载模型权重做微调（重置优化器与学习率）")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256, help="单卡 batch size（DDP 下全局 batch = batch-size × GPU 数）")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone-lr-scale", type=float, default=1.0, help="微调时 backbone 相对 lr 的缩放倍率（如 0.3）")
    p.add_argument("--warmup-steps", type=int, default=0, help="按步线性 warmup 步数（>0 时启用按步余弦退火）")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--val-max-steps", type=int, help="每轮验证最多抽前 N 步（千万步数据集加速验证用）")
    p.add_argument("--train-max-steps", type=int, help="每轮训练最多跑 N 步（快速冒烟用）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", choices=("none", "bf16", "fp16"), default="none", help="混合精度：H100 推荐 bf16")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=500, help="每 N 个训练 batch 打印一次进度（0 = 关闭）")
    p.add_argument("--block-size", type=int, default=4096, help="Memmap 顺序读取每块连续步数")
    p.add_argument("--buffer-blocks", type=int, default=8, help="Memmap 内存混洗缓冲池块数")
    p.add_argument("--no-prefetch", action="store_true", help="关闭 Memmap 后台线程预取")
    # 网络结构
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--backbone-layers", type=int, default=4)
    p.add_argument("--dyn-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=256)
    args = p.parse_args()

    if args.resume is not None and args.init_from is not None:
        p.error("--resume 与 --init-from 不能同时指定")
    if args.extra_dataset is not None and not (0.0 < args.extra_ratio < 1.0):
        p.error("--extra-ratio 必须在 (0, 1) 之间")

    rank, local_rank, world_size, device = _init_distributed(args.device)
    is_main = rank == 0

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    t0 = time.perf_counter()
    if args.dataset is not None:
        meta = load_memmap_meta(args.dataset)
        train_idx, val_idx, train_eps_m, val_eps_m = split_memmap_episodes(
            meta, val_ratio=args.val_ratio, seed=args.seed, max_episodes=args.max_episodes
        )
        train_store: WMTransitionStore | WMMemmapStore = WMMemmapStore(args.dataset, train_idx, train_eps_m)
        val_store: WMTransitionStore | WMMemmapStore | None = (
            WMMemmapStore(args.dataset, val_idx, val_eps_m) if len(val_idx) > 0 else None
        )
        n_total_eps = len(train_eps_m) + len(val_eps_m)
        n_train_eps, n_val_eps = len(train_eps_m), len(val_eps_m)
    else:
        roots = args.recordings or default_recording_roots()
        if not roots and not (args.cache is not None and args.cache.is_file()):
            p.error("未找到任何录像目录，请通过 --dataset、--recordings 或 --cache 指定数据源")
        episodes = load_encoded_episodes(roots, cache_path=args.cache, max_episodes=args.max_episodes)
        if not episodes:
            p.error(f"录像目录里没有有效对局：{roots}")
        train_eps, val_eps = split_episodes(episodes, val_ratio=args.val_ratio, seed=args.seed)
        train_store = WMTransitionStore(train_eps)
        val_store = WMTransitionStore(val_eps) if val_eps else None
        n_total_eps = len(episodes)
        n_train_eps, n_val_eps = len(train_eps), len(val_eps)

    if is_main:
        print(
            f"Loaded {n_total_eps:,} episodes in {time.perf_counter() - t0:.1f}s | "
            f"train: {n_train_eps:,} eps ({len(train_store):,} steps), "
            f"val: {n_val_eps:,} eps ({len(val_store) if val_store else 0:,} steps)",
            flush=True,
        )

    extra_train_store: WMMemmapStore | None = None
    extra_val_store: WMMemmapStore | None = None
    if args.extra_dataset is not None:
        ex_meta = load_memmap_meta(args.extra_dataset)
        ex_tr_idx, ex_va_idx, ex_tr_eps, ex_va_eps = split_memmap_episodes(
            ex_meta, val_ratio=args.val_ratio, seed=args.seed, max_episodes=args.max_episodes
        )
        extra_train_store = WMMemmapStore(args.extra_dataset, ex_tr_idx, ex_tr_eps)
        extra_val_store = WMMemmapStore(args.extra_dataset, ex_va_idx, ex_va_eps) if len(ex_va_idx) > 0 else None
        if is_main:
            print(
                f"Loaded extra dataset ({args.extra_dataset.name}): "
                f"train {len(ex_tr_eps):,} eps ({len(extra_train_store):,} steps), "
                f"val {len(ex_va_eps):,} eps ({len(extra_val_store) if extra_val_store else 0:,} steps), "
                f"extra_ratio={args.extra_ratio:.2f}",
                flush=True,
            )

    if args.init_from is not None:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        init_cfg = init_ckpt.get("config", {})
        for k in ("d_model", "backbone_layers", "dyn_layers", "n_heads", "d_ff"):
            if k in init_cfg:
                setattr(args, k, int(init_cfg[k]))
    else:
        init_ckpt = None

    raw_model = OC2WorldModel(
        d_model=args.d_model,
        backbone_layers=args.backbone_layers,
        dyn_layers=args.dyn_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
    ).to(device)

    if init_ckpt is not None:
        raw_model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
        if is_main:
            print(
                f"Initialized weights from {args.init_from} "
                f"(src epoch={init_ckpt.get('epoch')}, src val={init_ckpt.get('val_loss')})",
                flush=True,
            )

    if is_main:
        n_bb = sum(x.numel() for x in raw_model.backbone.parameters())
        n_all = sum(x.numel() for x in raw_model.parameters())
        print(
            f"OC2WorldModel on {device} (world_size={world_size}, amp={args.amp}) | "
            f"backbone: {n_bb / 1e9:.5f}B ({n_bb:,}), total: {n_all / 1e9:.5f}B ({n_all:,})",
            flush=True,
        )

    model: torch.nn.Module = (
        DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None)
        if world_size > 1
        else raw_model
    )

    if abs(args.backbone_lr_scale - 1.0) > 1e-6:
        bb_params = list(raw_model.backbone.parameters())
        bb_ids = {id(p) for p in bb_params}
        head_params = [p for p in raw_model.parameters() if id(p) not in bb_ids]
        param_groups = [
            {"params": head_params, "lr": args.lr},
            {"params": bb_params, "lr": args.lr * args.backbone_lr_scale},
        ]
        base_lrs = [args.lr, args.lr * args.backbone_lr_scale]
        opt = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    else:
        base_lrs = [args.lr]
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16" and device.type == "cuda"))
    loss_cfg = LossConfig()

    start_epoch = 1
    best_val = float("inf")
    resumed = False
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            sched.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float(ckpt.get("best_val", ckpt.get("val_loss", float("inf"))))
        resumed = True
        if is_main:
            print(f"Resumed from {args.resume} at epoch {start_epoch - 1} (best_val={best_val:.4f})", flush=True)

    run_dir = args.run_dir or (args.resume.parent if args.resume is not None else RL_ROOT / "runs" / f"wm_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    args_dict = {
        k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
        for k, v in vars(args).items()
    }
    args_dict["world_size"] = world_size
    args_dict["loss_cfg"] = dataclasses.asdict(loss_cfg)

    csv_file = None
    writer: csv.DictWriter | None = None
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(args_dict, indent=2, ensure_ascii=False), encoding="utf-8")
        csv_path = run_dir / "log.csv"
        append_mode = resumed and csv_path.is_file() and csv_path.stat().st_size > 0
        csv_file = csv_path.open("a" if append_mode else "w", newline="", encoding="utf-8")
        if append_mode:
            with csv_path.open("r", encoding="utf-8") as rf:
                header = next(csv.reader(rf), None)
            if header:
                writer = csv.DictWriter(csv_file, fieldnames=header)

    use_prefetch = not args.no_prefetch
    if extra_train_store is not None:
        default_steps = int(round(len(extra_train_store) / max(args.extra_ratio, 1e-6)))
        target_steps = args.train_max_steps or default_steps
        est_batches = max(1, target_steps // (args.batch_size * world_size))
    else:
        est_batches = max(1, (min(len(train_store), args.train_max_steps) if args.train_max_steps else len(train_store)) // (args.batch_size * world_size))

    use_step_sched = args.warmup_steps > 0
    total_opt_steps = est_batches * args.epochs
    global_opt_step = (start_epoch - 1) * est_batches

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            train_sums: dict[str, float] = {}
            n_batches = 0
            # 各 DDP rank 使用相同 epoch 种子做全局块打乱，再按 rank 切分不相交子集
            ep_seed = args.seed + epoch * 10007
            ep_rng = np.random.default_rng(ep_seed)

            if extra_train_store is not None:
                batch_iter = _iter_mixed_batches(
                    train_store,
                    extra_train_store,
                    batch_size=args.batch_size,
                    extra_ratio=args.extra_ratio,
                    n_batches=est_batches,
                    device=device,
                    seed=ep_seed,
                    block_size=args.block_size,
                    buffer_blocks=args.buffer_blocks,
                    rank=rank,
                    world_size=world_size,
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
                    rank=rank,
                    world_size=world_size,
                    prefetch=use_prefetch,
                    max_steps=args.train_max_steps,
                )

            for obs, act, tgt in batch_iter:
                if use_step_sched:
                    global_opt_step += 1
                    _set_step_lr(opt, base_lrs, global_opt_step, total_opt_steps, args.warmup_steps)
                opt.zero_grad(set_to_none=True)
                with _autocast_ctx(device, args.amp):
                    pred, _ = model(obs, act)
                    loss, parts = raw_model.loss_from_pred(pred, obs, tgt, cfg=loss_cfg)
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
                    train_sums[k] = train_sums.get(k, 0.0) + float(v.detach().float().item())
                n_batches += 1

                if is_main and args.log_every > 0 and n_batches % args.log_every == 0:
                    dt = time.perf_counter() - t_ep
                    steps_done = n_batches * args.batch_size * world_size
                    sps = steps_done / max(dt, 1e-6)
                    avg_tot = train_sums["total"] / n_batches
                    print(
                        f"  ep {epoch:03d} [{n_batches:5d}/{est_batches}] "
                        f"loss={avg_tot:.4f} | {sps:,.0f} steps/s ({dt:.1f}s)",
                        flush=True,
                    )

            if not use_step_sched:
                sched.step()

            # 汇总跨卡训练损失
            if world_size > 1:
                keys = sorted(train_sums.keys())
                vec = torch.tensor([train_sums[k] for k in keys] + [float(n_batches)], device=device, dtype=torch.float64)
                dist.all_reduce(vec, op=dist.ReduceOp.SUM)
                denom = max(float(vec[-1].item()), 1.0)
                train_avg = {k: float(vec[i].item()) / denom for i, k in enumerate(keys)}
            else:
                train_avg = {k: v / max(n_batches, 1) for k, v in train_sums.items()}

            if is_main:
                row: dict[str, float | int] = {
                    "epoch": epoch,
                    "lr": opt.param_groups[0]["lr"],
                    "sec": round(time.perf_counter() - t_ep, 2),
                    **{f"train_{k}": v for k, v in train_avg.items()},
                }
                if val_store is not None:
                    row.update(
                        evaluate(
                            raw_model,
                            val_store,
                            args.batch_size,
                            device,
                            loss_cfg,
                            amp=args.amp,
                            max_steps=args.val_max_steps,
                            prefetch=use_prefetch,
                        )
                    )
                    val_metric = float(row["val_total"])
                else:
                    val_metric = float(row["train_total"])

                if extra_val_store is not None:
                    ex_m = evaluate(
                        raw_model,
                        extra_val_store,
                        args.batch_size,
                        device,
                        loss_cfg,
                        amp=args.amp,
                        max_steps=args.val_max_steps,
                        prefetch=use_prefetch,
                    )
                    for k, v in ex_m.items():
                        row[f"ex_{k}"] = v
                    if val_store is not None:
                        val_metric = 0.5 * float(row["val_total"]) + 0.5 * float(ex_m["val_total"])
                    else:
                        val_metric = float(ex_m["val_total"])

                if writer is None:
                    writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                csv_file.flush()

                if val_metric < best_val:
                    best_val = val_metric
                    save_checkpoint(run_dir / "best.pt", raw_model, opt, sched, epoch, val_metric, best_val, args_dict)
                save_checkpoint(run_dir / "latest.pt", raw_model, opt, sched, epoch, val_metric, best_val, args_dict)

                if val_store is not None:
                    msg = (
                        f"ep {epoch:03d}/{args.epochs} ({row['sec']:.1f}s) | "
                        f"train={row['train_total']:.4f} val={row['val_total']:.4f} | "
                        f"posMAE={row['chef_pos_mae']:.3f} velMAE={row['chef_vel_mae']:.3f} "
                        f"cChg={row['chef_item_chg_acc']:.2%} sChg={row['st_item_chg_acc']:.2%} "
                        f"jkF1={row['jk_f1']:.2%} spF1={row['spawn_f1']:.2%} "
                        f"rMAE={row['reward_mae']:.3f} rNZ={row['reward_nz_mae']:.3f}"
                    )
                    if extra_val_store is not None:
                        msg += (
                            f"\n    [extra_val] val={row['ex_val_total']:.4f} | "
                            f"posMAE={row['ex_chef_pos_mae']:.3f} velMAE={row['ex_chef_vel_mae']:.3f} "
                            f"cChg={row['ex_chef_item_chg_acc']:.2%} sChg={row['ex_st_item_chg_acc']:.2%} "
                            f"jkF1={row['ex_jk_f1']:.2%} spF1={row['ex_spawn_f1']:.2%} "
                            f"rMAE={row['ex_reward_mae']:.3f} rNZ={row['ex_reward_nz_mae']:.3f} "
                            f"| comb={val_metric:.4f}"
                        )
                    print(msg, flush=True)
                else:
                    print(f"ep {epoch:03d}/{args.epochs} ({row['sec']:.1f}s) | train={row['train_total']:.4f}", flush=True)

            if world_size > 1:
                dist.barrier()
    finally:
        if csv_file is not None:
            csv_file.close()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()

    if is_main:
        print(f"Done. Best checkpoint saved to {run_dir / 'best.pt'} (val_total={best_val:.4f})", flush=True)


if __name__ == "__main__":
    main()
