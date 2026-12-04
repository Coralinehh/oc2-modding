"""用离线录像训练单步 World Model（OC2Backbone + OC2Dynamics + OC2Decoder）。

用法示例：
    uv run python scripts/train_wm.py
    uv run python scripts/train_wm.py --recordings recordings runs/20261203_010745/recordings --cache runs/wm_cache.pt
    uv run python scripts/train_wm.py --epochs 40 --batch-size 256 --dyn-layers 2 --n-heads 4

默认自动扫描 rl/recordings、rl/runs/*/recordings 以及人类默认录制目录（如存在）。
输出到 runs/wm_<时间>/：config.json、log.csv、latest.pt、best.pt（含 backbone_state_dict，可直接迁移给 OC2Net）。
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from oc2rl.schema import CHEF_SCHEMA, STATION_SCHEMA
from oc2rl.wm_data import WMTransitionStore, load_encoded_episodes, split_episodes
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


@torch.no_grad()
def evaluate(
    model: OC2WorldModel,
    store: WMTransitionStore,
    batch_size: int,
    device: torch.device,
    loss_cfg: LossConfig,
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

    for obs, act, tgt in store.iter_batches(batch_size, device=device, shuffle=False):
        _, parts, pred = model.compute_loss(obs, act, tgt, cfg=loss_cfg)
        for k, v in parts.items():
            sum_losses[k] = sum_losses.get(k, 0.0) + float(v.item())
        n_batches += 1

        cm = obs["chef_mask"] > 0.5
        if cm.any():
            pos_err_sum += float((pred.chef_cont[..., _CONT_POS_SL] - tgt["next_chef_nums"][..., _CHEF_POS]).abs()[cm].mean(-1).sum().item())
            vel_err_sum += float((pred.chef_cont[..., _CONT_VEL_SL] - tgt["next_chef_nums"][..., _CHEF_VEL]).abs()[cm].mean(-1).sum().item())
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
        r_abs = (pred.reward - tgt["reward"]).abs()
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


def save_checkpoint(path: Path, model: OC2WorldModel, opt: torch.optim.Optimizer, epoch: int, val_loss: float, args_dict: dict) -> None:
    torch.save({
        "epoch": epoch,
        "val_loss": val_loss,
        "model_state_dict": model.state_dict(),
        "backbone_state_dict": model.backbone.state_dict(),  # 可直接加载到 OC2Net.backbone
        "optimizer_state_dict": opt.state_dict(),
        "config": args_dict,
    }, path)


def main() -> None:
    p = argparse.ArgumentParser(description="离线训练 OC2WorldModel")
    p.add_argument("--recordings", type=Path, nargs="*", help="录像目录列表（默认自动扫描本仓库与人类录制目录）")
    p.add_argument("--cache", type=Path, help="预编码缓存文件（.pt），二次启动秒加载")
    p.add_argument("--max-episodes", type=int, help="最多加载前 N 局（冒烟测试用）")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # 网络结构
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--backbone-layers", type=int, default=4)
    p.add_argument("--dyn-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=256)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    roots = args.recordings or default_recording_roots()
    if not roots and not (args.cache is not None and args.cache.is_file()):
        p.error("未找到任何录像目录，请通过 --recordings 指定录像目录，或通过 --cache 指定已有的缓存文件")

    t0 = time.perf_counter()
    episodes = load_encoded_episodes(roots, cache_path=args.cache, max_episodes=args.max_episodes)
    if not episodes:
        p.error(f"录像目录里没有有效对局：{roots}")
    train_eps, val_eps = split_episodes(episodes, val_ratio=args.val_ratio, seed=args.seed)
    train_store = WMTransitionStore(train_eps)
    val_store = WMTransitionStore(val_eps) if val_eps else None
    print(
        f"Loaded {len(episodes)} episodes in {time.perf_counter() - t0:.1f}s | "
        f"train: {len(train_eps)} eps ({len(train_store)} steps), "
        f"val: {len(val_eps)} eps ({len(val_store) if val_store else 0} steps)"
    )

    model = OC2WorldModel(
        d_model=args.d_model,
        backbone_layers=args.backbone_layers,
        dyn_layers=args.dyn_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
    ).to(device)
    n_bb = sum(x.numel() for x in model.backbone.parameters())
    n_all = sum(x.numel() for x in model.parameters())
    print(f"OC2WorldModel on {device} | backbone: {n_bb:,} params, total: {n_all:,} params")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    loss_cfg = LossConfig()

    run_dir = args.run_dir or (RL_ROOT / "runs" / f"wm_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    args_dict = {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items()}
    args_dict["loss_cfg"] = dataclasses.asdict(loss_cfg)
    (run_dir / "config.json").write_text(json.dumps(args_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_file = (run_dir / "log.csv").open("w", newline="", encoding="utf-8")
    writer: csv.DictWriter | None = None
    best_val = float("inf")
    rng = np.random.default_rng(args.seed)

    try:
        for epoch in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            train_sums: dict[str, float] = {}
            n_batches = 0
            for obs, act, tgt in train_store.iter_batches(args.batch_size, device=device, shuffle=True, rng=rng):
                opt.zero_grad(set_to_none=True)
                loss, parts, _ = model.compute_loss(obs, act, tgt, cfg=loss_cfg)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                for k, v in parts.items():
                    train_sums[k] = train_sums.get(k, 0.0) + float(v.item())
                n_batches += 1
            sched.step()

            row: dict[str, float | int] = {
                "epoch": epoch,
                "lr": opt.param_groups[0]["lr"],
                "sec": round(time.perf_counter() - t_ep, 2),
                **{f"train_{k}": v / max(n_batches, 1) for k, v in train_sums.items()},
            }
            if val_store is not None:
                row.update(evaluate(model, val_store, args.batch_size, device, loss_cfg))
                val_metric = float(row["val_total"])
            else:
                val_metric = float(row["train_total"])

            if writer is None:
                writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
            csv_file.flush()

            save_checkpoint(run_dir / "latest.pt", model, opt, epoch, val_metric, args_dict)
            if val_metric < best_val:
                best_val = val_metric
                save_checkpoint(run_dir / "best.pt", model, opt, epoch, val_metric, args_dict)

            if val_store is not None:
                print(
                    f"ep {epoch:03d}/{args.epochs} ({row['sec']:.1f}s) | "
                    f"train={row['train_total']:.4f} val={row['val_total']:.4f} | "
                    f"posMAE={row['chef_pos_mae']:.3f} velMAE={row['chef_vel_mae']:.3f} "
                    f"cChg={row['chef_item_chg_acc']:.2%} sChg={row['st_item_chg_acc']:.2%} "
                    f"jkF1={row['jk_f1']:.2%} spF1={row['spawn_f1']:.2%} rMAE={row['reward_mae']:.3f}"
                )
            else:
                print(f"ep {epoch:03d}/{args.epochs} ({row['sec']:.1f}s) | train={row['train_total']:.4f}")
    finally:
        csv_file.close()
    print(f"Done. Best checkpoint saved to {run_dir / 'best.pt'} (val_total={best_val:.4f})")


if __name__ == "__main__":
    main()
