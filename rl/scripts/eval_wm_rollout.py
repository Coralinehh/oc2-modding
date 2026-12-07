"""多步开环推演（Open-Loop Rollout）保真度评测脚本。

从验证集整局中抽取连续窗口 [t, t+H]，只在第 0 步提供真实观测 O_t，
后续 H 步仅提供真实动作序列 (A_t, ..., A_{t+H-1})，循环调用 wm.predict_next()
把模型自身预测的 Ô_{t+k} 喂回下一步，逐 k=1..H 统计物理与交互误差累积曲线，
并与“全程原地不动（Persistence）”基线对比。

用法示例：
    python scripts/eval_wm_rollout.py \
        --dataset /path/to/oc2_wm_memmap \
        --checkpoints runs/wm_E5_d256/best.pt runs/wm_E2_dyn4/best.pt \
        --horizon 15 --n-episodes 128 --windows-per-ep 16 --amp bf16
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor

from oc2rl.schema import CHEF_SCHEMA, STATION_SCHEMA
from oc2rl.wm_data import (
    WMMemmapStore,
    _actions_uint8_to_onehot,
    load_memmap_meta,
    split_memmap_episodes,
)
from oc2rl.world_model import (
    _CHEF_CODE_IDX,
    _ST_CODE_IDX,
    _ST_J_SLICE,
    _ST_K_SLICE,
    OC2WorldModel,
)

_CHEF_POS = CHEF_SCHEMA.num_slice("pos")
_CHEF_VEL = CHEF_SCHEMA.num_slice("vel")


def _autocast(device: torch.device, amp: str):
    if amp == "none" or device.type != "cuda":
        return nullcontext()
    return torch.amp.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)


def sample_val_windows(
    store: WMMemmapStore,
    val_eps: list[dict[str, Any]],
    *,
    horizon: int,
    n_episodes: int,
    windows_per_ep: int,
    seed: int,
) -> dict[str, Any]:
    """从验证集抽 n_episodes 局，每局整段顺序读出后切 windows_per_ep 个连续窗口。

    返回内存中打包好的：
    - obs_seq: dict[k, np.ndarray [N, H+1, ...]]
    - act_seq: np.ndarray [N, H, 4, 12] float32
    - rew_seq: np.ndarray [N, H] float32
    """
    eligible = [e for e in val_eps if e["n_steps"] >= horizon]
    if not eligible:
        raise ValueError(f"验证集中没有长度 >= {horizon} 的对局")
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(eligible), size=min(n_episodes, len(eligible)), replace=False)
    chosen_eps = [eligible[int(i)] for i in sorted(chosen_idx)]

    # 顺序并发读每局数据（避免共享存储随机寻道）
    def _load_ep(ep: dict[str, Any]) -> dict[str, Any]:
        fs, fe = ep["frame_start"], ep["frame_start"] + ep["n_steps"] + 1
        ss, se = ep["step_start"], ep["step_start"] + ep["n_steps"]
        frames = {k: np.asarray(v[fs:fe]) for k, v in store.frames.items()}
        acts_u8 = np.asarray(store.actions[ss:se])
        rews = np.asarray(store.rewards[ss:se])
        return {"n_steps": ep["n_steps"], "frames": frames, "actions": acts_u8, "rewards": rews}

    with ThreadPoolExecutor(max_workers=8) as ex:
        loaded = list(ex.map(_load_ep, chosen_eps))

    obs_keys = list(store.frames.keys())
    obs_lists: dict[str, list[np.ndarray]] = {k: [] for k in obs_keys}
    act_list: list[np.ndarray] = []
    rew_list: list[np.ndarray] = []

    for ep_data in loaded:
        max_start = ep_data["n_steps"] - horizon
        k_win = min(windows_per_ep, max_start + 1)
        starts = rng.choice(max_start + 1, size=k_win, replace=False)
        frames = ep_data["frames"]
        acts_oh_ep = _actions_uint8_to_onehot(ep_data["actions"], frames["chef_mask"][:-1])
        rews_ep = ep_data["rewards"]
        for s in starts:
            s_i = int(s)
            for k in obs_keys:
                obs_lists[k].append(frames[k][s_i : s_i + horizon + 1])
            act_list.append(acts_oh_ep[s_i : s_i + horizon])
            rew_list.append(rews_ep[s_i : s_i + horizon])

    return {
        "n_windows": len(rew_list),
        "n_episodes": len(chosen_eps),
        "obs_seq": {k: np.stack(v, axis=0) for k, v in obs_lists.items()},
        "act_seq": np.stack(act_list, axis=0),
        "rew_seq": np.stack(rew_list, axis=0),
    }


def _new_accum(horizon: int) -> list[dict[str, float]]:
    return [
        {
            "pos_err": 0.0, "vel_err": 0.0, "chef_cnt": 0.0,
            "c_hit": 0.0, "c_chg_hit": 0.0, "c_chg_tot": 0.0,
            "s_hit": 0.0, "s_cnt": 0.0, "s_chg_hit": 0.0, "s_chg_tot": 0.0,
            "jk_tp": 0.0, "jk_fp": 0.0, "jk_fn": 0.0,
            "lo_cnt_err": 0.0, "n_win": 0.0,
            "crew_err": 0.0, "crew_nz_err": 0.0, "crew_nz_cnt": 0.0,
        }
        for _ in range(horizon)
    ]


def _update_step_stats(
    acc: dict[str, float],
    obs_pred: dict[str, Tensor],
    obs_true: dict[str, Tensor],
    obs_start: dict[str, Tensor],
    cum_r_pred: Tensor,
    cum_r_true: Tensor,
) -> None:
    b = obs_true["global_nums"].shape[0]
    cm = obs_true["chef_mask"] > 0.5
    sm = obs_true["station_mask"] > 0.5

    if cm.any():
        acc["pos_err"] += float((obs_pred["chef_nums"][..., _CHEF_POS] - obs_true["chef_nums"][..., _CHEF_POS]).abs()[cm].mean(-1).sum().item())
        acc["vel_err"] += float((obs_pred["chef_nums"][..., _CHEF_VEL] - obs_true["chef_nums"][..., _CHEF_VEL]).abs()[cm].mean(-1).sum().item())
        acc["chef_cnt"] += float(cm.sum().item())

        p_cc = obs_pred["chef_codes"][..., _CHEF_CODE_IDX]
        t_cc = obs_true["chef_codes"][..., _CHEF_CODE_IDX]
        s_cc = obs_start["chef_codes"][..., _CHEF_CODE_IDX]
        c_eq = (p_cc == t_cc).all(dim=-1)
        acc["c_hit"] += float((c_eq & cm).sum().item())
        c_chg = cm & (t_cc != s_cc).any(dim=-1)
        if c_chg.any():
            acc["c_chg_hit"] += float((c_eq & c_chg).sum().item())
            acc["c_chg_tot"] += float(c_chg.sum().item())

    if sm.any():
        p_sc = obs_pred["station_codes"][..., _ST_CODE_IDX]
        t_sc = obs_true["station_codes"][..., _ST_CODE_IDX]
        s_sc = obs_start["station_codes"][..., _ST_CODE_IDX]
        s_eq = (p_sc == t_sc).all(dim=-1)
        acc["s_hit"] += float((s_eq & sm).sum().item())
        acc["s_cnt"] += float(sm.sum().item())
        s_chg = sm & (t_sc != s_sc).any(dim=-1)
        if s_chg.any():
            acc["s_chg_hit"] += float((s_eq & s_chg).sum().item())
            acc["s_chg_tot"] += float(s_chg.sum().item())

    st_pair = sm.unsqueeze(-1) & cm.unsqueeze(1)
    for sl in (_ST_J_SLICE, _ST_K_SLICE):
        p_on = (obs_pred["station_nums"][..., sl] > 0.5) & st_pair
        t_on = (obs_true["station_nums"][..., sl] > 0.5) & st_pair
        acc["jk_tp"] += float((p_on & t_on).sum().item())
        acc["jk_fp"] += float((p_on & ~t_on).sum().item())
        acc["jk_fn"] += float((~p_on & t_on).sum().item())

    acc["lo_cnt_err"] += float((obs_pred["loose_mask"].sum(-1) - obs_true["loose_mask"].sum(-1)).abs().sum().item())
    acc["n_win"] += float(b)

    r_err = (cum_r_pred - cum_r_true).abs()
    acc["crew_err"] += float(r_err.sum().item())
    nz = cum_r_true.abs() > 1e-4
    if nz.any():
        acc["crew_nz_err"] += float(r_err[nz].sum().item())
        acc["crew_nz_cnt"] += float(nz.sum().item())


def _finalize(accs: list[dict[str, float]]) -> list[dict[str, float]]:
    out = []
    for k, a in enumerate(accs, start=1):
        out.append({
            "step": k,
            "pos_mae": a["pos_err"] / max(a["chef_cnt"], 1.0),
            "vel_mae": a["vel_err"] / max(a["chef_cnt"], 1.0),
            "chef_item_acc": a["c_hit"] / max(a["chef_cnt"], 1.0),
            "chef_chg_acc": a["c_chg_hit"] / a["c_chg_tot"] if a["c_chg_tot"] > 0 else float("nan"),
            "st_item_acc": a["s_hit"] / max(a["s_cnt"], 1.0),
            "st_chg_acc": a["s_chg_hit"] / a["s_chg_tot"] if a["s_chg_tot"] > 0 else float("nan"),
            "jk_f1": (2 * a["jk_tp"]) / max(2 * a["jk_tp"] + a["jk_fp"] + a["jk_fn"], 1.0),
            "loose_cnt_mae": a["lo_cnt_err"] / max(a["n_win"], 1.0),
            "cum_rew_mae": a["crew_err"] / max(a["n_win"], 1.0),
            "cum_rew_nz_mae": a["crew_nz_err"] / a["crew_nz_cnt"] if a["crew_nz_cnt"] > 0 else float("nan"),
            "nz_windows": int(a["crew_nz_cnt"]),
        })
    return out


@torch.no_grad()
def evaluate_rollout(
    model: OC2WorldModel | None,
    windows: dict[str, Any],
    *,
    horizon: int,
    batch_size: int,
    device: torch.device,
    amp: str,
) -> list[dict[str, float]]:
    """model=None 时评测 Persistence 基线（全程输出 O_t 与 r=0）。"""
    if model is not None:
        model.eval()
    accs = _new_accum(horizon)
    n_win = windows["n_windows"]
    obs_seq = windows["obs_seq"]
    act_seq = windows["act_seq"]
    rew_seq = windows["rew_seq"]

    def _slice_obs(s: int, e: int, t: int) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for k, arr in obs_seq.items():
            x = torch.from_numpy(np.ascontiguousarray(arr[s:e, t]))
            out[k] = (x.long() if k.endswith("_codes") else x.float()).to(device, non_blocking=True)
        return out

    for s in range(0, n_win, batch_size):
        e = min(s + batch_size, n_win)
        obs_start = _slice_obs(s, e, 0)
        obs_cur = {k: v.clone() for k, v in obs_start.items()}
        acts = torch.from_numpy(np.ascontiguousarray(act_seq[s:e])).float().to(device, non_blocking=True)
        rews = torch.from_numpy(np.ascontiguousarray(rew_seq[s:e])).float().to(device, non_blocking=True)

        cum_r_pred = torch.zeros(e - s, device=device, dtype=torch.float32)
        cum_r_true = torch.zeros(e - s, device=device, dtype=torch.float32)

        for k in range(horizon):
            if model is not None:
                with _autocast(device, amp):
                    obs_cur, pred_r, _ = model.predict_next(obs_cur, acts[:, k])
                # predict_next 数值统一保持 float32 以便跨步累积精确
                obs_cur = {key: (val if key.endswith("_codes") else val.float()) for key, val in obs_cur.items()}
                cum_r_pred = cum_r_pred + pred_r.float()
            obs_true = _slice_obs(s, e, k + 1)
            cum_r_true = cum_r_true + rews[:, k]
            _update_step_stats(accs[k], obs_cur, obs_true, obs_start, cum_r_pred, cum_r_true)

    return _finalize(accs)


def load_wm_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[OC2WorldModel, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = OC2WorldModel(
        d_model=int(cfg["d_model"]),
        backbone_layers=int(cfg["backbone_layers"]),
        dyn_layers=int(cfg["dyn_layers"]),
        n_heads=int(cfg["n_heads"]),
        d_ff=int(cfg["d_ff"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, cfg


def print_table(label: str, rows: list[dict[str, float]], show_steps: list[int]) -> None:
    print(f"\n=== {label} ===")
    hdr = f"{'k':>3s} | {'posMAE':>6s} {'velMAE':>6s} | {'cItem':>6s} {'cChg':>6s} {'sChg':>6s} | {'jkF1':>6s} {'loCnt':>5s} | {'cRew':>6s} {'cRewNZ':>7s} (nNZ)"
    print(hdr)
    print("-" * len(hdr))
    by_k = {r["step"]: r for r in rows}
    for k in show_steps:
        r = by_k[k]
        def pct(v: float) -> str:
            return "   nan" if v != v else f"{v * 100:5.1f}%"
        def dec(v: float, w: int = 6) -> str:
            return " " * (w - 3) + "nan" if v != v else f"{v:{w}.3f}"
        print(
            f"{k:3d} | {r['pos_mae']:6.3f} {r['vel_mae']:6.3f} | "
            f"{pct(r['chef_item_acc'])} {pct(r['chef_chg_acc'])} {pct(r['st_chg_acc'])} | "
            f"{pct(r['jk_f1'])} {r['loose_cnt_mae']:5.2f} | "
            f"{dec(r['cum_rew_mae'])} {dec(r['cum_rew_nz_mae'], 7)} ({r['nz_windows']})"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="评测 OC2WorldModel 多步开环推演误差")
    p.add_argument("--dataset", type=Path, required=True, help="Memmap 数据集目录")
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True, help="待评测的 best.pt 路径列表")
    p.add_argument("--horizon", type=int, default=15, help="最大开环推演步数 H（1 步 = 0.1s）")
    p.add_argument("--n-episodes", type=int, default=128, help="从验证集抽多少局")
    p.add_argument("--windows-per-ep", type=int, default=16, help="每局抽多少个窗口")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, help="可选：保存全部评测曲线到 JSON")
    args = p.parse_args()

    device = torch.device(args.device)
    t0 = time.perf_counter()
    meta = load_memmap_meta(args.dataset)
    _, val_idx, _, val_eps = split_memmap_episodes(meta, val_ratio=args.val_ratio, seed=args.seed)
    val_store = WMMemmapStore(args.dataset, val_idx, val_eps)
    windows = sample_val_windows(
        val_store,
        val_eps,
        horizon=args.horizon,
        n_episodes=args.n_episodes,
        windows_per_ep=args.windows_per_ep,
        seed=args.seed + 999,
    )
    print(
        f"Sampled {windows['n_windows']} windows ({windows['n_episodes']} val eps, H={args.horizon}) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    show_steps = [k for k in (1, 2, 3, 5, 8, 10, 15, 20) if k <= args.horizon]
    if args.horizon not in show_steps:
        show_steps.append(args.horizon)

    all_results: dict[str, Any] = {
        "horizon": args.horizon,
        "n_windows": windows["n_windows"],
        "n_episodes": windows["n_episodes"],
        "models": {},
    }

    base_rows = evaluate_rollout(None, windows, horizon=args.horizon, batch_size=args.batch_size, device=device, amp="none")
    all_results["models"]["persistence_baseline"] = base_rows
    print_table("Persistence Baseline (猜全程不动)", base_rows, show_steps)

    for ckpt_p in args.checkpoints:
        t1 = time.perf_counter()
        model, cfg = load_wm_checkpoint(ckpt_p, device)
        label = f"{ckpt_p.parent.name} (d={cfg['d_model']},bb={cfg['backbone_layers']},dyn={cfg['dyn_layers']},h={cfg['n_heads']})"
        rows = evaluate_rollout(model, windows, horizon=args.horizon, batch_size=args.batch_size, device=device, amp=args.amp)
        all_results["models"][ckpt_p.parent.name] = {"config": cfg, "rows": rows}
        print_table(f"{label} [{time.perf_counter() - t1:.1f}s]", rows, show_steps)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON curves -> {args.out}")


if __name__ == "__main__":
    main()
