"""真机评测 BC 策略（OC2Net）并可选采集在线 DAgger 纠偏数据。

用法示例：
  # 1) 纯真机评测（确定性 argmax，连 games.toml 中的所有实例，跑 10 局）
  uv run python scripts/eval_bc.py --ckpt runs/bc_E7ft_bb/best.pt --levels 2 --episodes 10 --deterministic

  # 2) 在线 DAgger 采数（执行学生策略，每步用 GoalExpertPolicy 打标并直接落盘为 Memmap，
  #    可直接传给 train_bc.py --dataset oc2_bc_fifo_memmap runs/dagger_r1_memmap 合并微调）
  uv run python scripts/eval_bc.py \
      --ckpt runs/bc_E7ft_bb/best.pt \
      --levels 2 --episodes 30 --deterministic \
      --dagger-memmap-out recordings_dagger_r1_memmap \
      --dagger-beta 0.0
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

RL_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = RL_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from oc2rl.bridge import DEFAULT_HOST, DEFAULT_PORT, load_games
from oc2rl.codes import BURNT, EXTINGUISHER
from oc2rl.env import TARGET_LEVELS, _last_step_info, make_vector_env
from oc2rl.expert import ExpertConfig, GoalExpertPolicy
from oc2rl.model import ACTION_SIZES, OC2Net, stacked_to_tensors
from oc2rl.schema import MAX_CHEFS, MAX_LOOSE, STATION_SCHEMA
from oc2rl.wm_data import MemmapWriter

_ST_ON_FIRE_IDX = STATION_SCHEMA.num_slice("on_fire").start


def load_bc_checkpoint(path: Path, device: torch.device) -> tuple[OC2Net, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    n_chefs = int(cfg.get("n_chefs", 2))
    d_model = int(cfg.get("d_model", 256))
    n_layers = int(cfg.get("n_layers", cfg.get("backbone_layers", 4)))
    n_heads = int(cfg.get("n_heads", 8))
    d_ff = int(cfg.get("d_ff", 2 * d_model))
    model = OC2Net(
        n_chefs=n_chefs,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
    ).to(device)
    sd = ckpt.get("model_state_dict") or ckpt["net"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, cfg


@torch.no_grad()
def predict_actions(
    model: OC2Net,
    obs_batch: dict[str, np.ndarray],
    device: torch.device,
    *,
    deterministic: bool = True,
    temperature: float = 1.0,
) -> np.ndarray:
    """批量推理动作，返回 [N, n_chefs * 4] int64。"""
    obs_t = stacked_to_tensors(obs_batch, device)
    logits, _ = model(obs_t)  # [N, n_chefs, 15]
    if not deterministic and temperature != 1.0:
        logits = logits / max(temperature, 1e-4)
    heads = torch.split(logits, ACTION_SIZES, dim=-1)
    parts = []
    for h in heads:
        if deterministic:
            parts.append(h.argmax(dim=-1))
        else:
            parts.append(torch.distributions.Categorical(logits=h).sample())
    acts = torch.stack(parts, dim=-1)  # [N, n_chefs, 4]
    return acts.reshape(acts.shape[0], -1).cpu().numpy().astype(np.int64)


def _resolve_games(games_arg: Path | None, host: str, port: int, parser: argparse.ArgumentParser) -> list[tuple[str, int]]:
    if games_arg is not None:
        if not games_arg.exists():
            parser.error(f"{games_arg} not found")
        return load_games(games_arg)
    for cand in (Path("games.toml"), RL_ROOT / "games.toml"):
        if cand.exists():
            return load_games(cand)
    return [(host, port)]


def _flush_dagger_episode(
    writer: MemmapWriter,
    ep_id: int,
    obs_list: list[dict[str, np.ndarray]],
    expert_act_list: list[np.ndarray],
    rew_list: list[float],
    term_list: list[bool],
    level_label: str,
) -> None:
    n_steps = len(expert_act_list)
    if n_steps <= 0:
        return
    # MemmapWriter 要求 n_frames = n_steps + 1；末尾复制最后一帧补齐（BC 只读前 n_steps 帧）
    obs_frames = obs_list + [obs_list[-1]]
    obs_stacked = {
        k: np.stack([f[k] for f in obs_frames], axis=0)
        for k in obs_frames[0]
    }
    padded_act = np.zeros((n_steps, MAX_CHEFS, 4), dtype=np.uint8)
    raw_act = np.stack(expert_act_list, axis=0)  # [T, n_chefs, 4]
    nc = min(raw_act.shape[1], MAX_CHEFS)
    padded_act[:, :nc] = raw_act[:, :nc].astype(np.uint8)

    writer.append({
        "name": f"dagger_ep_{ep_id:04d}",
        "level": level_label,
        "source": "dagger",
        "n_steps": n_steps,
        "n_frames": n_steps + 1,
        "obs": obs_stacked,
        "actions": padded_act,
        "rewards": np.asarray(rew_list, dtype=np.float32),
        "terminated": np.asarray(term_list, dtype=np.uint8),
        "loose_next_slot": np.full((n_steps, MAX_LOOSE), -1, dtype=np.int8),
        "spawn_next_slot": np.full((n_steps, MAX_CHEFS), -1, dtype=np.int8),
    })


def main() -> None:
    p = argparse.ArgumentParser(description="真机评测 BC 策略（支持在线 DAgger 专家纠偏采数）")
    p.add_argument("--ckpt", type=Path, required=True, help="train_bc.py 保存的 checkpoint（如 best.pt）")
    p.add_argument("--games", type=Path, default=None, help="games.toml（默认自动查找）")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--levels", type=int, nargs="+", default=list(TARGET_LEVELS))
    p.add_argument("--episodes", type=int, default=10, help="评测/采数总局数")
    p.add_argument("--max-steps", type=int, default=0, help="每局最大步数（0 = 打到回合自然结束）")
    p.add_argument("--frames", type=int, default=6)
    p.add_argument("--deterministic", action="store_true", help="使用 argmax 确定性动作（默认采样）")
    p.add_argument("--temperature", type=float, default=1.0, help="采样温度（非 deterministic 时生效）")
    p.add_argument("--record-dir", type=Path, default=None, help="可选：录下学生实机录像（用于可视化回放）")
    p.add_argument("--dagger-memmap-out", type=Path, default=None, help="开启 DAgger：输出专家纠偏 Memmap 目录")
    p.add_argument("--dagger-beta", type=float, default=0.0, help="DAgger 每步执行专家动作的概率（0=纯学生轨迹）")
    p.add_argument("--dagger-fire-takeover", action="store_true", help="DAgger 火灾/烧糊/持灭火器时由专家接管执行，录下完整灭火清焦恢复链路")
    p.add_argument("--dagger-selector", choices=("fifo", "random_order"), default="fifo")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    model, cfg = load_bc_checkpoint(args.ckpt, device)
    games = _resolve_games(args.games, args.host, args.port, p)
    print(
        f"Loaded BC ckpt {args.ckpt} (d={cfg.get('d_model')}, L={cfg.get('n_layers')}, h={cfg.get('n_heads')}) "
        f"on {device} | games={len(games)} | deterministic={args.deterministic}",
        flush=True,
    )

    envs = make_vector_env(
        games,
        levels=args.levels,
        frames_per_step=args.frames,
        max_episode_steps=args.max_steps or None,
        record_dir=args.record_dir,
        record_meta={"policy": "bc", "ckpt": str(args.ckpt), "deterministic": args.deterministic},
    )
    n_envs = envs.num_envs
    n_chefs = envs.single_action_space.shape[0] // 4

    use_dagger = args.dagger_memmap_out is not None
    rng = np.random.default_rng(args.seed)
    experts: list[GoalExpertPolicy] = []
    if use_dagger:
        exp_cfg = ExpertConfig(selector_mode=args.dagger_selector, tie_break_noise=0.0)
        seeds = np.random.SeedSequence(args.seed + 999).spawn(n_envs)
        experts = [GoalExpertPolicy(n_chefs, exp_cfg, np.random.default_rng(s)) for s in seeds]

    writer = MemmapWriter(args.dagger_memmap_out) if use_dagger else None
    ep_obs_buf: list[list[dict[str, np.ndarray]]] = [[] for _ in range(n_envs)]
    ep_act_buf: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
    ep_rew_buf: list[list[float]] = [[] for _ in range(n_envs)]
    ep_term_buf: list[list[bool]] = [[] for _ in range(n_envs)]

    scores: list[float] = []
    ep_steps_list: list[int] = []
    cur_steps = np.zeros(n_envs, dtype=np.int64)
    cur_score = np.zeros(n_envs, dtype=np.float64)
    agree_hits = 0
    agree_tot = 0
    t0 = time.perf_counter()

    try:
        obs, _ = envs.reset(seed=args.seed)
        while len(scores) < args.episodes:
            stu_acts = predict_actions(
                model, obs, device, deterministic=args.deterministic, temperature=args.temperature
            )
            exec_acts = stu_acts.copy()

            exp_acts_step: list[np.ndarray] | None = None
            if use_dagger:
                exp_acts_step = []
                for i in range(n_envs):
                    obs_i = {k: v[i] for k, v in obs.items()}
                    ea = experts[i](obs_i)  # [n_chefs * 4]
                    exp_acts_step.append(ea.reshape(n_chefs, 4))
                    fire_emergency = args.dagger_fire_takeover and bool(
                        (obs_i["station_nums"][:, _ST_ON_FIRE_IDX] > 0.5).any()
                        or (obs_i["station_codes"] == BURNT).any()
                        or (obs_i["chef_codes"] == EXTINGUISHER).any()
                    )
                    if fire_emergency or (args.dagger_beta > 0.0 and rng.random() < args.dagger_beta):
                        exec_acts[i] = ea
                    agree_hits += int((stu_acts[i] == ea).all())
                    agree_tot += 1

            prev_obs = obs
            obs, reward, terminated, truncated, info = envs.step(exec_acts)
            ended = terminated | truncated
            placeholder = _last_step_info(info, ended, "placeholder") > 0

            for i in range(n_envs):
                if placeholder[i]:
                    continue
                cur_steps[i] += 1
                cur_score[i] += float(reward[i])
                if use_dagger and exp_acts_step is not None:
                    ep_obs_buf[i].append({k: v[i].copy() for k, v in prev_obs.items()})
                    ep_act_buf[i].append(exp_acts_step[i].copy())
                    ep_rew_buf[i].append(float(reward[i]))
                    ep_term_buf[i].append(bool(terminated[i]))

                if ended[i]:
                    scores.append(float(cur_score[i]))
                    ep_steps_list.append(int(cur_steps[i]))
                    if writer is not None:
                        _flush_dagger_episode(
                            writer,
                            len(scores),
                            ep_obs_buf[i],
                            ep_act_buf[i],
                            ep_rew_buf[i],
                            ep_term_buf[i],
                            level_label=f"level_{args.levels[0]}",
                        )
                        ep_obs_buf[i].clear()
                        ep_act_buf[i].clear()
                        ep_rew_buf[i].clear()
                        ep_term_buf[i].clear()
                        experts[i].reset()

                    host, port = games[i]
                    extra = f" | expert_agree={agree_hits / max(agree_tot, 1):.1%}" if use_dagger else ""
                    print(
                        f"[{len(scores)}/{args.episodes}] {host}:{port}: "
                        f"{cur_steps[i]} steps, score {cur_score[i]:+.0f} ({time.perf_counter() - t0:.0f}s){extra}",
                        flush=True,
                    )
                    cur_steps[i] = 0
                    cur_score[i] = 0.0
                    if len(scores) >= args.episodes:
                        break
    finally:
        envs.close()
        if writer is not None:
            meta_p = writer.close()
            print(
                f"Saved DAgger memmap -> {meta_p.parent} "
                f"({len(writer.episodes)} eps, {writer.n_steps:,} steps)",
                flush=True,
            )

    if scores:
        print(
            f"\nSummary ({len(scores)} eps): "
            f"mean={statistics.mean(scores):.1f}, median={statistics.median(scores):.1f}, "
            f"min={min(scores):.0f}, max={max(scores):.0f}, avg_steps={statistics.mean(ep_steps_list):.0f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
