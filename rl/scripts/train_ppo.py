"""在游戏上训练 PPO，可以同时驱动多个游戏实例。

用法（每个游戏都已开、mod 已装、本地双人、地图上已选生存模式）：
    uv run python scripts/train_ppo.py                           # 游戏实例列在 games.toml 里
    uv run python scripts/train_ppo.py --games lan.toml --levels 2
    uv run python scripts/train_ppo.py --resume runs/20261130_220000/latest.pt
    uv run python scripts/train_ppo.py --record-every 10           # 每个游戏每 10 局录 1 局，给 world model 攒数据

游戏实例的地址写在 TOML 文件里（格式见 games.example.toml）；没有 games.toml 时连本机 127.0.0.1:15777。
游戏所在的机器要在 OC2Modding.cfg 的 [RL] 里把 RLBridgeAddress 设为 0.0.0.0，并在防火墙放行端口。
输出在 runs/<时间>/：log.csv（每次更新一行）、ckpt_*.pt、latest.pt，录制时还有 recordings/
（格式见 doc/rl_recording.zh-CN.md 第 6 节）。Ctrl+C 会先存档再退出。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from datetime import datetime
from pathlib import Path

from oc2rl.bridge import DEFAULT_HOST, DEFAULT_PORT, load_games
from oc2rl.env import TARGET_LEVELS, make_vector_env
from oc2rl.ppo import PPOConfig, Trainer
from oc2rl.shaping import ShapingConfig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--levels", type=int, nargs="+", default=list(TARGET_LEVELS))
    p.add_argument("--games", type=Path, default=Path("games.toml"), help="游戏实例列表（TOML）")
    p.add_argument("--frames", type=int, default=6, help="每步多少帧")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--record-every", type=int, default=0,
                   help="录下训练中的对局：每个游戏每 N 局录 1 局（0 = 不录）")
    p.add_argument("--record-dir", type=Path, help="录像存到哪里（默认 <run-dir>/recordings）")
    # PPOConfig 的每个字段都能从命令行改，例如 --rollout-steps 512 --lr 1e-4 --no-shaping
    for f in dataclasses.fields(PPOConfig):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            p.add_argument(flag, type=type(f.default), default=f.default)
    args = p.parse_args()

    if args.games.exists():
        games = load_games(args.games)
    elif args.games == Path("games.toml"):
        games = [(DEFAULT_HOST, DEFAULT_PORT)]
    else:
        p.error(f"{args.games} not found")

    cfg = PPOConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(PPOConfig)})
    run_dir = args.run_dir or (args.resume.parent if args.resume else
                               Path("runs") / datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    record_dir = (args.record_dir or run_dir / "recordings") if args.record_every > 0 else None
    (run_dir / "config.json").write_text(json.dumps(
        {**dataclasses.asdict(cfg), "levels": args.levels, "games": games, "frames": args.frames,
         "record_every": args.record_every, "record_dir": str(record_dir) if record_dir else None},
        indent=2), encoding="utf-8")
    print(f"run dir: {run_dir}, device: {cfg.device}, games: {', '.join(f'{h}:{p}' for h, p in games)}")
    if record_dir is not None:
        print(f"recording 1 in {args.record_every} episodes per game -> {record_dir}")

    envs = make_vector_env(
        games,
        levels=args.levels,
        frames_per_step=args.frames,
        shaping=ShapingConfig(gamma=cfg.gamma) if cfg.shaping else None,
        max_episode_steps=cfg.max_episode_steps,
        record_dir=record_dir,
        record_every=max(args.record_every, 1),
        record_meta={"policy": "ppo", "run": str(run_dir), "deterministic": False},
    )
    try:
        Trainer(envs, cfg, run_dir, resume=args.resume, recording=record_dir is not None).train()
    finally:
        envs.close()


if __name__ == "__main__":
    main()
