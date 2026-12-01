"""在真游戏上验证按步推进：随机动作跑若干步，检查帧数和游戏时间是否严格对齐。

用法（游戏已开、mod 已装、本地双人、在地图或关卡里都行）：
    uv run python scripts/smoke_bridge.py --level 2 --steps 600
    uv run python scripts/smoke_bridge.py --levels 2 3 7 --episodes 3 --steps 200   # 测试切关和重开
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from oc2rl.bridge import FRAME_RATE
from oc2rl.env import OC2Env


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--levels", type=int, nargs="+", default=[2])
    p.add_argument("--level", type=int, help="同 --levels 只给一个")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--steps", type=int, default=600, help="每局最多多少步（0 = 跑到回合结束）")
    p.add_argument("--frames", type=int, default=6)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=15777)
    p.add_argument("--still", action="store_true", help="不动，只检查时间推进")
    args = p.parse_args()
    levels = [args.level] if args.level is not None else args.levels

    env = OC2Env(levels=levels, frames_per_step=args.frames, host=args.host, port=args.port)
    dt = args.frames / FRAME_RATE
    try:
        for ep in range(args.episodes):
            level = levels[ep % len(levels)]
            t0 = time.perf_counter()
            obs, info = env.reset(options={"level": level})
            print(f"[ep {ep}] level {level} ready in {time.perf_counter() - t0:.1f}s "
                  f"(frame {info['frame']}, warnings {len(info['warnings'])})")

            last_frame, last_time = info["frame"], info["time"]
            bad_frames = bad_time = warn_steps = 0
            total = 0.0
            steps = 0
            t0 = time.perf_counter()
            while args.steps == 0 or steps < args.steps:
                action = np.zeros_like(env.action_space.nvec) if args.still else env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                steps += 1
                total += reward
                if info["frame"] - last_frame != args.frames:
                    bad_frames += 1
                if abs(info["time"] - last_time - dt) > 1e-3:
                    bad_time += 1
                if info["warnings"]:
                    warn_steps += 1
                    if warn_steps <= 3:
                        print(f"  step {steps} warnings: {info['warnings']}")
                if reward:
                    print(f"  step {steps}: reward {reward:+.0f}, score {info['score']}")
                last_frame, last_time = info["frame"], info["time"]
                if terminated:
                    print(f"  round over at step {steps}")
                    break

            wall = time.perf_counter() - t0
            game_s = steps * dt
            print(f"[ep {ep}] {steps} steps, {game_s:.1f}s game time in {wall:.1f}s real "
                  f"({steps / wall:.0f} steps/s, {game_s / wall:.1f}x real time); "
                  f"reward {total:+.0f}; frame mismatches {bad_frames}, time mismatches {bad_time}, "
                  f"steps with warnings {warn_steps}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
