"""录下策略在真游戏上的操作，格式和人类录制（F1）相同，见 doc/rl_recording.zh-CN.md 第 6 节。

目前只有随机策略。可以同时驱动多个游戏（和训练一样用 games.toml），每个游戏在自己的子进程里录。

用法（游戏已开、mod 已装、本地双人、在地图上选好生存模式）：
    uv run python scripts/record_policy.py --episodes 6                      # games.toml 里的所有游戏；没有就用本机 15777
    uv run python scripts/record_policy.py --games lan.toml --episodes 30
    uv run python scripts/record_policy.py --levels 7 --episodes 3 --max-steps 600
    uv run python scripts/record_policy.py --episodes 0                      # 不限局数，按 Ctrl+C 停

按 Ctrl+C：走完当前这一步再停，每个游戏上正在录的局以 stopped 结束（转移都完整，照样能用）；
再按一次强制退出（正在录的局可能写不完）。

每局的关卡从 --levels 里随机选。录像存到 rl/recordings/（--out 可改），用 scripts/inspect_recording.py 查看。
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path

import numpy as np

from oc2rl.bridge import DEFAULT_HOST, DEFAULT_PORT, load_games
from oc2rl.collect import EpisodeSummary, StickyRandomPolicy, collect
from oc2rl.env import TARGET_LEVELS, make_vector_env

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "recordings"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=Path, default=Path("games.toml"), help="游戏实例列表（TOML，格式见 games.example.toml）")
    p.add_argument("--host", default=DEFAULT_HOST, help="没有 games.toml 时连这个游戏")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--levels", type=int, nargs="+", default=list(TARGET_LEVELS), help="每局从这些关卡里随机选")
    p.add_argument("--episodes", type=int, default=3, help="一共录多少局完整的（所有游戏加起来）；0 = 不限，按 Ctrl+C 停")
    p.add_argument("--max-steps", type=int, default=0, help="每局最多多少步，到了就截断（0 = 打到回合结束）")
    p.add_argument("--hold", type=float, default=5.0, help="随机动作平均保持几步（1 = 每步都重新采样）")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--frames", type=int, default=6, help="每步帧数")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    if args.games.exists():
        games = load_games(args.games)
    elif args.games == Path("games.toml"):
        games = [(args.host, args.port)]
    else:
        p.error(f"{args.games} not found")
    print(f"games: {', '.join(f'{h}:{port}' for h, port in games)}; recordings -> {args.out}", flush=True)

    envs = make_vector_env(
        games,
        levels=args.levels,
        frames_per_step=args.frames,
        max_episode_steps=args.max_steps or None,
        record_dir=args.out,
        record_meta={"policy": "random", "hold": args.hold, "seed": args.seed},
        ignore_interrupt=True,  # 子进程忽略 Ctrl+C，由主进程决定什么时候停，见下面
    )
    n_chefs = envs.single_action_space.shape[0] // 4
    seeds = np.random.SeedSequence(args.seed).spawn(len(games))
    policies = [StickyRandomPolicy(n_chefs, args.hold, np.random.default_rng(s)) for s in seeds]

    t0 = time.perf_counter()
    total = f"/{args.episodes}" if args.episodes > 0 else ""

    def report(ep: EpisodeSummary, count: int) -> None:
        host, port = games[ep.env]
        print(f"[{count}{total}] {host}:{port}: {ep.steps} steps, score {ep.score:+.0f}, {ep.end} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # 收集放在子线程里，主线程只等 Ctrl+C。Ctrl+C 只打断主线程：如果在主线程里收集，它会打断
    # “等子进程回复”的系统调用，Windows 上的 multiprocessing 不重试，直接抛 InterruptedError。
    stop = threading.Event()
    result: dict[str, object] = {}

    def run() -> None:
        try:
            result["done"] = collect(envs, policies, args.episodes, seed=args.seed, on_episode=report,
                                     should_stop=stop.is_set)
        except BaseException as e:  # 交给主线程重新抛出
            result["error"] = e
        finally:
            envs.close()  # 每个游戏上没打完的局以 stopped 结束

    worker = threading.Thread(target=run, name="collect", daemon=True)
    worker.start()
    try:
        _wait(worker)
    except KeyboardInterrupt:
        stop.set()
        print("stopping after this step (Ctrl+C again to force)...", flush=True)
        try:
            _wait(worker)
        except KeyboardInterrupt:
            # 强制退出：不等收尾。子进程发现管道断了也会退出，正在录的局可能写不完
            print("forced exit", flush=True)
            os._exit(130)

    if "error" in result:
        raise result["error"]  # type: ignore[misc]
    done: list[EpisodeSummary] = result["done"]  # type: ignore[assignment]
    steps = sum(ep.steps for ep in done)
    wall = time.perf_counter() - t0
    print(f"{len(done)} episodes, {steps} steps in {wall:.0f}s ({steps / wall:.0f} steps/s)")


def _wait(thread: threading.Thread) -> None:
    """等线程结束；用短超时轮询，Ctrl+C 能及时在主线程里抛出 KeyboardInterrupt。"""
    while thread.is_alive():
        thread.join(0.2)

if __name__ == "__main__":
    main()
