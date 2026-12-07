"""录下策略在真游戏上的操作，格式和人类录制（F1）相同，见 doc/rl_recording.zh-CN.md 第 6 节。

支持两类内置策略：
- ``random``：带保持步数的随机探索策略（StickyRandomPolicy）
- ``expert``：目标条件化双厨师规则专家（GoalExpertPolicy，上层随机选目标菜品 + 底层快速并行执行）

可以同时驱动多个游戏（和训练一样用 games.toml），每个游戏在自己的子进程里录。

用法（游戏已开、mod 已装、本地双人、在地图上选好生存模式）：
    uv run python scripts/record_policy.py --policy expert --levels 2 --episodes 20
    uv run python scripts/record_policy.py --policy expert --selector mixed --serve-delay-max 20 --episodes 50
    uv run python scripts/record_policy.py --games lan.toml --policy expert --episodes 30
    uv run python scripts/record_policy.py --policy random --episodes 6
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
from oc2rl.expert import ExpertConfig, GoalExpertPolicy

RL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = RL_ROOT / "recordings"
DEFAULT_GAMES = RL_ROOT / "games.toml"


def _resolve_games(games_arg: Path | None, host: str, port: int, parser: argparse.ArgumentParser) -> tuple[list[tuple[str, int]], Path | None]:
    if games_arg is not None:
        if not games_arg.exists():
            parser.error(f"{games_arg} not found")
        return load_games(games_arg), games_arg
    for cand in (Path("games.toml"), DEFAULT_GAMES):
        if cand.exists():
            return load_games(cand), cand
    return [(host, port)], None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=Path, default=None, help="游戏实例列表（默认自动查找 ./games.toml 或 rl/games.toml）")
    p.add_argument("--host", default=DEFAULT_HOST, help="没有 games.toml 时连这个游戏")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--levels", type=int, nargs="+", default=list(TARGET_LEVELS), help="每局从这些关卡里随机选")
    p.add_argument("--episodes", type=int, default=3, help="一共录多少局完整的（所有游戏加起来）；0 = 不限，按 Ctrl+C 停")
    p.add_argument("--max-steps", type=int, default=0, help="每局最多多少步，到了就截断（0 = 打到回合结束）")
    p.add_argument("--policy", choices=("random", "expert"), default="random", help="策略类型：random 或 expert")
    p.add_argument("--hold", type=float, default=5.0, help="random 策略：随机动作平均保持几步")
    p.add_argument(
        "--selector",
        choices=("random_order", "fifo", "random_recipe", "mixed"),
        default="random_order",
        help="expert 策略上层目标选择模式（默认 random_order）",
    )
    p.add_argument("--serve-delay-max", type=int, default=0, help="expert 策略交付前随机等待上限步数（拉宽小费分布）")
    p.add_argument("--wrong-dish-prob", type=float, default=0.0, help="random_recipe/mixed 模式下造非当前订单菜的概率")
    p.add_argument("--burn-pot-prob", type=float, default=0.0, help="每新下一锅时故意放任烧糊起火的概率（用于补充灭火/清焦数据）")
    p.add_argument("--action-noise", type=float, default=0.0, help="expert 策略单步探索扰动概率（DAgger 纠偏覆盖）")
    p.add_argument("--tie-break-noise", type=float, default=0.25, help="expert 策略厨师/台面距离打平噪声（格）")
    p.add_argument("--no-lookahead", action="store_true", help="关闭空闲厨师超前预煮/预切")
    p.add_argument("--no-dash", action="store_true", help="关闭长直道冲刺（L）")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--frames", type=int, default=6, help="每步帧数")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    games, games_src = _resolve_games(args.games, args.host, args.port, p)
    src_label = f" (from {games_src})" if games_src is not None else " (from --host/--port)"
    print(f"games: {', '.join(f'{h}:{port}' for h, port in games)}{src_label}; policy={args.policy}; recordings -> {args.out}", flush=True)

    if args.policy == "expert":
        expert_cfg = ExpertConfig(
            selector_mode=args.selector,
            tie_break_noise=args.tie_break_noise,
            serve_delay_range=(0, max(0, args.serve_delay_max)),
            wrong_dish_prob=args.wrong_dish_prob,
            burn_pot_prob=args.burn_pot_prob,
            action_noise_prob=args.action_noise,
            pipeline_lookahead=not args.no_lookahead,
            use_dash=not args.no_dash,
        )
        record_meta: dict[str, object] = {
            "policy": f"expert_{args.selector}",
            "selector_mode": args.selector,
            "serve_delay_max": args.serve_delay_max,
            "wrong_dish_prob": args.wrong_dish_prob,
            "burn_pot_prob": args.burn_pot_prob,
            "action_noise": args.action_noise,
            "seed": args.seed,
        }
    else:
        expert_cfg = None
        record_meta = {"policy": "random", "hold": args.hold, "seed": args.seed}

    envs = make_vector_env(
        games,
        levels=args.levels,
        frames_per_step=args.frames,
        max_episode_steps=args.max_steps or None,
        record_dir=args.out,
        record_meta=record_meta,
        ignore_interrupt=True,  # 子进程忽略 Ctrl+C，由主进程决定什么时候停，见下面
    )
    n_chefs = envs.single_action_space.shape[0] // 4
    seeds = np.random.SeedSequence(args.seed).spawn(len(games))
    if expert_cfg is not None:
        policies = [GoalExpertPolicy(n_chefs, expert_cfg, np.random.default_rng(s)) for s in seeds]
    else:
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
