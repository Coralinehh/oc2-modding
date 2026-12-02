"""查看录制（游戏里按 F1 录下的数据，见 doc/rl_recording.zh-CN.md）的统计。

用法：
    uv run python scripts/inspect_recording.py                      # 人类录制和模型录制的默认目录里的所有局
    uv run python scripts/inspect_recording.py <一局的目录或录像根目录> ...
    uv run python scripts/inspect_recording.py --encode             # 再用编码器跑一遍，报告编码器的警告

每局输出：关卡、结束原因、步数、分数、交单数，每位厨师的动作分布，以及数据完整性的警告。
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np

from oc2rl.recording import Episode, episode_arrays, find_episodes, load_episode
from oc2rl.shaping import count_fires

DIRECTIONS = ["静止", "上", "右上", "右", "右下", "下", "左下", "左", "左上"]
# 人类录制（游戏写的）和模型录制（scripts/record_policy.py 写的）的默认位置
DEFAULT_ROOTS = [
    Path(os.environ.get("USERPROFILE", "~")) / "AppData/LocalLow/Team17/Overcooked2/OC2Modding/recordings",
    Path(__file__).resolve().parents[1] / "recordings",
]


def presses(held: np.ndarray) -> int:
    """按下的次数：从松开变成按住（文档 8.3 节）。第一步就按住也算一次。"""
    return int(np.sum(np.diff(np.concatenate([[0], held])) == 1))


def summarize(ep: Episode, encode: bool) -> list[str]:
    meta, first, last = ep.meta, ep.snapshots[0], ep.snapshots[-1]
    level = (meta.get("level") or first.get("level") or {}).get("name", "?")
    score0, score1 = (first.get("score") or {}), (last.get("score") or {})
    fire_steps = sum(1 for s in ep.snapshots if count_fires(s) > 0)
    out = [
        f"{ep.path.name}  {level}  来源：{ep.source}{'（' + str(meta['policy']) + '）' if meta.get('policy') else ''}"
        f"{'  训练步 ' + str(meta['trainStep']) if 'trainStep' in meta else ''}  结束：{meta.get('end')}{'（回合结束）' if ep.terminal else ''}",
        f"  {ep.n_steps} 步 = {ep.n_steps * 0.1:.1f} 秒游戏时间；分数 {score0.get('total', 0)} → {score1.get('total', 0)}，"
        f"交单 {score1.get('deliveries', 0) - score0.get('deliveries', 0)}，有火的步数 {fire_steps}",
    ]
    for k in range(ep.actions.shape[1]):
        a = ep.actions[:, k]
        idle = np.mean((a[:, 0] == 0) & (a[:, 1:].sum(1) == 0)) if ep.n_steps else 0.0
        dirs = Counter(a[:, 0].tolist())
        top = "、".join(f"{DIRECTIONS[d]} {n / ep.n_steps:.0%}" for d, n in dirs.most_common(4)) if ep.n_steps else "-"
        out.append(f"  厨师 {k + 1}：空闲 {idle:.0%}；方向 {top}；"
                   f"按下 J {presses(a[:, 1])} 次、K {presses(a[:, 2])} 次、L {presses(a[:, 3])} 次")
    warnings = list(ep.warnings)
    if encode:
        warnings += [f"编码器：{w}" for w in episode_arrays(ep)["warnings"]]
    out += [f"  ! {w}" for w in warnings[:10]]
    if len(warnings) > 10:
        out.append(f"  ! …… 共 {len(warnings)} 条警告")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="*", help="一局的目录或录像根目录；默认是人类录制和模型录制的默认位置")
    p.add_argument("--encode", action="store_true", help="用编码器跑一遍，报告编码器的警告（慢一些）")
    args = p.parse_args()

    paths = args.paths or [r for r in DEFAULT_ROOTS if r.is_dir()]
    episodes = [e for path in paths for e in find_episodes(path)]
    if not episodes:
        p.error(f"没有找到录像：{', '.join(map(str, paths or DEFAULT_ROOTS))}")
    total = 0
    for path in episodes:
        ep = load_episode(path)
        total += ep.n_steps
        print("\n".join(summarize(ep, args.encode)))
    print(f"\n共 {len(episodes)} 局，{total} 步（{total * 0.1 / 60:.1f} 分钟游戏时间）")


if __name__ == "__main__":
    main()
