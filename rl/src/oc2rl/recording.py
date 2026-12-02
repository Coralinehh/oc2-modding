"""读取录制（OC2Modding/RLRecorder.cs，游戏里按 F1）的数据，见 doc/rl_recording.zh-CN.md。

一局一个目录：
- meta.json：关卡、每步帧数、输入模式、结束原因（end：done / stopped / left / bridge / quit / error）
- steps.jsonl.gz（没有 gzip 时是 steps.jsonl）：每个步边界一行
  {"step", "frames", "frame", "time", "actions", "snapshot"}
  actions 是从这一行的状态走到下一行用的动作，每位厨师一组 [方向, J, K, L]（文档第 8 节），
  回合结束时写的终止行为 null。

所以 n 行数据 = n 个状态、n − 1 个转移。最后一行不是终止行时（中途停止、离开关卡），
它的动作没有看到结果，丢掉。
"""

from __future__ import annotations

import gzip
import json
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .encoder import encode
from .env import _total_score, to_dict

FRAMES_PER_STEP = 6
STEP_FILES = ("steps.jsonl.gz", "steps.jsonl")


@dataclass
class Episode:
    path: Path
    meta: dict[str, Any]
    snapshots: list[dict[str, Any]]
    """T + 1 个状态（原始快照，和 F12 快照的格式相同）。"""
    actions: np.ndarray
    """[T, 厨师数, 4]：第 t 个动作把 snapshots[t] 带到 snapshots[t + 1]。"""
    terminal: bool
    """最后一个状态是回合结束（不是中途停止）。"""
    warnings: list[str] = field(default_factory=list)

    @property
    def n_steps(self) -> int:
        return len(self.actions)

    @property
    def source(self) -> str:
        """数据来源：human（F1 人类录制）或 policy（模型）。"""
        return self.meta.get("source", "unknown")


def find_episodes(root: str | Path) -> list[Path]:
    """root 本身是一局，或者 root 下面的每个子目录各是一局；按名字（开始时间）排序。"""
    root = Path(root)
    if _steps_file(root) is not None:
        return [root]
    return sorted(p for p in root.iterdir() if p.is_dir() and _steps_file(p) is not None)


def _steps_file(path: Path) -> Path | None:
    for name in STEP_FILES:
        if (path / name).is_file():
            return path / name
    return None


def _read_lines(path: Path, warnings: list[str]) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        try:
            for raw in f:
                if raw.strip():
                    yield json.loads(raw)
        except (EOFError, gzip.BadGzipFile, zlib.error, json.JSONDecodeError) as e:
            # 游戏崩溃时文件没有写完：读到哪算哪
            warnings.append(f"{path.name} 没有写完，只读到这里（{type(e).__name__}）")


def load_episode(path: str | Path) -> Episode:
    path = Path(path)
    steps = _steps_file(path)
    if steps is None:
        raise FileNotFoundError(f"{path} 里没有 {' 或 '.join(STEP_FILES)}")
    meta_path = path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    warnings: list[str] = []
    if not meta:
        warnings.append("没有 meta.json")
    elif meta.get("end") is None:
        warnings.append("meta.json 没有结束原因：录制时游戏可能崩溃了")
    lines = list(_read_lines(steps, warnings))
    if not lines:
        raise ValueError(f"{steps} 是空的")

    terminal = lines[-1].get("actions") is None
    if terminal != (meta.get("end") == "done") and meta.get("end") is not None:
        warnings.append(f"终止行和 meta 的结束原因（{meta.get('end')}）对不上")

    acts = [line.get("actions") for line in lines[:-1]]
    if any(a is None for a in acts):
        raise ValueError(f"{steps} 中间有动作为 null 的行")

    frames_per_step = meta.get("framesPerStep", FRAMES_PER_STEP)
    for prev, cur in zip(lines, lines[1:]):
        if cur.get("frames", 0) - prev.get("frames", 0) != frames_per_step:
            warnings.append(f"第 {prev.get('step')} → {cur.get('step')} 步相隔 "
                            f"{cur.get('frames', 0) - prev.get('frames', 0)} 帧，应为 {frames_per_step}")

    n_chefs = meta.get("chefs") or (len(acts[0]) if acts else 0)
    actions = np.asarray(acts, dtype=np.int64).reshape(len(acts), n_chefs, 4)
    return Episode(path=path, meta=meta, snapshots=[line["snapshot"] for line in lines],
                   actions=actions, terminal=terminal, warnings=warnings)


def episode_arrays(ep: Episode, n_chefs: int | None = None) -> dict[str, Any]:
    """用当前的编码器把一局编码成和 OC2Env 一致的数组。

    - obs：dict，每项 [T + 1, ...]，键和 OC2Env 的观测空间相同
    - actions：[T, n_chefs × 4]，和 OC2Env 的动作空间相同（默认取录像里的全部厨师）
    - rewards：[T]，分数增量（不含塑形）
    - terminated：[T]，只有回合真正结束时最后一步为真
    - warnings：编码器的警告（去重）
    """
    n_chefs = ep.actions.shape[1] if n_chefs is None else n_chefs
    encoded = [encode(s) for s in ep.snapshots]
    dicts = [to_dict(o) for o in encoded]
    obs = {key: np.stack([d[key] for d in dicts]) for key in dicts[0]}

    scores = np.array([_total_score(s) for s in ep.snapshots], dtype=np.float32)
    terminated = np.zeros(ep.n_steps, dtype=bool)
    if ep.terminal and ep.n_steps > 0:
        terminated[-1] = True

    return {
        "obs": obs,
        "actions": ep.actions[:, :n_chefs].reshape(ep.n_steps, n_chefs * 4),
        "rewards": np.diff(scores),
        "terminated": terminated,
        "warnings": sorted({w for o in encoded for w in o.warnings}),
    }
