"""录制：读取录像，以及在 Python 端录下模型（策略）的操作。见 doc/rl_recording.zh-CN.md。

录像有两个来源，格式相同：
- 人类录制：游戏里按 F1（OC2Modding/RLRecorder.cs），source = "human"
- 模型录制：RecordEpisodes 套在 OC2Env 外面，source = "policy"

一局一个目录：
- meta.json：来源、关卡、每步帧数、输入模式、结束原因
  （end：done / truncated / stopped / left / bridge / quit / error）
- steps.jsonl.gz（没有 gzip 时是 steps.jsonl）：每个步边界一行
  {"step", "frames", "frame", "time", "actions", "snapshot"}
  actions 是从这一行的状态走到下一行用的动作，每位厨师一组 [方向, J, K, L]（文档第 8 节）。

所以 n 行数据 = n 个状态、n − 1 个转移。最后一行：
- actions 为 null：前面的转移都完整（回合结束 done、截断 truncated、模型录制中途停止）
- actions 不为 null：这个动作没有看到结果（人类录制中途停止、离开关卡、掉线），读取时丢掉
是否终止（回合真正结束）只看 meta 的 end == "done"。
"""

from __future__ import annotations

import gzip
import io
import json
import zlib
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO

import gymnasium as gym
import numpy as np

from .bridge import FRAME_RATE
from .encoder import encode
from .env import _total_score, actions_to_onehot, to_dict

FORMAT = 1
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


def _read_lines_stream(stream: BinaryIO, is_gz: bool, name: str, warnings: list[str]) -> Iterator[dict[str, Any]]:
    ctx = gzip.open(stream, "rt", encoding="utf-8") if is_gz else io.TextIOWrapper(stream, encoding="utf-8")
    with ctx as f:
        try:
            for raw in f:
                if raw.strip():
                    yield json.loads(raw)
        except (EOFError, gzip.BadGzipFile, zlib.error, json.JSONDecodeError) as e:
            # 游戏崩溃时文件没有写完：读到哪算哪
            warnings.append(f"{name} 没有写完，只读到这里（{type(e).__name__}）")


def _read_lines(path: Path, warnings: list[str]) -> Iterator[dict[str, Any]]:
    with path.open("rb") as raw_f:
        yield from _read_lines_stream(raw_f, path.suffix == ".gz", path.name, warnings)


def _parse_episode(path: Path, meta: dict[str, Any], lines: list[dict[str, Any]], steps_label: str, warnings: list[str]) -> Episode:
    if not lines:
        raise ValueError(f"{steps_label} 是空的")

    end = meta.get("end")
    last_is_null = lines[-1].get("actions") is None
    # 没有结束原因时（游戏崩溃、缺 meta）按最后一行判断
    terminal = end == "done" if end is not None else last_is_null
    if end == "done" and not last_is_null:
        warnings.append("meta 说回合结束（done），但最后一行不是终止行")

    acts = [line.get("actions") for line in lines[:-1]]
    if any(a is None for a in acts):
        raise ValueError(f"{steps_label} 中间有动作为 null 的行")

    frames_per_step = meta.get("framesPerStep", FRAMES_PER_STEP)
    for prev, cur in zip(lines, lines[1:]):
        if cur.get("frames", 0) - prev.get("frames", 0) != frames_per_step:
            warnings.append(f"第 {prev.get('step')} → {cur.get('step')} 步相隔 "
                            f"{cur.get('frames', 0) - prev.get('frames', 0)} 帧，应为 {frames_per_step}")

    n_chefs = meta.get("chefs") or (len(acts[0]) if acts else 0)
    actions = np.asarray(acts, dtype=np.int64).reshape(len(acts), n_chefs, 4)
    return Episode(path=path, meta=meta, snapshots=[line["snapshot"] for line in lines],
                   actions=actions, terminal=terminal, warnings=warnings)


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
    return _parse_episode(path, meta, lines, str(steps), warnings)


def load_episode_from_bytes(
    name: str,
    steps_bytes: bytes,
    *,
    is_gz: bool = True,
    meta_bytes: bytes | None = None,
) -> Episode:
    """直接从内存字节流加载一局录像（例如从 recordings.zip 并行流式读取，无需解压碎文件）。"""
    meta = json.loads(meta_bytes.decode("utf-8")) if meta_bytes else {}
    warnings: list[str] = []
    if not meta:
        warnings.append("没有 meta.json")
    elif meta.get("end") is None:
        warnings.append("meta.json 没有结束原因：录制时游戏可能崩溃了")
    steps_name = "steps.jsonl.gz" if is_gz else "steps.jsonl"
    lines = list(_read_lines_stream(io.BytesIO(steps_bytes), is_gz, steps_name, warnings))
    return _parse_episode(Path(name), meta, lines, f"{name}/{steps_name}", warnings)


def episode_arrays(ep: Episode, n_chefs: int | None = None) -> dict[str, Any]:
    """用当前的编码器把一局编码成和 OC2Env 一致的数组。

    - obs：dict，每项 [T + 1, ...]，键和 OC2Env 的观测空间相同
    - loose_ids：[T + 1, 64] int64，每帧每个散放物品槽位的 entityId（补位为 -1），
      供 world model 训练时做跨帧槽位对齐（不进模型输入）
    - chef_held_ids：[T + 1, 4] int64，每帧每位厨师手持物品的 entityId（空手/补位为 -1），
      供 world model 对齐 held → loose 的新散放物品
    - actions：[T, n_chefs × 4]，和 OC2Env 的动作空间相同（默认取录像里的全部厨师）
    - actions_onehot：[T, n_chefs, 12] float32，同一批动作的 one-hot 编码（actions_to_onehot），
      把动作当作输入（world model、上一步动作）时用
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

    actions = ep.actions[:, :n_chefs].reshape(ep.n_steps, n_chefs * 4)
    return {
        "obs": obs,
        "loose_ids": np.stack([o.loose_ids for o in encoded]),
        "chef_held_ids": np.stack([o.chef_held_ids for o in encoded]),
        "actions": actions,
        "actions_onehot": actions_to_onehot(actions),
        "rewards": np.diff(scores),
        "terminated": terminated,
        "warnings": sorted({w for o in encoded for w in o.warnings}),
    }


# ---------- 模型录制 ----------


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _jsonable(actions: Any) -> list[list[int]]:
    """[n_chefs × 4] 或 [n_chefs, 4] 的动作 → [[方向, J, K, L], ...]。"""
    a = np.asarray(actions, dtype=np.int64).reshape(-1, 4)
    return [[int(v) for v in row] for row in a]


class EpisodeWriter:
    """写一局录像，格式和 RLRecorder.cs 相同（steps.jsonl.gz + meta.json）。"""

    def __init__(self, root: str | Path, first_snapshot: dict[str, Any], n_chefs: int,
                 frames_per_step: int, meta: dict[str, Any] | None = None):
        level = first_snapshot.get("level") or {}
        base = Path(root) / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}_level{level.get('levelId', 'X')}"
        self.dir = base
        n = 1
        while True:  # 几个进程同一毫秒开局时，目录名会撞上
            try:
                self.dir.mkdir(parents=True)
                break
            except FileExistsError:
                self.dir = base.with_name(f"{base.name}_{n}")
                n += 1
        self.frames_per_step = frames_per_step
        self.lines = 0
        self.meta: dict[str, Any] = {
            "format": FORMAT,
            "source": "policy",
            **(meta or {}),
            "startedAt": _now(),
            "framesPerStep": frames_per_step,
            "frameRate": FRAME_RATE,
            "inputMode": "policy",
            "chefs": n_chefs,
            "level": first_snapshot.get("level"),
            "end": None,
        }
        self._write_meta()
        self._file = gzip.open(self.dir / "steps.jsonl.gz", "wt", encoding="utf-8")

    def write(self, snapshot: dict[str, Any], actions: Any | None) -> None:
        """一行：这一步开始时的状态，和接下来执行的动作（None = 后面没有动作了）。"""
        line = {
            "step": self.lines,
            "frames": self.lines * self.frames_per_step,
            "frame": snapshot.get("frame"),
            "time": snapshot.get("unityTime"),
            "actions": None if actions is None else _jsonable(actions),
            "snapshot": snapshot,
        }
        self._file.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.lines += 1

    def close(self, end: str) -> None:
        self._file.close()
        self.meta.update({
            "end": end,
            "terminal": end == "done",
            "lines": self.lines,
            "transitions": max(self.lines - 1, 0),
            "endedAt": _now(),
            "file": "steps.jsonl.gz",
        })
        self._write_meta()

    def _write_meta(self) -> None:
        text = json.dumps(self.meta, ensure_ascii=False, indent=2)
        (self.dir / "meta.json").write_text(text, encoding="utf-8")


class RecordEpisodes(gym.Wrapper):
    """把 OC2Env 的每一局录成和人类录制格式相同的录像（source = "policy"）。

    要套在最外层（TimeLimit 外面），才能看到截断。快照从 env.unwrapped.last_snapshot 读：
    和环境在同一个进程里，不经过 info。

    - every：每 every 局录 1 局（只数真正开始了的局，加载中的占位不算）；1 = 每局都录
    - meta：写进 meta.json 的额外信息，例如 {"policy": "random"}
    - live_meta：会变的额外信息，在每局开始时写进 meta，例如训练时的训练步数。主进程用
      envs.set_attr("live_meta", {...}) 更新（向量环境把它设到最外层的这个 wrapper 上）

    一局的结束方式（meta 的 end）：
      done       回合结束；最后一行是终止状态，actions 为 null
      truncated  TimeLimit 截断；最后一行 actions 为 null，前面的转移都完整
      stopped    还没结束就 close()；同上
      left       还没结束就又调了 reset()；同上
      error      掉线、通信出错、离开了厨房；最后一个动作没有看到结果，留在最后一行，读取时丢掉
    """

    def __init__(self, env: gym.Env, root: str | Path, every: int = 1, meta: dict[str, Any] | None = None):
        super().__init__(env)
        if every < 1:
            raise ValueError("every must be >= 1")
        self.root = Path(root)
        self.every = every
        self.extra_meta = dict(meta or {})
        self.live_meta: dict[str, Any] = {}
        self.started = 0  # 真正开始了的局数
        self.writer: EpisodeWriter | None = None
        self.finished: deque[EpisodeWriter] = deque(maxlen=100)  # 最近录完的局（无限录制时不一直涨）
        self._pending: dict[str, Any] | None = None  # 已经记下、还没执行动作的状态

    def reset(self, **kwargs):
        self._finish("left")
        obs, info = self.env.reset(**kwargs)
        if not info.get("placeholder"):
            if self.started % self.every == 0:
                base = self.env.unwrapped
                self._pending = base.last_snapshot
                self.writer = EpisodeWriter(self.root, self._pending, base.n_chefs, base.frames_per_step,
                                            {**self.extra_meta, **self.live_meta})
            self.started += 1
        return obs, info

    def step(self, action):
        try:
            obs, reward, terminated, truncated, info = self.env.step(action)
        except BaseException:
            self._finish("error", unseen_action=action)
            raise
        if self.writer is not None:
            snapshot = self.env.unwrapped.last_snapshot
            if info.get("placeholder") or snapshot is self._pending:
                # 掉线（容错模式的占位数据），或者没拿到新快照（离开了厨房）：这个动作没有结果
                self._finish("error", unseen_action=action)
            else:
                self.writer.write(self._pending, action)
                self._pending = snapshot
                if terminated:
                    self._finish("done")
                elif truncated:
                    self._finish("truncated")
        return obs, reward, terminated, truncated, info

    def close(self):
        self._finish("stopped")
        super().close()

    def _finish(self, end: str, unseen_action: Any | None = None) -> None:
        if self.writer is None:
            return
        self.writer.write(self._pending, unseen_action)
        self.writer.close(end)
        self.finished.append(self.writer)
        self.writer, self._pending = None, None
