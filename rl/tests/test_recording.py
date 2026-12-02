"""录制的读取和编码（doc/rl_recording.zh-CN.md）。录像是用 fixture 快照拼出来的，格式和 RLRecorder.cs 的输出一致。"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from oc2rl.env import observation_space
from oc2rl.recording import episode_arrays, find_episodes, load_episode

FIXTURES = Path(__file__).parent / "fixtures"
# 寿司 1-3 的连续几份快照，分数依次是同一局里的
SNAPSHOTS = [json.loads((FIXTURES / f"sushi_1_3_2p_{t}.json").read_text(encoding="utf-8"))
             for t in ("164845_620", "164848_822", "164855_222", "164901_561")]


def write_episode(path: Path, actions: list, end: str | None, gz: bool = True,
                  frames_step: int = 6, meta: bool = True) -> Path:
    """actions[i] 是第 i 行的动作（None = 终止行）；行数 = len(actions)。"""
    path.mkdir(parents=True)
    lines = [json.dumps({"step": i, "frames": i * frames_step, "frame": 1000 + i * frames_step, "time": i * 0.1,
                         "actions": a, "snapshot": SNAPSHOTS[i]}) for i, a in enumerate(actions)]
    text = "\n".join(lines) + "\n"
    if gz:
        (path / "steps.jsonl.gz").write_bytes(gzip.compress(text.encode("utf-8")))
    else:
        (path / "steps.jsonl").write_text(text, encoding="utf-8")
    if meta:
        (path / "meta.json").write_text(json.dumps({
            "source": "human", "framesPerStep": 6, "chefs": 2, "inputMode": "quantized", "end": end,
            "level": SNAPSHOTS[0]["level"]}), encoding="utf-8")
    return path


A = [[3, 1, 0, 0], [0, 0, 0, 0]]
B = [[1, 0, 1, 0], [5, 0, 0, 1]]


def test_round_end_is_terminal(tmp_path):
    ep = load_episode(write_episode(tmp_path / "e", [A, B, A, None], end="done"))
    assert ep.warnings == []
    assert ep.terminal and ep.n_steps == 3 and len(ep.snapshots) == 4
    assert ep.actions.shape == (3, 2, 4)
    assert ep.actions[1].tolist() == B
    assert ep.source == "human"


def test_stopped_episode_drops_the_unseen_last_action(tmp_path):
    """最后一行不是终止行时，它的动作没有看到结果，丢掉。"""
    ep = load_episode(write_episode(tmp_path / "e", [A, B, A], end="stopped", gz=False))
    assert ep.warnings == []
    assert not ep.terminal and ep.n_steps == 2 and len(ep.snapshots) == 3


def test_frame_gap_and_missing_meta_warn(tmp_path):
    ep = load_episode(write_episode(tmp_path / "e", [A, B, None], end=None, frames_step=7, meta=False))
    assert len(ep.warnings) == 3  # 没有 meta.json + 两处 7 帧
    assert ep.actions.shape == (2, 2, 4)  # 没有 meta 时厨师数从动作推出来


def test_truncated_gzip_reads_what_is_there(tmp_path):
    path = write_episode(tmp_path / "e", [A, B, A], end=None)
    data = (path / "steps.jsonl.gz").read_bytes()
    # 崩溃时 gzip 的结尾和最后一部分数据没有写出去（前面几份快照重复很多，压缩后大部分字节在第一行）
    (path / "steps.jsonl.gz").write_bytes(data[:-40])
    ep = load_episode(path)
    assert any("没有写完" in w for w in ep.warnings)
    assert 1 <= len(ep.snapshots) < 3


def test_episode_arrays_match_env_spaces(tmp_path):
    ep = load_episode(write_episode(tmp_path / "e", [A, B, A, None], end="done"))
    arrays = episode_arrays(ep)
    space = observation_space()
    for key, sub in space.spaces.items():
        assert arrays["obs"][key].shape == (4, *sub.shape), key
        assert arrays["obs"][key].dtype == sub.dtype, key
    assert arrays["actions"].tolist()[1] == B[0] + B[1]  # 和 OC2Env 的 MultiDiscrete 一样按厨师拼接
    scores = [s["score"]["total"] for s in SNAPSHOTS]
    np.testing.assert_allclose(arrays["rewards"], np.diff(scores))
    assert arrays["terminated"].tolist() == [False, False, True]
    assert arrays["warnings"] == []


def test_find_episodes(tmp_path):
    write_episode(tmp_path / "20261202_100000_000_level3", [A, None], end="done")
    write_episode(tmp_path / "20261202_090000_000_level2", [A, None], end="done")
    (tmp_path / "not_an_episode").mkdir()
    assert [p.name for p in find_episodes(tmp_path)] == ["20261202_090000_000_level2", "20261202_100000_000_level3"]
    assert find_episodes(tmp_path / "20261202_090000_000_level2") == [tmp_path / "20261202_090000_000_level2"]


def test_null_action_in_the_middle_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        load_episode(write_episode(tmp_path / "e", [A, None, A], end="stopped"))
