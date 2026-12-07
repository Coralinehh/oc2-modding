"""录制的读取和编码（doc/rl_recording.zh-CN.md）。录像是用 fixture 快照拼出来的，格式和 RLRecorder.cs 的输出一致。"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from test_env import FIXTURES as RAPIDS_FIXTURES
from test_env import FakeGame, _reset_until_online

from oc2rl.bridge import BridgeError
from oc2rl.env import OC2Env, observation_space
from oc2rl.recording import RecordEpisodes, episode_arrays, find_episodes, load_episode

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


def test_truncated_or_stopped_with_null_last_line_keeps_all_transitions(tmp_path):
    """模型录制在截断、中途停止时，最后一行 actions 为 null：前面的转移都完整，但不是终止。"""
    for end in ("truncated", "stopped"):
        ep = load_episode(write_episode(tmp_path / end, [A, B, None], end=end))
        assert ep.warnings == []
        assert not ep.terminal and ep.n_steps == 2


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
    assert "loose_ids" not in arrays["obs"]
    assert "chef_held_ids" not in arrays["obs"]
    assert arrays["loose_ids"].shape == (4, 64) and arrays["loose_ids"].dtype == np.int64
    assert arrays["chef_held_ids"].shape == (4, 4) and arrays["chef_held_ids"].dtype == np.int64
    assert arrays["actions"].tolist()[1] == B[0] + B[1]  # 和 OC2Env 的 MultiDiscrete 一样按厨师拼接
    assert arrays["actions_onehot"].shape == (3, 2, 12)
    assert arrays["actions_onehot"][1].tolist() == [[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],   # B[0] = [上, K]
                                                    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1]]   # B[1] = [下, L]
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


# ---------- 模型录制：RecordEpisodes 套在 OC2Env 外面，对着假游戏跑 ----------


@pytest.fixture
def rapids() -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in RAPIDS_FIXTURES]


def _sent_actions(game: FakeGame) -> list:
    return [m["actions"] for m in game.received if m["cmd"] == "step"]


def _run(env, steps: int | None = None) -> None:
    n = 0
    while steps is None or n < steps:
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        n += 1
        if terminated or truncated:
            return


def test_policy_recording_round_end(tmp_path, rapids):
    game = FakeGame(rapids)
    env = RecordEpisodes(OC2Env(port=game.port), tmp_path, meta={"policy": "random"})
    env.reset(options={"level": 7})
    _run(env)
    env.close()

    [path] = find_episodes(tmp_path)
    ep = load_episode(path)
    assert ep.warnings == []
    assert ep.source == "policy" and ep.meta["policy"] == "random" and ep.meta["inputMode"] == "policy"
    assert ep.meta["end"] == "done" and ep.terminal
    assert ep.n_steps == len(rapids) - 1 and ep.snapshots == rapids
    assert ep.actions.tolist() == _sent_actions(game)  # 录下的就是发给游戏的
    arrays = episode_arrays(ep)
    assert arrays["rewards"].sum() == rapids[-1]["score"]["total"] - rapids[0]["score"]["total"]
    assert arrays["terminated"][-1] and not arrays["terminated"][:-1].any()


def test_policy_recording_truncated_keeps_the_last_transition(tmp_path, rapids):
    game = FakeGame(rapids)
    env = RecordEpisodes(gym.wrappers.TimeLimit(OC2Env(port=game.port), 2), tmp_path)
    env.reset(options={"level": 7})
    _run(env)
    env.close()

    ep = load_episode(find_episodes(tmp_path)[0])
    assert ep.meta["end"] == "truncated" and not ep.terminal and ep.warnings == []
    assert ep.n_steps == 2 and ep.snapshots == rapids[:3]
    assert ep.actions.tolist() == _sent_actions(game)


def test_policy_recording_stopped_left_and_every(tmp_path, rapids):
    game = FakeGame(rapids)
    env = RecordEpisodes(OC2Env(port=game.port), tmp_path, every=2)
    for steps in (1, 2, 1, 3):  # 4 局，每局都没打完就重开或关掉；every=2 只录第 1、3 局
        env.reset(options={"level": 7})
        _run(env, steps)
    env.close()

    eps = [load_episode(p) for p in find_episodes(tmp_path)]
    assert [(e.meta["end"], e.n_steps) for e in eps] == [("left", 1), ("left", 1)]
    assert env.started == 4 and len(env.finished) == 2
    assert all(e.warnings == [] and not e.terminal for e in eps)


def test_policy_recording_close_mid_episode_is_stopped(tmp_path, rapids):
    game = FakeGame(rapids)
    env = RecordEpisodes(OC2Env(port=game.port), tmp_path)
    env.reset(options={"level": 7})
    _run(env, 2)
    env.close()
    ep = load_episode(find_episodes(tmp_path)[0])
    assert ep.meta["end"] == "stopped" and ep.n_steps == 2 and ep.warnings == []


def test_policy_recording_connection_error_drops_the_unseen_action(tmp_path, rapids):
    game = FakeGame(rapids, drop_after_steps=2)
    env = RecordEpisodes(OC2Env(port=game.port), tmp_path)
    env.reset(options={"level": 7})
    _run(env, 2)
    with pytest.raises((OSError, BridgeError)):
        env.step(env.action_space.sample())
    env.close()

    ep = load_episode(find_episodes(tmp_path)[0])
    assert ep.meta["end"] == "error" and not ep.terminal and ep.warnings == []
    assert ep.n_steps == 2 and ep.snapshots == rapids[:3]  # 第 3 个动作没有结果，丢掉


def test_policy_recording_offline_in_fault_tolerant_mode(tmp_path, rapids):
    """容错模式：掉线时 step 返回占位数据，这一局以 error 结束；重连后的新一局照常录。"""
    game = FakeGame(rapids, drop_after_steps=2, reconnect=True)
    env = RecordEpisodes(OC2Env(levels=(7,), port=game.port, retry_interval=0.0), tmp_path)
    _reset_until_online(env)
    _run(env, 2)
    _, _, _, truncated, info = env.step(env.action_space.sample())
    assert info["placeholder"] and truncated
    _reset_until_online(env)
    _run(env)
    env.close()

    eps = [load_episode(p) for p in find_episodes(tmp_path)]
    assert [(e.meta["end"], e.n_steps) for e in eps] == [("error", 2), ("done", len(rapids) - 1)]
    assert env.started == 2  # 加载中的占位不算一局


# ---------- 多个游戏并行录制：make_vector_env(record_dir=...) + collect ----------


def _vector_recording(tmp_path, rapids, asynchronous: bool, episodes: int):
    from oc2rl.collect import StickyRandomPolicy, collect
    from oc2rl.env import make_vector_env

    games = [FakeGame(rapids), FakeGame(rapids)]
    addresses = [("127.0.0.1", g.port) for g in games]
    envs = make_vector_env(addresses, asynchronous=asynchronous, levels=(7,), record_dir=tmp_path,
                           record_meta={"policy": "random"}, ignore_interrupt=True)
    policies = [StickyRandomPolicy(2, 3.0, np.random.default_rng(i)) for i in range(2)]
    deadline = time.monotonic() + 20.0
    try:
        done = collect(envs, policies, episodes, seed=0, should_stop=lambda: time.monotonic() > deadline)
    finally:
        envs.close()
    return addresses, done, [load_episode(p) for p in find_episodes(tmp_path)]


def test_parallel_recording_sync(tmp_path, rapids):
    addresses, done, eps = _vector_recording(tmp_path, rapids, asynchronous=False, episodes=5)
    assert len(done) >= 5 and all(d.end == "done" and d.steps == len(rapids) - 1 for d in done)
    assert {d.env for d in done} == {0, 1}  # 两个游戏都在录

    complete = [e for e in eps if e.meta["end"] == "done"]
    assert len(complete) == len(done)
    assert all(e.warnings == [] and e.terminal and e.n_steps == len(rapids) - 1 for e in complete)
    assert all(e.snapshots == rapids and e.meta["policy"] == "random" for e in complete)
    assert {e.meta["game"] for e in complete} == {f"{h}:{p}" for h, p in addresses}
    # 到数时另一个游戏上正在进行的局，close 时以 stopped 结束
    assert all(e.meta["end"] in ("done", "stopped") and e.warnings == [] for e in eps)


def test_unlimited_collection_stops_when_asked(tmp_path, rapids):
    """episodes = 0 不限局数，should_stop 为真时走完当前这一步就停；没打完的局以 stopped 结束。"""
    from oc2rl.collect import StickyRandomPolicy, collect
    from oc2rl.env import make_vector_env

    games = [FakeGame(rapids), FakeGame(rapids)]
    envs = make_vector_env([("127.0.0.1", g.port) for g in games], asynchronous=False, levels=(7,),
                           record_dir=tmp_path, ignore_interrupt=True)
    policies = [StickyRandomPolicy(2, 3.0, np.random.default_rng(i)) for i in range(2)]
    seen: list = []
    deadline = time.monotonic() + 20.0
    try:
        done = collect(envs, policies, 0, on_episode=lambda ep, n: seen.append(n),
                       should_stop=lambda: len(seen) >= 3 or time.monotonic() > deadline)
    finally:
        envs.close()
    assert len(done) >= 3
    eps = [load_episode(p) for p in find_episodes(tmp_path)]
    assert sum(e.meta["end"] == "done" for e in eps) == len(done)
    assert all(e.meta["end"] in ("done", "stopped") and e.warnings == [] for e in eps)


def test_ignore_interrupt_has_no_effect_in_the_main_process():
    import signal

    from oc2rl.env import make_env

    before = signal.getsignal(signal.SIGINT)
    make_env("127.0.0.1", 1, ignore_interrupt=True).close()
    assert signal.getsignal(signal.SIGINT) is before


def test_parallel_recording_async_subprocesses(tmp_path, rapids):
    """异步向量环境：录制在各自的子进程里进行，close 时子进程把没打完的局写完。"""
    _, done, eps = _vector_recording(tmp_path, rapids, asynchronous=True, episodes=2)
    assert len(done) >= 2
    assert sum(e.meta["end"] == "done" for e in eps) == len(done)
    assert all(e.warnings == [] for e in eps)
