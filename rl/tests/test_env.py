"""用一个假的游戏服务器（按 RLBridge 的协议回放 fixture 快照）测试 bridge 和 env。"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from conftest import require_loopback_tcp

from oc2rl.bridge import BridgeError, GameBridge
from oc2rl.env import ONEHOT_ACTION_DIM, OC2Env, actions_to_onehot

FIXTURES = sorted((Path(__file__).parent / "fixtures").glob("rapids_2_1_2p_*.json"))


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class FakeGame:
    """假游戏：reset 回第一份快照，每个 step 前进到下一份，最后一份时 done。

    drop_after_steps：处理了这么多个 step 之后，下一条消息到来时不回复、直接断开（只断一次），
    模拟掉线。reconnect：断开后继续接受新连接（真游戏的行为）；默认只服务一个连接。
    """

    def __init__(self, snapshots: list[dict], drop_after_steps: int | None = None, reconnect: bool = False,
                 reset_delay: float = 0.0):
        require_loopback_tcp()
        self.snapshots = snapshots
        self.reset_delay = reset_delay  # 模拟开局要加载场景
        self.received: list[dict] = []
        self.drop_after_steps = drop_after_steps
        self.reconnect = reconnect
        self.connections = 0
        self.dropped = False
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        while True:
            conn, _ = self.server.accept()
            self.connections += 1
            self._handle(conn)
            if not self.reconnect:
                return

    def _handle(self, conn: socket.socket) -> None:
        index, frame, step = 0, 100, 0
        steps_handled = 0
        with conn:
            while True:
                header = conn.recv(4, socket.MSG_WAITALL)
                if len(header) < 4:
                    return
                (n,) = struct.unpack("<i", header)
                msg = json.loads(conn.recv(n, socket.MSG_WAITALL))
                self.received.append(msg)
                cmd = msg["cmd"]
                if cmd == "close":
                    return
                if (self.drop_after_steps is not None and not self.dropped
                        and steps_handled >= self.drop_after_steps):
                    self.dropped = True
                    return  # 不回复，直接断开
                if cmd == "step":
                    steps_handled += 1
                if cmd == "reset":
                    time.sleep(self.reset_delay)
                    if msg["level"] == 99:
                        self._send(conn, {"type": "error", "message": "no level 99"})
                        continue
                    # 真游戏的帧号不会归零；这里归零只是为了让 check_env 的确定性检查通过
                    index, step, frame = 0, 0, 100
                elif cmd == "step":
                    index = min(index + 1, len(self.snapshots) - 1)
                    frame += msg["frames"]
                    step += 1
                done = index == len(self.snapshots) - 1
                self._send(conn, {
                    "type": "state", "reason": cmd, "step": step, "frame": frame, "time": frame / 60,
                    "inRound": not done, "done": done, "chefs": 2, "snapshot": self.snapshots[index],
                })

    @staticmethod
    def _send(conn: socket.socket, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        conn.sendall(struct.pack("<i", len(body)) + body)


@pytest.fixture
def snapshots() -> list[dict]:
    return [_load(p) for p in FIXTURES]


def test_bridge_roundtrip_and_error(snapshots):
    game = FakeGame(snapshots)
    with GameBridge(port=game.port, timeout=5) as bridge:
        first = bridge.reset(7)
        assert first["reason"] == "reset" and first["snapshot"]["level"]["levelId"] == 7
        nxt = bridge.step([(3, 1, 0, 0), (0, 0, 1, 1)], frames=6)
        assert nxt["frame"] - first["frame"] == 6
        with pytest.raises(BridgeError, match="no level 99"):
            bridge.reset(99)
    game.thread.join(timeout=5)  # 等服务器线程记下 close
    assert game.received[1]["actions"] == [[3, 1, 0, 0], [0, 0, 1, 1]]
    assert game.received[-1] == {"cmd": "close"}


def test_env_episode(snapshots):
    game = FakeGame(snapshots)
    env = OC2Env(port=game.port)
    obs, info = env.reset(options={"level": 7})
    assert env.observation_space.contains(obs)
    assert info["level"] == 7 and info["warnings"] == []

    total, terminated, steps = 0.0, False, 0
    while not terminated:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert not truncated
        total += reward
        steps += 1
    env.close()

    assert steps == len(snapshots) - 1
    scores = [s["score"]["total"] for s in snapshots]
    assert total == scores[-1] - scores[0]
    # 动作按厨师拆成 [方向, J, K, L]
    step_msgs = [m for m in game.received if m["cmd"] == "step"]
    assert all(len(m["actions"]) == 2 and len(m["actions"][0]) == 4 for m in step_msgs)
    assert all(m["frames"] == 6 for m in step_msgs)


def test_env_random_level_choice(snapshots):
    game = FakeGame(snapshots)
    env = OC2Env(levels=(7,), port=game.port)
    _, info = env.reset(seed=0)
    assert info["level"] == 7
    assert game.received[0] == {"cmd": "reset", "level": 7}
    env.close()


def test_gymnasium_env_checker(snapshots):
    game = FakeGame(snapshots)
    env = OC2Env(levels=(7,), port=game.port)
    check_env(env, skip_render_check=True)
    env.close()


def test_action_space_shape():
    env = OC2Env(n_chefs=2)
    assert env.action_space.nvec.tolist() == [9, 2, 2, 2, 9, 2, 2, 2]
    assert np.all(env.action_space.sample() < env.action_space.nvec)


def test_actions_to_onehot():
    # 两位厨师：[右, 按住 J] 和 [静止, 按住 K、L]
    onehot = actions_to_onehot([3, 1, 0, 0, 0, 0, 1, 1])
    assert onehot.shape == (2, ONEHOT_ACTION_DIM) and onehot.dtype == np.float32
    assert onehot[0].tolist() == [0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0]
    assert onehot[1].tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    # 方向部分每组恰好一个 1；前面的维度原样保留
    batch = np.stack([OC2Env(n_chefs=2).action_space.sample() for _ in range(5)])
    out = actions_to_onehot(batch)
    assert out.shape == (5, 2, ONEHOT_ACTION_DIM)
    assert np.all(out[..., :9].sum(-1) == 1)
    assert np.array_equal(out[..., :9].argmax(-1), batch.reshape(5, 2, 4)[..., 0])
    assert np.array_equal(out[..., 9:], batch.reshape(5, 2, 4)[..., 1:])
    assert actions_to_onehot(np.zeros((0, 8), dtype=np.int64)).shape == (0, 2, ONEHOT_ACTION_DIM)


@pytest.mark.parametrize("bad", [[3, 1, 0], [9, 0, 0, 0], [-1, 0, 0, 0], [0, 2, 0, 0]])
def test_actions_to_onehot_rejects_bad_actions(bad):
    with pytest.raises(ValueError):
        actions_to_onehot(bad)


def test_load_games(tmp_path):
    from oc2rl.bridge import load_games

    path = tmp_path / "games.toml"
    path.write_text('[[games]]\nhost = "10.0.0.2"\nport = 15777\n\n[[games]]\nhost = "10.0.0.3"\n', encoding="utf-8")
    assert load_games(path) == [("10.0.0.2", 15777), ("10.0.0.3", 15777)]  # port 默认 15777

    path.write_text('[[games]]\nhost = "10.0.0.2"\n[[games]]\nhost = "10.0.0.2"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_games(path)

    from pathlib import Path
    example = Path(__file__).parent.parent / "games.example.toml"
    assert len(load_games(example)) == 2


def test_connect_error_names_the_address():
    require_loopback_tcp()
    with pytest.raises(ConnectionError, match="127.0.0.1:1"):
        GameBridge(port=1, timeout=2)


def test_env_goes_offline_and_recovers():
    snapshots = [_load(p) for p in FIXTURES]
    game = FakeGame(snapshots, drop_after_steps=2, reconnect=True)
    env = OC2Env(levels=(7,), port=game.port, retry_interval=0.0)
    _, info = _reset_until_online(env)
    assert info["offline"] is False
    for _ in range(2):
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        assert not info["offline"] and not terminated and not truncated

    # 第 3 步时游戏断开：截断，返回占位数据
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert info["offline"] and truncated and not terminated and reward == 0.0
    assert env.observation_space.contains(obs) and not obs["chef_mask"].any()
    # 离线时 step 也不抛异常
    _, _, _, truncated, info = env.step(env.action_space.sample())
    assert info["offline"] and truncated

    # reset 在后台重连，成功后恢复正常
    obs, info = _reset_until_online(env)
    assert info["offline"] is False and obs["chef_mask"].sum() == 2
    assert game.connections == 2
    env.close()


def _reset_until_online(env, timeout=10.0):
    """容错模式下开局在后台进行：reset 先返回占位数据，过一会儿才返回真实的第一帧。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        obs, info = env.reset(options={"level": 7})
        if not info["placeholder"]:
            return obs, info
        time.sleep(0.05)
    raise AssertionError("env did not come online")


def test_env_offline_when_game_never_started():
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]  # 拿一个空闲端口，然后关掉：没有游戏在听
    env = OC2Env(levels=(7,), port=port, retry_interval=60.0)
    import time

    t0 = time.monotonic()
    obs, info = env.reset()
    assert time.monotonic() - t0 < 0.5  # 连接在后台进行，不阻塞
    assert info["placeholder"] and not obs["chef_mask"].any()
    _, _, _, truncated, info = env.step(env.action_space.sample())
    assert info["offline"] and truncated
    env.close()


def test_env_without_retry_raises():
    snapshots = [_load(p) for p in FIXTURES]
    game = FakeGame(snapshots, drop_after_steps=1)
    env = OC2Env(levels=(7,), port=game.port)  # retry_interval=None：出错直接抛异常
    env.reset(options={"level": 7})
    env.step(env.action_space.sample())
    with pytest.raises(ConnectionError):
        env.step(env.action_space.sample())


def test_offline_game_does_not_slow_down_the_others():
    """向量环境每一步要等所有游戏：离线的游戏必须立即返回，否则会拖慢在线的游戏。"""
    import time

    from oc2rl.env import make_vector_env

    snapshots = [_load(p) for p in FIXTURES]
    live = FakeGame(snapshots, reconnect=True)
    with socket.create_server(("127.0.0.1", 0)) as s:
        dead = s.getsockname()[1]
    envs = make_vector_env([("127.0.0.1", live.port), ("127.0.0.1", dead)], asynchronous=False,
                           levels=(7,), retry_interval=60.0)
    envs.reset(seed=0)
    deadline = time.monotonic() + 10
    info = {"placeholder": [True]}
    while info["placeholder"][0] and time.monotonic() < deadline:  # 等在线的那个连上（后台连接）
        _, _, _, _, info = envs.step(envs.action_space.sample())
    assert not info["placeholder"][0]

    t0 = time.perf_counter()
    for _ in range(20):
        _, _, _, _, info = envs.step(envs.action_space.sample())
    elapsed = time.perf_counter() - t0
    envs.close()
    assert info["offline"][1] and info["placeholder"][1]
    assert elapsed < 1.0, f"20 steps took {elapsed:.2f}s with one game offline"


def test_slow_reset_does_not_stall_the_others():
    """方案 A：一个游戏开局（加载场景）时，其他游戏照常推进，不用陪着等。"""
    from oc2rl.env import make_vector_env

    snapshots = [_load(p) for p in FIXTURES]
    slow = FakeGame(snapshots, reconnect=True, reset_delay=1.0)  # 每次开局 1 秒
    fast = FakeGame(snapshots, reconnect=True)
    envs = make_vector_env([("127.0.0.1", slow.port), ("127.0.0.1", fast.port)], asynchronous=False,
                           levels=(7,), max_episode_steps=2, retry_interval=60.0)
    envs.reset(seed=0)
    valid = np.zeros(2, dtype=int)
    t0 = time.perf_counter()
    while valid[0] < 4 and time.perf_counter() - t0 < 20:
        _, _, _, _, info = envs.step(envs.action_space.sample())
        valid += ~np.asarray(info["placeholder"], dtype=bool)
    elapsed = time.perf_counter() - t0
    envs.close()

    # 慢游戏每 2 步开局一次、每次 1 秒：拿到 4 个有效样本要约 2 秒，这期间快游戏一直在跑
    assert valid[0] >= 4, f"slow game produced only {valid[0]} real steps"
    assert valid[1] > 10 * valid[0], f"fast game was stalled: {valid.tolist()} in {elapsed:.1f}s"
    assert not any(info["offline"])  # 开局慢不算掉线
