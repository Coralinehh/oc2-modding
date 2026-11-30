"""用一个假的游戏服务器（按 RLBridge 的协议回放 fixture 快照）测试 bridge 和 env。"""

from __future__ import annotations

import json
import socket
import struct
import threading
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from oc2rl.bridge import BridgeError, GameBridge
from oc2rl.env import OC2Env

FIXTURES = sorted((Path(__file__).parent / "fixtures").glob("rapids_2_1_2p_*.json"))


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class FakeGame:
    """单连接的假游戏：reset 回第一份快照，每个 step 前进到下一份，最后一份时 done。"""

    def __init__(self, snapshots: list[dict]):
        self.snapshots = snapshots
        self.received: list[dict] = []
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        conn, _ = self.server.accept()
        index, frame, step = 0, 100, 0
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
                if cmd == "reset":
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
