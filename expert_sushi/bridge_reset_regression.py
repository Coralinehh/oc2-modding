"""Explicitly invoked Windows integration tests. Use an isolated, idle local 2P Survival session."""
import argparse
import json
import time
from pathlib import Path
from oc2rl.bridge import GameBridge


def wire_reset(bridge, request_id, **extra):
    bridge._send(dict(cmd="reset", level=2, request_id=request_id, **extra))


def new_bridge():
    bridge = GameBridge()
    bridge.sock.settimeout(140)
    return bridge


def wait_log(path, offset, marker, timeout=120):
    deadline = time.monotonic() + timeout
    with path.open("rb") as log:
        log.seek(offset)
        while time.monotonic() < deadline:
            line = log.readline()
            if marker.encode() in line:
                return
            if not line:
                time.sleep(0.01)
    raise AssertionError(f"missing native evidence: {marker}")


def main(log, output):
    from oc2rl.env import OC2Env
    from expert_sushi.verify import verify
    output.mkdir(parents=True, exist_ok=False)
    # Normal reset, concurrent duplicate, consumed ID, bounded round-ready timeout.
    with new_bridge() as bridge:
        offset = log.stat().st_size
        wire_reset(bridge, 1)
        wire_reset(bridge, 1)
        state = bridge._recv()
        assert state["reason"] == "reset" and state["step"] == 0 and state["chefs"] == 2
        wait_log(log, offset, "coalesced_duplicate")
        wire_reset(bridge, 1)
        assert bridge._recv()["code"] == "duplicate_reset"
        with log.open("rb") as f:
            f.seek(offset)
            assert f.read().count(b"RL reset: dispatch id=1 ") == 1
        wire_reset(bridge, 2, timeout_ms=100)
        result = bridge._recv()
        assert result.get("code") in ("round_ready_timeout", "scene_transition_timeout"), result
    # Trigger real terminal transitions. Probe a WorldMap bundle start while disconnected,
    # before audit work can hide the short scene transition window.
    from threading import Thread
    from oc2rl.recording import RecordEpisodes
    raw_log = Path.home() / "AppData/LocalLow/Team17/Overcooked2/output_log.txt"
    for idx, probe in enumerate(("cancel", "deadline", "complete")):
        outcome = []
        def watch(start):
            try:
                wait_log(raw_log, start, "Loading WorldMap from worldmap bundle", 3600)
                offset = log.stat().st_size
                b = new_bridge()
                try:
                    wire_reset(b, 71, **({"timeout_ms": 100} if probe=="deadline" else {}))
                    wait_log(log, offset, "waiting_existing_load id=71", 5)
                    if probe == "cancel":
                        b.sock.close()
                        wait_log(log, offset, "disconnect id=71")
                    elif probe == "deadline":
                        assert b._recv()["code"] == "scene_transition_timeout"
                    else:
                        state = b._recv()
                        assert state["reason"]=="reset" and state["step"]==0 and state["inRound"]
                finally:
                    b.close()
                with log.open("rb") as f:
                    f.seek(offset)
                    assert f.read().count(b"RL reset: dispatch id=71 ") == int(probe=="complete")
                outcome.append("pass")
            except Exception as exc:
                outcome.append(repr(exc))
        start=raw_log.stat().st_size
        t=Thread(target=watch,args=(start,),daemon=True)
        t.start()
        base = OC2Env(levels=(2,), n_chefs=2, frames_per_step=6)
        folder = output / probe
        env = RecordEpisodes(base, folder, meta={"policy":"bridge_regression", "bc_approved":False})
        try:
            obs, info = env.reset(options={"level":2})
            assert not info.get("placeholder") and env.observation_space.contains(obs)
            s = base.last_snapshot
            assert s["level"]["levelConfig"] == "Sushi_1_2_2P" and s["level"]["gameMode"] == "Survival"
            recording = env.writer.dir
            keys=("direction","j","k","l")
            prev=[[int(c["rlInput"][k]) for k in keys] for c in s["chefs"]]
            for step in range(1, 10001):
                assert prev==[[int(c["rlInput"][k]) for k in keys] for c in s["chefs"]]
                a=[[1 if step%8<4 else 0, int(step%7==0), int(step%9==0), 0],
                   [5 if step%8<4 else 0, int(step%11==0), 0, int(step%13==0)]]
                obs, _, done, truncated, info=env.step(a)
                n=base.last_snapshot
                assert not truncated and not info.get("placeholder") and not n["errors"]
                assert env.observation_space.contains(obs) and n["frame"]-s["frame"]==6
                assert a==[[int(c["rlInput"][k]) for k in keys] for c in n["chefs"]]
                prev=a
                s=n
                if done:break
            else:raise AssertionError("no natural terminal")
        finally:
            env.close()
        assert verify(recording)==step+1
        print(probe, recording, step, flush=True)
        t.join(140)
        (output/f"probe_{idx}.json").write_text(json.dumps(outcome),encoding="utf8")
        assert outcome==["pass"], outcome

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("log",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.log,args.output)
