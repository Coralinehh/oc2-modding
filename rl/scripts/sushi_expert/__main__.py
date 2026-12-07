"""Run one Story 1-2 episode with opportunistic pot and chopping-board throws."""
import argparse
from .navigation import held, ref
from .policy import FastKitchen


def run(seed):
    from oc2rl.env import OC2Env

    policy = FastKitchen(seed)
    env = OC2Env(levels=(2,), n_chefs=2, frames_per_step=6, retry_interval=None)
    try:
        obs, info = env.reset(options={"level": 2})
        state = env.last_snapshot
        if (
            info.get("placeholder")
            or state["level"]["levelConfig"] != "Sushi_1_2_2P"
            or state["level"]["gameMode"] != "Survival"
            or not env.observation_space.contains(obs)
        ):
            raise RuntimeError("Expected Story 1-2, two-chef Survival")
        peak = 0
        delivered = 0
        while True:
            actions = policy.act(state)
            obs, _, done, truncated, _ = env.step(actions)
            nxt = env.last_snapshot
            readback = [
                [int(c["rlInput"][k]) for k in ("direction", "j", "k", "l")]
                for c in nxt["chefs"]
            ]
            if (
                nxt["frame"] - state["frame"] != 6
                or readback != actions
                or nxt["errors"]
                or not env.observation_space.contains(obs)
            ):
                raise RuntimeError("Invalid six-frame transition")
            cooking = sum(
                bool(x.get("contents"))
                and x.get("cooking", {}).get("state") == "Progressing"
                for x in nxt["items"]
                if x.get("cooking")
            )
            if cooking > peak:
                peak = cooking
                print("Simultaneously cooking:", peak, policy.tasks, flush=True)
            if nxt["score"]["deliveries"] > delivered:
                delivered = nxt["score"]["deliveries"]
                print("Delivered:", delivered, flush=True)
            for c, (task, _) in enumerate(policy.tasks):
                if task in ("plate_rice", "plate_fish", "plate_sea") and actions[c][1]:
                    before, after = held(state, c), held(nxt, c)
                    if (
                        before.get("isPlate")
                        and ref(before) == ref(after)
                        and len(after["contents"]) > len(before["contents"])
                    ):
                        print(
                            "Held plate gained food:",
                            c + 1,
                            task,
                            after["contents"],
                            flush=True,
                        )
            policy.after(nxt, actions)
            for event in policy.events:
                if event["event"] == "outcome":
                    print(
                        event["food"],
                        "->",
                        event["route"],
                        event["outcome"],
                        flush=True,
                    )
            policy.events.clear()
            state = nxt
            if done or truncated:
                print(
                    "Final score:",
                    state["score"]["total"],
                    "deliveries:",
                    state["score"]["deliveries"],
                    "terminated:",
                    done,
                    "truncated:",
                    truncated,
                )
                return
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    try:
        run(parser.parse_args().seed)
    except KeyboardInterrupt:
        pass
