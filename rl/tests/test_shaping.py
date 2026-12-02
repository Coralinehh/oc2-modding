"""势函数塑形的测试。"""

from __future__ import annotations

import json

import pytest
from test_env import FIXTURES, FakeGame, _load

from oc2rl.env import OC2Env
from oc2rl.shaping import Shaper, ShapingConfig, node_of, potential, stage_value

FISH_SUSHI = ["Seaweed", "Pot[Cooked](SushiRice)", "SushiFish"]


def snap(items: list[dict], orders: list[list[str]], fires: int = 0) -> dict:
    return {
        "orders": {"active": [{"contents": o} for o in orders]},
        "items": [{"entityId": i, **it} for i, it in enumerate(items)],
        "stations": {"list": [{"onFire": True}] * fires + [{"onFire": False}]},
    }


RAW_FISH = {"nextPrefab": {"ingredient": "SushiFish"}, "chopProgress": 0.0}


def test_node_of():
    assert node_of("Pot[Cooked](SushiRice)") == "SushiRice"
    assert node_of("DeepFatFryer[Cooked](NuggetChicken)") == "NuggetChicken"
    assert node_of("Seaweed") == "Seaweed"


def test_stage_values_increase_along_each_chain():
    assert stage_value("SushiFish", "raw", 0) < stage_value("SushiFish", "raw", 0.5) < stage_value("SushiFish", "ready")
    assert stage_value("SushiRice", "ready") < stage_value("SushiRice", "cooking", 0.5) < stage_value("SushiRice", "cooked")
    chain = [("raw", 0), ("raw", 1), ("ready", 0), ("cooking", 0), ("cooking", 1), ("cooked", 0), ("plated", 0)]
    values = [stage_value("Potato", s, p) for s, p in chain]
    assert values == sorted(values) and values[-1] == 1.0
    assert stage_value("SushiRice", "burnt") == 0.0


def test_hoarding_is_capped_by_demand():
    one_order = snap([RAW_FISH] * 3, [FISH_SUSHI])
    assert potential(one_order) == pytest.approx(10 * 0.3)  # 只算 1 条鱼
    two_orders = snap([RAW_FISH] * 3, [FISH_SUSHI, FISH_SUSHI])
    assert potential(two_orders) == pytest.approx(10 * 0.6)


def test_best_items_are_counted_first():
    s = snap([RAW_FISH, {"ingredient": "SushiFish"}], [FISH_SUSHI])
    assert potential(s) == pytest.approx(10 * 0.6)  # 切好的那条


def test_valid_plate_counts_full():
    plate = {"components": ["ServerPlate"], "contents": FISH_SUSHI}
    assert potential(snap([plate], [FISH_SUSHI])) == pytest.approx(30.0)


def test_partial_plate_gets_small_bonus_only():
    """没装完的盘子：装盘前的进度 + 一点；拆在几个盘子里远不如装成一盘。"""
    partial = {"components": ["ServerPlate"], "contents": ["Seaweed", "Pot[Cooked](SushiRice)"]}
    assert potential(snap([partial], [FISH_SUSHI])) == pytest.approx(10 * ((0.5 + 0.1) + (0.7 + 0.1)))

    plates = [{"components": ["ServerPlate"], "contents": [d]} for d in FISH_SUSHI]
    split = potential(snap(plates, [FISH_SUSHI]))
    whole = potential(snap([{"components": ["ServerPlate"], "contents": FISH_SUSHI}], [FISH_SUSHI]))
    assert split == pytest.approx(10 * (0.6 + 0.8 + 0.7))
    assert whole - split == pytest.approx(9.0)


def test_plating_never_lowers_potential():
    """装进没装完的盘子比放在外面高，装完又比没装完高。"""
    loose = snap([{"ingredient": "Seaweed"}], [FISH_SUSHI])
    on_plate = snap([{"components": ["ServerPlate"], "contents": ["Seaweed"]}], [FISH_SUSHI])
    assert potential(on_plate) > potential(loose)

    prawn = ["SushiPrawn"]  # 单成分订单：装上就是完整的一道菜
    done = snap([{"components": ["ServerPlate"], "contents": prawn}], [prawn])
    assert potential(done) == pytest.approx(10.0)


def test_overcooking_decays_to_burnt():
    """煮好后还在锅里：从“煮好”线性降到 0，烧焦时正好接上。"""
    def pot(state: str, progress: float) -> dict:
        return {"cooking": {"state": state, "progress": progress, "cookingTime": 12.0}, "contents": ["SushiRice"]}

    values = [potential(snap([pot(s, p)], [FISH_SUSHI]))
              for s, p in [("Completed", 12.0), ("Completed", 15.0), ("OverDoing", 18.0), ("OverDoing", 23.9),
                           ("Ruined", 24.0)]]
    assert values[0] == pytest.approx(10 * 0.7)
    assert values[2] == pytest.approx(10 * 0.7 * 0.5)
    assert values == sorted(values, reverse=True)
    assert values[-2] == pytest.approx(0.0, abs=0.1) and values[-1] == 0.0
    # 刚煮好时略超 cookingTime 一点点不会跳变
    assert potential(snap([pot("Completed", 12.1)], [FISH_SUSHI])) == pytest.approx(10 * 0.7 * (1 - 0.1 / 12))


def test_invalid_plate_counts_as_unplated():
    plate = {"components": ["ServerPlate"], "contents": ["SushiFish", "SushiFish"]}
    # 一张鱼寿司只要 1 条鱼：两条鱼的盘子不合法，按切好的算，而且只取 1 条
    assert potential(snap([plate], [FISH_SUSHI])) == pytest.approx(10 * 0.6)


def test_irrelevant_ingredients_ignored():
    s = snap([{"ingredient": "Cucumber"}, {"nextPrefab": {"ingredient": "Potato"}}], [FISH_SUSHI])
    assert potential(s) == 0.0


def test_cooker_progress_and_burnt():
    pot = {"cooking": {"state": "Progressing", "progress": 6.0, "cookingTime": 12.0}, "contents": ["SushiRice"]}
    assert potential(snap([pot], [FISH_SUSHI])) == pytest.approx(10 * (0.4 + 0.3 * 0.5))
    burnt = {"cooking": {"state": "Ruined", "progress": 24.0, "cookingTime": 12.0}, "contents": ["SushiRice"]}
    assert potential(snap([burnt], [FISH_SUSHI])) == 0.0


def test_fire_penalty():
    cfg = ShapingConfig()
    assert potential(snap([], [FISH_SUSHI], fires=2), cfg) == pytest.approx(-2 * cfg.fire_points)


def test_shaping_telescopes():
    """γ = 1 时，塑形奖励之和 = Φ(终点) − Φ(起点)；回合结束时终点 Φ = 0。"""
    snaps = [json.loads(p.read_text(encoding="utf-8")) for p in FIXTURES]
    shaper = Shaper(ShapingConfig(gamma=1.0))
    phi0 = potential(snaps[0])
    shaper.reset(phi0)
    total = sum(shaper.step(potential(s), terminated=False) for s in snaps[1:-1])
    total += shaper.step(potential(snaps[-1]), terminated=True)
    assert total == pytest.approx(-phi0)


def test_fixture_potentials_are_sane():
    for p in FIXTURES:
        s = json.loads(p.read_text(encoding="utf-8"))
        n_units = sum(len(o.get("contents") or []) for o in s["orders"]["active"])
        fires = sum(1 for st in s["stations"]["list"] if st.get("onFire"))
        phi = potential(s)
        assert -20 * fires <= phi <= 10 * n_units, p.name


def test_env_reports_both_rewards():
    snapshots = [_load(p) for p in FIXTURES]
    game = FakeGame(snapshots)
    cfg = ShapingConfig(gamma=1.0)
    env = OC2Env(levels=(7,), port=game.port, shaping=cfg)
    _, info = env.reset(options={"level": 7})
    phi0 = info["potential"]
    shaping_sum, score_sum, terminated = 0.0, 0.0, False
    while not terminated:
        _, reward, terminated, _, info = env.step(env.action_space.sample())
        assert reward == pytest.approx(info["score_reward"] + info["shaping_reward"])
        shaping_sum += info["shaping_reward"]
        score_sum += info["score_reward"]
    env.close()
    assert shaping_sum == pytest.approx(-phi0)
    assert score_sum == snapshots[-1]["score"]["total"] - snapshots[0]["score"]["total"]
