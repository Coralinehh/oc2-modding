"""编码器与 Schema 测试。

所有字段断言均通过 schema.py 的命名切片读取 Observation 的 codes / nums，
同时覆盖 prev_J/K/L（chef.rlInput）以及全部核心编码规则。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oc2rl import (
    CHEF_SCHEMA,
    CODE_LIMIT,
    ENTITY_SCHEMAS,
    GLOBAL_SCHEMA,
    ITEM_SCHEMA,
    LOOSE_SCHEMA,
    NO_ENTITY_ID,
    ORDER_SCHEMA,
    STATION_SCHEMA,
    TOTAL_OBS_DIM,
    T,
    encode,
)
from oc2rl import codes
from oc2rl.env import to_dict
from oc2rl.recording import episode_arrays, find_episodes, load_episode
from oc2rl.schema import MAX_CHEFS, MAX_LOOSE, MAX_ORDERS, MAX_STATIONS

CELL = 1.2


def w(x: float, z: float, y: float = 0.0) -> list[float]:
    """格 → 世界坐标。"""
    return [x * CELL, y, z * CELL]


def snapshot(**parts) -> dict:
    base = {
        "grids": [{"index": 0, "cell0Pos": [0.0, 0.0, 0.0], "rotationY": 0.0, "cellSize": [CELL, 1.0, CELL]}],
        "flow": {"timeRemaining": 100.0},
        "score": {"multiplier": 0},
        "orders": {"timerUntilOrder": 5.0, "active": []},
        "chefs": [],
        "stations": {"list": []},
        "items": [],
        "washing": [],
    }
    base.update(parts)
    return base


def station(eid: int, kind: str, x: int, z: int, **extra) -> dict:
    s = {"object": f"{kind} {eid}", "kind": kind, "entityId": eid, "grid": 0,
         "center": w(x, z), "cellMin": [x, z], "cellMax": [x, z], "width": 1, "length": 1}
    s.update(extra)
    return s


def sushi_plate(eid: int, pos: list[float], on_station: int | None = None) -> dict:
    item = {"object": "equipment_plate_01", "entityId": eid, "pos": pos, "velocity": [0, 0, 0],
            "components": ["ServerPlate", "ServerIngredientContainer"], "isPlate": True,
            "contents": ["SushiFish", "Seaweed", "Pot[Cooked](SushiRice)"]}
    if on_station is not None:
        item["onStation"] = {"entityId": on_station}
    return item


def pot(eid: int, pos: list[float], contents: list[str], state: str, progress: float, **extra) -> dict:
    item = {"object": "utensil_pot_01", "entityId": eid, "pos": pos, "velocity": [0, 0, 0],
            "components": ["ServerIngredientContainer", "ServerCookingHandler"], "contents": contents,
            "cooking": {"state": state, "progress": progress, "cookingTime": 12.0, "cookingType": "Pot"}}
    item.update(extra)
    return item


def approx(actual, expected, atol=1e-6):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), atol=atol)


def loose_item(**fields) -> dict:
    item = {"object": "x", "entityId": 99, "pos": w(0, 0), "velocity": [0, 0, 0], "components": []}
    item.update(fields)
    return item


def chef(player: int, j: int | None = None, k: int | None = None, **extra) -> dict:
    c = {"player": player, "pos": w(0, 0), "facing": [1, 0], "velocity": [0, 0, 0],
         "jTarget": None if j is None else {"entityId": j, "object": f"t{j}", "rel": [CELL, 0.0]},
         "kTarget": None if k is None else {"entityId": k, "object": f"t{k}", "rel": [CELL, 0.0]}}
    c.update(extra)
    return c


def flag_vec(*on: int) -> list[int]:
    row = [0] * MAX_CHEFS
    for i in on:
        row[i] = 1
    return row


# ---------- Schema 元信息 ----------

def test_schema_dimensions_and_roles():
    assert GLOBAL_SCHEMA.dim == 7 and GLOBAL_SCHEMA.n_codes == 0
    assert (ORDER_SCHEMA.n_codes, ORDER_SCHEMA.n_nums) == (6, 10)
    assert (ITEM_SCHEMA.n_codes, ITEM_SCHEMA.n_nums) == (8, 12)
    assert (CHEF_SCHEMA.n_codes, CHEF_SCHEMA.own_nums, CHEF_SCHEMA.n_nums) == (8, 17, 29)
    assert (STATION_SCHEMA.n_codes, STATION_SCHEMA.own_codes, STATION_SCHEMA.own_nums, STATION_SCHEMA.n_nums) == (9, 1, 14, 26)
    assert (LOOSE_SCHEMA.n_codes, LOOSE_SCHEMA.own_nums, LOOSE_SCHEMA.n_nums) == (8, 8, 20)
    assert TOTAL_OBS_DIM == 3707

    # World model 角色与分布查询：prev_buttons、static、binary vs continuous 互斥完备
    prev_sl = CHEF_SCHEMA.num_slice("prev_buttons")
    assert CHEF_SCHEMA.num_indices("prev_action") == tuple(range(prev_sl.start, prev_sl.stop))
    assert CHEF_SCHEMA.num_mask("prev_action").sum() == 3
    assert STATION_SCHEMA.code_indices("static") == (STATION_SCHEMA.code_idx("kind"),)
    assert STATION_SCHEMA.code_indices(table="station") == (
        STATION_SCHEMA.code_idx("kind"),
        STATION_SCHEMA.code_idx("item.station"),
    )
    assert ITEM_SCHEMA.code_tables == ("station", "obj", "obj", "obj", "obj", "obj", "obj", "obj")
    assert set(ENTITY_SCHEMAS) == {"order", "chef", "station", "loose"}
    assert CODE_LIMIT == 64

    for schema in (GLOBAL_SCHEMA, *ENTITY_SCHEMAS.values()):
        bin_mask = schema.num_mask(dist="binary")
        cont_mask = schema.num_mask(dist="continuous")
        assert not (bin_mask & cont_mask).any()
        assert (bin_mask | cont_mask).all()

    # 厨师二值列：operating(1) + aiming_throw(1) + has_j(1) + has_k(1) + prev_buttons(3) = 7
    assert CHEF_SCHEMA.num_mask(dist="binary").sum() == 7
    assert CHEF_SCHEMA.num_mask("dynamic", "derived", dist="binary").sum() == 4  # 不含 prev_buttons(3)


# ---------- 第 5 节：时间编码 ----------

@pytest.mark.parametrize("t, expected", [
    (0, [0, 0, 0]),
    (3, [0.3, 0.03, 0.003]),
    (8, [0.8, 0.08, 0.008]),
    (12, [1, 0.12, 0.012]),
    (30, [1, 0.3, 0.03]),
    (75, [1, 0.75, 0.075]),
    (150, [1, 1, 0.15]),
    (-5, [0, 0, 0]),
])
def test_time_encoding(t, expected):
    approx(T(t), expected)


# ---------- 9.6 节：工作台（含 6.5 节的 item） ----------

def test_station_examples():
    snap = snapshot(
        stations={"list": [
            station(1, "Counter", -3, -3, onFire=False, fireStrength=0.0),
            station(2, "Sink", 2, 4),
            station(3, "Hob", -1, 4, onFire=True, fireStrength=1.0),
            station(4, "Counter", 0, 4, onFire=False, fireStrength=0.82),
        ]},
        items=[
            sushi_plate(10, w(-3, -3, 0.5), on_station=1),
            pot(11, w(-1, 4, 0.6), ["SushiRice"], "Ruined", 24.001, onStation={"entityId": 3}),
        ],
        washing=[{"object": "WashingPart", "entityId": 2, "plateCount": 2, "cleaningTimer": 1.5, "cleanPlateTime": 3.0}],
    )
    obs = encode(snap)
    assert obs.warnings == []

    by_pos = {}
    for i in range(int(obs.station_mask.sum())):
        px, pz = obs.station_nums[i, STATION_SCHEMA.num_slice("pos")]
        by_pos[(round(float(px)), round(float(pz)))] = (obs.station_codes[i], obs.station_nums[i])

    # (-3, -3): Counter + 装好的鱼寿司盘
    sc, sn = by_pos[(-3, -3)]
    assert sc.tolist() == [codes.COUNTER, codes.COUNTER, codes.PLATE, 2, 4, 6, 0, 0, 0]
    approx(sn[STATION_SCHEMA.num_slice("size")], [1, 1])
    approx(sn[STATION_SCHEMA.num_slice("item.pos")], [-3, -3])
    assert sn[STATION_SCHEMA.num_idx("item.stack_size")] == 1.0

    # (2, 4): Sink + 2 张脏盘子，洗了一半
    sc, sn = by_pos[(2, 4)]
    assert sc.tolist() == [codes.SINK, codes.SINK, 0, codes.DIRTY_PLATE, 0, 0, 0, 0, 0]
    assert sn[STATION_SCHEMA.num_idx("item.stack_size")] == 2.0
    assert sn[STATION_SCHEMA.num_idx("item.progress")] == pytest.approx(0.5)

    # (-1, 4): Hob 着火 + 烧焦的锅
    sc, sn = by_pos[(-1, 4)]
    assert sc.tolist() == [codes.HOB, codes.HOB, codes.POT, codes.BURNT, 0, 0, 0, 0, 0]
    assert sn[STATION_SCHEMA.num_idx("on_fire")] == 1.0
    assert sn[STATION_SCHEMA.num_idx("fire_strength")] == 1.0

    # (0, 4): 空台面正被引燃
    sc, sn = by_pos[(0, 4)]
    assert sc.tolist() == [codes.COUNTER] + [0] * ITEM_SCHEMA.n_codes
    assert sn[STATION_SCHEMA.num_idx("on_fire")] == 0.0
    assert sn[STATION_SCHEMA.num_idx("fire_strength")] == pytest.approx(0.82)
    approx(sn[STATION_SCHEMA.item_nums], [0] * ITEM_SCHEMA.n_nums)


def test_station_order():
    """9.2 节：按网格、最小 z、最小 x 排序。"""
    snap = snapshot(stations={"list": [
        station(1, "Counter", 3, 1), station(2, "Counter", -2, 1), station(3, "Counter", 5, -4),
        dict(station(4, "Counter", -9, -9), grid=1),
    ]})
    obs = encode(snap)
    pos_sl = STATION_SCHEMA.num_slice("pos")
    xs = [(round(float(obs.station_nums[i, pos_sl][0])), round(float(obs.station_nums[i, pos_sl][1])))
          for i in range(int(obs.station_mask.sum()))]
    assert xs == [(5, -4), (-2, 1), (3, 1), (-9, -9)]


# ---------- 第 7 节：厨师（含 prev_J/K/L 与手持物品） ----------

def test_chef_examples_and_prev_buttons():
    chef_pos = [-4.03 * CELL, 0.0, -2.79 * CELL]
    snap = snapshot(
        chefs=[
            {"player": 0, "pos": chef_pos, "facing": [0.0, 1.0], "velocity": [0, 0, 0],
             "aimingThrow": False, "operating": False,
             "jAction": "place", "jTarget": {"entityId": 1, "rel": [0.0, 1.0 * CELL]}, "kAction": None, "kTarget": None,
             "rlInput": {"driving": True, "direction": 1, "j": True, "k": False, "l": True}},
            {"player": 1, "pos": chef_pos, "facing": [0.79, -0.62], "velocity": [0, 0, 0],
             "aimingThrow": False, "operating": False,
             "jAction": "pickup", "jTarget": {"entityId": 2, "rel": [1.03 * CELL, -0.21 * CELL]}, "kAction": None, "kTarget": None,
             "rlInput": {"driving": True, "direction": 0, "j": False, "k": True, "l": False}},
        ],
        stations={"list": [station(1, "Hob", -4, -2), station(2, "Counter", -3, -3)]},
        items=[pot(20, chef_pos, ["SushiRice"], "Completed", 14.4, heldBy=0)],
    )
    obs = encode(snap)
    assert obs.warnings == []

    # 厨师 0：手持一锅煮熟的米（离焦 9.6s），上一步按了 J 和 L
    assert obs.chef_codes[0].tolist() == [0, codes.POT, codes.SUSHI_RICE_COOKED, 0, 0, 0, 0, 0]
    approx(obs.chef_nums[0, CHEF_SCHEMA.num_slice("pos")], [-4.03, -2.79])
    approx(obs.chef_nums[0, CHEF_SCHEMA.num_slice("facing")], [0, 1])
    approx(obs.chef_nums[0, CHEF_SCHEMA.num_slice("j_target_rel")], [0, 1])
    assert obs.chef_nums[0, CHEF_SCHEMA.num_idx("has_j_target")] == 1.0
    approx(obs.chef_nums[0, CHEF_SCHEMA.num_slice("k_target_rel")], [0, 0])
    assert obs.chef_nums[0, CHEF_SCHEMA.num_idx("has_k_target")] == 0.0
    approx(obs.chef_nums[0, CHEF_SCHEMA.num_slice("prev_buttons")], [1, 0, 1])
    approx(obs.chef_nums[0, CHEF_SCHEMA.num_slice("item.time_to_cook")], [0, 0, 0])
    approx(obs.chef_nums[0, CHEF_SCHEMA.num_slice("item.time_to_burn")], [0.96, 0.096, 0.0096])

    # 厨师 1：空手，上一步按了 K
    assert obs.chef_codes[1].tolist() == [0] * ITEM_SCHEMA.n_codes
    approx(obs.chef_nums[1, CHEF_SCHEMA.num_slice("facing")], [0.79, -0.62])
    approx(obs.chef_nums[1, CHEF_SCHEMA.num_slice("j_target_rel")], [1.03, -0.21])
    assert obs.chef_nums[1, CHEF_SCHEMA.num_idx("has_j_target")] == 1.0
    approx(obs.chef_nums[1, CHEF_SCHEMA.num_slice("prev_buttons")], [0, 1, 0])
    approx(obs.chef_nums[1, CHEF_SCHEMA.item_nums], [0] * ITEM_SCHEMA.n_nums)


def test_missing_rl_input_defaults_to_zero():
    snap = snapshot(chefs=[{"player": 0, "pos": w(0, 0), "facing": [1, 0], "velocity": [0, 0, 0],
                            "jAction": "drop", "jTarget": None, "kAction": "throw", "kTarget": None}])
    obs = encode(snap)
    assert obs.warnings == []
    approx(obs.chef_nums[0, CHEF_SCHEMA.num_slice("j_target_rel")], [0, 0])
    assert obs.chef_nums[0, CHEF_SCHEMA.num_idx("has_j_target")] == 0.0
    approx(obs.chef_nums[0, CHEF_SCHEMA.num_slice("k_target_rel")], [0, 0])
    assert obs.chef_nums[0, CHEF_SCHEMA.num_idx("has_k_target")] == 0.0
    approx(obs.chef_nums[0, CHEF_SCHEMA.num_slice("prev_buttons")], [0, 0, 0])


# ---------- 11.8 节：订单 ----------

def cucumber_roll(remaining, ratio):
    return {"recipe": "Sushi_Cucumber", "contents": ["Seaweed", "Pot[Cooked](SushiRice)", "Cucumber"],
            "remaining": remaining, "remainingRatio": ratio, "baseScore": 60}


def test_order_examples():
    shrimp = {"recipe": "Sushi_PlainPrawn", "contents": ["SushiPrawn"],
              "remaining": 73.0, "remainingRatio": 0.56, "baseScore": 20}
    obs = encode(snapshot(orders={"timerUntilOrder": 0, "active": [cucumber_roll(73.0, 0.56), shrimp]}))
    assert obs.order_codes[0].tolist() == [2, 4, 10, 0, 0, 0]
    assert obs.order_codes[1].tolist() == [8, 0, 0, 0, 0, 0]
    approx(obs.order_nums[0], [1, 0.73, 0.073, 0.56, 0.6, 1, 0, 0, 0, 0])
    approx(obs.order_nums[1], [1, 0.73, 0.073, 0.56, 0.2, 0, 1, 0, 0, 0])

    obs2 = encode(snapshot(orders={"timerUntilOrder": 0, "active": [
        cucumber_roll(126.4, 0.97), shrimp, cucumber_roll(104.0, 0.8)]}))
    approx(obs2.order_nums[0], [1, 1, 0.1264, 0.97, 0.6, 1, 0, 0, 0, 0], atol=1e-4)
    approx(obs2.order_nums[2], [1, 1, 0.104, 0.8, 0.6, 0, 0, 1, 0, 0])


# ---------- 12.6 节：全局 ----------

def test_global_examples():
    approx(encode(snapshot(flow={"timeRemaining": 100.0}, score={"multiplier": 2},
                           orders={"timerUntilOrder": 8.5, "active": []})).global_nums,
           [1, 1, 0.1, 2, 0.85, 0.085, 0.0085])
    approx(encode(snapshot(flow={"timeRemaining": 30.0}, score={"multiplier": 4},
                           orders={"timerUntilOrder": -9.5, "active": []})).global_nums,
           [1, 0.3, 0.03, 4, 0, 0, 0])
    approx(encode(snapshot(flow={"roundTimerType": "ServerUnlimitedRoundTimer"}, score={"multiplier": 0},
                           orders={"timerUntilOrder": 3.0, "active": []})).global_nums,
           [1, 1, 1, 0, 0.3, 0.03, 0.003])


# ---------- 13.3 节：物体编码的查法 ----------

def _encode_single_loose(item: dict):
    obs = encode(snapshot(items=[item]))
    assert obs.warnings == []
    return obs.loose_codes[0], obs.loose_nums[0]


def test_raw_ingredient_uses_next_prefab_node():
    raw_fish = loose_item(object="SushiFish", components=["ServerWorkableItem"], chopProgress=0.429,
                          nextPrefab={"object": "ChoppedSushiFish", "ingredient": "SushiFish"})
    lc, ln = _encode_single_loose(raw_fish)
    assert lc[LOOSE_SCHEMA.code_slice("item.contents")][0] == codes.FISH
    assert ln[LOOSE_SCHEMA.num_idx("item.progress")] == pytest.approx(0.429)


@pytest.mark.parametrize("prefab, node, expected", [
    ("ChoppedSushiFish", "SushiFish", codes.FISH_CHOPPED),
    ("NuggetChoppedChicken", "NuggetChicken", codes.CHICKEN_CHOPPED),
    ("Chopped_Potato", "Potato", codes.POTATO_CHOPPED),
    ("Seaweed", "Seaweed", codes.SEAWEED),
    ("SushiRice", "SushiRice", codes.SUSHI_RICE),
])
def test_ready_ingredient_uses_own_node(prefab, node, expected):
    lc, _ = _encode_single_loose(loose_item(object=prefab, ingredient=node))
    assert lc[LOOSE_SCHEMA.code_slice("item.contents")][0] == expected


@pytest.mark.parametrize("state, progress, expected", [
    ("Progressing", 4.6, codes.CHICKEN_CHOPPED),
    ("Completed", 11.2, codes.CHICKEN_FRIED),
    ("OverDoing", 17.0, codes.CHICKEN_FRIED),
    ("Ruined", 20.003, codes.BURNT),
])
def test_cooker_contents_follow_cooking_state(state, progress, expected):
    basket = loose_item(object="FrierBasket", components=["ServerIngredientContainer", "ServerCookingHandler"],
                        contents=["NuggetChicken"],
                        cooking={"state": state, "progress": progress, "cookingTime": 10.0, "cookingType": "DeepFatFryer"})
    lc, _ = _encode_single_loose(basket)
    assert lc[LOOSE_SCHEMA.code_idx("item.container")] == codes.FRYER_BASKET
    assert lc[LOOSE_SCHEMA.code_slice("item.contents")][0] == expected


def test_empty_pot_times_are_full_cook_time():
    """6.3 节：空的炊具，离熟 = 烹饪时长，离焦 = 2 × 烹饪时长。"""
    _, ln = _encode_single_loose(pot(1, w(0, 0), [], "Progressing", 0.0))
    approx(ln[LOOSE_SCHEMA.num_slice("item.time_to_cook")], T(12))
    approx(ln[LOOSE_SCHEMA.num_slice("item.time_to_burn")], T(24))


def test_plate_contents_from_fryer():
    plate = loose_item(components=["ServerPlate"],
                       contents=["DeepFatFryer[Cooked](Potato)", "DeepFatFryer[Cooked](NuggetChicken)"])
    lc, ln = _encode_single_loose(plate)
    assert lc[LOOSE_SCHEMA.code_idx("item.container")] == codes.PLATE
    assert ln[LOOSE_SCHEMA.num_idx("item.stack_size")] == 1.0
    assert lc[LOOSE_SCHEMA.code_slice("item.contents")].tolist() == [codes.POTATO_FRIED, codes.CHICKEN_FRIED, 0, 0, 0, 0]


@pytest.mark.parametrize("components, stack, expected_obj1, expected_container", [
    (["ServerDirtyPlateStack"], 3, codes.DIRTY_PLATE, 0),
    (["ServerCleanPlateStack"], 2, 0, codes.PLATE),
])
def test_plate_stacks(components, stack, expected_obj1, expected_container):
    lc, ln = _encode_single_loose(loose_item(components=components, stackSize=stack))
    assert lc[LOOSE_SCHEMA.code_idx("item.container")] == expected_container
    assert ln[LOOSE_SCHEMA.num_idx("item.stack_size")] == stack
    assert lc[LOOSE_SCHEMA.code_slice("item.contents")][0] == expected_obj1


def test_plate_stack_members_merge_into_stack():
    """6.5 节：沥水架上 4 张干净盘子，最上面放了熟米饭。"""
    members = [loose_item(entityId=100 + i, object="equipment_plate_01", components=["ServerPlate"],
                          pos=w(1, 4, 0.45), attached=True, contents=[]) for i in range(4)]
    members[-1]["contents"] = ["Pot[Cooked](SushiRice)"]
    stack = loose_item(entityId=99, object="CleanPlateStack", components=["ServerCleanPlateStack", "ServerStack"],
                       pos=w(1, 4, 0.45), attached=True, onStation={"entityId": 1}, stackSize=4,
                       stackItems=[m["entityId"] for m in members])
    obs = encode(snapshot(stations={"list": [station(1, "DryingRack", 1, 4)]}, items=[stack, *members]))
    assert obs.warnings == []
    assert obs.loose_mask.sum() == 0
    assert obs.station_codes[0, STATION_SCHEMA.item_codes].tolist() == [codes.DRYING_RACK, codes.PLATE, 4, 0, 0, 0, 0, 0]
    assert obs.station_nums[0, STATION_SCHEMA.num_idx("item.stack_size")] == 4.0


def test_dirty_stack_members_are_not_items():
    dirty = loose_item(object="DirtyPlateStack", components=["ServerDirtyPlateStack", "ServerStack"],
                       stackSize=3, stackItems=[74, 87, 94])
    lc, ln = _encode_single_loose(dirty)
    assert ln[LOOSE_SCHEMA.num_idx("item.stack_size")] == 3.0
    assert lc[LOOSE_SCHEMA.code_slice("item.contents")][0] == codes.DIRTY_PLATE


def test_attached_item_without_owner_warns():
    obs = encode(snapshot(items=[loose_item(ingredient="Seaweed", attached=True)]))
    assert obs.loose_mask.sum() == 1
    assert len(obs.warnings) == 1


def test_unknown_things_become_1_with_warning():
    obs = encode(snapshot(
        items=[loose_item(object="Burger", ingredient="BurgerBun")],
        stations={"list": [station(1, "Conveyor", 0, 0)]},
    ))
    assert obs.loose_codes[0, LOOSE_SCHEMA.code_slice("item.contents")][0] == codes.UNKNOWN
    assert obs.station_codes[0, STATION_SCHEMA.code_idx("kind")] == codes.UNKNOWN
    assert len(obs.warnings) == 2


# ---------- 归属和坐标 ----------

def test_each_item_appears_once():
    snap = snapshot(
        chefs=[{"player": 0, "pos": w(0, 0), "facing": [1, 0], "velocity": [0, 0, 0]}],
        stations={"list": [station(1, "Counter", 1, 0)]},
        items=[
            loose_item(entityId=1, ingredient="Seaweed", heldBy=0),
            loose_item(entityId=2, ingredient="Seaweed", onStation={"entityId": 1}, pos=w(1, 0)),
            loose_item(entityId=3, ingredient="Seaweed", pos=w(4, 4), velocity=[1.2 * 5, 1.0, 0.0]),
        ],
    )
    obs = encode(snap)
    assert obs.chef_codes[0, CHEF_SCHEMA.code_slice("item.contents")][0] == codes.SEAWEED
    assert obs.station_codes[0, STATION_SCHEMA.code_slice("item.contents")][0] == codes.SEAWEED
    assert obs.station_codes[0, STATION_SCHEMA.code_idx("item.station")] == codes.COUNTER
    assert obs.loose_mask.sum() == 1
    approx(obs.loose_nums[0, LOOSE_SCHEMA.num_slice("item.pos")], [4, 4])
    approx(obs.loose_nums[0, LOOSE_SCHEMA.num_slice("item.vel")], [5, 0])


def test_rotated_grid_uses_grid_axes():
    snap = snapshot(grids=[{"index": 0, "cell0Pos": [10.0, 0.0, 10.0], "rotationY": 90.0, "cellSize": [CELL, 1, CELL]}],
                    items=[loose_item(ingredient="Seaweed", pos=[10.0, 0.0, 10.0 - CELL])])
    obs = encode(snap)
    approx(obs.loose_nums[0, LOOSE_SCHEMA.num_slice("item.pos")], [1, 0], atol=1e-6)


# ---------- 13.1 节：输出形式 ----------

def test_output_shapes_and_masks():
    snap = snapshot(
        chefs=[{"player": 1, "pos": w(0, 0), "facing": [1, 0], "velocity": [0, 0, 0]},
               {"player": 0, "pos": w(1, 1), "facing": [1, 0], "velocity": [0, 0, 0]}],
        stations={"list": [station(1, "Counter", 0, 0), station(2, "Hob", 1, 0)]},
        items=[loose_item(ingredient="Seaweed")],
        orders={"timerUntilOrder": 1.0, "active": [cucumber_roll(50, 0.5)]},
    )
    obs = encode(snap)
    assert obs.global_nums.shape == (GLOBAL_SCHEMA.n_nums,)
    assert (obs.order_codes.shape, obs.order_nums.shape) == ((MAX_ORDERS, ORDER_SCHEMA.n_codes), (MAX_ORDERS, ORDER_SCHEMA.n_nums))
    assert (obs.chef_codes.shape, obs.chef_nums.shape) == ((MAX_CHEFS, CHEF_SCHEMA.n_codes), (MAX_CHEFS, CHEF_SCHEMA.n_nums))
    assert (obs.station_codes.shape, obs.station_nums.shape) == ((MAX_STATIONS, STATION_SCHEMA.n_codes), (MAX_STATIONS, STATION_SCHEMA.n_nums))
    assert (obs.loose_codes.shape, obs.loose_nums.shape) == ((MAX_LOOSE, LOOSE_SCHEMA.n_codes), (MAX_LOOSE, LOOSE_SCHEMA.n_nums))
    assert obs.order_mask.sum() == 1 and obs.chef_mask.sum() == 2
    assert obs.station_mask.sum() == 2 and obs.loose_mask.sum() == 1

    total = sum(a.size for a in (obs.global_nums, obs.order_codes, obs.order_nums, obs.chef_codes, obs.chef_nums,
                                 obs.station_codes, obs.station_nums, obs.loose_codes, obs.loose_nums))
    assert total == TOTAL_OBS_DIM == 3707

    assert obs.order_codes[0].tolist() == [2, 4, 10, 0, 0, 0]
    assert obs.station_codes[1, STATION_SCHEMA.code_idx("kind")] == codes.HOB
    assert obs.loose_codes[0, LOOSE_SCHEMA.code_slice("item.contents")][0] == codes.SEAWEED
    assert obs.loose_ids.shape == (MAX_LOOSE,) and obs.loose_ids.dtype == np.int64
    assert obs.loose_ids[0] == 99 and (obs.loose_ids[1:] == NO_ENTITY_ID).all()
    assert obs.chef_held_ids.shape == (MAX_CHEFS,) and obs.chef_held_ids.dtype == np.int64
    assert (obs.chef_held_ids == NO_ENTITY_ID).all()
    assert "loose_ids" not in to_dict(obs)
    assert "chef_held_ids" not in to_dict(obs)
    approx(obs.chef_nums[0, CHEF_SCHEMA.num_slice("pos")], [1.0, 1.0])


# ---------- 7.3 节：J、K 目标标记 ----------

def test_target_flags_on_station_rows():
    snap = snapshot(
        chefs=[chef(1, j=2, k=2), chef(0, j=2)],  # 玩家 0 是第 1 位厨师
        stations={"list": [station(1, "Counter", 0, 0), station(2, "ChoppingBoard", 1, 0)]},
    )
    obs = encode(snap)
    assert obs.warnings == []
    assert obs.station_nums[0, STATION_SCHEMA.num_slice("j_target_flags")].tolist() == flag_vec()
    assert obs.station_nums[0, STATION_SCHEMA.num_slice("k_target_flags")].tolist() == flag_vec()
    assert obs.station_nums[1, STATION_SCHEMA.num_slice("j_target_flags")].tolist() == flag_vec(0, 1)
    assert obs.station_nums[1, STATION_SCHEMA.num_slice("k_target_flags")].tolist() == flag_vec(1)


def test_target_flags_doc_example():
    snap = snapshot(chefs=[chef(0, j=1), chef(1, k=1)],
                    stations={"list": [station(1, "Counter", 1, 0, onFire=False, fireStrength=0.0)]})
    obs = encode(snap)
    assert obs.warnings == []
    assert obs.station_codes[0, STATION_SCHEMA.code_idx("kind")] == codes.COUNTER
    assert obs.station_nums[0, STATION_SCHEMA.num_slice("j_target_flags")].tolist() == flag_vec(0)
    assert obs.station_nums[0, STATION_SCHEMA.num_slice("k_target_flags")].tolist() == flag_vec(1)


def test_target_item_on_station_flags_the_station():
    snap = snapshot(chefs=[chef(0, j=10)], stations={"list": [station(1, "Counter", 0, 0)]},
                    items=[loose_item(entityId=10, ingredient="Seaweed", onStation={"entityId": 1})])
    obs = encode(snap)
    assert obs.warnings == []
    assert obs.station_nums[0, STATION_SCHEMA.num_slice("j_target_flags")].tolist() == flag_vec(0)


def test_target_flags_on_loose_rows():
    members = [loose_item(entityId=100 + i, components=["ServerPlate"], attached=True, contents=[]) for i in range(2)]
    stack = loose_item(entityId=50, components=["ServerCleanPlateStack", "ServerStack"], stackSize=2,
                       stackItems=[m["entityId"] for m in members], pos=w(3, 0))
    snap = snapshot(chefs=[chef(0, j=101), chef(1, j=7)],
                    items=[loose_item(entityId=7, ingredient="Seaweed"), stack, *members])
    obs = encode(snap)
    assert obs.warnings == []
    by_x = {round(float(obs.loose_nums[i, LOOSE_SCHEMA.num_slice("item.pos")][0])): obs.loose_nums[i]
            for i in range(int(obs.loose_mask.sum()))}
    assert by_x[3][LOOSE_SCHEMA.num_slice("j_target_flags")].tolist() == flag_vec(0)
    assert by_x[0][LOOSE_SCHEMA.num_slice("j_target_flags")].tolist() == flag_vec(1)


def test_held_target_is_not_flagged():
    snap = snapshot(chefs=[chef(0, k=5)], stations={"list": [station(1, "Counter", 0, 0)]},
                    items=[loose_item(entityId=5, components=["ServerFireExtinguishSpray"], heldBy=0)])
    obs = encode(snap)
    assert obs.warnings == []
    assert obs.station_nums[0, STATION_SCHEMA.num_slice("k_target_flags")].tolist() == flag_vec()
    assert obs.chef_held_ids[0] == 5 and (obs.chef_held_ids[1:] == NO_ENTITY_ID).all()


def test_unknown_target_warns():
    obs = encode(snapshot(chefs=[chef(0, j=404)], stations={"list": [station(1, "Counter", 0, 0)]}))
    assert len(obs.warnings) == 1
    assert obs.station_nums[0, STATION_SCHEMA.num_slice("j_target_flags")].tolist() == flag_vec()


# ---------- 真实录像端到端验证 prev_buttons ----------

def test_real_recording_prev_buttons_match_previous_action():
    """真实录像里，第 t+1 帧编码出的 prev_buttons 必须与第 t 步动作的 J/K/L 逐位一致。"""
    rec_root = Path(__file__).resolve().parents[1] / "recordings"
    episodes = find_episodes(rec_root) if rec_root.exists() else []
    if not episodes:
        pytest.skip("本地没有录像目录")
    ep = load_episode(episodes[-1])
    arrays = episode_arrays(ep)
    assert arrays["warnings"] == []

    prev_sl = CHEF_SCHEMA.num_slice("prev_buttons")
    n_chefs = ep.actions.shape[1]
    encoded_prev = arrays["obs"]["chef_nums"][1:, :n_chefs, prev_sl]  # [T, n_chefs, 3]
    actual_buttons = ep.actions[:, :, 1:4].astype(np.float32)         # [T, n_chefs, 3]
    np.testing.assert_array_equal(encoded_prev, actual_buttons)

    # loose_ids 与 loose_mask 逐帧一致：有效槽位有正 entityId，补位槽位为 NO_ENTITY_ID (-1)
    loose_mask = arrays["obs"]["loose_mask"] > 0.5
    loose_ids = arrays["loose_ids"]
    assert loose_ids.shape == (ep.n_steps + 1, MAX_LOOSE) and loose_ids.dtype == np.int64
    assert (loose_ids[loose_mask] > 0).all()
    assert (loose_ids[~loose_mask] == NO_ENTITY_ID).all()

    chef_held_ids = arrays["chef_held_ids"]
    assert chef_held_ids.shape == (ep.n_steps + 1, MAX_CHEFS) and chef_held_ids.dtype == np.int64
    chef_codes = arrays["obs"]["chef_codes"]
    has_held = (chef_codes[:, :, 0] != 0) | (chef_codes[:, :, 1:7] != 0).any(axis=-1)
    assert (chef_held_ids[has_held] > 0).all()
    assert (chef_held_ids[~has_held] == NO_ENTITY_ID).all()
