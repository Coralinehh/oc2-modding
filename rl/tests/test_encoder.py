"""编码器测试。期望值直接取自 doc/rl_obs_encoding.zh-CN.md 的示例。

测试用的快照是手工拼的最小字典，格式和 StateSnapshot.cs 的输出一致。网格 0 的格子 0
放在世界原点、格子边长 1.2，所以“位于 (x, z) 格”的世界坐标就是 (1.2x, ?, 1.2z)。
"""

from __future__ import annotations

import numpy as np
import pytest

from oc2rl import T, encode, encode_rows
from oc2rl import codes
from oc2rl.encoder import (
    CHEF_DIM, ITEM_DIM, LOOSE_DIM, MAX_CHEFS, MAX_LOOSE, MAX_ORDERS, MAX_STATIONS, ORDER_DIM, STATION_DIM,
    STATION_OWN_DIM, TARGET_DIM,
)

CELL = 1.2
L = TARGET_DIM       # 散放物品行里 item 的起始列（前面是 J、K 目标标记）
S = STATION_OWN_DIM  # 工作台行里 item 的起始列
NO_FLAGS = [0] * TARGET_DIM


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
            # 按放入顺序，故意不排序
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


# ---------- 9.6 节：工作台（含 6.5 节的 item 完整向量） ----------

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
    rows = encode_rows(snap)
    assert rows.warnings == []
    by_pos = {(round(r[1]), round(r[2])): r for r in rows.stations}

    approx(by_pos[(-3, -3)], [2, -3, -3, 1, 1, 0, 0] + NO_FLAGS + [
                              -3, -3, 0, 0, 2, 0, 0, 0, 0, 17, 1, 0, 0, 0, 0, 0, 0, 2, 0, 4, 6, 0, 0, 0])
    approx(by_pos[(2, 4)], [9, 2, 4, 1, 1, 0, 0] + NO_FLAGS + [
                            2, 4, 0, 0, 9, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 18, 0.5, 0, 0, 0, 0, 0])
    approx(by_pos[(-1, 4)], [4, -1, 4, 1, 1, 1, 1] + NO_FLAGS + [
                             -1, 4, 0, 0, 4, 0, 0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 22, 0, 0, 0, 0, 0, 0])
    approx(by_pos[(0, 4)], [2, 0, 4, 1, 1, 0, 0.82] + NO_FLAGS + [0] * ITEM_DIM)


def test_station_order():
    """9.2 节：按网格、最小 z、最小 x 排序。"""
    snap = snapshot(stations={"list": [
        station(1, "Counter", 3, 1), station(2, "Counter", -2, 1), station(3, "Counter", 5, -4),
        dict(station(4, "Counter", -9, -9), grid=1),
    ]})
    xs = [(round(r[1]), round(r[2])) for r in encode_rows(snap).stations]
    assert xs == [(5, -4), (-2, 1), (3, 1), (-9, -9)]


# ---------- 7.6 节：厨师（含 6.5 节“手上一锅煮熟的米”） ----------

def test_chef_examples():
    chef_pos = [-4.03 * CELL, 0.0, -2.79 * CELL]
    snap = snapshot(
        chefs=[
            {"player": 0, "pos": chef_pos, "facing": [0.0, 1.0], "velocity": [0, 0, 0],
             "aimingThrow": False, "operating": False,
             "jAction": "place", "jTarget": {"entityId": 1, "rel": [0.0, 1.0 * CELL]}, "kAction": None, "kTarget": None},
            {"player": 1, "pos": chef_pos, "facing": [0.79, -0.62], "velocity": [0, 0, 0],
             "aimingThrow": False, "operating": False,
             "jAction": "pickup", "jTarget": {"entityId": 2, "rel": [1.03 * CELL, -0.21 * CELL]}, "kAction": None, "kTarget": None},
        ],
        stations={"list": [station(1, "Hob", -4, -2), station(2, "Counter", -3, -3)]},
        items=[pot(20, chef_pos, ["SushiRice"], "Completed", 14.4, heldBy=0)],
    )
    rows = encode_rows(snap)
    assert rows.warnings == []
    held_pot = [-4.03, -2.79, 0, 0, 0, 1, 0, 0, 0, 20, 0, 0, 0, 0, 0.96, 0.096, 0.0096, 4, 0, 0, 0, 0, 0, 0]
    approx(rows.chefs[0], [-4.03, -2.79, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0] + held_pot)
    approx(rows.chefs[1], [-4.03, -2.79, 0.79, -0.62, 0, 0, 0, 0, 1.03, -0.21, 1, 0, 0, 0] + [0] * ITEM_DIM)


def test_drop_means_no_j_target():
    """13.2 节：J 键丢在地上时没有目标。"""
    snap = snapshot(chefs=[{"player": 0, "pos": w(0, 0), "facing": [1, 0], "velocity": [0, 0, 0],
                            "jAction": "drop", "jTarget": None, "kAction": "throw", "kTarget": None}])
    approx(encode_rows(snap).chefs[0][8:14], [0] * 6)


# ---------- 11.8 节：订单 ----------

def cucumber_roll(remaining, ratio):
    return {"recipe": "Sushi_Cucumber", "contents": ["Seaweed", "Pot[Cooked](SushiRice)", "Cucumber"],
            "remaining": remaining, "remainingRatio": ratio, "baseScore": 60}


def test_order_examples():
    shrimp = {"recipe": "Sushi_PlainPrawn", "contents": ["SushiPrawn"],
              "remaining": 73.0, "remainingRatio": 0.56, "baseScore": 20}
    rows = encode_rows(snapshot(orders={"timerUntilOrder": 0, "active": [cucumber_roll(73.0, 0.56), shrimp]}))
    approx(rows.orders[0], [2, 4, 10, 0, 0, 0, 1, 0.73, 0.073, 0.56, 0.6, 1, 0, 0, 0, 0])
    approx(rows.orders[1], [8, 0, 0, 0, 0, 0, 1, 0.73, 0.073, 0.56, 0.2, 0, 1, 0, 0, 0])

    # 同一时刻：第 1 单过期重置后仍在最左边，第 3 单剩 104 秒
    rows = encode_rows(snapshot(orders={"timerUntilOrder": 0, "active": [
        cucumber_roll(126.4, 0.97), shrimp, cucumber_roll(104.0, 0.8)]}))
    approx(rows.orders[0], [2, 4, 10, 0, 0, 0, 1, 1, 0.126, 0.97, 0.6, 1, 0, 0, 0, 0], atol=1e-3)
    approx(rows.orders[2], [2, 4, 10, 0, 0, 0, 1, 1, 0.104, 0.8, 0.6, 0, 0, 1, 0, 0])


# ---------- 12.6 节：全局 ----------

def test_global_examples():
    approx(encode_rows(snapshot(flow={"timeRemaining": 100.0}, score={"multiplier": 2},
                                orders={"timerUntilOrder": 8.5, "active": []})).global_row,
           [1, 1, 0.1, 2, 0.85, 0.085, 0.0085])
    approx(encode_rows(snapshot(flow={"timeRemaining": 30.0}, score={"multiplier": 4},
                                orders={"timerUntilOrder": -9.5, "active": []})).global_row,
           [1, 0.3, 0.03, 4, 0, 0, 0])
    # 无限时：快照里没有 timeRemaining
    approx(encode_rows(snapshot(flow={"roundTimerType": "ServerUnlimitedRoundTimer"}, score={"multiplier": 0},
                                orders={"timerUntilOrder": 3.0, "active": []})).global_row,
           [1, 1, 1, 0, 0.3, 0.03, 0.003])


# ---------- 13.3 节：物体编码的查法 ----------

def loose_item(**fields) -> dict:
    item = {"object": "x", "entityId": 99, "pos": w(0, 0), "velocity": [0, 0, 0], "components": []}
    item.update(fields)
    return item


def obj1(item: dict) -> float:
    rows = encode_rows(snapshot(items=[item]))
    assert rows.warnings == []
    return rows.loose[0][L + 17]


def test_raw_ingredient_uses_next_prefab_node():
    raw_fish = loose_item(object="SushiFish", components=["ServerWorkableItem"], chopProgress=0.429,
                          nextPrefab={"object": "ChoppedSushiFish", "ingredient": "SushiFish"})
    row = encode_rows(snapshot(items=[raw_fish])).loose[0][L:]
    assert row[17] == codes.FISH
    assert row[18] == pytest.approx(0.429)


@pytest.mark.parametrize("prefab, node, expected", [
    ("ChoppedSushiFish", "SushiFish", codes.FISH_CHOPPED),
    ("NuggetChoppedChicken", "NuggetChicken", codes.CHICKEN_CHOPPED),  # 预制体名没有统一规律
    ("Chopped_Potato", "Potato", codes.POTATO_CHOPPED),
    ("Seaweed", "Seaweed", codes.SEAWEED),
    ("SushiRice", "SushiRice", codes.SUSHI_RICE),
])
def test_ready_ingredient_uses_own_node(prefab, node, expected):
    assert obj1(loose_item(object=prefab, ingredient=node)) == expected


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
    row = encode_rows(snapshot(items=[basket])).loose[0][L:]
    assert row[9] == codes.FRYER_BASKET
    assert row[17] == expected


def test_empty_pot_times_are_full_cook_time():
    """6.3 节：空的炊具，离熟 = 烹饪时长，离焦 = 2 × 烹饪时长。"""
    row = encode_rows(snapshot(items=[pot(1, w(0, 0), [], "Progressing", 0.0)])).loose[0][L:]
    approx(row[11:17], T(12) + T(24))


def test_plate_contents_from_fryer():
    plate = loose_item(components=["ServerPlate"],
                       contents=["DeepFatFryer[Cooked](Potato)", "DeepFatFryer[Cooked](NuggetChicken)"])
    row = encode_rows(snapshot(items=[plate])).loose[0][L:]
    assert (row[9], row[10], row[17], row[19]) == (codes.PLATE, 1, codes.POTATO_FRIED, codes.CHICKEN_FRIED)


@pytest.mark.parametrize("components, stack, expected_obj1, expected_container", [
    (["ServerDirtyPlateStack"], 3, codes.DIRTY_PLATE, 0),
    (["ServerCleanPlateStack"], 2, 0, codes.PLATE),
])
def test_plate_stacks(components, stack, expected_obj1, expected_container):
    row = encode_rows(snapshot(items=[loose_item(components=components, stackSize=stack)])).loose[0][L:]
    assert (row[9], row[10], row[17]) == (expected_container, stack, expected_obj1)


def test_plate_stack_members_merge_into_stack():
    """6.5 节：沥水架上 4 张干净盘子，最上面放了熟米饭。堆里的盘子是吸附在堆上的真实物体。"""
    members = [loose_item(entityId=100 + i, object="equipment_plate_01", components=["ServerPlate"],
                          pos=w(1, 4, 0.45), attached=True, contents=[]) for i in range(4)]
    members[-1]["contents"] = ["Pot[Cooked](SushiRice)"]  # 最上面那张
    stack = loose_item(entityId=99, object="CleanPlateStack", components=["ServerCleanPlateStack", "ServerStack"],
                       pos=w(1, 4, 0.45), attached=True, onStation={"entityId": 1}, stackSize=4,
                       stackItems=[m["entityId"] for m in members])
    rows = encode_rows(snapshot(stations={"list": [station(1, "DryingRack", 1, 4)]}, items=[stack, *members]))
    assert rows.warnings == []
    assert rows.loose == []
    approx(rows.stations[0][S:], [1, 4, 0, 0, 10, 0, 0, 0, 0, 17, 4, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0])


def test_dirty_stack_members_are_not_items():
    """脏盘子堆的成员不在物品列表里，这是正常的，不应该报警。"""
    dirty = loose_item(object="DirtyPlateStack", components=["ServerDirtyPlateStack", "ServerStack"],
                       stackSize=3, stackItems=[74, 87, 94])
    rows = encode_rows(snapshot(items=[dirty]))
    assert rows.warnings == []
    assert (rows.loose[0][L + 10], rows.loose[0][L + 17]) == (3, codes.DIRTY_PLATE)


def test_attached_item_without_owner_warns():
    rows = encode_rows(snapshot(items=[loose_item(ingredient="Seaweed", attached=True)]))
    assert len(rows.loose) == 1
    assert len(rows.warnings) == 1


def test_unknown_things_become_1_with_warning():
    rows = encode_rows(snapshot(
        items=[loose_item(object="Burger", ingredient="BurgerBun")],
        stations={"list": [station(1, "Conveyor", 0, 0)]},
    ))
    assert rows.loose[0][L + 17] == codes.UNKNOWN
    assert rows.stations[0][0] == codes.UNKNOWN
    assert len(rows.warnings) == 2


# ---------- 归属和坐标 ----------

def test_each_item_appears_once():
    """10.1 节：手上的写在厨师里，工作台上的写在工作台里，其余写在散放物品里。"""
    snap = snapshot(
        chefs=[{"player": 0, "pos": w(0, 0), "facing": [1, 0], "velocity": [0, 0, 0]}],
        stations={"list": [station(1, "Counter", 1, 0)]},
        items=[
            loose_item(entityId=1, ingredient="Seaweed", heldBy=0),
            loose_item(entityId=2, ingredient="Seaweed", onStation={"entityId": 1}, pos=w(1, 0)),
            loose_item(entityId=3, ingredient="Seaweed", pos=w(4, 4), velocity=[1.2 * 5, 1.0, 0.0]),
        ],
    )
    rows = encode_rows(snap)
    assert rows.chefs[0][14 + 17] == codes.SEAWEED and rows.chefs[0][14 + 5] == 1   # 所在厨师 = 第 1 位
    assert rows.stations[0][S + 17] == codes.SEAWEED and rows.stations[0][S + 4] == codes.COUNTER
    assert len(rows.loose) == 1
    approx(rows.loose[0][L:L + 4], [4, 4, 5, 0])  # 位置 (4, 4) 格，速度 5 格/秒（只取 x、z）


def test_rotated_grid_uses_grid_axes():
    """4.1 节：用网格 0 自己的坐标轴。网格绕 y 转 90° 时，局部 +x 在世界 −z 方向。"""
    snap = snapshot(grids=[{"index": 0, "cell0Pos": [10.0, 0.0, 10.0], "rotationY": 90.0, "cellSize": [CELL, 1, CELL]}],
                    items=[loose_item(ingredient="Seaweed", pos=[10.0, 0.0, 10.0 - CELL])])
    approx(encode_rows(snap).loose[0][L:L + 2], [1, 0], atol=1e-9)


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
    assert obs.global_nums.shape == (7,)
    assert (obs.order_codes.shape, obs.order_nums.shape) == ((MAX_ORDERS, 6), (MAX_ORDERS, ORDER_DIM - 6))
    assert (obs.chef_codes.shape, obs.chef_nums.shape) == ((MAX_CHEFS, 8), (MAX_CHEFS, CHEF_DIM - 8))
    assert (obs.station_codes.shape, obs.station_nums.shape) == ((MAX_STATIONS, 9), (MAX_STATIONS, STATION_DIM - 9))
    assert (obs.loose_codes.shape, obs.loose_nums.shape) == ((MAX_LOOSE, 8), (MAX_LOOSE, LOOSE_DIM - 8))
    assert obs.order_mask.sum() == 1 and obs.chef_mask.sum() == 2
    assert obs.station_mask.sum() == 2 and obs.loose_mask.sum() == 1

    total = sum(a.size for a in (obs.global_nums, obs.order_codes, obs.order_nums, obs.chef_codes, obs.chef_nums,
                                 obs.station_codes, obs.station_nums, obs.loose_codes, obs.loose_nums))
    assert total == 4159  # 0.1 节

    assert obs.order_codes[0].tolist() == [2, 4, 10, 0, 0, 0]
    assert obs.station_codes[1, 0] == codes.HOB
    assert obs.loose_codes[0, 2] == codes.SEAWEED       # 编码字段第 3 列 = 物体 1
    assert obs.chef_nums[0, 0:2].tolist() == [1.0, 1.0]  # 玩家 0 排在第 1 行


# ---------- 7.3 节：J、K 目标标记 ----------

def chef(player: int, j: int | None = None, k: int | None = None, **extra) -> dict:
    c = {"player": player, "pos": w(0, 0), "facing": [1, 0], "velocity": [0, 0, 0],
         "jTarget": None if j is None else {"entityId": j, "object": f"t{j}", "rel": [CELL, 0.0]},
         "kTarget": None if k is None else {"entityId": k, "object": f"t{k}", "rel": [CELL, 0.0]}}
    c.update(extra)
    return c


def flags(*on: int) -> list[int]:
    row = [0] * TARGET_DIM
    for i in on:
        row[i] = 1
    return row


def test_target_flags_on_station_rows():
    """第 k 位厨师的 J 目标标在第 k 位，K 目标标在第 MAX_CHEFS + k 位；两位厨师可以瞄准同一个工作台。"""
    snap = snapshot(
        chefs=[chef(1, j=2, k=2), chef(0, j=2)],  # 玩家 0 是第 1 位厨师
        stations={"list": [station(1, "Counter", 0, 0), station(2, "ChoppingBoard", 1, 0)]},
    )
    rows = encode_rows(snap)
    assert rows.warnings == []
    assert rows.stations[0][7:S] == flags()
    assert rows.stations[1][7:S] == flags(0, 1, MAX_CHEFS + 1)


def test_target_flags_doc_example():
    """9.6 节：位于 (1, 0) 的空台面，第 1 位厨师的 J 目标、第 2 位厨师的 K 目标。"""
    snap = snapshot(chefs=[chef(0, j=1), chef(1, k=1)],
                    stations={"list": [station(1, "Counter", 1, 0, onFire=False, fireStrength=0.0)]})
    rows = encode_rows(snap)
    assert rows.warnings == []
    approx(rows.stations[0], [2, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0] + [0] * ITEM_DIM)


def test_target_item_on_station_flags_the_station():
    snap = snapshot(chefs=[chef(0, j=10)], stations={"list": [station(1, "Counter", 0, 0)]},
                    items=[loose_item(entityId=10, ingredient="Seaweed", onStation={"entityId": 1})])
    rows = encode_rows(snap)
    assert rows.warnings == []
    assert rows.stations[0][7:S] == flags(0)


def test_target_flags_on_loose_rows():
    """散放物品；盘子堆的成员指向堆所在的那一行。"""
    members = [loose_item(entityId=100 + i, components=["ServerPlate"], attached=True, contents=[]) for i in range(2)]
    stack = loose_item(entityId=50, components=["ServerCleanPlateStack", "ServerStack"], stackSize=2,
                       stackItems=[m["entityId"] for m in members], pos=w(3, 0))
    snap = snapshot(chefs=[chef(0, j=101), chef(1, j=7)],
                    items=[loose_item(entityId=7, ingredient="Seaweed"), stack, *members])
    rows = encode_rows(snap)
    assert rows.warnings == []
    by_x = {round(r[L]): r for r in rows.loose}  # 用位置 x 区分两行
    assert by_x[3][:L] == flags(0)
    assert by_x[0][:L] == flags(1)


def test_held_target_is_not_flagged():
    """拿着灭火器时，K 目标是手上的灭火器本身：不标，也不报警。"""
    snap = snapshot(chefs=[chef(0, k=5)], stations={"list": [station(1, "Counter", 0, 0)]},
                    items=[loose_item(entityId=5, components=["ServerFireExtinguishSpray"], heldBy=0)])
    rows = encode_rows(snap)
    assert rows.warnings == []
    assert rows.stations[0][7:S] == flags()


def test_unknown_target_warns():
    rows = encode_rows(snapshot(chefs=[chef(0, j=404)], stations={"list": [station(1, "Counter", 0, 0)]}))
    assert len(rows.warnings) == 1
    assert rows.stations[0][7:S] == flags()


def test_target_flags_in_packed_output():
    """13.1 节：标记是数值字段。工作台在数值字段第 6–13 列（前 6 列是位置、占地、着火、火势），散放物品在第 0–7 列。"""
    snap = snapshot(chefs=[chef(0, j=1, k=7)], stations={"list": [station(1, "Counter", 0, 0)]},
                    items=[loose_item(entityId=7, ingredient="Seaweed", pos=w(2, 2))])
    obs = encode(snap)
    assert obs.station_nums[0, 6:14].tolist() == flags(0)
    assert obs.loose_nums[0, 0:8].tolist() == flags(MAX_CHEFS)
    assert obs.loose_nums[0, 8:10].tolist() == [2, 2]  # 后面接 item 的位置
