"""目标条件化专家策略（oc2rl.expert）的单元测试与闭环厨房仿真验证。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import pytest

from oc2rl.codes import (
    BIN,
    BURNT,
    CHOPPING_BOARD,
    COUNTER,
    CRATES,
    CUCUMBER,
    CUCUMBER_CHOPPED,
    EMPTY,
    EXTINGUISHER,
    FISH,
    FISH_CHOPPED,
    HOB,
    PLATE,
    PLATE_RETURN,
    POT,
    SEAWEED,
    SERVING_WINDOW,
    SUSHI_RICE,
    SUSHI_RICE_COOKED,
)
from oc2rl.collect import collect
from oc2rl.encoder import encode
from oc2rl.env import observation_space, to_dict
from oc2rl.expert import (
    ExpertConfig,
    GoalExpertPolicy,
    KitchenGrid,
    TargetSelector,
    _DIR_VECS,
    parse_obs,
)
from oc2rl.schema import (
    CHEF_SCHEMA,
    ENTITY_SCHEMAS,
    GLOBAL_SCHEMA,
    LOOSE_SCHEMA,
    ORDER_SCHEMA,
    STATION_SCHEMA,
)

FIXTURES = Path(__file__).parent / "fixtures"


# ---------- 轻量 Story 1-2 闭环仿真器（用于验证双厨师端到端做菜交单） ----------


class MiniSushiKitchen:
    """极简 Story 1-2 闭环仿真器：精确复现 24 工作台、移动、J 上升沿、K 切菜、煮饭、合菜与交单。"""

    def __init__(self, order_recipes: list[tuple[int, ...]] | None = None):
        self.order_pool = order_recipes or [(SEAWEED, SUSHI_RICE_COOKED, FISH_CHOPPED)]
        self.chefs = [
            {"x": -4.0, "z": 1.0, "fx": 0.0, "fz": -1.0, "op": False, "pb": [0, 0, 0], "container": EMPTY, "contents": []},
            {"x": 2.0, "z": -1.0, "fx": 0.0, "fz": -1.0, "op": False, "pb": [0, 0, 0], "container": EMPTY, "contents": []},
        ]
        # 复刻真实 Story 1-2 的 24 座工作台布局
        self.stations: list[dict] = []
        def add_st(kind: int, x: float, z: float, sx: float = 1.0, sz: float = 1.0, container: int = EMPTY, contents: list[int] | None = None):
            self.stations.append({
                "kind": kind, "x": x, "z": z, "sx": sx, "sz": sz,
                "on_fire": False, "container": container, "contents": list(contents or []),
                "progress": 0.0, "cook_ticks": 0,
            })

        for x in (-6.0, -5.0, -4.0, -3.0):
            add_st(COUNTER, x, -4.0)
        add_st(BIN, -2.0, -4.0)
        add_st(COUNTER, -1.0, -4.0, container=PLATE)
        for x in (0.0, 1.0, 2.0):
            add_st(HOB, x, -4.0, container=POT)
        add_st(COUNTER, 3.0, -4.0, container=PLATE)
        add_st(COUNTER, 4.0, -4.0)

        add_st(CRATES["SushiRice"], -2.0, 0.0)
        add_st(CRATES["SushiFish"], -1.0, 0.0)
        add_st(CRATES["Seaweed"], 0.0, 0.0)
        # 若测试多菜谱（含黄瓜），把 (-6,-4) 改为黄瓜箱
        if any(CUCUMBER_CHOPPED in r for r in self.order_pool):
            self.stations[0]["kind"] = CRATES["Cucumber"]

        add_st(COUNTER, -6.0, 3.0, contents=[EXTINGUISHER])
        add_st(COUNTER, -5.0, 3.0)
        for x in (-4.0, -3.0, -2.0):
            add_st(CHOPPING_BOARD, x, 3.0)
        add_st(COUNTER, -1.0, 3.0, container=PLATE)
        add_st(COUNTER, 0.0, 3.0, container=PLATE)
        add_st(PLATE_RETURN, 1.0, 3.0)
        add_st(SERVING_WINDOW, 2.5, 3.0, sx=2.0, sz=1.0)
        add_st(COUNTER, 4.0, 3.0)

        self.orders: list[dict] = [
            {"needs": tuple(self.order_pool[i % len(self.order_pool)]), "rem": 1.0 - 0.1 * i}
            for i in range(4)
        ]
        self.delivered_recipes: list[tuple[int, ...]] = []
        self.delivered_slots: list[int] = []
        self.next_order_idx = 4
        self.score = 0.0
        self.step_idx = 0

    def _station_cells(self, st: dict) -> list[tuple[float, float]]:
        if st["sx"] > 1.5:
            return [(st["x"] - 0.5, st["z"]), (st["x"] + 0.5, st["z"])]
        return [(st["x"], st["z"])]

    def _target_station(self, chef: dict) -> int | None:
        """简化版 Unity 交互射线：面朝且距离工作台最近点 <= 1.25 格。"""
        best_i = None
        best_d = 1e9
        for i, st in enumerate(self.stations):
            for cx, cz in self._station_cells(st):
                dx, dz = cx - chef["x"], cz - chef["z"]
                d = math.hypot(dx, dz)
                if d > 1.28:
                    continue
                dot = (dx * chef["fx"] + dz * chef["fz"]) / max(d, 1e-6)
                if dot >= 0.45 and d < best_d:
                    best_d = d
                    best_i = i
        return best_i

    def _is_blocked(self, x: float, z: float) -> bool:
        if x < -6.4 or x > 4.4 or z < -3.45 or z > 2.45:
            return True
        for st in self.stations:
            for cx, cz in self._station_cells(st):
                if abs(x - cx) < 0.72 and abs(z - cz) < 0.72:
                    return True
        return False

    def obs(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "global_nums": np.zeros((GLOBAL_SCHEMA.n_nums,), dtype=np.float32),
        }
        out["global_nums"][GLOBAL_SCHEMA.num_idx("multiplier")] = 1.0
        for name, schema in ENTITY_SCHEMAS.items():
            out[f"{name}_codes"] = np.zeros((schema.max_rows, schema.n_codes), dtype=np.int64)
            out[f"{name}_nums"] = np.zeros((schema.max_rows, schema.n_nums), dtype=np.float32)
            out[f"{name}_mask"] = np.zeros((schema.max_rows,), dtype=np.float32)

        targets = [self._target_station(c) for c in self.chefs]

        for i, c in enumerate(self.chefs):
            out["chef_mask"][i] = 1.0
            out["chef_nums"][i, CHEF_SCHEMA.num_slice("pos")] = [c["x"], c["z"]]
            out["chef_nums"][i, CHEF_SCHEMA.num_slice("facing")] = [c["fx"], c["fz"]]
            out["chef_nums"][i, CHEF_SCHEMA.num_idx("operating")] = 1.0 if c["op"] else 0.0
            out["chef_nums"][i, CHEF_SCHEMA.num_slice("prev_buttons")] = c["pb"]
            out["chef_codes"][i, CHEF_SCHEMA.code_idx("item.container")] = c["container"]
            for j, code in enumerate(c["contents"][:6]):
                out["chef_codes"][i, CHEF_SCHEMA.code_slice("item.contents").start + j] = code

        for i, st in enumerate(self.stations):
            out["station_mask"][i] = 1.0
            out["station_codes"][i, STATION_SCHEMA.code_idx("kind")] = st["kind"]
            out["station_codes"][i, STATION_SCHEMA.code_idx("item.container")] = st["container"]
            for j, code in enumerate(st["contents"][:6]):
                out["station_codes"][i, STATION_SCHEMA.code_slice("item.contents").start + j] = code
            out["station_nums"][i, STATION_SCHEMA.num_slice("pos")] = [st["x"], st["z"]]
            out["station_nums"][i, STATION_SCHEMA.num_slice("size")] = [st["sx"], st["sz"]]
            out["station_nums"][i, STATION_SCHEMA.num_idx("on_fire")] = 1.0 if st["on_fire"] else 0.0
            out["station_nums"][i, STATION_SCHEMA.num_idx("item.progress")] = st["progress"]
            tb_sl = STATION_SCHEMA.num_slice("item.time_to_burn")
            if st["kind"] == HOB and st["container"] == POT and st["contents"] == [SUSHI_RICE_COOKED]:
                rem_burn = max(0.0, (100 - st["cook_ticks"]) / 100.0)
                out["station_nums"][i, tb_sl] = [rem_burn, rem_burn, rem_burn]
            else:
                out["station_nums"][i, tb_sl] = [1.0, 1.0, 1.0]
            j_sl = STATION_SCHEMA.num_slice("j_target_flags")
            k_sl = STATION_SCHEMA.num_slice("k_target_flags")
            for ci, tgt in enumerate(targets):
                if tgt == i:
                    out["station_nums"][i, j_sl.start + ci] = 1.0
                    # 复现真游戏行为：手持灭火器对着火台面不会点亮 k_target_flags
                    if not (st["on_fire"] and EXTINGUISHER in self.chefs[ci]["contents"]):
                        out["station_nums"][i, k_sl.start + ci] = 1.0

        for i, o in enumerate(self.orders[:5]):
            out["order_mask"][i] = 1.0
            for j, code in enumerate(o["needs"][:6]):
                out["order_codes"][i, ORDER_SCHEMA.code_slice("needs").start + j] = code
            out["order_nums"][i, ORDER_SCHEMA.num_idx("remaining_ratio")] = o["rem"]
        return out

    def step(self, action: np.ndarray) -> float:
        acts = np.asarray(action, dtype=np.int64).reshape(2, 4)
        self.step_idx += 1
        reward = 0.0

        # 锅在灶台上自动煮饭（18 步熟；若继续留在灶台上超过 100 步则烧糊起火）
        for st in self.stations:
            if st["kind"] == HOB and st["container"] == POT and st["contents"] in ([SUSHI_RICE], [SUSHI_RICE_COOKED]):
                st["cook_ticks"] += 1
                st["progress"] = min(1.0, st["cook_ticks"] / 18.0)
                if st["cook_ticks"] == 18:
                    st["contents"] = [SUSHI_RICE_COOKED]
                elif st["cook_ticks"] >= 100:
                    st["contents"] = [BURNT]
                    st["on_fire"] = True

        for ci, c in enumerate(self.chefs):
            d, j, k, l = (int(x) for x in acts[ci])
            j_edge = j == 1 and c["pb"][0] == 0
            c["op"] = False

            if d != 0:
                vx, vz = _DIR_VECS[d]
                vn = math.hypot(vx, vz)
                c["fx"], c["fz"] = vx / vn, vz / vn
                speed = 0.56 if (l == 1 and c["pb"][2] == 0) else 0.42
                nx, nz = c["x"] + c["fx"] * speed, c["z"] + c["fz"] * speed
                other = self.chefs[1 - ci]
                if not self._is_blocked(nx, nz) and math.hypot(nx - other["x"], nz - other["z"]) > 0.55:
                    c["x"], c["z"] = nx, nz
                elif not self._is_blocked(nx, c["z"]) and math.hypot(nx - other["x"], c["z"] - other["z"]) > 0.55:
                    c["x"] = nx
                elif not self._is_blocked(c["x"], nz) and math.hypot(c["x"] - other["x"], nz - other["z"]) > 0.55:
                    c["z"] = nz

            tgt_i = self._target_station(c)
            if tgt_i is not None:
                st = self.stations[tgt_i]
                if k == 1:
                    if st["on_fire"] and EXTINGUISHER in c["contents"]:
                        st["on_fire"] = False
                        c["op"] = True
                    elif st["kind"] == CHOPPING_BOARD and len(st["contents"]) == 1 and st["contents"][0] in (FISH, CUCUMBER):
                        c["op"] = True
                        st["progress"] += 0.2
                        if st["progress"] >= 1.0:
                            st["contents"] = [FISH_CHOPPED if st["contents"][0] == FISH else CUCUMBER_CHOPPED]
                            st["progress"] = 0.0
                            c["op"] = False
                elif j_edge:
                    reward += self._handle_j(c, st)

            c["pb"] = [j, k, l]

        self.score += reward
        return reward

    def _handle_j(self, c: dict, st: dict) -> float:
        c_empty = c["container"] == EMPTY and not c["contents"]
        st_empty = st["container"] == EMPTY and not st["contents"]

        # 1. 出菜口交付
        if st["kind"] == SERVING_WINDOW and c["container"] == PLATE and c["contents"]:
            dish = tuple(sorted(c["contents"]))
            c["container"], c["contents"] = EMPTY, []
            # 盘子立即回到 PLATE_RETURN（或空台）以便继续测试
            ret = next((s for s in self.stations if s["kind"] == PLATE_RETURN and s["container"] == EMPTY), None)
            if ret is not None:
                ret["container"], ret["contents"] = PLATE, []
            self.delivered_recipes.append(dish)
            for idx, o in enumerate(self.orders):
                if o["needs"] == dish:
                    self.delivered_slots.append(idx)
                    self.orders.pop(idx)
                    self.orders.append({
                        "needs": tuple(self.order_pool[self.next_order_idx % len(self.order_pool)]),
                        "rem": 1.0,
                    })
                    self.next_order_idx += 1
                    return 80.0
            return 0.0

        # 2. 垃圾桶清空
        if st["kind"] == BIN:
            if c["container"] == PLATE:
                c["contents"] = []
            elif c["container"] == POT:
                c["contents"] = []
            else:
                c["contents"] = []
            return 0.0

        # 3. 原料箱取食材
        crate_to_item = {
            CRATES["SushiRice"]: SUSHI_RICE,
            CRATES["SushiFish"]: FISH,
            CRATES["Seaweed"]: SEAWEED,
            CRATES["Cucumber"]: CUCUMBER,
        }
        if st["kind"] in crate_to_item and c_empty:
            c["contents"] = [crate_to_item[st["kind"]]]
            return 0.0

        # 4. 往锅里下生米
        if st["container"] == POT and not st["contents"] and c["container"] == EMPTY and c["contents"] == [SUSHI_RICE]:
            st["contents"] = [SUSHI_RICE]
            st["cook_ticks"] = 0
            st["progress"] = 0.0
            c["contents"] = []
            return 0.0

        # 5. 端着盘子直接从熟锅盛饭
        if c["container"] == PLATE and st["container"] == POT and st["contents"] == [SUSHI_RICE_COOKED]:
            if SUSHI_RICE_COOKED not in c["contents"]:
                c["contents"].append(SUSHI_RICE_COOKED)
                st["contents"] = []
                st["cook_ticks"] = 0
                st["progress"] = 0.0
                return 0.0

        # 6. 端着盘子直接从台面/砧板盛起 ready 食材
        ready_items = {SEAWEED, FISH_CHOPPED, CUCUMBER_CHOPPED, SUSHI_RICE_COOKED}
        if c["container"] == PLATE and st["container"] == EMPTY and len(st["contents"]) == 1 and st["contents"][0] in ready_items:
            if st["contents"][0] not in c["contents"]:
                c["contents"].append(st["contents"][0])
                st["contents"] = []
                return 0.0

        # 7. 手持 ready 食材合并到台面上的盘子
        if st["container"] == PLATE and c["container"] == EMPTY and len(c["contents"]) == 1 and c["contents"][0] in ready_items:
            if c["contents"][0] not in st["contents"]:
                st["contents"].append(c["contents"][0])
                c["contents"] = []
                return 0.0

        # 8. 普通取放（空手拿起 / 放到空台或空砧板）
        if c_empty and not st_empty:
            c["container"], c["contents"] = st["container"], st["contents"]
            st["container"], st["contents"] = EMPTY, []
            st["progress"] = 0.0
            return 0.0
        if not c_empty and st_empty and st["kind"] in (COUNTER, CHOPPING_BOARD, HOB):
            st["container"], st["contents"] = c["container"], c["contents"]
            c["container"], c["contents"] = EMPTY, []
            return 0.0
        return 0.0


# ---------- 测试用例 ----------


def test_kitchen_grid_astar_and_multi_cell_station():
    sim = MiniSushiKitchen()
    world = parse_obs(sim.obs(), n_chefs=2)
    grid = KitchenGrid(world.stations, world.chefs)

    # 出菜口是 2×1（中心 (2.5, 3.0)），应占据 (2,3) 与 (3,3)，合法站位含 (2,2) 与 (3,2)
    sv = next(s for s in world.stations if s.kind == SERVING_WINDOW)
    assert set(grid.station_cells[sv.idx]) == {(2, 3), (3, 3)}
    assert (2, 2) in grid.stand_cells[sv.idx] and (3, 2) in grid.stand_cells[sv.idx]

    # 从 (-4, 1) 绕过中岛 (-2,0),(-1,0),(0,0) 到达 (0, -3) 灶台前，路径不经过障碍也不切角
    path = grid.astar((-4, 1), [(0, -3)])
    assert path[0] == (-4, 1) and path[-1] == (0, -3)
    assert all(cell not in grid.blocked for cell in path)
    for a, b in zip(path, path[1:]):
        dx, dz = b[0] - a[0], b[1] - a[1]
        if dx != 0 and dz != 0:
            assert (a[0] + dx, a[1]) not in grid.blocked
            assert (a[0], a[1] + dz) not in grid.blocked


def test_target_selector_modes_and_serve_delay():
    recipes = [
        (SEAWEED, SUSHI_RICE_COOKED, FISH_CHOPPED),
        (SEAWEED, SUSHI_RICE_COOKED, CUCUMBER_CHOPPED),
    ]
    sim = MiniSushiKitchen(order_recipes=recipes)
    world = parse_obs(sim.obs(), n_chefs=2)

    # fifo 永远锁第 0 单
    sel_fifo = TargetSelector(ExpertConfig(selector_mode="fifo"), np.random.default_rng(0))
    assert sel_fifo.select(world) == recipes[0]
    assert sel_fifo.locked_slot == 0

    # random_order 多次重选会覆盖不同订单槽位，并按 serve_delay_range 抽延迟
    sel_rnd = TargetSelector(
        ExpertConfig(selector_mode="random_order", serve_delay_range=(2, 5)),
        np.random.default_rng(42),
    )
    slots = set()
    delays = []
    for _ in range(30):
        sel_rnd.reset()
        sel_rnd.select(world)
        slots.add(sel_rnd.locked_slot)
        delays.append(sel_rnd.serve_delay_remaining)
    assert len(slots) >= 3
    assert all(2 <= d <= 5 for d in delays)

    # random_recipe 在 wrong_dish_prob=1.0 时能构造出非当前订单的合法菜谱
    sel_wrong = TargetSelector(
        ExpertConfig(selector_mode="random_recipe", wrong_dish_prob=1.0),
        np.random.default_rng(7),
    )
    chosen = sel_wrong.select(world)
    assert chosen is not None and chosen not in set(recipes)


@pytest.mark.parametrize("mode", ["fifo", "random_order"])
def test_expert_cooks_and_serves_multiple_dishes_in_closed_loop(mode):
    recipes = [
        (SEAWEED, SUSHI_RICE_COOKED, FISH_CHOPPED),
        (SEAWEED, SUSHI_RICE_COOKED, CUCUMBER_CHOPPED),
    ]
    sim = MiniSushiKitchen(order_recipes=recipes)
    cfg = ExpertConfig(
        selector_mode=mode,
        serve_delay_range=(0, 2) if mode == "random_order" else (0, 0),
        tie_break_noise=0.25,
    )
    policy = GoalExpertPolicy(n_chefs=2, config=cfg, rng=np.random.default_rng(123))

    for _ in range(420):
        act = policy(sim.obs())
        assert act.shape == (8,) and act.dtype == np.int64
        sim.step(act)

    assert len(sim.delivered_recipes) >= 4, f"{mode} only delivered {len(sim.delivered_recipes)} dishes"
    assert sim.score >= 320.0
    if mode == "random_order":
        # 随机目标模式应至少做出两种不同菜谱（鱼寿司 + 黄瓜寿司）
        assert len(set(sim.delivered_recipes)) == 2


def test_expert_extinguishes_fire_without_k_target_flag_and_cleans_burnt_pot():
    sim = MiniSushiKitchen()
    hob_idx = next(i for i, s in enumerate(sim.stations) if s["kind"] == HOB)
    sim.stations[hob_idx]["on_fire"] = True
    sim.stations[hob_idx]["contents"] = [BURNT]
    policy = GoalExpertPolicy(n_chefs=2, config=ExpertConfig(selector_mode="fifo"), rng=np.random.default_rng(0))

    # 验证在 k_target_flags 不点亮（与真游戏一致）的情况下能迅速灭火
    for _ in range(120):
        sim.step(policy(sim.obs()))
        if not sim.stations[hob_idx]["on_fire"]:
            break
    assert not sim.stations[hob_idx]["on_fire"]

    # 灭火后应把焦糊锅拿去垃圾桶倒掉，且把灭火器放回台面、锅不再含 BURNT
    for _ in range(120):
        sim.step(policy(sim.obs()))
        has_burnt = any(BURNT in s["contents"] for s in sim.stations) or any(BURNT in c["contents"] for c in sim.chefs)
        if not has_burnt:
            break
    assert not any(BURNT in s["contents"] for s in sim.stations)
    assert not any(BURNT in c["contents"] for c in sim.chefs)


def test_intentional_burn_pot_prob_triggers_fire_extinguish_and_keeps_serving():
    """验证 burn_pot_prob>0 时会按锅决定放任 1 锅烧糊起火，期间其余灶台照常做菜，起火后自动灭火清锅。"""
    sim = MiniSushiKitchen()
    policy = GoalExpertPolicy(
        n_chefs=2,
        config=ExpertConfig(selector_mode="fifo", burn_pot_prob=1.0),
        rng=np.random.default_rng(7),
    )
    saw_fire = False
    extinguished_after_fire = False
    for _ in range(420):
        sim.step(policy(sim.obs()))
        any_fire = any(s["on_fire"] for s in sim.stations)
        if any_fire:
            saw_fire = True
        elif saw_fire and not any_fire:
            extinguished_after_fire = True
    assert saw_fire, "burn_pot_prob=1.0 应触发至少一次烧糊起火"
    assert extinguished_after_fire, "起火后应被自动扑灭"
    assert len(sim.delivered_recipes) >= 2, "放任 1 锅烧糊期间其余灶台仍应正常出菜"


def test_wrong_dish_prob_works_on_story_1_2_single_recipe():
    """Story 1-2 仅有 3 种原料和单一订单 (2,4,6) 时，wrong_dish_prob 仍能交替造出并交付错菜与正确菜。"""
    sim = MiniSushiKitchen(order_recipes=[(SEAWEED, SUSHI_RICE_COOKED, FISH_CHOPPED)])
    policy = GoalExpertPolicy(
        n_chefs=2,
        config=ExpertConfig(selector_mode="random_recipe", wrong_dish_prob=0.35),
        rng=np.random.default_rng(0),
    )
    for _ in range(420):
        sim.step(policy(sim.obs()))
    wrong = [d for d in sim.delivered_recipes if d != (SEAWEED, SUSHI_RICE_COOKED, FISH_CHOPPED)]
    right = [d for d in sim.delivered_recipes if d == (SEAWEED, SUSHI_RICE_COOKED, FISH_CHOPPED)]
    assert len(wrong) >= 2, f"应至少交付 2 道错菜，实际交付: {sim.delivered_recipes}"
    assert len(right) >= 2, f"应同时正常交付多道正确菜，实际交付: {sim.delivered_recipes}"


def test_high_tie_break_noise_does_not_oscillate_when_dropping_for_fire():
    """验证大 tie_break_noise 下双厨师满手遇火不会在空台间反复摇摆，能迅速放物并灭火。"""
    sim = MiniSushiKitchen()
    hob_idx = next(i for i, s in enumerate(sim.stations) if s["kind"] == HOB)
    sim.stations[hob_idx]["on_fire"] = True
    sim.chefs[0]["contents"] = [FISH]
    sim.chefs[1]["contents"] = [FISH]
    policy = GoalExpertPolicy(
        n_chefs=2,
        config=ExpertConfig(selector_mode="fifo", tie_break_noise=2.5),
        rng=np.random.default_rng(3),
    )
    for _ in range(90):
        sim.step(policy(sim.obs()))
        if not sim.stations[hob_idx]["on_fire"]:
            break
    assert not sim.stations[hob_idx]["on_fire"], "高 tie_break_noise 下应稳定放下手头食材并迅速灭火"


def test_expert_runs_fast_on_real_encoded_fixtures():
    fixtures = sorted(FIXTURES.glob("*.json"))
    assert fixtures
    policy = GoalExpertPolicy(n_chefs=2, config=ExpertConfig(selector_mode="mixed"), rng=np.random.default_rng(0))

    t0 = time.perf_counter()
    for p in fixtures:
        snap = json.loads(p.read_text(encoding="utf-8"))
        obs = to_dict(encode(snap))
        act = policy(obs)
        assert act.shape == (8,)
        a2 = act.reshape(2, 4)
        assert np.all((a2[:, 0] >= 0) & (a2[:, 0] <= 8))
        assert np.all((a2[:, 1:] == 0) | (a2[:, 1:] == 1))
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / len(fixtures)
    assert ms_per_step < 20.0  # 本地单步应远小于 20ms


def test_collect_passes_obs_to_goal_expert_policy():
    """验证 collect() 能把单环境观测传给 GoalExpertPolicy 并完整跑完多局。"""

    class _MiniEnv(gym.Env):
        def __init__(self):
            self.observation_space = observation_space()
            self.action_space = gym.spaces.MultiDiscrete([9, 2, 2, 2] * 2)
            self._sim = MiniSushiKitchen()
            self._steps = 0

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self._sim = MiniSushiKitchen()
            self._steps = 0
            return self._sim.obs(), {"placeholder": False}

        def step(self, action):
            r = self._sim.step(action)
            self._steps += 1
            done = self._steps >= 80
            return self._sim.obs(), r, done, False, {"placeholder": False}

    envs = gym.vector.SyncVectorEnv([_MiniEnv, _MiniEnv])
    policies = [
        GoalExpertPolicy(2, ExpertConfig(selector_mode="random_order"), np.random.default_rng(i))
        for i in range(2)
    ]
    try:
        done = collect(envs, policies, episodes=2, seed=0)
    finally:
        envs.close()
    assert len(done) >= 2 and all(ep.steps == 80 and ep.end == "done" for ep in done)
