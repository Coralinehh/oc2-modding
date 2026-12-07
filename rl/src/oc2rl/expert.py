"""目标条件化的规则专家策略（上层目标菜品随机选择 + 底层快速并行执行）。

架构分为两层：
1. TargetSelector（上层目标选择器）：
   - 从当前订单池或本关合法菜谱中选定并锁定当前目标菜品 `target_needs`；
   - 支持 4 种模式：
     * ``random_order``（默认）：在活跃订单池中随机挑单，自然覆盖连击升降、
       不同小费档位与多种菜谱；
     * ``fifo``：按顺序锁定第 0 号订单，持续保持高连击冲高分；
     * ``random_recipe``：按概率生成非当前订单的合法菜谱（覆盖错菜/超时/残菜）；
     * ``mixed``：每局或每若干单在多种模式之间切换，一局内覆盖多种分布。
2. GoalExpertPolicy（底层目标菜品快速执行器）：
   - 只读取标准编码观测 ``obs``（与 OC2Env / AsyncVectorEnv / WorldModel rollout 完全兼容）；
   - 首帧从工作台自动推导网格地图与多格台面站位（不写死坐标），支持 A* 避让寻路、
     基于 Unity 自身 ``j_target_flags`` / ``k_target_flags`` 的精确交互锁定、
     J 键上升沿释放防连按、K 键持续切菜/洗盘/灭火、以及双厨师防死锁脱离；
   - 依赖 ``oc2rl.codes.INGREDIENTS`` 自动推导加工链，覆盖 Story 1-2（寿司）并兼容
     Story 1-3（含黄瓜/虾/洗盘）与 Rapids 2-1（油炸）。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import heapq
import math
from typing import Any, Literal

import numpy as np

from .codes import (
    BIN,
    BURNT,
    CHOPPING_BOARD,
    COOKERS,
    COUNTER,
    CRATES,
    DIRTY_PLATE,
    DRYING_RACK,
    EMPTY,
    EXTINGUISHER,
    FRYER,
    FRYER_BASKET,
    HOB,
    INGREDIENTS,
    PLATE,
    PLATE_RETURN,
    POT,
    SERVING_WINDOW,
    SINK,
)
from .schema import (
    CHEF_SCHEMA,
    GLOBAL_SCHEMA,
    LOOSE_SCHEMA,
    MAX_CHEFS,
    MAX_CONTENTS,
    ORDER_SCHEMA,
    STATION_SCHEMA,
)

SelectorMode = Literal["random_order", "fifo", "random_recipe", "mixed"]

# ---------- Schema 列索引缓存 ----------

_CHEF_POS = CHEF_SCHEMA.num_slice("pos")
_CHEF_FACING = CHEF_SCHEMA.num_slice("facing")
_CHEF_OPERATING = CHEF_SCHEMA.num_idx("operating")
_CHEF_PREV_BTN = CHEF_SCHEMA.num_slice("prev_buttons")
_CHEF_CONTAINER = CHEF_SCHEMA.code_idx("item.container")
_CHEF_CONTENTS = CHEF_SCHEMA.code_slice("item.contents")

_ST_KIND = STATION_SCHEMA.code_idx("kind")
_ST_CONTAINER = STATION_SCHEMA.code_idx("item.container")
_ST_CONTENTS = STATION_SCHEMA.code_slice("item.contents")
_ST_POS = STATION_SCHEMA.num_slice("pos")
_ST_SIZE = STATION_SCHEMA.num_slice("size")
_ST_ON_FIRE = STATION_SCHEMA.num_idx("on_fire")
_ST_J_FLAGS = STATION_SCHEMA.num_slice("j_target_flags")
_ST_K_FLAGS = STATION_SCHEMA.num_slice("k_target_flags")
_ST_TIME_TO_BURN = STATION_SCHEMA.num_slice("item.time_to_burn")
_ST_PROGRESS = STATION_SCHEMA.num_idx("item.progress")

_LO_CONTAINER = LOOSE_SCHEMA.code_idx("item.container")
_LO_CONTENTS = LOOSE_SCHEMA.code_slice("item.contents")
_LO_POS = LOOSE_SCHEMA.num_slice("item.pos")
_LO_J_FLAGS = LOOSE_SCHEMA.num_slice("j_target_flags")
_LO_K_FLAGS = LOOSE_SCHEMA.num_slice("k_target_flags")

_ORD_NEEDS = ORDER_SCHEMA.code_slice("needs")
_ORD_REM_RATIO = ORDER_SCHEMA.num_idx("remaining_ratio")

_GLOB_MULT = GLOBAL_SCHEMA.num_idx("multiplier")

# 8 方向编码（1=北/+z 顺时针到 8=西北）
_DIR_VECS: tuple[tuple[int, int], ...] = (
    (0, 0),    # 0 stay
    (0, 1),    # 1 N
    (1, 1),    # 2 NE
    (1, 0),    # 3 E
    (1, -1),   # 4 SE
    (0, -1),   # 5 S
    (-1, -1),  # 6 SW
    (-1, 0),   # 7 W
    (-1, 1),   # 8 NW
)
_VEC_TO_DIR: dict[tuple[int, int], int] = {v: i for i, v in enumerate(_DIR_VECS)}


def _vec_to_dir(dx: float, dz: float, deadzone: float = 0.05) -> int:
    """将连续 (dx, dz) 量化为最接近的 8 方向编码（1..8），极小位移返回 0。"""
    dist = math.hypot(dx, dz)
    if dist < deadzone:
        return 0
    # atan2(dx, dz) 使 +z(北)=0°, +x(东)=90°, -z(南)=180°, -x(西)=-90°
    angle = math.atan2(dx, dz)
    sector = int(math.floor((angle + math.pi / 8.0) / (math.pi / 4.0))) % 8
    return sector + 1


# ---------- 食材加工链反查表（自动由 oc2rl.codes 生成） ----------


@dataclass(frozen=True)
class IngredientSpec:
    """目标食材编码的加工配方描述。"""

    target_code: int
    name: str
    crate_kind: int | None
    raw_code: int | None          # 需要切时的生食材编码，否则 None
    pre_cook_code: int            # 切完/不用切即可下锅或装盘的编码
    cook_type: str | None = None  # "Pot" / "DeepFatFryer" / None
    cooker_obj: int | None = None
    cook_station: int | None = None


_COOK_TYPE_TO_STATION = {"Pot": HOB, "DeepFatFryer": FRYER}


def _build_ingredient_specs() -> dict[int, IngredientSpec]:
    specs: dict[int, IngredientSpec] = {}
    for name, ing in INGREDIENTS.items():
        crate_kind = CRATES.get(name)
        # 直接 ready 状态（免切或切好）
        specs[ing.ready] = IngredientSpec(
            target_code=ing.ready,
            name=name,
            crate_kind=crate_kind,
            raw_code=ing.raw,
            pre_cook_code=ing.ready,
        )
        # 烹饪后状态（煮/炸）
        for cook_type, cooked_code in ing.cooked.items():
            specs[cooked_code] = IngredientSpec(
                target_code=cooked_code,
                name=name,
                crate_kind=crate_kind,
                raw_code=ing.raw,
                pre_cook_code=ing.ready,
                cook_type=cook_type,
                cooker_obj=COOKERS.get(cook_type),
                cook_station=_COOK_TYPE_TO_STATION.get(cook_type),
            )
    return specs


INGREDIENT_SPECS: dict[int, IngredientSpec] = _build_ingredient_specs()
RAW_TO_READY: dict[int, int] = {
    ing.raw: ing.ready for ing in INGREDIENTS.values() if ing.raw is not None
}
PRECOOK_TO_COOKED: dict[int, IngredientSpec] = {
    spec.pre_cook_code: spec for spec in INGREDIENT_SPECS.values() if spec.cook_type is not None
}
COOKER_OBJS = frozenset(COOKERS.values())


# ---------- 配置与状态快照 ----------


@dataclass
class ExpertConfig:
    """目标条件化专家策略配置。"""

    selector_mode: SelectorMode = "random_order"
    """上层目标选择模式：random_order / fifo / random_recipe / mixed。"""
    tie_break_noise: float = 0.25
    """厨师/台面距离打平随机扰动幅度（格），避免角色和工作台固化。"""
    serve_delay_range: tuple[int, int] = (0, 0)
    """端着成品到出菜口前额外等待步数范围 [lo, hi]，用于拉开小费分值分布。"""
    wrong_dish_prob: float = 0.0
    """random_recipe / mixed 模式下故意生成非当前订单菜品的概率。"""
    burn_pot_prob: float = 0.0
    """每新下一锅待煮食材时，故意放任其烧糊起火以采集灭火/清焦数据的概率（同一时刻最多 1 锅）。"""
    action_noise_prob: float = 0.0
    """可选的轻量单步动作扰动概率（用于 DAgger 式纠偏轨迹采集）。"""
    pipeline_lookahead: bool = True
    """空闲厨师在当前目标菜已在煮/备齐时，是否提前下下一锅米或预切食材。"""
    use_dash: bool = True
    """长直道无遮挡时是否按 L 冲刺提速。"""
    mixed_weights: tuple[float, float, float] = (0.25, 0.55, 0.20)
    """mixed 模式下 (fifo, random_order, random_recipe) 的每局抽样权重。"""
    mixed_switch_every: int = 0
    """mixed 模式下每完成 N 单后局内切换子模式（0 = 整局固定）。"""
    stuck_threshold: int = 4
    """连续多少步位移极小判定为卡住并触发侧移脱离。"""


@dataclass(frozen=True)
class ChefState:
    idx: int
    x: float
    z: float
    fx: float
    fz: float
    operating: bool
    prev_j: bool
    prev_k: bool
    prev_l: bool
    container: int
    contents: tuple[int, ...]

    @property
    def is_empty_handed(self) -> bool:
        return self.container == EMPTY and not self.contents

    @property
    def is_holding_plate(self) -> bool:
        return self.container == PLATE

    @property
    def is_holding_dirty_plate(self) -> bool:
        return self.container == DIRTY_PLATE

    @property
    def is_holding_cooker(self) -> bool:
        return self.container in COOKER_OBJS

    @property
    def single_item(self) -> int | None:
        if self.container == EMPTY and len(self.contents) == 1:
            return self.contents[0]
        return None


@dataclass(frozen=True)
class StationState:
    idx: int
    kind: int
    x: float
    z: float
    sx: float
    sz: float
    on_fire: bool
    j_flags: tuple[bool, ...]
    k_flags: tuple[bool, ...]
    container: int
    contents: tuple[int, ...]
    progress: float
    burn_urgency: float = 1.0  # 越小越快烧糊（取 item.time_to_burn[0]）

    @property
    def is_empty(self) -> bool:
        return self.container == EMPTY and not self.contents

    @property
    def single_item(self) -> int | None:
        if self.container == EMPTY and len(self.contents) == 1:
            return self.contents[0]
        return None


@dataclass(frozen=True)
class LooseState:
    idx: int
    x: float
    z: float
    j_flags: tuple[bool, ...]
    k_flags: tuple[bool, ...]
    container: int
    contents: tuple[int, ...]

    @property
    def single_item(self) -> int | None:
        if self.container == EMPTY and len(self.contents) == 1:
            return self.contents[0]
        return None


@dataclass(frozen=True)
class OrderState:
    slot: int
    needs: tuple[int, ...]  # 已排序的所需食材编码
    remaining_ratio: float


@dataclass
class WorldView:
    """单帧编码观测解析后的只读结构视图。"""

    chefs: list[ChefState]
    stations: list[StationState]
    looses: list[LooseState]
    orders: list[OrderState]
    multiplier: float


def _clean_contents(arr: np.ndarray) -> tuple[int, ...]:
    return tuple(sorted(int(x) for x in arr if int(x) != EMPTY))


def parse_obs(obs: dict[str, np.ndarray], n_chefs: int | None = None) -> WorldView:
    """将 OC2Env / encoder 的标准观测字典解析为结构化 WorldView。"""
    c_mask = obs["chef_mask"] > 0.5
    c_codes = obs["chef_codes"]
    c_nums = obs["chef_nums"]
    max_c = int(c_mask.sum()) if n_chefs is None else min(n_chefs, len(c_mask))
    chefs: list[ChefState] = []
    for i in range(max_c):
        if not c_mask[i]:
            continue
        pos = c_nums[i, _CHEF_POS]
        fac = c_nums[i, _CHEF_FACING]
        pb = c_nums[i, _CHEF_PREV_BTN]
        chefs.append(
            ChefState(
                idx=i,
                x=float(pos[0]),
                z=float(pos[1]),
                fx=float(fac[0]),
                fz=float(fac[1]),
                operating=bool(c_nums[i, _CHEF_OPERATING] > 0.5),
                prev_j=bool(pb[0] > 0.5),
                prev_k=bool(pb[1] > 0.5),
                prev_l=bool(pb[2] > 0.5),
                container=int(c_codes[i, _CHEF_CONTAINER]),
                contents=_clean_contents(c_codes[i, _CHEF_CONTENTS]),
            )
        )

    s_mask = obs["station_mask"] > 0.5
    s_codes = obs["station_codes"]
    s_nums = obs["station_nums"]
    stations: list[StationState] = []
    for i in range(len(s_mask)):
        if not s_mask[i]:
            continue
        pos = s_nums[i, _ST_POS]
        sz = s_nums[i, _ST_SIZE]
        jf = tuple(bool(x > 0.5) for x in s_nums[i, _ST_J_FLAGS])
        kf = tuple(bool(x > 0.5) for x in s_nums[i, _ST_K_FLAGS])
        stations.append(
            StationState(
                idx=i,
                kind=int(s_codes[i, _ST_KIND]),
                x=float(pos[0]),
                z=float(pos[1]),
                sx=max(float(sz[0]), 1.0),
                sz=max(float(sz[1]), 1.0),
                on_fire=bool(s_nums[i, _ST_ON_FIRE] > 0.5),
                j_flags=jf,
                k_flags=kf,
                container=int(s_codes[i, _ST_CONTAINER]),
                contents=_clean_contents(s_codes[i, _ST_CONTENTS]),
                progress=float(s_nums[i, _ST_PROGRESS]),
                burn_urgency=float(s_nums[i, _ST_TIME_TO_BURN][0]),
            )
        )

    l_mask = obs["loose_mask"] > 0.5
    l_codes = obs["loose_codes"]
    l_nums = obs["loose_nums"]
    looses: list[LooseState] = []
    for i in range(len(l_mask)):
        if not l_mask[i]:
            continue
        pos = l_nums[i, _LO_POS]
        jf = tuple(bool(x > 0.5) for x in l_nums[i, _LO_J_FLAGS])
        kf = tuple(bool(x > 0.5) for x in l_nums[i, _LO_K_FLAGS])
        looses.append(
            LooseState(
                idx=i,
                x=float(pos[0]),
                z=float(pos[1]),
                j_flags=jf,
                k_flags=kf,
                container=int(l_codes[i, _LO_CONTAINER]),
                contents=_clean_contents(l_codes[i, _LO_CONTENTS]),
            )
        )

    o_mask = obs["order_mask"] > 0.5
    o_codes = obs["order_codes"]
    o_nums = obs["order_nums"]
    orders: list[OrderState] = []
    for i in range(len(o_mask)):
        if not o_mask[i]:
            continue
        needs = _clean_contents(o_codes[i, _ORD_NEEDS])
        if needs:
            orders.append(
                OrderState(
                    slot=i,
                    needs=needs,
                    remaining_ratio=float(o_nums[i, _ORD_REM_RATIO]),
                )
            )

    mult = float(obs["global_nums"][_GLOB_MULT]) if "global_nums" in obs else 1.0
    return WorldView(chefs=chefs, stations=stations, looses=looses, orders=orders, multiplier=mult)


# ---------- 动态厨房网格与 A* 寻路 ----------


class KitchenGrid:
    """从工作台列表自动构建整数栅格地图与 A* 避让寻路。"""

    def __init__(self, stations: list[StationState], chefs: list[ChefState]):
        self.blocked: set[tuple[int, int]] = set()
        self.station_cells: dict[int, list[tuple[int, int]]] = {}

        xs: list[int] = []
        zs: list[int] = []
        for st in stations:
            cells = self._footprint(st)
            self.station_cells[st.idx] = cells
            for gx, gz in cells:
                self.blocked.add((gx, gz))
                xs.append(gx)
                zs.append(gz)
        for c in chefs:
            xs.extend((math.floor(c.x), math.ceil(c.x)))
            zs.extend((math.floor(c.z), math.ceil(c.z)))

        self.min_x = min(xs) if xs else -6
        self.max_x = max(xs) if xs else 6
        self.min_z = min(zs) if zs else -5
        self.max_z = max(zs) if zs else 5

        self.stand_cells: dict[int, list[tuple[int, int]]] = {}
        for st in stations:
            adj: set[tuple[int, int]] = set()
            for gx, gz in self.station_cells[st.idx]:
                for dx, dz in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    nx, nz = gx + dx, gz + dz
                    if self.is_walkable(nx, nz):
                        adj.add((nx, nz))
            self.stand_cells[st.idx] = sorted(adj)

    @staticmethod
    def _footprint(st: StationState) -> list[tuple[int, int]]:
        """把工作台中心与宽高转成占据的整数格集合（支持 2×1 的出菜口）。"""
        x0 = math.ceil(st.x - st.sx / 2.0 + 1e-3)
        x1 = math.floor(st.x + st.sx / 2.0 - 1e-3)
        z0 = math.ceil(st.z - st.sz / 2.0 + 1e-3)
        z1 = math.floor(st.z + st.sz / 2.0 - 1e-3)
        if x1 < x0:
            x0 = x1 = round(st.x)
        if z1 < z0:
            z0 = z1 = round(st.z)
        return [(gx, gz) for gx in range(x0, x1 + 1) for gz in range(z0, z1 + 1)]

    def is_walkable(self, gx: int, gz: int) -> bool:
        return (
            self.min_x <= gx <= self.max_x
            and self.min_z <= gz <= self.max_z
            and (gx, gz) not in self.blocked
        )

    def nearest_walkable(self, x: float, z: float) -> tuple[int, int]:
        gx, gz = round(x), round(z)
        if self.is_walkable(gx, gz):
            return (gx, gz)
        best = (gx, gz)
        best_d = 1e9
        for r in range(1, 5):
            for dx in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    nx, nz = gx + dx, gz + dz
                    if self.is_walkable(nx, nz):
                        d = math.hypot(nx - x, nz - z)
                        if d < best_d:
                            best_d = d
                            best = (nx, nz)
            if best_d < 1e8:
                return best
        return best

    def astar(
        self,
        start: tuple[int, int],
        goals: list[tuple[int, int]],
        *,
        penalties: dict[tuple[int, int], float] | None = None,
    ) -> list[tuple[int, int]]:
        """8 邻域 A*（禁止斜向切障碍角），返回从 start 到最近 goal 的路径（含起终点）。"""
        valid_goals = {g for g in goals if self.is_walkable(g[0], g[1])}
        if not valid_goals:
            return [start]
        if start in valid_goals:
            return [start]
        pen = penalties or {}

        def h(cell: tuple[int, int]) -> float:
            cx, cz = cell
            return min(math.hypot(cx - gx, cz - gz) for gx, gz in valid_goals)

        pq: list[tuple[float, float, tuple[int, int]]] = [(h(start), 0.0, start)]
        g_score: dict[tuple[int, int], float] = {start: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}

        while pq:
            _, cur_g, cur = heapq.heappop(pq)
            if cur in valid_goals:
                path = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                path.reverse()
                return path
            if cur_g > g_score.get(cur, 1e18) + 1e-6:
                continue
            cx, cz = cur
            for dx, dz in _DIR_VECS[1:]:
                nx, nz = cx + dx, cz + dz
                if not self.is_walkable(nx, nz):
                    continue
                # 斜向移动必须两边正交格均可通行，防止卡工作台拐角
                if dx != 0 and dz != 0:
                    if not (self.is_walkable(cx + dx, cz) and self.is_walkable(cx, cz + dz)):
                        continue
                    step_cost = 1.41421356
                else:
                    step_cost = 1.0
                nxt = (nx, nz)
                cand_g = cur_g + step_cost + pen.get(nxt, 0.0)
                if cand_g < g_score.get(nxt, 1e18):
                    g_score[nxt] = cand_g
                    came_from[nxt] = cur
                    heapq.heappush(pq, (cand_g + h(nxt), cand_g, nxt))
        return [start]


# ---------- 上层目标菜品选择器 ----------


class TargetSelector:
    """上层目标选择器：决定当前全队专注完成哪一道目标菜品。"""

    def __init__(self, config: ExpertConfig, rng: np.random.Generator):
        self.cfg = config
        self.rng = rng
        self.active_mode: SelectorMode = config.selector_mode
        self.locked_needs: tuple[int, ...] | None = None
        self.locked_slot: int | None = None
        self.locked_is_order: bool = True
        self.serve_delay_remaining: int = 0
        self.deliveries: int = 0
        self.target_switches: int = 0
        self._last_locked_rem: float | None = None
        self._pick_episode_mode()

    def reset(self) -> None:
        self.locked_needs = None
        self.locked_slot = None
        self.locked_is_order = True
        self.serve_delay_remaining = 0
        self.deliveries = 0
        self.target_switches = 0
        self._last_locked_rem = None
        self._pick_episode_mode()

    def _pick_episode_mode(self) -> None:
        if self.cfg.selector_mode != "mixed":
            self.active_mode = self.cfg.selector_mode
            return
        w = np.asarray(self.cfg.mixed_weights, dtype=np.float64)
        w = w / max(w.sum(), 1e-12)
        modes: tuple[SelectorMode, ...] = ("fifo", "random_order", "random_recipe")
        self.active_mode = modes[int(self.rng.choice(len(modes), p=w))]

    def notify_delivered(self) -> None:
        """交付完成时调用：清空锁定并按需切换子模式。"""
        self.deliveries += 1
        self.locked_needs = None
        self.locked_slot = None
        self.serve_delay_remaining = 0
        self._last_locked_rem = None
        if (
            self.cfg.selector_mode == "mixed"
            and self.cfg.mixed_switch_every > 0
            and self.deliveries % self.cfg.mixed_switch_every == 0
        ):
            self._pick_episode_mode()

    def _constructible_recipes(self, world: WorldView) -> list[tuple[int, ...]]:
        """从本关已有原料箱和订单推导可装盘并交付的菜谱池（含 1~k 食材的合法错菜组合）。"""
        from itertools import combinations

        recipes: set[tuple[int, ...]] = {o.needs for o in world.orders}
        available_crates = {st.kind for st in world.stations}
        has_pot = any(st.container == POT or st.kind == HOB for st in world.stations)
        has_fryer = any(st.container == FRYER_BASKET or st.kind == FRYER for st in world.stations)

        ready_pool: list[int] = []
        for code, spec in INGREDIENT_SPECS.items():
            if spec.crate_kind not in available_crates:
                continue
            if spec.cook_type == "Pot" and not has_pot:
                continue
            if spec.cook_type == "DeepFatFryer" and not has_fryer:
                continue
            if spec.cook_type is None and code in PRECOOK_TO_COOKED:
                # 像生寿司米一般不单独入菜，跳过未煮状态
                continue
            ready_pool.append(code)

        ready_pool = sorted(set(ready_pool))
        if ready_pool:
            max_len = min(len(ready_pool), max((len(o.needs) for o in world.orders), default=2))
            for k in range(1, max_len + 1):
                for comb in combinations(ready_pool, k):
                    recipes.add(comb)
        return sorted(recipes)

    def select(self, world: WorldView) -> tuple[int, ...] | None:
        """返回当前应制作的目标菜品食材编码元组（已排序）。"""
        # 检测锁定订单是否已交付或过期（包括队列里存在同名菜谱时的槽位前移 / remaining_ratio 跳升）
        if self.locked_needs is not None and self.locked_is_order:
            by_slot = {o.slot: o for o in world.orders}
            cur_ord = by_slot.get(self.locked_slot) if self.locked_slot is not None else None
            if (
                cur_ord is None
                or cur_ord.needs != self.locked_needs
                or (
                    self._last_locked_rem is not None
                    and cur_ord.remaining_ratio > self._last_locked_rem + 0.15
                )
            ):
                self.notify_delivered()
            else:
                self._last_locked_rem = cur_ord.remaining_ratio

        if self.locked_needs is not None:
            return self.locked_needs

        if not world.orders:
            recipes = self._constructible_recipes(world)
            if not recipes:
                return None
            chosen = recipes[int(self.rng.integers(len(recipes)))]
            self._lock(chosen, slot=None, is_order=False, rem=None)
            return self.locked_needs

        mode = self.active_mode
        if mode == "fifo":
            ord_obj = world.orders[0]
            self._lock(ord_obj.needs, slot=ord_obj.slot, is_order=True, rem=ord_obj.remaining_ratio)
            return self.locked_needs

        if mode == "random_recipe" and self.cfg.wrong_dish_prob > 0.0:
            if float(self.rng.random()) < self.cfg.wrong_dish_prob:
                order_set = {o.needs for o in world.orders}
                non_order = [r for r in self._constructible_recipes(world) if r not in order_set]
                if non_order:
                    chosen = non_order[int(self.rng.integers(len(non_order)))]
                    self._lock(chosen, slot=None, is_order=False, rem=None)
                    return self.locked_needs

        # random_order 或 random_recipe 正常分支：从活跃订单池随机抽一单
        idx = int(self.rng.integers(len(world.orders)))
        ord_obj = world.orders[idx]
        self._lock(ord_obj.needs, slot=ord_obj.slot, is_order=True, rem=ord_obj.remaining_ratio)
        return self.locked_needs

    def _lock(self, needs: tuple[int, ...], *, slot: int | None, is_order: bool, rem: float | None) -> None:
        self.locked_needs = needs
        self.locked_slot = slot
        self.locked_is_order = is_order
        self._last_locked_rem = rem
        self.target_switches += 1
        lo, hi = self.cfg.serve_delay_range
        if hi >= lo and hi > 0:
            self.serve_delay_remaining = int(self.rng.integers(lo, hi + 1))
        else:
            self.serve_delay_remaining = 0


# ---------- 工具函数 ----------


def _is_subset(sub: tuple[int, ...], sup: tuple[int, ...]) -> bool:
    c_sub = Counter(sub)
    c_sup = Counter(sup)
    return all(c_sub[k] <= c_sup[k] for k in c_sub)


def _multiset_diff(target: tuple[int, ...], have: tuple[int, ...]) -> list[int]:
    c_t = Counter(target)
    c_h = Counter(have)
    out: list[int] = []
    for k, cnt in sorted(c_t.items()):
        rem = cnt - c_h.get(k, 0)
        if rem > 0:
            out.extend([k] * rem)
    return out


def _dist(ax: float, az: float, bx: float, bz: float) -> float:
    return math.hypot(ax - bx, az - bz)


@dataclass
class _ChefTask:
    """单个厨师本步的动作目标。"""

    kind: Literal["station", "loose", "idle"]
    target_idx: int = -1
    interact: Literal["J", "K_hold", "K_spray", "wait", "none"] = "none"
    note: str = ""


# ---------- 底层目标菜品快速执行器 ----------


class GoalExpertPolicy:
    """目标条件化双厨师专家策略，可直接传给 ``collect()`` 或在单环境循环中调用。"""

    def __init__(
        self,
        n_chefs: int = 2,
        config: ExpertConfig | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.n_chefs = n_chefs
        self.cfg = config or ExpertConfig()
        self.rng = rng if rng is not None else np.random.default_rng()
        self.selector = TargetSelector(self.cfg, self.rng)
        self._grid: KitchenGrid | None = None
        self._grid_sig: tuple[tuple[int, int, int], ...] | None = None
        self._prev_pos: dict[int, tuple[float, float]] = {}
        self._stuck_steps: dict[int, int] = {}
        self._escape_steps: dict[int, tuple[int, int]] = {}  # chef -> (remaining, dir)
        self._pot_burn_decision: dict[int, bool] = {}  # station_idx -> 本锅是否故意放任起火
        self._tie_bias_cache: dict[tuple[int, str, int], float] = {}
        self._tie_bias_epoch: int = -1
        self._step_count: int = 0

    def reset(self) -> None:
        """每局开始或重开时重置内部状态。"""
        self.selector.reset()
        self._grid = None
        self._grid_sig = None
        self._prev_pos.clear()
        self._stuck_steps.clear()
        self._escape_steps.clear()
        self._pot_burn_decision.clear()
        self._tie_bias_cache.clear()
        self._tie_bias_epoch = -1
        self._step_count = 0

    def _tie_bias(self, chef_idx: int, target_kind: str, target_idx: int) -> float:
        """在同一目标菜锁定期间保持稳定的距离打平偏置，避免走路中途在等距台面间反复摇摆。"""
        if self.cfg.tie_break_noise <= 0.0:
            return 0.0
        cur_epoch = self.selector.target_switches
        if cur_epoch != self._tie_bias_epoch:
            self._tie_bias_cache.clear()
            self._tie_bias_epoch = cur_epoch
        key = (chef_idx, target_kind, target_idx)
        val = self._tie_bias_cache.get(key)
        if val is None:
            val = float(self.rng.uniform(0.0, self.cfg.tie_break_noise))
            self._tie_bias_cache[key] = val
        return val

    @property
    def current_target(self) -> tuple[int, ...] | None:
        return self.selector.locked_needs

    def _ensure_grid(self, world: WorldView) -> KitchenGrid:
        sig = tuple((st.idx, round(st.x * 10), round(st.z * 10)) for st in world.stations)
        if self._grid is None or self._grid_sig != sig:
            self._grid = KitchenGrid(world.stations, world.chefs)
            self._grid_sig = sig
        return self._grid

    def __call__(self, obs: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """给定单帧观测 obs，返回长度为 ``n_chefs * 4`` 的 int64 动作向量。"""
        if obs is None:
            return np.zeros(self.n_chefs * 4, dtype=np.int64)
        return self.act(obs)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """核心闭环决策入口。"""
        self._step_count += 1
        world = parse_obs(obs, n_chefs=self.n_chefs)
        actions = np.zeros((self.n_chefs, 4), dtype=np.int64)
        if not world.chefs or not world.stations:
            return actions.reshape(-1)

        grid = self._ensure_grid(world)
        self._update_burn_decisions(world)
        target_needs = self.selector.select(world)

        # 更新卡住计数
        for c in world.chefs:
            prev = self._prev_pos.get(c.idx)
            if prev is not None and not c.operating and _dist(c.x, c.z, prev[0], prev[1]) < 0.03:
                self._stuck_steps[c.idx] = self._stuck_steps.get(c.idx, 0) + 1
            else:
                self._stuck_steps[c.idx] = 0
            self._prev_pos[c.idx] = (c.x, c.z)

        tasks = self._plan_tasks(world, target_needs)
        reserved_cells: set[tuple[int, int]] = set()
        for c in world.chefs:
            task = tasks.get(c.idx, _ChefTask("idle"))
            act = self._execute_task(c, task, world, grid, reserved_cells)
            if (
                self.cfg.action_noise_prob > 0.0
                and not c.operating
                and float(self.rng.random()) < self.cfg.action_noise_prob
            ):
                act = np.array([int(self.rng.integers(9)), 0, 0, 0], dtype=np.int64)
            actions[c.idx] = act

        return actions.reshape(-1)

    def _update_burn_decisions(self, world: WorldView) -> None:
        """按锅逐次掷骰决定是否放任该锅烧糊起火（同一时刻最多 1 锅，起火或清空后立即解除）。"""
        active_burn_ids: set[int] = set()
        for st in world.stations:
            is_loaded_cooker = (
                st.container in COOKER_OBJS
                and bool(st.contents)
                and st.kind in (HOB, FRYER)
                and not st.on_fire
                and BURNT not in st.contents
            )
            if not is_loaded_cooker:
                self._pot_burn_decision.pop(st.idx, None)
                continue
            if st.idx in self._pot_burn_decision:
                if self._pot_burn_decision[st.idx]:
                    active_burn_ids.add(st.idx)
                continue
            # 新下一锅时掷骰一次；同一时刻最多允许 1 锅故意放任烧糊，保证其余灶台照常做菜
            if (
                self.cfg.burn_pot_prob > 0.0
                and not active_burn_ids
                and not any(self._pot_burn_decision.values())
                and float(self.rng.random()) < self.cfg.burn_pot_prob
            ):
                self._pot_burn_decision[st.idx] = True
                active_burn_ids.add(st.idx)
            else:
                self._pot_burn_decision[st.idx] = False

    def _intentional_burn_stations(self) -> set[int]:
        return {idx for idx, flag in self._pot_burn_decision.items() if flag}

    # ---------- 任务规划（双厨师并行） ----------

    def _plan_tasks(
        self,
        world: WorldView,
        target_needs: tuple[int, ...] | None,
    ) -> dict[int, _ChefTask]:
        tasks: dict[int, _ChefTask] = {}
        assigned_chefs: set[int] = set()
        reserved_stations: set[int] = set()
        reserved_looses: set[int] = set()
        burn_skip_stations = self._intentional_burn_stations()

        by_idx = {st.idx: st for st in world.stations}
        serving_stations = [st for st in world.stations if st.kind == SERVING_WINDOW]
        bins = [st for st in world.stations if st.kind == BIN]
        chopping_boards = [st for st in world.stations if st.kind == CHOPPING_BOARD]
        hobs = [st for st in world.stations if st.kind == HOB]
        fryers = [st for st in world.stations if st.kind == FRYER]
        sinks = [st for st in world.stations if st.kind == SINK]
        empty_counters = [
            st for st in world.stations if st.kind == COUNTER and st.is_empty and not st.on_fire
        ]

        def pick_nearest(chef: ChefState, cands: list[StationState], *, allow_reserved: bool = False) -> StationState | None:
            pool = [s for s in cands if (allow_reserved or s.idx not in reserved_stations)]
            if not pool:
                return None
            return min(
                pool,
                key=lambda s: _dist(chef.x, chef.z, s.x, s.z) + self._tie_bias(chef.idx, "st", s.idx),
            )

        def assign(chef_idx: int, task: _ChefTask) -> None:
            tasks[chef_idx] = task
            assigned_chefs.add(chef_idx)
            if task.kind == "station" and task.target_idx >= 0:
                reserved_stations.add(task.target_idx)
            elif task.kind == "loose" and task.target_idx >= 0:
                reserved_looses.add(task.target_idx)

        # 0. 正在切菜/洗盘中的厨师优先继续完成手头操作（避免半途打断）
        for c in world.chefs:
            if not c.operating:
                continue
            k_st = next((st for st in world.stations if c.idx < len(st.k_flags) and st.k_flags[c.idx]), None)
            if k_st is not None and (
                (k_st.kind == CHOPPING_BOARD and k_st.single_item in RAW_TO_READY)
                or (k_st.kind == SINK and k_st.container == DIRTY_PLATE)
            ):
                assign(c.idx, _ChefTask("station", k_st.idx, "K_hold", "continue_op"))

        # 1. 灭火最高优先级（真游戏中灭火器是手持喷射，不会点亮着火台面的 k_target_flags，必须用 K_spray）
        burning = [st for st in world.stations if st.on_fire]
        if burning:
            ext_holder = next(
                (c for c in world.chefs if c.idx not in assigned_chefs and EXTINGUISHER in c.contents),
                None,
            )
            if ext_holder is not None:
                fire_st = min(burning, key=lambda s: _dist(ext_holder.x, ext_holder.z, s.x, s.z))
                assign(ext_holder.idx, _ChefTask("station", fire_st.idx, "K_spray", "extinguish"))
            else:
                ext_st = next((st for st in world.stations if EXTINGUISHER in st.contents), None)
                ext_lo = next((lo for lo in world.looses if EXTINGUISHER in lo.contents), None)
                idle_c = [c for c in world.chefs if c.idx not in assigned_chefs and c.is_empty_handed]
                if idle_c and ext_st is not None:
                    best_c = min(idle_c, key=lambda c: _dist(c.x, c.z, ext_st.x, ext_st.z))
                    assign(best_c.idx, _ChefTask("station", ext_st.idx, "J", "grab_extinguisher"))
                elif idle_c and ext_lo is not None:
                    best_c = min(idle_c, key=lambda c: _dist(c.x, c.z, ext_lo.x, ext_lo.z))
                    assign(best_c.idx, _ChefTask("loose", ext_lo.idx, "J", "grab_loose_extinguisher"))
                elif (ext_st is not None or ext_lo is not None) and empty_counters:
                    # 若所有人手里都拿着东西，让离灭火器最近的厨师先放下手头物品
                    ex = ext_st.x if ext_st is not None else ext_lo.x  # type: ignore[union-attr]
                    ez = ext_st.z if ext_st is not None else ext_lo.z  # type: ignore[union-attr]
                    avail = [c for c in world.chefs if c.idx not in assigned_chefs]
                    if avail:
                        best_c = min(avail, key=lambda c: _dist(c.x, c.z, ex, ez))
                        ctr = pick_nearest(best_c, empty_counters)
                        if ctr is not None:
                            assign(best_c.idx, _ChefTask("station", ctr.idx, "J", "drop_for_extinguisher"))

        if target_needs is None:
            return tasks

        # 2. 清理焦糊物 / 垃圾 / 空炊具归位
        for c in world.chefs:
            if c.idx in assigned_chefs:
                continue
            if BURNT in c.contents:
                b = pick_nearest(c, bins, allow_reserved=True)
                if b is not None:
                    assign(c.idx, _ChefTask("station", b.idx, "J", "trash_burnt"))
                    continue
            if c.is_holding_plate and not _is_subset(c.contents, target_needs):
                # 盘子里有当前目标不需要的食材：先看看是否正好匹配订单池里别的单！
                other_match = any(o.needs == c.contents for o in world.orders)
                if other_match and serving_stations:
                    sv = pick_nearest(c, serving_stations, allow_reserved=True)
                    if sv is not None:
                        assign(c.idx, _ChefTask("station", sv.idx, "J", "serve_opportunistic"))
                        continue
                b = pick_nearest(c, bins, allow_reserved=True)
                if b is not None:
                    assign(c.idx, _ChefTask("station", b.idx, "J", "trash_wrong_plate"))
                    continue
            if c.is_holding_cooker and not c.contents:
                home_pool = hobs if c.container == POT else fryers
                empty_home = [s for s in home_pool if s.is_empty and not s.on_fire]
                st_home = pick_nearest(c, empty_home)
                if st_home is not None:
                    assign(c.idx, _ChefTask("station", st_home.idx, "J", "return_cooker"))
                    continue
            if c.is_holding_dirty_plate and sinks:
                sk = pick_nearest(c, [s for s in sinks if s.is_empty] or sinks)
                if sk is not None:
                    assign(c.idx, _ChefTask("station", sk.idx, "J", "drop_dirty_plate"))
                    continue

        # 2b. 清理留在台面/灶台上的焦糊锅或焦糊盘（拿起来后由上面第 2 步倒垃圾桶并归位）
        if bins and not burning:
            burnt_sts = [
                st for st in world.stations
                if BURNT in st.contents and not st.on_fire and st.idx not in reserved_stations
            ]
            for bst in burnt_sts:
                idle_empty = [c for c in world.chefs if c.idx not in assigned_chefs and c.is_empty_handed]
                if idle_empty:
                    best_c = min(idle_empty, key=lambda c: _dist(c.x, c.z, bst.x, bst.z))
                    assign(best_c.idx, _ChefTask("station", bst.idx, "J", "pickup_burnt"))

        # 3. 检查是否已有现成成品盘可直接交付
        if serving_stations:
            # 3a. 厨师已端着成品盘
            for c in world.chefs:
                if c.idx in assigned_chefs:
                    continue
                if c.is_holding_plate and c.contents == target_needs:
                    sv = pick_nearest(c, serving_stations, allow_reserved=True)
                    if sv is not None:
                        interact: Literal["J", "wait"] = "J"
                        if self.selector.serve_delay_remaining > 0 and c.idx < len(sv.j_flags) and sv.j_flags[c.idx]:
                            self.selector.serve_delay_remaining -= 1
                            interact = "wait"
                        elif c.idx < len(sv.j_flags) and sv.j_flags[c.idx] and not c.prev_j:
                            # 无论正确订单还是错菜，按下 J 交付时立即解锁，下一帧重新按上层策略抽目标菜
                            self.selector.notify_delivered()
                        assign(c.idx, _ChefTask("station", sv.idx, interact, "serve_ready_plate"))
            # 3b. 台面上已有成品盘
            ready_plates_st = [
                st
                for st in world.stations
                if st.container == PLATE and st.contents == target_needs and st.idx not in reserved_stations
            ]
            for rp in ready_plates_st:
                idle_empty = [c for c in world.chefs if c.idx not in assigned_chefs and c.is_empty_handed]
                if idle_empty:
                    best_c = min(idle_empty, key=lambda c: _dist(c.x, c.z, rp.x, rp.z))
                    assign(best_c.idx, _ChefTask("station", rp.idx, "J", "pickup_ready_plate"))

        # 4. 选定“主工作盘（work_plate）”并计算剩余缺失食材
        work_plate_loc: tuple[str, int, tuple[int, ...], float, float] | None = None
        plate_cands: list[tuple[int, float, str, int, tuple[int, ...], float, float]] = []
        for c in world.chefs:
            if c.is_holding_plate and _is_subset(c.contents, target_needs) and c.contents != target_needs:
                plate_cands.append((len(c.contents), 0.0, "chef", c.idx, c.contents, c.x, c.z))
        for st in world.stations:
            if st.container == PLATE and _is_subset(st.contents, target_needs) and st.contents != target_needs:
                bonus = 0.05 if st.kind == COUNTER else 0.0
                plate_cands.append((len(st.contents), bonus, "station", st.idx, st.contents, st.x, st.z))
        for lo in world.looses:
            if lo.container == PLATE and _is_subset(lo.contents, target_needs) and lo.contents != target_needs:
                plate_cands.append((len(lo.contents), -0.1, "loose", lo.idx, lo.contents, lo.x, lo.z))

        if plate_cands:
            plate_cands.sort(key=lambda t: (-t[0], -t[1]))
            _, _, kind, idx, cont, px, pz = plate_cands[0]
            work_plate_loc = (kind, idx, cont, px, pz)
            missing = _multiset_diff(target_needs, cont)
        else:
            missing = list(target_needs)

        # 5. 先处理手里已经拿着东西但尚未分配任务的厨师
        handled_missing: list[int] = []

        def _find_ready_source_for_held_plate(chef: ChefState, need_list: list[int]) -> _ChefTask | None:
            """端着工作盘时，直接去找台上现成的熟饭（锅里）或切好/免切食材盛到盘子里。"""
            best_task: _ChefTask | None = None
            best_score = 1e9
            for code in set(need_list):
                for st in world.stations:
                    if st.idx in reserved_stations or st.idx in burn_skip_stations or st.on_fire:
                        continue
                    has_ready_in_cooker = st.container in COOKER_OBJS and code in st.contents
                    has_ready_single = st.single_item == code
                    if has_ready_in_cooker or has_ready_single:
                        d = _dist(chef.x, chef.z, st.x, st.z) + self._tie_bias(chef.idx, "st", st.idx)
                        if has_ready_in_cooker:
                            # 优先盛最先要烧糊的锅（burn_urgency 越小越紧迫），避免一锅一直空烧起火
                            d += st.burn_urgency * 6.0 - 2.0
                        if d < best_score:
                            best_score = d
                            best_task = _ChefTask("station", st.idx, "J", f"scoop_{code}")
            return best_task

        for c in world.chefs:
            if c.idx in assigned_chefs or c.is_empty_handed:
                continue

            # 5a. 手里端着工作盘
            if c.is_holding_plate and _is_subset(c.contents, target_needs):
                c_missing = _multiset_diff(target_needs, c.contents)
                scoop = _find_ready_source_for_held_plate(c, c_missing)
                if scoop is not None:
                    assign(c.idx, scoop)
                    continue
                # 场上暂无现成可盛食材：把工作盘放到空台上，释放自己去切菜/煮饭
                ctr = pick_nearest(c, empty_counters)
                if ctr is not None:
                    assign(c.idx, _ChefTask("station", ctr.idx, "J", "park_work_plate"))
                    continue

            # 5b. 手里拿着已熟的锅/炸篮
            if c.is_holding_cooker and c.contents:
                cooked_needed = [x for x in c.contents if x in missing]
                if cooked_needed and work_plate_loc is not None and work_plate_loc[0] == "station":
                    assign(c.idx, _ChefTask("station", work_plate_loc[1], "J", "pour_cooker_to_plate"))
                    handled_missing.append(cooked_needed[0])
                    continue
                # 否则放回灶台/空台
                home_pool = hobs if c.container == POT else fryers
                dst = pick_nearest(c, [s for s in home_pool if s.is_empty]) or pick_nearest(c, empty_counters)
                if dst is not None:
                    assign(c.idx, _ChefTask("station", dst.idx, "J", "place_cooker"))
                    continue

            item = c.single_item
            if item is not None:
                # 5c. 手里拿着目标缺失的成品食材（如海苔、切好的鱼）→ 直接合到工作盘
                if item in missing and work_plate_loc is not None and work_plate_loc[0] == "station":
                    wp_st = by_idx[work_plate_loc[1]]
                    if wp_st.kind in (COUNTER, CHOPPING_BOARD, DRYING_RACK):
                        assign(c.idx, _ChefTask("station", wp_st.idx, "J", f"combine_{item}"))
                        handled_missing.append(item)
                        continue
                # 5d. 手里拿着需要切的生食材 → 放到空砧板
                if item in RAW_TO_READY:
                    free_boards = [b for b in chopping_boards if b.is_empty and not b.on_fire]
                    bd = pick_nearest(c, free_boards)
                    if bd is not None:
                        assign(c.idx, _ChefTask("station", bd.idx, "J", f"place_raw_{item}"))
                        handled_missing.append(RAW_TO_READY[item])
                        continue
                # 5e. 手里拿着需要下锅/下炸锅的食材（如生寿司米）→ 放到空锅/空炸篮
                if item in PRECOOK_TO_COOKED:
                    spec = PRECOOK_TO_COOKED[item]
                    cooker_sts = [
                        st
                        for st in world.stations
                        if st.container == spec.cooker_obj
                        and not st.contents
                        and not st.on_fire
                        and (st.kind == spec.cook_station)
                    ]
                    dst = pick_nearest(c, cooker_sts)
                    if dst is not None:
                        assign(c.idx, _ChefTask("station", dst.idx, "J", f"load_cooker_{item}"))
                        handled_missing.append(spec.target_code)
                        continue
                # 5f. 兜底：手头杂物放到空台（保留复用机会）
                ctr = pick_nearest(c, empty_counters)
                if ctr is not None:
                    assign(c.idx, _ChefTask("station", ctr.idx, "J", f"stash_{item}"))
                    continue

        # 从 missing 中扣掉已被手持物品处理的项
        rem_missing = list(missing)
        for hm in handled_missing:
            if hm in rem_missing:
                rem_missing.remove(hm)

        # 6. 若工作盘还停在 PLATE_RETURN（无法直接合菜），先搬一块干净盘到空台
        if work_plate_loc is not None and work_plate_loc[0] == "station":
            wp_st = by_idx[work_plate_loc[1]]
            if wp_st.kind == PLATE_RETURN:
                idle_empty = [c for c in world.chefs if c.idx not in assigned_chefs and c.is_empty_handed]
                if idle_empty and wp_st.idx not in reserved_stations:
                    best_c = min(idle_empty, key=lambda c: _dist(c.x, c.z, wp_st.x, wp_st.z))
                    assign(best_c.idx, _ChefTask("station", wp_st.idx, "J", "take_plate_from_return"))

        # 7. 若所有干净盘都没了且有脏盘（Story 1-3 等），派厨师洗盘
        if work_plate_loc is None and sinks:
            dirty_sink = next((s for s in sinks if s.container == DIRTY_PLATE and s.idx not in reserved_stations), None)
            idle_empty = [c for c in world.chefs if c.idx not in assigned_chefs and c.is_empty_handed]
            if dirty_sink is not None and idle_empty:
                best_c = min(idle_empty, key=lambda c: _dist(c.x, c.z, dirty_sink.x, dirty_sink.z))
                assign(best_c.idx, _ChefTask("station", dirty_sink.idx, "K_hold", "wash_plate"))
            else:
                dirty_st = next(
                    (s for s in world.stations if s.container == DIRTY_PLATE and s.kind != SINK and s.idx not in reserved_stations),
                    None,
                )
                if dirty_st is not None and idle_empty:
                    best_c = min(idle_empty, key=lambda c: _dist(c.x, c.z, dirty_st.x, dirty_st.z))
                    assign(best_c.idx, _ChefTask("station", dirty_st.idx, "J", "fetch_dirty_plate"))

        # 8. 为剩余 missing 食材生成并行子任务并分配给空闲厨师
        # 按耗时降序排优先级：先下锅煮饭 > 切菜 > 盛已熟食材 > 拿免切海苔
        def _need_priority(code: int) -> int:
            spec = INGREDIENT_SPECS.get(code)
            if spec is None:
                return 9
            if spec.cook_type is not None:
                return 0
            if spec.raw_code is not None:
                return 1
            return 2

        for code in sorted(rem_missing, key=_need_priority):
            idle_empty = [c for c in world.chefs if c.idx not in assigned_chefs and c.is_empty_handed]
            if not idle_empty:
                break
            spec = INGREDIENT_SPECS.get(code)
            if spec is None:
                continue

            # 8a. 场上已有现成成品（在台面/砧板/地上/已熟锅里）
            ready_in_cooker = [
                st
                for st in world.stations
                if st.container in COOKER_OBJS
                and code in st.contents
                and st.idx not in reserved_stations
                and st.idx not in burn_skip_stations
                and not st.on_fire
            ]
            if ready_in_cooker:
                # 派空闲厨师去拿工作盘（再去锅边盛出）；若工作盘已在台面上直接去端盘子
                if work_plate_loc is not None and work_plate_loc[0] == "station" and work_plate_loc[1] not in reserved_stations:
                    wp_st = by_idx[work_plate_loc[1]]
                    best_c = min(
                        idle_empty,
                        key=lambda c: _dist(c.x, c.z, wp_st.x, wp_st.z) + self._tie_bias(c.idx, "st", wp_st.idx),
                    )
                    assign(best_c.idx, _ChefTask("station", wp_st.idx, "J", f"grab_plate_for_cooked_{code}"))
                    continue
                if work_plate_loc is not None and work_plate_loc[0] == "loose" and work_plate_loc[1] not in reserved_looses:
                    lo = next((x for x in world.looses if x.idx == work_plate_loc[1]), None)
                    if lo is not None:
                        best_c = min(idle_empty, key=lambda c: _dist(c.x, c.z, lo.x, lo.z))
                        assign(best_c.idx, _ChefTask("loose", lo.idx, "J", f"grab_loose_plate_{code}"))
                        continue
                continue  # 工作盘正由另一位厨师端着，对方第 5a 步会直接去盛

            ready_st = [
                st
                for st in world.stations
                if st.single_item == code and st.idx not in reserved_stations and not st.on_fire
            ]
            if ready_st and work_plate_loc is not None and work_plate_loc[0] == "station":
                best_c, best_s = min(
                    ((c, s) for c in idle_empty for s in ready_st),
                    key=lambda pair: _dist(pair[0].x, pair[0].z, pair[1].x, pair[1].z)
                    + self._tie_bias(pair[0].idx, "st", pair[1].idx),
                )
                assign(best_c.idx, _ChefTask("station", best_s.idx, "J", f"fetch_ready_{code}"))
                continue

            ready_lo = [lo for lo in world.looses if lo.single_item == code and lo.idx not in reserved_looses]
            if ready_lo:
                best_c, best_l = min(
                    ((c, lo) for c in idle_empty for lo in ready_lo),
                    key=lambda pair: _dist(pair[0].x, pair[0].z, pair[1].x, pair[1].z),
                )
                assign(best_c.idx, _ChefTask("loose", best_l.idx, "J", f"pickup_loose_{code}"))
                continue

            # 8b. 需要烹饪的食材（如 SUSHI_RICE_COOKED）
            if spec.cook_type is not None:
                # 已经在锅里煮着了？那就不用重复下锅，让空闲厨师去做别的缺失食材（忽略故意放任烧糊的那一锅）！
                already_cooking = any(
                    st.container == spec.cooker_obj
                    and spec.pre_cook_code in st.contents
                    and st.kind == spec.cook_station
                    and st.idx not in burn_skip_stations
                    and not st.on_fire
                    for st in world.stations
                )
                if already_cooking:
                    continue
                # 找灶台上的空锅
                empty_cooker_on_hob = [
                    st
                    for st in world.stations
                    if st.container == spec.cooker_obj
                    and not st.contents
                    and st.kind == spec.cook_station
                    and not st.on_fire
                    and st.idx not in reserved_stations
                ]
                if not empty_cooker_on_hob:
                    # 如果有空锅落在普通台面上，先搬回灶台
                    stray_cooker = [
                        st
                        for st in world.stations
                        if st.container == spec.cooker_obj and not st.contents and st.kind != spec.cook_station
                    ]
                    if stray_cooker:
                        best_c, best_s = min(
                            ((c, s) for c in idle_empty for s in stray_cooker),
                            key=lambda pair: _dist(pair[0].x, pair[0].z, pair[1].x, pair[1].z),
                        )
                        assign(best_c.idx, _ChefTask("station", best_s.idx, "J", "fetch_stray_cooker"))
                    continue
                # 去取原料（若前置需要切，先走切菜链；否则直接从原料箱拿）
                if spec.raw_code is not None:
                    self._assign_chop_or_fetch(
                        idle_empty, spec.raw_code, spec.pre_cook_code, spec.crate_kind,
                        world, chopping_boards, reserved_stations, reserved_looses, assign,
                    )
                else:
                    self._assign_fetch_from_source(
                        idle_empty, spec.pre_cook_code, spec.crate_kind,
                        world, reserved_stations, reserved_looses, assign, f"fetch_cook_ing_{code}",
                    )
                continue

            # 8c. 需要切菜的食材（如 FISH_CHOPPED / CUCUMBER_CHOPPED）
            if spec.raw_code is not None:
                self._assign_chop_or_fetch(
                    idle_empty, spec.raw_code, code, spec.crate_kind,
                    world, chopping_boards, reserved_stations, reserved_looses, assign,
                )
                continue

            # 8d. 免加工直接可拿的食材（如 SEAWEED）
            self._assign_fetch_from_source(
                idle_empty, code, spec.crate_kind,
                world, reserved_stations, reserved_looses, assign, f"fetch_direct_{code}",
            )

        # 9. 流水线超前预备（空闲厨师提前煮下一锅米 / 预切下一份鱼，显著提速）
        if self.cfg.pipeline_lookahead:
            idle_empty = [c for c in world.chefs if c.idx not in assigned_chefs and c.is_empty_handed]
            if idle_empty:
                self._assign_lookahead(idle_empty, world, chopping_boards, reserved_stations, reserved_looses, assign)

        return tasks

    def _assign_fetch_from_source(
        self,
        idle_chefs: list[ChefState],
        item_code: int,
        crate_kind: int | None,
        world: WorldView,
        reserved_stations: set[int],
        reserved_looses: set[int],
        assign: Any,
        note: str,
    ) -> bool:
        # 优先捡地上或普通台面上现成的同类原料，其次从原料箱取
        cands_st = [
            st
            for st in world.stations
            if st.idx not in reserved_stations
            and not st.on_fire
            and (st.single_item == item_code or (crate_kind is not None and st.kind == crate_kind))
        ]
        cands_lo = [lo for lo in world.looses if lo.single_item == item_code and lo.idx not in reserved_looses]
        best_cost = 1e9
        best_choice: tuple[int, _ChefTask] | None = None
        for c in idle_chefs:
            for st in cands_st:
                cost = _dist(c.x, c.z, st.x, st.z) + self._tie_bias(c.idx, "st", st.idx)
                if st.single_item == item_code:
                    cost -= 0.5
                if cost < best_cost:
                    best_cost = cost
                    best_choice = (c.idx, _ChefTask("station", st.idx, "J", note))
            for lo in cands_lo:
                cost = _dist(c.x, c.z, lo.x, lo.z) - 0.5 + self._tie_bias(c.idx, "lo", lo.idx)
                if cost < best_cost:
                    best_cost = cost
                    best_choice = (c.idx, _ChefTask("loose", lo.idx, "J", note))
        if best_choice is not None:
            assign(best_choice[0], best_choice[1])
            return True
        return False

    def _assign_chop_or_fetch(
        self,
        idle_chefs: list[ChefState],
        raw_code: int,
        ready_code: int,
        crate_kind: int | None,
        world: WorldView,
        chopping_boards: list[StationState],
        reserved_stations: set[int],
        reserved_looses: set[int],
        assign: Any,
    ) -> bool:
        # 1) 砧板上已有待切生食材 → 立刻去按住 K 切完
        boards_with_raw = [
            b for b in chopping_boards if b.single_item == raw_code and b.idx not in reserved_stations and not b.on_fire
        ]
        if boards_with_raw:
            best_c, best_b = min(
                ((c, b) for c in idle_chefs for b in boards_with_raw),
                key=lambda pair: _dist(pair[0].x, pair[0].z, pair[1].x, pair[1].z)
                + self._tie_bias(pair[0].idx, "st", pair[1].idx),
            )
            assign(best_c.idx, _ChefTask("station", best_b.idx, "K_hold", f"chop_{raw_code}"))
            return True
        # 2) 有空砧板 → 先去拿生食材
        has_free_board = any(b.is_empty and not b.on_fire for b in chopping_boards)
        if not has_free_board:
            return False
        return self._assign_fetch_from_source(
            idle_chefs, raw_code, crate_kind, world, reserved_stations, reserved_looses, assign, f"fetch_raw_{raw_code}",
        )

    def _assign_lookahead(
        self,
        idle_chefs: list[ChefState],
        world: WorldView,
        chopping_boards: list[StationState],
        reserved_stations: set[int],
        reserved_looses: set[int],
        assign: Any,
    ) -> None:
        if not world.orders:
            return
        future_needs = [code for o in world.orders[:3] for code in o.needs]
        for code in dict.fromkeys(future_needs):
            spec = INGREDIENT_SPECS.get(code)
            if spec is None or not idle_chefs:
                continue
            # 提前给空闲锅下米（最多同时保持 2 口正常锅在煮/已熟，避免非计划烧糊）
            if spec.cook_type is not None and spec.raw_code is None:
                burn_skip = self._intentional_burn_stations()
                n_active = sum(
                    1
                    for st in world.stations
                    if st.container == spec.cooker_obj
                    and st.idx not in burn_skip
                    and (code in st.contents or spec.pre_cook_code in st.contents)
                )
                empty_cooker = any(
                    st.container == spec.cooker_obj and not st.contents and st.kind == spec.cook_station and not st.on_fire
                    for st in world.stations
                )
                if n_active < 2 and empty_cooker:
                    if self._assign_fetch_from_source(
                        idle_chefs, spec.pre_cook_code, spec.crate_kind,
                        world, reserved_stations, reserved_looses, assign, f"lookahead_cook_{code}",
                    ):
                        return
            # 提前切一份下一单需要的生食材（砧板上待切或场上库存 < 2）
            if spec.raw_code is not None and spec.cook_type is None:
                n_stock = sum(1 for st in world.stations if st.single_item == code)
                if n_stock < 1:
                    if self._assign_chop_or_fetch(
                        idle_chefs, spec.raw_code, code, spec.crate_kind,
                        world, chopping_boards, reserved_stations, reserved_looses, assign,
                    ):
                        return

    # ---------- 底层导航与动作输出 ----------

    def _execute_task(
        self,
        chef: ChefState,
        task: _ChefTask,
        world: WorldView,
        grid: KitchenGrid,
        reserved_cells: set[tuple[int, int]],
    ) -> np.ndarray:
        if task.kind == "idle":
            return np.zeros(4, dtype=np.int64)

        # 卡住脱离动作优先执行
        if chef.idx in self._escape_steps:
            rem, esc_dir = self._escape_steps[chef.idx]
            if rem > 1:
                self._escape_steps[chef.idx] = (rem - 1, esc_dir)
            else:
                self._escape_steps.pop(chef.idx, None)
            return np.array([esc_dir, 0, 0, 0], dtype=np.int64)

        if task.kind == "station":
            st = next((s for s in world.stations if s.idx == task.target_idx), None)
            if st is None:
                return np.zeros(4, dtype=np.int64)
            tx, tz = st.x, st.z
            j_locked = chef.idx < len(st.j_flags) and st.j_flags[chef.idx]
            k_locked = chef.idx < len(st.k_flags) and st.k_flags[chef.idx]
            stand_goals = grid.stand_cells.get(st.idx, [])
        else:
            lo = next((l for l in world.looses if l.idx == task.target_idx), None)
            if lo is None:
                return np.zeros(4, dtype=np.int64)
            tx, tz = lo.x, lo.z
            j_locked = chef.idx < len(lo.j_flags) and lo.j_flags[chef.idx]
            k_locked = chef.idx < len(lo.k_flags) and lo.k_flags[chef.idx]
            stand_goals = [grid.nearest_walkable(lo.x, lo.z)]

        # 1. 已被 Unity 锁定为 J/K 目标 → 直接执行交互按键
        if task.interact == "wait" and j_locked:
            return np.zeros(4, dtype=np.int64)
        if task.interact == "J" and j_locked:
            # J 是上升沿触发：上一步按着则松开 1 步
            return np.array([0, 0 if chef.prev_j else 1, 0, 0], dtype=np.int64)
        if task.interact == "K_hold" and (k_locked or chef.operating):
            return np.array([0, 0, 1, 0], dtype=np.int64)
        if task.interact == "K_spray":
            # 灭火器不会点亮 k_target_flags：紧贴着火台面（j_locked 或 <=1.25 格）且正对火源时原地按住 K 喷射；
            # 若距离稍远或朝向偏了，一边贴近/转向火源一边按住 K，避免站远了喷不到火。
            cells = grid.station_cells.get(task.target_idx, [(round(tx), round(tz))])
            nx, nz = min(cells, key=lambda p: _dist(chef.x, chef.z, p[0], p[1]))
            dx, dz = nx - chef.x, nz - chef.z
            d_fire = math.hypot(dx, dz)
            if j_locked or d_fire <= 1.25:
                dot = (dx * chef.fx + dz * chef.fz) / max(d_fire, 1e-6)
                if dot >= 0.78:
                    return np.array([0, 0, 1, 0], dtype=np.int64)
                aim_dir = _vec_to_dir(dx, dz, deadzone=0.01)
                return np.array([aim_dir, 0, 1, 0], dtype=np.int64)

        # 2. 检测卡住并触发短脱离
        if self._stuck_steps.get(chef.idx, 0) >= self.cfg.stuck_threshold:
            self._stuck_steps[chef.idx] = 0
            cur_cell = grid.nearest_walkable(chef.x, chef.z)
            walkable_dirs = [
                d
                for d, (dx, dz) in enumerate(_DIR_VECS[1:], start=1)
                if grid.is_walkable(cur_cell[0] + dx, cur_cell[1] + dz)
            ]
            if walkable_dirs:
                esc_dir = int(walkable_dirs[int(self.rng.integers(len(walkable_dirs)))])
                self._escape_steps[chef.idx] = (1, esc_dir)
                return np.array([esc_dir, 0, 0, 0], dtype=np.int64)

        # 3. 已经在目标相邻站位但尚未被 Unity 锁定 → 面向目标微调靠近
        cur_cell = grid.nearest_walkable(chef.x, chef.z)
        if cur_cell in stand_goals and _dist(chef.x, chef.z, cur_cell[0], cur_cell[1]) < 0.48:
            # 朝向多格工作台最近点
            if task.kind == "station":
                cells = grid.station_cells.get(task.target_idx, [(round(tx), round(tz))])
                nx, nz = min(cells, key=lambda p: _dist(chef.x, chef.z, p[0], p[1]))
                d = _vec_to_dir(nx - chef.x, nz - chef.z, deadzone=0.01)
            else:
                d = _vec_to_dir(tx - chef.x, tz - chef.z, deadzone=0.01)
            reserved_cells.add(cur_cell)
            return np.array([d, 0, 0, 0], dtype=np.int64)

        # 4. A* 避让寻路
        penalties: dict[tuple[int, int], float] = {rc: 4.0 for rc in reserved_cells}
        for other in world.chefs:
            if other.idx == chef.idx:
                continue
            oc = grid.nearest_walkable(other.x, other.z)
            penalties[oc] = penalties.get(oc, 0.0) + 6.0

        path = grid.astar(cur_cell, stand_goals, penalties=penalties)
        if len(path) >= 2:
            wx, wz = float(path[1][0]), float(path[1][1])
            reserved_cells.add(path[1])
        elif stand_goals:
            gx, gz = min(stand_goals, key=lambda p: _dist(chef.x, chef.z, p[0], p[1]))
            wx, wz = float(gx), float(gz)
            reserved_cells.add((gx, gz))
        else:
            wx, wz = tx, tz

        move_dir = _vec_to_dir(wx - chef.x, wz - chef.z, deadzone=0.04)
        # 长直道冲刺加速（离队友足够远、路径 >= 3 格且朝向一致）
        dash = 0
        if self.cfg.use_dash and not chef.prev_l and len(path) >= 4 and move_dir != 0:
            vx, vz = _DIR_VECS[move_dir]
            vnorm = math.hypot(vx, vz)
            aligned = (vx * chef.fx + vz * chef.fz) / max(vnorm, 1e-6) > 0.75
            far_from_others = all(
                _dist(chef.x, chef.z, o.x, o.z) > 1.8 for o in world.chefs if o.idx != chef.idx
            )
            if aligned and far_from_others:
                dash = 1

        return np.array([move_dir, 0, 0, dash], dtype=np.int64)
