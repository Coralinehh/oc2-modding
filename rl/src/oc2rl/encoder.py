"""把游戏快照（StateSnapshot.cs 输出的 JSON）编码成观测 Observation。

字段布局由 schema.py 统一定义；编码器直接按 schema 切片写入预分配的
codes (int64) / nums (float32) / mask (float32) 数组，不再经由魔法下标的中间行。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import codes
from .schema import (
    CHEF_SCHEMA,
    GLOBAL_SCHEMA,
    ITEM_SCHEMA,
    LOOSE_SCHEMA,
    MAX_CHEFS,
    MAX_CONTENTS,
    MAX_LOOSE,
    MAX_ORDERS,
    MAX_STATIONS,
    ORDER_SCHEMA,
    STATION_SCHEMA,
    TARGET_DIM,
)

log = logging.getLogger(__name__)

Snapshot = dict[str, Any]
WarnFn = Callable[[str], None]

UNLIMITED_TIME = 1000.0  # 12.2 节：无限时模式按 1000 秒算
NO_ENTITY_ID = -1        # loose_ids 补位槽位（或缺少 entityId）的占位值

# 兼容常用维度常量（值全部由 schema 派生）
GLOBAL_DIM = GLOBAL_SCHEMA.dim
ORDER_DIM = ORDER_SCHEMA.dim
ITEM_DIM = ITEM_SCHEMA.dim
CHEF_DIM = CHEF_SCHEMA.dim
STATION_DIM = STATION_SCHEMA.dim
LOOSE_DIM = LOOSE_SCHEMA.dim

# 预取 schema 切片（模块加载时算一次，热路径零字典开销）
_G_TIME_REM = GLOBAL_SCHEMA.num_slice("time_remaining")
_G_MULT = GLOBAL_SCHEMA.num_idx("multiplier")
_G_NEXT_ORD = GLOBAL_SCHEMA.num_slice("time_until_order")

_ORD_NEEDS = ORDER_SCHEMA.code_slice("needs")
_ORD_REM = ORDER_SCHEMA.num_slice("remaining")
_ORD_RATIO = ORDER_SCHEMA.num_idx("remaining_ratio")
_ORD_SCORE = ORDER_SCHEMA.num_idx("base_score")
_ORD_SLOT_START = ORDER_SCHEMA.num_slice("slot_onehot").start

_ITEM_STATION = ITEM_SCHEMA.code_idx("station")
_ITEM_CONTAINER = ITEM_SCHEMA.code_idx("container")
_ITEM_CONTENTS = ITEM_SCHEMA.code_slice("contents")
_ITEM_POS = ITEM_SCHEMA.num_slice("pos")
_ITEM_VEL = ITEM_SCHEMA.num_slice("vel")
_ITEM_STACK = ITEM_SCHEMA.num_idx("stack_size")
_ITEM_COOK = ITEM_SCHEMA.num_slice("time_to_cook")
_ITEM_BURN = ITEM_SCHEMA.num_slice("time_to_burn")
_ITEM_PROG = ITEM_SCHEMA.num_idx("progress")

_CHEF_POS = CHEF_SCHEMA.num_slice("pos")
_CHEF_FACING = CHEF_SCHEMA.num_slice("facing")
_CHEF_VEL = CHEF_SCHEMA.num_slice("vel")
_CHEF_OPERATING = CHEF_SCHEMA.num_idx("operating")
_CHEF_AIMING = CHEF_SCHEMA.num_idx("aiming_throw")
_CHEF_J_REL = CHEF_SCHEMA.num_slice("j_target_rel")
_CHEF_HAS_J = CHEF_SCHEMA.num_idx("has_j_target")
_CHEF_K_REL = CHEF_SCHEMA.num_slice("k_target_rel")
_CHEF_HAS_K = CHEF_SCHEMA.num_idx("has_k_target")
_CHEF_PREV_BTN = CHEF_SCHEMA.num_slice("prev_buttons")
_CHEF_ITEM_CODES = CHEF_SCHEMA.item_codes
_CHEF_ITEM_NUMS = CHEF_SCHEMA.item_nums

_ST_KIND = STATION_SCHEMA.code_idx("kind")
_ST_POS = STATION_SCHEMA.num_slice("pos")
_ST_SIZE = STATION_SCHEMA.num_slice("size")
_ST_ON_FIRE = STATION_SCHEMA.num_idx("on_fire")
_ST_FIRE_STR = STATION_SCHEMA.num_idx("fire_strength")
_ST_J_FLAGS = STATION_SCHEMA.num_slice("j_target_flags")
_ST_K_FLAGS = STATION_SCHEMA.num_slice("k_target_flags")
_ST_ITEM_CODES = STATION_SCHEMA.item_codes
_ST_ITEM_NUMS = STATION_SCHEMA.item_nums

_LOOSE_J_FLAGS = LOOSE_SCHEMA.num_slice("j_target_flags")
_LOOSE_K_FLAGS = LOOSE_SCHEMA.num_slice("k_target_flags")
_LOOSE_ITEM_CODES = LOOSE_SCHEMA.item_codes
_LOOSE_ITEM_NUMS = LOOSE_SCHEMA.item_nums


def T(t: float) -> tuple[float, float, float]:
    """截断多尺度时间编码（第 5 节）。"""
    t = max(0.0, float(t))
    return (min(t, 10.0) / 10.0, min(t, 100.0) / 100.0, min(t, 1000.0) / 1000.0)


@dataclass
class Observation:
    """观测输出（文档 13.1 节）。编码字段是 int64，数值字段是 float32，掩码有效行为 1。"""

    global_nums: np.ndarray    # [7]
    order_codes: np.ndarray    # [5, 6]
    order_nums: np.ndarray     # [5, 10]
    order_mask: np.ndarray     # [5]
    chef_codes: np.ndarray     # [4, 8]
    chef_nums: np.ndarray      # [4, 29]（自身 17 含 prev_J/K/L + item 12）
    chef_mask: np.ndarray      # [4]
    station_codes: np.ndarray  # [48, 9]
    station_nums: np.ndarray   # [48, 26]
    station_mask: np.ndarray   # [48]
    loose_codes: np.ndarray    # [64, 8]
    loose_nums: np.ndarray     # [64, 20]
    loose_mask: np.ndarray     # [64]
    loose_ids: np.ndarray      # [64] int64，对应散放物品的 entityId（补位为 -1），不进模型输入，供跨帧对齐用
    chef_held_ids: np.ndarray  # [4] int64，每位厨师手持物品的 entityId（空手/补位为 -1），供对齐 held→loose
    warnings: list[str] = field(default_factory=list)
    """编码过程中遇到的问题，例如编码表以外的东西（编成 1）、行数超过上限。"""


class Frame:
    """世界坐标 → 观测坐标（4.1 节）：原点是网格 0 的格子 (0,0,0)，用网格 0 的坐标轴，单位是格。"""

    def __init__(self, grid0: dict[str, Any]):
        self.ox, _, self.oz = grid0["cell0Pos"]
        cell = grid0.get("cellSize") or [1.2, 1.0, 1.2]
        self.sx, self.sz = cell[0], cell[2]
        theta = math.radians(grid0.get("rotationY", 0.0))
        self.cos, self.sin = math.cos(theta), math.sin(theta)

    def _rotate(self, dx: float, dz: float) -> tuple[float, float]:
        # 世界轴 → 网格局部轴：Unity 绕 y 轴旋转的逆变换
        return dx * self.cos - dz * self.sin, dx * self.sin + dz * self.cos

    def pos(self, world: list[float]) -> tuple[float, float]:
        """世界坐标 [x, y, z] → 格。"""
        lx, lz = self._rotate(world[0] - self.ox, world[2] - self.oz)
        return lx / self.sx, lz / self.sz

    def vec(self, dx: float, dz: float) -> tuple[float, float]:
        """世界坐标里的位移或速度（x、z 分量）→ 格（或格/秒）。"""
        lx, lz = self._rotate(dx, dz)
        return lx / self.sx, lz / self.sz

    def direction(self, dx: float, dz: float) -> tuple[float, float]:
        """方向向量只旋转、不缩放。"""
        return self._rotate(dx, dz)


class _Context:
    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self.warnings: list[str] = []
        self.frame = Frame(snapshot["grids"][0])

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        log.warning(message)

    def code_or_unknown(self, code: int | None, what: str) -> int:
        if code is None:
            self.warn(f"编码表里没有 {what}，编为 1（未知）")
            return codes.UNKNOWN
        return code


# ---------- 公共预处理 ----------


def merge_stacks(items: list[dict], on_warn: WarnFn | None = None) -> list[dict]:
    """合并盘子堆与其成员（encoder 与 shaping 共用）。

    盘子堆的成员记在 ServerStack.m_stackItems 里（从下到上）。干净盘子堆的每张盘子
    都是吸附在堆上的可拿起物品：它们不单独成行，放在堆上的食物在最上面那张里，所以把
    那张的内容算到堆上（6.4 节）。脏盘子堆的成员不是可拿起的物品，不在物品列表里。
    """
    by_id = {item.get("entityId"): item for item in items}
    members: set = set()
    merged: list[dict] = []
    for item in items:
        stack_ids = item.get("stackItems")
        if not stack_ids:
            merged.append(item)
            continue
        members.update(stack_ids)
        if "ServerCleanPlateStack" not in (item.get("components") or []):
            merged.append(item)
            continue
        top = by_id.get(stack_ids[-1])
        if top is None:
            if on_warn is not None:
                on_warn(f"盘子堆 {item.get('object')} 最上面那张（id {stack_ids[-1]}）不在物品列表里")
            merged.append(item)
        elif top.get("contents"):
            merged.append({**item, "contents": top["contents"]})
        else:
            merged.append(item)
    return [item for item in merged if item.get("entityId") not in members]


# ---------- 主入口 ----------


def encode(snapshot: Snapshot) -> Observation:
    """把一份快照直接编码成 Observation。"""
    ctx = _Context(snapshot)

    # 1. 厨师与工作台排序、查表
    chefs = sorted(snapshot.get("chefs") or [], key=lambda c: c["player"])
    if len(chefs) > MAX_CHEFS:
        ctx.warn(f"厨师有 {len(chefs)} 位，超过上限 {MAX_CHEFS}，多出的丢弃")
        chefs = chefs[:MAX_CHEFS]
    chef_index = {c["player"]: i for i, c in enumerate(chefs)}

    stations = _sorted_stations(snapshot, ctx)
    station_by_id = {s["entityId"]: s for s in stations}
    station_codes_map = {
        s["entityId"]: ctx.code_or_unknown(
            codes.station_code(s.get("kind"), s.get("dispenses")),
            f"工作台 {s.get('object')}（kind={s.get('kind')}, dispenses={s.get('dispenses')}）",
        )
        for s in stations
    }

    # 2. 物品归属分流（每件物品只出现一次）+ 水槽脏盘合成
    held, placed, loose = _assign_items(snapshot, chef_index, station_by_id, ctx)

    # 3. 预分配零初始化数组
    global_nums = np.zeros(GLOBAL_SCHEMA.n_nums, dtype=np.float32)

    order_codes = np.zeros((MAX_ORDERS, ORDER_SCHEMA.n_codes), dtype=np.int64)
    order_nums = np.zeros((MAX_ORDERS, ORDER_SCHEMA.n_nums), dtype=np.float32)
    order_mask = np.zeros(MAX_ORDERS, dtype=np.float32)

    chef_codes = np.zeros((MAX_CHEFS, CHEF_SCHEMA.n_codes), dtype=np.int64)
    chef_nums = np.zeros((MAX_CHEFS, CHEF_SCHEMA.n_nums), dtype=np.float32)
    chef_mask = np.zeros(MAX_CHEFS, dtype=np.float32)
    chef_held_ids = np.full(MAX_CHEFS, NO_ENTITY_ID, dtype=np.int64)

    station_codes = np.zeros((MAX_STATIONS, STATION_SCHEMA.n_codes), dtype=np.int64)
    station_nums = np.zeros((MAX_STATIONS, STATION_SCHEMA.n_nums), dtype=np.float32)
    station_mask = np.zeros(MAX_STATIONS, dtype=np.float32)

    loose_codes = np.zeros((MAX_LOOSE, LOOSE_SCHEMA.n_codes), dtype=np.int64)
    loose_nums = np.zeros((MAX_LOOSE, LOOSE_SCHEMA.n_nums), dtype=np.float32)
    loose_mask = np.zeros(MAX_LOOSE, dtype=np.float32)
    loose_ids = np.full(MAX_LOOSE, NO_ENTITY_ID, dtype=np.int64)

    # 4. 逐部分按 schema 写入
    _write_global(global_nums, snapshot, ctx)

    orders = (snapshot.get("orders") or {}).get("active") or []
    if len(orders) > MAX_ORDERS:
        ctx.warn(f"订单有 {len(orders)} 单，超过上限 {MAX_ORDERS}，多出的丢弃")
        orders = orders[:MAX_ORDERS]
    order_mask[: len(orders)] = 1.0
    for i, order in enumerate(orders):
        _write_order(order_codes[i], order_nums[i], order, i, ctx)

    chef_mask[: len(chefs)] = 1.0
    for i, chef in enumerate(chefs):
        held_item = held.get(chef["player"])
        if held_item is not None and held_item.get("entityId") is not None:
            chef_held_ids[i] = int(held_item["entityId"])
        _write_chef(chef_codes[i], chef_nums[i], chef, held_item, ctx)

    station_mask[: len(stations)] = 1.0
    for i, st in enumerate(stations):
        sid = st["entityId"]
        sc = station_codes_map[sid]
        _write_station(station_codes[i], station_nums[i], st, sc, placed.get(sid), ctx)

    loose_mask[: len(loose)] = 1.0
    for i, item in enumerate(loose):
        eid = item.get("entityId")
        if eid is not None:
            loose_ids[i] = int(eid)
        _write_item(loose_codes[i, _LOOSE_ITEM_CODES], loose_nums[i, _LOOSE_ITEM_NUMS], item, codes.EMPTY, ctx)

    # 5. 反标厨师 J / K 目标到对应工作台或散放物品行
    _write_target_flags(chefs, stations, placed, held, loose, _stack_of(snapshot), station_nums, loose_nums, ctx)

    return Observation(
        global_nums=global_nums,
        order_codes=order_codes, order_nums=order_nums, order_mask=order_mask,
        chef_codes=chef_codes, chef_nums=chef_nums, chef_mask=chef_mask,
        station_codes=station_codes, station_nums=station_nums, station_mask=station_mask,
        loose_codes=loose_codes, loose_nums=loose_nums, loose_mask=loose_mask,
        loose_ids=loose_ids,
        chef_held_ids=chef_held_ids,
        warnings=ctx.warnings,
    )


# ---------- 归属与预处理 ----------


def _sorted_stations(snapshot: Snapshot, ctx: _Context) -> list[dict]:
    """工作台按网格、最小 z、最小 x 排序（9.2 节）。"""
    stations = list((snapshot.get("stations") or {}).get("list") or [])

    def key(s: dict) -> tuple:
        cell_min = s.get("cellMin") or [math.inf, math.inf]
        return (s.get("grid", math.inf), cell_min[1], cell_min[0])

    stations.sort(key=key)
    if len(stations) > MAX_STATIONS:
        ctx.warn(f"工作台有 {len(stations)} 个，超过上限 {MAX_STATIONS}，多出的丢弃")
        stations = stations[:MAX_STATIONS]
    return stations


def _assign_items(
    snapshot: Snapshot,
    chef_index: dict[int, int],
    station_by_id: dict[int, dict],
    ctx: _Context,
) -> tuple[dict[int, dict], dict[int, dict], list[dict]]:
    """把物品唯一分配到厨师手上、工作台上或散放列表，并合成水槽脏盘子。"""
    items = merge_stacks(snapshot.get("items") or [], on_warn=ctx.warn)
    held: dict[int, dict] = {}
    placed: dict[int, dict] = {}
    loose: list[dict] = []

    for item in items:
        on_station = (item.get("onStation") or {}).get("entityId")
        if item.get("heldBy") is not None and item["heldBy"] in chef_index:
            held[item["heldBy"]] = item
        elif on_station in station_by_id:
            placed[on_station] = item
        else:
            if item.get("attached"):
                ctx.warn(f"物品 {item.get('object')}（id {item.get('entityId')}）吸附在未知的东西上，暂按散放物品处理")
            loose.append(item)

    # 水槽里的脏盘子已不是独立物品，用水槽状态合成虚拟 item（13.2 节）
    for sink in snapshot.get("washing") or []:
        if sink.get("plateCount", 0) <= 0:
            continue
        sid = sink.get("entityId")
        if sid not in station_by_id:
            ctx.warn(f"水槽 {sink.get('object')} 不在工作台列表里，跳过它的脏盘子")
            continue
        if sid in placed:
            ctx.warn(f"水槽 {sink.get('object')} 上同时有物品和脏盘子，保留物品")
            continue
        placed[sid] = _sink_item(sink, station_by_id[sid])

    if len(loose) > MAX_LOOSE:
        ctx.warn(f"散放物品有 {len(loose)} 件，超过上限 {MAX_LOOSE}，多出的丢弃")
        loose = loose[:MAX_LOOSE]

    return held, placed, loose


def _sink_item(sink: dict, station: dict) -> dict:
    """用水槽状态合成水槽里的脏盘子（13.2 节）。"""
    clean_time = sink.get("cleanPlateTime") or 0.0
    return {
        "object": f"{sink.get('object')}（水槽里的脏盘子）",
        "pos": station["center"],
        "components": ["ServerDirtyPlateStack"],
        "stackSize": sink["plateCount"],
        "washProgress": (sink.get("cleaningTimer", 0.0) / clean_time) if clean_time > 0 else 0.0,
    }


def _stack_of(snapshot: Snapshot) -> dict:
    """盘子堆成员 entityId → 盘子堆 entityId。"""
    return {
        member: item.get("entityId")
        for item in snapshot.get("items") or []
        for member in item.get("stackItems") or []
    }


def _write_target_flags(
    chefs: list[dict],
    stations: list[dict],
    placed: dict[int, dict],
    held: dict[int, dict],
    loose: list[dict],
    stack: dict,
    station_nums: np.ndarray,
    loose_nums: np.ndarray,
    ctx: _Context,
) -> None:
    """把每位厨师的 J、K 目标反向标记到对应的工作台行或散放物品行（7.3 节）。"""
    # entityId -> (j_flags_view, k_flags_view)
    rows: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
    for i, s in enumerate(stations):
        rows[s["entityId"]] = (station_nums[i, _ST_J_FLAGS], station_nums[i, _ST_K_FLAGS])
    for sid, item in placed.items():
        if sid in rows and item.get("entityId") is not None:
            rows.setdefault(item["entityId"], rows[sid])
    for i, item in enumerate(loose):
        if item.get("entityId") is not None:
            rows[item["entityId"]] = (loose_nums[i, _LOOSE_J_FLAGS], loose_nums[i, _LOOSE_K_FLAGS])

    in_hand = {item.get("entityId") for item in held.values()} - {None}

    for k, chef in enumerate(chefs):
        for key, slot in (("jTarget", 0), ("kTarget", 1)):
            target = chef.get(key)
            if not target:
                continue
            eid = target.get("entityId")
            eid = stack.get(eid, eid)
            if eid in rows:
                rows[eid][slot][k] = 1.0
            elif eid not in in_hand:
                ctx.warn(f"厨师 {chef.get('player')} 的 {key} {target.get('object')}（id {eid}）不在任何一行里，不标记")


# ---------- 各部分写入 ----------


def _write_global(nums: np.ndarray, snapshot: Snapshot, ctx: _Context) -> None:
    flow = snapshot.get("flow") or {}
    score = snapshot.get("score") or {}
    orders = snapshot.get("orders") or {}
    if not flow:
        ctx.warn("快照里没有 flow，回合剩余时间按无限时处理")
    remaining = flow.get("timeRemaining")
    remaining = UNLIMITED_TIME if remaining is None else remaining
    nums[_G_TIME_REM] = T(remaining)
    nums[_G_MULT] = float(score.get("multiplier", 0))
    nums[_G_NEXT_ORD] = T(max(0.0, orders.get("timerUntilOrder", 0.0)))


def _write_order(codes_out: np.ndarray, nums_out: np.ndarray, order: dict, index: int, ctx: _Context) -> None:
    needs = [
        ctx.code_or_unknown(codes.content_code(d), f"订单 {order.get('recipe')} 的需求 {d!r}")
        for d in order.get("contents") or []
    ]
    needs = sorted(needs)[:MAX_CONTENTS]
    if needs:
        codes_out[_ORD_NEEDS][: len(needs)] = needs
    nums_out[_ORD_REM] = T(order.get("remaining", 0.0))
    nums_out[_ORD_RATIO] = float(order.get("remainingRatio", 0.0))
    nums_out[_ORD_SCORE] = float(order.get("baseScore", 0)) / 100.0
    nums_out[_ORD_SLOT_START + index] = 1.0


def _write_chef(
    codes_out: np.ndarray,
    nums_out: np.ndarray,
    chef: dict,
    held_item: dict | None,
    ctx: _Context,
) -> None:
    f = ctx.frame
    nums_out[_CHEF_POS] = f.pos(chef["pos"])
    facing = chef.get("facing") or [0.0, 0.0]
    nums_out[_CHEF_FACING] = f.direction(facing[0], facing[1])
    vel = chef.get("velocity") or [0.0, 0.0, 0.0]
    nums_out[_CHEF_VEL] = f.vec(vel[0], vel[2])
    nums_out[_CHEF_OPERATING] = 1.0 if chef.get("operating") else 0.0
    nums_out[_CHEF_AIMING] = 1.0 if chef.get("aimingThrow") else 0.0

    for rel_sl, has_idx, key in ((_CHEF_J_REL, _CHEF_HAS_J, "jTarget"), (_CHEF_K_REL, _CHEF_HAS_K, "kTarget")):
        target = chef.get(key)
        if target:
            nums_out[rel_sl] = f.vec(target["rel"][0], target["rel"][1])
            nums_out[has_idx] = 1.0

    # 上一步的 J、K、L 按键状态（来自游戏快照的 rlInput）
    rl_input = chef.get("rlInput") or {}
    nums_out[_CHEF_PREV_BTN] = (
        1.0 if rl_input.get("j") else 0.0,
        1.0 if rl_input.get("k") else 0.0,
        1.0 if rl_input.get("l") else 0.0,
    )

    if held_item is not None:
        _write_item(codes_out[_CHEF_ITEM_CODES], nums_out[_CHEF_ITEM_NUMS], held_item, codes.EMPTY, ctx)


def _write_station(
    codes_out: np.ndarray,
    nums_out: np.ndarray,
    station: dict,
    station_code: int,
    placed_item: dict | None,
    ctx: _Context,
) -> None:
    codes_out[_ST_KIND] = station_code
    nums_out[_ST_POS] = ctx.frame.pos(station["center"])
    if "width" not in station:
        ctx.warn(f"工作台 {station.get('object')} 没有占地信息，按 1 × 1 处理")
    nums_out[_ST_SIZE] = (float(station.get("width", 1)), float(station.get("length", 1)))
    nums_out[_ST_ON_FIRE] = 1.0 if station.get("onFire") else 0.0
    nums_out[_ST_FIRE_STR] = float(station.get("fireStrength") or 0.0)

    if placed_item is not None:
        _write_item(codes_out[_ST_ITEM_CODES], nums_out[_ST_ITEM_NUMS], placed_item, station_code, ctx)


def _write_item(
    codes_out: np.ndarray,
    nums_out: np.ndarray,
    item: dict,
    station_code: int,
    ctx: _Context,
) -> None:
    """把单件物品写入 8 编码 + 12 数值视图。"""
    nums_out[_ITEM_POS] = ctx.frame.pos(item["pos"])
    vel = item.get("velocity") or [0.0, 0.0, 0.0]
    nums_out[_ITEM_VEL] = ctx.frame.vec(vel[0], vel[2])
    codes_out[_ITEM_STATION] = station_code

    comps = set(item.get("components") or [])
    cooking = item.get("cooking")
    name = item.get("object")
    contents: list[int] = []

    if "ServerPlate" in comps or "ServerCleanPlateStack" in comps:
        codes_out[_ITEM_CONTAINER] = codes.PLATE
        nums_out[_ITEM_STACK] = float(item.get("stackSize", 1))
        for desc in item.get("contents") or []:
            contents.append(ctx.code_or_unknown(codes.content_code(desc), f"盘子 {name} 的内容 {desc!r}"))
    elif cooking is not None:
        cooking_type = cooking.get("cookingType")
        codes_out[_ITEM_CONTAINER] = ctx.code_or_unknown(
            codes.COOKERS.get(cooking_type or ""), f"炊具 {name}（cookingType={cooking_type}）"
        )
        state = cooking.get("state", "")
        for node in item.get("contents") or []:
            contents.append(
                ctx.code_or_unknown(
                    codes.cooker_content_code(node, state, cooking_type),
                    f"炊具 {name} 的内容 {node!r}（{state}）",
                )
            )
        cook_time = float(cooking.get("cookingTime", 0.0))
        progress = float(cooking.get("progress", 0.0)) if contents else 0.0
        nums_out[_ITEM_COOK] = T(max(0.0, cook_time - progress))
        nums_out[_ITEM_BURN] = T(max(0.0, 2.0 * cook_time - progress))
    elif "ServerDirtyPlateStack" in comps:
        nums_out[_ITEM_STACK] = float(item.get("stackSize", 1))
        nums_out[_ITEM_PROG] = float(item.get("washProgress", 0.0))
        contents = [codes.DIRTY_PLATE]
    elif "ServerFireExtinguishSpray" in comps:
        contents = [codes.EXTINGUISHER]
    elif item.get("nextPrefab"):
        node = item["nextPrefab"].get("ingredient")
        ing = codes.INGREDIENTS.get(node or "")
        contents = [ctx.code_or_unknown(ing.raw if ing else None, f"生食材 {name}（切好后的节点 {node}）")]
        nums_out[_ITEM_PROG] = float(item.get("chopProgress", 0.0))
    elif item.get("ingredient"):
        node = item["ingredient"]
        ing = codes.INGREDIENTS.get(node)
        contents = [ctx.code_or_unknown(ing.ready if ing else None, f"食材 {name}（节点 {node}）")]
    else:
        contents = [ctx.code_or_unknown(None, f"物品 {name}（组件 {sorted(comps)}）")]

    contents = sorted(contents)
    if len(contents) > MAX_CONTENTS:
        ctx.warn(f"{name} 的内容有 {len(contents)} 项，超过 {MAX_CONTENTS} 项，多出的截掉")
        contents = contents[:MAX_CONTENTS]
    if contents:
        codes_out[_ITEM_CONTENTS][: len(contents)] = contents
