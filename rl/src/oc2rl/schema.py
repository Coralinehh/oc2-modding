"""观测向量的显式 Schema 定义（单一数据源）。

encoder.py、env.py、model.py 以及 world model 都从这里读取维度、
切片下标、嵌入表归属、字段角色和输出分布类型，不再各自硬编码列号。

字段角色（role），用于 world model 区分预测目标与自回归 rollout 策略：
- "dynamic"     : 随环境动力学演化的核心状态（常规预测目标）
- "static"      : 同局内恒定的结构属性（rollout 可直接透传）
- "derived"     : 可由其他状态确定性推出的冗余辅助特征（如 item.station、J/K 目标标记）
- "prev_action" : 上一步动作状态（如 prev_J/K/L，rollout 时由 A_t 确定性覆写）
- "time"        : 经 T(t) 编码的 3 尺度剩余时间

字段分布（dist），用于 world model 自动选择预测头与损失函数：
- "categorical" : 离散编码（CrossEntropy，取值范围 [0, CODE_LIMIT)）
- "binary"      : 二值标志 0/1（BCEWithLogits）
- "continuous"  : 连续数值（MSE / SmoothL1）
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np

FieldKind = Literal["code", "num"]
CodeTable = Literal["obj", "station"]
FieldRole = Literal["dynamic", "static", "derived", "prev_action", "time"]
FieldDist = Literal["categorical", "binary", "continuous"]

CODE_LIMIT = 64  # 编码字段取值上限（不含）。编码表只追加，留足余量

MAX_ORDERS = 5
MAX_CHEFS = 4
MAX_STATIONS = 48
MAX_LOOSE = 64
MAX_CONTENTS = 6
TARGET_DIM = 2 * MAX_CHEFS  # J、K 目标标记：[厨师 0..3 的 J 目标, 厨师 0..3 的 K 目标]


@dataclass(frozen=True)
class Field:
    """一个逻辑字段：占据连续的 size 个编码列或数值列。"""

    name: str
    size: int
    kind: FieldKind
    role: FieldRole = "dynamic"
    table: CodeTable | None = None
    dist: FieldDist | None = None

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError(f"字段 {self.name!r} 的 size 必须 > 0")
        if self.kind == "code":
            if self.table is None:
                raise ValueError(f"编码字段 {self.name!r} 必须指定嵌入表 table ('obj' 或 'station')")
            if self.dist is None:
                object.__setattr__(self, "dist", "categorical")
            elif self.dist != "categorical":
                raise ValueError(f"编码字段 {self.name!r} 的 dist 必须是 'categorical'")
        else:
            if self.table is not None:
                raise ValueError(f"数值字段 {self.name!r} 不应指定 table")
            if self.dist is None:
                object.__setattr__(self, "dist", "continuous")
            elif self.dist == "categorical":
                raise ValueError(f"数值字段 {self.name!r} 的 dist 不能是 'categorical'")


class PartSchema:
    """观测的一个部分（或嵌套块如 item）的字段布局描述。"""

    def __init__(
        self,
        name: str,
        fields: Iterable[Field],
        *,
        max_rows: int = 1,
        embedded_item: PartSchema | None = None,
    ) -> None:
        self.name = name
        self.max_rows = max_rows

        own = tuple(fields)
        self.own_fields = own
        self.own_codes = sum(f.size for f in own if f.kind == "code")
        self.own_nums = sum(f.size for f in own if f.kind == "num")

        if embedded_item is not None:
            item_fields = tuple(
                Field(f"item.{f.name}", f.size, f.kind, role=f.role, table=f.table, dist=f.dist)
                for f in embedded_item.fields
            )
            all_fields = own + item_fields
        else:
            all_fields = own

        self.fields = all_fields
        self.has_item = embedded_item is not None

        self._code_slices: dict[str, slice] = {}
        self._num_slices: dict[str, slice] = {}
        self._field_by_name: dict[str, Field] = {}
        code_tables: list[CodeTable] = []

        c_pos = 0
        n_pos = 0
        for f in all_fields:
            if f.name in self._field_by_name:
                raise ValueError(f"{name} 中存在重复字段名 {f.name!r}")
            self._field_by_name[f.name] = f
            if f.kind == "code":
                self._code_slices[f.name] = slice(c_pos, c_pos + f.size)
                c_pos += f.size
                assert f.table is not None
                code_tables.extend([f.table] * f.size)
            else:
                self._num_slices[f.name] = slice(n_pos, n_pos + f.size)
                n_pos += f.size

        self.n_codes = c_pos
        self.n_nums = n_pos
        self.dim = c_pos + n_pos
        self.code_tables: tuple[CodeTable, ...] = tuple(code_tables)

        self.item_codes = slice(self.own_codes, self.n_codes) if embedded_item is not None else None
        self.item_nums = slice(self.own_nums, self.n_nums) if embedded_item is not None else None

    def field(self, name: str) -> Field:
        return self._field_by_name[name]

    def code_slice(self, name: str) -> slice:
        return self._code_slices[name]

    def num_slice(self, name: str) -> slice:
        return self._num_slices[name]

    def code_idx(self, name: str) -> int:
        s = self._code_slices[name]
        if s.stop - s.start != 1:
            raise ValueError(f"{self.name}.{name} 占 {s.stop - s.start} 列，请用 code_slice()")
        return s.start

    def num_idx(self, name: str) -> int:
        s = self._num_slices[name]
        if s.stop - s.start != 1:
            raise ValueError(f"{self.name}.{name} 占 {s.stop - s.start} 列，请用 num_slice()")
        return s.start

    def num_indices(self, *roles: FieldRole, dist: FieldDist | None = None) -> tuple[int, ...]:
        """返回匹配指定 role（不传则全选）和 dist（可选）的数值列下标。"""
        wanted = set(roles) if roles else None
        out: list[int] = []
        for f in self.fields:
            if f.kind != "num":
                continue
            if wanted is not None and f.role not in wanted:
                continue
            if dist is not None and f.dist != dist:
                continue
            s = self._num_slices[f.name]
            out.extend(range(s.start, s.stop))
        return tuple(out)

    def code_indices(self, *roles: FieldRole, table: CodeTable | None = None) -> tuple[int, ...]:
        """返回匹配指定 role（不传则全选）和 table（可选）的编码列下标。"""
        wanted = set(roles) if roles else None
        out: list[int] = []
        for f in self.fields:
            if f.kind != "code":
                continue
            if wanted is not None and f.role not in wanted:
                continue
            if table is not None and f.table != table:
                continue
            s = self._code_slices[f.name]
            out.extend(range(s.start, s.stop))
        return tuple(out)

    def num_mask(self, *roles: FieldRole, dist: FieldDist | None = None) -> np.ndarray:
        """返回长度 n_nums 的 bool 掩码，匹配的列为 True。"""
        mask = np.zeros(self.n_nums, dtype=bool)
        idx = self.num_indices(*roles, dist=dist)
        if idx:
            mask[list(idx)] = True
        return mask

    def code_mask(self, *roles: FieldRole, table: CodeTable | None = None) -> np.ndarray:
        """返回长度 n_codes 的 bool 掩码，匹配的列为 True。"""
        mask = np.zeros(self.n_codes, dtype=bool)
        idx = self.code_indices(*roles, table=table)
        if idx:
            mask[list(idx)] = True
        return mask


# ---------- 通用 Item（20 维 = 8 codes + 12 nums） ----------

ITEM_SCHEMA = PartSchema(
    "item",
    [
        # 编码列（8）：顺序与 ItemEncoder 嵌入查表一一对应
        Field("station", 1, "code", role="derived", table="station"),
        Field("container", 1, "code", role="dynamic", table="obj"),
        Field("contents", MAX_CONTENTS, "code", role="dynamic", table="obj"),
        # 数值列（12）
        Field("pos", 2, "num", role="dynamic", dist="continuous"),
        Field("vel", 2, "num", role="dynamic", dist="continuous"),
        Field("stack_size", 1, "num", role="dynamic", dist="continuous"),
        Field("time_to_cook", 3, "num", role="time", dist="continuous"),
        Field("time_to_burn", 3, "num", role="time", dist="continuous"),
        Field("progress", 1, "num", role="dynamic", dist="continuous"),
    ],
)

# ---------- 五大观测部分 ----------

GLOBAL_SCHEMA = PartSchema(
    "global",
    [
        Field("time_remaining", 3, "num", role="time", dist="continuous"),
        Field("multiplier", 1, "num", role="dynamic", dist="continuous"),
        Field("time_until_order", 3, "num", role="time", dist="continuous"),
    ],
    max_rows=1,
)

ORDER_SCHEMA = PartSchema(
    "order",
    [
        Field("needs", MAX_CONTENTS, "code", role="dynamic", table="obj"),
        Field("remaining", 3, "num", role="time", dist="continuous"),
        Field("remaining_ratio", 1, "num", role="dynamic", dist="continuous"),
        Field("base_score", 1, "num", role="dynamic", dist="continuous"),
        Field("slot_onehot", MAX_ORDERS, "num", role="static", dist="binary"),
    ],
    max_rows=MAX_ORDERS,
)

CHEF_SCHEMA = PartSchema(
    "chef",
    [
        Field("pos", 2, "num", role="dynamic", dist="continuous"),
        Field("facing", 2, "num", role="dynamic", dist="continuous"),
        Field("vel", 2, "num", role="dynamic", dist="continuous"),
        Field("operating", 1, "num", role="dynamic", dist="binary"),
        Field("aiming_throw", 1, "num", role="dynamic", dist="binary"),
        Field("j_target_rel", 2, "num", role="derived", dist="continuous"),
        Field("has_j_target", 1, "num", role="derived", dist="binary"),
        Field("k_target_rel", 2, "num", role="derived", dist="continuous"),
        Field("has_k_target", 1, "num", role="derived", dist="binary"),
        Field("prev_buttons", 3, "num", role="prev_action", dist="binary"),  # 上一步的 J、K、L（chef.rlInput）
    ],
    max_rows=MAX_CHEFS,
    embedded_item=ITEM_SCHEMA,
)

STATION_SCHEMA = PartSchema(
    "station",
    [
        Field("kind", 1, "code", role="static", table="station"),
        Field("pos", 2, "num", role="dynamic", dist="continuous"),
        Field("size", 2, "num", role="static", dist="continuous"),
        Field("on_fire", 1, "num", role="dynamic", dist="binary"),
        Field("fire_strength", 1, "num", role="dynamic", dist="continuous"),
        Field("j_target_flags", MAX_CHEFS, "num", role="derived", dist="binary"),
        Field("k_target_flags", MAX_CHEFS, "num", role="derived", dist="binary"),
    ],
    max_rows=MAX_STATIONS,
    embedded_item=ITEM_SCHEMA,
)

LOOSE_SCHEMA = PartSchema(
    "loose",
    [
        Field("j_target_flags", MAX_CHEFS, "num", role="derived", dist="binary"),
        Field("k_target_flags", MAX_CHEFS, "num", role="derived", dist="binary"),
    ],
    max_rows=MAX_LOOSE,
    embedded_item=ITEM_SCHEMA,
)

# 带掩码的实体部分（按固定顺序，供 env.observation_space 和遍历复用）
ENTITY_SCHEMAS: dict[str, PartSchema] = {
    "order": ORDER_SCHEMA,
    "chef": CHEF_SCHEMA,
    "station": STATION_SCHEMA,
    "loose": LOOSE_SCHEMA,
}

# 总特征数（不含 mask）：7 + 5×16 + 4×37 + 48×35 + 64×28 = 3707
TOTAL_OBS_DIM = GLOBAL_SCHEMA.dim + sum(s.max_rows * s.dim for s in ENTITY_SCHEMAS.values())
