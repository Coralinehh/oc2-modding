"""实体 Transformer 共享主干（OC2Backbone）与策略/价值网络（OC2Net）。

同时服务 PPO 策略网络与 World Model 动态模型：
1. 两张共享嵌入表：obj_emb (64 × 32，避免 22 种物体多重集合求和线性相关冲突) 与
   station_emb (64 × 16)，编号 0 = 空（padding_idx=0，嵌入恒为 0）。
2. ItemEncoder：单层 Linear(92 → d_model) + ReLU（不再加第二层 Linear）。
3. 厨师置换等变：去掉 type_emb 与 chef_slot_emb；工作台和散放物品的 J、K 目标标记
   不进 token 特征，改为注意力分数上的对称 J/K 关系偏置。
4. Readout token：在 122 个实体 token 末尾拼第 122 行可学习 readout token（共 123 行），
   全局 token 专注时间/倍率，readout 专职给价值头、奖励头做全局汇总。
5. 4 层 Pre-LN Transformer（BiasedTransformer）：每层注意力分数叠加三种偏置：
   - 补位掩码 m[j]（-inf / 0）
   - 对称 J/K 关系偏置 b_J, b_K（每层每头各 1 个标量，初值 0）
   - 空间相对位置偏置 φ((p_j - p_i) / 10)（2 → 32 → ReLU → n_heads，仅两端有位置时生效）

token 顺序：[全局 1, 订单 5, 厨师 4, 工作台 48, 散放 64, 读出 1] = 123 个。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CHEF_SCHEMA,
    CODE_LIMIT,
    GLOBAL_SCHEMA,
    ITEM_SCHEMA,
    LOOSE_SCHEMA,
    MAX_CHEFS,
    MAX_LOOSE,
    MAX_ORDERS,
    MAX_STATIONS,
    ORDER_SCHEMA,
    STATION_SCHEMA,
)

ACTION_SIZES = (9, 2, 2, 2)  # 方向、J、K、L
N_LOGITS = sum(ACTION_SIZES)

# Token 布局常量
GLOBAL_IDX = 0
ORDER_START = 1
ORDER_END = ORDER_START + MAX_ORDERS          # 6
CHEF_START = ORDER_END                        # 6
CHEF_END = CHEF_START + MAX_CHEFS             # 10
STATION_START = CHEF_END                      # 10
STATION_END = STATION_START + MAX_STATIONS    # 58
LOOSE_START = STATION_END                     # 58
LOOSE_END = LOOSE_START + MAX_LOOSE           # 122
N_ENTITIES = LOOSE_END                        # 122
READOUT_IDX = N_ENTITIES                      # 122
N_TOKENS = N_ENTITIES + 1                     # 123

# 从 schema.py 派生的精确切片（零硬编码列号）
CHEF_OWN_NUMS = CHEF_SCHEMA.own_nums          # 17（含 prev_J/K/L）
ITEM_NUMS = ITEM_SCHEMA.n_nums                # 12（已去掉 chef_onehot）
ORDER_NUMS = ORDER_SCHEMA.n_nums              # 10

_ITEM_STATION_COL = ITEM_SCHEMA.code_idx("station")
_ITEM_CONTAINER_COL = ITEM_SCHEMA.code_idx("container")
_ITEM_CONTENTS_SLICE = ITEM_SCHEMA.code_slice("contents")

_STATION_KIND_COL = STATION_SCHEMA.code_idx("kind")
# 工作台 token 自身只取位置、占地、着火、火势 6 维；J/K 目标标记改走注意力关系偏置
_STATION_TOKEN_NUM_IDX = tuple(
    i
    for f in STATION_SCHEMA.own_fields
    if f.kind == "num" and f.name not in ("j_target_flags", "k_target_flags")
    for i in range(STATION_SCHEMA.num_slice(f.name).start, STATION_SCHEMA.num_slice(f.name).stop)
)
STATION_TOKEN_OWN_NUMS = len(_STATION_TOKEN_NUM_IDX)  # 6

_ST_J_FLAGS = STATION_SCHEMA.num_slice("j_target_flags")
_ST_K_FLAGS = STATION_SCHEMA.num_slice("k_target_flags")
_LOOSE_J_FLAGS = LOOSE_SCHEMA.num_slice("j_target_flags")
_LOOSE_K_FLAGS = LOOSE_SCHEMA.num_slice("k_target_flags")

_CHEF_POS = CHEF_SCHEMA.num_slice("pos")
_ST_POS = STATION_SCHEMA.num_slice("pos")
_LOOSE_POS = LOOSE_SCHEMA.num_slice("item.pos")


def mlp(sizes: Sequence[int]) -> nn.Sequential:
    """Linear-ReLU-…-Linear（最后一层不加激活）。"""
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ItemEncoder(nn.Module):
    """item 的 8 个编码 + 12 个数值 → 单层 Linear + ReLU → d_model。

    输出直接进厨师、工作台、散放物品 MLP 的第一层 Linear，因此此处只用一层 Linear + ReLU。
    """

    def __init__(self, obj_emb: nn.Embedding, station_emb: nn.Embedding, d_model: int):
        super().__init__()
        self.obj_emb, self.station_emb = obj_emb, station_emb
        in_dim = station_emb.embedding_dim + 2 * obj_emb.embedding_dim + ITEM_NUMS
        self.linear = nn.Linear(in_dim, d_model)

    def forward(self, codes: Tensor, nums: Tensor) -> Tensor:
        x = torch.cat([
            self.station_emb(codes[..., _ITEM_STATION_COL]),
            self.obj_emb(codes[..., _ITEM_CONTAINER_COL]),
            self.obj_emb(codes[..., _ITEM_CONTENTS_SLICE]).sum(-2),
            nums,
        ], dim=-1)
        return F.relu(self.linear(x))


def build_relations(obs: Mapping[str, Tensor]) -> Tensor:
    """从观测的 J、K 目标标记构造对称关系矩阵 [B, 2, 123, 123]。

    通道 0 = J 目标关系，通道 1 = K 目标关系；(厨师行, 目标行) 与 (目标行, 厨师行) 双向填 1。
    """
    chef_mask = obs["chef_mask"]        # [B, 4]
    station_mask = obs["station_mask"]  # [B, 48]
    loose_mask = obs["loose_mask"]      # [B, 64]
    b = chef_mask.shape[0]
    rel = chef_mask.new_zeros((b, 2, N_TOKENS, N_TOKENS))

    sn, ln = obs["station_nums"], obs["loose_nums"]
    st_valid = station_mask.unsqueeze(-1) * chef_mask.unsqueeze(1)  # [B, 48, 4]
    lo_valid = loose_mask.unsqueeze(-1) * chef_mask.unsqueeze(1)    # [B, 64, 4]

    st_j = sn[..., _ST_J_FLAGS] * st_valid
    st_k = sn[..., _ST_K_FLAGS] * st_valid
    lo_j = ln[..., _LOOSE_J_FLAGS] * lo_valid
    lo_k = ln[..., _LOOSE_K_FLAGS] * lo_valid

    rel[:, 0, STATION_START:STATION_END, CHEF_START:CHEF_END] = st_j
    rel[:, 0, CHEF_START:CHEF_END, STATION_START:STATION_END] = st_j.transpose(-1, -2)
    rel[:, 1, STATION_START:STATION_END, CHEF_START:CHEF_END] = st_k
    rel[:, 1, CHEF_START:CHEF_END, STATION_START:STATION_END] = st_k.transpose(-1, -2)

    rel[:, 0, LOOSE_START:LOOSE_END, CHEF_START:CHEF_END] = lo_j
    rel[:, 0, CHEF_START:CHEF_END, LOOSE_START:LOOSE_END] = lo_j.transpose(-1, -2)
    rel[:, 1, LOOSE_START:LOOSE_END, CHEF_START:CHEF_END] = lo_k
    rel[:, 1, CHEF_START:CHEF_END, LOOSE_START:LOOSE_END] = lo_k.transpose(-1, -2)
    return rel


def build_positions(obs: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
    """提取各 token 的 2D 坐标（格）[B, 123, 2] 与是否有位置掩码 [B, 123]（bool）。

    只有有效的厨师、工作台、散放物品有位置；全局、订单、读出 token 及补位行无位置。
    """
    cn = obs["chef_nums"]
    b = cn.shape[0]
    pos = cn.new_zeros((b, N_TOKENS, 2))
    has = torch.zeros((b, N_TOKENS), dtype=torch.bool, device=cn.device)

    pos[:, CHEF_START:CHEF_END] = cn[..., _CHEF_POS]
    pos[:, STATION_START:STATION_END] = obs["station_nums"][..., _ST_POS]
    pos[:, LOOSE_START:LOOSE_END] = obs["loose_nums"][..., _LOOSE_POS]

    has[:, CHEF_START:CHEF_END] = obs["chef_mask"] > 0.5
    has[:, STATION_START:STATION_END] = obs["station_mask"] > 0.5
    has[:, LOOSE_START:LOOSE_END] = obs["loose_mask"] > 0.5

    # 清零无效行坐标，避免补位行随机噪声干扰相对位移计算
    pos = pos * has.unsqueeze(-1).to(pos.dtype)
    return pos, has


class BiasedTransformerLayer(nn.Module):
    """单层 Pre-LN Transformer，直接使用 F.scaled_dot_product_attention 接收 4D 偏置 [B, H, L, L]。

    相比 nn.TransformerEncoderLayer，避免 PyTorch 在 eval() + no_grad() 下触发
    C++ fast path 对 3D 浮点 src_mask 的静默错误，且在 CPU / CUDA 下更高效。
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor, attn_bias: Tensor) -> Tensor:
        """x: [B, L, d], attn_bias: [B, H, L, L]（含补位 -inf、J/K 偏置、空间偏置）。"""
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn = attn.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.out_proj(attn)
        x = x + self.linear2(F.relu(self.linear1(self.norm2(x))))
        return x


class BiasedTransformer(nn.Module):
    """带补位掩码 + J/K 关系偏置 + 空间相对位置偏置的 Pre-LN Transformer 堆叠。

    可同时被 OC2Backbone（4 层）和 World Model 动态模型（如 2 层）复用。
    """

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 256,
        spatial_hidden: int = 32,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.layers = nn.ModuleList([BiasedTransformerLayer(d_model, n_heads, d_ff) for _ in range(n_layers)])
        # 每层、2 种关系 (J/K)、每头各一个可学习标量偏置，初值为 0
        self.rel_bias = nn.Parameter(torch.zeros(n_layers, 2, n_heads))
        # 每层独立的小 MLP：Δp/10 (2) → spatial_hidden (32) → ReLU → n_heads
        self.spatial = nn.ModuleList([mlp([2, spatial_hidden, n_heads]) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: Tensor,
        pad: Tensor,
        rel: Tensor,
        delta: Tensor,
        both: Tensor,
    ) -> Tensor:
        """x: [B, L, d], pad: [B, L] bool, rel: [B, 2, L, L], delta: [B, L, L, 2], both: [B, L, L] bool。"""
        both_f = both.unsqueeze(-1).to(x.dtype)
        for l, layer in enumerate(self.layers):
            bias = torch.einsum("brij,rh->bhij", rel, self.rel_bias[l])
            bias = bias + (self.spatial[l](delta) * both_f).permute(0, 3, 1, 2)
            bias = bias.masked_fill(pad[:, None, None, :], float("-inf"))
            x = layer(x, bias)
        return self.final_norm(x)


@dataclass
class BackboneOutput:
    """OC2Backbone 的输出，同时服务策略/价值头与 World Model 动态模型。"""

    h: Tensor           # [B, 123, d] 全部 token 经过 final_norm 的隐状态
    h_entities: Tensor  # [B, 122, d] 122 个实体 token（→ world model 动态模型）
    h_chefs: Tensor     # [B, 4, d]   4 位厨师 token（→ 策略头）
    h_readout: Tensor   # [B, d]      第 122 行读出 token（→ 价值头、奖励头）
    pad: Tensor         # [B, 123] bool（True = 补位）
    rel: Tensor         # [B, 2, 123, 123] 对称 J/K 关系矩阵
    delta: Tensor       # [B, 123, 123, 2] 相对位移 (p_j - p_i) / 10
    both: Tensor        # [B, 123, 123] bool（两端都有位置）


class OC2Backbone(nn.Module):
    """共享的观测编码与 4 层实体 Transformer 主干（策略网络与 World Model 共用）。"""

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 256,
        obj_emb_dim: int = 32,
        station_emb_dim: int = 16,
        spatial_hidden: int = 32,
    ):
        super().__init__()
        self.d_model = d_model

        # 两张共享嵌入表，编号 0 = 空（padding_idx=0，嵌入恒为 0）
        self.obj_emb = nn.Embedding(CODE_LIMIT, obj_emb_dim, padding_idx=0)
        self.station_emb = nn.Embedding(CODE_LIMIT, station_emb_dim, padding_idx=0)
        self.item = ItemEncoder(self.obj_emb, self.station_emb, d_model)

        # 五类实体各自投影到 d_model（不加 type_emb，不加 chef_slot_emb）
        self.global_proj = mlp([GLOBAL_SCHEMA.n_nums, d_model, d_model])
        self.order_proj = mlp([obj_emb_dim + ORDER_NUMS, d_model, d_model])
        self.chef_proj = mlp([CHEF_OWN_NUMS + d_model, d_model, d_model])
        self.station_proj = mlp([station_emb_dim + STATION_TOKEN_OWN_NUMS + d_model, d_model, d_model])
        self.loose_proj = mlp([d_model, d_model, d_model])

        # 第 122 行：可学习读出 token
        self.readout = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.transformer = BiasedTransformer(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            spatial_hidden=spatial_hidden,
        )

    def tokens(self, obs: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """观测 → 123 个 token [B, 123, d]（含末尾读出 token）和补位掩码 [B, 123]（True = 补位）。"""
        g = self.global_proj(obs["global_nums"]).unsqueeze(1)

        oc = obs["order_codes"]
        orders = self.order_proj(torch.cat([self.obj_emb(oc).sum(-2), obs["order_nums"]], dim=-1))

        cc, cn = obs["chef_codes"], obs["chef_nums"]
        held = self.item(cc[..., CHEF_SCHEMA.item_codes], cn[..., CHEF_SCHEMA.item_nums])
        chefs = self.chef_proj(torch.cat([cn[..., :CHEF_OWN_NUMS], held], dim=-1))

        sc, sn = obs["station_codes"], obs["station_nums"]
        on_top = self.item(sc[..., STATION_SCHEMA.item_codes], sn[..., STATION_SCHEMA.item_nums])
        st_own = sn[..., _STATION_TOKEN_NUM_IDX]
        stations = self.station_proj(torch.cat([self.station_emb(sc[..., _STATION_KIND_COL]), st_own, on_top], dim=-1))

        ln = obs["loose_nums"]
        on_floor = self.item(obs["loose_codes"][..., LOOSE_SCHEMA.item_codes], ln[..., LOOSE_SCHEMA.item_nums])
        loose = self.loose_proj(on_floor)

        b = g.shape[0]
        readout = self.readout.expand(b, 1, -1)
        x = torch.cat([g, orders, chefs, stations, loose, readout], dim=1)

        ones = torch.ones_like(obs["order_mask"][:, :1])
        valid = torch.cat([
            ones, obs["order_mask"], obs["chef_mask"], obs["station_mask"], obs["loose_mask"], ones,
        ], dim=1)
        return x, valid < 0.5

    def forward(self, obs: Mapping[str, Tensor]) -> BackboneOutput:
        x, pad = self.tokens(obs)
        rel = build_relations(obs)
        pos, has = build_positions(obs)
        delta = (pos[:, None] - pos[:, :, None]) / 10.0  # [B, 123, 123, 2]: p_j - p_i
        both = has[:, :, None] & has[:, None, :]

        h = self.transformer(x, pad, rel, delta, both)
        return BackboneOutput(
            h=h,
            h_entities=h[:, :N_ENTITIES],
            h_chefs=h[:, CHEF_START:CHEF_END],
            h_readout=h[:, READOUT_IDX],
            pad=pad,
            rel=rel,
            delta=delta,
            both=both,
        )


class OC2Net(nn.Module):
    """PPO 策略与价值网络：基于共享 OC2Backbone，挂接共享策略头与读出价值头。"""

    def __init__(
        self,
        n_chefs: int = 2,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 256,
        obj_emb_dim: int = 32,
        station_emb_dim: int = 16,
        spatial_hidden: int = 32,
        backbone: OC2Backbone | None = None,
    ):
        super().__init__()
        if not 1 <= n_chefs <= MAX_CHEFS:
            raise ValueError(f"n_chefs must be 1..{MAX_CHEFS}")
        self.n_chefs = n_chefs
        self.backbone = backbone if backbone is not None else OC2Backbone(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            obj_emb_dim=obj_emb_dim,
            station_emb_dim=station_emb_dim,
            spatial_hidden=spatial_hidden,
        )
        d = self.backbone.d_model
        # 每位厨师共享策略头（拼上读出 token，保持厨师置换等变）
        self.policy_head = mlp([2 * d, d, N_LOGITS])
        self.value_head = mlp([d, d, 1])

    def tokens(self, obs: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        return self.backbone.tokens(obs)

    def forward(self, obs: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """返回动作 logits [B, n_chefs, 15] 和价值 [B]。"""
        out = self.backbone(obs)
        h_chefs = out.h_chefs[:, :self.n_chefs]
        h_readout = out.h_readout
        logits = self.policy_head(torch.cat([h_chefs, h_readout.unsqueeze(1).expand_as(h_chefs)], dim=-1))
        value = self.value_head(h_readout).squeeze(-1)
        return logits, value

    # ---------- 动作 ----------

    def act(self, obs: Mapping[str, Tensor], action: Tensor | None = None, deterministic: bool = False):
        """采样（或评估给定的）动作。

        action 的形状和 env.action_space 一致：[B, n_chefs × 4]。
        返回 (action, log_prob [B], entropy [B], value [B])；不在场的厨师（掩码为 0）
        不计入 log_prob 和 entropy（文档 8.4 节）。
        """
        logits, value = self(obs)
        heads = torch.split(logits, ACTION_SIZES, dim=-1)  # 4 × [B, n_chefs, k]
        dists = [torch.distributions.Categorical(logits=h) for h in heads]

        if action is None:
            parts = [d.probs.argmax(-1) if deterministic else d.sample() for d in dists]
            acts = torch.stack(parts, dim=-1)  # [B, n_chefs, 4]
        else:
            acts = action.view(action.shape[0], self.n_chefs, len(ACTION_SIZES))

        present = obs["chef_mask"][:, :self.n_chefs]
        log_prob = sum(d.log_prob(acts[..., i]) for i, d in enumerate(dists))
        entropy = sum(d.entropy() for d in dists)
        log_prob = (log_prob * present).sum(-1)
        entropy = (entropy * present).sum(-1)
        return acts.reshape(acts.shape[0], -1), log_prob, entropy, value


def to_tensors(obs: Mapping[str, np.ndarray] | Sequence[Mapping[str, np.ndarray]],
               device: torch.device | str = "cpu") -> dict[str, Tensor]:
    """把一个观测（env 返回的 dict）或一批观测转成带批次维的张量。"""
    if isinstance(obs, Mapping):
        obs = [obs]
    return stacked_to_tensors({key: np.stack([o[key] for o in obs]) for key in obs[0]}, device)


def stacked_to_tensors(obs: Mapping[str, np.ndarray], device: torch.device | str = "cpu") -> dict[str, Tensor]:
    """已经带批次维的观测（例如向量环境返回的 dict，每项 [N, ...]）→ 张量。"""
    out: dict[str, Tensor] = {}
    for key, arr in obs.items():
        t = torch.as_tensor(np.asarray(arr))
        t = t.long().clamp_(0, CODE_LIMIT - 1) if key.endswith("_codes") else t.float()
        out[key] = t.to(device)
    return out
