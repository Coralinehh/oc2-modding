"""单步 World Model：共享主干 OC2Backbone + 动态模型 OC2Dynamics + Schema 驱动解码头 OC2Decoder。

架构：
1. 共享编码主干 OC2Backbone(obs_t) → BackboneOutput (h [B,123,d], pad, rel, delta, both)
2. 动态模型 OC2Dynamics(out, actions_onehot)：
   - 动作经厨师共享的 action_proj (12 → d → d) 以加性融合注入有效厨师 token
   - 复用 BiasedTransformer（默认 2 层），直接复喂 (pad, rel, delta, both)
   - 跨步大残差：h_next = h + Δh
3. 解码头 OC2Decoder(h_next, obs_t)：
   - 所有连续/二值/离散预测列均由 schema.py 自动派生，零硬编码列号
   - J/K 目标标记由厨师与目标的双线性边预测头输出，全程保持厨师与实体置换等变性
   - 厨师新丢/扔出的散放物品由厨师共享的 spawn_head 预测，无需空槽位或匹配算法
   - 静态字段直接透传，chef.prev_buttons 在推理时由 A_t 确定性覆写
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .env import ONEHOT_ACTION_DIM
from .model import (
    CHEF_END,
    CHEF_START,
    GLOBAL_IDX,
    LOOSE_END,
    LOOSE_START,
    ORDER_END,
    ORDER_START,
    READOUT_IDX,
    STATION_END,
    STATION_START,
    BackboneOutput,
    BiasedTransformer,
    OC2Backbone,
    mlp,
)
from .schema import (
    CHEF_SCHEMA,
    CODE_LIMIT,
    GLOBAL_SCHEMA,
    ITEM_SCHEMA,
    LOOSE_SCHEMA,
    MAX_CHEFS,
    MAX_LOOSE,
    MAX_ORDERS,
    ORDER_SCHEMA,
    STATION_SCHEMA,
)

# ---------- 从 schema.py 派生的预测列索引（零魔法数字） ----------

_GLOBAL_CONT_IDX = GLOBAL_SCHEMA.num_indices(dist="continuous")

_ORDER_CONT_IDX = ORDER_SCHEMA.num_indices("dynamic", "time", dist="continuous")
_ORDER_CODE_IDX = ORDER_SCHEMA.code_indices("dynamic")
_ORDER_SLOT_SLICE = ORDER_SCHEMA.num_slice("slot_onehot")

_CHEF_CONT_IDX = CHEF_SCHEMA.num_indices("dynamic", "derived", "time", dist="continuous")
_CHEF_BIN_IDX = CHEF_SCHEMA.num_indices("dynamic", "derived", dist="binary")
_CHEF_CODE_IDX = CHEF_SCHEMA.code_indices("dynamic")
_CHEF_PREV_BTN_SLICE = CHEF_SCHEMA.num_slice("prev_buttons")
_CHEF_ITEM_STATION_COL = CHEF_SCHEMA.code_idx("item.station")

_ST_CONT_IDX = STATION_SCHEMA.num_indices("dynamic", "time", dist="continuous")
_ST_BIN_IDX = STATION_SCHEMA.num_indices("dynamic", dist="binary")
_ST_CODE_IDX = STATION_SCHEMA.code_indices("dynamic")
_ST_KIND_COL = STATION_SCHEMA.code_idx("kind")
_ST_ITEM_STATION_COL = STATION_SCHEMA.code_idx("item.station")
_ST_J_SLICE = STATION_SCHEMA.num_slice("j_target_flags")
_ST_K_SLICE = STATION_SCHEMA.num_slice("k_target_flags")

_LOOSE_CONT_IDX = LOOSE_SCHEMA.num_indices("dynamic", "time", dist="continuous")
_LOOSE_CODE_IDX = LOOSE_SCHEMA.code_indices("dynamic")
_LOOSE_ITEM_STATION_COL = LOOSE_SCHEMA.code_idx("item.station")
_LOOSE_J_SLICE = LOOSE_SCHEMA.num_slice("j_target_flags")
_LOOSE_K_SLICE = LOOSE_SCHEMA.num_slice("k_target_flags")

_ITEM_CONT_COUNT = len(_LOOSE_CONT_IDX)  # 12
_ITEM_CODE_COUNT = len(_LOOSE_CODE_IDX)  # 7（container + contents[6]）

# 推理 clamp 用的 [0, 1] 有界列索引
_GLOBAL_CLAMP01 = GLOBAL_SCHEMA.num_indices("time")
_ORDER_CLAMP01 = ORDER_SCHEMA.num_indices("time") + (ORDER_SCHEMA.num_idx("remaining_ratio"),)
_CHEF_CLAMP01 = CHEF_SCHEMA.num_indices("time") + (CHEF_SCHEMA.num_idx("item.progress"),)
_ST_CLAMP01 = STATION_SCHEMA.num_indices("time") + (
    STATION_SCHEMA.num_idx("fire_strength"),
    STATION_SCHEMA.num_idx("item.progress"),
)
_LOOSE_CLAMP01 = LOOSE_SCHEMA.num_indices("time") + (LOOSE_SCHEMA.num_idx("item.progress"),)


def _pad_actions(actions_onehot: Tensor, chef_mask: Tensor) -> Tensor:
    """把 [B, n_chefs, 12] 补零到 [B, MAX_CHEFS, 12]，并屏蔽不在场的厨师。"""
    b, n, dim = actions_onehot.shape
    if dim != ONEHOT_ACTION_DIM:
        raise ValueError(f"actions_onehot 最后一维应为 {ONEHOT_ACTION_DIM}，实际 {dim}")
    if n < MAX_CHEFS:
        pad = actions_onehot.new_zeros((b, MAX_CHEFS - n, dim))
        actions_onehot = torch.cat([actions_onehot, pad], dim=1)
    elif n > MAX_CHEFS:
        actions_onehot = actions_onehot[:, :MAX_CHEFS]
    return actions_onehot * chef_mask.unsqueeze(-1)


class OC2Dynamics(nn.Module):
    """潜空间单步动态模型：(BackboneOutput, actions_onehot) → h_next [B, 123, d]。"""

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        spatial_hidden: int = 32,
    ):
        super().__init__()
        self.action_proj = mlp([ONEHOT_ACTION_DIM, d_model, d_model])
        self.transformer = BiasedTransformer(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            spatial_hidden=spatial_hidden,
        )

    def forward(self, out: BackboneOutput, actions_onehot: Tensor, chef_mask: Tensor) -> Tensor:
        a_pad = _pad_actions(actions_onehot, chef_mask)              # [B, 4, 12]
        a_emb = self.action_proj(a_pad) * chef_mask.unsqueeze(-1)    # [B, 4, d]

        h_in = out.h.clone()
        h_in[:, CHEF_START:CHEF_END] = h_in[:, CHEF_START:CHEF_END] + a_emb

        delta_h = self.transformer(h_in, out.pad, out.rel, out.delta, out.both)
        return out.h + delta_h


class EdgeHead(nn.Module):
    """双线性 J/K 目标边预测头：(h_chefs [B,4,d], h_targets [B,T,d]) → J/K logits [B,T,4]。"""

    def __init__(self, d_model: int, edge_dim: int = 32):
        super().__init__()
        self.scale = edge_dim ** -0.5
        self.q_j = nn.Linear(d_model, edge_dim)
        self.k_j = nn.Linear(d_model, edge_dim)
        self.bias_j = nn.Parameter(torch.tensor(-3.0))  # J/K 目标稀疏，负偏置加速初期收敛
        self.q_k = nn.Linear(d_model, edge_dim)
        self.k_k = nn.Linear(d_model, edge_dim)
        self.bias_k = nn.Parameter(torch.tensor(-3.0))

    def forward(self, h_chefs: Tensor, h_targets: Tensor) -> tuple[Tensor, Tensor]:
        j_logits = torch.einsum("bke,bte->btk", self.q_j(h_chefs), self.k_j(h_targets)) * self.scale + self.bias_j
        k_logits = torch.einsum("bke,bte->btk", self.q_k(h_chefs), self.k_k(h_targets)) * self.scale + self.bias_k
        return j_logits, k_logits


@dataclass
class WorldModelPred:
    """单步前向预测结果（原始 logits 与残差后的连续预测值）。"""

    global_cont: Tensor         # [B, 7]
    order_mask_logit: Tensor    # [B, 5]
    order_cont: Tensor          # [B, 5, 5]
    order_code_logits: Tensor   # [B, 5, 6, 64]
    chef_cont: Tensor           # [B, 4, 22]
    chef_bin_logits: Tensor     # [B, 4, 4]
    chef_code_logits: Tensor    # [B, 4, 7, 64]
    spawn_logit: Tensor         # [B, 4]
    spawn_cont: Tensor          # [B, 4, 12]
    spawn_code_logits: Tensor   # [B, 4, 7, 64]
    station_cont: Tensor        # [B, 48, 15]
    station_bin_logits: Tensor  # [B, 48, 1]
    station_code_logits: Tensor # [B, 48, 7, 64]
    loose_stay_logit: Tensor    # [B, 64]
    loose_cont: Tensor          # [B, 64, 12]
    loose_code_logits: Tensor   # [B, 64, 7, 64]
    st_j_logits: Tensor         # [B, 48, 4]
    st_k_logits: Tensor         # [B, 48, 4]
    lo_j_logits: Tensor         # [B, 64, 4]
    lo_k_logits: Tensor         # [B, 64, 4]
    reward: Tensor              # [B]
    done_logit: Tensor          # [B]


class OC2Decoder(nn.Module):
    """由 schema.py 驱动的多实体解码头：h_next [B, 123, d] → WorldModelPred。"""

    def __init__(self, d_model: int = 128, edge_dim: int = 32):
        super().__init__()
        self.global_cont = mlp([d_model, d_model, len(_GLOBAL_CONT_IDX)])

        self.order_mask = mlp([d_model, d_model // 2, 1])
        self.order_cont = mlp([d_model, d_model, len(_ORDER_CONT_IDX)])
        self.order_codes = mlp([d_model, d_model, len(_ORDER_CODE_IDX) * CODE_LIMIT])

        self.chef_cont = mlp([d_model, d_model, len(_CHEF_CONT_IDX)])
        self.chef_bin = mlp([d_model, d_model // 2, len(_CHEF_BIN_IDX)])
        self.chef_codes = mlp([d_model, d_model, len(_CHEF_CODE_IDX) * CODE_LIMIT])

        # 厨师本步丢/扔出新散放物品的共享头
        self.spawn_flag = mlp([d_model, d_model // 2, 1])
        self.spawn_cont = mlp([d_model, d_model, _ITEM_CONT_COUNT])
        self.spawn_codes = mlp([d_model, d_model, _ITEM_CODE_COUNT * CODE_LIMIT])

        self.station_cont = mlp([d_model, d_model, len(_ST_CONT_IDX)])
        self.station_bin = mlp([d_model, d_model // 2, len(_ST_BIN_IDX)])
        self.station_codes = mlp([d_model, d_model, len(_ST_CODE_IDX) * CODE_LIMIT])

        self.loose_stay = mlp([d_model, d_model // 2, 1])
        self.loose_cont = mlp([d_model, d_model, _ITEM_CONT_COUNT])
        self.loose_codes = mlp([d_model, d_model, _ITEM_CODE_COUNT * CODE_LIMIT])

        self.edge_head = EdgeHead(d_model, edge_dim=edge_dim)
        self.reward_head = mlp([d_model, d_model, 1])
        self.done_head = mlp([d_model, d_model // 2, 1])

    def forward(self, h_next: Tensor, obs: Mapping[str, Tensor]) -> WorldModelPred:
        b = h_next.shape[0]
        h_g = h_next[:, GLOBAL_IDX]
        h_o = h_next[:, ORDER_START:ORDER_END]
        h_c = h_next[:, CHEF_START:CHEF_END]
        h_s = h_next[:, STATION_START:STATION_END]
        h_l = h_next[:, LOOSE_START:LOOSE_END]
        h_r = h_next[:, READOUT_IDX]

        global_cont = obs["global_nums"][..., _GLOBAL_CONT_IDX] + self.global_cont(h_g)

        order_mask_logit = self.order_mask(h_o).squeeze(-1)
        order_cont = obs["order_nums"][..., _ORDER_CONT_IDX] + self.order_cont(h_o)
        order_code_logits = self.order_codes(h_o).view(b, MAX_ORDERS, len(_ORDER_CODE_IDX), CODE_LIMIT)

        chef_cont = obs["chef_nums"][..., _CHEF_CONT_IDX] + self.chef_cont(h_c)
        chef_bin_logits = self.chef_bin(h_c)
        chef_code_logits = self.chef_codes(h_c).view(b, MAX_CHEFS, len(_CHEF_CODE_IDX), CODE_LIMIT)

        spawn_logit = self.spawn_flag(h_c).squeeze(-1)
        # 新散放物品在释放瞬间从厨师手中位置出发，以当前手持 item 数值为残差基准
        spawn_cont = obs["chef_nums"][..., CHEF_SCHEMA.item_nums] + self.spawn_cont(h_c)
        spawn_code_logits = self.spawn_codes(h_c).view(b, MAX_CHEFS, _ITEM_CODE_COUNT, CODE_LIMIT)

        station_cont = obs["station_nums"][..., _ST_CONT_IDX] + self.station_cont(h_s)
        station_bin_logits = self.station_bin(h_s)
        station_code_logits = self.station_codes(h_s).view(b, STATION_SCHEMA.max_rows, len(_ST_CODE_IDX), CODE_LIMIT)

        loose_stay_logit = self.loose_stay(h_l).squeeze(-1)
        loose_cont = obs["loose_nums"][..., _LOOSE_CONT_IDX] + self.loose_cont(h_l)
        loose_code_logits = self.loose_codes(h_l).view(b, MAX_LOOSE, _ITEM_CODE_COUNT, CODE_LIMIT)

        h_targets = h_next[:, STATION_START:LOOSE_END]  # [B, 48+64, d]
        j_all, k_all = self.edge_head(h_c, h_targets)
        n_st = STATION_SCHEMA.max_rows
        st_j_logits, lo_j_logits = j_all[:, :n_st], j_all[:, n_st:]
        st_k_logits, lo_k_logits = k_all[:, :n_st], k_all[:, n_st:]

        reward = self.reward_head(h_r).squeeze(-1)
        done_logit = self.done_head(h_r).squeeze(-1)

        return WorldModelPred(
            global_cont=global_cont,
            order_mask_logit=order_mask_logit,
            order_cont=order_cont,
            order_code_logits=order_code_logits,
            chef_cont=chef_cont,
            chef_bin_logits=chef_bin_logits,
            chef_code_logits=chef_code_logits,
            spawn_logit=spawn_logit,
            spawn_cont=spawn_cont,
            spawn_code_logits=spawn_code_logits,
            station_cont=station_cont,
            station_bin_logits=station_bin_logits,
            station_code_logits=station_code_logits,
            loose_stay_logit=loose_stay_logit,
            loose_cont=loose_cont,
            loose_code_logits=loose_code_logits,
            st_j_logits=st_j_logits,
            st_k_logits=st_k_logits,
            lo_j_logits=lo_j_logits,
            lo_k_logits=lo_k_logits,
            reward=reward,
            done_logit=done_logit,
        )


@dataclass(frozen=True)
class LossConfig:
    """World Model 损失权重配置。"""

    beta: float = 0.1               # SmoothL1 beta
    change_weight: float = 5.0      # 发生状态/物品变化的工作台或厨师行加权
    reward_nonzero_weight: float = 10.0  # 非零奖励步（交单/过期）加权
    edge_pos_weight: float = 10.0   # J/K 目标稀疏正例权重
    spawn_pos_weight: float = 10.0  # 厨师扔/丢出新散放物品稀疏正例权重
    done_pos_weight: float = 20.0   # 回合终止稀疏正例权重
    w_global: float = 1.0
    w_order: float = 1.0
    w_chef: float = 2.0
    w_station: float = 1.5
    w_loose: float = 1.0
    w_spawn: float = 1.0
    w_edges: float = 1.0
    w_reward: float = 1.0
    w_done: float = 0.5


def _masked_mean(loss: Tensor, weight: Tensor) -> Tensor:
    denom = weight.sum().clamp_min(1.0)
    return (loss * weight).sum() / denom


def _ce_loss(logits: Tensor, target: Tensor, weight: Tensor) -> Tensor:
    """logits: [..., K, C], target: [..., K] int64, weight: [...] float → 加权均值 CE。"""
    c = logits.shape[-1]
    per_slot = F.cross_entropy(logits.reshape(-1, c), target.reshape(-1), reduction="none")
    per_row = per_slot.view(target.shape).mean(dim=-1)
    return _masked_mean(per_row, weight)


class OC2WorldModel(nn.Module):
    """完整的单步 World Model：OC2Backbone + OC2Dynamics + OC2Decoder。"""

    def __init__(
        self,
        d_model: int = 128,
        backbone_layers: int = 4,
        dyn_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        obj_emb_dim: int = 32,
        station_emb_dim: int = 16,
        spatial_hidden: int = 32,
        edge_dim: int = 32,
        backbone: OC2Backbone | None = None,
    ):
        super().__init__()
        self.backbone = backbone if backbone is not None else OC2Backbone(
            d_model=d_model,
            n_layers=backbone_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            obj_emb_dim=obj_emb_dim,
            station_emb_dim=station_emb_dim,
            spatial_hidden=spatial_hidden,
        )
        d = self.backbone.d_model
        self.dynamics = OC2Dynamics(
            d_model=d,
            n_layers=dyn_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            spatial_hidden=spatial_hidden,
        )
        self.decoder = OC2Decoder(d_model=d, edge_dim=edge_dim)

    def forward(self, obs: Mapping[str, Tensor], actions_onehot: Tensor) -> tuple[WorldModelPred, Tensor]:
        """返回 (pred, h_next [B, 123, d])。"""
        out = self.backbone(obs)
        h_next = self.dynamics(out, actions_onehot, obs["chef_mask"])
        pred = self.decoder(h_next, obs)
        return pred, h_next

    def loss_from_pred(
        self,
        pred: WorldModelPred,
        obs: Mapping[str, Tensor],
        targets: Mapping[str, Tensor],
        cfg: LossConfig = LossConfig(),
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """由前向输出 pred 计算总损失与各模块分项损失（便于 DDP 经由 model(...) 触发梯度同步）。"""
        device = pred.global_cont.device
        beta = cfg.beta

        # 1. Global
        l_global = F.smooth_l1_loss(pred.global_cont, targets["next_global_nums"][..., _GLOBAL_CONT_IDX], beta=beta)

        # 2. Order
        next_om = targets["next_order_mask"]
        l_om = F.binary_cross_entropy_with_logits(pred.order_mask_logit, next_om)
        l_ocont = _masked_mean(
            F.smooth_l1_loss(pred.order_cont, targets["next_order_nums"][..., _ORDER_CONT_IDX], reduction="none", beta=beta).mean(-1),
            next_om,
        )
        l_ocode = _ce_loss(pred.order_code_logits, targets["next_order_codes"][..., _ORDER_CODE_IDX], next_om)
        l_order = l_om + l_ocont + l_ocode

        # 3. Chef（对物品编码发生变化的厨师行加权）
        cm = obs["chef_mask"]
        prev_cc = obs["chef_codes"][..., _CHEF_CODE_IDX]
        next_cc = targets["next_chef_codes"][..., _CHEF_CODE_IDX]
        chef_changed = (prev_cc != next_cc).any(dim=-1).float()
        chef_w = cm * (1.0 + (cfg.change_weight - 1.0) * chef_changed)
        l_ccont = _masked_mean(
            F.smooth_l1_loss(pred.chef_cont, targets["next_chef_nums"][..., _CHEF_CONT_IDX], reduction="none", beta=beta).mean(-1),
            cm,
        )
        l_cbin = _masked_mean(
            F.binary_cross_entropy_with_logits(
                pred.chef_bin_logits, targets["next_chef_nums"][..., _CHEF_BIN_IDX], reduction="none"
            ).mean(-1),
            cm,
        )
        l_ccode = _ce_loss(pred.chef_code_logits, next_cc, chef_w)
        l_chef = l_ccont + l_cbin + l_ccode

        # 4. Station（对物品编码/火势/进度变化的工作台行加权）
        sm = obs["station_mask"]
        prev_sc = obs["station_codes"][..., _ST_CODE_IDX]
        next_sc = targets["next_station_codes"][..., _ST_CODE_IDX]
        st_changed = (
            (prev_sc != next_sc).any(dim=-1)
            | ((obs["station_nums"][..., _ST_CONT_IDX] - targets["next_station_nums"][..., _ST_CONT_IDX]).abs().max(dim=-1).values > 1e-3)
        ).float()
        st_w = sm * (1.0 + (cfg.change_weight - 1.0) * st_changed)
        l_scont = _masked_mean(
            F.smooth_l1_loss(pred.station_cont, targets["next_station_nums"][..., _ST_CONT_IDX], reduction="none", beta=beta).mean(-1),
            st_w,
        )
        l_sbin = _masked_mean(
            F.binary_cross_entropy_with_logits(
                pred.station_bin_logits, targets["next_station_nums"][..., _ST_BIN_IDX], reduction="none"
            ).mean(-1),
            sm,
        )
        l_scode = _ce_loss(pred.station_code_logits, next_sc, st_w)
        l_station = l_scont + l_sbin + l_scode

        # 5. Existing Loose（按 loose_ids 原地对齐）
        lm = obs["loose_mask"]
        stay = targets["loose_stay"]
        l_lstay = _masked_mean(
            F.binary_cross_entropy_with_logits(pred.loose_stay_logit, stay, reduction="none"),
            lm,
        )
        l_lcont = _masked_mean(
            F.smooth_l1_loss(pred.loose_cont, targets["next_loose_nums"][..., _LOOSE_CONT_IDX], reduction="none", beta=beta).mean(-1),
            stay,
        )
        l_lcode = _ce_loss(pred.loose_code_logits, targets["next_loose_codes"][..., _LOOSE_CODE_IDX], stay)
        l_loose = l_lstay + l_lcont + l_lcode

        # 6. Spawn（held → loose）
        sp_m = targets["spawn_mask"]
        sp_pos_w = torch.tensor(cfg.spawn_pos_weight, device=device)
        l_sp_flag = _masked_mean(
            F.binary_cross_entropy_with_logits(pred.spawn_logit, sp_m, pos_weight=sp_pos_w, reduction="none"),
            cm,
        )
        l_sp_cont = _masked_mean(
            F.smooth_l1_loss(pred.spawn_cont, targets["spawn_nums"][..., _LOOSE_CONT_IDX], reduction="none", beta=beta).mean(-1),
            sp_m,
        )
        l_sp_code = _ce_loss(pred.spawn_code_logits, targets["spawn_codes"][..., _LOOSE_CODE_IDX], sp_m)
        l_spawn = l_sp_flag + l_sp_cont + l_sp_code

        # 7. J/K 双线性边预测（工作台 + 留存散放物品）
        edge_pos_w = torch.tensor(cfg.edge_pos_weight, device=device)
        st_pair_m = sm.unsqueeze(-1) * cm.unsqueeze(1)
        lo_pair_m = stay.unsqueeze(-1) * cm.unsqueeze(1)
        l_st_j = _masked_mean(
            F.binary_cross_entropy_with_logits(
                pred.st_j_logits, targets["next_station_nums"][..., _ST_J_SLICE], pos_weight=edge_pos_w, reduction="none"
            ),
            st_pair_m,
        )
        l_st_k = _masked_mean(
            F.binary_cross_entropy_with_logits(
                pred.st_k_logits, targets["next_station_nums"][..., _ST_K_SLICE], pos_weight=edge_pos_w, reduction="none"
            ),
            st_pair_m,
        )
        l_lo_j = _masked_mean(
            F.binary_cross_entropy_with_logits(
                pred.lo_j_logits, targets["next_loose_nums"][..., _LOOSE_J_SLICE], pos_weight=edge_pos_w, reduction="none"
            ),
            lo_pair_m,
        )
        l_lo_k = _masked_mean(
            F.binary_cross_entropy_with_logits(
                pred.lo_k_logits, targets["next_loose_nums"][..., _LOOSE_K_SLICE], pos_weight=edge_pos_w, reduction="none"
            ),
            lo_pair_m,
        )
        l_edges = 0.5 * (l_st_j + l_st_k) + 0.5 * (l_lo_j + l_lo_k)

        # 8. Reward & Terminated
        r_true = targets["reward"]
        r_w = 1.0 + (cfg.reward_nonzero_weight - 1.0) * (r_true.abs() > 1e-4).float()
        l_reward = _masked_mean(F.smooth_l1_loss(pred.reward, r_true, reduction="none", beta=1.0), r_w)

        done_pos_w = torch.tensor(cfg.done_pos_weight, device=device)
        l_done = F.binary_cross_entropy_with_logits(pred.done_logit, targets["terminated"], pos_weight=done_pos_w)

        total = (
            cfg.w_global * l_global
            + cfg.w_order * l_order
            + cfg.w_chef * l_chef
            + cfg.w_station * l_station
            + cfg.w_loose * l_loose
            + cfg.w_spawn * l_spawn
            + cfg.w_edges * l_edges
            + cfg.w_reward * l_reward
            + cfg.w_done * l_done
        )
        parts = {
            "total": total,
            "global": l_global,
            "order": l_order,
            "chef": l_chef,
            "station": l_station,
            "loose": l_loose,
            "spawn": l_spawn,
            "edges": l_edges,
            "reward": l_reward,
            "done": l_done,
        }
        return total, parts

    def compute_loss(
        self,
        obs: Mapping[str, Tensor],
        actions_onehot: Tensor,
        targets: Mapping[str, Tensor],
        cfg: LossConfig = LossConfig(),
    ) -> tuple[Tensor, dict[str, Tensor], WorldModelPred]:
        """前向并计算总损失与各模块分项损失。

        targets 需包含：
        - next_global_nums, next_order_codes/nums/mask, next_chef_codes/nums,
          next_station_codes/nums（直接取自 O_{t+1}）
        - loose_stay [B,64], next_loose_codes [B,64,8], next_loose_nums [B,64,20]（按 loose_ids 原地对齐）
        - spawn_mask [B,4], spawn_codes [B,4,8], spawn_nums [B,4,20]（按 chef_held_ids 对齐）
        - reward [B], terminated [B]
        """
        pred, _ = self(obs, actions_onehot)
        total, parts = self.loss_from_pred(pred, obs, targets, cfg=cfg)
        return total, parts, pred

    @torch.no_grad()
    def predict_next(
        self,
        obs: Mapping[str, Tensor],
        actions_onehot: Tensor,
    ) -> tuple[dict[str, Tensor], Tensor, Tensor]:
        """单步推理：重建与 OC2Env 完全同构的 Ô_{t+1}，同时返回 (pred_reward, pred_done)。

        确定性规则：
        - 静态字段（station.kind/size、chef_mask、station_mask）直接透传
        - chef.prev_buttons 由 actions_onehot 的 J/K/L 确定性覆写
        - station.item.station 由台上是否有物品与 station.kind 确定性填回
        - 无效行整行清零；新释放的散放物品填入空闲 loose 槽位
        """
        pred, _ = self(obs, actions_onehot)
        b = pred.global_cont.shape[0]
        device = pred.global_cont.device

        # 1. Global
        g_nums = pred.global_cont.clone()
        g_nums[..., _GLOBAL_CLAMP01] = g_nums[..., _GLOBAL_CLAMP01].clamp(0.0, 1.0)
        g_nums[..., GLOBAL_SCHEMA.num_idx("multiplier")] = g_nums[..., GLOBAL_SCHEMA.num_idx("multiplier")].clamp(0.0, 4.0)

        # 2. Order
        o_mask = (torch.sigmoid(pred.order_mask_logit) > 0.5).float()
        o_codes = torch.zeros_like(obs["order_codes"])
        o_codes[..., _ORDER_CODE_IDX] = pred.order_code_logits.argmax(dim=-1)
        o_nums = torch.zeros_like(obs["order_nums"])
        o_nums[..., _ORDER_CONT_IDX] = pred.order_cont
        o_nums[..., _ORDER_CLAMP01] = o_nums[..., _ORDER_CLAMP01].clamp(0.0, 1.0)
        o_nums[..., ORDER_SCHEMA.num_idx("base_score")] = o_nums[..., ORDER_SCHEMA.num_idx("base_score")].clamp_min(0.0)
        o_nums[..., _ORDER_SLOT_SLICE] = torch.eye(MAX_ORDERS, device=device).unsqueeze(0).expand(b, -1, -1)
        o_codes = o_codes * o_mask.long().unsqueeze(-1)
        o_nums = o_nums * o_mask.unsqueeze(-1)

        # 3. Chef
        c_mask = obs["chef_mask"].clone()
        c_codes = torch.zeros_like(obs["chef_codes"])
        c_codes[..., _CHEF_CODE_IDX] = pred.chef_code_logits.argmax(dim=-1)
        c_codes[..., _CHEF_ITEM_STATION_COL] = 0
        c_nums = torch.zeros_like(obs["chef_nums"])
        c_nums[..., _CHEF_CONT_IDX] = pred.chef_cont
        c_nums[..., _CHEF_BIN_IDX] = (torch.sigmoid(pred.chef_bin_logits) > 0.5).float()
        c_nums[..., _CHEF_CLAMP01] = c_nums[..., _CHEF_CLAMP01].clamp(0.0, 1.0)
        # 确定性覆写 prev_J/K/L
        a_pad = _pad_actions(actions_onehot, c_mask)
        c_nums[..., _CHEF_PREV_BTN_SLICE] = a_pad[..., 9:12]
        c_codes = c_codes * c_mask.long().unsqueeze(-1)
        c_nums = c_nums * c_mask.unsqueeze(-1)

        # 4. Station
        s_mask = obs["station_mask"].clone()
        s_codes = obs["station_codes"].clone()
        st_item_codes = pred.station_code_logits.argmax(dim=-1)
        s_codes[..., _ST_CODE_IDX] = st_item_codes
        has_st_item = (st_item_codes != 0).any(dim=-1)
        s_codes[..., _ST_ITEM_STATION_COL] = torch.where(has_st_item, s_codes[..., _ST_KIND_COL], torch.zeros_like(s_codes[..., _ST_KIND_COL]))
        s_nums = obs["station_nums"].clone()
        s_nums[..., _ST_CONT_IDX] = pred.station_cont
        s_nums[..., _ST_BIN_IDX] = (torch.sigmoid(pred.station_bin_logits) > 0.5).float()
        s_nums[..., _ST_CLAMP01] = s_nums[..., _ST_CLAMP01].clamp(0.0, 1.0)
        st_pair_m = s_mask.unsqueeze(-1) * c_mask.unsqueeze(1)
        s_nums[..., _ST_J_SLICE] = (torch.sigmoid(pred.st_j_logits) > 0.5).float() * st_pair_m
        s_nums[..., _ST_K_SLICE] = (torch.sigmoid(pred.st_k_logits) > 0.5).float() * st_pair_m
        s_codes = s_codes * s_mask.long().unsqueeze(-1)
        s_nums = s_nums * s_mask.unsqueeze(-1)

        # 5. Loose（已有留存 + 厨师新释放）
        l_mask = ((torch.sigmoid(pred.loose_stay_logit) > 0.5) & (obs["loose_mask"] > 0.5)).float()
        l_codes = torch.zeros_like(obs["loose_codes"])
        l_codes[..., _LOOSE_CODE_IDX] = pred.loose_code_logits.argmax(dim=-1)
        l_codes[..., _LOOSE_ITEM_STATION_COL] = 0
        l_nums = torch.zeros_like(obs["loose_nums"])
        l_nums[..., _LOOSE_CONT_IDX] = pred.loose_cont
        l_nums[..., _LOOSE_CLAMP01] = l_nums[..., _LOOSE_CLAMP01].clamp(0.0, 1.0)
        lo_pair_m = l_mask.unsqueeze(-1) * c_mask.unsqueeze(1)
        l_nums[..., _LOOSE_J_SLICE] = (torch.sigmoid(pred.lo_j_logits) > 0.5).float() * lo_pair_m
        l_nums[..., _LOOSE_K_SLICE] = (torch.sigmoid(pred.lo_k_logits) > 0.5).float() * lo_pair_m
        l_codes = l_codes * l_mask.long().unsqueeze(-1)
        l_nums = l_nums * l_mask.unsqueeze(-1)

        # 写入厨师新释放的散放物品到空闲槽位
        spawned = (torch.sigmoid(pred.spawn_logit) > 0.5) & (c_mask > 0.5)
        if spawned.any():
            sp_codes_pred = pred.spawn_code_logits.argmax(dim=-1)
            sp_nums_pred = pred.spawn_cont.clone()
            for bi in range(b):
                free_slots = torch.nonzero(l_mask[bi] < 0.5, as_tuple=False).squeeze(-1)
                sp_chefs = torch.nonzero(spawned[bi], as_tuple=False).squeeze(-1)
                for idx_f, ci in enumerate(sp_chefs[: len(free_slots)]):
                    slot = int(free_slots[idx_f])
                    l_mask[bi, slot] = 1.0
                    l_codes[bi, slot, _LOOSE_CODE_IDX] = sp_codes_pred[bi, ci]
                    l_nums[bi, slot, _LOOSE_CONT_IDX] = sp_nums_pred[bi, ci]
                    l_nums[bi, slot, _LOOSE_CLAMP01] = l_nums[bi, slot, _LOOSE_CLAMP01].clamp(0.0, 1.0)

        next_obs = {
            "global_nums": g_nums,
            "order_codes": o_codes, "order_nums": o_nums, "order_mask": o_mask,
            "chef_codes": c_codes, "chef_nums": c_nums, "chef_mask": c_mask,
            "station_codes": s_codes, "station_nums": s_nums, "station_mask": s_mask,
            "loose_codes": l_codes, "loose_nums": l_nums, "loose_mask": l_mask,
        }
        pred_done = (torch.sigmoid(pred.done_logit) > 0.5).float()
        return next_obs, pred.reward, pred_done
