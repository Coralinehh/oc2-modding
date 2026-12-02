"""策略网络：实体 token + 自注意力（文档 0.5 节）。

1. 对齐：每行（订单、厨师、工作台、散放物品）和全局信息各变成一个 d_model 维 token。
   编码字段先查嵌入表（物体表、工作台表，编号 0 = 空，嵌入恒为 0）；物体 1–6 和订单需求
   1–6 是排好序的多重集合，嵌入后求和。item 部分（24 维）由一个共用的 item 编码器处理。
2. 每个 token 加上类型嵌入；厨师再加“第几位厨师”的嵌入。工作台、散放物品不加位置
   信息，所以网络对它们的行顺序无关（文档 0.3 节）。
3. Transformer 编码器，补位行用 key_padding_mask 挡掉。
4. 动作：第 k 位厨师的输出 token 拼上全局 token，经共享的动作头输出 9 + 2 + 2 + 2 个
   logits（文档 8.1 节）；价值：全局 token 经价值头输出。

token 顺序：[全局 1, 订单 5, 厨师 4, 工作台 48, 散放 64] = 122 个。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .encoder import GLOBAL_DIM, MAX_CHEFS, MAX_LOOSE, MAX_ORDERS, MAX_STATIONS, TARGET_DIM
from .env import CODE_LIMIT

ACTION_SIZES = (9, 2, 2, 2)  # 方向、J、K、L
N_LOGITS = sum(ACTION_SIZES)

# 各部分数值字段里，item 之前的自身字段数（文档 13.1 节）
CHEF_OWN_NUMS = 14
STATION_OWN_NUMS = 6 + TARGET_DIM  # 位置、占地、着火、火势 + J、K 目标标记
LOOSE_OWN_NUMS = TARGET_DIM        # J、K 目标标记
ITEM_NUMS = 16
ORDER_NUMS = 10

TYPE_GLOBAL, TYPE_ORDER, TYPE_CHEF, TYPE_STATION, TYPE_LOOSE = range(5)
N_TOKENS = 1 + MAX_ORDERS + MAX_CHEFS + MAX_STATIONS + MAX_LOOSE
CHEF_START = 1 + MAX_ORDERS


def mlp(sizes: Sequence[int]) -> nn.Sequential:
    """Linear-ReLU-…-Linear（最后一层不加激活）。"""
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ItemEncoder(nn.Module):
    """item 的 8 个编码 + 16 个数值 → d_model。厨师、工作台、散放物品共用。

    编码列：0 所在工作台（工作台表），1 容器（物体表），2–7 物体 1–6（物体表，求和）。
    """

    def __init__(self, obj_emb: nn.Embedding, station_emb: nn.Embedding, d_model: int):
        super().__init__()
        self.obj_emb, self.station_emb = obj_emb, station_emb
        e = obj_emb.embedding_dim
        self.net = mlp([3 * e + ITEM_NUMS, d_model, d_model])

    def forward(self, codes: Tensor, nums: Tensor) -> Tensor:
        x = torch.cat([
            self.station_emb(codes[..., 0]),
            self.obj_emb(codes[..., 1]),
            self.obj_emb(codes[..., 2:8]).sum(-2),
            nums,
        ], dim=-1)
        return self.net(x)


class OC2Net(nn.Module):
    def __init__(
        self,
        n_chefs: int = 2,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        emb_dim: int = 16,
    ):
        super().__init__()
        if not 1 <= n_chefs <= MAX_CHEFS:
            raise ValueError(f"n_chefs must be 1..{MAX_CHEFS}")
        self.n_chefs = n_chefs

        # 两张共用的嵌入表（文档 0.2 节），编号 0 = 空，嵌入恒为 0
        self.obj_emb = nn.Embedding(CODE_LIMIT, emb_dim, padding_idx=0)
        self.station_emb = nn.Embedding(CODE_LIMIT, emb_dim, padding_idx=0)
        self.item = ItemEncoder(self.obj_emb, self.station_emb, d_model)

        # 各类型对齐到 d_model
        self.global_proj = mlp([GLOBAL_DIM, d_model, d_model])
        self.order_proj = mlp([emb_dim + ORDER_NUMS, d_model, d_model])
        self.chef_proj = mlp([CHEF_OWN_NUMS + d_model, d_model, d_model])
        self.station_proj = mlp([emb_dim + STATION_OWN_NUMS + d_model, d_model, d_model])
        self.loose_proj = mlp([LOOSE_OWN_NUMS + d_model, d_model, d_model])

        self.type_emb = nn.Embedding(5, d_model)
        self.chef_slot_emb = nn.Embedding(MAX_CHEFS, d_model)
        types = torch.tensor(
            [TYPE_GLOBAL] + [TYPE_ORDER] * MAX_ORDERS + [TYPE_CHEF] * MAX_CHEFS
            + [TYPE_STATION] * MAX_STATIONS + [TYPE_LOOSE] * MAX_LOOSE
        )
        self.register_buffer("token_types", types, persistent=False)

        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

        self.policy_head = mlp([2 * d_model, d_model, N_LOGITS])
        self.value_head = mlp([d_model, d_model, 1])

    # ---------- 前向 ----------

    def tokens(self, obs: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """观测 → token [B, 122, d] 和补位掩码 [B, 122]（True = 补位，要挡掉）。"""
        g = self.global_proj(obs["global_nums"]).unsqueeze(1)

        oc = obs["order_codes"]
        orders = self.order_proj(torch.cat([self.obj_emb(oc).sum(-2), obs["order_nums"]], -1))

        cc, cn = obs["chef_codes"], obs["chef_nums"]
        held = self.item(cc, cn[..., CHEF_OWN_NUMS:])
        chefs = self.chef_proj(torch.cat([cn[..., :CHEF_OWN_NUMS], held], -1))
        chefs = chefs + self.chef_slot_emb.weight

        sc, sn = obs["station_codes"], obs["station_nums"]
        on_top = self.item(sc[..., 1:], sn[..., STATION_OWN_NUMS:])
        stations = self.station_proj(torch.cat([self.station_emb(sc[..., 0]), sn[..., :STATION_OWN_NUMS], on_top], -1))

        ln = obs["loose_nums"]
        on_floor = self.item(obs["loose_codes"], ln[..., LOOSE_OWN_NUMS:])
        loose = self.loose_proj(torch.cat([ln[..., :LOOSE_OWN_NUMS], on_floor], -1))

        x = torch.cat([g, orders, chefs, stations, loose], dim=1) + self.type_emb(self.token_types)
        valid = torch.cat([
            torch.ones_like(obs["order_mask"][:, :1]),
            obs["order_mask"], obs["chef_mask"], obs["station_mask"], obs["loose_mask"],
        ], dim=1)
        return x, valid < 0.5

    def forward(self, obs: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """返回动作 logits [B, n_chefs, 15] 和价值 [B]。"""
        x, pad = self.tokens(obs)
        h = self.final_norm(self.encoder(x, src_key_padding_mask=pad))
        h_global = h[:, 0]
        h_chefs = h[:, CHEF_START:CHEF_START + self.n_chefs]
        logits = self.policy_head(torch.cat([h_chefs, h_global.unsqueeze(1).expand_as(h_chefs)], -1))
        value = self.value_head(h_global).squeeze(-1)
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
