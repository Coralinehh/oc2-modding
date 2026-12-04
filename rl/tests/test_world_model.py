"""单步 World Model（OC2Dynamics / OC2Decoder / OC2WorldModel）与离线数据对齐测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from oc2rl import (
    CHEF_SCHEMA,
    CODE_LIMIT,
    GLOBAL_SCHEMA,
    LOOSE_SCHEMA,
    NO_ENTITY_ID,
    ORDER_SCHEMA,
    STATION_SCHEMA,
    EncodedEpisode,
    LossConfig,
    OC2Backbone,
    OC2Net,
    OC2WorldModel,
    WMTransitionStore,
    align_loose_and_spawn,
    encode_episode,
    split_episodes,
)
from oc2rl.env import ONEHOT_ACTION_DIM, observation_space
from oc2rl.recording import find_episodes, load_episode
from oc2rl.schema import MAX_CHEFS, MAX_LOOSE, MAX_ORDERS, MAX_STATIONS

ST_J = STATION_SCHEMA.num_slice("j_target_flags")
ST_K = STATION_SCHEMA.num_slice("k_target_flags")
LO_J = LOOSE_SCHEMA.num_slice("j_target_flags")
LO_K = LOOSE_SCHEMA.num_slice("k_target_flags")


def _random_obs(batch: int = 2, n_chefs: int = 2, n_stations: int = 8, n_loose: int = 5, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    space = observation_space()
    obs: dict[str, torch.Tensor] = {}
    for k, sub in space.spaces.items():
        if k.endswith("_codes"):
            obs[k] = torch.randint(0, CODE_LIMIT, (batch, *sub.shape), generator=g, dtype=torch.long)
        elif k.endswith("_mask"):
            obs[k] = torch.zeros((batch, *sub.shape), dtype=torch.float32)
        else:
            obs[k] = torch.randn((batch, *sub.shape), generator=g, dtype=torch.float32) * 0.5

    obs["order_mask"][:, :3] = 1.0
    obs["chef_mask"][:, :n_chefs] = 1.0
    obs["station_mask"][:, :n_stations] = 1.0
    obs["loose_mask"][:, :n_loose] = 1.0

    # 清零 J/K 标记后随机点亮有效 (目标, 厨师) 边
    obs["station_nums"][..., ST_J] = 0.0
    obs["station_nums"][..., ST_K] = 0.0
    obs["loose_nums"][..., LO_J] = 0.0
    obs["loose_nums"][..., LO_K] = 0.0
    obs["station_nums"][:, 0, ST_J.start + 0] = 1.0
    obs["station_nums"][:, 1, ST_K.start + 1] = 1.0
    obs["loose_nums"][:, 0, LO_J.start + 1] = 1.0
    obs["loose_nums"][:, 2, LO_K.start + 0] = 1.0

    for prefix in ("order", "chef", "station", "loose"):
        m = obs[f"{prefix}_mask"]
        obs[f"{prefix}_codes"] *= m.long().unsqueeze(-1)
        obs[f"{prefix}_nums"] *= m.unsqueeze(-1)

    return obs


def _random_actions_onehot(batch: int = 2, n_chefs: int = 2, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    act = torch.zeros((batch, n_chefs, ONEHOT_ACTION_DIM), dtype=torch.float32)
    dirs = torch.randint(0, 9, (batch, n_chefs), generator=g)
    act.scatter_(2, dirs.unsqueeze(-1), 1.0)
    act[..., 9:12] = torch.randint(0, 2, (batch, n_chefs, 3), generator=g).float()
    return act


def _make_targets(obs_next: dict[str, torch.Tensor], seed: int = 2) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    b = obs_next["global_nums"].shape[0]
    return {
        "next_global_nums": obs_next["global_nums"],
        "next_order_codes": obs_next["order_codes"],
        "next_order_nums": obs_next["order_nums"],
        "next_order_mask": obs_next["order_mask"],
        "next_chef_codes": obs_next["chef_codes"],
        "next_chef_nums": obs_next["chef_nums"],
        "next_station_codes": obs_next["station_codes"],
        "next_station_nums": obs_next["station_nums"],
        "loose_stay": obs_next["loose_mask"],
        "next_loose_codes": obs_next["loose_codes"],
        "next_loose_nums": obs_next["loose_nums"],
        "spawn_mask": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * b, dtype=torch.float32),
        "spawn_codes": obs_next["loose_codes"][:, :MAX_CHEFS],
        "spawn_nums": obs_next["loose_nums"][:, :MAX_CHEFS],
        "reward": torch.randn(b, generator=g),
        "terminated": torch.zeros(b, dtype=torch.float32),
    }


def _swap_chefs_obs(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    swapped = {k: v.clone() for k, v in obs.items()}
    perm = [1, 0, 2, 3]
    for k in ("chef_codes", "chef_nums", "chef_mask"):
        swapped[k] = swapped[k][:, perm]
    for key, j_sl, k_sl in (("station_nums", ST_J, ST_K), ("loose_nums", LO_J, LO_K)):
        swapped[key][..., j_sl] = swapped[key][..., j_sl][..., perm]
        swapped[key][..., k_sl] = swapped[key][..., k_sl][..., perm]
    return swapped


# ---------- 1. 前向与推理重建 ----------

def test_forward_and_predict_next_matches_obs_space():
    wm = OC2WorldModel().eval()
    obs = _random_obs(batch=2, n_chefs=2, n_stations=6, n_loose=4)
    act = _random_actions_onehot(batch=2, n_chefs=2)

    # 强制厨师 0 触发 spawn，测试新散放物品写入空闲槽位
    with torch.no_grad():
        wm.decoder.spawn_flag[-1].bias.fill_(5.0)
        wm.decoder.loose_stay[-1].bias.fill_(5.0)

    pred, h_next = wm(obs, act)
    assert h_next.shape == (2, 123, wm.backbone.d_model)
    assert pred.reward.shape == (2,) and pred.done_logit.shape == (2,)
    assert pred.st_j_logits.shape == (2, MAX_STATIONS, MAX_CHEFS)
    assert pred.lo_k_logits.shape == (2, MAX_LOOSE, MAX_CHEFS)

    next_obs, pred_r, pred_done = wm.predict_next(obs, act)
    assert pred_r.shape == (2,) and pred_done.shape == (2,)

    space = observation_space()
    assert set(next_obs.keys()) == set(space.spaces.keys())
    for k, sub in space.spaces.items():
        assert next_obs[k].shape == (2, *sub.shape), k
        expected_dtype = torch.long if k.endswith("_codes") else torch.float32
        assert next_obs[k].dtype == expected_dtype, k
        assert torch.isfinite(next_obs[k]).all(), k

    # 静态字段与有效 mask 原样透传
    torch.testing.assert_close(next_obs["chef_mask"], obs["chef_mask"])
    torch.testing.assert_close(next_obs["station_mask"], obs["station_mask"])
    kind_col = STATION_SCHEMA.code_idx("kind")
    size_sl = STATION_SCHEMA.num_slice("size")
    torch.testing.assert_close(next_obs["station_codes"][..., kind_col], obs["station_codes"][..., kind_col])
    torch.testing.assert_close(next_obs["station_nums"][..., size_sl], obs["station_nums"][..., size_sl])

    # chef.prev_buttons 由 actions_onehot 的 J/K/L 确定性覆写，无效厨师行清零
    prev_sl = CHEF_SCHEMA.num_slice("prev_buttons")
    torch.testing.assert_close(next_obs["chef_nums"][:, :2, prev_sl], act[:, :2, 9:12])
    assert (next_obs["chef_nums"][:, 2:] == 0).all()
    assert (next_obs["chef_codes"][:, 2:] == 0).all()

    # station.item.station 与台上物品是否非空保持一致
    item_st_col = STATION_SCHEMA.code_idx("item.station")
    item_cols = STATION_SCHEMA.code_indices("dynamic")
    has_item = (next_obs["station_codes"][..., item_cols] != 0).any(dim=-1)
    expected_item_st = torch.where(has_item, next_obs["station_codes"][..., kind_col], torch.zeros_like(next_obs["station_codes"][..., kind_col]))
    torch.testing.assert_close(next_obs["station_codes"][..., item_st_col], expected_item_st)

    # 2 位有效厨师触发 spawn，原有 4 个 loose 全部留存 → 有效 loose 变为 6 个
    assert next_obs["loose_mask"].sum(dim=-1).tolist() == [6.0, 6.0]
    # 无效 loose 行整行清零
    inactive_l = next_obs["loose_mask"] < 0.5
    assert (next_obs["loose_codes"][inactive_l] == 0).all()
    assert (next_obs["loose_nums"][inactive_l] == 0).all()


# ---------- 2. 置换等变性 / 不变性 ----------

def test_world_model_chef_permutation_equivariant():
    """交换厨师 0 与 1（含观测、J/K 标记与动作），网络所有输出必须严格满足置换等变/不变性。"""
    wm = OC2WorldModel().eval()
    with torch.no_grad():
        wm.backbone.transformer.rel_bias.normal_(0.0, 0.3)
        wm.dynamics.transformer.rel_bias.normal_(0.0, 0.3)

    obs = _random_obs(batch=2, n_chefs=2, n_stations=7, n_loose=4, seed=11)
    act = _random_actions_onehot(batch=2, n_chefs=2, seed=12)

    obs_s = _swap_chefs_obs(obs)
    act_s = act[:, [1, 0]]

    with torch.no_grad():
        p1, _ = wm(obs, act)
        p2, _ = wm(obs_s, act_s)

    perm = [1, 0, 2, 3]
    # 厨师无关部分严格不变
    torch.testing.assert_close(p1.global_cont, p2.global_cont, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.order_cont, p2.order_cont, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.station_cont, p2.station_cont, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.loose_cont, p2.loose_cont, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.reward, p2.reward, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.done_logit, p2.done_logit, atol=1e-5, rtol=1e-5)

    # 厨师与 spawn 头严格按 perm 置换
    torch.testing.assert_close(p1.chef_cont[:, perm], p2.chef_cont, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.chef_bin_logits[:, perm], p2.chef_bin_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.chef_code_logits[:, perm], p2.chef_code_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.spawn_logit[:, perm], p2.spawn_logit, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.spawn_cont[:, perm], p2.spawn_cont, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.spawn_code_logits[:, perm], p2.spawn_code_logits, atol=1e-5, rtol=1e-5)

    # J/K 双线性边预测头的厨师维度严格按 perm 置换
    torch.testing.assert_close(p1.st_j_logits[..., perm], p2.st_j_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.st_k_logits[..., perm], p2.st_k_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.lo_j_logits[..., perm], p2.lo_j_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.lo_k_logits[..., perm], p2.lo_k_logits, atol=1e-5, rtol=1e-5)


def test_world_model_station_and_loose_equivariant():
    """重排工作台与散放物品顺序时，其对应预测同步重排，厨师/全局/订单/奖励保持不变。"""
    wm = OC2WorldModel().eval()
    obs = _random_obs(batch=2, n_chefs=2, n_stations=6, n_loose=4, seed=21)
    act = _random_actions_onehot(batch=2, n_chefs=2, seed=22)

    st_perm = [3, 1, 5, 0, 4, 2] + list(range(6, MAX_STATIONS))
    lo_perm = [2, 0, 3, 1] + list(range(4, MAX_LOOSE))
    obs_p = {k: v.clone() for k, v in obs.items()}
    for suffix in ("codes", "nums", "mask"):
        obs_p[f"station_{suffix}"] = obs_p[f"station_{suffix}"][:, st_perm]
        obs_p[f"loose_{suffix}"] = obs_p[f"loose_{suffix}"][:, lo_perm]

    with torch.no_grad():
        p1, _ = wm(obs, act)
        p2, _ = wm(obs_p, act)

    torch.testing.assert_close(p1.chef_cont, p2.chef_cont, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.reward, p2.reward, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.station_cont[:, st_perm], p2.station_cont, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.st_j_logits[:, st_perm], p2.st_j_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.loose_cont[:, lo_perm], p2.loose_cont, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1.lo_k_logits[:, lo_perm], p2.lo_k_logits, atol=1e-5, rtol=1e-5)


# ---------- 3. 跨帧对齐与按局分层划分 ----------

def test_align_loose_and_spawn():
    """验证 loose 原地对齐（换槽留存 / 消失）与 held → loose 归属厨师。"""
    lc = np.zeros((2, MAX_LOOSE, LOOSE_SCHEMA.n_codes), dtype=np.uint8)
    ln = np.zeros((2, MAX_LOOSE, LOOSE_SCHEMA.n_nums), dtype=np.float32)

    # t=0: 槽 0 是 id=101，槽 1 是 id=102；厨师 1 手持 id=205
    loose_ids = np.full((2, MAX_LOOSE), NO_ENTITY_ID, dtype=np.int64)
    loose_ids[0, 0] = 101
    loose_ids[0, 1] = 102
    chef_held_ids = np.full((2, MAX_CHEFS), NO_ENTITY_ID, dtype=np.int64)
    chef_held_ids[0, 1] = 205

    # t=1: id=102 消失；id=101 移到了槽 3；厨师 1 丢出的 id=205 出现在槽 0
    loose_ids[1, 0] = 205
    loose_ids[1, 3] = 101
    lc[1, 0, 0] = 12
    ln[1, 0, 0] = 3.5
    lc[1, 3, 0] = 7
    ln[1, 3, 0] = -2.0

    aligned = align_loose_and_spawn({"loose_codes": lc, "loose_nums": ln}, loose_ids, chef_held_ids)

    # 槽 0 (id=101) 原地对齐到 t+1 槽 3；槽 1 (id=102) stay=0
    assert aligned["loose_stay"][0, 0] == 1.0
    assert aligned["loose_stay"][0, 1] == 0.0
    assert aligned["next_loose_codes"][0, 0, 0] == 7
    assert aligned["next_loose_nums"][0, 0, 0] == pytest.approx(-2.0)

    # 厨师 1 (id=205) 归属 spawn_mask[0, 1] = 1
    assert aligned["spawn_mask"][0].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert aligned["spawn_codes"][0, 1, 0] == 12
    assert aligned["spawn_nums"][0, 1, 0] == pytest.approx(3.5)


def test_split_episodes_stratified_no_leakage():
    def fake_ep(i: int, level: str) -> EncodedEpisode:
        z = np.zeros((1,), dtype=np.float32)
        return EncodedEpisode(
            name=f"ep_{level}_{i}", level=level, source="policy", n_steps=1,
            obs={}, actions_onehot=z, rewards=z, terminated=z,
            loose_stay=z, next_loose_codes=z, next_loose_nums=z,
            spawn_mask=z, spawn_codes=z, spawn_nums=z,
        )

    eps = [fake_ep(i, "L1") for i in range(10)] + [fake_ep(i, "L2") for i in range(3)] + [fake_ep(0, "L3")]
    train, val = split_episodes(eps, val_ratio=0.2, seed=42)
    train_names = {e.name for e in train}
    val_names = {e.name for e in val}
    assert train_names.isdisjoint(val_names)
    assert len(train) + len(val) == len(eps)
    # L1 (10局) 分出 2 局，L2 (3局) 分出 1 局，L3 (1局) 留在训练集
    assert sum(e.level == "L1" for e in val) == 2
    assert sum(e.level == "L2" for e in val) == 1
    assert sum(e.level == "L3" for e in train) == 1


# ---------- 4. 损失反向传播与共享主干 ----------

def test_loss_backward_and_shared_backbone():
    backbone = OC2Backbone()
    wm = OC2WorldModel(backbone=backbone)
    policy = OC2Net(backbone=backbone)
    assert wm.backbone is policy.backbone

    obs = _random_obs(batch=3, n_chefs=2, n_stations=8, n_loose=4, seed=31)
    obs_next = _random_obs(batch=3, n_chefs=2, n_stations=8, n_loose=4, seed=32)
    act = _random_actions_onehot(batch=3, n_chefs=2, seed=33)
    targets = _make_targets(obs_next, seed=34)

    loss, parts, _ = wm.compute_loss(obs, act, targets, LossConfig())
    assert torch.isfinite(loss)
    for name, val in parts.items():
        assert torch.isfinite(val), name

    loss.backward()
    for name, p in wm.named_parameters():
        assert p.grad is not None, f"{name} 没有梯度"
        assert torch.isfinite(p.grad).all(), f"{name} 梯度出现 NaN/Inf"


# ---------- 5. 真实录像端到端冒烟 ----------

def test_real_recording_wm_smoke():
    rec_root = Path(__file__).resolve().parents[1] / "recordings"
    ep_paths = find_episodes(rec_root) if rec_root.exists() else []
    if not ep_paths:
        pytest.skip("本地没有录像目录")

    ep = encode_episode(load_episode(ep_paths[0]))
    store = WMTransitionStore([ep])
    assert len(store) == ep.n_steps

    wm = OC2WorldModel()
    opt = torch.optim.AdamW(wm.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    it = store.iter_batches(batch_size=32, shuffle=True, rng=rng)
    for _ in range(2):
        obs, act, targets = next(it)
        opt.zero_grad()
        loss, _, _ = wm.compute_loss(obs, act, targets)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    wm.eval()
    obs, act, _ = store.get_batch(np.array([0, 1], dtype=np.int64))
    next_obs, pred_r, pred_done = wm.predict_next(obs, act)
    assert next_obs["global_nums"].shape == (2, GLOBAL_SCHEMA.n_nums)
    assert torch.isfinite(pred_r).all() and torch.isfinite(pred_done).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_world_model_cuda():
    wm = OC2WorldModel().cuda()
    obs = {k: v.cuda() for k, v in _random_obs(batch=2).items()}
    obs_next = {k: v.cuda() for k, v in _random_obs(batch=2, seed=9).items()}
    act = _random_actions_onehot(batch=2).cuda()
    targets = {k: v.cuda() for k, v in _make_targets(obs_next).items()}

    loss, _, _ = wm.compute_loss(obs, act, targets)
    loss.backward()
    assert torch.isfinite(loss)
