"""共享主干 OC2Backbone 与策略网络 OC2Net 的测试（验证形状、参数量、置换等变性与偏置行为）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from oc2rl.encoder import MAX_LOOSE, MAX_STATIONS, encode
from oc2rl.env import OC2Env, to_dict
from oc2rl.model import (
    N_ENTITIES,
    N_LOGITS,
    N_TOKENS,
    READOUT_IDX,
    OC2Backbone,
    OC2Net,
    build_positions,
    build_relations,
    to_tensors,
)
from oc2rl.schema import LOOSE_SCHEMA, STATION_SCHEMA

FIXTURES = sorted((Path(__file__).parent / "fixtures").glob("*.json"))


@pytest.fixture(scope="module")
def batch() -> dict[str, torch.Tensor]:
    obs = [to_dict(encode(json.loads(p.read_text(encoding="utf-8")))) for p in FIXTURES]
    return to_tensors(obs)


@pytest.fixture(scope="module")
def net() -> OC2Net:
    torch.manual_seed(0)
    model = OC2Net(n_chefs=2).eval()
    # rel_bias 初值为 0；测试中设非零值，确保 J/K 关系偏置分支也经过严格校验
    with torch.no_grad():
        model.backbone.transformer.rel_bias.normal_(std=0.5)
    return model


def _permute_rows(batch: dict[str, torch.Tensor], part: str, perm: torch.Tensor) -> dict[str, torch.Tensor]:
    out = dict(batch)
    for key in (f"{part}_codes", f"{part}_nums", f"{part}_mask"):
        out[key] = batch[key][:, perm]
    return out


def _swap_chefs_0_1(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """交换第 0、1 位厨师：同步交换厨师行以及工作台/散放行里 J、K 目标标记的第 0、1 位。"""
    perm = torch.tensor([1, 0, 2, 3])
    out = _permute_rows(batch, "chef", perm)
    for part, schema in (("station", STATION_SCHEMA), ("loose", LOOSE_SCHEMA)):
        nums = out[f"{part}_nums"].clone()
        for field in ("j_target_flags", "k_target_flags"):
            sl = schema.num_slice(field)
            nums[..., sl] = nums[..., sl][..., perm]
        out[f"{part}_nums"] = nums
    return out


def test_shapes_and_backbone_outputs(net, batch):
    b = len(FIXTURES)
    x, pad = net.tokens(batch)
    assert x.shape == (b, N_TOKENS, 128) and pad.shape == (b, N_TOKENS)
    assert N_ENTITIES == 122 and N_TOKENS == 123
    assert not pad[:, 0].any()            # 全局 token 永远有效
    assert not pad[:, READOUT_IDX].any()  # 读出 token 永远有效

    out = net.backbone(batch)
    assert out.h.shape == (b, N_TOKENS, 128)
    assert out.h_entities.shape == (b, N_ENTITIES, 128)
    assert out.h_chefs.shape == (b, 4, 128)
    assert out.h_readout.shape == (b, 128)
    assert out.rel.shape == (b, 2, N_TOKENS, N_TOKENS)
    assert out.delta.shape == (b, N_TOKENS, N_TOKENS, 2)
    assert out.both.shape == (b, N_TOKENS, N_TOKENS)

    logits, value = net(batch)
    assert logits.shape == (b, 2, N_LOGITS)
    assert value.shape == (b,)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()


def test_backbone_parameter_counts():
    """核对 OC2Backbone 各模块参数量（含厨师 prev_J/K/L）。"""
    bb = OC2Backbone()
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(bb.obj_emb) == 64 * 32
    assert n(bb.station_emb) == 64 * 16
    assert n(bb.item.linear) == 92 * 128 + 128  # 11,904（不含共享嵌入表）
    assert bb.readout.numel() == 128
    assert bb.transformer.rel_bias.numel() == 4 * 2 * 4  # 32
    assert n(bb.transformer.spatial) == 4 * (2 * 32 + 32 + 32 * 4 + 4)  # 912
    assert n(bb) == 689_840


def test_chef_permutation_equivariant(net, batch):
    """厨师置换等变性：交换两位厨师，价值和全局/工作台表征不变，两位厨师的动作 logits 互换。"""
    swapped = _swap_chefs_0_1(batch)
    with torch.no_grad():
        out0 = net.backbone(batch)
        out1 = net.backbone(swapped)
        l0, v0 = net(batch)
        l1, v1 = net(swapped)

    torch.testing.assert_close(v1, v0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(l1[:, 0], l0[:, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(l1[:, 1], l0[:, 0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out1.h_readout, out0.h_readout, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out1.h_chefs[:, 0], out0.h_chefs[:, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out1.h_chefs[:, 1], out0.h_chefs[:, 0], atol=1e-5, rtol=1e-5)


def test_station_and_loose_order_invariant(net, batch):
    """工作台、散放物品的行顺序不影响输出（关系矩阵与空间位置随之重排）。"""
    g = torch.Generator().manual_seed(1)
    permuted = _permute_rows(batch, "station", torch.randperm(MAX_STATIONS, generator=g))
    permuted = _permute_rows(permuted, "loose", torch.randperm(MAX_LOOSE, generator=g))
    with torch.no_grad():
        l0, v0 = net(batch)
        l1, v1 = net(permuted)
    torch.testing.assert_close(l1, l0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v1, v0, atol=1e-5, rtol=1e-5)


def test_padding_rows_are_ignored(net, batch):
    """补位行里写任何随机噪声（含 pos 和 JK 标记）都不影响输出。"""
    noisy = dict(batch)
    for part in ("order", "chef", "station", "loose"):
        pad = (batch[f"{part}_mask"] < 0.5).unsqueeze(-1)
        noisy[f"{part}_nums"] = torch.where(pad, torch.randn_like(batch[f"{part}_nums"]) * 50.0, batch[f"{part}_nums"])
        noisy[f"{part}_codes"] = torch.where(pad, torch.randint_like(batch[f"{part}_codes"], 1, 20), batch[f"{part}_codes"])
    with torch.no_grad():
        l0, v0 = net(batch)
        l1, v1 = net(noisy)
    torch.testing.assert_close(l1, l0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v1, v0, atol=1e-5, rtol=1e-5)


def test_relations_symmetric_and_spatial_translation_invariant(batch):
    """关系矩阵对称；所有实体坐标整体平移时，相对位移 delta 完全不变。"""
    rel = build_relations(batch)
    torch.testing.assert_close(rel, rel.transpose(-1, -2))
    assert rel.sum() > 0  # fixture 里确实存在 J/K 交互目标

    pos0, has0 = build_positions(batch)
    delta0 = (pos0[:, None] - pos0[:, :, None]) / 10.0
    both0 = has0[:, :, None] & has0[:, None, :]

    shifted = dict(batch)
    shift = torch.tensor([17.5, -8.25])
    for part, field in (("chef", "pos"), ("station", "pos"), ("loose", "item.pos")):
        schema = {"chef": STATION_SCHEMA, "station": STATION_SCHEMA, "loose": LOOSE_SCHEMA}[part]
        nums = batch[f"{part}_nums"].clone()
        sl = slice(0, 2) if part == "chef" else schema.num_slice(field)
        nums[..., sl] = nums[..., sl] + shift
        shifted[f"{part}_nums"] = nums
    pos1, has1 = build_positions(shifted)
    delta1 = (pos1[:, None] - pos1[:, :, None]) / 10.0
    assert torch.equal(has0, has1)
    torch.testing.assert_close(delta1[both0], delta0[both0], atol=1e-5, rtol=1e-5)


def test_shared_backbone_injection(batch):
    """外部构造的 OC2Backbone 可直接注入 OC2Net 共享权重。"""
    bb = OC2Backbone(d_model=64, n_layers=2, n_heads=4, d_ff=128)
    policy = OC2Net(n_chefs=2, backbone=bb).eval()
    assert policy.backbone is bb
    with torch.no_grad():
        logits, value = policy(batch)
    assert logits.shape == (len(FIXTURES), 2, N_LOGITS) and value.shape == (len(FIXTURES),)


def test_act_matches_action_space(net, batch):
    space = OC2Env(n_chefs=2).action_space
    with torch.no_grad():
        action, log_prob, entropy, value = net.act(batch)
        assert action.shape == (len(FIXTURES), 8)
        for row in action.numpy():
            assert space.contains(row)
        _, log_prob2, _, _ = net.act(batch, action)
    torch.testing.assert_close(log_prob2, log_prob)
    assert (log_prob < 0).all() and (entropy > 0).all()


def test_absent_chef_not_counted(batch):
    """不在场的厨师（掩码 0）不计入 log_prob 和 entropy。"""
    torch.manual_seed(0)
    net4 = OC2Net(n_chefs=4).eval()
    with torch.no_grad():
        action, log_prob, entropy, _ = net4.act(batch)
        changed = action.clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % 2
        _, log_prob2, _, _ = net4.act(batch, changed)
    torch.testing.assert_close(log_prob2, log_prob)


def test_backward(batch):
    torch.manual_seed(0)
    net = OC2Net(n_chefs=2)
    _, log_prob, entropy, value = net.act(batch)
    (-(log_prob.mean()) - 0.01 * entropy.mean() + value.pow(2).mean()).backward()
    grads = [p.grad for p in net.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    # 特别检查三种新增可学习参数（readout、rel_bias、spatial）全部收到非零梯度
    assert net.backbone.readout.grad.abs().sum() > 0
    assert net.backbone.transformer.rel_bias.grad.abs().sum() > 0
    assert all(p.grad.abs().sum() > 0 for p in net.backbone.transformer.spatial.parameters())


def test_eval_no_grad_matches_grad_single_batch(net, batch):
    """回归测试：B=1 在 eval() + no_grad() 下与有梯度路径结果完全一致（避免 PyTorch fast path bug）。"""
    single = {k: v[:1] for k, v in batch.items()}
    l_grad, v_grad = net(single)
    with torch.no_grad():
        l_nograd, v_nograd = net(single)
    torch.testing.assert_close(l_nograd, l_grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(v_nograd, v_grad, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_cuda_forward(batch):
    torch.manual_seed(0)
    net = OC2Net(n_chefs=2).eval()
    with torch.no_grad():
        net.backbone.transformer.rel_bias.normal_(std=0.5)
        l_cpu, v_cpu = net(batch)
        net = net.cuda()
        l_gpu, v_gpu = net({k: t.cuda() for k, t in batch.items()})
    torch.testing.assert_close(l_gpu.cpu(), l_cpu, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(v_gpu.cpu(), v_cpu, atol=1e-4, rtol=1e-4)
