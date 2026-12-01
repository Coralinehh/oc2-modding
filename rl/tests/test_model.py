"""策略网络的测试：用 fixture 编码出的真实观测。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from oc2rl.encoder import MAX_LOOSE, MAX_STATIONS, encode
from oc2rl.env import OC2Env, to_dict
from oc2rl.model import N_LOGITS, N_TOKENS, OC2Net, to_tensors

FIXTURES = sorted((Path(__file__).parent / "fixtures").glob("*.json"))


@pytest.fixture(scope="module")
def batch() -> dict[str, torch.Tensor]:
    obs = [to_dict(encode(json.loads(p.read_text(encoding="utf-8")))) for p in FIXTURES]
    return to_tensors(obs)


@pytest.fixture(scope="module")
def net() -> OC2Net:
    torch.manual_seed(0)
    return OC2Net(n_chefs=2).eval()


def _permute_rows(batch: dict[str, torch.Tensor], part: str, perm: torch.Tensor) -> dict[str, torch.Tensor]:
    out = dict(batch)
    for key in (f"{part}_codes", f"{part}_nums", f"{part}_mask"):
        out[key] = batch[key][:, perm]
    return out


def test_shapes(net, batch):
    b = len(FIXTURES)
    x, pad = net.tokens(batch)
    assert x.shape == (b, N_TOKENS, 128) and pad.shape == (b, N_TOKENS)
    assert not pad[:, 0].any()  # 全局 token 永远有效
    logits, value = net(batch)
    assert logits.shape == (b, 2, N_LOGITS)
    assert value.shape == (b,)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()


def test_station_and_loose_order_invariant(net, batch):
    """工作台、散放物品的行顺序不影响输出（文档 0.3 节）。"""
    g = torch.Generator().manual_seed(1)
    permuted = _permute_rows(batch, "station", torch.randperm(MAX_STATIONS, generator=g))
    permuted = _permute_rows(permuted, "loose", torch.randperm(MAX_LOOSE, generator=g))
    with torch.no_grad():
        l0, v0 = net(batch)
        l1, v1 = net(permuted)
    torch.testing.assert_close(l1, l0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v1, v0, atol=1e-5, rtol=1e-5)


def test_padding_rows_are_ignored(net, batch):
    """补位行里写什么都不影响输出：掩码确实挡住了它们。"""
    noisy = dict(batch)
    for part in ("order", "chef", "station", "loose"):
        pad = (batch[f"{part}_mask"] < 0.5).unsqueeze(-1)
        noisy[f"{part}_nums"] = torch.where(pad, torch.randn_like(batch[f"{part}_nums"]), batch[f"{part}_nums"])
        noisy[f"{part}_codes"] = torch.where(pad, torch.randint_like(batch[f"{part}_codes"], 1, 20), batch[f"{part}_codes"])
    with torch.no_grad():
        l0, v0 = net(batch)
        l1, v1 = net(noisy)
    torch.testing.assert_close(l1, l0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v1, v0, atol=1e-5, rtol=1e-5)


def test_act_matches_action_space(net, batch):
    space = OC2Env(n_chefs=2).action_space
    with torch.no_grad():
        action, log_prob, entropy, value = net.act(batch)
        assert action.shape == (len(FIXTURES), 8)
        for row in action.numpy():
            assert space.contains(row)
        # 评估同一个动作，log_prob 一致
        _, log_prob2, _, _ = net.act(batch, action)
    torch.testing.assert_close(log_prob2, log_prob)
    assert (log_prob < 0).all() and (entropy > 0).all()


def test_absent_chef_not_counted(batch):
    """不在场的厨师（掩码 0）不计入 log_prob 和 entropy。"""
    torch.manual_seed(0)
    net4 = OC2Net(n_chefs=4).eval()  # fixture 只有 2 位厨师，第 3、4 位不在场
    with torch.no_grad():
        action, log_prob, entropy, _ = net4.act(batch)
        changed = action.clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % 2  # 改第 3、4 位厨师的动作
        _, log_prob2, _, _ = net4.act(batch, changed)
    torch.testing.assert_close(log_prob2, log_prob)


def test_backward(batch):
    torch.manual_seed(0)
    net = OC2Net(n_chefs=2)
    _, log_prob, entropy, value = net.act(batch)
    (-(log_prob.mean()) - 0.01 * entropy.mean() + value.pow(2).mean()).backward()
    grads = [p.grad for p in net.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_cuda_forward(batch):
    torch.manual_seed(0)
    net = OC2Net(n_chefs=2).eval()
    with torch.no_grad():
        l_cpu, v_cpu = net(batch)
        net = net.cuda()
        l_gpu, v_gpu = net({k: t.cuda() for k, t in batch.items()})
    torch.testing.assert_close(l_gpu.cpu(), l_cpu, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(v_gpu.cpu(), v_cpu, atol=1e-4, rtol=1e-4)
