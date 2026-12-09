"""PPO 训练循环的测试：接假游戏跑小规模训练，以及 GAE、向量环境 info 的处理。"""

from __future__ import annotations

import csv
import dataclasses

import numpy as np
import pytest
import torch
from test_env import FIXTURES, FakeGame, _load

from oc2rl.env import OC2Env, make_vector_env
from oc2rl.ppo import PPOConfig, Rollout, Trainer, _last_step_info


def test_gae_respects_episode_boundaries():
    space = OC2Env().observation_space
    buf = Rollout(4, 2, space, 8)
    buf.rewards[:] = 1.0
    buf.values[:] = 0.0
    buf.dones[:, 0] = [0, 0, 1, 0]  # 环境 0：obs[2] 是新回合的第一帧
    buf.dones[:, 1] = [0, 0, 0, 0]  # 环境 1：一直没结束
    adv, ret = buf.advantages(next_value=np.array([10.0, 0.0]), next_done=np.array([0.0, 1.0]),
                              gamma=0.5, lam=1.0)
    # 环境 0：第 0、1 步只看到本回合；第 2、3 步接上最后的价值 10
    np.testing.assert_allclose(adv[:, 0], [1.5, 1.0, 1 + 0.5 * (1 + 0.5 * 10), 1 + 0.5 * 10])
    # 环境 1：最后一步之后回合结束，不接价值
    np.testing.assert_allclose(adv[:, 1], [1 + 0.5 + 0.25 + 0.125, 1 + 0.5 + 0.25, 1.5, 1.0])
    np.testing.assert_allclose(ret, adv + buf.values)


def test_gae_breaks_at_invalid_samples():
    space = OC2Env().observation_space
    buf = Rollout(4, 1, space, 8)
    buf.rewards[:, 0] = [1, 1, 100, 1]   # 第 2 步是掉线时的占位数据（奖励是什么都不该影响前面）
    buf.values[:, 0] = [0, 0, 5, 0]      # obs[2] 是真实的：第 1 步照常用 values[2] 估计后面的回报
    buf.valid[:, 0] = [True, True, False, True]
    buf.dones[:, 0] = [0, 0, 0, 1]       # 掉线那步截断，obs[3] 是重连后新一局的第一帧
    adv, _ = buf.advantages(next_value=np.array([0.0]), next_done=np.array([1.0]), gamma=0.5, lam=1.0)
    assert adv[2, 0] == 0.0
    np.testing.assert_allclose(adv[1, 0], 1 + 0.5 * 5)              # 不接第 2 步的 TD 误差
    np.testing.assert_allclose(adv[0, 0], 1 + 0.5 * adv[1, 0])
    np.testing.assert_allclose(adv[3, 0], 1.0)


def test_last_step_info_uses_final_info_for_ended_envs():
    # 环境 0 这一步结束了：顶层 info 是新一局 reset 的（没有 score_reward），最后一步的在 final_info
    info = {
        "potential": np.array([-1.0, 2.0]), "_potential": np.array([True, True]),
        "score_reward": np.array([0.0, 1.0]), "_score_reward": np.array([False, True]),
        "final_info": {
            "potential": np.array([7.0, 0.0]), "_potential": np.array([True, False]),
            "score_reward": np.array([60.0, 0.0]), "_score_reward": np.array([True, False]),
        },
    }
    ended = np.array([True, False])
    np.testing.assert_allclose(_last_step_info(info, ended, "potential"), [7.0, 2.0])
    np.testing.assert_allclose(_last_step_info(info, ended, "score_reward"), [60.0, 1.0])


def _small_config(device: str, total_steps: int) -> PPOConfig:
    return PPOConfig(total_steps=total_steps, rollout_steps=4, epochs=2, minibatch_size=4,
                     max_episode_steps=3, save_every=1, device=device, d_model=32, n_layers=1)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_train_two_games_and_resume(tmp_path, device):
    snapshots = [_load(p) for p in FIXTURES]  # 6 份：每局 5 步，max_episode_steps = 3 先截断
    games = [FakeGame(snapshots), FakeGame(snapshots)]
    envs = make_vector_env([("127.0.0.1", g.port) for g in games], asynchronous=False, levels=(7,), max_episode_steps=3)
    trainer = Trainer(envs, _small_config(device, total_steps=16), tmp_path)
    trainer.train()
    envs.close()

    # 每次更新 4 步 × 2 个游戏 = 8 个样本；开头连接在后台进行，有几步是无效的占位数据，
    # 所以可能要多一次更新才凑够 16 个有效样本
    assert trainer.updates >= 2 and trainer.global_step >= 16
    assert trainer.episodes >= 4  # 每个游戏 8 步里至少截断 2 次
    assert all(n == 3 for n in trainer.ep_lengths)
    rows = list(csv.DictReader((tmp_path / "log.csv").open(encoding="utf-8")))
    assert [int(r["update"]) for r in rows] == list(range(1, trainer.updates + 1))
    assert all(np.isfinite(float(r["pg_loss"])) and np.isfinite(float(r["v_loss"])) for r in rows)
    assert all(np.isfinite(float(r["ep_phi_max"])) and float(r["ep_fire_frac"]) == 0.0
               for r in rows if r["ep_phi_max"] != "nan")
    assert (tmp_path / "latest.pt").exists() and (tmp_path / f"ckpt_{trainer.updates:05d}.pt").exists()
    # 每局 3 步的真实分数 = 第 3 份和第 0 份快照的分数差
    expected = snapshots[3]["score"]["total"] - snapshots[0]["score"]["total"]
    assert all(s == expected for s in trainer.ep_scores)

    # 从检查点继续
    games2 = [FakeGame(snapshots), FakeGame(snapshots)]
    envs2 = make_vector_env([("127.0.0.1", g.port) for g in games2], asynchronous=False, levels=(7,), max_episode_steps=3)
    resumed = Trainer(envs2, _small_config(device, total_steps=trainer.global_step + 8), tmp_path,
                      resume=tmp_path / "latest.pt")
    assert resumed.updates == trainer.updates and resumed.global_step == trainer.global_step
    resumed.train()
    envs2.close()
    assert resumed.updates > trainer.updates and resumed.global_step >= trainer.global_step + 8


def test_train_async_subprocesses(tmp_path):
    """每个游戏一个子进程（训练脚本默认的方式）。"""
    snapshots = [_load(p) for p in FIXTURES]
    games = [FakeGame(snapshots), FakeGame(snapshots)]
    envs = make_vector_env([("127.0.0.1", g.port) for g in games], asynchronous=True, levels=(7,), max_episode_steps=3)
    trainer = Trainer(envs, _small_config("cpu", total_steps=8), tmp_path)
    trainer.train()
    envs.close()
    assert trainer.updates >= 1 and trainer.global_step >= 8 and trainer.episodes >= 2


@pytest.mark.parametrize("asynchronous", [False, True])
def test_train_records_episodes_with_train_step(tmp_path, asynchronous):
    """训练时录制：每局的 meta 里有开局时的训练步数，录下的动作就是训练时采样执行的动作。"""
    from oc2rl.recording import find_episodes, load_episode

    snapshots = [_load(p) for p in FIXTURES]
    games = [FakeGame(snapshots), FakeGame(snapshots)]
    envs = make_vector_env([("127.0.0.1", g.port) for g in games], asynchronous=asynchronous, levels=(7,),
                           max_episode_steps=3, record_dir=tmp_path / "rec", record_every=1,
                           record_meta={"policy": "ppo"})
    trainer = Trainer(envs, _small_config("cpu", total_steps=24), tmp_path, recording=True)
    trainer.train()
    envs.close()

    eps = [load_episode(p) for p in find_episodes(tmp_path / "rec")]
    truncated = [e for e in eps if e.meta["end"] == "truncated"]
    assert len(truncated) >= trainer.episodes  # 训练统计到的每一局都录下了（另有 close 时 stopped 的）
    assert all(e.warnings == [] and e.n_steps == 3 and e.meta["policy"] == "ppo" for e in truncated)
    steps = [e.meta["trainStep"] for e in eps]
    assert steps[0] == 0 and max(steps) > 0 and all(isinstance(s, int) for s in steps)
    assert all(e.meta["end"] in ("truncated", "stopped") for e in eps)


def test_train_survives_disconnect_and_dead_game(tmp_path):
    """一个游戏中途掉线又恢复、另一个地址根本没有游戏：训练照常完成，只用有效样本。"""
    import socket

    snapshots = [_load(p) for p in FIXTURES]
    flaky = FakeGame(snapshots, drop_after_steps=2, reconnect=True)
    with socket.create_server(("127.0.0.1", 0)) as s:
        dead_port = s.getsockname()[1]
    games = [("127.0.0.1", flaky.port), ("127.0.0.1", dead_port)]
    envs = make_vector_env(games, asynchronous=False, levels=(7,), max_episode_steps=3, retry_interval=0.0)
    cfg = PPOConfig(total_steps=12, rollout_steps=8, epochs=1, minibatch_size=4,
                    save_every=100, device="cpu", d_model=32, n_layers=1)
    trainer = Trainer(envs, cfg, tmp_path)
    trainer.train()
    envs.close()

    assert flaky.dropped and flaky.connections >= 2  # 掉线后重连上了
    assert trainer.global_step >= 12                  # 只数有效样本
    rows = list(csv.DictReader((tmp_path / "log.csv").open(encoding="utf-8")))
    assert all(float(r["valid_frac"]) < 0.6 for r in rows)  # 死掉的那个游戏一直无效
    assert all(np.isfinite(float(r["pg_loss"])) for r in rows)
    assert all(n <= 3 for n in trainer.ep_lengths)  # 被掉线打断的回合不记


def test_resume_past_total_steps_does_nothing(tmp_path, capsys):
    """继续训练时已经达到 total_steps：提示怎么改，不连游戏、不重复存档。"""
    snapshots = [_load(p) for p in FIXTURES]
    games = [FakeGame(snapshots)]
    envs = make_vector_env([("127.0.0.1", g.port) for g in games], asynchronous=False, levels=(7,))
    trainer = Trainer(envs, _small_config("cpu", total_steps=8), tmp_path)
    trainer.global_step = 10
    trainer.train()
    envs.close()
    assert "pass a larger --total-steps" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.pt"))
    assert games[0].connections == 0


def test_policy_kl_exact_and_masked():
    from oc2rl.ppo import _policy_kl

    logits = torch.randn(4, 2, 15)
    present = torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    assert _policy_kl(logits, logits, present).item() == pytest.approx(0.0, abs=1e-6)

    other = logits.clone()
    other[:, 1, 0] += 1.5  # 仅改第 2 位厨师的类别 0 logit
    kl_both = _policy_kl(logits, other, torch.ones(4, 2)).item()
    kl_only_c0 = _policy_kl(logits, other, torch.tensor([[1.0, 0.0]] * 4)).item()
    assert kl_both > 0.1
    assert kl_only_c0 == pytest.approx(0.0, abs=1e-6)


def test_bc_warmstart_value_warmup_and_kl_anchor(tmp_path):
    """验证 --init-bc + value_warmup_updates + bc_kl_coef + resume 保留 ref_net。"""
    from oc2rl.model import OC2Net
    from oc2rl.world_model import OC2WorldModel

    # 1. 构造一个微型 BC checkpoint
    bc_net = OC2Net(n_chefs=2, d_model=32, n_layers=1, n_heads=4, d_ff=64)
    bc_path = tmp_path / "bc_best.pt"
    torch.save({
        "model_state_dict": bc_net.state_dict(),
        "backbone_state_dict": bc_net.backbone.state_dict(),
        "config": {"d_model": 32, "n_layers": 1, "n_heads": 4, "d_ff": 64, "n_chefs": 2},
    }, bc_path)

    snapshots = [_load(p) for p in FIXTURES]
    games = [FakeGame(snapshots), FakeGame(snapshots)]
    envs = make_vector_env([("127.0.0.1", g.port) for g in games], asynchronous=False, levels=(7,), max_episode_steps=3)

    # 2. 先只跑 1 次 update（处于 value_warmup_updates=1 内）：确认 backbone 和 policy_head 纹丝不动，value_head 更新
    run_dir = tmp_path / "ppo_bc"
    cfg_w = PPOConfig(
        total_steps=6, rollout_steps=4, epochs=2, minibatch_size=4, max_episode_steps=3,
        save_every=1, device="cpu", d_model=32, n_layers=1, n_heads=4, d_ff=64,
        lr=5e-5, backbone_lr_scale=0.3, value_warmup_updates=1, value_warmup_lr=1e-3,
        bc_kl_coef=0.05, bc_kl_decay_steps=100,
    )
    trainer = Trainer(envs, cfg_w, run_dir, init_bc=bc_path)
    init_val_sd = {k: v.clone() for k, v in trainer.net.value_head.state_dict().items()}
    assert trainer.ref_net is not None
    trainer.train()

    assert trainer.updates == 1
    for k, v in bc_net.backbone.state_dict().items():
        assert torch.equal(v, trainer.net.backbone.state_dict()[k]), f"backbone {k} changed during value warmup!"
    for k, v in bc_net.policy_head.state_dict().items():
        assert torch.equal(v, trainer.net.policy_head.state_dict()[k]), f"policy_head {k} changed during value warmup!"
    assert any(not torch.equal(init_val_sd[k], trainer.net.value_head.state_dict()[k]) for k in init_val_sd)

    rows = list(csv.DictReader((run_dir / "log.csv").open(encoding="utf-8")))
    assert float(rows[0]["warmup"]) == 1.0 and float(rows[0]["pg_loss"]) == 0.0

    # 3. 断点续训进入正常 PPO 更新（update 2）：确认 ref_net 恢复、策略与骨干开始更新、bc_kl >= 0
    cfg_r = dataclasses.replace(cfg_w, total_steps=trainer.global_step + 8)
    resumed = Trainer(envs, cfg_r, run_dir, resume=run_dir / "latest.pt")
    assert resumed.ref_net is not None
    resumed.train()
    envs.close()

    assert resumed.updates >= 2
    assert any(not torch.equal(bc_net.policy_head.state_dict()[k], resumed.net.policy_head.state_dict()[k])
               for k in bc_net.policy_head.state_dict())
    rows2 = list(csv.DictReader((run_dir / "log.csv").open(encoding="utf-8")))
    assert float(rows2[-1]["warmup"]) == 0.0 and float(rows2[-1]["bc_kl"]) >= 0.0

    # 4. 验证 --init-backbone 从 World Model checkpoint 加载
    wm = OC2WorldModel(d_model=32, backbone_layers=1, dyn_layers=1, n_heads=4, d_ff=64)
    wm_path = tmp_path / "wm_best.pt"
    torch.save({"backbone_state_dict": wm.backbone.state_dict()}, wm_path)
    games_bb = [FakeGame(snapshots)]
    envs_bb = make_vector_env([("127.0.0.1", games_bb[0].port)], asynchronous=False, levels=(7,), max_episode_steps=3)
    t_bb = Trainer(envs_bb, cfg_w, tmp_path / "ppo_bb", init_backbone=wm_path)
    envs_bb.close()
    for k, v in wm.backbone.state_dict().items():
        assert torch.equal(v, t_bb.net.backbone.state_dict()[k])


def test_target_kl_early_stopping(tmp_path):
    """验证 target_kl 早停保险丝会在大步长更新时触发并记录 kl_stop=1.0。"""
    snapshots = [_load(p) for p in FIXTURES]
    games = [FakeGame(snapshots), FakeGame(snapshots)]
    envs = make_vector_env([("127.0.0.1", g.port) for g in games], asynchronous=False, levels=(7,), max_episode_steps=3)
    cfg = PPOConfig(
        total_steps=6, rollout_steps=4, epochs=6, minibatch_size=2, max_episode_steps=3,
        save_every=10, device="cpu", d_model=32, n_layers=1, lr=1e-2, target_kl=1e-5,
    )
    trainer = Trainer(envs, cfg, tmp_path)
    trainer.train()
    envs.close()
    rows = list(csv.DictReader((tmp_path / "log.csv").open(encoding="utf-8")))
    assert len(rows) >= 1
    assert float(rows[0]["kl_stop"]) == 1.0
