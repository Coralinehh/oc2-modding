"""精简的 PPO 训练循环，同时驱动 N 个游戏实例（向量环境，见 env.make_vector_env）。

- 采样和更新用同一个网络，都在 device 上（默认有 GPU 就用 GPU）；每一步 N 个观测一起推理
- 更新：把 rollout_steps × N 个样本打乱，按小批量做 PPO-clip
- 回合：游戏回合结束 = 终止；超过 max_episode_steps 由环境截断，截断时用最后一帧的价值估计
  补上后面的回报（最后一帧在 info["final_obs"]）
- 占位数据：某个游戏在开局（后台加载）或掉线时，它这几步返回占位数据，样本标为无效（不参与
  损失、不计步数），其他游戏照常采样，不用等它（见 OC2Env._poll_reset、_go_offline）
- 记录：每次更新打印一行并追加到 <run_dir>/log.csv；每 save_every 次更新存一次检查点
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .env import _info_array, _last_step_info
from .model import ACTION_SIZES, OC2Net, stacked_to_tensors, to_tensors


@dataclass
class PPOConfig:
    total_steps: int = 1_000_000     # 所有游戏实例的步数之和
    rollout_steps: int = 1024        # 每次更新每个实例采多少步（每步 0.1 秒游戏时间）
    epochs: int = 4
    minibatch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 2.5e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    reward_scale: float = 0.01       # 分数 × 0.01：一单几十分 → 零点几
    max_episode_steps: int = 3000    # 5 分钟游戏时间；生存模式打得好时回合可能一直不结束
    shaping: bool = True             # 势函数塑形（shaping.py），γ 和上面的 gamma 相同
    save_every: int = 10
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # 网络
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 0                    # 0 = 自动取 2 * d_model
    # BC→PPO 安全热启动
    backbone_lr_scale: float = 1.0   # 骨干相对 lr 的缩放倍率（微调时可设 0.3）
    value_warmup_updates: int = 0    # 前 N 次更新冻结策略与骨干，仅训练 value_head
    value_warmup_lr: float = 3e-4    # value 预热阶段 value_head 的学习率
    bc_kl_coef: float = 0.0          # 相对初始 BC 策略的解析 KL 正则系数（0 = 关闭）
    bc_kl_decay_steps: int = 0       # >0 时在这么多环境步内把 bc_kl_coef 线性衰减至 0
    target_kl: float = 0.0           # >0 时启用 KL 早停：单批 approx_kl > 1.5 * target_kl 立即中止本轮剩余更新


ALL_OFFLINE_SLEEP = 0.1  # 所有游戏都离线时每步等多久（只有全部离线才等，见 train）


def make_net(cfg: PPOConfig, n_chefs: int) -> OC2Net:
    d_ff = cfg.d_ff if cfg.d_ff > 0 else 2 * cfg.d_model
    return OC2Net(n_chefs=n_chefs, d_model=cfg.d_model, n_layers=cfg.n_layers,
                  n_heads=cfg.n_heads, d_ff=d_ff)


def _policy_kl(logits: torch.Tensor, ref_logits: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """精确解析 KL(pi || pi_ref)：在 4 个独立动作头与在场厨师上求和，再对 batch 取均值。"""
    kl = logits.new_zeros(logits.shape[:2], dtype=torch.float32)
    for l_cur, l_ref in zip(torch.split(logits, ACTION_SIZES, dim=-1), torch.split(ref_logits, ACTION_SIZES, dim=-1)):
        log_p = F.log_softmax(l_cur.float(), dim=-1)
        log_q = F.log_softmax(l_ref.float(), dim=-1)
        kl = kl + (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    return (kl * present.float()).sum(dim=-1).mean()


def _extract_backbone_state(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    if "backbone_state_dict" in ckpt:
        return ckpt["backbone_state_dict"]
    for key in ("model_state_dict", "net"):
        if key in ckpt:
            return {k[len("backbone.") :]: v for k, v in ckpt[key].items() if k.startswith("backbone.")}
    raise KeyError("Checkpoint missing backbone_state_dict / model_state_dict / net")


class Rollout:
    """一次更新的采样缓存，形状 [T, N, ...]。dones[t, i] = 1 表示 obs[t, i] 是新回合的第一帧；
    valid[t, i] = False 表示这个样本是掉线时的占位数据，不用于训练。"""

    def __init__(self, steps: int, n_envs: int, space: gym.spaces.Dict, action_dim: int):
        self.obs = {k: np.zeros((steps, n_envs, *s.shape), dtype=s.dtype) for k, s in space.spaces.items()}
        self.actions = np.zeros((steps, n_envs, action_dim), dtype=np.int64)
        self.log_probs = np.zeros((steps, n_envs), dtype=np.float32)
        self.values = np.zeros((steps, n_envs), dtype=np.float32)
        self.rewards = np.zeros((steps, n_envs), dtype=np.float32)
        self.dones = np.zeros((steps, n_envs), dtype=np.float32)
        self.valid = np.ones((steps, n_envs), dtype=bool)

    def advantages(self, next_value: np.ndarray, next_done: np.ndarray, gamma: float, lam: float):
        """GAE。在无效样本处断开：它的优势为 0，也不把它的 TD 误差传给前面的样本。

        掉线发生在第 t 步执行时，obs[t] 本身仍是真实的，所以前一个样本照常用 values[t] 估计
        后面的回报，只是不再接上第 t 步（占位数据）的 TD 误差。
        """
        steps = len(self.rewards)
        adv = np.zeros_like(self.rewards)
        last = np.zeros_like(next_value, dtype=np.float32)
        for t in reversed(range(steps)):
            if t == steps - 1:
                nonterminal, nxt = 1.0 - next_done, next_value
            else:
                nonterminal, nxt = 1.0 - self.dones[t + 1], self.values[t + 1]
            delta = self.rewards[t] + gamma * nxt * nonterminal - self.values[t]
            last = delta + gamma * lam * nonterminal * last
            last = np.where(self.valid[t], last, 0.0).astype(np.float32)
            adv[t] = last
        return adv, adv + self.values


class Trainer:
    def __init__(self, envs: gym.vector.VectorEnv, cfg: PPOConfig, run_dir: Path, resume: Path | None = None,
                 recording: bool = False, init_bc: Path | None = None, init_backbone: Path | None = None):
        """recording：环境在录制（make_vector_env 给了 record_dir）。每次 rollout 开始时把训练步数和
        更新次数推给各环境的录制层，之后开始的局写进 meta（trainStep、update）。"""
        if sum(x is not None for x in (resume, init_bc, init_backbone)) > 1:
            raise ValueError("resume, init_bc, init_backbone are mutually exclusive")
        self.envs, self.cfg = envs, cfg
        self.recording = recording
        self.n_envs = envs.num_envs
        self.n_chefs = envs.single_action_space.shape[0] // 4
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed)

        self.device = torch.device(cfg.device)
        self.net = make_net(cfg, self.n_chefs).to(self.device)
        self.ref_net: OC2Net | None = None

        # 拆成 3 个参数组：backbone / policy_head / value_head，支持差分学习率与 value 预热
        self._bb_params = list(self.net.backbone.parameters())
        self._pol_params = list(self.net.policy_head.parameters())
        self._val_params = list(self.net.value_head.parameters())
        param_groups = [
            {"params": self._bb_params, "lr": cfg.lr * cfg.backbone_lr_scale, "name": "backbone"},
            {"params": self._pol_params, "lr": cfg.lr, "name": "policy"},
            {"params": self._val_params, "lr": cfg.lr, "name": "value"},
        ]
        self.opt = torch.optim.Adam(param_groups, lr=cfg.lr, eps=1e-5)
        self.global_step = 0
        self.updates = 0
        self.best_ep_score = -float("inf")

        if resume is not None:
            self._load(resume)
        elif init_bc is not None:
            self._load_init_bc(init_bc)
        elif init_backbone is not None:
            self._load_init_backbone(init_backbone)
        self.net.eval()

        self.ep_scores: deque[float] = deque(maxlen=20)   # 真实分数（不含塑形），不缩放
        self.ep_lengths: deque[int] = deque(maxlen=20)
        # 每局的 Φ 平均值、最高值（最远做到哪一步）、着火的步数占比
        self.ep_phi_mean: deque[float] = deque(maxlen=20)
        self.ep_phi_max: deque[float] = deque(maxlen=20)
        self.ep_fire_frac: deque[float] = deque(maxlen=20)
        self.episodes = 0

    def _load_init_bc(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        sd = ckpt.get("model_state_dict") or ckpt["net"]
        self.net.load_state_dict(sd, strict=True)
        if self.cfg.bc_kl_coef > 0.0:
            self.ref_net = copy.deepcopy(self.net).to(self.device)
            self.ref_net.eval()
            for p in self.ref_net.parameters():
                p.requires_grad_(False)
        print(
            f"initialized OC2Net from BC checkpoint {path} "
            f"(value_warmup={self.cfg.value_warmup_updates}, bc_kl_coef={self.cfg.bc_kl_coef}, "
            f"bb_lr_scale={self.cfg.backbone_lr_scale})"
        )

    def _load_init_backbone(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.backbone.load_state_dict(_extract_backbone_state(ckpt), strict=True)
        print(f"initialized OC2Backbone from {path} (bb_lr_scale={self.cfg.backbone_lr_scale})")

    def _current_bc_kl_coef(self) -> float:
        coef = self.cfg.bc_kl_coef
        if coef <= 0.0 or self.ref_net is None:
            return 0.0
        if self.cfg.bc_kl_decay_steps > 0:
            frac = max(0.0, 1.0 - self.global_step / float(self.cfg.bc_kl_decay_steps))
            return coef * frac
        return coef

    # ---------- 主循环 ----------

    def train(self) -> None:
        cfg, envs, n = self.cfg, self.envs, self.n_envs
        if self.global_step >= cfg.total_steps:
            # 继续训练时 total_steps 是整个训练的总目标，不是“再跑多少步”
            print(f"already at step {self.global_step} >= total_steps {cfg.total_steps}: nothing to do. "
                  f"To keep training, pass a larger --total-steps, e.g. --total-steps {self.global_step + 1_000_000}")
            return
        buf = Rollout(cfg.rollout_steps, n, envs.single_observation_space, envs.single_action_space.shape[0])
        obs, info = envs.reset(seed=cfg.seed)
        next_done = np.zeros(n, dtype=np.float32)
        ep_score = np.zeros(n)
        ep_len = np.zeros(n, dtype=np.int64)
        ep_phi_sum = np.zeros(n)
        ep_phi_max = _info_array(info, "potential", n)
        ep_fire_steps = np.zeros(n, dtype=np.int64)
        obs_valid = _info_array(info, "placeholder", n) == 0  # 当前观测是不是真实的（加载中、掉线时是占位数据）

        try:
            while self.global_step < cfg.total_steps:
                if self.recording:
                    # 子进程里的录制层拿不到训练进度，每次 rollout 推一次（一次进程间通信）
                    envs.set_attr("live_meta", {"trainStep": self.global_step, "update": self.updates})
                t0 = time.perf_counter()
                rollout_phi_max = -float("inf")
                for t in range(cfg.rollout_steps):
                    for k in buf.obs:
                        buf.obs[k][t] = obs[k]
                    buf.dones[t] = next_done
                    with torch.no_grad():
                        action, log_prob, _, value = self.net.act(stacked_to_tensors(obs, self.device))
                    a = action.cpu().numpy()
                    obs, reward, terminated, truncated, info = envs.step(a)
                    ended = terminated | truncated
                    # 这一步有效：执行前的观测是真实的，执行时也没掉线
                    failed = _last_step_info(info, ended, "placeholder") > 0
                    valid = obs_valid & ~failed
                    self.global_step += int(valid.sum())

                    # 这一步的统计（结束的环境从 final_info 取，顶层 info 已经是新一局的了）
                    phi = _last_step_info(info, ended, "potential")
                    ep_score += _last_step_info(info, ended, "score_reward")
                    ep_phi_sum += phi
                    ep_phi_max = np.maximum(ep_phi_max, phi)
                    ep_fire_steps += _last_step_info(info, ended, "fires") > 0
                    ep_len += 1
                    if valid.any():
                        rollout_phi_max = max(rollout_phi_max, float(phi[valid].max()))

                    r = reward.astype(np.float32) * cfg.reward_scale
                    cut = truncated & ~terminated & valid  # 真正的截断（掉线时的截断不算）
                    if cut.any():
                        # 截断不是真的结束：把后面的回报用最后一帧的价值估计补上
                        idx = np.flatnonzero(cut)
                        with torch.no_grad():
                            _, v_final = self.net(to_tensors([info["final_obs"][i] for i in idx], self.device))
                        r[idx] += cfg.gamma * v_final.cpu().numpy()

                    buf.actions[t] = a
                    buf.log_probs[t] = log_prob.cpu().numpy()
                    buf.values[t] = value.cpu().numpy()
                    buf.rewards[t] = r
                    buf.valid[t] = valid
                    next_done = ended.astype(np.float32)

                    reset_phi = _info_array(info, "potential", n)
                    for i in np.flatnonzero(ended):
                        if valid[i]:  # 掉线打断的回合不完整，不记
                            self._end_episode(i, ep_score[i], int(ep_len[i]), ep_phi_sum[i] / ep_len[i],
                                              ep_phi_max[i], ep_fire_steps[i] / ep_len[i], bool(cut[i]))
                        ep_score[i], ep_len[i], ep_phi_sum[i], ep_fire_steps[i] = 0.0, 0, 0.0, 0
                        ep_phi_max[i] = reset_phi[i]
                    # 下一步的观测：结束的环境看 reset 的结果，其余的这一步没出错就是真实的
                    reset_placeholder = _info_array(info, "placeholder", n) > 0
                    obs_valid = np.where(ended, ~reset_placeholder, ~failed)
                    if not valid.any() and not obs_valid.any():
                        time.sleep(ALL_OFFLINE_SLEEP)  # 所有游戏都离线：等一下，不空转
                rollout_time = time.perf_counter() - t0

                with torch.no_grad():
                    _, v_next = self.net(stacked_to_tensors(obs, self.device))
                adv, returns = buf.advantages(v_next.cpu().numpy(), next_done, cfg.gamma, cfg.gae_lambda)

                n_valid = int(buf.valid.sum())
                if n_valid < cfg.minibatch_size:
                    print(f"only {n_valid} valid samples in this rollout (games loading/offline?), skipping update")
                    continue
                t1 = time.perf_counter()
                stats = self._update(buf, adv, returns)
                self.updates += 1
                self._log(stats, rollout_time, time.perf_counter() - t1, buf, returns, rollout_phi_max)
                if (
                    self.updates > cfg.value_warmup_updates
                    and len(self.ep_scores) >= 4
                    and _mean(self.ep_scores) > self.best_ep_score
                ):
                    self.best_ep_score = _mean(self.ep_scores)
                    self.save(save_best=True)
                if self.updates % cfg.save_every == 0:
                    self.save()
        except KeyboardInterrupt:
            print("interrupted, saving checkpoint")
        finally:
            self.save()

    def _end_episode(self, env_index: int, score: float, length: int, phi_mean: float, phi_max: float,
                     fire_frac: float, truncated: bool) -> None:
        self.ep_scores.append(score)
        self.ep_lengths.append(length)
        self.ep_phi_mean.append(phi_mean)
        self.ep_phi_max.append(phi_max)
        self.ep_fire_frac.append(fire_frac)
        self.episodes += 1
        print(f"  episode {self.episodes} (env {env_index}): score {score:+.0f}, phi mean {phi_mean:.1f} "
              f"max {phi_max:.1f}, fire {fire_frac:.0%}, {length} steps{' (truncated)' if truncated else ''}")

    # ---------- PPO 更新 ----------

    def _update(self, buf: Rollout, adv: np.ndarray, returns: np.ndarray) -> dict[str, float]:
        cfg, dev = self.cfg, self.device
        keep = buf.valid.reshape(-1)
        flat = lambda x: x.reshape(-1, *x.shape[2:])[keep]  # [T, N, ...] → [有效样本数, ...]
        obs = stacked_to_tensors({k: flat(v) for k, v in buf.obs.items()}, dev)
        actions = torch.from_numpy(flat(buf.actions)).to(dev)
        old_log_probs = torch.from_numpy(flat(buf.log_probs)).to(dev)
        adv_t = torch.from_numpy(flat(adv)).to(dev)
        # 在全部有效样本上归一化一次：掉线时样本数不再是小批量的整数倍，最后一个小批量可能
        # 只有 1 个样本，按小批量归一化会除以 NaN 的标准差
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.from_numpy(flat(returns)).to(dev)
        n = len(adv_t)

        in_warmup = self.updates < cfg.value_warmup_updates
        for p in self._bb_params:
            p.requires_grad_(not in_warmup)
        for p in self._pol_params:
            p.requires_grad_(not in_warmup)
        for p in self._val_params:
            p.requires_grad_(True)
        # 预热阶段给 value_head 较大学习率快速拟合 5k+ 分策略的价值；结束后恢复正常学习率
        self.opt.param_groups[0]["lr"] = 0.0 if in_warmup else cfg.lr * cfg.backbone_lr_scale
        self.opt.param_groups[1]["lr"] = 0.0 if in_warmup else cfg.lr
        self.opt.param_groups[2]["lr"] = cfg.value_warmup_lr if in_warmup else cfg.lr

        kl_coef = 0.0 if in_warmup else self._current_bc_kl_coef()
        ref_logits_all: torch.Tensor | None = None
        if kl_coef > 0.0 and self.ref_net is not None:
            chunks = []
            with torch.no_grad():
                for s in range(0, n, cfg.minibatch_size):
                    mb_ref = {k: v[s : s + cfg.minibatch_size] for k, v in obs.items()}
                    rl, _ = self.ref_net(mb_ref)
                    chunks.append(rl)
            ref_logits_all = torch.cat(chunks, dim=0)

        self.net.train()
        sums = {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0, "bc_kl": 0.0}
        count = 0
        kl_stopped = False
        for _ in range(cfg.epochs):
            if kl_stopped:
                break
            for idx in torch.randperm(n, device=dev).split(cfg.minibatch_size):
                mb = {k: v[idx] for k, v in obs.items()}
                if in_warmup:
                    _, value = self.net(mb)
                    v_loss = 0.5 * (value - ret_t[idx]).pow(2).mean()
                    loss = cfg.vf_coef * v_loss
                    self.opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self._val_params, cfg.max_grad_norm)
                    self.opt.step()
                    with torch.no_grad():
                        sums["v_loss"] += v_loss.item()
                    count += 1
                    continue

                logits, value = self.net(mb)
                heads = torch.split(logits, ACTION_SIZES, dim=-1)
                dists = [torch.distributions.Categorical(logits=h) for h in heads]
                acts_mb = actions[idx].view(len(idx), self.n_chefs, len(ACTION_SIZES))
                present = mb["chef_mask"][:, : self.n_chefs]
                new_log_prob = (sum(d.log_prob(acts_mb[..., i]) for i, d in enumerate(dists)) * present).sum(-1)
                entropy = (sum(d.entropy() for d in dists) * present).sum(-1)

                log_ratio = new_log_prob - old_log_probs[idx]
                ratio = log_ratio.exp()
                mb_kl = float(((ratio - 1) - log_ratio).mean().detach().item())
                if cfg.target_kl > 0.0 and count > 0 and mb_kl > 1.5 * cfg.target_kl:
                    kl_stopped = True
                    break

                a = adv_t[idx]
                pg_loss = torch.max(-a * ratio, -a * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                v_loss = 0.5 * (value - ret_t[idx]).pow(2).mean()
                ent = entropy.mean()
                bc_kl = (
                    _policy_kl(logits, ref_logits_all[idx], present)
                    if ref_logits_all is not None
                    else logits.new_tensor(0.0)
                )
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent + kl_coef * bc_kl

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    sums["pg_loss"] += pg_loss.item()
                    sums["v_loss"] += v_loss.item()
                    sums["entropy"] += ent.item()
                    sums["approx_kl"] += mb_kl
                    sums["clip_frac"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
                    sums["bc_kl"] += bc_kl.item()
                count += 1
        self.net.eval()
        out = {k: v / max(count, 1) for k, v in sums.items()}
        out["warmup"] = 1.0 if in_warmup else 0.0
        out["kl_stop"] = 1.0 if kl_stopped else 0.0
        return out

    # ---------- 记录和存档 ----------

    def _log(self, stats: dict[str, float], rollout_time: float, update_time: float,
             buf: Rollout, returns: np.ndarray, rollout_phi_max: float) -> None:
        ret, val = returns[buf.valid], buf.values[buf.valid]
        var = float(np.var(ret))
        explained = float("nan") if var == 0 else 1 - float(np.var(ret - val)) / var
        row = {
            "update": self.updates,
            "step": self.global_step,
            "episodes": self.episodes,
            "ep_score": _mean(self.ep_scores),
            "ep_phi_mean": _mean(self.ep_phi_mean),
            "ep_phi_max": _mean(self.ep_phi_max),
            "ep_fire_frac": _mean(self.ep_fire_frac),
            "rollout_phi_max": rollout_phi_max,
            "ep_len": _mean(self.ep_lengths),
            "steps_per_s": int(buf.valid.sum()) / rollout_time,
            "valid_frac": float(buf.valid.mean()),
            "update_s": update_time,
            "explained_var": explained,
            **stats,
        }
        tag = " [V-WARMUP]" if stats.get("warmup", 0.0) > 0.5 else (" [KL-STOP]" if stats.get("kl_stop", 0.0) > 0.5 else "")
        kl_str = f" bc_kl {stats['bc_kl']:.4f}" if self.ref_net is not None else ""
        print(f"update {row['update']}{tag} step {row['step']}: ep_score {row['ep_score']:+.1f} "
              f"(last {len(self.ep_scores)}), phi mean {row['ep_phi_mean']:.1f} max {row['ep_phi_max']:.1f}, "
              f"fire {row['ep_fire_frac']:.0%}, rollout phi max {rollout_phi_max:.1f}, "
              f"{row['steps_per_s']:.0f} steps/s ({self.n_envs} envs, {row['valid_frac']:.0%} valid), "
              f"update {update_time:.1f}s | "
              f"pg {stats['pg_loss']:+.3f} v {stats['v_loss']:.3f} ent {stats['entropy']:.2f} "
              f"kl {stats['approx_kl']:.4f}{kl_str} clip {stats['clip_frac']:.2f} ev {explained:+.2f}")
        path = self.run_dir / "log.csv"
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def save(self, *, save_best: bool = False) -> Path:
        cfg_dict = dataclasses.asdict(self.cfg)
        cfg_dict["n_chefs"] = self.n_chefs
        if cfg_dict.get("d_ff", 0) <= 0:
            cfg_dict["d_ff"] = 2 * self.cfg.d_model
        state: dict[str, Any] = {
            "net": self.net.state_dict(),
            "model_state_dict": self.net.state_dict(),
            "backbone_state_dict": self.net.backbone.state_dict(),
            "opt": self.opt.state_dict(),
            "config": cfg_dict,
            "n_chefs": self.n_chefs,
            "global_step": self.global_step,
            "updates": self.updates,
            "best_ep_score": self.best_ep_score,
        }
        if self.ref_net is not None:
            state["ref_net"] = self.ref_net.state_dict()
        if save_best:
            best_path = self.run_dir / "best.pt"
            torch.save(state, best_path)
            return best_path
        path = self.run_dir / f"ckpt_{self.updates:05d}.pt"
        torch.save(state, path)
        torch.save(state, self.run_dir / "latest.pt")
        return path

    def _load(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(state["net"])
        self.opt.load_state_dict(state["opt"])
        self.global_step = state["global_step"]
        self.updates = state["updates"]
        self.best_ep_score = float(state.get("best_ep_score", -float("inf")))
        if "ref_net" in state and self.cfg.bc_kl_coef > 0.0:
            self.ref_net = copy.deepcopy(self.net).to(self.device)
            self.ref_net.load_state_dict(state["ref_net"])
            self.ref_net.eval()
            for p in self.ref_net.parameters():
                p.requires_grad_(False)
        print(f"resumed from {path} (update {self.updates}, step {self.global_step})")


def _mean(values) -> float:
    return float(np.mean(values)) if values else float("nan")
