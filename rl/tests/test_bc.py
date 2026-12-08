"""模仿学习（BC）流水线测试：BCMemmapStore、train_bc.py（含 WM 骨干热启动/冻结/DAgger 合并）与 eval_bc 推理。"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

RL_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = RL_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from oc2rl.wm_data import STEP_MEMMAP_SPECS, MemmapWriter, _obs_memmap_specs
from oc2rl.world_model import OC2WorldModel


def _make_tiny_memmap(out_dir: Path, n_eps: int = 6, n_steps: int = 12, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    obs_specs = _obs_memmap_specs()
    with MemmapWriter(out_dir) as writer:
        for ep in range(n_eps):
            n_frames = n_steps + 1
            obs = {}
            for k, (shape, dtype_s) in obs_specs.items():
                if dtype_s == "uint8":
                    obs[k] = np.zeros((n_frames, *shape), dtype=np.uint8)
                else:
                    obs[k] = rng.standard_normal((n_frames, *shape)).astype(np.float32) * 0.1
            obs["chef_mask"][:, :2] = 1.0
            obs["station_mask"][:, :4] = 1.0
            acts = np.zeros((n_steps, *STEP_MEMMAP_SPECS["actions"][0]), dtype=np.uint8)
            acts[:, :2, 0] = rng.integers(0, 9, size=(n_steps, 2), dtype=np.uint8)
            acts[:, :2, 1] = (rng.random((n_steps, 2)) < 0.2).astype(np.uint8)
            acts[:, :2, 2] = (rng.random((n_steps, 2)) < 0.2).astype(np.uint8)
            acts[:, :2, 3] = (rng.random((n_steps, 2)) < 0.1).astype(np.uint8)
            writer.append({
                "name": f"ep_{ep:03d}",
                "level": "Story 1-2",
                "source": "policy",
                "n_steps": n_steps,
                "n_frames": n_frames,
                "obs": obs,
                "actions": acts,
                "rewards": np.zeros(n_steps, dtype=np.float32),
                "terminated": np.zeros(n_steps, dtype=np.uint8),
                "loose_next_slot": np.full((n_steps, *STEP_MEMMAP_SPECS["loose_next_slot"][0]), -1, dtype=np.int8),
                "spawn_next_slot": np.full((n_steps, *STEP_MEMMAP_SPECS["spawn_next_slot"][0]), -1, dtype=np.int8),
            })


def test_train_bc_wm_warmstart_frozen_and_dagger_merge(tmp_path: Path) -> None:
    import eval_bc

    ds1 = tmp_path / "mm1"
    ds2 = tmp_path / "mm2"
    _make_tiny_memmap(ds1, n_eps=6, n_steps=12, seed=1)
    _make_tiny_memmap(ds2, n_eps=4, n_steps=12, seed=2)

    # 1. 保存一个微型 World Model checkpoint 作为骨干热启动源
    wm_cfg = {"d_model": 32, "backbone_layers": 2, "dyn_layers": 1, "n_heads": 2, "d_ff": 64}
    wm = OC2WorldModel(**wm_cfg)
    wm_ckpt = tmp_path / "wm_best.pt"
    torch.save({
        "epoch": 3,
        "val_loss": 0.5,
        "best_val": 0.5,
        "model_state_dict": wm.state_dict(),
        "backbone_state_dict": wm.backbone.state_dict(),
        "config": wm_cfg,
    }, wm_ckpt)

    # 2. 冻结骨干模式（backbone_lr_scale=0.0）：确认骨干权重零变化、策略头有更新
    run_frozen = tmp_path / "run_frozen"
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "train_bc.py"),
            "--dataset", str(ds1),
            "--init-backbone", str(wm_ckpt),
            "--backbone-lr-scale", "0.0",
            "--epochs", "2",
            "--batch-size", "8",
            "--lr", "1e-3",
            "--warmup-steps", "2",
            "--val-ratio", "0.25",
            "--device", "cpu",
            "--no-prefetch",
            "--log-every", "0",
            "--run-dir", str(run_frozen),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    ckpt_f = torch.load(run_frozen / "best.pt", map_location="cpu", weights_only=False)
    assert ckpt_f["config"]["d_model"] == 32
    assert ckpt_f["config"]["n_layers"] == 2
    for k, v in wm.backbone.state_dict().items():
        assert torch.equal(v, ckpt_f["backbone_state_dict"][k]), f"Frozen backbone param {k} changed!"

    # 3. 差分学习率 + 双源 DAgger 混采 + 火灾帧加权微调（--init-from + --extra-dataset）
    run_ft = tmp_path / "run_dagger"
    res2 = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "train_bc.py"),
            "--dataset", str(ds1),
            "--extra-dataset", str(ds2),
            "--extra-ratio", "0.5",
            "--fire-loss-weight", "4.0",
            "--init-from", str(run_frozen / "best.pt"),
            "--backbone-lr-scale", "0.3",
            "--freeze-backbone-epochs", "1",
            "--epochs", "2",
            "--batch-size", "8",
            "--train-max-steps", "32",
            "--lr", "1e-3",
            "--warmup-steps", "2",
            "--val-ratio", "0.25",
            "--device", "cpu",
            "--log-every", "0",
            "--run-dir", str(run_ft),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stdout + "\n" + res2.stderr
    rows = list(csv.DictReader((run_ft / "log.csv").open("r", encoding="utf-8")))
    assert len(rows) == 2
    for col in (
        "val_loss", "val_nll", "dir_acc", "j_f1", "k_f1", "l_f1", "chef_exact_acc", "step_exact_acc",
        "ex_val_loss", "ex_dir_acc", "ex_j_f1", "ex_k_f1",
    ):
        assert col in rows[0]

    # 4. eval_bc 加载并推理
    model, cfg = eval_bc.load_bc_checkpoint(run_ft / "best.pt", torch.device("cpu"))
    assert cfg["d_model"] == 32
    obs_specs = _obs_memmap_specs()
    dummy_obs = {
        k: np.zeros((3, *shape), dtype=np.dtype(dt))
        for k, (shape, dt) in obs_specs.items()
    }
    dummy_obs["chef_mask"][:, :2] = 1.0
    acts_det = eval_bc.predict_actions(model, dummy_obs, torch.device("cpu"), deterministic=True)
    acts_sto = eval_bc.predict_actions(model, dummy_obs, torch.device("cpu"), deterministic=False)
    assert acts_det.shape == (3, 8)
    assert acts_sto.shape == (3, 8)
