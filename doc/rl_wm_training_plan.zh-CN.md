# Overcooked! 2 离线 World Model 训练与实验计划

本文档是一份面向独立 GPU 服务器的分阶段实验执行计划，目标是在控制变量的条件下系统比较不同网络结构与训练配置，选出单步预测精度高、泛化稳定且适合迁移至强化学习策略网络（`OC2Net.backbone`）的最终模型。

操作细则与全量参数说明请配合阅读：[rl_world_model.zh-CN.md](rl_world_model.zh-CN.md)。

---

## 1. 训练目标与验收口径

本次实验计划完成后，预期交付：
1. **结构选型结论**：明确注意力头数、编码主干深度、动态模型深度与隐层宽度对单步预测质量的影响。
2. **最终权重产物**：
   - `best.pt`（含 `model_state_dict` 与可直接加载到 `OC2Net.backbone` 的 `backbone_state_dict`）；
   - 完整的实验记录表与各组 `log.csv` 汇总对比。
3. **核心评估指标（按优先级）**：
   - **交互规则掌握度**：`cChg`（厨师手持物品变化步命中率）、`sChg`（工作台物品变化步命中率）；
   - **几何与稀疏动作**：`jkF1`（J/K 目标边 F1）、`spF1`（厨师丢/扔出新散放物品 F1）；
   - **连续物理动力学**：`posMAE`（厨师位置误差，单位：格）、`velMAE`（厨师速度误差）；
   - **奖励与泛化**：`reward_nz_mae`（非零奖励步 MAE）、`val_total` 及与 `train_total` 的过拟合差距。

---

## 2. 实验基准约束（跨组公平性）

在 Phase 1 与 Phase 2 的所有结构对比实验中，**强制保持以下条件完全一致**：

| 约束项 | 固定取值 | 原因 |
|---|---|---|
| 数据集缓存 | 同一份 `--cache ~/oc2_wm/cache/wm_cache.pt` | 确保所有实验使用完全相同的录像与编码版本 |
| 划分与随机种子 | `--val-ratio 0.15 --seed 0` | 确保所有实验的训练集/验证集对局完全一致（按关卡分层、整局无泄露） |
| 训练轮数 | `--epochs 50` | `CosineAnnealingLR` 依赖 `T_max=epochs`，必须一致才能横向对比 |
| 批大小 | `--batch-size 256`（显存不足时全组统一改为 `128`） | 保持每 epoch 梯度步数一致 |
| 损失权重 | 默认 `LossConfig()` | 结构实验阶段不改损失权重，避免与结构收益混淆 |

---

## 3. 分阶段执行计划

### Phase 0：环境核对、数据缓存与冒烟验证（约 5 分钟）

**目标**：确认 GPU 环境、数据总量与关卡分布无误，锁定后续所有实验共用的 `wm_cache.pt`。

1. 验证 CUDA 与包导入：
   ```bash
   cd ~/oc2_wm/rl
   python -c "import torch, oc2rl; print(torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
   ```
2. 首次编码并生成锁定缓存，同时核对加载出的局数与步数：
   ```bash
   python -c "
   from pathlib import Path
   from collections import Counter
   from oc2rl.wm_data import load_encoded_episodes, split_episodes
   eps = load_encoded_episodes([Path('~/oc2_wm/recordings').expanduser()], cache_path=Path('~/oc2_wm/cache/wm_cache.pt').expanduser())
   tr, va = split_episodes(eps, val_ratio=0.15, seed=0)
   print('total:', len(eps), 'eps,', sum(e.n_steps for e in eps), 'steps')
   print('by level:', Counter(e.level for e in eps))
   print('by source:', Counter(e.source for e in eps))
   print('split -> train:', len(tr), 'eps,', sum(e.n_steps for e in tr), 'steps | val:', len(va), 'eps,', sum(e.n_steps for e in va), 'steps')
   "
   ```
   > 若已在本地生成并上传 `wm_cache.pt`，把 `load_encoded_episodes([], cache_path=...)` 直接指向该文件即可核对统计。
3. 4 局 2 epoch 冒烟测试（确认读写权限、显存与落盘正常）：
   ```bash
   python scripts/train_wm.py \
       --cache ~/oc2_wm/cache/wm_cache.pt \
       --max-episodes 4 --epochs 2 --batch-size 128 \
       --run-dir runs/wm_P0_smoke
   ```
4. **通过标准**：无报错、`val_total` 第 2 轮明显低于第 1 轮、`runs/wm_P0_smoke/best.pt` 正常生成。

---

### Phase 1：同宽度（`d_model=128`）核心结构消融（4 组）

**目标**：在轻量宽度下先搞清楚两个核心问题：
1. 注意力头数 `4 → 8` 是否带来无痛增益（E1 vs E0）？
2. 同等参数量下，加深 `OC2Dynamics`（E2）还是加深 `OC2Backbone`（E3）更有效？

| 实验 ID | `d-model` | `bb-layers` | `dyn-layers` | `n-heads` | `d-ff` | Backbone 参数量 | WM 总参数量 | `lr` / `wd` | 关注点 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **E0** | 128 | 4 | 2 | 4 | 256 | 0.00069B | 0.00153B | `3e-4` / `1e-4` | 基准线 |
| **E1** | 128 | 4 | 2 | **8** | 256 | 0.00069B | 0.00153B | `3e-4` / `1e-4` | 几乎零增参（+0.000001B），测 8 头分工收益 |
| **E2** | 128 | 4 | **4** | 4 | 256 | 0.00069B | 0.00179B | `3e-4` / `1e-4` | 轻主干 + 深动态模型 |
| **E3** | 128 | **6** | 2 | 4 | 256 | 0.00096B | 0.00179B | `3e-4` / `1e-4` | 深主干 + 浅动态模型（与 E2 等参） |

执行命令（多卡可分别加 `CUDA_VISIBLE_DEVICES=0/1/2/3` 并行）：

```bash
CACHE=~/oc2_wm/cache/wm_cache.pt

python scripts/train_wm.py --cache $CACHE --epochs 50 --batch-size 256 --seed 0 --lr 3e-4 --weight-decay 1e-4 \
    --d-model 128 --backbone-layers 4 --dyn-layers 2 --n-heads 4 --d-ff 256 --run-dir runs/wm_E0_base

python scripts/train_wm.py --cache $CACHE --epochs 50 --batch-size 256 --seed 0 --lr 3e-4 --weight-decay 1e-4 \
    --d-model 128 --backbone-layers 4 --dyn-layers 2 --n-heads 8 --d-ff 256 --run-dir runs/wm_E1_h8

python scripts/train_wm.py --cache $CACHE --epochs 50 --batch-size 256 --seed 0 --lr 3e-4 --weight-decay 1e-4 \
    --d-model 128 --backbone-layers 4 --dyn-layers 4 --n-heads 4 --d-ff 256 --run-dir runs/wm_E2_dyn4

python scripts/train_wm.py --cache $CACHE --epochs 50 --batch-size 256 --seed 0 --lr 3e-4 --weight-decay 1e-4 \
    --d-model 128 --backbone-layers 6 --dyn-layers 2 --n-heads 4 --d-ff 256 --run-dir runs/wm_E3_bb6
```

**Phase 1 复盘决策**：
- 记录 `E1` 与 `E0` 的对比：若 `E1` 更好或持平，后续优先采用更多注意力头。
- 记录 `E2` 与 `E3` 的对比：判断算力预算应优先倾斜给 `dyn-layers` 还是 `backbone-layers`。

---

### Phase 2：容量扩展与宽/深权衡（3~4 组）

**目标**：测试更大容量是否进一步抬升 `cChg`、`sChg`、`jkF1`、`spF1`，并找出当前数据规模下的过拟合拐点。

| 实验 ID | `d-model` | `bb-layers` | `dyn-layers` | `n-heads` | `d-ff` | Backbone 参数量 | WM 总参数量 | `lr` / `wd` | 关注点 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **E4** | **192** | 4 | 2 | **6** | **384** | 0.00152B | 0.00317B | `2e-4` / `3e-4` | 1.5x 宽度甜点候选 |
| **E5** | **256** | 4 | 2 | **8** | **512** | 0.00269B | 0.00541B | `2e-4` / `1e-3` | 2x 宽度容量上限（加权衰减防过拟合） |
| **E6** | 128 | 4 | 2 | 4 | **512** | 0.00095B | 0.00192B | `3e-4` / `3e-4` | 只扩 FFN 不扩注意力和解码头，测低过拟合扩容 |
| **E7（可选组合）** | 取 Phase 1/2 胜出宽度 | 取 Phase 1 胜出层数 | 取 Phase 1 胜出层数 | 取胜出头数 | `2*d` | 视组合而定 | 视组合而定 | 按宽度匹配 | 把 Phase 1 最优深度/头数与 Phase 2 最优宽度合并验证 |

执行命令：

```bash
CACHE=~/oc2_wm/cache/wm_cache.pt

python scripts/train_wm.py --cache $CACHE --epochs 50 --batch-size 256 --seed 0 --lr 2e-4 --weight-decay 3e-4 \
    --d-model 192 --backbone-layers 4 --dyn-layers 2 --n-heads 6 --d-ff 384 --run-dir runs/wm_E4_d192

python scripts/train_wm.py --cache $CACHE --epochs 50 --batch-size 256 --seed 0 --lr 2e-4 --weight-decay 1e-3 \
    --d-model 256 --backbone-layers 4 --dyn-layers 2 --n-heads 8 --d-ff 512 --run-dir runs/wm_E5_d256

python scripts/train_wm.py --cache $CACHE --epochs 50 --batch-size 256 --seed 0 --lr 3e-4 --weight-decay 3e-4 \
    --d-model 128 --backbone-layers 4 --dyn-layers 2 --n-heads 4 --d-ff 512 --run-dir runs/wm_E6_ff512
```

> **提示**：如已新增大量录像（如 20 万步以上），可追加 **E8 Large**（`--d-model 256 --backbone-layers 6 --dyn-layers 3 --n-heads 8 --d-ff 512 --lr 1.5e-4 --weight-decay 1e-3`，总参 `0.00699B`）。

---

### Phase 3：最优结构下的损失权重定向调优（2~3 组，按需执行）

**目标**：锁定 Phase 1–2 选出的最优网络结构，仅根据验证集短板调整 `rl/scripts/train_wm.py` 第 219 行的 `LossConfig(...)`（不需要每次都改全部权重，只针对最弱指标开实验）。

| 观察到的验证集短板 | 建议开的实验配置（`LossConfig` 改动） | 实验命名建议 |
|---|---|---|
| `cChg` 或 `sChg` 偏低（变化步物品预测经常沿用上一帧） | `LossConfig(change_weight=10.0, w_station=2.0)` | `runs/wm_L1_chg10` |
| `spF1` 偏低或 `jkF1` 召回偏低 | `LossConfig(spawn_pos_weight=20.0, edge_pos_weight=15.0)` | `runs/wm_L2_sparse` |
| `reward_nz_mae` 偏大（交单/过期得分拟合不准） | `LossConfig(reward_nonzero_weight=25.0, w_reward=2.0)` | `runs/wm_L3_rew` |

> **注意**：改动 `LossConfig` 后，各组的 `val_total` 标尺不再相同，**严禁直接比较不同 `LossConfig` 之间的 `val_total`**，必须统一用物理指标（`posMAE`、`velMAE`、`cChg`、`sChg`、`jkF1`、`spF1`、`reward_nz_mae`）横向比较。

---

### Phase 4：最终定型、权重校验与迁回本地

1. 选出最终胜出的实验（若服务于后续 PPO，同等指标下优先选 `backbone` 更轻的组合，例如 `d=128/192, bb=4`）。
2. 如最优实验在 50 epoch 结束时 `val_total` 仍在稳步下降，可用相同结构跑一轮加长退火（如 `--epochs 80`，输出到 `runs/wm_final`）。
3. 在服务器端下载 `best.pt`、`config.json`、`log.csv` 回本地，并在本地执行无损迁移校验：
   ```powershell
   cd rl
   .\.venv\Scripts\python.exe -c "
   import torch
   from oc2rl import OC2Net, OC2WorldModel
   ckpt = torch.load('runs/wm_final/best.pt', map_location='cpu', weights_only=False)
   cfg = ckpt['config']
   wm = OC2WorldModel(d_model=cfg['d_model'], backbone_layers=cfg['backbone_layers'], dyn_layers=cfg['dyn_layers'], n_heads=cfg['n_heads'], d_ff=cfg['d_ff'])
   print('WM load:', wm.load_state_dict(ckpt['model_state_dict'], strict=True))
   net = OC2Net(d_model=cfg['d_model'], n_layers=cfg['backbone_layers'], n_heads=cfg['n_heads'], d_ff=cfg['d_ff'])
   print('OC2Net backbone load:', net.backbone.load_state_dict(ckpt['backbone_state_dict'], strict=True))
   "
   ```

---

## 4. 一键汇总对比脚本

跑完若干组实验后，在 `rl/` 目录下直接运行下面命令，会自动扫描所有 `runs/wm_*/log.csv`，取出每组 `val_total` 最低的 epoch 并按验证集表现排序打印：

```bash
python -c "
import csv, json
from pathlib import Path

rows = []
for run in sorted(Path('runs').glob('wm_*')):
    log_p, cfg_p = run / 'log.csv', run / 'config.json'
    if not log_p.is_file():
        continue
    with log_p.open(encoding='utf-8') as f:
        data = list(csv.DictReader(f))
    if not data:
        continue
    best = min(data, key=lambda r: float(r.get('val_total', r['train_total'])))
    cfg = json.loads(cfg_p.read_text(encoding='utf-8')) if cfg_p.is_file() else {}
    rows.append((float(best.get('val_total', best['train_total'])), run.name, cfg, best))

rows.sort(key=lambda x: x[0])
hdr = f'{\"Run\":18s} {\"Arch(d/b/dy/h/ff)\":18s} {\"Ep\":>3s} {\"TrLoss\":>7s} {\"VaLoss\":>7s} {\"posMAE\":>6s} {\"velMAE\":>6s} {\"cChg\":>6s} {\"sChg\":>6s} {\"jkF1\":>6s} {\"spF1\":>6s} {\"rNZ\":>6s}'
print(hdr)
print('-' * len(hdr))
for _, name, cfg, b in rows:
    arch = f\"{cfg.get('d_model','?')}/{cfg.get('backbone_layers','?')}/{cfg.get('dyn_layers','?')}/{cfg.get('n_heads','?')}/{cfg.get('d_ff','?')}\"
    def fmt(k, pct=False):
        v = float(b.get(k, 'nan'))
        return '   nan' if v != v else (f'{v*100:5.1f}%' if pct else f'{v:6.3f}')
    print(f\"{name:18s} {arch:18s} {int(b['epoch']):3d} {float(b['train_total']):7.4f} {float(b.get('val_total', 'nan')):7.4f} {fmt('chef_pos_mae')} {fmt('chef_vel_mae')} {fmt('chef_item_chg_acc', True)} {fmt('st_item_chg_acc', True)} {fmt('jk_f1', True)} {fmt('spawn_f1', True)} {fmt('reward_nz_mae')}\")
"
```

---

## 5. 异常现象与决策分支（IF-THEN 指南）

| 实验现象 | 原因判断 | 下一步行动 |
|---|---|---|
| `train_total` 持续骤降，但 `val_total` 在 15~25 epoch 后回升 | 模型相对当前数据量过拟合 | 1. 提高 `--weight-decay`（`1e-4 → 1e-3 ~ 3e-3`）；<br>2. 退回更紧凑结构（`d=128` 或 `d=192`）；<br>3. 优先扩充多样录像（尤其是人类高分操作与不同关卡）。 |
| `train_total` 与 `val_total` 在 50 epoch 仍同步明显下降 | 尚未收敛充分 | 提高 `--epochs` 到 `80~100`，或把 `--lr` 略升至 `5e-4`。 |
| `E2 (bb=4, dyn=4)` 明显优于 `E3 (bb=6, dyn=2)` | 动作后的多跳交互推理是主要瓶颈 | 保持 `bb=4`（利好后续 PPO 推理速度），在 `dyn=3~4` 上组合最佳头数/宽度。 |
| `E3 (bb=6, dyn=2)` 明显优于 `E2 (bb=4, dyn=4)` | 当前帧局面表征深度不足 | 将主干加到 `bb=6`，后续迁移至 `OC2Net` 时同步设 `n_layers=6`。 |
| `posMAE` 很小，但 `cChg`/`sChg` 停在低位 | 模型靠“预测物品不变”拉低了整体损失 | 进入 Phase 3 提高 `change_weight`（`5.0 → 10.0`），并检查录像中有效交互/做菜步占比是否过低（如随机策略录像过多）。 |
| `reward_nz_mae` 很大或为 `NaN` | 录像中交单/过期样本极稀缺（验证集甚至没有非零奖励步） | 补充人类游玩或更高水平策略的录像，再进入 Phase 3 提高 `reward_nonzero_weight`。 |

---

## 6. 实验结果登记表（可直接填写）

| 实验 ID | 日期 | 数据规模（局 / 步） | 结构 (`d/bb/dyn/h/ff`) | `lr` / `wd` | Best Ep | `train_total` | `val_total` | `posMAE` | `velMAE` | `cChg` | `sChg` | `jkF1` | `spF1` | `rNZ_MAE` | 备注与结论 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E0_base | | | 128/4/2/4/256 | 3e-4 / 1e-4 | | | | | | | | | | | |
| E1_h8 | | | 128/4/2/8/256 | 3e-4 / 1e-4 | | | | | | | | | | | |
| E2_dyn4 | | | 128/4/4/4/256 | 3e-4 / 1e-4 | | | | | | | | | | | |
| E3_bb6 | | | 128/6/2/4/256 | 3e-4 / 1e-4 | | | | | | | | | | | |
| E4_d192 | | | 192/4/2/6/384 | 2e-4 / 3e-4 | | | | | | | | | | | |
| E5_d256 | | | 256/4/2/8/512 | 2e-4 / 1e-3 | | | | | | | | | | | |
| E6_ff512 | | | 128/4/2/4/512 | 3e-4 / 3e-4 | | | | | | | | | | | |
| E7_combo | | | | | | | | | | | | | | | |
| L1 / L2 / L3 | | | | | | | | | | | | | | | |
| **wm_final** | | | | | | | | | | | | | | | |
