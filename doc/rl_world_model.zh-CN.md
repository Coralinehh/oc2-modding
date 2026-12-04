# Overcooked! 2 离线 World Model 训练指南

本文说明如何在独立 GPU 服务器上部署并离线训练单步 World Model（`OC2WorldModel`），以及如何修改各个训练、网络结构与损失权重参数。

相关源码与文档：
- 模型定义：`rl/src/oc2rl/world_model.py`、`rl/src/oc2rl/model.py`、`rl/src/oc2rl/schema.py`
- 离线数据加载与跨帧对齐：`rl/src/oc2rl/wm_data.py`
- 训练入口脚本：`rl/scripts/train_wm.py`
- 观测编码与录制格式：`doc/rl_obs_encoding.zh-CN.md`、`doc/rl_recording.zh-CN.md`

---

## 1. 训练流程概览

单步 World Model 由三部分组成：
1. **`OC2Backbone`**（共享编码主干）：将当前帧观测 $O_t$ 编码为 123 个实体/读出 token 隐状态，同时输出补位掩码 `pad`、J/K 关系偏置矩阵 `rel` 与空间相对坐标 `delta`。
2. **`OC2Dynamics`**（潜空间单步动态模型）：将厨师动作 `actions_onehot [B, 4, 12]` 经共享映射后以加性融合注入有效厨师 token，复用 `BiasedTransformer` 预测跨步隐状态残差 $h_{t+1} = h_t + \Delta h$。
3. **`OC2Decoder`**（多实体解码头）：从 $h_{t+1}$ 预测下一帧全局、订单、厨师、工作台、散放物品、厨师新释放散放物品（`spawn`）、J/K 目标边（`EdgeHead`）以及单步奖励与回合终止标记。

训练完成后，checkpoint（`best.pt` / `latest.pt`）同时保存：
- `model_state_dict`：完整 `OC2WorldModel` 权重（可用于评估或单步推演 `predict_next()`）。
- `backbone_state_dict`：独立的 `OC2Backbone` 权重，可直接 `strict=True` 加载到强化学习策略网络 `OC2Net.backbone` 中作为预训练初始化。

---

## 2. 在独立 GPU 服务器上部署

训练完全离线，**不需要游戏本体，也不需要 Unity/BepInEx 环境**，只需要仓库中的 `rl/` 目录和录像数据（或预编码缓存文件）。

### 2.1 同步代码到服务器

只需同步 `rl/` 目录即可（例如使用 `git clone`、`rsync` 或 `scp`）：

```bash
# 示例：从本地推送代码目录（排除本地虚拟环境、运行输出与录像）
rsync -avz --exclude '.venv' --exclude 'runs' --exclude 'recordings' --exclude '__pycache__' \
    rl/ user@gpu-server:~/oc2_wm/rl/
```

### 2.2 配置 Python 环境

根据服务器已有环境，二选一即可：

**方式 A：服务器已有 PyTorch + CUDA 环境（推荐，最适合 Linux GPU 服务器）**

`rl/pyproject.toml` 为本地 Windows 开发环境锁定了较新的 Python 与 CUDA 源；在已有 PyTorch（建议 Python >= 3.10，PyTorch >= 2.1）的 conda / venv 环境中，可直接安装其余依赖并以可编辑模式挂载 `oc2rl`：

```bash
cd ~/oc2_wm/rl
pip install numpy gymnasium
pip install -e . --no-deps
```

**方式 B：使用 `uv` 全新创建环境**

如果服务器 Python 与 CUDA 版本与 `pyproject.toml` 一致，可直接执行：

```bash
cd ~/oc2_wm/rl
uv sync
```

验证安装与 GPU 可见性：

```bash
python -c "import torch, oc2rl; print(torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

### 2.3 准备录像数据（两种传输方式）

#### 方式 1：本地先生成单文件缓存，再上传到服务器（推荐）

录像原始文件为大量小目录（每个对局含 `meta.json` + `steps.jsonl.gz`）。如果网络传输碎文件较慢，可以先在本地用一次预处理生成单个 `.pt` 缓存文件，然后只把这一个文件传到 GPU 服务器：

```powershell
# 在本地 Windows 的 rl\ 目录下生成全量预编码缓存
.\.venv\Scripts\python.exe -c "from pathlib import Path; from oc2rl.wm_data import load_encoded_episodes; from scripts.train_wm import default_recording_roots; eps = load_encoded_episodes(default_recording_roots(), cache_path=Path('runs/wm_cache.pt')); print('cached episodes:', len(eps))"
```

上传 `rl/runs/wm_cache.pt` 到服务器后，服务器端无需原始录像目录，直接通过 `--cache` 即可启动训练：

```bash
python scripts/train_wm.py --cache ~/oc2_wm/data/wm_cache.pt --epochs 40 --batch-size 256
```

> **注意**：`--cache` 文件一旦存在，脚本会直接读取缓存而不再重新扫描录像目录。当你新增了录像，或修改了 `schema.py` / `encoder.py` 的编码字段后，必须删除旧的 `.pt` 缓存文件（或更换缓存文件名）再重新生成。

#### 方式 2：直接同步录像目录到服务器

把本地所有录像目录上传到服务器（例如 `~/oc2_wm/recordings/`，支持嵌套子目录，脚本会自动递归查找含 `steps.jsonl(.gz)` 的对局目录）：

```bash
# 本地同步本仓库录像与人类录制目录（按需替换路径）
rsync -avz rl/recordings/ user@gpu-server:~/oc2_wm/recordings/repo/
rsync -avz rl/runs/*/recordings/ user@gpu-server:~/oc2_wm/recordings/runs/
```

服务器端首次训练时同时传入 `--recordings` 和 `--cache`（首次自动编码并落盘缓存，后续实验秒加载）：

```bash
python scripts/train_wm.py \
    --recordings ~/oc2_wm/recordings \
    --cache ~/oc2_wm/cache/wm_cache.pt \
    --epochs 40 \
    --batch-size 256
```

---

## 3. 启动训练与常用命令

### 3.1 快速冒烟测试（确认环境与数据正常）

```bash
cd ~/oc2_wm/rl
python scripts/train_wm.py \
    --recordings ~/oc2_wm/recordings \
    --max-episodes 4 \
    --epochs 2 \
    --batch-size 128 \
    --run-dir runs/wm_smoke
```

### 3.2 标准全量训练（单卡）

```bash
cd ~/oc2_wm/rl
CUDA_VISIBLE_DEVICES=0 python scripts/train_wm.py \
    --cache ~/oc2_wm/cache/wm_cache.pt \
    --epochs 50 \
    --batch-size 256 \
    --lr 3e-4 \
    --run-dir runs/wm_d128_b4_d2
```

### 3.3 后台长训（断网不中断）

推荐使用 `tmux` 或 `nohup`：

```bash
nohup env CUDA_VISIBLE_DEVICES=0 python -u scripts/train_wm.py \
    --cache ~/oc2_wm/cache/wm_cache.pt \
    --epochs 60 \
    --batch-size 256 \
    --run-dir runs/wm_exp1 \
    > runs/wm_exp1.out 2>&1 &

# 实时查看日志
tail -f runs/wm_exp1.out
```

---

## 4. 参数详解与修改方法

所有参数分为两类：
- **命令行参数**：直接通过 `python scripts/train_wm.py --<参数名> <值>` 传入。
- **代码级参数**：定义在 `rl/src/oc2rl/world_model.py` 或 `rl/scripts/train_wm.py` 中，按需修改默认值或调用处即可。

### 4.1 命令行参数：数据、路径与运行环境

| 参数 | 类型 | 默认值 | 含义与修改建议 |
|---|---|---|---|
| `--recordings` | 路径列表（可多个） | 自动扫描 | 录像根目录列表，空格分隔多个路径（如 `--recordings dir1 dir2`）。不传时自动扫描 `rl/recordings`、`rl/runs/*/recordings` 及本机人类默认录制目录。如果已指定存在的 `--cache` 文件，可省略本参数。 |
| `--cache` | 路径 | `None` | 预编码缓存文件（`.pt`）。文件不存在且未设置 `--max-episodes` 时自动写入；文件已存在时直接加载。**强烈建议长期实验务必指定**，避免每次重复解析 JSONL。 |
| `--max-episodes` | `int` | `None`（全部） | 仅加载排序后的前 $N$ 局录像，用于快速冒烟测试或小样本过拟合检查。设置该参数时不会覆写 `--cache` 文件。 |
| `--run-dir` | 路径 | `rl/runs/wm_<时间戳>` | 本次训练的输出目录，保存 `config.json`、`log.csv`、`latest.pt`、`best.pt`。建议按实验命名（如 `runs/wm_d256_lr5e4`）。 |
| `--val-ratio` | `float` | `0.15` | 验证集比例，**按关卡分层、按整局划分**，确保同一局的相邻帧绝不跨训练/验证集泄露。设为 `0` 时不做验证集切分（以训练损失保存 `best.pt`）。 |
| `--seed` | `int` | `0` | 随机种子，控制 PyTorch 初始化、训练/验证按局划分以及每个 epoch 的 batch 打乱顺序。 |
| `--device` | `str` | 自动（有 GPU 用 `cuda`，否则 `cpu`） | 运行设备，多卡机器可指定如 `cuda:0`、`cuda:1`，或通过环境变量 `CUDA_VISIBLE_DEVICES=1` 配合默认 `cuda`。 |

### 4.2 命令行参数：优化与训练超参

| 参数 | 类型 | 默认值 | 含义与修改建议 |
|---|---|---|---|
| `--epochs` | `int` | `30` | 训练总轮数，同时决定 `CosineAnnealingLR` 的退火周期 `T_max`。当前约 5 万步数据建议 `40~80`；数据量扩充到数十万步后可适当减少 epoch。 |
| `--batch-size` | `int` | `256` | 每个梯度步的转移样本数。显存充足（如 24GB+）可开到 `512` 提速；若显存不足（OOM）可降为 `128` 或 `64`。 |
| `--lr` | `float` | `3e-4` | AdamW 初始学习率，随后按余弦退火衰减至 0。增大 `batch-size` 到 `512` 时可尝试 `5e-4`；增大网络宽度（如 `d-model=256`）或损失震荡时可降至 `1e-4 ~ 2e-4`。 |
| `--weight-decay` | `float` | `1e-4` | AdamW 权重衰减系数，用于抑制过拟合。若验证损失早早回升而训练损失持续下降，可适当提高到 `1e-3 ~ 1e-2`。 |

> **脚本内固定优化项**（位于 `rl/scripts/train_wm.py`）：
> - 梯度裁剪上限：`torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`（约第 243 行）。如发现梯度范数频繁爆掉，可调小到 `0.5`。
> - 学习率调度器：`CosineAnnealingLR(opt, T_max=max(args.epochs, 1))`（约第 218 行），最小学习率默认 `eta_min=0`。

### 4.3 命令行参数：核心网络结构

| 参数 | 类型 | 默认值 | 含义与修改建议 |
|---|---|---|---|
| `--d-model` | `int` | `128` | 全局 token 隐层维度 $d$（同时作用于 `OC2Backbone`、`OC2Dynamics` 和 `OC2Decoder`）。**必须能被 `--n-heads` 整除**。常用取值：`128`（轻量快速）、`192`、`256`（更大容量）。 |
| `--backbone-layers` | `int` | `4` | `OC2Backbone` 中 `BiasedTransformer` 的堆叠层数。默认 4 层与策略网络 `OC2Net` 对齐。 |
| `--dyn-layers` | `int` | `2` | `OC2Dynamics` 中 `BiasedTransformer` 的堆叠层数，负责在注入动作后传播单步交互影响（如厨师拿起/放下/扔出/交单）。数据量变大后可尝试 `3` 或 `4`。 |
| `--n-heads` | `int` | `4` | 注意力头数（同时作用于 `OC2Backbone` 与 `OC2Dynamics`）。每层都会为每个头学习独立的 J/K 关系偏置与空间相对位置偏置。常用取值：`4` 或 `8`（需满足 `d_model % n_heads == 0`）。 |
| `--d-ff` | `int` | `256` | Transformer FFN 中间隐藏维度，通常设为 `2 * d_model` 或 `4 * d_model`。 |

> **迁移到 RL（`OC2Net`）的重要提醒**：
> 后续如果你要把 `best.pt` 里的 `backbone_state_dict` 加载到 `OC2Net.backbone`，构建 `OC2Net`（或 `OC2Backbone`）时传入的 `d_model`、`n_layers`（对应 `--backbone-layers`）、`n_heads`、`d_ff` 必须与训练 World Model 时保持完全一致。`--dyn-layers` 仅影响动态模型，不影响主干权重形状。

不同结构配置的参数量参考（单位：`B` = 十亿参数）：
- 默认配置（`d_model=128, backbone_layers=4, dyn_layers=2, n_heads=4, d_ff=256`）：
  - `OC2Backbone`：`0.00069B`
  - `OC2WorldModel` 总计：`0.00153B`

### 4.4 代码级参数：细粒度网络结构

以下结构超参定义在 `rl/src/oc2rl/world_model.py` 的 `OC2WorldModel.__init__` 中（默认值已足够稳健，通常无需改动；如需调整可在 `rl/scripts/train_wm.py` 实例化 `OC2WorldModel(...)` 时显式传入）：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `obj_emb_dim` | `32` | 物品/食材/容器编码嵌入表（64 类）维度，位于 `OC2Backbone.obj_emb`。 |
| `station_emb_dim` | `16` | 工作台种类编码嵌入表（64 类）维度，位于 `OC2Backbone.station_emb`。 |
| `spatial_hidden` | `32` | 每层空间相对位置偏置 MLP（`2 → spatial_hidden → n_heads`）的隐藏层宽度。 |
| `edge_dim` | `32` | J/K 双线性边预测头 `EdgeHead` 的查询/键投影维度。 |

### 4.5 代码级参数：损失函数权重（`LossConfig`）

损失配置定义在 `rl/src/oc2rl/world_model.py` 的 `LossConfig` 数据类中，并在 `rl/scripts/train_wm.py` 第 219 行实例化（`loss_cfg = LossConfig()`）。如需修改，直接在 `train_wm.py` 里传参即可，例如：

```python
loss_cfg = LossConfig(
    change_weight=8.0,
    edge_pos_weight=15.0,
    w_station=2.0,
)
```

所有修改都会自动记录到输出目录的 `config.json` 中，便于复现实验。

#### A. 稀疏事件与变化加权参数

游戏帧率较高（6 帧一步），相邻两帧之间绝大多数工作台和物品都不变化，且交互目标、丢/扔物品、得分、结束都高度稀疏。这组参数用来防止模型靠“预测全不变 / 全为 0”偷懒：

| 参数 | 默认值 | 含义与调参建议 |
|---|---|---|
| `beta` | `0.1` | 连续字段 `SmoothL1Loss` 的过渡阈值（坐标/速度/进度等误差小于 `beta` 时按 L2，大于 `beta` 按 L1）。想对小幅位置漂移更敏感可降到 `0.05`。 |
| `change_weight` | `5.0` | 当厨师手持物品编码发生变化，或工作台物品编码/连续数值发生变化时，对该行损失施加的倍数权重。如果验证集 `cChg` / `sChg`（变化步命中率）偏低，可提高到 `8.0 ~ 15.0`。 |
| `reward_nonzero_weight` | `10.0` | 非零奖励步（交单得分、小费、订单过期扣分）的损失倍数权重。如果 `reward_nz_mae` 偏大，可提高到 `20.0 ~ 50.0`。 |
| `edge_pos_weight` | `10.0` | J/K 双线性边预测头 BCE 损失的正例权重（因为每个厨师最多只对准 1 个工作台或散放物品，其余 100+ 实体均为 0）。若 `jkF1` 中漏检多可调大，误检多可调小。 |
| `spawn_pos_weight` | `10.0` | 厨师新释放散放物品（`held → loose`）标志位 BCE 损失的正例权重（真实录像中约 1.95% 的步发生）。若 `spF1` 偏低可调整至 `15.0 ~ 30.0`。 |
| `done_pos_weight` | `20.0` | 回合终止 `terminated` 标志位 BCE 损失的正例权重（每局仅最后 1 步为 1）。 |

#### B. 各实体模块总损失权重

总损失为：

```text
total = w_global * l_global
      + w_order * l_order
      + w_chef * l_chef
      + w_station * l_station
      + w_loose * l_loose
      + w_spawn * l_spawn
      + w_edges * l_edges
      + w_reward * l_reward
      + w_done * l_done
```

| 参数 | 默认值 | 对应模块 |
|---|---|---|
| `w_global` | `1.0` | 全局状态（剩余时间、连击倍率、出单倒计时等连续字段） |
| `w_order` | `1.0` | 订单栏（存在掩码 + 剩余时间比例/基础分 + 食材编码） |
| `w_chef` | `2.0` | 厨师（位置/朝向/速度/相对目标向量 + 二值标志 + 手持物品编码） |
| `w_station` | `1.5` | 工作台（位置/火势/物品数值 + 着火状态 + 台上物品编码） |
| `w_loose` | `1.0` | 已有散放物品（是否留存 + 位置/速度/进度 + 物品编码） |
| `w_spawn` | `1.0` | 厨师本步新丢/扔出的散放物品（触发标志 + 位置/速度 + 物品编码） |
| `w_edges` | `1.0` | 工作台与散放物品的 J/K 目标双线性边预测 |
| `w_reward` | `1.0` | 单步游戏原始分数差 `reward` |
| `w_done` | `0.5` | 回合自然终止标志 `terminated` |

---

## 5. 输出文件与指标解读

每次训练会在 `--run-dir` 下生成 4 个文件：

| 文件 | 说明 |
|---|---|
| `config.json` | 完整 CLI 参数与 `loss_cfg` 快照 |
| `log.csv` | 每个 epoch 的学习率、耗时、全部训练/验证分项损失与验证物理指标 |
| `latest.pt` | 最新一个 epoch 的 checkpoint |
| `best.pt` | 验证集 `val_total` 最低的 checkpoint（无验证集时取 `train_total` 最低） |

控制台每个 epoch 会打印一行摘要：

```text
ep 020/40 (11.8s) | train=0.8124 val=1.0452 | posMAE=0.042 velMAE=0.185 cChg=86.50% sChg=81.20% jkF1=92.40% spF1=74.10% rMAE=0.018
```

各物理指标含义（均在验证集整局上统计）：

| 控制台缩写 | `log.csv` 列名 | 含义 | 关注重点 |
|---|---|---|---|
| `posMAE` | `chef_pos_mae` | 厨师位置 `(x, z)` 预测平均绝对误差（单位：格，1 格 = 1.2m） | 越小越好；`< 0.05` 表示单步位移基本精确 |
| `velMAE` | `chef_vel_mae` | 厨师速度 `(vx, vz)` 平均绝对误差 | 越小越好；反映碰撞、冲刺和转向动力学拟合程度 |
| `cChg` | `chef_item_chg_acc` | **仅统计厨师手持物品发生变化的步**，7 维物品编码全对命中率 | 核心交互指标！不会被“大多数步物品没变”稀释 |
| `sChg` | `st_item_chg_acc` | **仅统计工作台物品发生变化的步**，7 维物品编码全对命中率 | 核心交互指标！反映放菜、取菜、切菜、烹饪、装盘预测质量 |
| `jkF1` | `jk_f1` | 工作台 J/K 目标边预测的 F1 分数 | 越高越好；衡量空间几何与朝向对交互对象判断的准确度 |
| `spF1` | `spawn_f1` | 厨师新释放散放物品（丢地上/扔出）的 F1 分数 | 越高越好；若为 `0%` 需检查训练轮数或调大 `spawn_pos_weight` |
| `rMAE` | `reward_mae` | 全量步的单步奖励 MAE | 因大多数步奖励为 0，需要结合 `log.csv` 中的 `reward_nz_mae` 一起看 |
| （仅 CSV） | `reward_nz_mae` | **仅统计非零奖励步**（交单/过期）的奖励 MAE | 直接反映交单得分机制是否学到（若验证集全为 0 奖励步则为 `NaN`） |

---

## 6. 下载权重并复用

### 6.1 把预训练主干迁移到策略网络 `OC2Net`

训练完成后把服务器上的 `best.pt` 下载回本地，即可用 3 行代码初始化 `OC2Net` 的编码主干：

```python
import torch
from oc2rl import OC2Net

ckpt = torch.load("runs/wm_exp1/best.pt", map_location="cpu", weights_only=False)
cfg = ckpt["config"]

net = OC2Net(
    d_model=cfg["d_model"],
    n_layers=cfg["backbone_layers"],
    n_heads=cfg["n_heads"],
    d_ff=cfg["d_ff"],
)
net.backbone.load_state_dict(ckpt["backbone_state_dict"], strict=True)
```

### 6.2 加载完整 World Model 做单步推理

```python
import torch
from oc2rl import OC2WorldModel

ckpt = torch.load("runs/wm_exp1/best.pt", map_location="cpu", weights_only=False)
cfg = ckpt["config"]

wm = OC2WorldModel(
    d_model=cfg["d_model"],
    backbone_layers=cfg["backbone_layers"],
    dyn_layers=cfg["dyn_layers"],
    n_heads=cfg["n_heads"],
    d_ff=cfg["d_ff"],
).eval()
wm.load_state_dict(ckpt["model_state_dict"], strict=True)

# obs: dict[str, Tensor]，actions_onehot: [B, n_chefs, 12]
next_obs, pred_reward, pred_done = wm.predict_next(obs, actions_onehot)
```

---

## 7. 常见问题排查

1. **报错 `d_model 必须能被 n_heads 整除`**
   确保 `--d-model` 是 `--n-heads` 的整数倍（例如 `128/4`、`128/8`、`256/8`）。
2. **显存不足（CUDA Out of Memory）**
   优先减小 `--batch-size`（如 `256 → 128 → 64`）；若仍不足，再减小 `--d-model` 或 `--d-ff`。
3. **新增录像后，训练步数没有变化**
   检查是否复用了旧的 `--cache` 文件；删除旧缓存或更换新文件名后重跑即可重新编码。
4. **跨机器加载 `best.pt` 或 `wm_cache.pt` 报 `weights_only` 错误**
   PyTorch 2.6+ 默认 `torch.load(..., weights_only=True)`，而缓存与 checkpoint 含 `EncodedEpisode` / `config` 字典，手动加载时请显式传入 `weights_only=False`（`train_wm.py` 与 `wm_data.py` 内部已处理）。
5. **加载 `backbone_state_dict` 到 `OC2Net` 时报尺寸不匹配**
   请对照 `best.pt` 同目录的 `config.json`，确保 `OC2Net` 的 `d_model`、`n_layers`（对应 `backbone_layers`）、`n_heads`、`d_ff` 与训练 World Model 时一致。
