# 强化学习训练环境的部署

本文说明怎样在一台新机器上装好 mod 和训练环境。设计和原理见 [rl_obs_encoding.zh-CN.md](rl_obs_encoding.zh-CN.md)，特别是第 14 节“训练环境”。

## 0. 三种机器

| 角色 | 做什么 | 需要 |
|---|---|---|
| **游戏机器** | 运行游戏，按训练端的命令一步一步推进 | Epic 版 Overcooked! 2、BepInEx、本仓库的 mod |
| **训练机器** | 运行 Python 训练程序，通过网络驱动一个或多个游戏 | 本仓库的 `rl/`、uv、NVIDIA 显卡 |
| **开发机** | 修改并编译 mod | .NET SDK、游戏的程序集（放进 `lib/`） |

三种角色可以是同一台机器，也可以分开。一台游戏机器上可以开多个游戏实例（第 4 节）。

**只支持 Epic 版。** 仓库里只有 Epic 版能编译通过（`lib/` 放的是 Epic 版的游戏程序集），Steam 版的 mod 没有维护。

## 1. 开发机：编译 mod

1. 安装 [.NET SDK](https://dotnet.microsoft.com/)。
2. 把游戏目录 `Overcooked2_Data\Managed\` 下的这些文件复制到仓库的 `lib\`（`lib\` 里的 dll 不进仓库）：
   `Assembly-CSharp.dll`、`Assembly-CSharp-firstpass.dll`、`UnityEngine.dll`、`UnityEngine.CoreModule.dll`、`UnityEngine.PhysicsModule.dll`、`UnityEngine.TextRenderingModule.dll`、`UnityEngine.UI.dll`、`UnityEngine.UIModule.dll`
3. 编译：

   ```powershell
   cd OC2Modding
   dotnet build
   ```

   产物是 `OC2Modding\bin\Debug\net46\com.github.toasterparty.oc2modding.epic.dll`。

以后改了 mod，只需要重新编译，把这个 dll 拷到每台游戏机器的 `BepInEx\plugins\`（先关掉游戏）。改 Python 代码不需要动游戏机器。

## 2. 游戏机器：安装 mod

### 2.1 打包

最省事、也最不容易出错的做法，是从一台**已经装好、验证过**的游戏机器上，把整套文件打成一个包：BepInEx 本体、doorstop 加载器、依赖库，再换上最新编译的 mod。这样各个组件的版本和验证过的完全一致。

在已经装好的机器上运行（普通 PowerShell，路径按实际修改）：

```powershell
$G = "C:\Program Files\Epic Games\Overcooked2"
$out = "$env:USERPROFILE\Desktop\oc2rl-game"
New-Item -ItemType Directory -Force "$out\BepInEx\core", "$out\BepInEx\plugins" | Out-Null
Copy-Item "$G\winhttp.dll", "$G\doorstop_config.ini" $out
Copy-Item "$G\BepInEx\core\*" "$out\BepInEx\core" -Recurse
Copy-Item "$G\BepInEx\plugins\*.dll", "$G\BepInEx\plugins\c-wspp-LICENSE.txt" "$out\BepInEx\plugins"
# 换上开发机最新编译的 mod
Copy-Item "<仓库>\OC2Modding\bin\Debug\net46\com.github.toasterparty.oc2modding.epic.dll" "$out\BepInEx\plugins" -Force
Compress-Archive "$out\*" "$out.zip" -Force
```

包里不需要：`BepInEx\cache`、`BepInEx\config`（第一次启动会自动生成）、日志文件、`plugins` 里的 `.bak` 备份。

如果手上没有装好的机器，也可以先用上游 [OC2-Modding](https://github.com/toasterparty/oc2-modding/releases) 的安装程序装好 BepInEx 和依赖，再用本仓库编译的 dll 覆盖 `BepInEx\plugins\` 里的同名文件。这种方式的依赖版本没有经过验证。

### 2.2 安装

1. 在新机器上装好 Epic 版的游戏，并关掉游戏。
2. 以**管理员身份**打开 PowerShell（游戏在 `Program Files` 下），解压到游戏目录：

   ```powershell
   $G = "C:\Program Files\Epic Games\Overcooked2"   # 按实际安装位置修改
   Expand-Archive "oc2rl-game.zip" -DestinationPath $G -Force
   ```

3. 启动一次游戏，等到主菜单后退出。这一步会生成 `BepInEx\config\OC2Modding.cfg`。
4. 打开 `BepInEx\LogOutput.log`，应该能看到 `RLBridge listening on 127.0.0.1:15777`。

### 2.3 配置

编辑 `BepInEx\config\OC2Modding.cfg`。和训练有关的配置项：

| 配置项 | 建议值 | 说明 |
|---|---|---|
| `[RL] RLBridgeAddress` | 训练机是别的机器：`0.0.0.0`；同一台机器：`127.0.0.1`（默认） | 训练通道的监听地址。`0.0.0.0` 表示接受局域网连接。**这个端口没有任何认证**，只在可信的局域网里打开 |
| `[RL] RLBridgePort` | `15777`（默认） | 训练通道的端口。同一台机器多开时，用环境变量 `OC2RL_PORT` 给每个实例换端口（第 4 节） |
| `[RL] RLSaveDirectory` | `rl` | 固定的存档目录，见 2.4 节 |
| `[QualityOfLife] DisplayLeaderboardScores` | `false` | 排行榜功能会联网下载分数，训练时用不到 |

开局的菜谱弹窗不用配置：训练通道连着时会自动跳过。

### 2.4 存档

训练需要一份能进入世界地图、能选生存模式的存档。直接运行 `Overcooked2.exe`（多开时就是这样）和从 Epic 启动器启动，读的不是同一份存档，有两层原因：

| | 从 Epic 启动器启动 | 直接运行 exe |
|---|---|---|
| 存档目录 | `<账号ID>\`（云存档同步的就是这里） | `offline\` |
| 存档加密的密钥 | `Epic.OnlineServices.EpicAccountId` | 本机的设备 ID |

- **目录**：用配置项 `RLSaveDirectory` 统一。设置后，不管怎么启动都用 `%USERPROFILE%\AppData\LocalLow\Team17\Overcooked2\<这个名字>\`。
- **密钥**：游戏用一个“唯一 ID”派生 AES 密钥。登录 Epic 时，它本应是账号 ID，但由于游戏的 bug，实际是固定的字符串 `Epic.OnlineServices.EpicAccountId`，所有账号都一样，不是目录名那个账号 ID。直接运行时要用命令行参数 `-sguid:Epic.OnlineServices.EpicAccountId` 指定同样的值，否则存档会被报告为“损坏”。

设置步骤（**先关掉所有游戏**）：

1. `OC2Modding.cfg` 里设 `RLSaveDirectory = rl`。
2. 把账号目录里的存档复制过去：

   ```powershell
   $D = "$env:USERPROFILE\AppData\LocalLow\Team17\Overcooked2"
   $acct = Get-ChildItem $D -Directory | Where-Object Name -match '^[0-9a-f]{32}$' | Select-Object -First 1
   New-Item -ItemType Directory -Force "$D\rl" | Out-Null
   Copy-Item "$($acct.FullName)\*.save" "$D\rl\" -Force
   ```

   账号目录要先从 Epic 启动器启动一次、读到云存档后才会有内容。也可以从别的机器复制：因为密钥对所有账号都一样，任何一台机器上 Epic 账号目录里的存档都能用。
3. 直接运行游戏时带上 `-sguid:Epic.OnlineServices.EpicAccountId`（`rl/scripts/launch_games.ps1` 默认会带）。
4. `BepInEx\LogOutput.log` 里应该有 `RLSaveDirectory: saving to 'rl' regardless of Epic sign-in`。

这样训练用的实例只写 `rl\`，不会碰账号目录，也就不会把训练中的存档改动同步到云端。**不要**把 `rl\` 复制回账号目录。

### 2.5 防火墙

训练机是别的机器时，要放行训练通道的端口。以管理员身份运行，最好只允许训练机的 IP：

```powershell
New-NetFirewallRule -DisplayName "OC2 RL bridge" -Direction Inbound -Protocol TCP -LocalPort 15777-15786 -RemoteAddress <训练机IP> -Action Allow
```

## 3. 每次训练前

在每个游戏窗口里：

1. 让两位玩家加入（WASD 一位，方向键一位）。
2. 进入世界地图。
3. 选生存模式（这个选择会保存在存档里，选过一次以后一般不用再选）。

之后就不用再碰游戏了：训练程序会自己开关卡、重开、跳过结算。

## 4. 一台机器多开

### 4.1 去掉单实例限制（只需做一次）

游戏默认只能运行一个实例：`Overcooked2_Data\boot.config` 里有一行 `single-instance=`，再启动一个只会激活已有的窗口。以管理员身份运行（会先备份）：

```powershell
$cfg = "C:\Program Files\Epic Games\Overcooked2\Overcooked2_Data\boot.config"
Copy-Item $cfg "$cfg.bak"
(Get-Content $cfg) | Where-Object { $_ -notmatch '^single-instance=' } | Set-Content $cfg
```

Epic 启动器更新或“验证”游戏文件后，这个文件可能被还原，到时要再做一次。

### 4.2 用脚本启动

```powershell
cd <仓库>\rl
.\scripts\launch_games.ps1 -Count 3
```

提示“禁止运行脚本”时，改用 `powershell -ExecutionPolicy Bypass -File .\scripts\launch_games.ps1 -Count 3`。

脚本会：

- 第 k 个实例用端口 `15777 + k`，通过环境变量 `OC2RL_PORT` 传给游戏；
- 窗口化、960×540（`-Width`、`-Height` 可调，小一点能减轻显卡负担）；
- 带上 `-sguid:Epic.OnlineServices.EpicAccountId`（`-SaveGuid none` 可以去掉）；
- 每个实例间隔 8 秒启动；
- 最后打印可以粘贴到 `games.toml` 的条目。

### 4.3 手动启动

每个实例：先设端口，再启动。在 **PowerShell** 里运行（不是 cmd 或 Git Bash）：

```powershell
$env:OC2RL_PORT = "15778"; & "C:\Program Files\Epic Games\Overcooked2\Overcooked2.exe" "-sguid:Epic.OnlineServices.EpicAccountId" -screen-fullscreen 0 -screen-width 960 -screen-height 540
```

- 两条命令之间的分号不能省。如果写成一行却没有分号，PowerShell 7 会把中间的 `&` 当成“后台运行”运算符，报 `Unexpected token '"-sguid:..."'`。
- 环境变量在游戏启动的那一刻被读取，所以同一个 PowerShell 窗口里可以“改端口、启动、改端口、启动”依次进行。
- 第一个实例的日志是 `BepInEx\LogOutput.log`，第二个是 `LogOutput.1.log`，依此类推。每个日志里都应该有 `RLBridge listening on <地址>:<端口>`；端口冲突时会有 `cannot listen on ...`。

### 4.4 环境变量和命令行参数

| 名称 | 作用 |
|---|---|
| 环境变量 `OC2RL_PORT` | 覆盖 `RLBridgePort` |
| 环境变量 `OC2RL_ADDRESS` | 覆盖 `RLBridgeAddress` |
| 环境变量 `OC2RL_SAVE_DIR` | 覆盖 `RLSaveDirectory`，例如每个实例用各自的存档目录（每个目录都要先复制一份存档） |
| 参数 `-sguid:<值>` | 存档加密用的 ID，见 2.4 节 |
| 参数 `-screen-fullscreen 0 -screen-width W -screen-height H` | 窗口化和窗口大小（Unity 的标准参数） |

### 4.5 开几个合适

之前在一台笔记本（RTX 5060）上实测：单开约 30 步/秒，两开各约 25 步/秒，合计约 50 步/秒。逐个加实例，同时用冒烟测试看合计速度；加一个后合计几乎不涨，就退回上一个数量。

## 5. 训练机器

### 5.1 安装

1. 拿到代码：克隆本仓库并切到 `rl-obs-doc` 分支，或者直接复制整个仓库目录。
2. 安装 [uv](https://docs.astral.sh/uv/)。
3. 安装依赖：

   ```powershell
   cd <仓库>\rl
   uv sync
   ```

   这会按 `pyproject.toml` 安装 GPU 版 PyTorch（CUDA 13.2，下载约 2~3 GB）。需要 NVIDIA 显卡，驱动要支持 CUDA 13.2 以上（`nvidia-smi` 右上角的 CUDA 版本）。没有 NVIDIA 显卡时，要改 `pyproject.toml` 里 `[tool.uv.sources]` 的 torch 下载源。
4. 确认 GPU 可用：

   ```powershell
   uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

5. 跑一遍测试（不需要开游戏）：`uv run pytest`。

### 5.2 配置游戏列表

把 `rl\games.example.toml` 复制成 `rl\games.toml`，每个游戏实例写一条（`games.toml` 不进仓库）：

```toml
[[games]]
host = "192.168.1.20"   # 游戏机器的 IP；同一台机器写 127.0.0.1
port = 15777

[[games]]
host = "192.168.1.20"
port = 15778
```

没有 `games.toml` 时，训练程序只连本机的 `127.0.0.1:15777`。

### 5.3 冒烟测试

逐个实例检查连接和按步推进：

```powershell
uv run python scripts/smoke_bridge.py --host 192.168.1.20 --port 15777 --level 2 --steps 300
```

最后一行的 `frame mismatches` 和 `time mismatches` 都应该是 0。

### 5.4 训练

所有游戏都开好、在地图上选好生存模式以后，在 `rl` 目录下运行：

```powershell
uv run python scripts/train_ppo.py                                  # 读 games.toml，三关随机
uv run python scripts/train_ppo.py --levels 2                       # 只练寿司 1-2（3 = 寿司 1-3，7 = 急流 2-1）
uv run python scripts/train_ppo.py --games lan.toml --total-steps 5000000
uv run python scripts/train_ppo.py --resume runs\<时间>\latest.pt    # 继续训练
uv run python scripts/train_ppo.py --record-every 10                # 顺便录下训练中的对局：每个游戏每 10 局录 1 局
uv run python scripts/train_ppo.py --help                           # 全部参数
```

#### 运行参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--games` | `games.toml` | 游戏实例列表（5.2 节）。默认的文件不存在时只连本机 `127.0.0.1:15777`；指定的文件不存在时报错 |
| `--levels` | `2 3 7` | 每局从这些关卡里随机选：2 = 寿司 1-2，3 = 寿司 1-3，7 = 急流 2-1 |
| `--frames` | `6` | 每步多少帧（6 帧 = 0.1 秒）。录像、world model 都按 6 帧一步，没有特别理由不要改 |
| `--run-dir` | `runs\<开始时间>` | 输出目录。继续训练时默认是 checkpoint 所在的目录 |
| `--resume` | 无 | 从 checkpoint 继续训练，见下文“继续训练” |
| `--record-every` | `0` | 录下训练中的对局：每个游戏每 N 局录 1 局；0 = 不录。见下文“录制” |
| `--record-dir` | `<run-dir>\recordings` | 录像存到哪里 |

#### PPO 参数

`PPOConfig`（`rl/src/oc2rl/ppo.py`）的每个字段都能从命令行改，下划线换成连字符，例如 `--rollout-steps 512`、`--lr 1e-4`；开关类的写 `--shaping` / `--no-shaping`。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--total-steps` | 1000000 | 训练的总步数，所有游戏加起来，只算有效的步（加载中、掉线时的占位步不算）。继续训练时是整个训练的总目标，不是“再跑多少步” |
| `--rollout-steps` | 1024 | 每次更新前，每个游戏采多少步。2 个游戏时每次更新用 2048 步的数据 |
| `--epochs` | 4 | 每次更新把这批数据过几遍 |
| `--minibatch-size` | 256 | 每个小批量多少步。一批的有效步数少于它时跳过这次更新（例如游戏都在加载） |
| `--gamma` | 0.99 | 折扣因子；塑形用同一个值 |
| `--gae-lambda` | 0.95 | GAE 的 λ |
| `--clip` | 0.2 | PPO 的裁剪范围 |
| `--lr` | 2.5e-4 | 学习率（Adam） |
| `--ent-coef` | 0.01 | 熵奖励的系数，越大越鼓励探索 |
| `--vf-coef` | 0.5 | 价值损失的系数 |
| `--max-grad-norm` | 0.5 | 梯度裁剪 |
| `--reward-scale` | 0.01 | 奖励乘以它再训练：分数 × 0.01，一单几十分变成零点几 |
| `--max-episode-steps` | 3000 | 每局最多多少步（3000 步 = 5 分钟游戏时间），到了就截断。生存模式打得好时回合可能一直不结束 |
| `--shaping` / `--no-shaping` | 开 | 势函数塑形（`shaping.py`）：奖励再加上 γ·Φ(s′) − Φ(s)，Φ 是手头的食材离满足当前订单还差多少（单位：分），着火时扣分。不改变最优策略 |
| `--save-every` | 10 | 每几次更新存一个 checkpoint |
| `--seed` | 0 | 随机种子（网络初始化、环境的关卡选择） |
| `--device` | 有 CUDA 时 `cuda`，否则 `cpu` | |
| `--d-model`、`--n-layers`、`--n-heads` | 128、2、4 | 网络大小（Transformer 的宽度、层数、注意力头数） |

#### 输出

都在 `rl\runs\<时间>\` 里：

| 文件 | 内容 |
|---|---|
| `config.json` | 这次运行的全部参数，加上关卡、游戏列表、每步帧数、录制设置 |
| `log.csv` | 每次更新一行，列的含义见下文 |
| `ckpt_<更新次数>.pt` | 每 `--save-every` 次更新存一个，训练结束或 Ctrl+C 时也存一个 |
| `latest.pt` | 最新的 checkpoint，和最后一个 `ckpt_*.pt` 相同 |
| `recordings\` | 录制时才有（`--record-every`） |

checkpoint 里有网络和优化器的状态、训练步数、更新次数和当时的参数。

#### 屏幕输出和 log.csv

每打完一局打印一行：

```
  episode 10 (env 0): score -60, phi mean -63.7 max 12.0, fire 79%, 1301 steps
```

| 项 | 含义 |
|---|---|
| `episode 10 (env 0)` | 第几局（所有游戏加起来）、哪个游戏（`games.toml` 里的顺序，从 0 开始） |
| `score` | 这一局的真实分数，不含塑形 |
| `phi mean`、`max` | 这一局势函数 Φ 的平均值、最高值。最高值大致表示“最远做到了哪一步”，例如备齐一张订单的食材 |
| `fire` | 有工作台着火的步数占比 |
| `1301 steps` | 这一局的步数；被 `--max-episode-steps` 截断时后面标 `(truncated)` |

每次更新打印一行，同时写进 `log.csv`：

```
update 6 step 12103: ep_score -60.0 (last 8), phi mean 16.4 max 36.5, fire 0%, rollout phi max 43.0, 41 steps/s (2 envs, 98% valid), update 1.3s | pg -0.003 v 0.008 ent 8.44 kl 0.0110 clip 0.17 ev +0.37
```

| 屏幕上 | `log.csv` 的列 | 含义 |
|---|---|---|
| `update`、`step` | `update`、`step` | 第几次更新、累计训练步数 |
| `(last 8)` | — | 参与下面几项平均的局数，最多 20 |
| — | `episodes` | 到目前一共打完几局 |
| `ep_score` | `ep_score` | 最近 20 局真实分数的平均 |
| `phi mean`、`max` | `ep_phi_mean`、`ep_phi_max` | 最近 20 局 Φ 平均值、最高值的平均 |
| `fire` | `ep_fire_frac` | 最近 20 局着火步数占比的平均 |
| `rollout phi max` | `rollout_phi_max` | 这一批数据里 Φ 的最高值，不用等一局打完就能看出有没有进展 |
| — | `ep_len` | 最近 20 局的平均步数 |
| `steps/s` | `steps_per_s` | 采样速度：这一批的有效步数 ÷ 采样用时，所有游戏加起来 |
| `valid` | `valid_frac` | 这一批里有效步的比例；加载、掉线时的占位步无效 |
| `update` 后的秒数 | `update_s` | 这次网络更新用了多久 |
| `pg` | `pg_loss` | 策略损失 |
| `v` | `v_loss` | 价值损失 |
| `ent` | `entropy` | 策略的熵（两位厨师加起来）。均匀随机时约 8.55（每位 ln 9 + 3 ln 2），越低说明策略越确定 |
| `kl` | `approx_kl` | 更新前后策略的近似 KL 散度，表示一次更新让策略变了多少；长期偏大（例如超过 0.05）时可以考虑调小 `--lr` |
| `clip` | `clip_frac` | 被裁剪的样本比例 |
| `ev` | `explained_var` | 价值函数对回报的解释方差；越接近 1 说明价值估计越准，负数说明还不如常数 |

还没打完任何一局时，平均值显示为 `nan`。

#### 继续训练

```powershell
uv run python scripts/train_ppo.py --resume runs\<时间>\latest.pt --total-steps 2000000
```

- 恢复网络、优化器、训练步数和更新次数；输出默认写回同一个目录，`log.csv` 接着往下写，`config.json` 被这次的参数覆盖。
- `--total-steps` 是整个训练的总目标。已经达到时直接退出，并提示要传多大的值。
- 网络大小（`--d-model` 等）要和原来的一样，否则读不进 checkpoint。其余参数（学习率、关卡等）按这次的命令行，可以改。
- 观测编码改过以后（例如 J、K 目标标记），旧的 checkpoint 不能用。

#### 录制

`--record-every N` 每个游戏每 N 局录 1 局（默认 0，不录），`--record-dir` 改存放位置。录像和人类录制是同一种格式，给 world model 攒数据用；meta 里记着这一局开始时的训练步数 `trainStep` 和更新次数 `update`（对应 `ckpt_<update>.pt`）。录下的是训练时按策略分布采样、实际发给游戏的动作。每步约 0.3 KB，100 万步全录约 300 MB。用 `uv run python scripts/inspect_recording.py runs\<时间>\recordings` 查看，详见 [rl_recording.zh-CN.md](rl_recording.zh-CN.md) 6.4 节。

#### 中断和掉线

- Ctrl+C：先存 checkpoint 再退出。录制时，没打完的局以 `stopped` 或 `error` 结束。
- 某个游戏掉线时训练继续，它的步算作无效；它恢复后（重新进入地图）每 10 秒自动重连一次，连上就接回来。
- 所有游戏都掉线时，训练原地等待，不空转。

## 6. 游戏里的调试按键

不连训练程序时可以用：

| 按键 | 作用 |
|---|---|
| F1 | 开关人类录制：把人的操作和世界状态按训练的格式录下来，存到 `LocalLow\Team17\Overcooked2\OC2Modding\recordings\`，详见 [rl_recording.zh-CN.md](rl_recording.zh-CN.md)；用 `uv run python scripts/inspect_recording.py` 查看。录模型（随机策略）的操作用 `scripts/record_policy.py`，见同一文档第 6 节 |
| F7 / F8 / F9 | 开寿司 1-2 / 寿司 1-3 / 急流 2-1 |
| F10 | 重开当前关卡 |
| F11 | 开关 RL 输入的测试脚本（驱动第 1 位厨师） |
| F12 | 开关状态快照的自动采集（每 0.5 秒一份，存到 `LocalLow\Team17\Overcooked2\OC2Modding\snapshots\`） |

## 7. 常见问题

| 现象 | 原因和解决 |
|---|---|
| 直接启动后进游戏提示“存档损坏” | 没带 `-sguid:Epic.OnlineServices.EpicAccountId`（2.4 节）。如果在弹窗里点了“删除”，要重新复制存档 |
| 直接启动后看不到进度 | 没设 `RLSaveDirectory`，读的是 `offline\`；或者 `rl\` 里还没复制存档 |
| 第二个实例启动后马上消失，只是把第一个窗口切到前台 | `boot.config` 里还有 `single-instance=`（4.1 节），可能被 Epic 的更新还原了 |
| 训练机连不上（`cannot connect to game at ...`） | 游戏没开；`RLBridgeAddress` 还是 `127.0.0.1`；防火墙没放行；端口写错。查游戏日志里的 `RLBridge listening on` |
| 游戏日志里有 `cannot listen on ...` | 端口被占用，通常是两个实例用了同一个端口 |
| 训练日志里某个游戏一直 `offline (reset failed: ...)` | 那个游戏没在地图上（停在标题画面），或者两位玩家没都加入（`chefs wired` 的数量不对）。进入地图后会自动接回来 |
| 训练日志里的 `valid` 比例偏低 | 有游戏掉线或正在开局。开局时每个游戏约有 6% 的步数是占位数据，属于正常 |

## 8. 卸载和还原

- **卸载 mod**：删掉游戏目录里的 `winhttp.dll`、`doorstop_config.ini` 和 `BepInEx\`。用上游安装程序装的，也可以运行它留在游戏目录里的 `oc2-modding-uninstall.bat`。
- **恢复单实例**：用 `boot.config.bak` 覆盖 `boot.config`，或者在 Epic 启动器里“验证”游戏文件。
- **训练用的存档**：删掉 `LocalLow\Team17\Overcooked2\rl\` 即可，不影响账号目录里的正式存档。
- **防火墙规则**：`Remove-NetFirewallRule -DisplayName "OC2 RL bridge"`。
