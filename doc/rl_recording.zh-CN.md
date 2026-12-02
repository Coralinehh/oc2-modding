# 录制

在游戏里按 F1 开关录制，把人的操作和世界状态按训练环境同样的格式录下来：每一步是“状态 sₜ、动作 aₜ、下一状态 sₜ₊₁”。录像用来训练 world model，以后也可能用作模仿学习的数据。

- 游戏端：`OC2Modding/RLRecorder.cs`（录制）、`OC2Modding/StateSnapshot.cs`（世界状态，和 F12 快照相同）
- Python 端：`rl/src/oc2rl/recording.py`（读取、编码）、`rl/scripts/inspect_recording.py`（查看统计）

观测编码、动作、训练环境见 [rl_obs_encoding.zh-CN.md](rl_obs_encoding.zh-CN.md)（下文简称“观测文档”），安装和调试按键见 [rl_setup.zh-CN.md](rl_setup.zh-CN.md)。

目前只有人类录制（`source` 为 `human`）。

## 1. 按步量化输入

人的操作是连续的，RL 的动作是按步的（观测文档第 8 节）。如果原样录下每帧的输入，事后再折算成每步一个动作，折算出的动作不一定是游戏实际执行的。所以录制期间，人的输入也走 RL 的通道：

- **时间和训练一致**：和训练时一样设置 `Time.captureFramerate = 60`，每帧正好 1/60 秒游戏时间；再加上 `targetFrameRate = 60`，玩起来和正常速度一样。电脑跑不到 60 帧时，游戏整体变慢，数据仍然精确。
- **每 6 帧一步**（0.1 秒）：一步里每一帧都读一次每位厨师的键盘输入（合并按钮里键盘那一半，观测文档 8.6 节），并锁存起来：
  - J、K、L：这一步里任何一帧按下过就算“按住”，所以很快的短按也不会丢。
  - 方向：每帧把摇杆量化成 9 个方向之一（观测文档 8.2 节），取这一步里按住帧数最多的方向，帧数相同时取最后出现的。键盘的摇杆值本来就是 −1、0、1，量化是精确的；手柄按 8 个 45° 扇区划分，摇杆幅度小于 0.3 时算静止。
- **步边界**（`LateUpdate`，和观测文档 14.2 节相同）：先记下状态 sₜ，再把锁存的输入作为 aₜ，用 `RLInput.SetAction` 写进去，在接下来的 6 帧里保持不变。
- **屏蔽键盘那一半**：录制一局期间，合并按钮忽略键盘那一半（`RLInput.HumanMuted`），游戏只看到量化后的输入。所以录下的动作就是游戏实际执行的动作。

代价：输入的粒度是 0.1 秒，最多多出 0.1 秒的延迟，同一步里连按两下 J 会合并成一次。试玩下来手感没有问题。

实测（寿司 1-2 和急流 2-1 共 7 局）：第 t + 1 行快照里每位厨师的 `rlInput` 都等于第 t 行的 `actions`；有方向、不冲刺的步里，厨师下一步的速度方向和录下的方向一致的超过 99%。

## 2. 操作

| 情况 | 行为 |
|---|---|
| 按 F1 | 开始录制。回合进行中立即开始一局，否则等到下一个回合开始 |
| 回合结束 | 写下回合结束时的状态作为终止行，这一局结束（`end` 为 `done`）。录制保持开着，重开或开新关后自动录下一局 |
| 重开、换关、回地图 | 这一局结束（`left`），最后一个动作没有看到结果 |
| 再按 F1 | 停止录制，这一局结束（`stopped`），恢复原来的帧率设置 |
| 打开暂停菜单 | 暂停期间不计帧、不锁存输入；菜单照常操作（键盘那一半只屏蔽厨师的输入） |
| 训练程序连上 RL 通道 | 先结束录制（`bridge`），再交给训练程序；通道连着时按 F1 会被拒绝 |
| 退出游戏 | 结束这一局（`quit`），把没写完的数据写完 |
| 录制出错 | 结束这一局（`error`），关掉录制，详情在 BepInEx 日志里 |

录制开着时，画面左上角有一个录制标志：正在录一局时是闪烁的红点，旁边写 `REC #第几局  已录的游戏秒数`（不含暂停）；录制开着、但在等回合开始（结算画面、地图、加载、Ready 倒计时）时是不闪的灰点，旁边写 `REC  waiting for a round`。

所有本地厨师都录。项目里都是双人模式，两位厨师各用键盘的一组键；一个人玩时，没在操作的那位厨师每一步都是“静止、不按键”。录制期间 F11 的测试脚本不运行。

## 3. 文件

一局一个目录：`%USERPROFILE%\AppData\LocalLow\Team17\Overcooked2\OC2Modding\recordings\<开始时间>_level<关卡编号>\`，例如 `20261202_223235_673_level2`。目录里有两个文件，都是 UTF-8 的 JSON 文本：

| 文件 | 格式 | 内容 |
|---|---|---|
| `meta.json` | 带缩进的 JSON | 这一局的信息（3.1 节） |
| `steps.jsonl.gz` | gzip 压缩的 JSON Lines，每行一个 JSON 对象 | 每个步边界一行（3.2 节）。游戏的 Mono 不支持 gzip 时退回不压缩的 `steps.jsonl` |

### 3.1 meta.json

开局时先写一份（`end` 为 `null`），这一局结束时补全。游戏崩溃时 `end` 留空。

| 字段 | 例子 | 说明 |
|---|---|---|
| `format` | `1` | 格式版本 |
| `source` | `"human"` | 数据来源。人类录制为 `human` |
| `startedAt` | `"2026-12-02 22:32:35.673"` | 开始时间（本机时间） |
| `framesPerStep` | `6` | 每步帧数 |
| `frameRate` | `60` | 每秒帧数，每帧的游戏时间 = 1 / `frameRate` |
| `inputMode` | `"quantized"` | 输入方式：按步量化（第 1 节） |
| `chefs` | `2` | 厨师数，即每行 `actions` 的组数 |
| `level` | `{"levelConfig": "Sushi_1_2_2P", "levelId": 2, ...}` | 关卡，和快照的 `level` 相同（4.2 节），第一行写好后填入 |
| `end` | `"done"` | 结束原因：`done`、`left`、`stopped`、`bridge`、`quit`、`error`（第 2 节） |
| `terminal` | `true` | 是否以回合结束告终，即 `end == "done"` |
| `lines` | `1586` | 行数 |
| `transitions` | `1585` | 行数 − 1 |
| `endedAt` | `"2026-12-02 22:35:13.472"` | 结束时间（本机时间） |
| `file` | `"steps.jsonl.gz"` | 数据文件名 |

### 3.2 steps.jsonl.gz 的每一行

```json
{"step": 800, "frames": 4800, "frame": 47268, "time": 202.6131, "actions": [[3, 1, 0, 0], [0, 0, 0, 0]], "snapshot": {...}}
```

| 字段 | 说明 |
|---|---|
| `step` | 行号，从 0 开始 |
| `frames` | 这一局从开始算起、不含暂停的帧数，相邻两行正好差 `framesPerStep` |
| `frame`、`time` | Unity 的帧号和时间（`Time.time`，秒）。暂停期间也在走，只用来调试 |
| `actions` | 从这一行的状态走到下一行用的动作，每位厨师一组 `[方向, J, K, L]`，厨师按 `player` 排序（观测文档 7.2 节）。方向 0–8（观测文档 8.2 节），J、K、L 为 0 或 1（1 = 这一步按住）。回合结束时写的终止行为 `null` |
| `snapshot` | 这一步开始时的世界状态（第 4 节） |

n 行数据就是 n 个状态、n − 1 个转移。最后一行不是终止行时（中途停止、离开关卡），它的动作没有看到结果，读取时丢掉。

### 3.3 体积

实测寿司 1-2 一局 158.5 秒、1586 行：一行约 19 KB，其中快照的 `stations` 约 10.5 KB、`items` 约 6.6 KB；gzip 压缩后平均每行约 0.26 KB（压缩比约 70：相邻两步的快照几乎一样），一局 3 分钟约 0.5 MB。

快照在主线程生成，序列化以后交给后台线程压缩、写盘。

### 3.4 为什么存原始快照

录像存的是游戏的原始状态，不是编码后的观测向量。观测的设计还在变（例如 J、K 目标标记就改过维度），读取时再用当前的编码器编码，旧录像就能一直用。原始状态里也有观测没用到的信息（实体 id、分数、物体名字），可以用来对齐、算奖励和排查问题。

## 4. 快照里的信息

`snapshot` 和 F12 快照的内容相同，由 `StateSnapshot.Build()` 生成。读的是主机端的对象，只在主机上有效（本地游戏总是主机）。坐标都是世界坐标，单位是 Unity 的长度单位，y 朝上；目前所有关卡的格子边长都是 1.2（见 `grids[].cellSize`）。数值都四舍五入到 3 位小数。

### 4.1 总览

| 字段 | 内容 | 观测里用到的地方 |
|---|---|---|
| `capturedAt`、`unityTime`、`frame`、`isHost` | 生成时间（本机时间）、Unity 时间和帧号、是否主机 | 不用 |
| `level` | 关卡 | 不用 |
| `flow` | 回合流程和回合时间 | 回合剩余时间（观测文档 12.2 节） |
| `score` | 分数 | 倍率（12.3 节）；总分用来算奖励 |
| `orders` | 订单 | 订单（第 11 节）、离下一单出现的时间（12.4 节） |
| `chefs` | 厨师 | 厨师（第 7 节） |
| `grids` | 厨房网格 | 坐标原点和方向（第 4 节） |
| `stations` | 工作台 | 工作台（第 9 节） |
| `washing` | 水槽的洗碗状态 | 水槽里的脏盘子（第 9 节） |
| `items` | 所有物品 | 手持物、台上的物品、散放物品（第 6、9、10 节） |
| `errors` | 读取失败的部分 | 不用；正常为空。某部分读取出错时，这部分为 `null`，错误写在这里 |

具体每个字段怎样变成观测，以观测文档和 `rl/src/oc2rl/encoder.py` 为准。

**实体 id**（`entityId`）是游戏的网络实体编号，同一个物体在一局里不变。它只用来跨步对齐同一个物体、调试和算奖励，**不作为模型的输入**。没有网络实体的物体为 −1。

### 4.2 level：关卡

| 字段 | 例子 | 说明 |
|---|---|---|
| `levelConfig` | `"Sushi_1_2_2P"` | 关卡配置名 |
| `name` | `"Story 1-2"` | 关卡名 |
| `dlc` | `-1` | DLC 编号，本体为 −1 |
| `levelId` | `2` | 关卡编号：寿司 1-2 为 2，寿司 1-3 为 3，急流 2-1 为 7 |
| `gameMode` | `"Survival"` | 游戏模式 |
| `playerCount` | `2` | 玩家数 |
| `starScores` | `[60, 220, 420, 2200]` | 1 到 4 星的分数线 |

### 4.3 flow：回合流程

| 字段 | 例子 | 说明 |
|---|---|---|
| `controller` | `"ServerCampaignFlowController"` | 流程控制器的类型 |
| `inRound` | `true` | 回合进行中。只有终止行为 `false` |
| `paused` | `false` | 暂停菜单是否打开。录像里总是 `false`（暂停时不录） |
| `roundTimerType` | `"ServerModifiableRoundTimer"` | 回合计时器的类型 |
| `timerValue` | `78.5` | 计时器的原始值，在这些关卡里就是剩余时间 |
| `timeLimit` | `150.0` | 回合总时长（秒） |
| `timeRemaining` | `78.5` | 回合剩余时间（秒），回合结束时约为 0（可能略小于 0） |
| `timeElapsed` | `71.5` | 已过时间 = `timeLimit − timeRemaining` |

### 4.4 score：分数

| 字段 | 例子 | 说明 |
|---|---|---|
| `total` | `203` | 总分（奖励 = 相邻两步的差） |
| `base` | `180` | 基础分合计 |
| `tips` | `23` | 小费合计 |
| `multiplier` | `3` | 当前倍率 = min(连击数, 4) |
| `combo` | `3` | 连击数 |
| `comboMaintained` | `true` | 连击是否还在 |
| `expireDeductions` | `0` | 订单超时扣分合计 |
| `deliveries` | `3` | 成功交单数 |

### 4.5 orders：订单

| 字段 | 说明 |
|---|---|
| `maxOrders` | 同时存在的订单数上限 |
| `timerUntilOrder` | 离下一单出现的时间（秒）；订单已满时继续走成负数（观测文档 12.4 节） |
| `comboIndex`、`comboTargetIndex` | 游戏内部的连击下标、算出来的“交了能续连击的订单”下标（−1 = 没有） |
| `active` | 当前订单，按下单先后排列（观测文档 11.2 节） |

`active` 里每一单：

| 字段 | 例子 | 说明 |
|---|---|---|
| `index` | `0` | 在 `active` 里的位置 |
| `id` | `4` | 订单编号，一局里不重复 |
| `recipe`、`recipeUid` | `"Sushi_Fish"`、`23834` | 菜谱 |
| `contents` | `["Seaweed", "Pot[Cooked](SushiRice)", "SushiFish"]` | 需要的食材（4.9 节的写法） |
| `optional` | `[]` | 可选的食材 |
| `baseScore` | `60` | 基础分 |
| `remaining`、`lifetime` | `59.52`、`130.0` | 剩余时间、总时长（秒） |
| `remainingRatio` | `0.458` | `remaining / lifetime` |
| `comboTarget` | `true` | 是否就是 `comboTargetIndex` 那一单 |

### 4.6 chefs：厨师

按 `player` 排序，和 `actions` 的顺序相同。

| 字段 | 例子 | 说明 |
|---|---|---|
| `player` | `0` | 玩家编号 |
| `object` | `"Player 1"` | 物体名字 |
| `pos` | `[10.646, 0.0, 7.019]` | 位置 |
| `facing` | `[1.0, 0.0]` | 朝向（x, z），单位向量 |
| `velocity` | `[6.0, 0.0, 0.0]` | 速度 |
| `aimingThrow` | `false` | 是否在瞄准投掷（按住 K） |
| `operating`、`operatingOn` | `true`、`"chop:countertop_01_chopping_board_wood_no_edge (1)"` | 是否正在切菜或洗碗；在操作哪个工作台（`chop:` 或 `wash:` 加工作台名字） |
| `jAction`、`jTarget` | `"pickup"`、`{...}` | 现在按 J 会做什么、对谁。`jAction`：`pickup`（拿起）、`place`（放下）、`drop`（扔在地上）、`interact`、`null`（不起作用） |
| `kAction`、`kTarget` | `"interact"`、`{...}` | 现在按 K 会做什么、对谁。`kAction`：`interact`（切菜、洗碗等）、`throw`（投掷）、`null` |
| `nearby` | `{"scanned": ..., "pickupHandler": ..., ...}` | 游戏找到的附近候选物体，只用来核对 J、K 目标的判断 |
| `rlInput` | `{"driving": false, "direction": 3, "j": false, "k": false, "l": false}` | 生成快照时注入的动作，等于上一行的 `actions`。`driving` 表示 F11 的测试脚本是否在运行，录像里为 `false` |

`jTarget`、`kTarget` 没有目标时为 `null`，否则是：

```json
{"object": "DispenserCrate 3 (2)", "handler": "ClientPickupItemSpawner", "entityId": 30,
 "pos": [10.8, 0.0, 6.0], "rel": [0.154, -1.019], "isItem": false, "isStation": true}
```

`rel` 是目标相对厨师的位置（x, z）；`isItem`、`isStation` 表示目标是物品还是工作台。

### 4.7 grids：厨房网格

每个网格一项。大多数关卡只有一个；急流 2-1 有两个，网格 1 是会移动的木筏。

| 字段 | 例子 | 说明 |
|---|---|---|
| `index` | `0` | 网格编号 |
| `object`、`type` | `"GridManager"`、`"QuadGridManager"` | 物体名字、类型 |
| `cell0Pos` | `[13.2, 0.0, 6.0]` | 格 (0, 0, 0) 的中心位置，网格 0 的这一点是观测坐标的原点 |
| `rotationY` | `0.0` | 绕 y 轴的旋转（度） |
| `halfSize` | `[8, 1, 5]` | 每个方向的格数上限，格的下标从 −halfSize 到 +halfSize |
| `cellSize` | `[1.2, 1.0, 1.2]` | 一格的大小 |
| `occupiedCells`、`occupiedMin`、`occupiedMax` | `23`、`[-6, -4]`、`[4, 3]` | 被工作台占用的格数和范围（x, z 下标） |

### 4.8 stations：工作台

| 字段 | 说明 |
|---|---|
| `count` | 工作台数 |
| `unregisteredAttachStations` | 没有登记在网格上的工作台名字（例如出菜口），它们的格子按碰撞体的范围推算 |
| `list` | 每个工作台一项 |

`list` 里每一项：

| 字段 | 例子 | 说明 |
|---|---|---|
| `object` | `"workstation_cooker_01 (1)"` | 物体名字 |
| `kind` | `"Hob"` | 类型（观测文档 3.1 节）：`Counter`、`Hob`、`ChoppingBoard`、`Crate`、`Bin`、`PlateReturn`、`DryingRack`、`Sink`、`ServingWindow`、`Fryer`、`CornerCounter` 等 |
| `entityId` | `12` | 实体 id |
| `grid` | `0` | 所在的网格 |
| `center` | `[15.6, 0.0, 1.2]` | 占用的格子中心的平均位置 |
| `cellMin`、`cellMax` | `[2, -4]`、`[2, -4]` | 占用的格子范围（x, z 下标） |
| `width`、`length` | `1`、`1` | 沿网格 x、z 方向占几格 |
| `components` | `["ServerFlammable", "ServerAttachStation", ...]` | 游戏组件的名字，用来识别类型 |
| `onFire`、`fireStrength` | `false`、`0.0` | 是否着火、火势（只有会着火的工作台有） |
| `item` | `{"object": "utensil_pot_01 (1)", "entityId": 3}` | 台上的物品，没有为 `null`。详情在 `items` 里按 `entityId` 查 |
| `dispenses` | `"Seaweed"` | 食材箱发的食材（只有食材箱有） |
| `registered`、`boundsMin`、`boundsMax` | `false`、… | 只有没登记在网格上的工作台有：碰撞体的范围 |

### 4.9 items：物品

所有作为游戏物体存在的物品：食材、盘子、盘子堆、锅、灭火器等，不管在厨师手上、工作台上还是地上。装在容器里的东西（锅里的米、盘子上的菜）不是单独的物体，写在容器的 `contents` 里。

| 字段 | 例子 | 说明 |
|---|---|---|
| `object` | `"SushiFish"` | 物体名字 |
| `entityId` | `66` | 实体 id |
| `pos` | `[9.6, 0.53, 9.6]` | 位置 |
| `attached` | `true` | 是否附着在厨师或工作台上（`false` = 在地上或在空中） |
| `velocity`、`kinematic` | `[0.0, 0.0, 0.0]`、`true` | 刚体的速度、是否不受物理控制 |
| `heldBy` | `0` | 拿着它的厨师的 `player`（只有被拿着时有） |
| `onStation` | `{"object": ..., "entityId": 24, "pos": [...]}` | 所在的工作台（只有放在台上时有） |
| `components` | `[...]` | 游戏组件的名字 |
| `ingredient`、`composition` | `"SushiRice"`、`"SushiRice"` | 食材（单个食材才有） |
| `contents`、`capacity` | `["SushiFish", "Seaweed"]`、`100` | 容器里的东西、容量（盘子、锅等容器才有） |
| `isPlate`、`reserved` | `true`、`false` | 是盘子；是否被预留 |
| `plateStack`、`stackSize`、`stackItems` | `"ServerCleanPlateStack"`、`3`、`[80, 86, 92]` | 盘子堆：类型、盘子数、每个盘子的实体 id（从下到上） |
| `cooking` | `{"state": "Progressing", "progress": 0.0, "cookingTime": 12.0, "cookingType": "Pot"}` | 烹饪状态（锅、炸篮才有）。`state`：`Idle`（空的）、`Progressing`（在煮）、`Completed`（熟了）、`OverDoing`（熟了，再煮下去会焦）、`Ruined`（焦了）；`cookingType` 区分锅（`Pot`）和炸篮（`DeepFatFryer`） |
| `chopProgress` | `0.143` | 切菜进度，0–1（能切的食材才有） |
| `nextPrefab` | `{"object": "ChoppedSushiFish", "ingredient": "SushiFish"}` | 切好以后变成什么（能切的食材才有） |

`contents` 和订单里的食材用同一种写法：单个食材写名字（`SushiFish`）；加工过的写成 `加工方式[状态](里面的东西)`，例如 `Pot[Cooked](SushiRice)` 是锅里煮熟的寿司饭；几样东西合在一起用 ` + ` 连接。

### 4.10 washing：水槽

每个水槽一项。

| 字段 | 说明 |
|---|---|
| `object`、`entityId`、`pos` | 物体名字、实体 id、位置 |
| `plateCount` | 水槽里的脏盘子数 |
| `cleaningTimer` | 当前这个盘子已经洗了多久（秒） |
| `cleanPlateTime` | 洗一个盘子要多久（秒） |

## 5. 读取

```python
from oc2rl.recording import episode_arrays, find_episodes, load_episode

for path in find_episodes(录像根目录):
    ep = load_episode(path)       # 原始快照、动作 [T, 厨师数, 4]、terminal、source、数据完整性警告
    arrays = episode_arrays(ep)   # 用当前的编码器编码：obs 每项 [T + 1, ...]、actions [T, 厨师数 × 4]、rewards、terminated
```

`load_episode` 会检查数据完整性，问题写进 `ep.warnings`：帧数不连续、文件没写完（游戏崩溃）、缺 `meta.json`、终止行和 `end` 对不上。

`episode_arrays` 的观测和动作与 `OC2Env` 的观测空间、动作空间一致，奖励是分数增量（不含塑形），只有回合真正结束时最后一步的 `terminated` 为真。

`rl/scripts/inspect_recording.py` 打印每一局的统计：关卡、来源、结束原因、步数、分数、交单数、有火的步数、每位厨师的空闲比例、方向分布和 J、K、L 按下的次数，以及数据完整性的警告；加 `--encode` 再报告编码器的警告。

```
cd rl
uv run python scripts/inspect_recording.py              # 默认的录像目录里的所有局
uv run python scripts/inspect_recording.py <目录> --encode
```
