# 录制

把操作和世界状态按训练环境同样的格式录下来：每一步是“状态 sₜ、动作 aₜ、下一状态 sₜ₊₁”。录像用来训练 world model，以后也可能用作模仿学习的数据。

录像有两个来源，格式相同，读取方法也相同：

| 来源 | `source` | 怎么录 | 默认存在哪里 |
|---|---|---|---|
| 人类录制 | `human` | 游戏里按 F1（第 1、2 节） | `%USERPROFILE%\AppData\LocalLow\Team17\Overcooked2\OC2Modding\recordings\` |
| 模型录制 | `policy` | Python 端在 `OC2Env` 外面套一层录制（第 6 节） | `rl\recordings\` |

- 游戏端：`OC2Modding/RLRecorder.cs`（人类录制）、`OC2Modding/StateSnapshot.cs`（世界状态，和 F12 快照相同）
- Python 端：`rl/src/oc2rl/recording.py`（读取、编码、模型录制）、`rl/src/oc2rl/collect.py`（随机策略、同时驱动多个游戏）、`rl/scripts/record_policy.py`（录策略的操作）、`rl/scripts/inspect_recording.py`（查看统计）

观测编码、动作、训练环境见 [rl_obs_encoding.zh-CN.md](rl_obs_encoding.zh-CN.md)（下文简称“观测文档”），安装和调试按键见 [rl_setup.zh-CN.md](rl_setup.zh-CN.md)。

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

一局一个目录：`<录像根目录>\<开始时间>_level<关卡编号>\`，例如 `20261202_223235_673_level2`（根目录见开头的表；几个进程同一毫秒开局时，目录名后面加 `_1`、`_2`）。目录里有两个文件，都是 UTF-8 的 JSON 文本：

| 文件 | 格式 | 内容 |
|---|---|---|
| `meta.json` | 带缩进的 JSON | 这一局的信息（3.1 节） |
| `steps.jsonl.gz` | gzip 压缩的 JSON Lines，每行一个 JSON 对象 | 每个步边界一行（3.2 节）。人类录制在游戏的 Mono 不支持 gzip 时退回不压缩的 `steps.jsonl` |

### 3.1 meta.json

开局时先写一份（`end` 为 `null`），这一局结束时补全。游戏崩溃时 `end` 留空。

| 字段 | 例子 | 说明 |
|---|---|---|
| `format` | `1` | 格式版本 |
| `source` | `"human"` | 数据来源：人类录制为 `human`，模型录制为 `policy` |
| `policy` 等 | `"random"` | 只有模型录制有：策略和它的参数（第 6 节） |
| `startedAt` | `"2026-12-02 22:32:35.673"` | 开始时间（本机时间） |
| `framesPerStep` | `6` | 每步帧数 |
| `frameRate` | `60` | 每秒帧数，每帧的游戏时间 = 1 / `frameRate` |
| `inputMode` | `"quantized"` | 输入方式：人类录制为按步量化 `quantized`（第 1 节），模型录制为 `policy` |
| `chefs` | `2` | 厨师数，即每行 `actions` 的组数 |
| `level` | `{"levelConfig": "Sushi_1_2_2P", "levelId": 2, ...}` | 关卡，和快照的 `level` 相同（4.2 节），第一行写好后填入 |
| `end` | `"done"` | 结束原因：`done`、`truncated`、`left`、`stopped`、`bridge`、`quit`、`error`（第 2、6 节） |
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
| `actions` | 从这一行的状态走到下一行用的动作，每位厨师一组 `[方向, J, K, L]`，厨师按 `player` 排序（观测文档 7.2 节）。方向 0–8（观测文档 8.2 节），J、K、L 为 0 或 1（1 = 这一步按住）。最后一行可能为 `null`，见下 |
| `snapshot` | 这一步开始时的世界状态（第 4 节） |

n 行数据就是 n 个状态、n − 1 个转移。最后一行有两种：

| 最后一行的 `actions` | 含义 | 什么时候 |
|---|---|---|
| `null` | 后面没有动作了，前面的转移都完整 | 回合结束（`done`）；模型录制的截断（`truncated`）、中途停止（`stopped`）、重开（`left`） |
| 不为 `null` | 这个动作执行了，但没有看到结果，读取时丢掉 | 人类录制的中途停止、离开关卡；模型录制掉线（`error`） |

是否终止（回合真正结束、后面没有状态了）只看 `end == "done"`，不看最后一行是不是 `null`。截断只是不录了，游戏本身还在继续。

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
    arrays = episode_arrays(ep)   # 用当前的编码器编码：obs 每项 [T + 1, ...]、loose_ids [T + 1, 64]、actions [T, 厨师数 × 4]、actions_onehot [T, 厨师数, 12]、rewards、terminated
```

`load_episode` 会检查数据完整性，问题写进 `ep.warnings`：帧数不连续、文件没写完（游戏崩溃）、缺 `meta.json`、`end` 为 `done` 但最后一行不是终止行。`ep.terminal` 按 `end == "done"` 判断；没有 `end` 时（游戏崩溃）按最后一行是不是 `null` 判断。

`episode_arrays` 的观测和动作与 `OC2Env` 的观测空间、动作空间一致，奖励是分数增量（不含塑形），只有回合真正结束时最后一步的 `terminated` 为真。`actions_onehot` 是同一批动作的 one-hot 编码（方向 9 维 + J、K、L），把动作当作网络输入时用它，见观测文档 8.7 节。`loose_ids`（`[T + 1, 64]` int64，补位为 `-1`）记录每帧各散放物品槽位的 `entityId`，不进观测空间，供 world model 训练时跨帧对齐散放物品。

`rl/scripts/inspect_recording.py` 打印每一局的统计：关卡、来源、结束原因、步数、分数、交单数、有火的步数、每位厨师的空闲比例、方向分布和 J、K、L 按下的次数，以及数据完整性的警告；加 `--encode` 再报告编码器的警告。

```
cd rl
uv run python scripts/inspect_recording.py              # 人类录制和模型录制的默认目录里的所有局
uv run python scripts/inspect_recording.py <目录> --encode
```

## 6. 模型录制

在 Python 端录下策略在真游戏上的操作，格式和人类录制相同（`source` 为 `policy`）。

### 6.1 怎么录

`recording.RecordEpisodes` 是一个 Gymnasium wrapper，套在 `OC2Env` 外面：

- 每次 `reset` 拿到真实的第一帧时开始一局，每次 `step` 写一行：这一步开始时的状态 sₜ 和发给游戏的动作 aₜ。录下的动作就是发给游戏的动作。
- 原始快照从 `env.unwrapped.last_snapshot` 读。录制层和环境在同一个进程里（向量环境里是同一个子进程），快照不经过 `info`，不会在进程之间传来传去。
- 要套在最外层（`TimeLimit` 外面），才能看到截断。`env.make_env(..., record_dir=...)` 已经按这个顺序套好，并在 meta 里记下游戏的地址 `game`。
- `every`：每几局录 1 局（只数真正开始了的局，容错模式下加载中的占位不算）；`make_env` 里是 `record_every`。
- 写盘是同步的：每行序列化后直接写进 gzip 文件，每步约 0.3 KB。

一局的结束方式（meta 的 `end`）：

| `end` | 什么时候 | 最后一行 |
|---|---|---|
| `done` | 回合结束 | 终止状态，`actions` 为 `null` |
| `truncated` | `TimeLimit` 到了 | 截断时的状态，`actions` 为 `null` |
| `stopped` | 还没结束就 `close()`（例如 Ctrl+C） | 同上 |
| `left` | 还没结束就又调了 `reset()` | 同上 |
| `error` | 掉线、通信出错、离开了厨房 | 最后一个动作没有看到结果，留在最后一行，读取时丢掉 |

### 6.2 随机策略

`rl/scripts/record_policy.py` 目前只有随机策略，用来给 world model 采集覆盖面广的数据。

每位厨师各自随机，选中的动作平均保持 `--hold` 步（默认 5 步，0.5 秒）再换：每步换动作的概率是 1 / hold，换的时候方向在 0–8 里均匀选，J、K、L 各自一半概率按住。不每步都重新采样，是因为：

- 方向每 0.1 秒换一次的话，厨师基本在原地抖动，走不到厨房的另一头；
- J、K 每步都有一半概率换状态，就没有“按住 K 瞄准、松开投掷”这类要按住几步的操作。

保持几步再换，覆盖的状态多得多，而且动作仍然和状态无关。meta 里额外记 `policy`（`random`）、`hold`、`seed` 和 `game`（游戏的地址）。

实测（寿司 1-2，4 局）：两位厨师各自走过厨房里 60 多个格子，每局拿起物品约 30 次、物品飞行约 200–400 步；但几乎碰不上完整的烹饪链（锅里一直没有米，切菜只出现过 4 步，没有交单）。所以随机数据主要提供移动、碰撞、拿放、投掷和订单计时的规律，烹饪相关的规律要靠人类录制和以后训练中的策略。

### 6.3 同时录多个游戏

`record_policy.py` 和训练一样读 `--games`（默认 `games.toml`，格式见 `games.example.toml`；没有这个文件时连 `--host`、`--port`），用 `env.make_vector_env` 给每个游戏开一个子进程，录制在各自的子进程里进行：

- 每个游戏的环境由 `make_env(..., record_dir=...)` 套上 `RecordEpisodes`，各写各的录像，目录名靠开始时间区分，meta 的 `game` 记着是哪个游戏录的。
- 和训练一样是容错模式：开局在后台进行；某个游戏没开或掉线时，其他游戏照常录，它恢复后自动接回来。掉线中断的那一局以 `error` 结束。
- `--episodes` 是所有游戏加起来的完整局数（`done` 或 `truncated`），不按游戏平均分；跑得快的游戏录得多。到数以后，其他游戏上没打完的局在关闭时以 `stopped` 结束，也会留下录像（前面的转移都完整，照样能用）。几个游戏在同一步结束时都算数，所以完整局数可能比 `--episodes` 多一两局。
- `--episodes 0` 不限局数，一直录到按 Ctrl+C。
- **Ctrl+C**：子进程忽略 Ctrl+C（`make_env` 的 `ignore_interrupt`），主进程走完当前这一步再正常关闭，每个游戏上正在录的局以 `stopped` 结束。再按一次强制退出，正在录的局可能写不完（读取时会提示文件没写完，已写的行照样能读）。
- 每局的关卡从 `--levels` 里随机选。
- 主循环在 `collect.collect`：每个游戏一个随机策略，加载中、掉线时的占位步不计步数。

```
cd rl
uv run python scripts/record_policy.py --episodes 6                        # games.toml 里的所有游戏
uv run python scripts/record_policy.py --games lan.toml --episodes 30
uv run python scripts/record_policy.py --levels 7 --episodes 3 --max-steps 600
uv run python scripts/record_policy.py --episodes 0                        # 不限局数，按 Ctrl+C 停
```

游戏要先开好、装好 mod、本地双人、在地图上选好生存模式（和训练相同，见观测文档 14.4 节）；一台机器开多个游戏见 [rl_setup.zh-CN.md](rl_setup.zh-CN.md) 第 4 节。

单个游戏实测：寿司 1-2 一局（1301 步）约 35 秒，相当于 3.7 倍实时速度。

### 6.4 训练时录制

训练时顺便录下一部分对局，覆盖策略从差到好会经过的状态：

```
cd rl
uv run python scripts/train_ppo.py --record-every 10          # 每个游戏每 10 局录 1 局
uv run python scripts/train_ppo.py --record-every 1 --record-dir D:\oc2_recordings
```

- 录像默认存在 `runs\<时间>\recordings\`，继续训练（`--resume`）时还写进同一个训练目录。`config.json` 里记着 `record_every`、`record_dir`。
- 录下的动作是训练时按策略分布**采样**、实际发给游戏的动作，不是最可能的动作；meta 的 `deterministic` 为 `false`。
- meta 额外记 `policy`（`ppo`）、`run`（训练目录）、`trainStep`（这一局开始时的训练步数）、`update`（这一局开始时已经更新了几次，checkpoint `ckpt_<update>.pt` 的编号就是它）。训练步数由主进程在每次 rollout 开始时推给各环境的录制层（`envs.set_attr("live_meta", ...)`），所以是开局之前最近一次 rollout 开始时的值，误差在一次 rollout（默认每个游戏 1024 步）以内。
- 截断（`max_episode_steps`）的局以 `truncated` 结束，最后一个转移保留；掉线中断的局以 `error` 结束。
- 训练结束或按 Ctrl+C 时，没打完的局以 `stopped`（或 `error`）结束。
- 体积：每步约 0.3 KB。100 万步全录约 300 MB，`--record-every 10` 时约 30 MB。

### 6.5 待定

- **加载 checkpoint 录制**：`record_policy.py` 加上 `--checkpoint`，可选确定性或随机采样。
