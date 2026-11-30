# Overcooked! 2 双人强化学习 · Teacher V2

这个项目把 Windows 上的 Steam 版《Overcooked! 2》接入 Gymnasium，在 Linux 服务器上用 PyTorch PPO 训练一个同时控制两名厨师的 Teacher。Teacher 的输入来自游戏内部状态，包括当前订单、厨师、工作台和散落物品。当前训练关卡是 **Story 1-2，本地双人 Survival**。

## 实验环境

以下是本项目实际使用的配置。部署时可以使用自己的游戏安装路径、SSH 地址和 GPU 编号。

| | Windows 游戏端 | Linux 训练端 |
|---|---|---|
| 主要工作 | 运行游戏，采集状态，执行两名厨师的联合动作，返回观测和奖励 | 接收观测，用 GPU 计算动作，收集 rollout 并更新策略 |
| 运行环境 | Steam 版 Overcooked! 2，Unity 2017.4，BepInEx 5.4.21 x86，HarmonyX | Python 3.11，PyTorch 2.4.1 + CUDA 12.1，NVIDIA RTX A6000；本次实验使用物理 GPU 5 |
| Python 依赖 | Gymnasium 1.4.0，NumPy 1.26.4 | Gymnasium 1.1.1，NumPy 1.26.4，TensorBoard 2.20.0 |
| 本次配置 | Intel Iris Xe 集成显卡，1280 × 720 窗口模式，开启垂直同步；Mod 使用 .NET SDK 8.0.428 编译 | Compositional Embedding，随机初始化，Seed 42，使用分阶段奖励 `stage_shaping_v1` |

两端通过 SSH 反向隧道连接。训练端每次发送一个双人联合动作，Windows 端请求推进 **0.2 秒模拟时间**，在游戏帧边界暂停后返回新状态。等待下一次决策期间，游戏保持冻结。

## 神经网络和策略分别看哪个文件？

**看网络结构，打开 `teacher_policy/model.py`；看策略怎么选动作，仍然打开这个文件，找 `joint()`；看 PPO 怎么更新策略，打开 `teacher_policy/ppo.py`。**

| 想了解的问题 | 文件和入口 | 具体作用 |
|---|---|---|
| 食物怎样表示？ | [model.py](teacher_policy/model.py) · `ObjectFeatures` | 支持两种方式：`id` 直接查询物品向量；`compositional` 将食材及有序加工步骤组合为 64 维向量，例如土豆 → 切配 → 油炸。 |
| 神经网络长什么样？ | [model.py](teacher_policy/model.py) · `Teacher.forward()` | 将全局状态、订单、厨师、工作台和物品编码为 128 维实体向量，经过 **2 层、4 头 Transformer**。共享 Actor 为每名厨师输出动作分数，集中式 Critic 从全局向量估计状态价值。 |
| 两名厨师怎样选动作？ | [model.py](teacher_policy/model.py) · `joint()` | 将每名厨师的 15 个输出拆成四组：移动方向 9 选 1、拿放 2 选 1、加工或投掷 2 选 1、冲刺 2 选 1。训练时采样动作，确定性推理时取每组概率最大的动作。只有已加入的厨师参与联合动作概率和熵的计算。 |
| PPO 怎样学习？ | [ppo.py](teacher_policy/ppo.py) · `advantages()`、`update()` | 计算 GAE 优势和回报，再根据联合动作的概率、状态价值及熵更新 Actor 和 Critic。 |
| 一轮训练怎样跑起来？ | [reward_run.py](teacher_policy/reward_run.py) | 连接远程 Gym，反复调用模型和 `env.step()`，收集一轮 rollout，执行 PPO 更新。这个文件也提供预检、推理和评估入口。 |
| 正式实验从哪里启动？ | [reward_train.py](teacher_policy/reward_train.py) | 管理多轮训练、累计步数、Checkpoint、断点恢复和独立评估。 |

当前 PPO 配置为每轮 **2048 步**、batch size **256**、**10 个 epoch**，学习率 `3e-4`，折扣系数 `0.99`，GAE λ `0.95`，裁剪范围 `0.2`。

## 环境和奖励代码

- [encoding_v2/__init__.py](encoding_v2/__init__.py) 将原生快照转换为 Gymnasium 字典观测，定义固定物品编号、工作台编号和有效行掩码。
- [entity_env/native/](entity_env/native/) 是 Windows 游戏 Mod 的 C# 源码。[KitchenSnapshot.cs](entity_env/native/KitchenSnapshot.cs) 读取游戏状态，[NativeAction.cs](entity_env/native/NativeAction.cs) 执行厨师动作。
- [gym_v2.py](entity_env/gym_v2.py) 提供 `reset()` 和 `step()`；[server.py](entity_env/server.py) 将游戏环境提供给远程客户端。环境支持 Story 1-2、1-3 和 2-1。
- [reward_shadow/manager.py](reward_shadow/manager.py) 负责分阶段奖励和去重，[weights.json](reward_shadow/weights.json) 保存各阶段数值。实验可选原生分差 `score_delta` 或分阶段奖励 `stage_shaping_v1`。
