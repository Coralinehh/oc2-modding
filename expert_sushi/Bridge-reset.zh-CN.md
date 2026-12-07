# Bridge 跨局加载修复与实机验收

原生关卡入口在世界地图仍在异步加载时会拒绝再次加载。旧 AwaitCommand 收到 reset 后立即调用 Load，下一局因此有机会撞上这个保护。现在请求通过 WaitingForScene 进入 Resetting，再回到 AwaitCommand。每个 LateUpdate 允许引擎继续推进，只有原有加载结束且先前派发的原生加载已经就绪时，才调用一次原有关卡入口。主机、会话、关卡索引及新厨房就绪检查继续生效。

## 文件与协议

- OC2Modding/RLBridge.cs 增加等待阶段、跨连接在途加载标记、真实时间截止、阶段日志，以及不阻塞 Unity 的待处理命令检查。等待中断连会取消尚未派发的请求。派发后客户端超时不会撤销 Unity 已接受的加载。
- rl/src/oc2rl/bridge.py 为每条连接的 reset 增加递增 request_id。进行中的同编号同目标请求合并并共享一个终态响应；连接内重发已消费编号会返回 duplicate_reset。重新建立连接后编号重新开始。旧客户端可继续发送无编号请求，但无法识别一个已完成的无编号请求是否被再次发送。
- expert_sushi/bridge_reset_regression.py 使用原有六帧环境和 Recorder，仅在独立目录录制。正式采集入口在本地取消跨种子尝试与局间固定等待，保留原有质量门槛。

## 实机结果

Steam Story 1-2，本地双厨 Survival。正常地图 reset 成功。重复发送同一 reset，原生日志记录合并，实际加载一次；完成后重发得到 duplicate_reset。

| 独立用例 | 原生证据 | 结果 |
|---|---|---|
| WorldMap 加载时断连 | 帧 14688 等待，14907 断开，期间 loading 一直为真 | 目标加载 0 次 |
| WorldMap 加载等待超时 | 帧 24990 等待，25046 返回 scene_transition_timeout | 目标加载 0 次 |
| WorldMap 加载时提交正常 reset | 帧 35412 开始等待，35695 派发，36057 就绪 | 等待 2.333 秒，整个 reset 8.713 秒，目标加载 1 次 |
| 原生加载已派发后超时、立即重连 | 4008 帧报告 round_ready_timeout；4010 帧进入 waiting_prior_dispatch；4660 帧确认上次加载就绪后才派发新请求 | 第二连接正常返回初始帧 |

三局均自然结束，每局 1,302 个状态、1,301 条转移，共 3,903 条。每步检查原生帧增量、双厨 readback、前一动作、Observation 范围及录制完整性。分局校验末帧无动作、终局状态、掩码及 T+1 个状态，不跨 reset 构造样本。这些是协议测试轨迹，不纳入 Expert 数据。

第一版候选在派发后超时的测试中暴露了新连接过早再次派发的问题。第二版增加跨连接加载保护后通过相同用例和以上三局验收。

## 复现

先正常进入本地双厨 Survival 世界地图。设置 PYTHONPATH 为仓库的 rl/src，使用项目 Python 执行以下命令。第一个参数指向本机正在运行的游戏日志，第二个参数必须为尚不存在的独立输出目录。探针还会监听当前用户标准 LocalLow 目录中的 Unity output_log.txt。

```text
python -Bu -m expert_sushi.bridge_reset_regression "<BepInEx/LogOutput.log>" "<独立输出目录>"
```

该测试会接管本机 Bridge 并进行真实 reset，应在正式采集暂停时执行。测试中的短截止时间仅用于故障注入。正式默认截止仍为 120 秒。
