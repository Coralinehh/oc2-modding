# Story 1-2 双厨 Expert 录制

在 Windows PowerShell 中从仓库根目录运行。需要已配置好本地 RL Bridge 的《胡闹厨房 2》、本地双厨 Survival 和可进入的 Story 1-2。游戏先进入双人世界地图。每次只开一个控制客户端。采集使用原生六帧步进，Python 端无需模型权重或 GPU。

## 准备环境

以下命令适用于 Python 3.11。使用已有采集环境时，可直接设置 PYTHONPATH。Bridge 环境配置见 [RL 环境说明](../doc/rl_setup.zh-CN.md)。

```powershell
py -3.11 -m venv .venv-expert
.\.venv-expert\Scripts\Activate.ps1
python -m pip install "numpy==1.26.4" "gymnasium==1.4.0"
$env:PYTHONPATH = 'rl/src'
python -B -m expert_sushi.trial --help
python -B -m unittest -v expert_sushi.test_collect
```

## 单局与批量采集

推荐使用多订单并行策略。下面第一条命令录一局，第二条命令启动可续采的批量任务，应按需要选择。

```powershell
python -B -m expert_sushi.trial multi 42 --limit 24000
python -B -m expert_sushi.collect --target 300000 --first-seed 1000 --limit 24000
```

单局模式也支持 `fixed`（固定分工）和 `dynamic`（动态单订单）。单局写入 `data/expert_sushi_pilot/`。批量任务默认写入 `data/expert_sushi_formal/`，可用 `--root` 改目录。每局结束后核对原生送餐、动作回读、六帧边界与观测。自然终局且至少成功送出两单才计入批量目标。每十万条保存阶段性质量清单。已有的两局指定 Multi 试录若在本地存在且通过复核，会计入累计目标；新克隆的仓库从零开始。

要在当前局结束后暂停，在第二个 PowerShell 窗口从仓库根目录运行：

```powershell
New-Item -ItemType File -Path data/expert_sushi_formal/PAUSE -Force
```

恢复时将 PAUSE 改名，然后重新运行同一条批量命令。打开 `data/expert_sushi_formal/report.html` 可查看累计进度。每局的 `raw/` 保存原始快照与动作，`schedule.jsonl.gz` 保存任务和交互证据。保留的录像需另行审核 BC 资格。

## 回放和投掷实验

```powershell
python -B -m expert_sushi.summary
python -B -m expert_sushi.playback
```

先有本地试录才能汇总或回放。playback 为各策略自然终止的最高分试录生成 full_replay.html。也可直接打开同目录的 replay.html，选择本机的 steps.jsonl.gz。

`expert_throw` 是独立的标定和实验入口。批量入口只执行 Multi。需要实机标定时可运行 `python -B -m expert_throw.probe_b --count 1`，按食材和设施命中／队友接取分别试一次。该命令会重置游戏多次，请先结束其他录制。参数 `--count` 是每一类的尝试数。

`expert_sushi/support/` 包含运行这些脚本需要的寻路、目标选择、事件识别和快照校验代码。离线回放回归依赖本地历史录像，可用 `python -B -m unittest -v expert_sushi.test_replay` 运行；缺少历史录像时会显示跳过。
