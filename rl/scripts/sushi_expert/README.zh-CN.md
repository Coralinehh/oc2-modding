# Story 1-2 双厨寿司演示

先启动已安装本仓库 RL Bridge 的游戏，进入本地双人 Survival 世界地图。确保其他录制器已释放游戏控制。在仓库根目录打开 PowerShell，运行以下命令。

```powershell
cd rl
$env:PYTHONPATH = "scripts;src"
uv run python -m sushi_expert --seed 42
```

脚本会进入 Story 1-2 并运行一局。两名厨师并行煮饭、切鱼、装盘和送餐，有合适路线时会向锅投生米、向砧板投生鱼。饭熟时优先接饭或移锅；经过正在切鱼的队友时优先从身后绕行。终端会显示送餐数及投掷结果。按 Ctrl+C 可提前结束并释放控制。
