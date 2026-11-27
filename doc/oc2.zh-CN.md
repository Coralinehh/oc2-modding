# 《胡闹厨房 2》（Overcooked! 2）

[English](oc2.md) | 简体中文

本文汇总了逆向分析 Steam 版《胡闹厨房 2》时记录的一些信息，也列出了 Epic Games 版的运行环境供对照。

## Steam 版（稳定分支）

| 项目 | 原文记录的值 |
| --- | --- |
| Unity 版本 | `v2017.4.8.5945332` |
| CLR 运行时版本 | 2.x（具体版本未注明） |
| 架构 | x86 |
| 已验证可用的 BepInEx 版本 | `BepInEx_x86_5.4.21.0` |
| .NET Framework | `net35` |
| `CodeVersion`（连接客户端时使用） | `17` |

### 2023 年 5 月 30 日更新

这次更新导致 Unity Explorer 无法使用，而它是模组开发中很有用的工具。要将 Windows 上的 Steam 版游戏回退到此次更新之前的版本，请参照[旧版游戏下载指南](https://www.reddit.com/r/Steam/comments/611h5e/guide_how_to_download_older_versions_of_a_game_on/)，在 Steam 控制台运行：

```text
download_depot 728880 728881 4304367197445674355
```

## Epic Games 版

| 项目 | 原文记录的值 |
| --- | --- |
| Unity 版本 | `v2018.4.32.16491613` |
| CLR 运行时版本 | `4.0.30319.42000` |
| 架构 | x64 |
| 已验证可用的 BepInEx 版本 | `BepInEx 6.0.0-pre.1` |
| .NET Framework | `net46` |
| `CodeVersion`（连接客户端时使用） | `17` |
