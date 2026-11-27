# 《胡闹厨房 2》（Overcooked! 2）模组

[English](README.md) | 简体中文

OC2-Modding 是适用于《胡闹厨房 2》PC 版的通用模组开发框架。目前主要有两种用途：

- 游玩 [Archipelago 随机化器 / 多世界模式（MultiWorld）](https://archipelago.gg/games/Overcooked!%202/info/en)。配置和使用方法请参阅 Archipelago 网站。
- 在常规游戏中启用便利功能。安装后，编辑 `OC2Modding.cfg` 即可调整相关设置。

## 安装方法

1. 下载并解压[最新发布版](https://github.com/toasterparty/oc2-modding/releases)。
2. 双击 `oc2-modding-install.bat`，在弹出的文件选择窗口中选中游戏的 `.exe` 文件。
3. 启动游戏，进入主菜单后退出。
4. 用文本编辑器打开游戏安装目录下的 `BepInEx\config\OC2Modding.cfg`，按需调整设置。

## 从源码构建（仅供开发者参考）

1. 安装最新版 [.NET SDK](https://dotnet.microsoft.com/en-us/)。

2. 从游戏安装目录的 `Overcooked2_Data\Managed\` 中，将以下 8 个 DLL 文件复制到仓库的 `lib\` 目录：

   ```text
   Assembly-CSharp.dll
   Assembly-CSharp-firstpass.dll
   UnityEngine.CoreModule.dll
   UnityEngine.dll
   UnityEngine.PhysicsModule.dll
   UnityEngine.TextRenderingModule.dll
   UnityEngine.UI.dll
   UnityEngine.UIModule.dll
   ```

3. 在仓库根目录运行构建脚本：

   ```powershell
   .\tools\build.bat
   ```

   脚本会创建 `dist\` 目录，并将可供分发的模组文件放入其中。

4. 在仓库根目录运行安装脚本，并按提示完成安装：

   ```powershell
   .\dist\oc2-modding-install.bat
   ```

5. 如需调试，编辑游戏安装目录下的 `BepInEx\config\BepInEx.cfg`，启用控制台日志。
