# 在 Windows 上安装

[English](en/install.md) · [项目首页](../README.zh-CN.md) · [工作台与 MCP](../studio_web/README.md) · [CLI](start.md)

这是一套针对固定版本 Drama 3 的本地研究工具。发布脚本可从公开源组装依赖，独立新机的完整安装与合成仍待验证。原始实测在已有的研究环境中完成。

## 安装前

- Windows x64、可运行 PyTorch 2.8.0 cu129 的 NVIDIA 显卡和驱动。硬件容量够用仍需满足驱动、算子和 Triton 的兼容要求。CPU 和磁盘负责分担存储与调度，合成需要 CUDA。
- 安装 [Git](https://git-scm.com/download/win) 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在 PowerShell 中确认 `git --version` 和 `uv --version` 可用。安装器使用 64 位 Python 3.12。
- 选一个短英文路径。默认下载约 42 GB 模型，另需约 30.04 GiB 专家库、2.23 GiB W8 缓存、虚拟环境和下载临时空间。建议预留 **100 GiB 以上**，这是空间预算估算。可用内存、提交余量和可用显存对选档均有影响。
- 阅读[本项目许可](../LICENSE)、[改动与署名](../NOTICE)和[上游许可](../LICENSE-Fish-Audio.txt)。项目原创部分采用 MITNC-1.0。Drama 3 和 Fish Speech 另受 Fish Audio Community License v1.0 约束，商用及托管服务请先核对第 III 节。工作台和接口仅供本机使用。不要公开录音、角色库或访问凭证。

## 首次安装

```powershell
git clone https://github.com/chenhaoni/Drama3-Hybrid.git
Set-Location Drama3-Hybrid
.\bootstrap.ps1
```

脚本在本目录建立 `.venv`。它从 PyTorch 取得 CUDA 12.9 版 torch 和 torchaudio，从 PyPI 安装其余依赖，再校验 [18 项模型清单](../tools/checkpoint.sha256)和专家排序。它会在隔离副本中给 Fish Speech 应用公开的帧回调补丁，并记录来源与摘要。模型文件保留原始格式。

已有**完整、逐字节匹配**的模型目录时，在新克隆中用下面的命令替换上面的最后一行。将示例路径换成包含 `config.json` 和全部分片的文件夹。程序只读该目录。运行时仍需能访问它，安装依赖和参考代码仍需联网。

```powershell
.\bootstrap.ps1 -Checkpoint 'D:\models\drama-3'
```

若要推迟大缓存的创建，可在安装命令末尾添加 `-SkipCache`。随后在首次合成前执行以下命令。

```powershell
.\run.ps1 study.engine_v2 prepare runs/cache
```

## 第一次运行

双击 `启动本地配音工作台.cmd` 或 `Start-Studio.cmd`。在本机打开 `http://127.0.0.1:7860/`，先看硬件建议，再选保存文件夹。先按默认设置生成一行无参考音的短句，核对 WAV 和结束原因。角色导入会单独使用 CUDA，请确保引擎空闲并取得录音授权。

| 问题 | 处理 |
| --- | --- |
| 脚本执行受限 | 用 `Get-ExecutionPolicy -List` 确认策略来源。若受组织策略管理，请遵循其要求。个人设备允许时，先审阅脚本，在当前终端用 `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` 允许本地脚本，关闭终端后失效。[微软说明](https://learn.microsoft.com/powershell/module/microsoft.powershell.core/about/about_execution_policies) |
| 下载中断 | 网络恢复后从同一目录重试原命令。安装器会重新核对文件。 |
| 文件哈希不匹配 | 对照清单和[固定来源](sources.md)，恢复原始文件。不要改清单绕过检查。 |
| 已有虚拟环境或旧版本 | 另选空目录重新克隆，保留原有数据。 |
| 路径编译报错 | 选择短英文路径，避免依赖 Windows 短文件名功能。 |
| 自动选档失败 | 检查可用显存、可用物理内存和整机提交余量。释放资源后重新读取，避免强制超额运行。 |
| 句尾拖长或停在上限 | 缩短句子，确认 `finish`，逐句试听。资源允许时切换到 FP8。 |

`.local`、`.venv`、`runs` 和自选目录中的输出均属本机数据。分享诊断信息前请移除绝对路径、音频、角色信息、合成文本与访问凭证。

## 复核公开材料

在仓库根目录执行 `python -B tools/verify.py`，只需 Python 3.10+ 标准库。也可在安装后使用 `.\.venv\Scripts\python.exe -B tools\verify.py`。该命令核对提交文件、公开数字和表格间关系，不下载模型或启动推理。
