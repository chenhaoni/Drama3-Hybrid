# Drama 3 Hybrid · 本地配音工作台

**Built with Fish Audio**　[English](README.md) · [交互实测与配置助手](https://huggingface.co/spaces/Naonao257/Drama3-Hybrid) · [安装](docs/install.md) · [技术手册](docs/index.md) · [Agent 入口](llms.txt)

> **v0.1 · 公开预览版**　这是首个公开版本。首次安装或更换驱动时可能遇到兼容问题。欢迎在 [GitHub Issues](https://github.com/chenhaoni/Drama3-Hybrid/issues) 反馈问题、分享实测或提出建议，尤其期待实体 8、12、16 GB 显卡和 32 GB 内存主机的结果。请附显卡型号、驱动版本及复现步骤，隐去用户名、本机路径和凭证，避免上传私人录音。

把多角色台词保存成 44.1 kHz WAV。工作台会读取可用显存、内存和 Windows 提交余量，给出运行建议。你也可以用命令行、REST 或 MCP 串行生成。

![同一台 RTX 5090 限额 24 GiB，生成同一批 59.54 秒台词，基线 266.37 秒，混合引擎 36.01 秒](assets/comparison-zh.svg)

**3 个角色，18 句台词，59.54 秒成音。** 模型和角色就绪后，24 GiB 档平均用时从 266.37 秒降至 36.01 秒。7.40× 是这批台词的吞吐提升。另一次从启动工作进程到首句完整波形的计时为 33.78 秒，参考码已准备好。

| 档位 | 本地显存采样峰值 | 基线用时 | 混合引擎用时 | 成音时长 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| 24 GiB · FP8 | 14.37 GiB | 266.37 s | **36.01 s** | 59.54 s | 7.40× |
| 16 GiB · FP8 | 12.38 GiB | 310.05 s | **44.10 s** | 59.54 s | 7.03× |
| 12 GiB · FP8 | 10.39 GiB | 超出提交限额 | 142.75 s | 59.54 s | 需留意整机提交余量 |
| 8 GiB · W8 | 6.00 GiB | 超出提交限额 | 111.47 s | 54.01 s | 有损，需检查尾音 |

所有结果来自同一台 RTX 5090 和 127.11 GiB 主机的限额实验。尚未在实体小显存卡或 32 GB 内存主机验证。6.00 GiB 是一次采样峰值，不能据此推断最低显存。W8 的一组独立对照有 2/5 句触及长度上限。[对照方法与逐句数据](docs/measurements.md) · [质量与限制](docs/limits.md)

## 在自己的电脑上配音

![工作台预览，示例硬件和台词，输出目录已替换为占位路径](assets/studio-zh.png)

*工作台界面预览。硬件数值、路径与台词均为示例。*

1. 准备 Windows x64、兼容 CUDA 的 NVIDIA 显卡与驱动、Git 和 [uv](https://docs.astral.sh/uv/)。阅读[安装准备与许可](docs/install.md)，选择有充足空间的短英文路径。
2. 打开 PowerShell 执行以下命令。安装脚本会下载并核对约 42 GB 的模型，另建约 32.3 GiB 缓存。已有固定版本可[复用](docs/install.md)。

```powershell
git clone https://github.com/chenhaoni/Drama3-Hybrid.git
Set-Location Drama3-Hybrid
.\bootstrap.ps1
```

3. 双击 `启动本地配音工作台.cmd`，选择保存目录，加载引擎，先试一句短台词。工作台仅监听本机。首次安装流程仍待独立新机验证。

[工作台与 REST / MCP](studio_web/README.md) · [从 CLI 到 WAV](docs/start.md) · [完整技术文档](docs/TECHNICAL_DEEP_DIVE.md) · [数据复核](docs/agent.md)

## 使用范围

**项目原创部分**　原创代码、工作台、文档和示例采用 [MITNC-1.0](LICENSE)。符合许可条件的使用者可以商用。第 2 条排除了 Anthropic 及该条定义的其他主体。再分发时须保留规定的声明，并确保第 2 条继续适用于相关衍生作品。

**上游材料**　本项目使用的 Drama 3 权重及 Fish Speech 代码仍适用 [Fish Audio Community License v1.0](LICENSE-Fish-Audio.txt)。商用前请核对该协议的条件。提供协议所定义的托管服务需与 Fish Audio 另签书面协议。其他第三方权利仍然有效。请只使用已获授权的录音和文本，勿将工作台暴露到公网。

[署名与改动](NOTICE) · [v0.1 快照随附许可](https://github.com/chenhaoni/Drama3-Hybrid/blob/v0.1/LICENSE)

## 致谢与思路启发

[Strata](https://github.com/Niko1221/Strata/tree/296b59d2f73c8f04a805df29c2fa97655adace78) 启发了我们按专家分配显存与主机内存的做法。感谢 Fish Audio 和 [Nebuluss/Drama-3](https://github.com/Nebuluss/Drama-3/tree/713d9520b6d39df200cde08d31074dffa1ffdfab) 提供模型与运行时支持，也感谢 [audio.cpp](https://github.com/0xShug0/audio.cpp/tree/d7d8dd26f5e9edd43098678ed2e7f88524ee58e5) 为 CPU 推理调研提供参考。
