---
title: Drama 3 Hybrid Inference
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: static
license: other
license_name: drama3-hybrid-nc-1.0
license_link: LICENSE
app_file: index.html
pinned: false
short_description: Local Windows speech engine with Studio, REST and MCP tools
tags:
- text-to-speech
- windows
- cuda
- inference
- benchmarks
---

# Drama 3 混合推理引擎

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [本地安装](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/install.md) · [工作台 · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.md) · [Agent 索引](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/llms.txt) · [自定义非商业许可](LICENSE)

**Built with Fish Audio**　·　[English](README.en.md)　·　[技术手册](docs/index.md)　·　[给 Agent](docs/agent.md)

> **v0.1 · 公开预览版**　这是首个公开版本。首次安装或更换驱动时可能遇到兼容问题。欢迎在 [GitHub Issues](https://github.com/chenhaoni/Drama3-Hybrid/issues) 反馈问题、分享实测或提出建议，尤其期待实体 8、12、16 GB 显卡和 32 GB 内存主机的结果。请附显卡型号、驱动版本及复现步骤，隐去用户名、本机路径和凭证，避免上传私人录音。

**3 个角色，18 句台词，59.54 秒成音。等待从 266.37 秒缩短至 36.01 秒。**

在同一台 RTX 5090 上，限定 24 GiB 显存预算、固定提示和种子，连续配音吞吐量达到本机 Windows FP8 分阶段基线的 **7.40 倍**。两轮共 36 句生成码和波形逐位一致。计时从模型和角色就绪后开始，基线免计模型切换耗时。启动到首句完整波形另需约 33.78 秒。

![24 GiB 档生成相同 59.54 秒音频的处理时间，基线 266.37 秒，混合引擎 36.01 秒](assets/comparison-zh.svg)

## 显存吃紧时，哪一档值得看？

| 显存预算 | 本地显存峰值 | 本机基线 | 混合引擎 | 音频时长 | 质量与结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| 24 GiB | 14.37 GiB | 266.37 s | **36.01 s** | 59.54 s | FP8 · 7.40× |
| 16 GiB | 12.38 GiB | 310.05 s | **44.10 s** | 59.54 s | FP8 · 7.03× |
| 12 GiB | 10.39 GiB | 提交超限 | **142.75 s** | 59.54 s | FP8 · 同码同波形 |
| 8 GiB | 6.00 GiB | 提交超限 | **111.47 s** | 54.01 s | W8 · 有损 |

- **硬件口径**　RTX 5090（475 W）、Ryzen 7 7800X3D、127.11 GiB 主存，Windows 11。表中是同机限额测试。实体小卡、物理 32 GB 主机与 32 GiB 无限制模式仍待实测。
- **比较口径**　同一检查点，基线采用 Nebuluss Windows FP8 offload 和完整 Codec。双方固定 32 行分块。默认 128 行生成了不同的音频，数据[单列](docs/measurements.md)。12 和 8 GiB 档基线两次都在装载时触发 20 GiB 进程提交限制，因此不报倍率。12 GiB 的输出核对使用放开主机限制的基线，A 模式下整机提交增量峰值为 23.12 GiB。
- **质量边界**　8 GiB 采用有损分组 INT8，100 条样本均正常结束。两套筛查通过，第一套有 [48 条提醒](docs/limits.md)。单人六组盲听为 3 胜、2 平、1 负，额外控制句 S1C 在 5 个种子中有 2 次触及长度上限。各档成立范围见[方法与限制](docs/limits.md)。

## 它做了什么？

把最常用的专家留在显存，其余放在锁页内存或按需读取。复用同一角色提示的共同部分，逐句重新采样。参考音单独编码，生成阶段的 Codec 驻留量从 4.58 降至 0.73 GiB。

[浏览四档实测](index.html) · [本地配置助手](plan.html) · [架构与数据流](docs/architecture.md) · [核对结果](docs/measurements.md)

## 在已配置的引擎上试用

此静态页面提供数据、说明和配置计算。实际生成需要已配置的 Windows 引擎、对应检查点与缓存。在引擎根目录保存 [requests.json](examples/requests.json) 后，先检查计划，确认精度与余量合适再运行批量命令。

```powershell
.\run.ps1 study.engine_v2 plan --free-vram 12 --available-ram 24 --commit-headroom 26
$out = "runs/demo-" + [guid]::NewGuid().ToString("N")
.\run.ps1 study.engine_v2 batch .\requests.json $out --cache runs/cache --target 12 --mode A --warm-slots 1792
```

示例输入单位为 GiB。自动规划的 1,792 行与战报手动固定的 1,536 行有别。[上手与导出 WAV](docs/start.md) · [参数](docs/reference.md) · [Python 接入](docs/api.md) · [数据 JSON](data/benchmarks.json) · [CSV](data/summary.csv)

独立研究项目。本页不提供模型、引擎安装包或私人声音。上游 [Drama 3](https://huggingface.co/fishaudio/drama-3) 及 [Fish Speech](https://github.com/fishaudio/fish-speech) 适用各自条款。[来源与许可](docs/sources.md) · [Notice](NOTICE.txt)

## 致谢与思路启发

[Strata](https://github.com/Niko1221/Strata/tree/296b59d2f73c8f04a805df29c2fa97655adace78) 启发了我们按专家分配显存与主机内存的做法。感谢 Fish Audio 和 [Nebuluss/Drama-3](https://github.com/Nebuluss/Drama-3/tree/713d9520b6d39df200cde08d31074dffa1ffdfab) 提供模型与运行时支持，也感谢 [audio.cpp](https://github.com/0xShug0/audio.cpp/tree/d7d8dd26f5e9edd43098678ed2e7f88524ee58e5) 为 CPU 推理调研提供参考。
