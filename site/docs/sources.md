# 来源、版本与发布范围

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [本地安装](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/install.md) · [工作台 · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.md)

**Built with Fish Audio**。这是独立的本地推理研究项目。Fish Audio 是上游模型和软件的提供者，本文的性能结论由本项目的测试产生。

## 上游来源

| 组件 | 本次使用的版本或位置 |
| --- | --- |
| [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) | `dd64a85cd82e9521f7202610ede97b367fc83946` |
| [Fish Speech](https://github.com/fishaudio/fish-speech/tree/1ff3c3ed2f80d3106a83909dd25b83129c3d816f) | `1ff3c3ed2f80d3106a83909dd25b83129c3d816f` |
| [Nebuluss Windows FP8 offload](https://github.com/Nebuluss/Drama-3/blob/713d9520b6d39df200cde08d31074dffa1ffdfab/runtime/fp8_offload.py) | `713d9520b6d39df200cde08d31074dffa1ffdfab` |
| 研究引擎 | `study.engine_v2`，冻结后在 M2 独立进程中测量 |
| 试验环境 | Windows 11 / Python 3.12.14 / PyTorch 2.8.0+cu129 / CUDA 12.9 / 驱动 617.14 |

M2 的基线由原始检查点、冻结的 Fish Speech 快照、第三方 Windows 暂存池和完整 Codec 组成。结论只适用于这套本地基线。其他后端、操作系统、驱动或官方在线服务的性能需要另行验证。

## 原始记录的指纹

以下为复核的索引值。核对静态发布包本身请用根目录 [SHA256SUMS](../SHA256SUMS) 与 [verify.py](../tools/verify.py)。

```text
M2 evidence.json
f05b3fcd42bc96fc2be4f1304de18578b1704deb53eb42191cf5d52a9f001550
M2 summary.csv
485d6f0d48ead5360f7818df768716129f54146420aace0bc7b84fbc4df708f7
M1 frozen.json
8dbf41224f249621742d0e3883277ae675744b64fc67f55b0855568c745288c1
FP8 experts.fp8
37594320abcad418b344787ca91de4d7df70e490cfa376d2ebf787112ab947d7
W8 codes + scales
5b1858a58c40dac11172ca066391ebcaf729417934596030ab18eb7e7a6a9f02
```

W8 值是按固定顺序汇总所有矩阵码和尺度摘要后得到的指纹。它不能用于直接校验单个 `.npz` 文件。FP8 值针对完整打包库。

## 包含与排除

公开资料包含说明页、资源计算器、汇总结果、归一化音量轮廓、示例请求和离线检查工具。无可播放的角色音频、私人参考音、声学码、模型权重、缓存、虚拟环境和原始试验目录。示例文本仅用于说明格式。

使用或分发上游材料前，请阅读对应版本的 [Drama 3 许可](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)、[Fish Speech 许可](https://github.com/fishaudio/fish-speech/blob/1ff3c3ed2f80d3106a83909dd25b83129c3d816f/LICENSE) 和 [Notice](../NOTICE.txt)。模型链接指向当前公开条款，实际使用时还需对照本地固定版本随附的协议。项目原创部分采用 MITNC-1.0，允许符合条件的使用者商用。第 2 条排除了 Anthropic 及其中定义的其他主体。再分发时请遵守第 1 条的声明和传递要求。Drama 3 权重与 Fish Speech 代码仍受 Fish Audio Community License v1.0 约束。商用须满足上游条件，提供其第 III 节定义的托管服务须另签书面协议。其他第三方材料和声音需另行核对授权。

请取得声音使用许可，明确合成内容的用途，避免上传私人角色和未经授权的录音。若要分发引擎、权重或服务，需要按实际分发内容重新核对许可、署名和改动说明。

[License](../LICENSE) · [Fish Audio Community License v1.0](../LICENSE-Fish-Audio.txt)

## 致谢与思路启发

感谢 [Strata](https://github.com/Niko1221/Strata/tree/296b59d2f73c8f04a805df29c2fa97655adace78) 团队。我们从它的专家调度方式得到启发，让常用专家优先驻留显存，其余专家按需从主机内存调入。

我们针对 Drama 3 的 FP8 语音模型独立实现了混合推理引擎和本地配音工作台。调研 CPU 推理路径时也参考了 [audio.cpp](https://github.com/0xShug0/audio.cpp/tree/d7d8dd26f5e9edd43098678ed2e7f88524ee58e5)。本项目的发布包未包含 Strata 或 audio.cpp 的源代码。

感谢 Fish Audio 提供 [Drama 3 模型](https://huggingface.co/fishaudio/drama-3/tree/dd64a85cd82e9521f7202610ede97b367fc83946) 和 [Fish Speech](https://github.com/fishaudio/fish-speech/tree/1ff3c3ed2f80d3106a83909dd25b83129c3d816f)。本地安装使用 [Nebuluss/Drama-3](https://github.com/Nebuluss/Drama-3/tree/713d9520b6d39df200cde08d31074dffa1ffdfab) 的 Windows FP8 卸载实现，并在隔离的 Fish Speech 副本中应用该项目的流式帧回调补丁。
