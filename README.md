# Drama 3 Hybrid · Local Voice Studio

**Built with Fish Audio**　[简体中文](README.zh-CN.md) · [Interactive results and planner](https://huggingface.co/spaces/Naonao257/Drama3-Hybrid) · [Install](docs/en/install.md) · [Handbook](docs/en/index.md) · [For agents](llms.txt)

> **v0.1 · Public preview.** Please use [GitHub Issues](https://github.com/chenhaoni/Drama3-Hybrid/issues) for bugs, suggestions and hardware reports. We especially welcome fresh installs, physical 8, 12 or 16 GB GPUs and PCs with 32 GB of RAM. Include your GPU, driver and steps to reproduce. Redact usernames, local paths and credentials. Keep private recordings out of reports.

Turn a multi-speaker script into 44.1 kHz WAV files on Windows. Studio recommends a configuration using free GPU memory, available RAM and system commit headroom. The CLI, REST API and MCP tools use the same serial workflow.

![One RTX 5090 capped at 24 GiB, the same 59.54 seconds of audio in 266.37 s and 36.01 s](assets/comparison-en.svg)

**Three speakers, 18 lines, 59.54 seconds of audio.** Once the model and voices were ready, the 24 GiB profile took 36.01 seconds on average, down from 266.37 seconds. The 7.40× figure describes matched batch throughput. A separate measurement from worker launch to the first complete line averaged 33.78 seconds with reference codes available.

| Profile | Sampled peak local VRAM | Baseline | Hybrid | Audio | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| 24 GiB · FP8 | 14.37 GiB | 266.37 s | **36.01 s** | 59.54 s | 7.40× |
| 16 GiB · FP8 | 12.38 GiB | 310.05 s | **44.10 s** | 59.54 s | 7.03× |
| 12 GiB · FP8 | 10.39 GiB | Commit limit exceeded | 142.75 s | 59.54 s | Check system commit |
| 8 GiB · W8 | 6.00 GiB | Commit limit exceeded | 111.47 s | 54.01 s | Lossy, check endings |

All runs used limits on one RTX 5090 system with 127.11 GiB RAM. Smaller physical GPUs and 32 GB hosts remain unverified. The sampled 6.00 GiB peak does not establish a hardware minimum. Two of five lines in a separate W8 control hit the length cap. [Measurements](docs/en/measurements.md) · [Quality and limits](docs/en/limits.md)

## Make your first recording

![Studio preview with sample hardware, dialogue and a placeholder output path](assets/studio-en.png)

*The Studio preview uses example hardware readings, text and paths.*

1. Prepare 64-bit Windows, a compatible NVIDIA CUDA GPU and driver, Git and [uv](https://docs.astral.sh/uv/). Review the [requirements and licenses](docs/en/install.md). Choose a short ASCII path with ample free storage.
2. Run the following in PowerShell. Setup fetches and verifies about 42 GB of model files and builds about 32.3 GiB of caches. You can [reuse a matching checkpoint](docs/en/install.md).

```powershell
git clone https://github.com/chenhaoni/Drama3-Hybrid.git
Set-Location Drama3-Hybrid
.\bootstrap.ps1
```

3. Double-click `Start-Studio.cmd`, choose an output folder, load the engine and try a short line. Studio listens on the local machine only. Independent fresh-machine setup verification is still pending.

[Studio and REST / MCP](studio_web/README.en.md) · [CLI to WAV](docs/en/start.md) · [Full technical guide](docs/en/TECHNICAL_DEEP_DIVE.md) · [Verify the data](docs/en/agent.md)

## Usage

**Original work.** [MITNC-1.0](LICENSE) permits commercial use of this project's original code, Studio, documentation and examples subject to its conditions. Section 2 excludes Anthropic and the other parties defined there. Keep the required notices and preserve Section 2 when redistributing the work or derivatives.

**Upstream materials.** The pinned Drama 3 weights and Fish Speech code remain subject to the [Fish Audio Community License v1.0](LICENSE-Fish-Audio.txt). Check its commercial use conditions before deployment. Hosted Services as defined there require a separate written agreement with Fish Audio. Other third-party rights still apply. Use authorized recordings and text, and keep Studio off public networks.

[Credits and changes](NOTICE) · [License included in the v0.1 snapshot](https://github.com/chenhaoni/Drama3-Hybrid/blob/v0.1/LICENSE)

## Acknowledgments and inspiration

[Strata](https://github.com/Niko1221/Strata/tree/296b59d2f73c8f04a805df29c2fa97655adace78) inspired our approach to placing individual experts across GPU and system memory. We thank Fish Audio and [Nebuluss/Drama-3](https://github.com/Nebuluss/Drama-3/tree/713d9520b6d39df200cde08d31074dffa1ffdfab) for the model and runtime components. [audio.cpp](https://github.com/0xShug0/audio.cpp/tree/d7d8dd26f5e9edd43098678ed2e7f88524ee58e5) informed our study of CPU inference.
