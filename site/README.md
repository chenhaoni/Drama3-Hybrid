---
title: Drama 3 Hybrid Inference
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: static
license: other
license_name: mitnc-1.0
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

# Hybrid inference for Drama 3

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [Install locally](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/en/install.md) · [Studio · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.en.md) · [Agent index](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/llms.txt) · [Original work under MITNC-1.0](LICENSE)

**Built with Fish Audio**　·　[简体中文](README.zh-CN.md)　·　[Guide](en/docs/index.md)　·　[Agent integration](en/docs/agent.md)

> **v0.1 · Public preview.** Please use [GitHub Issues](https://github.com/chenhaoni/Drama3-Hybrid/issues) for bugs, suggestions and hardware reports. We especially welcome fresh installs, physical 8, 12 or 16 GB GPUs and PCs with 32 GB of RAM. Include your GPU, driver and steps to reproduce. Redact usernames, local paths and credentials. Keep private recordings out of reports.

**Three voices. Eighteen lines. 59.54 seconds of speech in 36.01 seconds, down from 266.37.**

With a 24 GiB allocation budget on one RTX 5090, the engine delivered **7.40×** the throughput of the local, two-stage Windows FP8 baseline. All 36 paired outputs across two rounds matched bit for bit, including float32 audio. Timing starts with the model and voices ready, and gives the baseline a free stage switch. Startup to the first complete waveform averaged 33.78 seconds separately.

![Processing the same 59.54 seconds of audio at the 24 GiB tier took 266.37 seconds on the baseline and 36.01 seconds on the hybrid engine](assets/comparison-en.svg)

## Which profile fits your workload?

| VRAM budget | Engine local peak | Baseline | Hybrid engine | Output length | Quality and result |
| --- | ---: | ---: | ---: | ---: | --- |
| 24 GiB | 14.37 GiB | 266.37 s | **36.01 s** | 59.54 s | FP8 · 7.40× |
| 16 GiB | 12.38 GiB | 310.05 s | **44.10 s** | 59.54 s | FP8 · 7.03× |
| 12 GiB | 10.39 GiB | Commit limit | **142.75 s** | 59.54 s | FP8 · identical codes and PCM |
| 8 GiB | 6.00 GiB | Commit limit | **111.47 s** | 54.01 s | W8 · lossy |

- **Hardware**　Windows 11, RTX 5090 at 475 W, Ryzen 7 7800X3D and 127.11 GiB RAM. All trials used imposed limits on this system. Physical smaller cards, a 32 GB host and uncapped 32 GiB operation remain untested.
- **Comparison**　Same checkpoint with 32-row chunks. The baseline uses Nebuluss Windows FP8 offload and the full codec. Default 128-row chunks produced different audio, [reported separately](en/docs/measurements.md). At 12 and 8 GiB the baseline hit the 20 GiB process commit limit twice during load, so no speedups are reported. The 12 GiB output comparison uses a host-uncapped baseline. System commit rose by up to 23.12 GiB in the 12 GiB engine’s mode A.
- **Quality**　8 GiB uses lossy groupwise INT8. All 100 scored examples stopped normally. Both screens passed, with [48 advisories in the first](en/docs/limits.md). A single listener preferred W8 in 3 of 6 pairs, tied 2 and preferred the control in 1. Separate control S1C hit the length limit with 2 of 5 seeds. See [limitations](en/docs/limits.md).

## How it works

The engine keeps frequently used experts in VRAM and places others in pinned RAM or reads them on demand. It reuses shared voice prompt states and samples every new line. Encoding references separately reduces resident codec storage from 4.58 to 0.73 GiB during generation.

[Explore the data](index.html) · [Try the planner](en/plan.html) · [Architecture](en/docs/architecture.md) · [Verify the measurements](en/docs/measurements.md)

## Try a configured engine

This static site provides the data, guide and planner. Generating speech requires a configured Windows engine, the pinned checkpoint and cache. Save [requests.json](examples/requests.json) in the engine root. Check the plan first, then run the batch if the profile and resource guards fit.

```powershell
.\run.ps1 study.engine_v2 plan --free-vram 12 --available-ram 24 --commit-headroom 26
$out = "runs/demo-" + [guid]::NewGuid().ToString("N")
.\run.ps1 study.engine_v2 batch .\requests.json $out --cache runs/cache --target 12 --mode A --warm-slots 1792
```

Inputs are available GiB. This example uses the planner's 1,792 rows. The benchmark fixed 1,536 rows. [Quickstart and WAV export](en/docs/start.md) · [Flags](en/docs/reference.md) · [Python API](en/docs/api.md) · [Data JSON](data/benchmarks.json) · [CSV](data/summary.csv)

This project’s original work is available for commercial use subject to MITNC-1.0, including the exclusions in Section 2. [Fish Audio's terms](LICENSE-Fish-Audio.txt) apply separately to Drama 3 and Fish Speech. This documentation package contains no model, engine installer or private voices. See [Drama 3](https://huggingface.co/fishaudio/drama-3), [Fish Speech](https://github.com/fishaudio/fish-speech), [terms and provenance](en/docs/sources.md) and [Notice](NOTICE.txt).

## Acknowledgments and inspiration

[Strata](https://github.com/Niko1221/Strata/tree/296b59d2f73c8f04a805df29c2fa97655adace78) inspired our approach to placing individual experts across GPU and system memory. We thank Fish Audio and [Nebuluss/Drama-3](https://github.com/Nebuluss/Drama-3/tree/713d9520b6d39df200cde08d31074dffa1ffdfab) for the model and runtime components. [audio.cpp](https://github.com/0xShug0/audio.cpp/tree/d7d8dd26f5e9edd43098678ed2e7f88524ee58e5) informed our study of CPU inference.
