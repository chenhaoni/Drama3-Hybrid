# Sources, versions and release scope

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [Install locally](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/en/install.md) · [Studio · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.en.md)

**Built with Fish Audio**. This is independent local inference research. Fish Audio supplies upstream software and model materials. The performance claims come from this project's measurements.

## Upstream versions

| Component | Pinned revision or environment |
| --- | --- |
| [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) | `dd64a85cd82e9521f7202610ede97b367fc83946` |
| [Fish Speech](https://github.com/fishaudio/fish-speech/tree/1ff3c3ed2f80d3106a83909dd25b83129c3d816f) | `1ff3c3ed2f80d3106a83909dd25b83129c3d816f` |
| [Nebuluss Windows FP8 offload](https://github.com/Nebuluss/Drama-3/blob/713d9520b6d39df200cde08d31074dffa1ffdfab/runtime/fp8_offload.py) | `713d9520b6d39df200cde08d31074dffa1ffdfab` |
| Research engine | `study.engine_v2` frozen before M2 and measured in isolated processes |
| Test environment | Windows 11 / Python 3.12.14 / PyTorch 2.8.0+cu129 / CUDA 12.9 / driver 617.14 |

M2 used the original checkpoint, pinned Fish Speech snapshot, third-party Windows staging pool and full codec as its baseline. Findings apply to this local stack. Other backends, operating systems, drivers and hosted services need separate measurements.

## Original evidence digests

Use these identifiers to locate the source evidence. Verify the static files separately with [SHA256SUMS](../../SHA256SUMS) and [verify.py](../../tools/verify.py) at the package root.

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

The W8 digest covers an ordered aggregation of each matrix's code and scale hashes. It cannot verify any individual `.npz` file directly. The FP8 hash covers the full packed bank.

## Distribution boundary

This publication includes a site, resource planner, aggregate measurements, normalized amplitude envelopes, sample requests and offline validation tools. It excludes playable character audio, private references, acoustic codes, weights, caches, virtual environments and raw experiment folders. The sample text illustrates the request format.

Before using or distributing upstream materials, review the applicable [Drama 3 agreement](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE), [Fish Speech agreement](https://github.com/fishaudio/fish-speech/blob/1ff3c3ed2f80d3106a83909dd25b83129c3d816f/LICENSE) and [Notice](../../NOTICE.txt). The public model link leads to the current terms. Check the agreement shipped with the pinned revision as well. MITNC-1.0 permits commercial use of original contributions subject to its conditions. Section 2 excludes Anthropic and the other parties defined there. Observe Section 1 when redistributing the work or derivatives. The Drama 3 weights and Fish Speech code remain subject to the Fish Audio Community License v1.0. Section III sets commercial conditions and requires a separate written agreement for Hosted Services as defined there. Check rights to other third-party materials and voices separately.

Obtain permission to use voices, consider the intended use of generated content, and keep private or unlicensed recordings out of public packages. Review licensing, attribution and change notices for any future distribution of an engine, model or service.

[License](../../LICENSE) · [Fish Audio Community License v1.0](../../LICENSE-Fish-Audio.txt)

## Acknowledgments and inspiration

We thank the [Strata](https://github.com/Niko1221/Strata/tree/296b59d2f73c8f04a805df29c2fa97655adace78) team for the idea of placing experts individually. We keep frequently used experts in GPU memory and bring others in from system memory as needed.

We independently implemented the hybrid engine and local Studio for Drama 3’s FP8 speech model. We also studied [audio.cpp](https://github.com/0xShug0/audio.cpp/tree/d7d8dd26f5e9edd43098678ed2e7f88524ee58e5) while evaluating CPU inference. This distribution includes no source code from Strata or audio.cpp.

Thanks to Fish Audio for the [Drama 3 model](https://huggingface.co/fishaudio/drama-3/tree/dd64a85cd82e9521f7202610ede97b367fc83946) and [Fish Speech](https://github.com/fishaudio/fish-speech/tree/1ff3c3ed2f80d3106a83909dd25b83129c3d816f). Local setup uses the Windows FP8 offload implementation from [Nebuluss/Drama-3](https://github.com/Nebuluss/Drama-3/tree/713d9520b6d39df200cde08d31074dffa1ffdfab) and applies its streaming frame callback patch to an isolated copy of Fish Speech.
