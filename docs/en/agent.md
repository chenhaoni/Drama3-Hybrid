# Agent integration and acceptance

[Installation](install.md) · [Studio, REST and MCP](../../studio_web/README.en.md) · [Interactive site](https://huggingface.co/spaces/Naonao257/Drama3-Hybrid)

Use [llms.txt](../../llms.txt) for tool selection. A local Studio exposes `GET /api/agent/guide` and `POST /api/agent/synthesize`. Inspect `batch.items[].finish` and listen. When Studio is already open, use [MCP proxy mode](../../examples/mcp-proxy.json) to avoid two workers.

Start with [benchmarks.json](../../data/benchmarks.json), schema `drama3.m2.public.1`. Explaining measurements, selecting a profile and verifying public tables require no model load.

## Task index

| Question | Read first | Scope |
| --- | --- | --- |
| Can a profile pass admission? | [Planning](reference.md) | Whole GiB input, byte-level guards |
| How do I run a batch? | [Quickstart](start.md) | Configured local Windows engine |
| How do I manage sessions? | [API contract](api.md) | Process, thread, stream and reference files |
| What do timing and VRAM mean? | [Measurements](measurements.md) | Fixed environment, inputs and comparisons |
| What can change with W8? | [Limitations](limits.md) | Listening and controls |
| What can I distribute? | [Sources](sources.md) | Review upstream terms for the actual package |

## Structured data

- `tiers["24"|"16"|"12"|"8"]` holds engine and baseline keys, speedup and saved seconds. `speed = null` means no comparable ratio. Never substitute zero, infinity or an uncapped result.
- `profiles` covers 20 configurations. `held_s` and `audio_s` are means of 18-line totals. `waits` stores raw round times. `local_gib`, `nonlocal_peak_gib`, `commit_gib` and `delta_gib` are peak local usage, nonlocal usage, process commit and system commit increase. Failed workers contribute observations up to interruption only.
- `status` is `PASS`, `JOB_LIMIT` or `UNCAPPED_HOST`. The failed lower-tier baselines are `b12l4c32` and `b8l0c8p`. Use `b12l4c32u` for quality and bottleneck diagnosis only.
- `utterance_ids` fixes the order of 18 line IDs. `utterances[profile][i]` follows `utterance_fields`, giving two timings in milliseconds and the sample count per round. There are 198 rows covering 11 two-round profiles. Failed profiles and single-run diagnostics are excluded.
- `pairs` records 10 direct comparisons covering 180 line instances. The `codes` and `pcm` fields use each profile's reference archive. W8 uses its own archived output.
- [summary.csv](../../data/summary.csv) is the original release table with a UTF-8 BOM. `engine_speedup` appears on eligible **baseline rows**. Read with `encoding="utf-8-sig"`.
- [utterances.csv](../../data/utterances.csv) is a long table. `mean_wait_s = (round_1_ms + round_2_ms) / 2000` and `audio_s = samples_per_round / 44100`.
- [quality.json](../../data/quality.json) separates automated screening, listening and the five matched S1C controls under schema `drama3.quality.public.1`.

## Minimal verification

Run the following at the repository root with standard-library Python 3.10 or later.

```powershell
python -B .\tools\verify.py
```

Expect `PUBLIC_DATA_OK` and the evidence digest. This verifies listed files, comparison counts and numerical relations. Aggregates cannot reconstruct the audio or independently prove waveform equality. Establishing package provenance requires a trusted external digest.

## Frozen engine code map

Paths are relative to the installed engine root. The public documentation omits the model loader.

| Location | Responsibility |
| --- | --- |
| `lab/env.py`, `lab/plan.py` | Environment, checkpoint, byte constants |
| `lab/compact.py`, `lab/bench.py` | Candidate projection, embedding, sampling and prompts |
| `study/mapped.py`, `study/graphs.py` | Host mapping, address table and graph replay |
| `study/engine_v2/__main__.py`, `plan.py` | CLI and resource selection |
| `layout.py`, `cache.py`, `storage.py` | Ranking, immutable packing, pinned memory and B2 |
| `loader.py`, `quant.py`, `linear.py` | Weight installation, W8 verification and compute |
| `router.py`, `segments.py`, `prefill.py` | Expert lookup, segmented graphs and staging |
| `reference.py`, `prefix.py`, `codec.py` | Reference identity, snapshots and waveform |
| `meter.py`, `session.py` | Telemetry and worker lifetime |

Bare filenames are relative to `study/engine_v2/`. The experimental `lab.ui` configurator is a separate interface.

## Acceptance sequence

1. Check the working directory and input permissions. Record the full plan JSON. For an FP8-only task, reject `precision != "lossless_fp8"`.
2. Encode new references in a short-lived worker and wait for it to exit. A dedicated worker owns the model and same-device session. Serialize requests.
3. Check exit status, `report.json`, output count, stop reasons and sample counts. Preserve `meter.json`. Existing output files alone cannot prove this run completed.
4. To compare performance, fix reference codes, prompt hashes, seeds, chunking and order. Report speedups only for output-matched runs under equal limits.
5. Avoid extrapolating the 24 GiB profile to uncapped 32 GiB or another GPU. A process commit limit does not constrain physical host memory.

[Complete English Markdown](TECHNICAL_DEEP_DIVE.md) · [Machine index](../../llms.txt)
