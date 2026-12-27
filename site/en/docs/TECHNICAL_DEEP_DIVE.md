# Hybrid inference for Drama 3 · Technical guide

Built with Fish Audio · Measurements from 24 December 2026

## 01 · Hybrid inference for Drama 3

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [Install locally](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/en/install.md) · [Studio · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.en.md)

**Built with Fish Audio** · Independent research · Windows x64 · CUDA

Suppose three characters share a scene. How long do you wait for the first complete line? Once the voices are ready, how fast can you generate the rest?

On an RTX 5090 with a 24 GiB cap, the first complete waveform took **33.78 s** on average after the worker was released. That includes framework and model loading. Required files had been read and reference codes were already available. Reference encoding and streaming latency were outside this measurement.

With the model and roles ready, the 18-line batch averaged **36.01 s** for **59.54 s** of audio. Treat the two measurements separately.

### Find your starting point

| Goal | Open | What you get |
| --- | --- | --- |
| Check a machine | [Planner](../plan.html) | Three resource inputs, guards and commands |
| Generate speech | [Quickstart](start.md) | Environment checks, a request and WAV export |
| Understand memory | [Architecture](architecture.md) | Expert placement, caches and codec |
| Tune a profile | [CLI and planning](reference.md) | Flags, units, constraints and selection order |
| Integrate an app | [Sessions and data](api.md) | Python calls, roles and output contract |
| Audit the numbers | [Measurements](measurements.md) | Paired times, baselines, failures and verifier |
| Troubleshoot | [Limits and fixes](limits.md) | Memory errors, length caps and negative results |
| Automate safely | [Agent guide](agent.md) | File map, lifecycle and acceptance checks |
| Check provenance | [Sources and terms](sources.md) | Pinned upstream versions and scope |

### What comes with this package

The offline site includes a planner, guides, examples and measured data. Speech generation requires a prepared local installation. The page never opens model weights, inspects hardware or uploads text.

Run the commands from the engine root. It contains `run.ps1`, `.venv`, `.local/ref`, `lab`, `study/engine_v2` and a reference to a verified checkpoint. The documentation and the engine subdirectory alone cannot recreate that environment.

### How to read the profiles

- For 24 and 16 GiB, consider sustained batch time alongside [startup and per-line variability](measurements.md).
- 12 GiB preserves FP8 and matched a host-uncapped baseline on fixed inputs. Check system commit separately.
- 8 GiB uses lossy W8. Review endings, silent tails and stop reasons before using an output.
- All measurements come from one RTX 5090. Capacity caps cannot reproduce another GPU's bandwidth or a physical 32 GB computer's file cache.

[Complete English technical guide](TECHNICAL_DEEP_DIVE.md) · [Machine index](../../llms.txt) · [Measurement summary](../../data/benchmarks.json)

## 02 · From two lines to a WAV

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [Install locally](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/en/install.md) · [Studio · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.en.md)

Start with a prepared Windows installation. Generate two short requests without a reference, check their endings, then add a voice. Links on this page provide examples and a conversion helper.

### 1　Check the working directory

Open PowerShell in the engine root. These commands check the environment and plan without starting CUDA.

```powershell
Test-Path .\run.ps1
Test-Path .\.venv\Scripts\python.exe
Test-Path .\.local\baseline.json
Test-Path .\.local\ref\SHA256SUMS
Test-Path .\results\pilot-hot.json
.\run.ps1 study.engine_v2 plan --free-vram 12 --available-ram 24 --commit-headroom 26
```

The first five checks should return `True`. A missing file indicates an incomplete installation. A successful plan checks capacity numbers only.

Enter **free VRAM, available physical RAM and system commit headroom** as whole GiB. Windows Task Manager shows committed memory as used / limit. A display of 38 / 64 leaves about 26 GiB. These example inputs select 12 GiB, A, 776 GPU slots and 1,792 warm rows. For other values, use the [planner](../plan.html).

### 2　Use or prepare a cache

Reuse a previously verified `runs/cache`. To create or verify both the expert bank and W8 cache, run the command below. Reading and writing these files takes time.

```powershell
.\run.ps1 study.engine_v2 prepare runs/cache
```

The FP8 bank uses about 30.04 GiB and W8 files about 2.23 GiB. Account for the checkpoint separately and leave an additional 8 GiB when creating the cache. If verification fails, preserve the old directory, build under a fresh path in `runs/` and update `--cache` accordingly.

### 3　Prepare requests

Save [requests.json](../../examples/requests.json) in the engine root or write the following as UTF-8 without a BOM. Supply nonempty text and an integer seed for each line. Keep the order stable.

```json
{
  "requests": [
    {"text": "雨停了。你看，整座城都亮了起来。", "seed": 1214},
    {"text": "The last train is still at the platform.", "seed": 1215}
  ]
}
```

This example omits roles. Keeping the same seed cannot guarantee identical audio if chunking, references or the software revision change.

### 4　Generate and inspect

This step uses the GPU. Confirm the selected profile fits and no other session is running. Execute these commands in the same PowerShell window. Replace the example profile with the planner's options if needed.

```powershell
$out = "runs/demo-" + [guid]::NewGuid().ToString("N")
.\run.ps1 study.engine_v2 batch .\requests.json $out --cache runs/cache --target 12 --mode A --warm-slots 1792
if ($LASTEXITCODE -ne 0) { throw "Batch did not finish" }
$report = Get-Content -LiteralPath "$out/report.json" -Raw -Encoding utf8 | ConvertFrom-Json
$report.outputs | Select-Object name, finish, frames, sample_rate, request_ms
```

Expect `request_0000` and `request_0001`. Look for `finish = eos`. Review a `length` result or split the text and retry. A line is capped at 192 frames of 2,048 samples, about 8.92 s at 44.1 kHz.

The output directory must be new, under the engine's `runs/`, with an existing parent. Preserve partial files and the first error if a job fails. Retry under a fresh name.

### 5　Export line one

The batch CLI writes `.npy` arrays. Save [export_wav.py](../../examples/export_wav.py) into the engine root and run it from the same window. It works only on existing output, without playback or inference.

```powershell
.\.venv\Scripts\python.exe -E -s -B -X utf8 .\export_wav.py $out 0 "$out/line-01.wav"
```

The helper validates the stop reason, sample rate, frame count and finite values. It creates a new mono float32 WAV at 44.1 kHz and verifies the samples bit for bit on readback. Indices start at zero. Existing destinations and length-capped lines are rejected.

### 6　Reuse one voice for several lines

Use recordings you have permission to use. Prepare a mono 44,100 Hz WAV containing at least 2,048 samples and save it as `role.wav`. Place [with-reference.json](../../examples/with-reference.json) in the engine root. Replace `transcript` with the exact words in the recording.

```powershell
.\run.ps1 study.engine_v2 encode .\role.wav runs/my_role
if ($LASTEXITCODE -ne 0) { throw "Reference import failed" }
$next = "runs/role-" + [guid]::NewGuid().ToString("N")
.\run.ps1 study.engine_v2 batch .\with-reference.json $next --cache runs/cache --target 12 --mode A --warm-slots 1792
```

Reference encoding uses a separate short-lived worker on the same GPU. `runs/my_role` must be a new directory. Skip encoding if a verified reference already exists. The reference directory resolves relative to the request file. In `report.json`, `outputs[].kind` indicates a full prompt, a prefix build or a hit. Reuse depends on the actual token rows.

[Session API](api.md) · [Troubleshooting](limits.md)

## 03 · How one line reaches the decoder

Drama 3 has about 36.88 GiB of weights, including roughly 30.01 GiB of routed experts. **Capacity** determines where all the experts live. **Latency** depends on how quickly the current step can reach the few it needs. The GPU still performs most of the computation.

![Prompt, prefix, routing, storage tiers and waveform decoding](../../assets/architecture-en.svg)

[Mermaid source](flow.mmd) · [Configuration formulas](reference.md) · [Session API](api.md)

### 1　Trim resident tensors while preserving sampling

Speech synthesis uses 4,096 semantic IDs plus EOS as output candidates. `lab/compact.py` keeps those rows, then scatters scores back into the original index space with negative infinity elsewhere. The sampler still sees the original IDs. On input, the prompt embeddings are looked up ahead of time. Only the semantic table stays resident for frame-by-frame generation.

The head and input changes remove 1,016,590,336 and 1,016,594,432 resident bytes respectively. This relies on a restricted set of speech candidates. A general-purpose model requiring logits across its entire vocabulary cannot assume the same reduction.

### 2　Place 10,240 expert rows

There are 40 layers with 256 routed experts each. A fixed global ranking orders experts across layers. The first `g` rows go to the GPU. In low-memory mode the next `w` rows live in pinned memory, and the remaining rows are read from a file. Placement preserves the model's routing decisions.

| Component | Size | Invariant |
| --- | ---: | --- |
| Combined gate and up weights | 2,097,152 B | Original FP8 representation |
| Inverse scales | 512 B | Block scales |
| Down weights | 1,048,576 B | Original FP8 representation |
| Inverse scales | 256 B | Block scales |
| Useful payload per row | 3,146,496 B | Sum of four components |
| On-disk stride | 3,149,824 B | 769 × 4,096, about 30.04 GiB total |

Use `rank × 3,149,824` as the file offset and `(rank − g) × 3,149,824` within the warm region. Keep these coordinate systems separate. The read-only bank records its ranking digest, shard identity and full SHA-256. All profiles share the same order.

### 3　Remove CPU stalls in the frame loop

In `full` mode the lookup table holds GPU tensor addresses and CUDA device aliases for mapped host memory. The Triton `_gather8` kernel gathers four fields in each layer's top-eight order into fixed scratch buffers. The mapping and graph owners must remain alive through all replays.

One graph runs the body and another runs the output stage. Device-side prefix lengths and mapped reads reduce CPU round trips to inspect routing IDs and schedule transfers. Replay depends on stable addresses. Never persist pointers or carry them across sessions.

In one earlier short-line experiment, pinning 2,141 expert rows on the GPU reduced the logical cold payload from 32.821 to 15.971 GiB. Overall speed still depends on routing synchronization, graph scheduling, prefill and waveform decoding. The headline speedups come from complete request measurements.

### 4　Reuse a prompt and resample each line

Prefill uses 32-row chunks. Repeated expert IDs within a layer are deduplicated and mapped back to their original order. After autoregression, the engine synchronizes, evicts the prefill pool, checks the requested byte delta and remaining capacity, then decodes the waveform.

`plan_prefixes` compares actual 11-column prompt rows for each role. For `c` shared rows, the boundary is `n = 32 × floor((c − 1) / 32)`, with zero for an empty prefix. Row `n − 1` still needs the label from row `n`.

- Sharing 32 rows gives a zero boundary. Sharing 33 permits 32 cached rows. Sharing 97 permits 96.
- Identity includes `n + 1` prompt rows, the role transcript and codes, plan, sampling, device, weights, code, configuration and tokenizer.
- Restore writes in place into 46 KV buffers and 60 linear states. Sealing and disk reads use full checks. `--strict-hits` recomputes digests for in-memory hits too.
- Snapshots hold prompt state. Every new line still uses its own seed. Replan when changing roles or chunk boundaries.

### 5　Use segmented graphs when host memory is tight

A and B2 share a 64-row pinned window for cold experts. A uses the operating system file cache. B2 uses Windows unbuffered reads and a bounded process-local LRU. Device caches can still intervene. The B2 budget covers pinned rows and LRU entries. The transfer window is separate.

Each step has 40 routing boundaries. The CPU dispatches rows from the GPU, pinned region or file at these boundaries. The body becomes 41 ordered segments sharing a graph pool. The output graph stays separate. This bounds storage at the cost of synchronization and I/O. Requested bytes include repeat reads and cannot be equated to physical SSD traffic.

On Windows, track process commit, registered host bytes and the system-wide change separately. `Peak process commit + registered bytes` is a planning estimate. Background activity and driver cleanup can change the observed system total.

### 6　Separate reference import and waveform decoding

A separate CUDA process encodes a new voice with the full codec and exits. The main process constructs a decode-only module through `meta`, omitting 3 GiB of masks and 911,659,520 bytes of encoder-only data.

The full codec uses 4,912,776,712 bytes and the resident decoder uses 779,891,720 bytes, a reduction of about 3.85 GiB. The engine verifies retained tensor digests and requested memory. Audio comparisons preserve cold and warm order and compare float32 bit patterns sample by sample.

### The additional tradeoff at 8 GiB

`w8g128_all` packs 328 matrices outside the routed expert bank into symmetric INT8 groups of 128 columns with FP16 scales. Routed experts remain FP8. Triton handles one-row and multi-row inputs separately, reconstructing BF16 values within tiles. This avoids a full dequantized parameter and an external general matrix multiply workspace. Outputs and other working buffers still occupy memory.

This path is lossy. Matching the W8 archive bit for bit establishes implementation consistency only. See [quality checks and known failures](limits.md) for the comparison with FP8.

## 04 · Commands and resource planning

The entry point is `study.engine_v2`. The wrapper `run.ps1` changes to the engine root and starts its `.venv` interpreter with `-E -s -B -X utf8 -u`. Keep assertions enabled and omit `-O`. Command paths are relative to the engine root. Reference directories inside a request resolve from the request file.

### Four subcommands

| Command | Arguments | Behavior |
| --- | --- | --- |
| `plan` | `--free-vram V --available-ram R --commit-headroom C` | Computes JSON policy only, without CUDA |
| `prepare` | `CACHE` | Creates or verifies the FP8 and W8 caches under `runs/` |
| `encode` | `WAV OUTPUT` | A separate same-device worker writes `codes.npy` and `reference.json` into a new directory |
| `batch` | `INPUT OUTPUT --cache CACHE` | Selects a plan, opens one session and writes ordered results |

The following flags apply to `plan` and `batch`. Only `batch` takes `--strict-hits` for full snapshot verification on hits. Only `plan` accepts `--free-vram`, `--available-ram` and `--commit-headroom`.

| Flag | Default | Constraint |
| --- | --- | --- |
| `--target` | Automatic | 24, 16, 12 or 8. Explicit selection still checks all guards |
| `--mode` | `auto` | Case-sensitive `full`, `A`, `B2` or `auto` |
| `--gpu-slots` | Tier default | Nonnegative integer, assigned by global rank |
| `--warm-slots` | Selected by mode | Nonnegative integer, at most 10,240 combined with GPU rows |
| `--cache-gib` | 0 | Positive integer for B2, zero otherwise |

### Order of selection

| Target GiB | Default GPU rows | Precision | Low-memory warm candidates |
| ---: | ---: | --- | --- |
| 24 | 2,141 | FP8 | 1,792 → 1,536 |
| 16 | 1,458 | FP8 | 1,792 → 1,536 |
| 12 | 776 | FP8 | 1,792 → 1,536 |
| 8 | 0 | Lossy W8 | 3,072 → 2,048 |

1. Without a target, try the tiers in descending order. With no GPU override either, skip a tier when free VRAM is below `tier − 1 GiB`.
2. Within each tier `auto` tries `full` then A. An explicit warm count limits automatic mode to A. Select B2 explicitly.
3. All three guards must pass. If no candidate fits, the planner raises `MemoryError`. When W8 is selected, disclose the precision change and review the audio.
4. A real session rechecks `min(device free, DXGI local budget − process local usage)` as well as current available RAM and commit headroom. New background activity can cause rejection after a successful offline plan.

**A target selects a placement policy.** `--target 12` alone neither caps the allocator nor creates a Windows Job. The benchmark applied both constraints in a separate runner.

### Admission formulas

The CLI accepts whole GiB and Python accepts bytes. The `_guard` values and `cache_budget` in `Plan.to_dict()` are bytes. These integer formulas mirror `study/engine_v2/plan.py`.

```text
G = 2^30       M = 2^20
E = 3,146,496  S = 3,149,824
g = gpu_slots  w = warm_slots
B = cache_budget
vram_guard = (7040 if W8 else 9728) * M + g * E

full
  ram_guard    = (10240 - g) * E + 12 * G
  commit_guard = (10240 - g) * E + 26 * G

A / B2
  footprint    = (B if B2 else w * S) + 64 * S
  ram_guard    = footprint + 8 * G
  commit_guard = footprint + (13 if W8 else 15) * G + g * E
  lru_slots    = floor(B / S) - w       [B2]
```

B2 requires `1 ≤ lru_slots ≤ 10240 − g − w`. Too little space leaves no LRU entries. Too much exceeds the remaining cold rows. Full pinning requires both `warm_slots` and `cache_budget` to be zero.

Use these guards for admission only. Measured local peaks, system commit changes and physical RAM needs describe different quantities. Subtract memory already used by the driver and other applications before planning.

### Check the benchmark layouts

These planning examples use illustrative available capacities. To run a batch, keep the options starting at `--target` and supply the request file, a new output directory and the cache path.

```powershell
.\run.ps1 study.engine_v2 plan --free-vram 24 --available-ram 64 --commit-headroom 64 --target 24 --mode full
.\run.ps1 study.engine_v2 plan --free-vram 16 --available-ram 64 --commit-headroom 64 --target 16 --mode full
.\run.ps1 study.engine_v2 plan --free-vram 12 --available-ram 24 --commit-headroom 26 --target 12 --mode A --warm-slots 1536
.\run.ps1 study.engine_v2 plan --free-vram 12 --available-ram 24 --commit-headroom 26 --target 12 --mode B2 --warm-slots 1536 --cache-gib 8
.\run.ps1 study.engine_v2 plan --free-vram 8 --available-ram 24 --commit-headroom 26 --target 8 --mode A --warm-slots 3072
.\run.ps1 study.engine_v2 plan --free-vram 8 --available-ram 24 --commit-headroom 26 --target 8 --mode B2 --warm-slots 3072 --cache-gib 12
```

With 12 GiB free VRAM, 24 GiB available RAM and 26 GiB commit headroom, automatic mode selects A and 1,792 warm rows. Pinning 1,536 rows instead reduces the RAM guard from 14,436,007,936 to 13,629,652,992 bytes. Either profile fits this example. Use measurements from the matching profile.

## 05 · Session and data contract

**One dedicated process, one active session, one owning thread and one CUDA stream.** A session temporarily patches process-wide dispatch and owns its graph buffers. Queue incoming requests and consume them serially on one worker thread. Keep live session objects on that thread.

### Request format

The [plain example](../../examples/requests.json) and [role example](../../examples/with-reference.json) use the same batch command. Save a UTF-8 object without a BOM.

| Field | Type | Contract |
| --- | --- | --- |
| `requests` | Nonempty array | Preserve order |
| `requests[].text` | String | At least one non-whitespace character |
| `requests[].seed` | Integer | Per-line value. Examples use small positive integers |
| `requests[].role` | Optional string | Must match a supplied role. Omit for unconditioned speech |
| `references` | Optional mapping | Role name to reference directory and transcript |
| `references.A.directory` | String | Path relative to the request file |
| `references.A.transcript` | Nonempty string | Check manually against the recording verbatim |

Reference import produces `codes.npy` with `int64` shape `[10, F]` and values from 0 to 4,095. `reference.json` records the device, revision, sampling information and digests. The loader verifies device identity, codec and codes. CPU reference encoding and unchecked array tuples are unsupported.

Graph capacity is 512 rows, with 192 reserved for generation. Prompts must contain 1 to 320 rows including reference conditioning. Character count alone cannot predict row count. The current policy fixes `temperature=0.7`, `top_p=0.7`, `top_k=30` and `prefill_chunk_size=32`.

### Minimal Python worker

Place [session_demo.py](../../examples/session_demo.py) in a configured engine root, select a profile appropriate for the machine and run it in a fresh process. This GPU example prints results without exporting files. Both requests follow `stock` because there are no references.

```python
from pathlib import Path
import numpy as np
from study.engine_v2.meter import Meter
from study.engine_v2.session import Session, choose

cases = [
    {"text": "雨声小了。", "seed": 1214},
    {"text": "下一班车还有两分钟。", "seed": 1215},
]
with Meter() as meter:
    selected = choose(meter, target=12, mode="A", warm_slots=1536)
    with Session(selected, Path("runs/cache"), meter=meter) as engine:
        engine.plan_prefixes(cases)
        for i, case in enumerate(cases):
            row, codes, pcm = engine.generate(case, label=f"line_{i:04d}")
            if row["finish"] != "eos":
                raise RuntimeError(f"Review line {i}")
            assert codes.dtype == np.int64 and codes.shape[1] == 11
            assert pcm.dtype == np.float32 and pcm.shape == (len(codes) * 2048,)
            assert np.isfinite(pcm).all()
            print(i, len(codes), len(pcm) / 44100, row["request_ms"])
```

`generate` returns a timing record, integer codes and waveform. The batch wrapper adds `name`, `frames` and `sample_rate` to the JSON row. `Session.waveform(frames)` accepts 1 to 192 rows of CPU int64 codes and returns PCM and decode milliseconds for regression checks.

### References and snapshots

Run `encode` and wait for the worker to exit before calling `load_reference(directory, transcript)`. Pass `refs={"A": ref}` to `Session` and set `"role": "A"` on the request. For existing engine-generated references, `generated_references(run, roles)` also checks revision, prompt identity and natural termination.

Call `plan_prefixes(cases)` for the entire batch before generation. It returns reusable row counts per role. `generate(..., kind="auto")` chooses a path using the boundary and live snapshot state.

| kind | Condition | Action |
| --- | --- | --- |
| `stock` | No reusable boundary or explicitly requested | Process the full prompt |
| `build` | Positive boundary and no existing snapshot | Generate and capture the shared state |
| `hit` | Matching snapshot exists | Restore in place and generate the remainder |

`save_snapshot(role, path)` creates a new `.safetensors` file and returns an external record. Keep the record separately in a trusted location. Plan the same conditions in a new session and call `load_snapshot(case, path, record)`. A filename, length, digest, prefix or device mismatch prevents restoration. The role name alone establishes no match.

### Output checks

| File | Expected contents |
| --- | --- |
| `request_0000_codes.npy` | `int64 [F, 11]`, semantic first column and ten acoustic columns |
| `request_0000_pcm.npy` | Mono `float32 [2048 × F]`, 44,100 Hz, finite values |
| `report.json` | `session`, `outputs` and `meter`. Check each `finish` and `frames` |
| `meter.json` | Device information, sample columns, stage labels and periodic records |

For bitwise comparisons, check dtype, shape and order before comparing `codes.tobytes()` and `pcm.view(np.uint32)`. Replacing the `[F, 11]` generated array with the `[10, F]` reference format would lose the semantic column. A floating-point tolerance check cannot establish identical bit patterns.

`request_ms` covers prompt construction, autoregression, cleanup and decoding. Its components are `prompt_ms`, `ar_ms`, `trim_ms` and `wave_ms`. `finish="eos"` indicates a natural stop and `"length"` indicates the limit. Review content even after a natural stop. On failure, preserve partial files and logs, then check both exit status and the complete report.

## 06 · Measurements and verification

**One machine, four capacity profiles.** Windows 11, Ryzen 7 7800X3D, 127.11 GiB RAM and an RTX 5090 with a 475 W power cap. The engine used eight CPU threads. M2 finished on 24 December 2026. There was no uncapped 32 GiB trial.

[Per-line timing](../../data/utterances.csv) · [Summary table](../../data/summary.csv) · [Machine-readable results](../../data/benchmarks.json) · [Public verifier](../../tools/verify.py)

### Waiting for the same 18 lines

The local baseline uses the original Drama 3 checkpoint, pinned Fish Speech snapshot, Nebuluss Windows FP8 staging pool and full codec. That pool explicitly excludes CUDA Graph and concurrent requests. Both paths use 32-row chunks and the same roles, prompts and seeds. The predeclared comparison selects the faster measured baseline that satisfies the limits and matches the output bit for bit.

| Tier GiB | Baseline s | Engine s | Audio s | Pooled RTF | Gain | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 266.37 | 36.01 | 59.54 | 0.605 | 7.40× | FP8 |
| 16 | 310.05 | 44.10 | 59.54 | 0.741 | 7.03× | FP8 |
| 12 | Commit limit | 142.75 | 59.54 | 2.398 | — | FP8 |
| 8 | Commit limit | 111.47 | 54.01 | 2.064 | — | Lossy W8 |

Times are two-round means. RTF divides total time by total audio duration. Speedup divides pooled baseline wait by pooled engine wait. Ratios require matching limits, codes and waveform. The 8 GiB output has a different duration and precision, so comparing its raw wait directly with 12 GiB would be misleading.

### Startup, batches and per-line use

| Tier GiB | Batch s | With switch s | Resident s | Engine s | With switch | Per line |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 266.37 | 271.87 | 301.69 | 36.01 | 7.55× | 8.38× |
| 16 | 310.05 | 315.81 | 342.88 | 44.10 | 7.16× | 7.77× |

The baseline batch generates all codes, unloads the model, loads the full codec and decodes each line. The primary metric excludes the switch, with one measured switch added separately. The resident path keeps the model and codec live. Engine request time includes prompt construction, prefix restoration, autoregression, cleanup and synchronized PCM. Initial load, role preparation, reference import, verification, export and playback are excluded.

| Profile | Ready s | First PCM s | Median line s | Slowest line s |
| --- | ---: | ---: | ---: | ---: |
| 24 · Baseline | 27.59 | 40.07 | 16.05 | 38.47 |
| 24 · Engine | 31.08 | 33.78 | 1.88 | 4.19 |
| 16 · Baseline | 28.24 | 43.19 | 17.95 | 44.61 |
| 16 · Engine | 31.26 | 34.32 | 2.28 | 5.87 |
| 12 · Engine | 17.48 | 27.64 | 7.53 | 17.99 |
| 8 · Engine | 21.79 | 29.52 | 5.82 | 10.16 |

S4A was the first line. Startup begins when the worker is released and includes imports and model load. The parent had read the required files and the reference codes already existed. Line medians are averaged over rounds. The slowest line is the maximum across both. Time to a first streaming packet was not measured.

### Round variation and storage costs

| Profile | R1 s | R2 s | Change | Mean s | Read GiB | Job peak | System rise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| b24l20c32p | 265.37 | 267.37 | 2.00 | 266.37 | — | 53.74 | 49.26 |
| e24 | 35.91 | 36.11 | 0.21 | 36.01 | — | 44.51 | 45.71 |
| b16l10c32p | 296.29 | 323.80 | 27.51 | 310.05 | — | 54.36 | 54.62 |
| e16 | 39.03 | 49.18 | 10.16 | 44.10 | — | 44.16 | 44.36 |
| e12 | 134.38 | 151.12 | 16.74 | 142.75 | 651.2 | 15.55 | 23.12 |
| d12 | 196.18 | 184.68 | -11.50 | 190.43 | 409.3 | 19.03 | 25.11 |
| e8 | 112.50 | 110.45 | -2.05 | 111.47 | 484.1 | 11.11 | 20.37 |
| d8 | 171.38 | 158.91 | -12.48 | 165.14 | 337.3 | 14.12 | 23.29 |

The second round reversed the 24-to-8 GiB profile order and kept the utterance order. At 16 GiB the processing ratios were 7.59× and 6.58×. Two rounds offer little evidence for uncertainty bounds or separating background load effects.

e12 / e8 use OS cache A. d12 / d8 use B2 with the same warm rows and 8 / 12 GiB budgets. A separate single-round 12 GiB control with 2,048 warm rows took 135.48 s in A and 171.51 s in B2 with 9 GiB. Keep it separate. Requested reads include repeated access.

### VRAM and host memory

| Profile | Local VRAM | Nonlocal | Working set | Process commit | System rise |
| --- | ---: | ---: | ---: | ---: | ---: |
| e24 | 14.373 | 23.817 | 27.834 | 44.510 | 45.708 |
| e16 | 12.381 | 25.818 | 29.855 | 44.159 | 44.363 |
| e12 | 10.387 | 4.840 | 8.931 | 15.547 | 23.124 |
| e8 | 6.002 | 9.346 | 13.404 | 11.114 | 20.365 |

Values are GiB. Each column takes its own maximum across both rounds. Before loading the model, the worker sets and reads back the PyTorch allocator fraction as target × 2³⁰ divided by total bytes from cudaMemGetInfo. An independent check takes the higher local peak from two in-process DXGI samplers, including load, 192-frame stress decode and cleanup.

Nonlocal range was 0 MiB in every primary held-out engine run. Registered host bytes matched the observed unmapping delta. Framework pins also contribute to the peak. The native sampler targeted 10 ms. Gaps reached 580.12 ms for the engine including controls and 1,360.24 ms across all formal and supplemental runs. Transient migrations between samples cannot be ruled out.

Process commit limits were 64 GiB for 24 / 16 GiB and 20 GiB for 12 / 8 GiB. Both lower-tier baselines raised Job event 9 twice. The 12 GiB workers exited with 0xC0000005. The 8 GiB workers returned 42 after catching the exception. System commit rose by 23.12 / 20.35 GiB for 12 GiB A and 20.07 GiB in a separate repeat. No background correction was applied. A consistent 20.6 GiB ceiling was not demonstrated.

### Why include the default chunk size?

| Tier | Rows | Commit cap | Runs | Wait s | Audio s | Matches | Commit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 128 | 64.0 | 1 | 222.15 | 51.18 | 0/18 | 53.74 |
| 16 | 128 | 64.0 | 1 | 245.27 | 51.18 | 0/18 | 54.36 |
| 12 | 128 | None | 1 | 249.32 | 51.18 | 0/18 | 54.73 |
| 12 | 32 | None | 2 | 339.89 | 59.54 | 36/36 | 54.73 |
| 8 | 16 | None | 1 | 326.72 | 51.18 | 0/18 | 54.98 |
| 8 | 8 | None | 2 | 422.78 | 66.22 | 0/36 | 54.99 |

The three 128-row profiles matched each other but no line matched the 32-row reference. The 8 GiB 16-row run also lasted 51.18 s, yet each line differed from the 128-row group. S4C reached the length limit twice at eight rows. Equal duration cannot establish equal output.

### How to verify

The evidence covers 26 probes or excluded runs and 33 formal or supplemental workers. An early preview harness omitted the second generated code buffer in the resident path. Its three affected entries were retained separately. The entire formal sequence ran again with one corrected harness. Drift and timer checks never replaced primary rounds.

Each complete worker ran a fixed 27-item sequence. Items 8–25 were the 18 held-out lines S4A through S9C. Both baselines at 24 and 16 GiB and the host-uncapped 12 GiB baseline were paired with engine outputs per round. Across 10 comparisons, 180 line instances and 26,255,360 float32 samples, codes, stop reasons and waveform bits all matched. Raw samples are excluded from this publication.

With the complete static package, run this from its root using Python 3.10 or later. It checks the published manifest and arithmetic across tables without loading a model.

```powershell
python -B .\tools\verify.py
```

Reviewers with the original experiment tree, matching environment and model can also run the following in that lab root. The compact engine and public site omit the complete runs tree. Check paths and file identity after migration. Prior verification covers the original evidence only.

```powershell
.\run.ps1 runs.m2release_20261224_153259.check --verify
.\run.ps1 lab.fingerprint phase1
```

M2 evidence.json · SHA-256

```text
f05b3fcd42bc96fc2be4f1304de18578b1704deb53eb42191cf5d52a9f001550
```

## 07 · Quality boundaries and troubleshooting

Separate three questions. **Did the run finish? Did the output match? Does it sound right?** These require, respectively, process records, raw codes and PCM, and listening.

### Assessing the 8 GiB profile

The precision tag `lossy_w8g128_approved_blind` identifies a lossy profile. Its 36 primary held-out instances matched the W8 archive. Relative to FP8 the output duration changed from 59.54 to 54.01 s. Archive consistency alone says little about perceived quality.

| Check | Result | Scope |
| --- | --- | --- |
| Two objective screens | 20 examples × 5 seeds, 100 normal stops, both screens passed | Defined automated checks |
| Blind listening | One listener, six pairs, W8 won 3, tied 2, lost 1 | These samples and this listener |
| Separate control S1C | W8 reached 192 frames in 2/5 seeds, FP8 in 0/5 | Near-silent tail risk. Excluded from the two checks above |
| Current regression | Seed 2200 hit the cap again during 8 GiB S1C prefix preparation | Control step outside the 18 held-out lines |

### What the 100 scored examples show

The scored set used five seeds for each of 18 primary lines, an edited line and S2C. All 100 W8 trials stopped normally. V1 raised 47 paired-distance advisories and one change in stopping behavior. On S2C, FP8 reached the cap while W8 stopped normally. Neither screen raised a blocking finding. Across the 18 primary lines, all 540 five-seed median distances for 30 features fell at or below their reference 95th percentiles. Acoustic features only help screen the samples. Perceived quality needs listening.

### Why report S1C separately?

An earlier anomaly led to the selection of this control. With seeds 2200 and 10103, W8 reached the cap with low-energy tails of **6.46 s** and **6.11 s**. FP8 stopped normally for both. The count of 2 in 5 describes one selected line and cannot estimate a general failure rate.

Tail measurements use a 20 ms RMS window and a 10 ms hop. The activity threshold is the higher of −65 dBFS and the peak window level minus 38 dB. See [frame counts, stop reasons and tail durations for all five pairs](../../data/quality.json).

Before delivery, listen for pauses, omissions, endings and voice consistency. Keep the original result, split the text at a natural boundary and regenerate any length-capped line. Automatic trimming can hide truncation. For original precision, evaluate an FP8 profile at 12 GiB or above.

### What did not solve the problem

**Increasing GPU residency alone.** In an earlier fixed short-line experiment, going from 0 to 2,141 rows cut the logical cold payload by 51.34%, but layer calls still needing cold experts only fell from 1,400 to 1,388. Measure traffic and host scheduling separately. This was a different workload from M2.

**Adding one more whole layer.** Boundary probes exceeded local VRAM with 21 batch layers or 13 resident layers at 24 GiB, and with 11 batch layers at 16 GiB. Main runs used 20, 12 and 10 respectively. The 16 GiB two-layer resident configuration had only 24 MiB local headroom. Check peaks with a short input on different hardware.

**Relying only on the allocator.** With the host limit removed and 32-row chunks, the local 8 GiB baseline reached about 8.29 GiB. A 16-row run completed but still required almost 55 GiB of process commit. The allocator covers only part of memory. Check segment budgets and process commit as well.

**Treating chunk sizes as equivalent.** The 24 GiB default of 128 rows took 222.15 s compared with 266.37 s at 32 rows, but produced only 51.18 s of audio. No line had matching codes. A direct ratio would mix speed and output length.

**Treating direct reads as a guaranteed floor.** A depends on the system file cache. B2 depends on device caches, read latency and LRU hits. At 12 GiB B2 requested fewer bytes yet took about 47.68 s longer to finish the same batch. Both are observed operating points.

### Diagnose the symptom first

| Symptom | Inspect | Next action |
| --- | --- | --- |
| `Insufficient free VRAM` or `MemoryError` | Free VRAM, available RAM, commit headroom | Recheck capacities, clear overrides or lower the tier. Confirm W8 is acceptable |
| Baseline fails at load | Job events, exit code, process peak | Event 9 identifies a process commit limit. Avoid inferring VRAM exhaustion from that event |
| `Invalid cold manifest` | Moved or replaced bank or shards | Keep the old copy and run `prepare` under a new path |
| `Prompt exceeds graph capacity` | Actual rows including references and text | Shorten the reference or split the request, then replan |
| `Wrong prefix state` | Role, boundary and snapshot availability | Start a new session and call `plan_prefixes` on the batch first |
| `Use the owning stream` | Thread, stream and session lifetime | Serialize on the owning thread and original CUDA stream |
| `Reference identity or digest` | Device, codec, transcript and codes | Check provenance, then re-encode authorized audio on the same device if needed |
| `finish = length` | Frames, ending, actual words | Preserve the result and retry shorter segments |
| Output creation fails | Destination existence and parent | Use a unique new directory under `runs/` |

### Does 12 GiB fit a physical 32 GB host?

Passing a 20 GiB process limit proves completion under that process constraint. System commit rose by 23.12 GiB in one 12 GiB A round and by 25.11 GiB in B2. At 8 GiB B2 reached 23.29 GiB. The desktop, system, file cache and other applications share the machine. On a physical 32 GB host, measure minimum available RAM, commit peaks, paging and actual wait time.

[Measurements and sampling limitations](measurements.md) · [Planner](../plan.html)

## 08 · Agent integration and acceptance

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [Install locally](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/en/install.md) · [Studio · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.en.md) · [Agent index](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/llms.txt)

Start with [benchmarks.json](../../data/benchmarks.json), schema `drama3.m2.public.1`. Explaining measurements, selecting a profile and verifying public tables require no model load.

### Task index

| Question | Read first | Scope |
| --- | --- | --- |
| Can a profile pass admission? | [Planning](reference.md) | Whole GiB input, byte-level guards |
| How do I run a batch? | [Quickstart](start.md) | Configured local Windows engine |
| How do I manage sessions? | [API contract](api.md) | Process, thread, stream and reference files |
| What do timing and VRAM mean? | [Measurements](measurements.md) | Fixed environment, inputs and comparisons |
| What can change with W8? | [Limitations](limits.md) | Listening and controls |
| What can I distribute? | [Sources](sources.md) | Review upstream terms for the actual package |

### Structured data

- `tiers["24"|"16"|"12"|"8"]` holds engine and baseline keys, speedup and saved seconds. `speed = null` means no comparable ratio. Never substitute zero, infinity or an uncapped result.
- `profiles` covers 20 configurations. `held_s` and `audio_s` are means of 18-line totals. `waits` stores raw round times. `local_gib`, `nonlocal_peak_gib`, `commit_gib` and `delta_gib` are peak local usage, nonlocal usage, process commit and system commit increase. Failed workers contribute observations up to interruption only.
- `status` is `PASS`, `JOB_LIMIT` or `UNCAPPED_HOST`. The failed lower-tier baselines are `b12l4c32` and `b8l0c8p`. Use `b12l4c32u` for quality and bottleneck diagnosis only.
- `utterance_ids` fixes the order of 18 line IDs. `utterances[profile][i]` follows `utterance_fields`, giving two timings in milliseconds and the sample count per round. There are 198 rows covering 11 two-round profiles. Failed profiles and single-run diagnostics are excluded.
- `pairs` records 10 direct comparisons covering 180 line instances. The `codes` and `pcm` fields use each profile's reference archive. W8 uses its own archived output.
- [summary.csv](../../data/summary.csv) is the original release table with a UTF-8 BOM. `engine_speedup` appears on eligible **baseline rows**. Read with `encoding="utf-8-sig"`.
- [utterances.csv](../../data/utterances.csv) is a long table. `mean_wait_s = (round_1_ms + round_2_ms) / 2000` and `audio_s = samples_per_round / 44100`.
- [quality.json](../../data/quality.json) separates automated screening, listening and the five matched S1C controls under schema `drama3.quality.public.1`.

### Minimal verification

Run the following at the static package root with standard-library Python 3.10 or later.

```powershell
python -B .\tools\verify.py
```

Expect `PUBLIC_DATA_OK` and the evidence digest. This verifies listed files, comparison counts and numerical relations. Aggregates cannot reconstruct the audio or independently prove waveform equality. Establishing package provenance requires a trusted external digest.

### Frozen engine code map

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

### Acceptance sequence

1. Check the working directory and input permissions. Record the full plan JSON. For an FP8-only task, reject `precision != "lossless_fp8"`.
2. Encode new references in a short-lived worker and wait for it to exit. A dedicated worker owns the model and same-device session. Serialize requests.
3. Check exit status, `report.json`, output count, stop reasons and sample counts. Preserve `meter.json`. Existing output files alone cannot prove this run completed.
4. To compare performance, fix reference codes, prompt hashes, seeds, chunking and order. Report speedups only for output-matched runs under equal limits.
5. Avoid extrapolating the 24 GiB profile to uncapped 32 GiB or another GPU. A process commit limit does not constrain physical host memory.

[Complete English Markdown](TECHNICAL_DEEP_DIVE.md) · [Machine index](../../llms.txt)

## 09 · Sources, versions and release scope

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [Install locally](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/en/install.md) · [Studio · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.en.md)

**Built with Fish Audio**. This is independent local inference research. Fish Audio supplies upstream software and model materials. The performance claims come from this project's measurements.

### Upstream versions

| Component | Pinned revision or environment |
| --- | --- |
| [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) | `dd64a85cd82e9521f7202610ede97b367fc83946` |
| [Fish Speech](https://github.com/fishaudio/fish-speech/tree/1ff3c3ed2f80d3106a83909dd25b83129c3d816f) | `1ff3c3ed2f80d3106a83909dd25b83129c3d816f` |
| [Nebuluss Windows FP8 offload](https://github.com/Nebuluss/Drama-3/blob/713d9520b6d39df200cde08d31074dffa1ffdfab/runtime/fp8_offload.py) | `713d9520b6d39df200cde08d31074dffa1ffdfab` |
| Research engine | `study.engine_v2` frozen before M2 and measured in isolated processes |
| Test environment | Windows 11 / Python 3.12.14 / PyTorch 2.8.0+cu129 / CUDA 12.9 / driver 617.14 |

M2 used the original checkpoint, pinned Fish Speech snapshot, third-party Windows staging pool and full codec as its baseline. Findings apply to this local stack. Other backends, operating systems, drivers and hosted services need separate measurements.

### Original evidence digests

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

### Distribution boundary

This publication includes a site, resource planner, aggregate measurements, normalized amplitude envelopes, sample requests and offline validation tools. It excludes playable character audio, private references, acoustic codes, weights, caches, virtual environments and raw experiment folders. The sample text illustrates the request format.

Before using or distributing upstream materials, review the applicable [Drama 3 agreement](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE), [Fish Speech agreement](https://github.com/fishaudio/fish-speech/blob/1ff3c3ed2f80d3106a83909dd25b83129c3d816f/LICENSE) and [Notice](../../NOTICE.txt). The public model link leads to the current terms. Check the agreement shipped with the pinned revision as well. MITNC-1.0 permits commercial use of original contributions subject to its conditions. Section 2 excludes Anthropic and the other parties defined there. Observe Section 1 when redistributing the work or derivatives. The Drama 3 weights and Fish Speech code remain subject to the Fish Audio Community License v1.0. Section III sets commercial conditions and requires a separate written agreement for Hosted Services as defined there. Check rights to other third-party materials and voices separately.

Obtain permission to use voices, consider the intended use of generated content, and keep private or unlicensed recordings out of public packages. Review licensing, attribution and change notices for any future distribution of an engine, model or service.

[License](../../LICENSE) · [Fish Audio Community License v1.0](../../LICENSE-Fish-Audio.txt)

### Acknowledgments and inspiration

We thank the [Strata](https://github.com/Niko1221/Strata/tree/296b59d2f73c8f04a805df29c2fa97655adace78) team for the idea of placing experts individually. We keep frequently used experts in GPU memory and bring others in from system memory as needed.

We independently implemented the hybrid engine and local Studio for Drama 3’s FP8 speech model. We also studied [audio.cpp](https://github.com/0xShug0/audio.cpp/tree/d7d8dd26f5e9edd43098678ed2e7f88524ee58e5) while evaluating CPU inference. This distribution includes no source code from Strata or audio.cpp.

Thanks to Fish Audio for the [Drama 3 model](https://huggingface.co/fishaudio/drama-3/tree/dd64a85cd82e9521f7202610ede97b367fc83946) and [Fish Speech](https://github.com/fishaudio/fish-speech/tree/1ff3c3ed2f80d3106a83909dd25b83129c3d816f). Local setup uses the Windows FP8 offload implementation from [Nebuluss/Drama-3](https://github.com/Nebuluss/Drama-3/tree/713d9520b6d39df200cde08d31074dffa1ffdfab) and applies its streaming frame callback patch to an isolated copy of Fish Speech.
