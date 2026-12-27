# Commands and resource planning

The entry point is `study.engine_v2`. The wrapper `run.ps1` changes to the engine root and starts its `.venv` interpreter with `-E -s -B -X utf8 -u`. Keep assertions enabled and omit `-O`. Command paths are relative to the engine root. Reference directories inside a request resolve from the request file.

## Four subcommands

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

## Order of selection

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

## Admission formulas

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

## Check the benchmark layouts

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
