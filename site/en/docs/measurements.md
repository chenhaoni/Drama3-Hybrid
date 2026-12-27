# Measurements and verification

**One machine, four capacity profiles.** Windows 11, Ryzen 7 7800X3D, 127.11 GiB RAM and an RTX 5090 with a 475 W power cap. The engine used eight CPU threads. M2 finished on 24 December 2026. There was no uncapped 32 GiB trial.

[Per-line timing](../../data/utterances.csv) · [Summary table](../../data/summary.csv) · [Machine-readable results](../../data/benchmarks.json) · [Public verifier](../../tools/verify.py)

## Waiting for the same 18 lines

The local baseline uses the original Drama 3 checkpoint, pinned Fish Speech snapshot, Nebuluss Windows FP8 staging pool and full codec. That pool explicitly excludes CUDA Graph and concurrent requests. Both paths use 32-row chunks and the same roles, prompts and seeds. The predeclared comparison selects the faster measured baseline that satisfies the limits and matches the output bit for bit.

| Tier GiB | Baseline s | Engine s | Audio s | Pooled RTF | Gain | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 266.37 | 36.01 | 59.54 | 0.605 | 7.40× | FP8 |
| 16 | 310.05 | 44.10 | 59.54 | 0.741 | 7.03× | FP8 |
| 12 | Commit limit | 142.75 | 59.54 | 2.398 | — | FP8 |
| 8 | Commit limit | 111.47 | 54.01 | 2.064 | — | Lossy W8 |

Times are two-round means. RTF divides total time by total audio duration. Speedup divides pooled baseline wait by pooled engine wait. Ratios require matching limits, codes and waveform. The 8 GiB output has a different duration and precision, so comparing its raw wait directly with 12 GiB would be misleading.

## Startup, batches and per-line use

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

## Round variation and storage costs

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

## VRAM and host memory

| Profile | Local VRAM | Nonlocal | Working set | Process commit | System rise |
| --- | ---: | ---: | ---: | ---: | ---: |
| e24 | 14.373 | 23.817 | 27.834 | 44.510 | 45.708 |
| e16 | 12.381 | 25.818 | 29.855 | 44.159 | 44.363 |
| e12 | 10.387 | 4.840 | 8.931 | 15.547 | 23.124 |
| e8 | 6.002 | 9.346 | 13.404 | 11.114 | 20.365 |

Values are GiB. Each column takes its own maximum across both rounds. Before loading the model, the worker sets and reads back the PyTorch allocator fraction as target × 2³⁰ divided by total bytes from cudaMemGetInfo. An independent check takes the higher local peak from two in-process DXGI samplers, including load, 192-frame stress decode and cleanup.

Nonlocal range was 0 MiB in every primary held-out engine run. Registered host bytes matched the observed unmapping delta. Framework pins also contribute to the peak. The native sampler targeted 10 ms. Gaps reached 580.12 ms for the engine including controls and 1,360.24 ms across all formal and supplemental runs. Transient migrations between samples cannot be ruled out.

Process commit limits were 64 GiB for 24 / 16 GiB and 20 GiB for 12 / 8 GiB. Both lower-tier baselines raised Job event 9 twice. The 12 GiB workers exited with 0xC0000005. The 8 GiB workers returned 42 after catching the exception. System commit rose by 23.12 / 20.35 GiB for 12 GiB A and 20.07 GiB in a separate repeat. No background correction was applied. A consistent 20.6 GiB ceiling was not demonstrated.

## Why include the default chunk size?

| Tier | Rows | Commit cap | Runs | Wait s | Audio s | Matches | Commit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 128 | 64.0 | 1 | 222.15 | 51.18 | 0/18 | 53.74 |
| 16 | 128 | 64.0 | 1 | 245.27 | 51.18 | 0/18 | 54.36 |
| 12 | 128 | None | 1 | 249.32 | 51.18 | 0/18 | 54.73 |
| 12 | 32 | None | 2 | 339.89 | 59.54 | 36/36 | 54.73 |
| 8 | 16 | None | 1 | 326.72 | 51.18 | 0/18 | 54.98 |
| 8 | 8 | None | 2 | 422.78 | 66.22 | 0/36 | 54.99 |

The three 128-row profiles matched each other but no line matched the 32-row reference. The 8 GiB 16-row run also lasted 51.18 s, yet each line differed from the 128-row group. S4C reached the length limit twice at eight rows. Equal duration cannot establish equal output.

## How to verify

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
