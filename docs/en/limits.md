# Quality boundaries and troubleshooting

Separate three questions. **Did the run finish? Did the output match? Does it sound right?** These require, respectively, process records, raw codes and PCM, and listening.

## Assessing the 8 GiB profile

The precision tag `lossy_w8g128_approved_blind` identifies a lossy profile. Its 36 primary held-out instances matched the W8 archive. Relative to FP8 the output duration changed from 59.54 to 54.01 s. Archive consistency alone says little about perceived quality.

| Check | Result | Scope |
| --- | --- | --- |
| Two objective screens | 20 examples × 5 seeds, 100 normal stops, both screens passed | Defined automated checks |
| Blind listening | One listener, six pairs, W8 won 3, tied 2, lost 1 | These samples and this listener |
| Separate control S1C | W8 reached 192 frames in 2/5 seeds, FP8 in 0/5 | Near-silent tail risk. Excluded from the two checks above |
| Current regression | Seed 2200 hit the cap again during 8 GiB S1C prefix preparation | Control step outside the 18 held-out lines |

## What the 100 scored examples show

The scored set used five seeds for each of 18 primary lines, an edited line and S2C. All 100 W8 trials stopped normally. V1 raised 47 paired-distance advisories and one change in stopping behavior. On S2C, FP8 reached the cap while W8 stopped normally. Neither screen raised a blocking finding. Across the 18 primary lines, all 540 five-seed median distances for 30 features fell at or below their reference 95th percentiles. Acoustic features only help screen the samples. Perceived quality needs listening.

## Why report S1C separately?

An earlier anomaly led to the selection of this control. With seeds 2200 and 10103, W8 reached the cap with low-energy tails of **6.46 s** and **6.11 s**. FP8 stopped normally for both. The count of 2 in 5 describes one selected line and cannot estimate a general failure rate.

Tail measurements use a 20 ms RMS window and a 10 ms hop. The activity threshold is the higher of −65 dBFS and the peak window level minus 38 dB. See [frame counts, stop reasons and tail durations for all five pairs](../../data/quality.json).

Before delivery, listen for pauses, omissions, endings and voice consistency. Keep the original result, split the text at a natural boundary and regenerate any length-capped line. Automatic trimming can hide truncation. For original precision, evaluate an FP8 profile at 12 GiB or above.

## What did not solve the problem

**Increasing GPU residency alone.** In an earlier fixed short-line experiment, going from 0 to 2,141 rows cut the logical cold payload by 51.34%, but layer calls still needing cold experts only fell from 1,400 to 1,388. Measure traffic and host scheduling separately. This was a different workload from M2.

**Adding one more whole layer.** Boundary probes exceeded local VRAM with 21 batch layers or 13 resident layers at 24 GiB, and with 11 batch layers at 16 GiB. Main runs used 20, 12 and 10 respectively. The 16 GiB two-layer resident configuration had only 24 MiB local headroom. Check peaks with a short input on different hardware.

**Relying only on the allocator.** With the host limit removed and 32-row chunks, the local 8 GiB baseline reached about 8.29 GiB. A 16-row run completed but still required almost 55 GiB of process commit. The allocator covers only part of memory. Check segment budgets and process commit as well.

**Treating chunk sizes as equivalent.** The 24 GiB default of 128 rows took 222.15 s compared with 266.37 s at 32 rows, but produced only 51.18 s of audio. No line had matching codes. A direct ratio would mix speed and output length.

**Treating direct reads as a guaranteed floor.** A depends on the system file cache. B2 depends on device caches, read latency and LRU hits. At 12 GiB B2 requested fewer bytes yet took about 47.68 s longer to finish the same batch. Both are observed operating points.

## Diagnose the symptom first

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

## Does 12 GiB fit a physical 32 GB host?

Passing a 20 GiB process limit proves completion under that process constraint. System commit rose by 23.12 GiB in one 12 GiB A round and by 25.11 GiB in B2. At 8 GiB B2 reached 23.29 GiB. The desktop, system, file cache and other applications share the machine. On a physical 32 GB host, measure minimum available RAM, commit peaks, paging and actual wait time.

[Measurements and sampling limitations](measurements.md) · [Planner](../../site/en/plan.html)
