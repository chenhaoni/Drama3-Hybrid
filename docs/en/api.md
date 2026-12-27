# Session and data contract

**One dedicated process, one active session, one owning thread and one CUDA stream.** A session temporarily patches process-wide dispatch and owns its graph buffers. Queue incoming requests and consume them serially on one worker thread. Keep live session objects on that thread.

## Request format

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

## Minimal Python worker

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

## References and snapshots

Run `encode` and wait for the worker to exit before calling `load_reference(directory, transcript)`. Pass `refs={"A": ref}` to `Session` and set `"role": "A"` on the request. For existing engine-generated references, `generated_references(run, roles)` also checks revision, prompt identity and natural termination.

Call `plan_prefixes(cases)` for the entire batch before generation. It returns reusable row counts per role. `generate(..., kind="auto")` chooses a path using the boundary and live snapshot state.

| kind | Condition | Action |
| --- | --- | --- |
| `stock` | No reusable boundary or explicitly requested | Process the full prompt |
| `build` | Positive boundary and no existing snapshot | Generate and capture the shared state |
| `hit` | Matching snapshot exists | Restore in place and generate the remainder |

`save_snapshot(role, path)` creates a new `.safetensors` file and returns an external record. Keep the record separately in a trusted location. Plan the same conditions in a new session and call `load_snapshot(case, path, record)`. A filename, length, digest, prefix or device mismatch prevents restoration. The role name alone establishes no match.

## Output checks

| File | Expected contents |
| --- | --- |
| `request_0000_codes.npy` | `int64 [F, 11]`, semantic first column and ten acoustic columns |
| `request_0000_pcm.npy` | Mono `float32 [2048 × F]`, 44,100 Hz, finite values |
| `report.json` | `session`, `outputs` and `meter`. Check each `finish` and `frames` |
| `meter.json` | Device information, sample columns, stage labels and periodic records |

For bitwise comparisons, check dtype, shape and order before comparing `codes.tobytes()` and `pcm.view(np.uint32)`. Replacing the `[F, 11]` generated array with the `[10, F]` reference format would lose the semantic column. A floating-point tolerance check cannot establish identical bit patterns.

`request_ms` covers prompt construction, autoregression, cleanup and decoding. Its components are `prompt_ms`, `ar_ms`, `trim_ms` and `wave_ms`. `finish="eos"` indicates a natural stop and `"length"` indicates the limit. Review content even after a natural stop. On failure, preserve partial files and logs, then check both exit status and the complete report.
