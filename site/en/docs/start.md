# From two lines to a WAV

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [Install locally](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/en/install.md) · [Studio · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.en.md)

Start with a prepared Windows installation. Generate two short requests without a reference, check their endings, then add a voice. Links on this page provide examples and a conversion helper.

## 1　Check the working directory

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

## 2　Use or prepare a cache

Reuse a previously verified `runs/cache`. To create or verify both the expert bank and W8 cache, run the command below. Reading and writing these files takes time.

```powershell
.\run.ps1 study.engine_v2 prepare runs/cache
```

The FP8 bank uses about 30.04 GiB and W8 files about 2.23 GiB. Account for the checkpoint separately and leave an additional 8 GiB when creating the cache. If verification fails, preserve the old directory, build under a fresh path in `runs/` and update `--cache` accordingly.

## 3　Prepare requests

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

## 4　Generate and inspect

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

## 5　Export line one

The batch CLI writes `.npy` arrays. Save [export_wav.py](../../examples/export_wav.py) into the engine root and run it from the same window. It works only on existing output, without playback or inference.

```powershell
.\.venv\Scripts\python.exe -E -s -B -X utf8 .\export_wav.py $out 0 "$out/line-01.wav"
```

The helper validates the stop reason, sample rate, frame count and finite values. It creates a new mono float32 WAV at 44.1 kHz and verifies the samples bit for bit on readback. Indices start at zero. Existing destinations and length-capped lines are rejected.

## 6　Reuse one voice for several lines

Use recordings you have permission to use. Prepare a mono 44,100 Hz WAV containing at least 2,048 samples and save it as `role.wav`. Place [with-reference.json](../../examples/with-reference.json) in the engine root. Replace `transcript` with the exact words in the recording.

```powershell
.\run.ps1 study.engine_v2 encode .\role.wav runs/my_role
if ($LASTEXITCODE -ne 0) { throw "Reference import failed" }
$next = "runs/role-" + [guid]::NewGuid().ToString("N")
.\run.ps1 study.engine_v2 batch .\with-reference.json $next --cache runs/cache --target 12 --mode A --warm-slots 1792
```

Reference encoding uses a separate short-lived worker on the same GPU. `runs/my_role` must be a new directory. Skip encoding if a verified reference already exists. The reference directory resolves relative to the request file. In `report.json`, `outputs[].kind` indicates a full prompt, a prefix build or a hit. Reuse depends on the actual token rows.

[Session API](api.md) · [Troubleshooting](limits.md)
