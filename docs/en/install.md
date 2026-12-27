# Install on Windows

[简体中文](../install.md) · [Home](../../README.md) · [Studio and MCP](../../studio_web/README.en.md) · [CLI](start.md)

This local research engine targets a pinned Drama 3 revision. The installer assembles the runtime from public sources. End-to-end setup and synthesis on an independent fresh machine are still unverified. Published measurements came from the existing research environment.

## Before installing

- Use 64-bit Windows with an NVIDIA GPU and driver compatible with PyTorch 2.8.0 cu129. The driver, kernels and Triton must also support your hardware. CPU memory and disk help with placement. Synthesis requires CUDA.
- Install [Git](https://git-scm.com/download/win) and [uv](https://docs.astral.sh/uv/getting-started/installation/). Check `git --version` and `uv --version` in PowerShell. Setup uses 64-bit Python 3.12.
- Choose a short ASCII path. Allow about 42 GB for the checkpoint, 30.04 GiB for packed experts and 2.23 GiB for W8, plus the environment and temporary downloads. **100 GiB or more free** is a planning estimate. Available RAM, commit headroom and free VRAM all affect admission.
- Review the [project terms](../../LICENSE), [attribution and changes](../../NOTICE) and [upstream terms](../../LICENSE-Fish-Audio.txt). MITNC-1.0 covers original contributions. For Drama 3 and Fish Speech, check Section III of the Fish Audio Community License v1.0 before commercial use or hosting. Keep Studio and its APIs local. Keep recordings, voice libraries and credentials private.

## First setup

```powershell
git clone https://github.com/chenhaoni/Drama3-Hybrid.git
Set-Location Drama3-Hybrid
.\bootstrap.ps1
```

The script creates `.venv` in the checkout. It obtains torch and torchaudio for CUDA 12.9 from PyTorch, installs remaining dependencies from PyPI, then checks the [18-file model manifest](../../tools/checkpoint.sha256) and expert order. Setup applies the public frame callback patch to an isolated copy of Fish Speech and records its provenance and hashes. The checkpoint stays in the upstream format.

If you already have an **exact, complete** snapshot, replace the last command above with the following in a fresh checkout. Substitute the folder containing `config.json` and all shards. The folder is read-only to the installer and must stay accessible. Dependencies and reference sources still require network access.

```powershell
.\bootstrap.ps1 -Checkpoint 'D:\models\drama-3'
```

Append `-SkipCache` to defer building the large caches. Complete this step before generating speech.

```powershell
.\run.ps1 study.engine_v2 prepare runs/cache
```

## First run

Double-click `Start-Studio.cmd`. Open `http://127.0.0.1:7860/`, review the recommended profile and pick a destination. Start with one short line and no reference voice. Check the WAV and stop reason. Importing an authorized voice uses CUDA separately and requires an idle engine.

| Symptom | Action |
| --- | --- |
| Script execution is restricted | Check `Get-ExecutionPolicy -List`. Follow any managed policy. On a personal machine where local scripts are allowed, review the files first. `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` applies to the current terminal and expires when it closes. [Microsoft guidance](https://learn.microsoft.com/powershell/module/microsoft.powershell.core/about/about_execution_policies) |
| Interrupted download | Retry the same command in the same folder once connectivity returns. Files are verified again. |
| Hash mismatch | Check the manifest and [pinned sources](sources.md). Restore the original file and leave the manifest intact. |
| Pre-existing environment | Clone into a fresh directory and preserve existing data. |
| Compiler cannot handle the path | Use a short ASCII path to avoid depending on Windows short names. |
| Automatic planning fails | Check free VRAM, available physical RAM and system commit headroom. Free resources and refresh before retrying. |
| A line trails off or hits the cap | Shorten it, check `finish` and listen. Try FP8 when resources permit. |

Keep `.local`, `.venv`, `runs` and custom output locations private. Remove absolute paths, audio, role information, text and credentials before sharing diagnostics.

## Check the release data

From the repository root, run `python -B tools/verify.py` with standard-library Python 3.10+ or use `.\.venv\Scripts\python.exe -B tools\verify.py` after setup. It checks the published files and numerical relationships without downloading a model or starting inference.
