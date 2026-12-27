"""Initialize project-local caches before importing torch, Fish Speech or Triton."""

import os
import sys
import json
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = ROOT
if os.name == "nt" and not str(ROOT).isascii():
    import ctypes

    buf = ctypes.create_unicode_buffer(32768)
    if (
        not ctypes.windll.kernel32.GetShortPathNameW(str(ROOT), buf, len(buf))
        or not buf.value.isascii()
    ):
        raise RuntimeError("Triton TCC requires an ASCII path or Windows short names")
    BUILD_ROOT = Path(buf.value)
LOCAL = ROOT / ".local"
REF = LOCAL / "ref"
BASE = json.loads((LOCAL / "baseline.json").read_text(encoding="utf-8-sig"))
CKPT = Path(BASE["checkpoint"])
# Hugging Face snapshots do not ship the local revision.txt marker.
# setup_runtime.py verifies all 18 files before recording verified_config.
marker = CKPT / "revision.txt"
if marker.is_file():
    if marker.read_text("utf-8-sig").strip() != BASE["revision"]:
        raise RuntimeError("Checkpoint revision changed")
elif hashlib.sha256((CKPT / "config.json").read_bytes()).hexdigest() != BASE.get("verified_config"):
    raise RuntimeError("Checkpoint configuration changed")
if not Path(sys.prefix).samefile(ROOT / ".venv"):
    raise RuntimeError("Run with .venv/Scripts/python -B -X utf8 -m lab.<tool>")
for key in ("PYTHONHOME", "PYTHONPATH"):
    os.environ.pop(key, None)
os.environ.update(VIRTUAL_ENV=sys.prefix, PYTHONNOUSERSITE="1", PYTHONUTF8="1")
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
for key, path in dict(
    TEMP="tmp",
    TMP="tmp",
    TRITON_CACHE_DIR="cache/triton",
    HF_HOME="cache/hf",
    TORCH_HOME="cache/torch",
    TORCHINDUCTOR_CACHE_DIR="cache/inductor",
    NUMBA_CACHE_DIR="cache/numba",
    MPLCONFIGDIR="cache/mpl",
    CUDA_CACHE_PATH="cache/cuda",
    XDG_CACHE_HOME="cache/xdg",
    TRITON_HOME="cache/triton_home",
).items():
    dest = LOCAL / path
    dest.mkdir(exist_ok=True, parents=True)
    os.environ[key] = str(BUILD_ROOT / ".local" / path)
os.environ.update(FISH_DRAMA3_CUDA_GRAPH="0", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
compiler = Path(sys.prefix) / "Lib/site-packages/triton/runtime/tcc/tcc.exe"
if compiler.exists():
    os.environ["CC"] = str(BUILD_ROOT / compiler.relative_to(ROOT))
    if BUILD_ROOT != ROOT:
        # TCC's command-line parser cannot represent the Chinese workspace in CP1252.
        # Adjust just the compiler argv in this process, leaving the snapshot intact.
        import triton.runtime.build as build

        _original_cc_cmd = build._cc_cmd

        def _ascii_argv(*args, **kwargs):
            return [
                str(arg).replace(str(ROOT), str(BUILD_ROOT))
                for arg in _original_cc_cmd(*args, **kwargs)
            ]

        build._cc_cmd = _ascii_argv
sys.path.insert(0, str(REF))


def verify():
    for path, digest in BASE["files"].items():
        if hashlib.sha256((REF / path).read_bytes()).hexdigest().upper() != digest:
            raise RuntimeError(f"Local reference changed: {path}")


if __name__ == "__main__":
    verify()
    import torch
    import triton
    import psutil
    import fp8_offload
    from fish_speech.models.text2semantic.fish_omni import fp8_moe
    from fish_speech.models.dac import inference

    for module in (fp8_offload, fp8_moe, inference):
        if not Path(module.__file__).resolve().is_relative_to(REF):
            raise RuntimeError(f"Unexpected external module: {module.__file__}")
    print(
        sys.version,
        torch.__version__,
        torch.version.cuda,
        triton.__version__,
        torch.cuda.get_device_name(),
    )
    print(torch.cuda.mem_get_info(), psutil.virtual_memory().available)
    a = torch.ones((1, 2048), device="cuda:0", dtype=torch.bfloat16)
    q, s = fp8_moe.quantize_groups(fp8_moe.quant_kernel, a, 2048)
    print("Group quantization", q.shape, s.shape, float(q.float().max()))
