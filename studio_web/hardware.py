"""Hardware inspection and deterministic study.engine_v2.plan evaluation for any PC."""
import json
import os
from pathlib import Path
import subprocess
import sys

from lab.plan import GIB, SLOTS
from study.engine_v2.plan import FP8, STOP_NOTE, TIERS, plan as compute_plan

from .paths import DEFAULT_CACHE_DIR, ROOT


def _to_gib(num_bytes: int) -> float:
    return round(num_bytes / GIB, 3)


def enrich_hardware_telemetry(data: dict) -> dict:
    """Attach GiB metrics, auto plan, explicit per-tier fit, and tight-headroom fallback."""
    if not data.get("ok"):
        return data

    cuda_ready = bool(data.get("cuda_ready", True))
    free_vram = int(data.get("vram_free_effective", 0))
    avail_ram = int(data.get("ram_available", 0))
    commit_headroom = int(data.get("commit_headroom", 0))

    data["gib"] = {
        "physical_vram": _to_gib(int(data.get("physical_vram", 0))),
        "local_used": _to_gib(int(data.get("local_used", 0))),
        "local_budget": _to_gib(int(data.get("local_budget", 0))),
        "nonlocal_used": _to_gib(int(data.get("nonlocal_used", 0))),
        "vram_free_physical": _to_gib(int(data.get("vram_free_physical", 0))),
        "vram_free_effective": _to_gib(free_vram),
        "ram_total": _to_gib(int(data.get("ram_total", 0))),
        "ram_available": _to_gib(avail_ram),
        "sys_commit": _to_gib(int(data.get("sys_commit", 0))),
        "sys_limit": _to_gib(int(data.get("sys_limit", 0))),
        "commit_headroom": _to_gib(commit_headroom),
    }

    if not cuda_ready:
        data["recommended"] = {
            "ok": False,
            "error": data.get("cuda_error") or "No supported NVIDIA CUDA GPU detected",
            "error_type": "CudaUnavailable",
        }
        data["tier_availability"] = {
            str(tier): {
                "ok": False,
                "error": data.get("cuda_error") or "Requires NVIDIA CUDA GPU",
                "error_type": "CudaUnavailable",
            }
            for tier in TIERS
        }
        data["best_explicit"] = None
        return data

    recommended = evaluate_plan_bytes(free_vram, avail_ram, commit_headroom)
    tier_availability = {
        str(tier): evaluate_plan_bytes(free_vram, avail_ram, commit_headroom, target=tier)
        for tier in TIERS
    }

    # On tight-headroom GPUs (e.g., 8 GB card with 6.90 GiB free VRAM < 7.00 GiB auto margin,
    # yet >= 6.875 GiB vram_guard), surface the highest explicit --target tier that passes guards.
    best_explicit = None
    for tier in TIERS:
        cand = tier_availability[str(tier)]
        if cand.get("ok"):
            best_explicit = cand["plan"]
            break

    data["recommended"] = recommended
    data["best_explicit"] = best_explicit
    data["requires_explicit_target"] = (not recommended.get("ok")) and (best_explicit is not None)
    data["tier_availability"] = tier_availability
    return data


def probe_hardware(timeout_s: float = 15.0) -> dict:
    """Query live DXGI/NVML/Win32 metrics in a clean child process (zero CUDA in web process)."""
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("NUMBA_NUM_THREADS", "1")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [sys.executable, "-E", "-s", "-B", "-X", "utf8", "-u", "-m", "studio_web.probe"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            env=env,
            creationflags=flags,
        )
    except Exception as exc:
        return {"ok": False, "cuda_ready": False, "error": f"{type(exc).__name__}: {exc}"}

    raw = (proc.stdout or "").strip().splitlines()
    if not raw:
        err = (proc.stderr or "").strip() or f"probe exited with {proc.returncode}"
        return {"ok": False, "cuda_ready": False, "error": err}
    try:
        data = json.loads(raw[-1])
    except json.JSONDecodeError as exc:
        return {"ok": False, "cuda_ready": False, "error": f"Invalid probe output: {exc}"}

    return enrich_hardware_telemetry(data)


def build_cli_command(plan_dict: dict, *, cache_dir: Path | None = None,
                      input_path: str = "runs/my_studio/requests.json",
                      output_path: str = "runs/my_studio/out") -> str:
    rel_cache = "runs/cache"
    if cache_dir is not None:
        try:
            rel_cache = Path(cache_dir).resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            rel_cache = str(cache_dir)
    parts = [
        r".\.venv\Scripts\python.exe -E -s -B -X utf8 -u -m study.engine_v2 batch",
        input_path,
        output_path,
        f"--cache {rel_cache}",
        f"--target {plan_dict['tier']}",
        f"--mode {plan_dict['mode']}",
    ]
    if plan_dict["gpu_slots"] != TIERS[plan_dict["tier"]]:
        parts.append(f"--gpu-slots {plan_dict['gpu_slots']}")
    if plan_dict["mode"] != "full":
        parts.append(f"--warm-slots {plan_dict['warm_slots']}")
    if plan_dict["mode"] == "B2" and plan_dict.get("cache_budget"):
        parts.append(f"--cache-gib {plan_dict['cache_budget'] // GIB}")
    return " ".join(parts)


def evaluate_plan_bytes(
    free_vram: int,
    available_ram: int,
    commit_headroom: int,
    *,
    target: int | None = None,
    mode: str = "auto",
    gpu_slots: int | None = None,
    warm_slots: int | None = None,
    cache_gib: int = 0,
) -> dict:
    """Pure CPU deterministic evaluation wrapping study.engine_v2.plan.plan."""
    try:
        cache_budget = int(cache_gib) * GIB if mode == "B2" else 0
        p = compute_plan(
            int(free_vram),
            int(available_ram),
            int(commit_headroom),
            target=target,
            mode=mode,
            gpu_slots=gpu_slots,
            warm_slots=warm_slots,
            cache_budget=cache_budget,
        )
        d = p.to_dict()
        d["vram_guard_gib"] = round(d["vram_guard"] / GIB, 3)
        d["ram_guard_gib"] = round(d["ram_guard"] / GIB, 3)
        d["commit_guard_gib"] = round(d["commit_guard"] / GIB, 3)
        d["cold_slots"] = SLOTS - d["gpu_slots"] - d["warm_slots"]
        d["total_slots"] = SLOTS
        d["lossless"] = d["precision"] == FP8
        d["cli_command"] = build_cli_command(d, cache_dir=DEFAULT_CACHE_DIR)
        return {"ok": True, "plan": d}
    except (ValueError, MemoryError) as exc:
        return {"ok": False, "error": str(exc), "error_type": type(exc).__name__}


def evaluate_plan_gib(
    free_vram_gib: float,
    available_ram_gib: float,
    commit_headroom_gib: float,
    *,
    target: int | None = None,
    mode: str = "auto",
    gpu_slots: int | None = None,
    warm_slots: int | None = None,
    cache_gib: int = 0,
) -> dict:
    if any(v < 0 or v > 4096 for v in (free_vram_gib, available_ram_gib, commit_headroom_gib)):
        return {"ok": False, "error": "Capacity values must be between 0 and 4096 GiB", "error_type": "ValueError"}
    return evaluate_plan_bytes(
        int(round(free_vram_gib * GIB)),
        int(round(available_ram_gib * GIB)),
        int(round(commit_headroom_gib * GIB)),
        target=target,
        mode=mode,
        gpu_slots=gpu_slots,
        warm_slots=warm_slots,
        cache_gib=cache_gib,
    )
