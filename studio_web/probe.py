"""Short-lived read-only hardware telemetry probe for arbitrary Windows GPUs & RAM.

Primary path uses `study.engine_v2.meter.Meter` (exact CUDA PCI Bus ID + 8-byte LUID
matching across DXGI and NVML, so Optimus/hybrid laptops and any RTX 30/40/50 card are
detected accurately without hardcoding GPU names or adapter ordinals).

Fallback path still reads Win32 physical RAM/commit (`K32GetPerformanceInfo`) and DXGI
display adapters (`dxgi.dll`) so non-NVIDIA or driver-less machines get clear diagnostics
instead of opaque DLL errors.
"""
import ctypes as C
import json
import os
from pathlib import Path
import sys

from study.engine_v2.meter import Desc, Perf, api, check, checked, guid, method


def _win32_memory() -> dict:
    perf = api("K32GetPerformanceInfo", C.c_int32, C.POINTER(Perf), C.c_uint32)
    x = Perf()
    x.cb = C.sizeof(x)
    check(perf(C.byref(x), x.cb))
    page = int(x.page)
    sys_commit = int(x.total * page)
    sys_limit = int(x.limit * page)
    return {
        "ram_total": int(x.ram * page),
        "ram_available": int(x.available * page),
        "sys_commit": sys_commit,
        "sys_limit": sys_limit,
        "commit_headroom": max(0, sys_limit - sys_commit),
    }


def _enumerate_dxgi_adapters() -> list[dict]:
    adapters_out = []
    try:
        dx = C.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "dxgi.dll"))
        factory = C.c_void_p()
        create = dx.CreateDXGIFactory1
        create.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
        create.restype = C.c_int32
        checked(create(guid("770aae78-f26f-4dba-a829-253c83d1b387"), C.byref(factory)), "factory")
        ptrs = []
        try:
            for i in range(32):
                a = C.c_void_p()
                status = method(factory, 7, C.c_uint32, C.POINTER(C.c_void_p))(factory, i, C.byref(a))
                if status & 0xFFFFFFFF == 0x887A0002:
                    break
                checked(status, "EnumAdapters")
                ptrs.append(a)
                desc = Desc()
                checked(method(a, 8, C.POINTER(Desc))(a, C.byref(desc)), "GetDesc")
                adapters_out.append({
                    "name": desc.name,
                    "vendor_id": f"0x{desc.vendor:04x}",
                    "is_nvidia": desc.vendor == 0x10DE,
                    "vram_bytes": int(desc.video),
                    "luid": bytes(desc.luid).hex(),
                })
        finally:
            for a in ptrs:
                method(a, 2)(a)
            method(factory, 2)(factory)
    except Exception:
        pass
    return adapters_out


def _enumerate_cuda_devices() -> list[dict]:
    devices = []
    try:
        driver = C.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvcuda.dll"))
        if driver.cuInit(0) != 0:
            return devices
        count = C.c_int32(0)
        if driver.cuDeviceGetCount(C.byref(count)) != 0:
            return devices
        driver.cuDeviceGetName.argtypes = [C.c_char_p, C.c_int32, C.c_int32]
        driver.cuDeviceTotalMem_v2.argtypes = [C.POINTER(C.c_size_t), C.c_int32]
        for idx in range(count.value):
            name_buf = C.create_string_buffer(128)
            total = C.c_size_t(0)
            if driver.cuDeviceGetName(name_buf, len(name_buf), idx) == 0:
                driver.cuDeviceTotalMem_v2(C.byref(total), idx)
                devices.append({
                    "index": idx,
                    "name": name_buf.value.decode("utf-8", errors="replace"),
                    "total_bytes": int(total.value),
                })
    except Exception:
        pass
    return devices


def main() -> int:
    win_mem = _win32_memory()
    dxgi_adapters = _enumerate_dxgi_adapters()
    cuda_devices = _enumerate_cuda_devices()

    try:
        from study.engine_v2.meter import Meter
        meter = Meter()
        try:
            snap = meter.first
            payload = {
                "ok": True,
                "cuda_ready": True,
                "gpu": meter.desc.name,
                "device": meter.identity,
                "cuda_devices": cuda_devices,
                "dxgi_adapters": dxgi_adapters,
                "physical_vram": int(meter.physical),
                "adapter_vram": int(meter.desc.video),
                "local_used": int(snap["local"]),
                "local_budget": int(snap["budget"]),
                "nonlocal_used": int(snap["nonlocal"]),
                "vram_free_physical": int(snap["free"]),
                "vram_used_physical": int(snap["used"]),
                "vram_free_effective": int(min(snap["free"], max(0, snap["budget"] - snap["local"]))),
                "ram_total": win_mem["ram_total"],
                "ram_available": int(snap["available"]),
                "sys_commit": int(snap["sys_commit"]),
                "sys_limit": int(snap["sys_limit"]),
                "commit_headroom": int(max(0, snap["sys_limit"] - snap["sys_commit"])),
            }
        finally:
            method(meter.p, 2)(meter.p)
            checked(meter.nv.nvmlShutdown(), "nvmlShutdown")
        print(json.dumps(payload, ensure_ascii=False))
        return 0
    except BaseException as exc:
        # Graceful fallback so non-NVIDIA / driverless / remote machines still see accurate RAM & adapters
        primary_gpu = dxgi_adapters[0]["name"] if dxgi_adapters else "No GPU detected"
        payload = {
            "ok": True,
            "cuda_ready": False,
            "cuda_error": f"{type(exc).__name__}: {exc}",
            "gpu": primary_gpu,
            "device": None,
            "cuda_devices": cuda_devices,
            "dxgi_adapters": dxgi_adapters,
            "physical_vram": dxgi_adapters[0]["vram_bytes"] if dxgi_adapters else 0,
            "adapter_vram": dxgi_adapters[0]["vram_bytes"] if dxgi_adapters else 0,
            "local_used": 0,
            "local_budget": 0,
            "nonlocal_used": 0,
            "vram_free_physical": 0,
            "vram_used_physical": 0,
            "vram_free_effective": 0,
            "ram_total": win_mem["ram_total"],
            "ram_available": win_mem["ram_available"],
            "sys_commit": win_mem["sys_commit"],
            "sys_limit": win_mem["sys_limit"],
            "commit_headroom": win_mem["commit_headroom"],
        }
        print(json.dumps(payload, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
