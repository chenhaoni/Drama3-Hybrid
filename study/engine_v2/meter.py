"""One CUDA LUID + node for DXGI, same PCI address for NVML. Read-only Windows x64."""
import ctypes as C
import json
import os
from pathlib import Path
import re
import statistics
import sys
import threading
import time
from time import perf_counter_ns as now
import uuid

K=C.WinDLL("kernel32",use_last_error=True)
D=C.c_uint32
Z=C.c_size_t
P=C.c_void_p
B=C.c_int32

L = C.c_int64
assert __debug__ and sys.platform == "win32" and C.sizeof(P) == 8

class Mem(C.Structure):
    _fields_=[("cb",D),("faults",D)]+[(s,Z) for s in ("peak_rss","rss","quota_p_max","quota_p","quota_np_max","quota_np",
        "commit","peak_commit","private","private_rss","shared_commit")]
class Perf(C.Structure):
    _fields_=[("cb",D)]+[(s,Z) for s in ("total","limit","peak","ram","available","cache","kernel","paged","nonpaged","page")]+[
        ("handles",D),("processes",D),("threads",D)]

def api(name,out,*args):
    fn=getattr(K,name)
    fn.restype=out
    fn.argtypes=list(args)
    return fn
SELF=api("GetCurrentProcess",P)()
proc_mem=api("K32GetProcessMemoryInfo",B,P,C.POINTER(Mem),D)
perf=api("K32GetPerformanceInfo",B,C.POINTER(Perf),D)

def check(ok):
    if not ok:
        raise C.WinError(C.get_last_error())
    return ok

COLUMNS=("tick_ns","rss","private","commit","peak_rss","peak_commit","private_rss","shared_commit","faults",
    "sys_commit","sys_limit","available","ram","sys_cache","sys_nonpaged","page","cb")
def counters(handle=SELF, retries=None):
    # The kernel can update current and peak fields while a process is growing.
    # Retry a torn read, retain the conflicting values, never synthesize a peak.
    for _ in range(8):
        t=time.perf_counter_ns()
        m=Mem()
        m.cb=C.sizeof(m)
        check(proc_mem(handle,C.byref(m),m.cb))
        if m.commit == m.private and m.peak_commit >= m.commit and m.peak_rss >= m.rss:
            break
        if retries is not None:
            retries.append([t,m.commit,m.private,m.peak_commit,m.rss,m.peak_rss])
    else:
        raise RuntimeError(f"Inconsistent Windows counters: {m.commit}, {m.private}, {m.peak_commit}, {m.rss}, {m.peak_rss}")
    x=Perf()
    x.cb=C.sizeof(x)
    check(perf(C.byref(x),x.cb))
    p=x.page
    assert m.commit==m.private and p==4096 and m.peak_commit>=m.commit and m.peak_rss>=m.rss
    return (t,m.rss,m.private,m.commit,m.peak_rss,m.peak_commit,m.private_rss,m.shared_commit,m.faults,
        x.total*p,x.limit*p,x.available*p,x.ram*p,x.cache*p,x.nonpaged*p,p,m.cb)
def measure():return dict(zip(COLUMNS,counters(),strict=True))


close = api("CloseHandle", B, P)
make=api("CreateWaitableTimerExW",P,P,C.c_wchar_p,D,D)
arm=api("SetWaitableTimer",B,P,C.POINTER(L),B,P,P,B)
wait=api("WaitForSingleObject",D,P,D)

U=C.c_uint32
Q=C.c_uint64
P=C.c_void_p
I=C.c_int32
class Desc(C.Structure):
    _fields_=[("name",C.c_wchar*128),("vendor",U),("device",U),("sub",U),("rev",U),
              ("video",C.c_size_t),("system",C.c_size_t),("shared",C.c_size_t),("luid",C.c_byte*8)]
class Video(C.Structure):
    _fields_=[("budget",Q),("usage",Q),("available",Q),("reservation",Q)]
class Physical(C.Structure):
    _fields_=[("total",Q),("free",Q),("used",Q)]

def guid(text):
    return C.create_string_buffer(uuid.UUID(text).bytes_le,16)
def method(p,index,*types):
    assert p.value
    table=C.cast(p,C.POINTER(C.POINTER(P))).contents
    return C.WINFUNCTYPE(I,P,*types)(table[index])
def checked(rc,op):
    if rc!=0: raise RuntimeError(f"{op}: {rc & 0xFFFFFFFF:08x}")



def bdf(value):
    """Normalize domain width only. No fallback to a name or device ordinal."""
    match = re.fullmatch(r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", value)
    if not match:
        raise ValueError("Invalid PCI bus ID")
    domain, bus, dev, fn = (int(z, 16) for z in match.groups())
    if dev > 31:
        raise ValueError("Invalid PCI device")
    return f"{domain:08X}:{bus:02X}:{dev:02X}.{fn}"


def node_index(mask):
    if type(mask) is not int or not 0 < mask < 2**32 or mask & (mask - 1):
        raise ValueError("CUDA device must identify exactly one DXGI node")
    return mask.bit_length() - 1


def select_adapter(devices, luid):
    if type(luid) is not bytes or len(luid) != 8 or not any(luid):
        raise ValueError("Missing or invalid CUDA LUID")
    hits = [i for i, d in enumerate(devices) if d.vendor == 0x10de and bytes(d.luid) == luid]
    if len(hits) != 1:
        raise ValueError("Expected one DXGI adapter with the exact CUDA device LUID")
    return hits[0]


def cuda_identity():
    dll = Path(sys.prefix) / "Lib/site-packages/torch/lib/cudart64_12.dll"
    rt = C.WinDLL(str(dll))
    driver = C.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvcuda.dll"))
    driver.cuDeviceGetByPCIBusId.argtypes = [C.POINTER(I), C.c_char_p]
    driver.cuDeviceGetLuid.argtypes = [P, C.POINTER(U), I]
    rt.cudaDeviceGetPCIBusId.argtypes = [P, I, I]
    luid, mask, bus = C.create_string_buffer(8), U(), C.create_string_buffer(64)
    checked(driver.cuInit(0), "cuInit")
    checked(rt.cudaDeviceGetPCIBusId(bus, len(bus), 0), "cudaDeviceGetPCIBusId")
    device = I()
    checked(driver.cuDeviceGetByPCIBusId(C.byref(device), bus.value), "cuDeviceGetByPCIBusId")
    checked(driver.cuDeviceGetLuid(luid, C.byref(mask), device.value), "cuDeviceGetLuid")
    if not any(luid.raw):
        raise ValueError("Missing CUDA LUID")
    return dict(luid=luid.raw.hex(), node=node_index(mask.value), pci=bdf(bus.value.decode("ascii")))


def adapter(identity):
    dx=C.WinDLL(str(Path(os.environ["SystemRoot"])/"System32"/"dxgi.dll"))
    factory=P()
    create=dx.CreateDXGIFactory1
    create.argtypes=[P,C.POINTER(P)]
    create.restype=I
    checked(create(guid("770aae78-f26f-4dba-a829-253c83d1b387"),C.byref(factory)),"factory")
    adapters=[]
    try:
        for i in range(32):
            a=P()
            status=method(factory,7,U,C.POINTER(P))(factory,i,C.byref(a))
            if status&0xFFFFFFFF==0x887a0002: break
            checked(status,"EnumAdapters")
            desc=Desc()
            adapters.append((a,desc))
            checked(method(a,8,C.POINTER(Desc))(a,C.byref(desc)),"GetDesc")
        choice=select_adapter([d for _,d in adapters],bytes.fromhex(identity["luid"]))
        a,desc=adapters[choice]
        ptr=P()
        checked(method(a,0,P,C.POINTER(P))(a,guid("645967a4-1392-4310-a798-8053ce3e93fd"),C.byref(ptr)),"QI")
        return dx,ptr,desc
    finally:
        for a,_ in adapters:
            method(a,2)(a)
        method(factory,2)(factory)


class Meter:
    fields = ["time_s","phase","local","budget","nonlocal","free","used",
              "rss","commit","peak_rss","peak_commit","sys_commit","sys_limit","available"]

    def __init__(self):
        self.interval = 0.010
        self.identity = cuda_identity()
        self.node = self.identity["node"]
        self.dx, self.p, self.desc = adapter(self.identity)
        self.query = method(self.p,14,U,U,C.POINTER(Video))
        self.nv = C.CDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"))
        self.device = P()
        self.started = time.perf_counter()
        self.stop = threading.Event()
        self.samples, self.periodic, self.retries = [], [], []
        self.failure = None
        self.phase = "baseline"
        self.thread = threading.Thread(target=self.worker, name="GPU and memory sampler", daemon=True)
        initialized = False
        try:
            checked(self.nv.nvmlInit_v2(), "nvmlInit_v2")
            initialized = True
            get_device = self.nv.nvmlDeviceGetHandleByPciBusId_v2
            get_device.argtypes = [C.c_char_p, C.POINTER(P)]
            checked(get_device(self.identity["pci"].encode("ascii"), C.byref(self.device)), "NVML PCI")
            buf = C.create_string_buffer(128)
            checked(self.nv.nvmlSystemGetDriverVersion(buf, len(buf)), "NVML driver")
            self.identity["driver"] = buf.value.decode("ascii")
            self.mem = self.nv.nvmlDeviceGetMemoryInfo
            self.mem.argtypes = [P, C.POINTER(Physical)]
            self.mem.restype = I
            self.first = self.take()
        except BaseException:
            if initialized:
                self.nv.nvmlShutdown()
            method(self.p,2)(self.p)
            raise

    def take(self):
        stamp=time.perf_counter()-self.started
        phase=self.phase
        local,other,dev=Video(),Video(),Physical()
        checked(self.query(self.p,self.node,0,C.byref(local)),"local usage")
        checked(self.query(self.p,self.node,1,C.byref(other)),"non-local usage")
        checked(self.mem(self.device,C.byref(dev)),"physical usage")
        self.physical=dev.total
        row=[stamp,phase,local.usage,local.budget,other.usage,dev.free,dev.used]
        if not (dev.total==dev.free+dev.used and dev.free and local.budget): raise ValueError("Bad telemetry")
        host=dict(zip(COLUMNS,counters(retries=self.retries),strict=True))
        row.extend(host[key] for key in self.fields[7:])
        self.samples.append(row)
        return dict(zip(self.fields,row))

    def worker(self):
        try:
            self.periodic=[]
            period=round(self.interval*1.e9)
            assert period==10_000_000
            handle=check(make(None,None,2,0x100002))
            try:
                origin=now()
                tick=1
                while not self.stop.is_set():
                    target=origin+tick*period
                    due=L(-max(1,(target-now()+99)//100))
                    check(arm(handle,C.byref(due),0,None,None,False))
                    if wait(handle,2000)!=0:raise RuntimeError("Timer wait failed")
                    if self.stop.is_set():break
                    begin=now()
                    z=self.take()
                    end=now()
                    self.periodic.append([tick,target,begin,end,z["time_s"],z["phase"]])
                    tick=max(tick+1,(end-origin)//period+1)
            finally:check(close(handle))
        except BaseException as e:self.failure=e

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        try:
            self.take()
            if self.failure:
                raise self.failure
        finally:
            method(self.p, 2)(self.p)
            checked(self.nv.nvmlShutdown(), "nvmlShutdown")

    def save(self, path):
        with Path(path).open("x", encoding="utf-8") as f:
            json.dump(dict(gpu=self.desc.name, device=self.identity, adapter_bytes=self.desc.video,
                           physical=self.physical, interval=self.interval, fields=self.fields,
                           rows=sorted(self.samples), periodic=self.periodic, retries=self.retries), f, separators=(",", ":"))

    def summary(self):
        rows = self.samples
        ticks = self.periodic
        gaps = sorted((b[2]-a[2])/1e6 for a,b in zip(ticks,ticks[1:]))
        values = {k: [r[i] for r in rows] for i,k in enumerate(self.fields)}
        return dict(physical=self.physical, adapter=self.desc.video, gpu=self.desc.name, device=self.identity,
                    baseline=self.first, count=len(rows), local_peak=max(values["local"]),
                    min_budget=min(values["budget"]), min_headroom=min(z[3]-z[2] for z in rows),
                    nonlocal_peak=max(values["nonlocal"]), min_free=min(values["free"]),
                    peak_rss=max(values["peak_rss"]), peak_commit=max(values["peak_commit"]),
                    peak_system=max(values["sys_commit"]), min_ram=min(values["available"]),
                    counter_retries=len(self.retries), timer="CreateWaitableTimerExW", period_ms=self.interval*1000,
                    ticks=len(ticks), skipped=ticks[-1][0]-len(ticks) if ticks else 0,
                    median_ms=statistics.median(gaps) if gaps else None,
                    p99_ms=gaps[int(0.99*len(gaps))] if gaps else None,
                    max_ms=max(gaps, default=None))
