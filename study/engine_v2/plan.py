"""Deterministic policy. Resource inputs are available bytes, not installed capacity.

Target tiers are reproducible profiles, not claims of testing a physical card.
The RAM and commit estimates are admission guards, not telemetry. All ratios
are integer arithmetic. Explicit overrides still have to fit both guards.
"""
from dataclasses import asdict, dataclass

from lab.plan import EXPERT, GIB, MIB, SLOTS
from .layout import Layout, STRIDE, WINDOW

FP8 = "lossless_fp8"
W8 = "lossy_w8g128_approved_blind"
STOP_NOTE = "S1C seed 2200 reached the length cap with a near-silent tail in 2/5 controls."
TIERS = {24: 2141, 16: 1458, 12: 776, 8: 0}
WARM_PRESETS = (1536, 1792, 2048, 3072, 4096, 5120)


def _uint(name, value):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class Plan:
    tier: int
    precision: str
    gpu_slots: int
    mode: str
    warm_slots: int
    cache_budget: int
    vram_guard: int
    ram_guard: int
    commit_guard: int

    @property
    def layout(self):
        return Layout(self.gpu_slots, self.warm_slots)

    @property
    def lru_slots(self):
        return self.cache_budget // STRIDE - self.warm_slots if self.mode == "B2" else 0

    @property
    def full(self):
        return self.mode == "full"

    @property
    def quantized(self):
        return self.precision == W8

    def to_dict(self):
        return dict(asdict(self), lru_slots=self.lru_slots, graph="frame" if self.full else "segments",
                    scheme="w8g128_all" if self.quantized else "fp8",
                    stop_note=STOP_NOTE if self.quantized else None)


def _candidate(tier, mode, gpu, warm, budget):
    layout = Layout(gpu, warm)
    w8 = tier == 8
    # Reserve for runtime, codec, CUDA graph, pool and allocator fragmentation.
    device = (7040 if w8 else 9728) * MIB + gpu * EXPERT
    cpu_bytes = (SLOTS - gpu) * EXPERT
    if mode == "full":
        if warm or budget:
            raise ValueError("Full residency does not use a file window or LRU")
        ram = cpu_bytes + 12 * GIB
        commit = cpu_bytes + 26 * GIB
    else:
        if mode == "B2":
            entries = budget // STRIDE - warm
            if not 0 < entries <= layout.cold_slots:
                raise ValueError("B2 budget must fit warm pages and a nonempty bounded LRU")
        elif mode != "A" or budget:
            raise ValueError("A uses the OS cache only")
        footprint = (budget or warm * STRIDE) + WINDOW * STRIDE
        ram = footprint + 8 * GIB
        # On WDDM, moving more experts to the GPU can increase private commit.
        # Also budget the mapped interval, which is absent from process commit.
        commit = footprint + (13 if w8 else 15) * GIB + gpu * EXPERT
    return Plan(tier, W8 if w8 else FP8, gpu, mode, warm, budget, device, ram, commit)


def plan(free_vram, available_ram, commit_headroom, *, target=None, mode="auto",
         gpu_slots=None, warm_slots=None, cache_budget=0):
    """Choose a profile. None selects the highest fitting tier, full first.

    mode is auto, full, A (buffered file), or B2 (unbuffered + LRU).
    cache_budget includes warm pages but excludes the separate 64-row window.
    Low-memory auto policy never silently falls back to a smaller, untested
    warm set. Use explicit overrides for calibration and exploratory runs.
    """
    for name, value in (("free_vram", free_vram), ("available_ram", available_ram),
                        ("commit_headroom", commit_headroom), ("cache_budget", cache_budget)):
        _uint(name, value)
    if target is not None and _uint("target", target) not in TIERS:
        raise ValueError("Expected a tier in GiB: 8, 12, 16 or 24")
    if mode not in ("auto", "full", "A", "B2") or bool(cache_budget) != (mode == "B2"):
        raise ValueError("Only B2 requires a nonzero cache_budget")
    if gpu_slots is not None:
        Layout(gpu_slots, 0)
    if warm_slots is not None:
        Layout(0, warm_slots)
    for tier in ([target] if target is not None else TIERS):
        if target is None and gpu_slots is None and free_vram < (tier - 1) * GIB:
            continue
        gpu = TIERS[tier] if gpu_slots is None else gpu_slots
        if mode == "auto":
            choices = ("full", "A") if warm_slots is None else ("A",)
        else:
            choices = (mode,)
        for storage in choices:
            defaults = (0,) if storage == "full" else ((3072, 2048) if tier == 8 else (1792, 1536))
            for slots in ((warm_slots,) if warm_slots is not None else defaults):
                warm = min(slots, SLOTS - gpu) if warm_slots is None else slots
                if storage == "B2" and warm_slots is None and cache_budget // STRIDE <= warm:
                    continue
                candidate = _candidate(tier, storage, gpu, warm, cache_budget)
                if (free_vram >= candidate.vram_guard and available_ram >= candidate.ram_guard
                        and commit_headroom >= candidate.commit_guard):
                    return candidate
    raise MemoryError("Insufficient free VRAM, available RAM or system commit headroom")
