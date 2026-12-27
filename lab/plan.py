"""FP8 weight accounting for the pinned 8-shard Drama 3 revision. No CUDA import."""

from dataclasses import dataclass, asdict
import math

GIB = 2**30
MIB = 2**20
LAYERS = 40
BANK = 256
SLOTS = BANK * LAYERS
EXPERT = 3146496
DENSE = 7374776576
HEAD_SAVING = 1016590336
EMBED_SAVING = 1016594432
GPU_HEADROOM = 3
RAM_HEADROOM = 6
FULL_EMBED = 252288 * 2048 * 2
SAVING = dict(base=0, head=HEAD_SAVING, embed=EMBED_SAVING, compact=HEAD_SAVING + EMBED_SAVING)


@dataclass(frozen=True)
class Plan:
    budget: int
    variant: str
    dense: int
    pool: int
    slots: int
    max_slots: int
    expert_bytes: int
    used: int

    def to_dict(self):
        return asdict(self)

    def cpu_weights(self, ranked=False, split=False):
        """Bound for host backing, excluding staging and transient copies."""
        embed = FULL_EMBED if self.variant in ("embed", "compact") else 0
        if split:
            return (SLOTS - self.slots) * EXPERT + embed
        full_layers = self.slots // BANK if not ranked else max(0, LAYERS - (SLOTS - self.slots))
        return (LAYERS - full_layers) * BANK * EXPERT + embed

    def minimum_free(self, ranked=False, split=False):
        return self.used / GIB + GPU_HEADROOM, self.cpu_weights(ranked, split) / GIB + RAM_HEADROOM

    def split_ranges(self, free_gpu, free_ram):
        """Inclusive feasible integer intervals for disjoint storage.

        A shortage of host memory imposes a *lower* bound. Full residency
        needs no pool and can be feasible even if e.g. 10,239 is not.
        """
        embed = FULL_EMBED if self.variant in ("embed", "compact") else 0
        host = math.floor((free_ram - RAM_HEADROOM) * GIB) - embed
        gpu = min(self.budget, math.floor((free_gpu - GPU_HEADROOM) * GIB)) - self.dense
        low = max(0, SLOTS - host // EXPERT)
        high = min(SLOTS - 1, gpu // EXPERT - BANK)
        intervals = [(low, high)] if low <= high else []
        if host >= 0 and gpu >= SLOTS * EXPERT:
            if intervals and high == SLOTS - 1:
                return [(low, SLOTS)]
            intervals.append((SLOTS, SLOTS))
        return intervals


def bank_locations(hot_ids, size=BANK):
    """Map original expert IDs to ordered, disjoint rows of two compact banks."""
    hot = set(hot_ids)
    if (
        not hot
        or len(hot) == size
        or sorted(hot) != list(hot_ids)
        or not hot <= set(range(size))
        or any(type(i) is not int for i in hot)
    ):
        raise ValueError("Expected sorted unique IDs for a partial expert bank")
    rows = []
    counts = [0, 0]
    for i in range(size):
        on_gpu = i in hot
        rows.append((on_gpu, counts[on_gpu]))
        counts[on_gpu] += 1
    return rows


def plan(budget_gib, variant="base", slots=None):
    if not math.isfinite(budget_gib) or not 0 < budget_gib <= 1024:
        raise ValueError("请填写有效的显存预算，单位 GiB。")
    if variant not in SAVING:
        raise ValueError("未知权重布局。")
    dense = DENSE - SAVING[variant]
    budget = int(budget_gib * GIB)
    pool = BANK * EXPERT
    full = dense + SLOTS * EXPERT
    max_slots = SLOTS if budget >= full else (budget - dense - pool) // EXPERT
    if max_slots < 0:
        raise ValueError(f"预算至少需 {(dense + pool) / GIB:.3f} GiB 才能容纳当前权重和暂存池。")
    if slots is None:
        slots = max_slots
    if type(slots) is not int or not 0 <= slots <= SLOTS:
        raise ValueError("常驻专家数须为 0 到 10240 的整数。")
    # Keep one full staging bank whenever any layer might be mixed.
    if slots == SLOTS:
        pool = 0
    used = dense + slots * EXPERT + pool
    if used > budget:
        feasible = min(SLOTS - 1, (budget - dense - BANK * EXPERT) // EXPERT)
        raise ValueError(f"需要 {used / GIB:.3f} GiB，含暂存池最多放 {feasible} 个。")
    return Plan(budget, variant, dense, pool, slots, max_slots, slots * EXPERT, used)


def placement(slots, ranking=None):
    if type(slots) is not int or not 0 <= slots <= SLOTS:
        raise ValueError(slots)
    if ranking is None:
        ranking = range(SLOTS)
    if (
        len(ranking) != SLOTS
        or set(ranking) != set(range(SLOTS))
        or any(type(i) is not int for i in ranking)
    ):
        raise ValueError("Expert ranking must be a permutation of all 10240 layer/expert pairs")
    layers = [[] for _ in range(LAYERS)]
    for i in ranking[:slots]:
        layers[i // BANK].append(i % BANK)
    return [sorted(a) for a in layers]
