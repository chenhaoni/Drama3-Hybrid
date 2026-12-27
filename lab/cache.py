"""Grouped cache replay. All requests in a frame observe the same pre-frame cache.
Only demanded entries may be installed. Transfers can bypass the cache, via staging.
"""

import itertools


def belady(groups, capacity):
    """Minimum misses with identical objects, free eviction and bypass, empty start."""
    if capacity < 0:
        raise ValueError(capacity)
    if capacity == 0:
        return sum(map(len, groups))
    after = [{} for _ in groups]
    future = {}
    never = len(groups)
    for t in range(never - 1, -1, -1):
        for x in groups[t]:
            after[t][x] = future.get(x, never)
            future[x] = t
    cache = {}
    misses = 0
    for requests, nxt in zip(groups, after):
        misses += sum(x not in cache for x in requests)
        cache.update(nxt)
        # Equal next-use times are interchangeable. Never-used entries can be dropped.
        if len(cache) > capacity:
            keep = sorted(cache, key=cache.get)[:capacity]
            cache = {x: cache[x] for x in keep if cache[x] < never}
    return misses


def lru(groups, capacity, pins=()):
    """Static slots are filled on first access. Remaining slots use recency, ID tie-break."""
    pins = frozenset(pins)
    if not 0 <= len(pins) <= capacity:
        raise ValueError(capacity)
    fixed = set()
    recent = {}
    misses = 0
    for group in groups:
        misses += sum(x not in fixed and x not in recent for x in group)
        # Insertion order controls only which tied members survive a later eviction.
        for x in sorted(group):
            if x in pins:
                fixed.add(x)
            else:
                recent.pop(x, None)
                recent[x] = None
        while len(recent) > capacity - len(pins):
            del recent[next(iter(recent))]
    return misses


def fixed_misses(groups, pins):
    seen = set()
    misses = 0
    for g in groups:
        misses += sum(x not in seen for x in g)
        seen.update(x for x in g if x in pins)
    return misses


def brute(groups, capacity):
    """Small-state correctness oracle for the grouped, bypass-allowed contract."""
    states = {frozenset(): 0}
    for group in groups:
        new = {}
        group = frozenset(group)
        for old, cost in states.items():
            items = old | group
            cost += len(group - old)
            for members in itertools.combinations(items, min(len(items), capacity)):
                target = frozenset(members)
                new[target] = min(cost, new.get(target, cost))
        states = new
    return min(states.values())
