"""Open routes over workpieces. Each block can be traversed in either direction."""
from math import dist

import numpy as np

HELD_KARP = "Held–Karp"
NEAREST = "Nearest Neighbor"
DETECTION = "Thứ tự nhận dạng"
EXACT_LIMIT = 18
HOME = (0., 0.)


def _nearest(endpoints):
    remaining = set(range(len(endpoints)))
    current = HOME
    route = []
    while remaining:
        _, i, direction = min((dist(current, endpoints[i][d]), i, d)
                              for i in remaining for d in (0, 1))
        remaining.remove(i)
        route.append((i, direction))
        current = endpoints[i][1 - direction]
    return route


def _held_karp(endpoints, start):
    """State (visited mask, last block, direction), with no return to home.

    Reversing a complete block preserves all internal travel distances.
    Only costs between blocks and the initial move affect the optimum.
    """
    n = len(endpoints)
    entries = np.asarray(endpoints, dtype=float).reshape(-1, 2)
    exits = entries[np.arange(2 * n) ^ 1]
    links = np.linalg.norm(exits[:, None] - entries, axis=2)
    cost = np.full((1 << n, 2 * n), np.inf)
    bits = 1 << np.arange(n)
    for i, bit in enumerate(bits):
        cost[bit, 2*i:2*i+2] = np.linalg.norm(entries[2*i:2*i+2] - start, axis=1)

    # Batch all predecessor sets of equal size to avoid a Python loop per state.
    masks = np.arange(1, 1 << n)
    sizes = np.fromiter((i.bit_count() for i in range(1, 1 << n)), dtype=np.uint8)
    for size in range(1, n):
        group = masks[sizes == size]
        for i, bit in enumerate(bits):
            prev = group[(group & bit) == 0]
            rows = cost[prev]
            for last in (2*i, 2*i+1):
                cost[prev | bit, last] = (rows + links[:, last]).min(axis=1)

    mask = (1 << n) - 1
    last = int(cost[mask].argmin())
    route = []
    while mask:
        route.append(divmod(last, 2))
        mask ^= 1 << (last // 2)
        if mask:
            last = int((cost[mask] + links[:, last]).argmin())
    return route[::-1]


def routes(endpoints):
    """Return (block index, direction) lists in comparison order."""
    initial = [(i, 0) for i in range(len(endpoints))]
    nearest = _nearest(endpoints)
    if not initial:
        return {HELD_KARP: [], NEAREST: [], DETECTION: []}
    if len(initial) <= EXACT_LIMIT:
        best = _held_karp(endpoints, HOME)
        label = HELD_KARP
    else:
        # Bound desktop memory. Keep a complete route even on large plates.
        label = HELD_KARP + " (theo nhóm, xấp xỉ)"
        best = []
        current = HOME
        for offset in range(0, len(nearest), 14):
            ids = [i for i, _ in nearest[offset:offset+14]]
            block = _held_karp([endpoints[i] for i in ids], current)
            best.extend((ids[i], d) for i, d in block)
            i, d = best[-1]
            current = endpoints[i][1-d]

        def length(route):
            exits = [HOME] + [endpoints[i][1-d] for i, d in route]
            return sum(dist(point, endpoints[i][d]) for point, (i, d) in zip(exits, route))

        best = min((best, nearest, initial), key=length)
    return {label: best, NEAREST: nearest, DETECTION: initial}
