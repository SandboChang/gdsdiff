from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise


def _winding_events(paths, side, events):
    for ordinal, path in enumerate(paths):
        key = side, ordinal
        for (x0, y0), (x1, y1) in pairwise(path + path[:1]):
            if x0 == x1:
                continue
            if y0 != y1:
                return False
            lo, hi = sorted((x0, x1))
            orientation = 1 if x0 < x1 else -1
            events[lo].append((key, y0, orientation))
            events[hi].append((key, y0, -orientation))
    return True


def _union_events(paths):
    union = Counter()
    for path in paths:
        winding = 0
        for y, change in sorted(path.items()):
            after = winding + change
            if bool(winding) != bool(after):
                union[y] += 1 if after else -1
            winding = after
        if winding:
            raise ValueError("unclosed winding in an orthogonal coverage contour")
    return union


def same_orthogonal_filled_coverage(before, after) -> bool:
    """Independently prove equal filled sets from integer orthogonal paths.

    On each open x slab, horizontal crossings give exact nonzero-winding
    intervals for each polygon. Compare their unions, not the number of paths,
    bridge vertices, or total area. Nonorthogonal paths need a different proof.
    """
    events = defaultdict(list)
    if not _winding_events(before, 0, events) or not _winding_events(after, 1, events):
        return False
    active = defaultdict(Counter), defaultdict(Counter)
    for x in sorted(events):
        for (side, ordinal), y, change in events[x]:
            path = active[side][ordinal]
            path[y] += change
            if not path[y]:
                del path[y]
                if not path:
                    del active[side][ordinal]
        a, b = (_union_events(side.values()) for side in active)
        count_a = count_b = 0
        for y in sorted(a.keys() | b.keys()):
            count_a += a[y]
            count_b += b[y]
            if bool(count_a) != bool(count_b):
                return False
    return True
