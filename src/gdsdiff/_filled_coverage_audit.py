from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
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
            raise ValueError("unclosed winding in a coverage contour")
    return union


def _same_union(a, b):
    count_a = count_b = 0
    for y in sorted(a.keys() | b.keys()):
        count_a += a[y]
        count_b += b[y]
        if bool(count_a) != bool(count_b):
            return False
    return True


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
        if not _same_union(*(_union_events(side.values()) for side in active)):
            return False
    return True


def same_filled_coverage(before, after) -> bool:
    """Compare winding unions without rounding any nonorthogonal crossing."""
    paths = tuple(before), tuple(after)
    if all(a[0] == b[0] or a[1] == b[1] for side in paths for path in side
           for a, b in pairwise(path + path[:1])):
        return same_orthogonal_filled_coverage(*paths)

    events = defaultdict(list)
    edges = []
    for side, collection in enumerate(paths):
        for ordinal, path in enumerate(collection):
            for (x0, y0), (x1, y1) in pairwise(path + path[:1]):
                events[x0]
                if x0 == x1:
                    continue
                sense = 1 if x0 < x1 else -1
                if sense < 0:
                    x0, y0, x1, y1 = x1, y1, x0, y0
                slope = Fraction(y1 - y0, x1 - x0)
                edge = (side, ordinal, sense, slope, y0 - slope * x0)
                i = len(edges)
                edges.append((edge, x1, min(y0, y1), max(y0, y1)))
                events[x0].append((i, True))
                events[x1].append((i, False))

    # Along an open x slab the vertical order is fixed until two active
    # segments cross. Parallel/coincident edges are combined as winding events.
    active = set()
    for x in sorted(events):
        changes = events[x]
        active.difference_update(i for i, entering in changes if not entering)
        for i, entering in changes:
            if not entering:
                continue
            (_, _, _, slope, intercept), end, lo, hi = edges[i]
            for j in active:
                (_, _, _, other_slope, other_intercept), stop, bottom, top = edges[j]
                if hi < bottom or top < lo or slope == other_slope:
                    continue
                cross = (other_intercept - intercept) / (slope - other_slope)
                if x < cross < min(end, stop):
                    events[cross]
            active.add(i)

    active.clear()
    for lo, hi in pairwise(sorted(events)):
        for i, entering in events[lo]:
            (active.add if entering else active.remove)(i)
        if not active:
            continue
        x = (Fraction(lo) + hi) / 2
        winding = defaultdict(Counter), defaultdict(Counter)
        for i in active:
            side, ordinal, sense, slope, intercept = edges[i][0]
            winding[side][ordinal][slope * x + intercept] += sense
        if not _same_union(*(_union_events(side.values()) for side in winding)):
            return False
    return True
