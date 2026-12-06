from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise


def _winding_events(paths, side, events, *, grouped=False):
    for ordinal, path in enumerate(paths):
        key = side, 0 if grouped else ordinal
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


def _same_slabs(windings, difference):
    boundaries = tuple(_union_events(side.values()) for side in windings)
    counts = [0] * len(boundaries)
    for y in sorted(set().union(*boundaries)):
        for i, events in enumerate(boundaries):
            counts[i] += events[y]
        subject, other = counts[:2]
        expected = bool(subject) and not other if difference else bool(subject)
        actual = bool(counts[-1])
        if expected != actual or (difference and counts[-1] > 1):
            return False
    return True


def same_orthogonal_filled_coverage(before, after) -> bool:
    """Independently prove equal filled sets from integer orthogonal paths.

    On each open x slab, horizontal crossings give exact nonzero-winding
    intervals for each polygon. Compare their unions, not the number of paths,
    bridge vertices, or total area. Nonorthogonal paths need a different proof.
    """
    return _same_orthogonal_fill((before, after))


def _same_orthogonal_fill(paths, *, difference=False):
    events = defaultdict(list)
    if not all(_winding_events(side, i, events, grouped=difference and i < 2) for i, side in enumerate(paths)):
        return False
    active = tuple(defaultdict(Counter) for _ in paths)
    for x in sorted(events):
        for (side, ordinal), y, change in events[x]:
            path = active[side][ordinal]
            path[y] += change
            if not path[y]:
                del path[y]
                if not path:
                    del active[side][ordinal]
        if not _same_slabs(active, difference):
            return False
    return True


def same_filled_coverage(before, after) -> bool:
    """Compare winding unions without rounding any nonorthogonal crossing."""
    return _same_fill((tuple(before), tuple(after)))


def _proves_directional_fill(subject, clip, output) -> bool:
    """Certify an unrounded nonzero-winding difference on complete source paths."""
    def oriented(paths):
        for path in paths:
            signed = sum(x * v - u * y for (x, y), (u, v) in pairwise(path + path[:1]))
            yield path if signed >= 0 else path[::-1]

    return _same_fill((tuple(oriented(subject)), tuple(oriented(clip)), tuple(output)), difference=True)


def _same_fill(paths, *, difference=False):
    if all(a[0] == b[0] or a[1] == b[1] for side in paths for path in side
           for a, b in pairwise(path + path[:1])):
        return _same_orthogonal_fill(paths, difference=difference)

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
                edge = (side, 0 if difference and side < 2 else ordinal, sense, slope, y0 - slope * x0)
                i = len(edges)
                edges.append((edge, x1, min(y0, y1), max(y0, y1)))
                events[x0].append((i, True))
                events[x1].append((i, False))

    # Along an open x slab the vertical order is fixed until two active
    # segments cross. Parallel/coincident edges are combined as winding events.
    active = set()
    work = 0
    limit = 500_000 if difference else None
    for x in sorted(events):
        changes = events[x]
        active.difference_update(i for i, entering in changes if not entering)
        for i, entering in changes:
            if not entering:
                continue
            work += len(active)
            if limit is not None and work > limit:
                return False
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
        work += len(active)
        if limit is not None and work > limit:
            return False
        x = (Fraction(lo) + hi) / 2
        winding = tuple(defaultdict(Counter) for _ in paths)
        for i in active:
            side, ordinal, sense, slope, intercept = edges[i][0]
            winding[side][ordinal][slope * x + intercept] += sense
        if not _same_slabs(winding, difference):
            return False
    return True
