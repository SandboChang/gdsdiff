"""Independent small-scene certificate for rational coverage kernels."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from itertools import pairwise

SMALL_AUDIT_SOURCE_VERTICES = 1200


def certify_small_partition(source, coverage, *, max_segments=2048):
    """Return the exact areas of the four classes or raise on a mismatch.

    Source rows carry their input channel mask and output rows carry their
    class (2-5). Each output ring contributes signed winding. This oracle
    intersects supporting lines in open x slabs; it does not reuse the
    production segment-split parameters, winding predicates or ring walk.
    """
    edges = []
    levels = set()
    source_channels = []

    def add_ring(path, ordinal):
        points = tuple((Fraction(x), Fraction(y)) for x, y in path)
        for (x0, y0), (x1, y1) in pairwise(points + points[:1]):
            levels.add(x0)
            if x0 == x1:
                continue
            if len(edges) == max_segments:
                raise ValueError("rational small-scene audit segment limit exceeded")
            slope = (y1-y0)/(x1-x0)
            edges.append((min(x0, x1), max(x0, x1), slope, y0-slope*x0, ordinal, 1 if x0 < x1 else -1))

    for channel, path in source:
        add_ring(path, len(source_channels))
        source_channels.append(channel)
    for tag, path in coverage:
        if tag not in (2, 3, 4, 5):
            raise ValueError("invalid rational coverage label")
        add_ring(path, -tag)

    for i, (lo, hi, slope, intercept, _, _) in enumerate(edges):
        for j in range(i):
            low, high, other_slope, other_intercept, _, _ = edges[j]
            start, stop = max(lo, low), min(hi, high)
            if start < stop and slope != other_slope:
                cross = (other_intercept-intercept)/(slope-other_slope)
                if start < cross < stop:
                    levels.add(cross)

    totals = dict.fromkeys((2, 3, 4, 5), Fraction(0))
    for lo, hi in pairwise(sorted(levels)):
        x = (lo+hi)/2
        changes = defaultdict(list)
        for first, last, slope, intercept, key, sign in edges:
            if first < x < last:
                changes[slope*x+intercept].append((key, sign))
        depths = defaultdict(int)
        occupied = [0, 0, 0, 0]
        heights = sorted(changes)
        for index, y in enumerate(heights):
            for key, change in changes[y]:
                before = depths[key]
                after = before+change
                depths[key] = after
                if key >= 0 and bool(before) != bool(after):
                    mask = source_channels[key]
                    for bit in range(4):
                        if mask & (1 << bit):
                            occupied[bit] += 1 if after else -1
            a, b, allow_a, allow_b = occupied
            tag = (4 if allow_a else 2) if a and not b else (5 if allow_b else 3) if b and not a else 0
            for kind in totals:
                if depths[-kind] != (tag == kind):
                    raise ValueError(f"rational partition mismatch in slab ({lo}, {hi}), above y={y}, class {kind}")
            if tag:
                if index+1 == len(heights):
                    raise ValueError("unclosed source winding in rational audit")
                totals[tag] += (hi-lo)*(heights[index+1]-y)
    return totals
