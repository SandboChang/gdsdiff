"""Hierarchy-first CPU evidence; independent GDSTK audit stays separate."""
from __future__ import annotations

from array import array
from collections import Counter, defaultdict, deque
from contextlib import ExitStack, closing
from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
from struct import error as StructError
from tempfile import TemporaryDirectory
from time import perf_counter

import gdstk
import numpy as np

from ._cpu_reference import _CpuReference
from ._recovery_worker import RecoveryResourceError
from ._streamed_gds import IDENTITY, IndexBudget, Source, StreamDeclined, _state
from ._temp_storage import TempStorageError, disk_temp_directory
from .config import CompareConfig, LayerSpec
from .exact_diff_markdown import (
    PolygonInventoryDelta, PolygonInventoryRecord, _canonical_inventory_points, _inventory_sort_key,
)
from .exact_oracle import ExactOracleResult
from .gds_metadata import decimal_from_number
from .geometry import polygon_bbox, polygon_twice_area
from .semantics import DifferenceDirection, PathPolicy
from .sparse_coverage import _MAX_RECOVERY_RECORDS, _SparseCoverageDeclined, _sparse_context_differences
from .spatial import bboxes_intersect


_MAX_RESIDUAL_VISITS = 2_000_000
_MAX_DELTA_RECORDS = 8192
_MAX_DELTA_VERTICES = 1_000_000
_MAX_CONTEXT_VERTICES = 1_000_000
_MAX_BOX_CHECKS = 1_000_000_000
_MAX_PROOF_DISK_BYTES = 1 << 30
_PROOF_PAGE_BYTES = 1 << 20
_CONTEXT_PAGE_ROWS = 16384


def _tag(layer):
    return (layer.layer << 16) | layer.datatype


def _spec(tag):
    return LayerSpec(tag >> 16, tag & 65535)


@dataclass(slots=True)
class _Plan:
    names: tuple[str | None, str | None]
    indices: tuple[array | None, array | None]
    branches: tuple
    residual: tuple[int, int]
    visits: int


def _same_cell_bytes(a, b, p, q):
    size = p.end - p.begin
    return size == q.end - q.begin and all(
        a.file.read(p.begin + start, min(size - start, _PROOF_PAGE_BYTES)) ==
        b.file.read(q.begin + start, min(size - start, _PROOF_PAGE_BYTES))
        for start in range(0, size, _PROOF_PAGE_BYTES)
    )


def _residual_indices(a, b, p, q, budget):
    missed, extra = array("I"), array("I")
    if _same_cell_bytes(a, b, p, q):
        return missed, extra

    def equal(x, y):
        return x["tag"] == y["tag"] and x["raw"] == y["raw"] and a.raw(x) == b.raw(y)

    x = y = 0
    left, right = p.records, q.records
    lookahead = 8
    while x < len(left) and y < len(right):
        at, bt = left[x], right[y]
        if equal(at, bt):
            x += 1
            y += 1
            continue
        # Realign small insertions/deletions. This only cancels byte-equal
        # paths at a proved equal placement, never decides that a miss changed.
        for skip in range(1, lookahead + 1):
            if y + skip < len(right) and equal(at, right[y + skip]):
                budget.add(4 * skip)
                extra.extend(range(y, y + skip))
                y += skip
                break
            if x + skip < len(left) and equal(left[x + skip], bt):
                budget.add(4 * skip)
                missed.extend(range(x, x + skip))
                x += skip
                break
        else:
            budget.add(8)
            missed.append(x)
            extra.append(y)
            x += 1
            y += 1
    budget.add(4 * (len(left) - x + len(right) - y))
    missed.extend(range(x, len(left)))
    extra.extend(range(y, len(right)))
    return missed, extra


def _pair_refs(left, right):
    # Match equal placements one to one. Names only determine which proof
    # to try first when multiple definitions occupy the same placement.
    names = defaultdict(deque)
    for i, ref in enumerate(right):
        names[ref.repetition, ref.name].append(i)
    open_left, used = [], set()
    for ref in left:
        matching = names.get((ref.repetition, ref.name))
        if matching:
            used.add(matching.popleft())
            yield ref.repetition, (ref.name, ref.name)
        else:
            open_left.append(ref)
    remaining = defaultdict(deque)
    for i, ref in enumerate(right):
        if i not in used:
            remaining[ref.repetition].append(ref.name)
    for ref in open_left:
        matching = remaining.get(ref.repetition)
        yield ref.repetition, (ref.name, matching.popleft() if matching else None)
    for placement, children in remaining.items():
        for name in children:
            yield placement, (None, name)


def _build_plan(sources, tops, budget):
    a, b = sources
    memo = {}

    def plan(names):
        if names in memo:
            return memo[names]
        budget.add(256)
        p, q = (src.cells[name] if name is not None else None for src, name in zip(sources, names))
        indices = _residual_indices(a, b, p, q, budget) if p is not None and q is not None else (None, None)
        counts = [0 if cell is None else len(cell.records if kept is None else kept)
                  for cell, kept in zip((p, q), indices)]
        visits = sum(counts)
        children = []
        for rep, pair in _pair_refs(p.refs if p is not None else (), q.refs if q is not None else ()):
            child = plan(pair)
            if not any(child.residual):
                continue
            budget.add(64)
            children.append((rep, child))
            copies = rep.columns * rep.rows
            columns, rows, _ = rep.shape
            visits += columns * rows * child.visits
            for i in range(2):
                counts[i] += copies * child.residual[i]
        result = memo[names] = _Plan(names, indices, tuple(children), tuple(counts), visits)
        return result

    result = plan(tops)
    return result, sum(a is not None and b is not None for a, b in memo)


def _residual_records(sources, plan, place=IDENTITY, repeats=1):
    for side, (source, name, indices) in enumerate(zip(sources, plan.names, plan.indices)):
        if name is not None:
            rows = source.cells[name].records
            for row in rows if indices is None else (rows[i] for i in indices):
                yield side, source, row, place, repeats
    for rep, child in plan.branches:
        columns, rows, multiplicity = rep.shape
        for i in range(columns):
            for j in range(rows):
                yield from _residual_records(sources, child, place.compose(rep.at(i, j)), repeats * multiplicity)


def _inventory(sources, plan):
    if not any(plan.residual):
        return PolygonInventoryDelta((), ()), 0
    if plan.visits > _MAX_RESIDUAL_VISITS:
        raise StreamDeclined("residual record proof exceeds the streaming work allowance")
    counts = [0, 0]
    visits = 0

    def proof_rows():
        nonlocal visits
        for side, source, row, pose, multiplicity in _residual_records(sources, plan):
            visits += 1
            if visits > _MAX_RESIDUAL_VISITS:
                raise StreamDeclined("residual record proof exceeds the streaming work allowance")
            counts[side] += multiplicity
            points = source.points(row, pose)
            x, y, u, v = map(int, row["box"])
            if not polygon_twice_area(points) or 2 * (u - x) * (v - y) * len(points) >= 1 << 52:
                raise StreamDeclined("numerically sensitive residual record needs the checked GDSTK reference")
            key = np.asarray(_canonical_inventory_points(points), dtype=">i8").tobytes()
            yield int(row["tag"]), key, multiplicity if side == 0 else 0, multiplicity if side == 1 else 0

    removed, added = [], []
    vertices = 0
    with TemporaryDirectory(prefix="gdsdiff-record-proof-", dir=disk_temp_directory()) as directory:
        with closing(sqlite3.connect(Path(directory) / "records.db")) as database:
            # A disk-backed exact multiset, not a hash-only match or a Python
            # dictionary proportional to the flat layout. Bound its page cache.
            database.execute("PRAGMA cache_size = -8192")
            database.execute("PRAGMA journal_mode = OFF")
            page_size = database.execute("PRAGMA page_size").fetchone()[0]
            database.execute(f"PRAGMA max_page_count = {_MAX_PROOF_DISK_BYTES // page_size}")
            database.execute("""CREATE TABLE records(tag INTEGER NOT NULL, key BLOB NOT NULL,
                             before INTEGER NOT NULL, after INTEGER NOT NULL, PRIMARY KEY(tag, key)) WITHOUT ROWID""")
            # SQLite consumes the iterator one row at a time. A fixed
            # polygon-count batch can contain millions of vertices.
            database.executemany("""INSERT INTO records VALUES (?, ?, ?, ?) ON CONFLICT(tag, key) DO UPDATE
                                 SET before = before + excluded.before, after = after + excluded.after""", proof_rows())
            if tuple(counts) != plan.residual or visits != plan.visits:
                raise ValueError("streamed inventory proof did not visit every residual occurrence")
            for tag, key, copies in database.execute("SELECT tag, key, after - before FROM records WHERE before != after"):
                if len(removed) + len(added) + abs(copies) > _MAX_DELTA_RECORDS:
                    raise StreamDeclined("changed record inventory exceeds the sparse CPU streaming allowance")
                vertices += abs(copies) * (len(key) // 16)
                if vertices > _MAX_DELTA_VERTICES:
                    raise StreamDeclined("changed vertex inventory exceeds the sparse CPU streaming allowance")
                points = tuple(map(tuple, np.frombuffer(key, dtype=">i8").reshape((-1, 2)).tolist()))
                layer = _spec(tag)
                direction = DifferenceDirection.ADDITION if copies > 0 else DifferenceDirection.REMOVAL
                record = PolygonInventoryRecord(layer.layer, layer.datatype, direction, points,
                                                polygon_bbox(points), polygon_twice_area(points))
                (added if copies > 0 else removed).extend((record,) * abs(copies))
    return PolygonInventoryDelta(tuple(sorted(removed, key=_inventory_sort_key)),
                                 tuple(sorted(added, key=_inventory_sort_key))), visits


class _ContextBudget:
    def __init__(self):
        self.records = self.vertices = self.box_checks = 0
        self.start_layer()

    def start_layer(self):
        self.layer_records = self.layer_vertices = 0

    def boxes(self, count):
        self.box_checks += count
        if self.box_checks > _MAX_BOX_CHECKS:
            raise StreamDeclined("closed contact search exceeds the CPU streaming work allowance")

    def paths(self, records, vertices):
        self.records += records
        self.vertices += vertices
        self.layer_records += records
        self.layer_vertices += vertices
        if self.layer_records > _MAX_RECOVERY_RECORDS or self.layer_vertices > _MAX_CONTEXT_VERTICES:
            raise StreamDeclined("retained context exceeds the bounded fill proof allowance")


def _intersecting(windows, box, budget):
    budget.boxes(len(windows))
    return tuple(w for w in windows if bboxes_intersect(w, box))


def _instances(rep, place, extent, windows, budget):
    columns, rows, multiplicity = rep.shape
    pending = [(0, columns - 1, 0, rows - 1, windows)]
    while pending:
        a, b, c, d, nearby = pending.pop()
        nearby = _intersecting(nearby, place.box(rep.box(extent, a, b, c, d)), budget)
        if not nearby:
            continue
        if a == b and c == d:
            yield place.compose(rep.at(a, c)), nearby, multiplicity
        elif b - a >= d - c:
            mid = (a + b) // 2
            pending.extend(((mid + 1, b, c, d, nearby), (a, mid, c, d, nearby)))
        else:
            mid = (c + d) // 2
            pending.extend(((a, b, mid + 1, d, nearby), (a, b, c, mid, nearby)))


def _context(source, top, tag, windows, budget):
    def visit(name, pose, nearby, repeats):
        cell = source.cells[name]
        inverse = pose.inverse()
        local = tuple(inverse.box(w) for w in nearby)
        for offset in range(0, len(cell.records), _CONTEXT_PAGE_ROWS):
            rows = cell.records[offset:offset + _CONTEXT_PAGE_ROWS]
            rows = rows[rows["tag"] == tag]
            if not len(rows):
                continue
            budget.boxes(len(rows) * len(local))
            x0, y0, x1, y1 = rows["box"].T
            keep = np.zeros(len(rows), dtype=bool)
            for a, b, c, d in local:
                keep |= (x0 <= c) & (x1 >= a) & (y0 <= d) & (y1 >= b)
            for row in rows[keep]:
                budget.paths(repeats, repeats * int(row["count"]))
                points = source.points(row, pose)
                if not polygon_twice_area(points):
                    raise StreamDeclined("degenerate contact record needs the checked GDSTK reference")
                for _ in range(repeats):
                    yield points
        for ref in cell.refs:
            extent = source.cells[ref.name].extents.get(tag)
            if extent is not None:
                for next_pose, current, multiplicity in _instances(ref.repetition, pose, extent.box, nearby, budget):
                    yield from visit(ref.name, next_pose, current, repeats * multiplicity)

    root = source.cells[top].extents.get(tag)
    if root is not None:
        nearby = _intersecting(windows, root.box, budget)
        if nearby:
            yield from visit(top, IDENTITY, nearby, 1)


def _select_tops(config, sources):
    requested = config.old_top or config.top, config.new_top or config.top
    if requested == (None, None):
        common = set(sources[0].top_names) & set(sources[1].top_names)
        if len(common) == 1:
            requested = (next(iter(common)),) * 2
    selected = []
    for source, name in zip(sources, requested):
        if name is None and len(source.top_names) == 1:
            name = source.top_names[0]
        if name not in source.cells:
            raise StreamDeclined("top selection needs the general GDSTK reference")
        selected.append(name)
    if config.require_top_name_match and selected[0] != selected[1]:
        raise ValueError("selected top names differ")
    return tuple(selected)


def _contexts(sources, tops, tags, inventory, budget):
    expected = defaultdict(lambda: (Counter(), Counter()))
    windows = defaultdict(set)
    for side, records in enumerate((inventory.removed, inventory.added)):
        for record in records:
            tag = _tag(record)
            windows[tag].add(record.bbox)
            expected[tag][side][record.points] += 1
    for tag in tags:
        if tag not in windows:
            yield _spec(tag), (), ()
            continue
        budget.start_layer()
        closed = tuple(sorted(windows[tag]))
        a, b = (tuple(_context(src, top, tag, closed, budget)) for src, top in zip(sources, tops))
        a_keys, b_keys = (Counter(map(_canonical_inventory_points, points)) for points in (a, b))
        if (a_keys - b_keys, b_keys - a_keys) != expected[tag]:
            raise ValueError("closed contact inventory disagrees with the complete CPU proof")
        yield _spec(tag), a, b


def _run_cpu_hierarchy(config: CompareConfig, stack: ExitStack) -> _CpuReference:
    started = perf_counter()
    if config.path_policy == PathPolicy.REPORT_ONLY:
        raise StreamDeclined("report-only path policy needs the general GDSTK reference")
    if config.layers != "all" and any(max(layer.layer, layer.datatype) > 65535 for layer in config.layers):
        raise StreamDeclined("layer selection outside the integer GDS range")
    selected = None if config.layers == "all" else {_tag(layer) for layer in config.layers}
    paths = config.old_path, config.new_path
    # Stamp the opened input before reading its units by path. A replacement
    # or edit during any reread will invalidate the comparison at the end.
    streams = tuple(stack.enter_context(path.open("rb", buffering=0)) for path in paths)
    stamps = tuple(_state(os.fstat(stream.fileno())) for stream in streams)
    units = tuple(tuple(map(decimal_from_number, gdstk.gds_units(path))) for path in paths)
    old_grid, new_grid = units[0][1], units[1][1]
    requested = config.dbu or config.precision
    if (old_grid != new_grid or (requested is not None and old_grid != requested) or
            any(not value.is_finite() or value <= 0 for unit in units for value in unit)):
        raise StreamDeclined("native stream needs matching source and comparison DBUs")
    budget = IndexBudget()
    sources = tuple(Source(stream, path, selected, budget) for stream, path in zip(streams, paths))
    if any(src.file.stamp != stamp for src, stamp in zip(sources, stamps)):
        raise ValueError("GDS input changed during the streamed CPU comparison")
    tops = _select_tops(config, sources)
    extents = tuple(src.summarize(top) for src, top in zip(sources, tops))
    tags = sorted(extents[0].keys() | extents[1].keys() if selected is None else selected)
    counts = {_spec(tag): tuple(side[tag].records if tag in side else 0 for side in extents) for tag in tags}
    extract_s = perf_counter() - started
    compare = perf_counter()
    try:
        plan, paired_cells = _build_plan(sources, tops, budget)
        inventory, visits = _inventory(sources, plan)
        context_budget = _ContextBudget()
        diffs, partitions, reflected = _sparse_context_differences(
            _contexts(sources, tops, tags, inventory, context_budget), "require")
    except (StreamDeclined, _SparseCoverageDeclined) as exc:
        # GDSTK needs both packed inputs for its layer fallback. The stream
        # already counted them symbolically; don't load either just to refuse.
        allowance = min(1 << 30, config.memory_budget_bytes or (1 << 30))
        for tag in tags:
            needed = sum(16 * e.vertices + 56 * e.records for side in extents if (e := side.get(tag)) is not None)
            if needed > allowance:
                raise RecoveryResourceError(
                    f"CPU hierarchy proof declined ({exc}); packed layer {tag >> 16}:{tag & 65535} needs "
                    f"at least {needed:,} bytes, exceeding its {allowance:,}-byte allowance; no layer was flattened"
                ) from None
        raise
    for src in sources:
        src.file.unchanged()

    def metadata(src, path, top, unit, extents):
        polygons = sum(v.records for v in extents.values())
        return {"path": str(path), "selected_top": top, "input_mode": "cpu-hierarchy-stream",
                "unit_m": str(unit[0]), "precision_m": str(unit[1]), "cell_count": len(src.cells),
                "top_names": list(src.top_names), "polygon_count": polygons, "raw_polygon_count": polygons,
                "vertex_count": sum(v.vertices for v in extents.values()), "max_snap_error_dbu": "0",
                "layers": [_spec(tag).to_json() for tag in tags if tag in extents or selected is not None]}

    stats = {"paired_cells": paired_cells, "skipped_records": sum(sum(pair) for pair in counts.values()) - sum(plan.residual),
             "residual_records": sum(plan.residual), "residual_visits": visits, "changed_records": inventory.changed_count,
             "context_records": context_budget.records, "context_vertices": context_budget.vertices,
             "index_accounted_bytes": budget.used, "partitioned_directions": partitions, "reflected_components": reflected}
    inputs = tuple(metadata(*args) for args in zip(sources, paths, tops, units, extents))
    return _CpuReference(ExactOracleResult(diffs), inventory, inputs, counts, extract_s, perf_counter() - compare, stats)


def _try_cpu_hierarchy(config: CompareConfig):
    with ExitStack() as stack:
        try:
            return _run_cpu_hierarchy(config, stack), None
        except (StreamDeclined, _SparseCoverageDeclined, sqlite3.Error, StructError, TempStorageError) as exc:
            return None, str(exc) or type(exc).__name__
