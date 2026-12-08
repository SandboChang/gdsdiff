"""Independent, layer-at-a-time GDSTK reference for large comparisons."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from time import perf_counter

import gdstk
import numpy as np

from ._recovery_worker import RecoveryResourceError
from .config import CompareConfig, LayerSpec
from .exact_diff_markdown import PolygonInventoryDelta, _inventory_sort_key, build_polygon_inventory_delta
from .exact_oracle import ExactOracleResult, LayerExactDiff, _fragment_sort_key, _run_checked_layer_sweeps
from .extract import _pack_gdstk_polygons, _placed_polygons
from .gds_metadata import _metadata_from_library
from .geometry import PolygonBuffer
from .grid import resolve_comparison_grid
from .inventory import select_top_cell
from .semantics import PathPolicy
from .sparse_coverage import _SparseCoverageDeclined, _record_lengths, _run_verified_sparse_exact_oracle, _vertex_batch

_LARGE_REFERENCE_INPUT_BYTES = 32 << 20
_PROOF_MIN_VERTICES = 1 << 20
_UNSPLIT_WORK_BYTES = 1 << 30
_PARTITION_TRY_RECORDS = 20000


@dataclass(frozen=True)
class _CpuReference:
    exact_result: ExactOracleResult
    inventory: PolygonInventoryDelta | None
    inputs: tuple[dict, dict]
    counts: dict[LayerSpec, tuple[int, int]]
    extract_s: float
    exact_s: float
    scope: dict


def _large_reference_inputs(config: CompareConfig, *, conservative: bool = False) -> bool:
    paths = (config.old_path, config.new_path)
    sizes = tuple(path.stat().st_size for path in paths)
    if sum(sizes) >= _LARGE_REFERENCE_INPUT_BYTES:
        return True
    for path, size in zip(paths, sizes):
        if not gdstk.gds_info(path)["num_references"]:
            continue
        # A small array-reference file can expand to a wafer. This is a
        # routing estimate only; the proof still reads every selected record.
        library = gdstk.read_gds(path, filter=())
        # The production stream can conservatively assume the referenced
        # geometry is concentrated in one large cell, not the average cell.
        bytes_per_placement = size if conservative else size // len(library.cells)
        cap = max(1, _LARGE_REFERENCE_INPUT_BYTES // max(1, bytes_per_placement))
        costs = {}

        def placements(cell):
            if cell.name not in costs:
                costs[cell.name] = cap  # A cycle must not recurse in admission.
                count = 1
                for ref in cell.references:
                    if not isinstance(ref.cell, gdstk.Cell):
                        continue
                    repetition = ref.repetition
                    count += max(1, repetition.size if repetition is not None else 0) * placements(ref.cell)
                    if count >= cap:
                        break
                costs[cell.name] = count
            return costs[cell.name]

        if any(placements(cell) >= cap for cell in library.cells):
            return True
    return False


def _reject_reachable_paths(path, name):
    top = select_top_cell(gdstk.read_gds(path), top_name=name)
    visited = set()
    pending = [top]
    while pending:
        cell = pending.pop()
        if cell.name in visited:
            continue
        visited.add(cell.name)
        if cell.paths:
            raise ValueError("selected geometry contains paths and path_policy='reject'")
        pending.extend(ref.cell for ref in cell.references if isinstance(ref.cell, gdstk.Cell))


def _layer_size(top):
    """Count the expansion symbolically, without asking GDSTK for placed polygons."""
    memo, active = {}, set()

    def count(cell):
        if cell.name in active:
            raise ValueError("GDS hierarchy contains a reference cycle")
        if cell.name in memo:
            return memo[cell.name]
        active.add(cell.name)
        records = vertices = 0
        for polygon in cell.polygons:
            records += 1
            vertices += polygon.size
        for path in cell.paths:
            for polygon in path.to_polygons():
                records += 1
                vertices += polygon.size
        for ref in cell.references:
            if isinstance(ref.cell, gdstk.Cell):
                n, v = count(ref.cell)
                copies = max(1, ref.repetition.size)
                records += n * copies
                vertices += v * copies
        active.remove(cell.name)
        memo[cell.name] = records, vertices
        return memo[cell.name]

    return count(top)


def _read_layer(metadata, name, layer, grid, present, allowance=1 << 30):
    if present:
        tag = (layer.layer, layer.datatype)
        library = gdstk.read_gds(metadata.path, filter={tag})
        top = library[name]
        n, vertices = _layer_size(top)
        if 2 * (64 * n + 16 * vertices) > allowance:
            raise RecoveryResourceError(
                f"layer {layer.layer}:{layer.datatype} expanded packing exceeds the CPU host allowance "
                f"({n:,} records, {vertices:,} vertices); no layer was flattened"
            )
        if 384 * n + 192 * vertices > min(32 << 20, allowance):
            def placed():
                for polygon, transforms in _placed_polygons(top, layer):
                    if transforms:
                        polygon = polygon.copy()
                        for transform in transforms:
                            polygon.transform(*transform)
                    yield polygon
            return _pack_gdstk_polygons(placed(), {layer}, grid, metadata.unit_m)
        polygons = top.get_polygons(apply_repetitions=True, include_paths=True, layer=tag[0], datatype=tag[1])
        del library
    else:
        polygons = []
    return _pack_gdstk_polygons(polygons, {layer}, grid, metadata.unit_m)


def _same_ordered_records(a, b) -> bool:
    return (np.array_equal(a.polygon_offsets, b.polygon_offsets) and
            all(np.array_equal(a.vertices_xy[i:i + _PROOF_MIN_VERTICES], b.vertices_xy[i:i + _PROOF_MIN_VERTICES])
                for i in range(0, a.vertex_count, _PROOF_MIN_VERTICES)))


def _compare_layer(layer, a, b, *, full_oracle, include_inventory):
    if _same_ordered_records(a, b):
        return LayerExactDiff(layer), None, "identical_record_layers"

    vertices = a.vertex_count + b.vertex_count
    records = a.polygon_count + b.polygon_count
    reason = "no sparse proof"
    if vertices >= _PROOF_MIN_VERTICES:
        try:
            proof = _run_verified_sparse_exact_oracle(a, b, fill_proof="require")
        except _SparseCoverageDeclined as exc:
            reason = str(exc)
        else:
            return proof.exact_result.layers[0], proof.inventory, "winding_certified_layers"

    # Input-proportional bytes aren't a bound on Clipper intersections; the
    # recovery worker also has an OS-enforced cap. Don't start a sweep whose
    # edge storage alone is too large, even when its result would be small.
    if not _admits_unsplit(records, vertices):
        try:
            diff, inventory = _compare_separated_layer(layer, a, b, full_oracle, include_inventory)
        except _SparseCoverageDeclined as exc:
            raise RecoveryResourceError(
                f"layer {layer.layer}:{layer.datatype} requires an oversized unsplit GDSTK sweep "
                f"({records:,} records, {vertices:,} vertices); {reason}; {exc}"
            ) from None
        return diff, inventory, "partition_exact_layers"
    result = full_oracle(a, b)
    identity = build_polygon_inventory_delta(a, b) if include_inventory else None
    return result.layers[0], identity, "unsplit_layers"


def _admits_unsplit(records, vertices):
    return vertices * 256 + records * 192 <= _UNSPLIT_WORK_BYTES


def _separating_split(a, ia, b, ib):
    """Find a reasonably balanced strict gap between complete source bboxes."""
    pairs = (a, ia), (b, ib)
    n = len(ia)
    best, imbalance = None, len(ia) + len(ib)
    for axis in (1, 0):
        low, high = (np.concatenate(tuple(buf.bboxes[ids, col] for buf, ids in pairs)) for col in (axis, axis + 2))
        order = np.argsort(low, kind="stable")
        gaps = np.flatnonzero(low[order[1:]] > np.maximum.accumulate(high[order])[:-1]) + 1
        if len(gaps):
            at = int(gaps[np.argmin(np.abs(2 * gaps - len(order)))])
            if abs(2 * at - len(order)) < imbalance:
                best, imbalance = order, abs(2 * at - len(order))
                split = at
    if best is None:
        return None

    def source_order(ids):
        return ia[np.sort(ids[ids < n])], ib[np.sort(ids[ids >= n] - n)]

    return source_order(best[:split]), source_order(best[split:])


def _subbuffer(buffer, indices, lengths):
    ends = np.cumsum(lengths, dtype=np.intp)
    vertices = (_vertex_batch(buffer, indices, lengths, ends - lengths, int(ends[-1])) if len(ends)
                else buffer.vertices_xy[:0])
    return PolygonBuffer(vertices, np.r_[0, ends].astype(np.uint64), buffer.layer_ids[indices],
                         buffer.bboxes[indices], buffer.flags[indices], buffer.source_ids[indices], buffer.layer_table)


def _axis_aligned_records(buffer):
    if buffer.flags.any():
        return False
    points, ends = buffer.vertices_xy, buffer.polygon_offsets[1:].astype(np.intp)
    if not len(ends):
        return True
    diagonal = np.all(points[:-1] != points[1:], axis=1)
    diagonal[ends[:-1] - 1] = False
    return not (diagonal.any() or np.all(points[ends - 1] != points[buffer.polygon_offsets[:-1]], axis=1).any())


def _small_integer_frame(a, b):
    bounds = tuple(buf.bboxes for buf in (a, b) if buf.polygon_count)
    for axis in (0, 1):
        lo = min(int(boxes[:, axis].min()) for boxes in bounds)
        hi = max(int(boxes[:, axis + 2].max()) for boxes in bounds)
        if hi - lo > 1 << 52:
            return False
    return True


def _compare_separated_layer(layer, a, b, full_oracle, include_inventory):
    first = _separating_split(a, np.arange(a.polygon_count), b, np.arange(b.polygon_count))
    if first is None:
        raise _SparseCoverageDeclined("no strict source gap separates the layer")
    pending = list(first)
    old, new, removed, added = [], [], [], []
    while pending:
        ia, ib = pending.pop()
        a_len, b_len = _record_lengths(a, ia), _record_lengths(b, ib)
        count, vertices = len(ia) + len(ib), int(a_len.sum() + b_len.sum())
        reason = "edge storage exceeds admission"
        checked_split = count > _PARTITION_TRY_RECORDS
        if checked_split:
            split = _separating_split(a, ia, b, ib)
            if split is not None:
                pending.extend(split)
                continue
        if _admits_unsplit(count, vertices):
            p, q = _subbuffer(a, ia, a_len), _subbuffer(b, ib, b_len)
            try:
                if _same_ordered_records(p, q):
                    continue
                if _axis_aligned_records(p) and _axis_aligned_records(q) and _small_integer_frame(p, q):
                    diff = full_oracle(p, q).layers[0]
                    inventory = build_polygon_inventory_delta(p, q) if include_inventory else None
                else:
                    proof = _run_verified_sparse_exact_oracle(p, q, fill_proof="require")
                    diff, inventory = proof.exact_result.layers[0], proof.inventory
            except _SparseCoverageDeclined as exc:
                reason = str(exc)
            else:
                old.extend(diff.old_minus_new)
                new.extend(diff.new_minus_old)
                if include_inventory and inventory is not None:
                    removed.extend(inventory.removed)
                    added.extend(inventory.added)
                continue
            finally:
                del p, q
        split = None if checked_split else _separating_split(a, ia, b, ib)
        if split is None:
            raise _SparseCoverageDeclined(
                f"a region with {count:,} records and {vertices:,} vertices has no bounded integer coverage proof: {reason}"
            )
        pending.extend(split)

    def ordered(fragments):
        return tuple(sorted(fragments, key=_fragment_sort_key))

    diff = LayerExactDiff(layer, ordered(old), ordered(new), ordered(old + new))
    inventory = PolygonInventoryDelta(tuple(sorted(removed, key=_inventory_sort_key)),
                                      tuple(sorted(added, key=_inventory_sort_key))) if include_inventory else None
    return diff, inventory


def _source_state(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _run_file_cpu_reference(
    config: CompareConfig, *, full_oracle=_run_checked_layer_sweeps, include_inventory: bool = True,
    _layer_visitor=None,
) -> _CpuReference:
    if config.path_policy == PathPolicy.REPORT_ONLY:
        raise ValueError("report-only path policy cannot produce a passing extraction")
    started = perf_counter()
    paths = config.old_path, config.new_path
    initial_state = tuple(map(_source_state, paths))
    # Resolve selection before reading any geometry so absent layers cannot
    # change which top is selected.
    skeleton = tuple(gdstk.read_gds(path, filter=()) for path in paths)
    meta = tuple(_metadata_from_library(path, lib) for path, lib in zip(paths, skeleton))
    info = tuple(gdstk.gds_info(item.path) for item in meta)
    old_top, new_top = config.old_top or config.top, config.new_top or config.top
    if old_top is None and new_top is None:
        common = set(meta[0].top_names) & set(meta[1].top_names)
        if len(common) == 1:
            old_top = new_top = next(iter(common))
    tops = tuple(select_top_cell(lib, top_name=name).name for lib, name in zip(skeleton, (old_top, new_top)))
    del skeleton
    if config.require_top_name_match and tops[0] != tops[1]:
        raise ValueError("selected top names differ")
    if config.path_policy == PathPolicy.REJECT:
        for item, name, details in zip(meta, tops, info):
            if details["num_paths"]:
                _reject_reachable_paths(item.path, name)
    grid = resolve_comparison_grid(*meta, dbu=config.dbu, precision=config.precision).grid.meters_per_dbu
    have = tuple({LayerSpec(*tag) for tag in details["layers_and_datatypes"]} for details in info)
    layers = sorted(have[0] | have[1] if config.layers == "all" else config.layers)
    counts, diffs, removed, added = {}, [], [], []
    stats = [[0, 0, 0, Decimal(0)], [0, 0, 0, Decimal(0)]]
    scope = dict.fromkeys(("identical_record_layers", "winding_certified_layers", "partition_exact_layers", "unsplit_layers"), 0)
    extract_s = perf_counter() - started
    exact_s = 0.0
    for layer in layers:
        read = perf_counter()
        # An explicit independent audit owns its own OS-limited worker, not
        # the already-released CUDA allocator's workspace.
        allowance = (min(config.memory_budget_bytes or (1 << 30), 1 << 30)
                     if _layer_visitor is not None else 1 << 30)
        a, a_stats = _read_layer(meta[0], tops[0], layer, grid, layer in have[0], allowance)
        retained = sum(getattr(a, key).nbytes for key in
                       ("vertices_xy", "polygon_offsets", "layer_ids", "bboxes", "flags", "source_ids"))
        b, b_stats = _read_layer(meta[1], tops[1], layer, grid, layer in have[1], max(0, allowance - retained))
        extract_s += perf_counter() - read
        if not (a.polygon_count or b.polygon_count) and config.layers == "all":
            del a, b
            continue
        counts[layer] = a.polygon_count, b.polygon_count
        for summary, part in zip(stats, (a_stats, b_stats)):
            summary[0] += part.raw_polygon_count
            summary[1] += part.kept_polygon_count
            summary[2] += part.vertex_count
            summary[3] = max(summary[3], part.max_snap_error_dbu)
        compare = perf_counter()
        if _layer_visitor is not None:
            _layer_visitor(layer, a, b)
            exact_s += perf_counter() - compare
            del a, b
            continue
        diff, inventory, method = _compare_layer(layer, a, b, full_oracle=full_oracle, include_inventory=include_inventory)
        del a, b
        diffs.append(diff)
        if include_inventory and inventory is not None:
            removed.extend(inventory.removed)
            added.extend(inventory.added)
        scope[method] += 1
        exact_s += perf_counter() - compare

    if tuple(map(_source_state, paths)) != initial_state:
        raise ValueError("GDS input changed during the layer-by-layer CPU reference")

    def summary(i):
        raw, polygons, vertices, error = stats[i]
        layers = [layer.to_json() for layer, pair in counts.items() if pair[i] or config.layers != "all"]
        return meta[i].to_json() | {"selected_top": tops[i], "input_mode": "gdstk-packed-layers", "layers": layers,
                                   "raw_polygon_count": raw, "polygon_count": polygons, "vertex_count": vertices,
                                   "max_snap_error_dbu": str(error)}

    inventory = PolygonInventoryDelta(tuple(removed), tuple(added)) if include_inventory else None
    return _CpuReference(ExactOracleResult(tuple(diffs)), inventory, (summary(0), summary(1)), counts, extract_s, exact_s, scope)
