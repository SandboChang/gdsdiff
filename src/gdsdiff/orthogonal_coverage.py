from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from operator import index as as_int
from time import perf_counter
from typing import Iterable

import numpy as np

from .backends.cuda_ctypes import CudaCtypesUnavailable, run_cuda_orthogonal_batch
from .config import AllowedRegion, LayerSpec
from .exact_diff_markdown import (
    PolygonInventoryDelta, _inventory_delta_for_indices, build_polygon_inventory_delta_from_record_delta,
)
from .exact_oracle import DiffFragment, ExactOracleResult, LayerExactDiff
from .geometry import PolygonBuffer
from .policy import (
    LayerPolicyResult, PolicyClassificationResult, _compile_policy, _component_from_fragment,
    _component_sort_key, _effective_policy_json,
)
from .polygon_components import PolygonComponent, _BBoxGroupingStats, _fragment_sort_key, _merge_touching_components_by_layer
from .semantics import DifferenceDirection, FailurePolicy
from .sparse_coverage import _different_record_bounds

Point = tuple[int, int]
Box = tuple[int, int, int, int]

_GROUP_VERTEX_LIMIT = 131_072
_BATCH_VERTEX_LIMIT = 262_144
_LOCAL_COORDINATE_LIMIT = 1 << 27
_DEVICE_ERRORS = (
    "", "invalid-input-contour", "edge-split-budget", "boundary-edge-budget", "nonorthogonal-boundary",
    "off-grid-boundary", "touching-or-open-boundary", "inconsistent-winding", "ambiguous-hole-bridge",
)


@dataclass(frozen=True)
class _Group:
    bbox: Box
    polygons: tuple[tuple[int, tuple[Point, ...]], ...]


@dataclass(frozen=True)
class _BatchEvidence:
    groups: dict[int, tuple[tuple[int, DiffFragment], ...]]
    stats: dict[str, object]


@dataclass(frozen=True)
class OrthogonalCoverageAttempt:
    exact_result: ExactOracleResult | None
    inventory: PolygonInventoryDelta | None
    stats: dict[str, object]


def run_cuda_orthogonal_coverage(
    components: tuple[PolygonComponent, ...],
    old: PolygonBuffer,
    new: PolygonBuffer,
    *,
    record_delta=None,
    memory_budget_bytes: int | None = None,
) -> OrthogonalCoverageAttempt:
    """Resolve compact context groups; publish only after the full-layout proof."""
    started = perf_counter()
    grouping = _BBoxGroupingStats()
    merged = _merge_touching_components_by_layer(components, cuda_grouping=grouping)
    grouping_s = perf_counter() - started
    evidence = _run_groups(
        (_Group(component.bbox, tuple((int(p.side == "new"), p.fragment.points) for p in component.polygons))
         for component in merged),
        memory_budget_bytes=memory_budget_bytes,
    )
    stats = evidence.stats | {"grouping_s": grouping_s, "bbox_grouping": grouping.to_json(), "exterior_multiset_verified": False}
    if stats["unresolved_group_count"]:
        return OrthogonalCoverageAttempt(None, None, stats)

    if getattr(record_delta, "exact_multiset_verified", False):
        # The record kernel compared complete selected inputs, and the API
        # retains closed contact with every surplus bbox on both sides.
        stats.update(exterior_multiset_verified=True, exterior_proof_backend="cuda-record-delta")
        start = perf_counter()
        inventory = build_polygon_inventory_delta_from_record_delta(old, new, record_delta)
    else:
        start = perf_counter()
        old_keep, new_keep = _prove_exterior(merged, old, new)
        stats.update(exterior_multiset_verified=True, exterior_proof_backend="cpu-exact-multiset",
                     exterior_proof_s=perf_counter() - start)
        start = perf_counter()
        inventory = _inventory_delta_for_indices(old, np.flatnonzero(old_keep), new, np.flatnonzero(new_keep))
    stats["inventory_s"] = perf_counter() - start

    # Independent closed-contact groups have disjoint coverage, so their
    # already packed fragments must not go through the host loop merger.
    by_layer: dict[LayerSpec, tuple[list[DiffFragment], list[DiffFragment]]] = defaultdict(lambda: ([], []))
    for index, component in enumerate(merged):
        for side, fragment in evidence.groups[index]:
            by_layer[component.layer][side].append(fragment)
    diffs = []
    for layer in sorted(old.layer_table.index_by_layer.keys() | new.layer_table.index_by_layer.keys()):
        before, after = by_layer[layer]
        diffs.append(LayerExactDiff(
            layer, tuple(sorted(before, key=_fragment_sort_key)), tuple(sorted(after, key=_fragment_sort_key)),
            tuple(sorted(before + after, key=_fragment_sort_key)),
        ))
    return OrthogonalCoverageAttempt(ExactOracleResult(tuple(diffs)), inventory, stats)


def _prove_exterior(merged: tuple[PolygonComponent, ...], old: PolygonBuffer, new: PolygonBuffer):
    old_keep = np.zeros(old.polygon_count, dtype=bool)
    new_keep = np.zeros(new.polygon_count, dtype=bool)
    for component in merged:
        for polygon in component.polygons:
            (old_keep if polygon.side == "old" else new_keep)[polygon.source_index] = True
    old_ids, new_ids = old.layer_table.index_by_layer, new.layer_table.index_by_layer
    for layer in sorted(old_ids.keys() | new_ids.keys()):
        old_indices = np.flatnonzero(~old_keep & (old.layer_ids == old_ids.get(layer, -1)))
        new_indices = np.flatnonzero(~new_keep & (new.layer_ids == new_ids.get(layer, -1)))
        if _different_record_bounds(old, old_indices, new, new_indices):
            raise ValueError(f"exact polygon records differ outside CUDA coverage context on {layer}")
    return old_keep, new_keep


def classify_cuda_orthogonal_allowances(
    exact: ExactOracleResult,
    allowed_regions: tuple[AllowedRegion, ...],
    *,
    failure_policy: FailurePolicy,
    memory_budget_bytes: int | None = None,
) -> tuple[PolicyClassificationResult | None, dict[str, object]]:
    policy = _compile_policy(allowed_regions)
    masks_by_key = {}
    for key, regions in policy.bbox_regions.items():
        expanded = set()
        for region in regions:
            x0, y0, x1, y1 = map(as_int, region.bbox)
            halo = as_int(region.halo_dbu)
            expanded.add((x0 - halo, y0 - halo, x1 + halo, y1 + halo))
        masks_by_key[key] = tuple(sorted(expanded))
    classified = defaultdict(lambda: ([], []))
    tasks = []
    keys = []
    for layer in exact.layers:
        for direction, fragments in ((DifferenceDirection.REMOVAL, layer.old_minus_new),
                                     (DifferenceDirection.ADDITION, layer.new_minus_old)):
            key = layer.layer, direction
            for fragment in fragments:
                if key in policy.whole_layer:
                    classified[layer.layer][1].append(_component_from_fragment(*key, "expected", fragment))
                    continue
                masks = _local_masks(fragment.bbox, masks_by_key.get(key, ()))
                if not masks:
                    classified[layer.layer][0].append(_component_from_fragment(*key, "unexpected", fragment))
                    continue
                tasks.append(_Group(fragment.bbox, ((0, fragment.points),) + masks))
                keys.append(key)
    out = _run_groups(tasks, memory_budget_bytes=memory_budget_bytes, intersection=True)
    if out.stats["unresolved_group_count"]:
        return None, out.stats
    for i, key in enumerate(keys):
        for side, fragment in out.groups[i]:
            classified[key[0]][side].append(_component_from_fragment(*key, "expected" if side else "unexpected", fragment))
    return PolicyClassificationResult(
        layers=tuple(LayerPolicyResult(
            layer.layer,
            expected_components=tuple(sorted(classified[layer.layer][1], key=_component_sort_key)),
            unexpected_components=tuple(sorted(classified[layer.layer][0], key=_component_sort_key)),
        ) for layer in exact.layers),
        effective_policy=_effective_policy_json(allowed_regions),
        failure_policy=failure_policy,
    ), out.stats


def _local_masks(bbox: Box, masks: tuple[Box, ...]) -> tuple[tuple[int, tuple[Point, ...]], ...]:
    x0, y0, x1, y1 = bbox
    intersections = set()
    for a, b, c, d in masks:
        if a >= x1:
            break
        left, right = max(a, x0), min(c, x1)
        bottom, top = max(b, y0), min(d, y1)
        if left < right and bottom < top:
            intersections.add((left, bottom, right, top))
    return tuple((1, ((a, b), (c, b), (c, d), (a, d))) for a, b, c, d in sorted(intersections))


def _run_groups(
    groups: Iterable[_Group],
    *,
    memory_budget_bytes: int | None = None,
    intersection: bool = False,
) -> _BatchEvidence:
    stats = Counter()
    reasons: Counter[str] = Counter()
    evidence: dict[int, tuple[tuple[int, DiffFragment], ...]] = {}
    # Bound all native scratch (including worst-case reserved arc/point slots).
    batch_limit = min(_BATCH_VERTEX_LIMIT, memory_budget_bytes // 512) if memory_budget_bytes else _BATCH_VERTEX_LIMIT
    points: list[Point] = []
    offsets = [0]
    group_offsets = [0]
    sides: list[int] = []
    rows: list[tuple[int, Point]] = []

    def flush() -> None:
        if not rows:
            return
        batch = run_cuda_orthogonal_batch(
            np.asarray(points, dtype=np.int32), np.asarray(offsets, dtype=np.uint32),
            np.asarray(group_offsets, dtype=np.uint32), np.asarray(sides, dtype=np.uint8),
            intersection=intersection,
        )
        stats["batch_count"] += 1
        stats["arrangement_kernel_count"] += 3
        stats["trace_kernel_count"] += 1
        stats["hole_kernel_count"] += 1
        stats["arrangement_event_s"] += batch.arrange_event_s
        stats["trace_event_s"] += batch.trace_event_s
        stats["hole_event_s"] += batch.hole_event_s
        stats["transferred_bytes"] += batch.transferred_bytes
        for (index, origin), result in zip(rows, batch.groups, strict=True):
            if result.error:
                reasons[_DEVICE_ERRORS[result.error]] += 1
                continue
            evidence[index] = tuple((side, _restore_origin(fragment, origin)) for side, fragment in result.fragments)
            stats["edge_count"] += result.edge_count
            stats["contour_count"] += result.contour_count
            stats["hole_count"] += result.hole_count
            stats["hole_group_count"] += bool(result.hole_count)
            stats["fragment_count"] += len(result.fragments)
        points.clear()
        offsets[:] = [0]
        group_offsets[:] = [0]
        sides.clear()
        rows.clear()

    start = perf_counter()
    for index, group in enumerate(groups):
        stats["group_count"] += 1
        x0, y0, x1, y1 = group.bbox
        vertices = sum(len(poly) for _, poly in group.polygons)
        if not vertices or any(len(poly) < 3 for _, poly in group.polygons):
            reasons["invalid-input-contour"] += 1
        elif vertices > min(_GROUP_VERTEX_LIMIT, batch_limit):
            reasons["group-vertex-budget"] += 1
        elif max(x1 - x0, y1 - y0) >= _LOCAL_COORDINATE_LIMIT:
            reasons["coordinate-range"] += 1
        else:
            if len(points) + vertices > batch_limit:
                flush()
            for side, polygon in group.polygons:
                points.extend((x - x0, y - y0) for x, y in polygon)
                sides.append(side)
                offsets.append(len(points))
            group_offsets.append(len(sides))
            rows.append((index, (x0, y0)))
    flush()
    return _BatchEvidence(evidence, dict(stats) | {
        "backend": "cuda", "unresolved_group_count": sum(reasons.values()),
        "unresolved_reasons": dict(sorted(reasons.items())), "wall_s": perf_counter() - start,
    })


def _restore_origin(fragment: DiffFragment, origin: Point) -> DiffFragment:
    x, y = origin
    a, b, c, d = fragment.bbox
    return DiffFragment(tuple((px + x, py + y) for px, py in fragment.points), (a + x, b + y, c + x, d + y), fragment.twice_area)
