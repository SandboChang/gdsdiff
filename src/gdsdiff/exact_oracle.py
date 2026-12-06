from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ._boolean_evidence import _BooleanEvidenceError, _checked_gdstk_boolean, _record_boolean_failure
from ._recovery_worker import run_cpu_recovery
from .canonicalize import _canonical_valid_points
from .config import LayerSpec
from .geometry import PolygonBuffer, polygon_bbox, polygon_twice_area
from .grid import snap_to_grid
from .multiprocessing_support import fork_context

_WORKER_OLD_BY_LAYER = None
_WORKER_NEW_BY_LAYER = None
_WORKER_PRECISION = 1.0
_WORKER_BUFFER = None
_ALIGNED_SPARSE_MAX_CHANGED = 4096
_ALIGNED_SPARSE_MAX_CONTEXT_VERTICES = 1_000_000
_CUDA_AUDIT_GDSTK_VERSIONS = ("1.0.1", "1.0.2")


@dataclass(frozen=True)
class DiffFragment:
    points: tuple[tuple[int, int], ...]
    bbox: tuple[int, int, int, int]
    twice_area: int

    @property
    def area_dbu2_string(self) -> str:
        return format_twice_area(self.twice_area)


@dataclass(frozen=True)
class LayerExactDiff:
    layer: LayerSpec
    old_minus_new: tuple[DiffFragment, ...] = field(default_factory=tuple)
    new_minus_old: tuple[DiffFragment, ...] = field(default_factory=tuple)
    xor: tuple[DiffFragment, ...] = field(default_factory=tuple)

    @property
    def old_minus_new_twice_area(self) -> int:
        return sum(fragment.twice_area for fragment in self.old_minus_new)

    @property
    def new_minus_old_twice_area(self) -> int:
        return sum(fragment.twice_area for fragment in self.new_minus_old)

    @property
    def xor_twice_area(self) -> int:
        return sum(fragment.twice_area for fragment in self.xor)


@dataclass(frozen=True)
class ExactOracleResult:
    layers: tuple[LayerExactDiff, ...]

    @property
    def equivalent(self) -> bool:
        return all(layer.xor_twice_area == 0 for layer in self.layers)


@dataclass(frozen=True)
class ExactLayerTask:
    layer: LayerSpec
    precision: float
    old_points: tuple[tuple[tuple[int, int], ...], ...] | None = None
    new_points: tuple[tuple[tuple[int, int], ...], ...] | None = None
    clip_bbox: tuple[int, int, int, int] | None = None
    partition: str = "layer"


def _require_qualified_gdstk() -> None:
    import gdstk

    if gdstk.__version__ not in _CUDA_AUDIT_GDSTK_VERSIONS:
        supported = " or ".join(_CUDA_AUDIT_GDSTK_VERSIONS)
        raise ValueError(
            f"CUDA exact audit does not support GDSTK {gdstk.__version__}; "
            f"use GDSTK {supported} or install 'gdsdiff[cuda-audit]'"
        )


def _run_unsplit_checked_oracle(old: PolygonBuffer, new: PolygonBuffer) -> ExactOracleResult:
    """Independent reference sweep: no stripes, windows, or source reduction."""
    _require_qualified_gdstk()
    return _run_checked_layer_sweeps(old, new, stage="unsplit-audit")


def _run_checked_layer_sweeps(old: PolygonBuffer, new: PolygonBuffer, *, stage: str = "full-oracle") -> ExactOracleResult:
    import gdstk

    old_indices = {layer: np.flatnonzero(old.layer_ids == index) for layer, index in old.layer_table.index_by_layer.items()}
    new_indices = {layer: np.flatnonzero(new.layer_ids == index) for layer, index in new.layer_table.index_by_layer.items()}
    diffs = []
    for layer in sorted(old_indices.keys() | new_indices.keys()):
        indices = (old_indices.get(layer, ()), new_indices.get(layer, ()))
        bounds = [buffer.bboxes[ids, :2].min(axis=0).tolist() for buffer, ids in zip((old, new), indices) if len(ids)]
        origin = tuple(map(min, zip(*bounds))) if bounds else (0, 0)

        def polygons(buffer, ids):
            shift = np.asarray(origin, dtype=np.int64)
            return [
                gdstk.Polygon(buffer.polygon_vertices(i) - shift, layer=layer.layer, datatype=layer.datatype)
                for i in ids
            ]

        a, b = (polygons(buffer, ids) for buffer, ids in zip((old, new), indices))
        options = {"precision": 1.0, "stage": stage, "layer": layer}
        left = _fragments_from_gdstk(_checked_gdstk_boolean(a, b, "not", **options), origin)
        right = _fragments_from_gdstk(_checked_gdstk_boolean(b, a, "not", **options), origin)
        left, right = _cancel_symmetric_direction_fragments(left, right)
        diffs.append(LayerExactDiff(layer, left, right, tuple(sorted(left + right, key=_fragment_sort_key))))
        del a, b
    return ExactOracleResult(tuple(diffs))


def run_full_exact_oracle(
    old_buffer: PolygonBuffer,
    new_buffer: PolygonBuffer,
    *,
    precision: float = 1.0,
    layers: set[LayerSpec] | None = None,
    workers: int | None = None,
    component_partition: bool = False,
    component_executor: Callable[[tuple[ExactLayerTask, ...]], tuple[LayerExactDiff, ...]] | None = None,
    force_small_component_partition: bool = False,
) -> ExactOracleResult:
    old_by_layer = _buffer_points_by_layer(old_buffer)
    new_by_layer = _buffer_points_by_layer(new_buffer)
    selected_layers = tuple(sorted((set(old_by_layer) | set(new_by_layer)) if layers is None else set(layers)))
    worker_count = _resolve_worker_count(workers, len(selected_layers))
    tasks_by_layer = {
        layer: _layer_task_specs(
            layer,
            old_by_layer.get(layer, ()),
            new_by_layer.get(layer, ()),
            precision,
            worker_count,
            component_partition=component_partition,
            prefer_rectangle_pairs=component_executor is not None,
            force_small_component_partition=force_small_component_partition,
        )
        for layer in selected_layers
    }
    flat_tasks = tuple(task for layer_tasks in tasks_by_layer.values() for task in layer_tasks)
    if component_executor is not None:
        stripe_diffs = component_executor(flat_tasks) if flat_tasks else ()
        by_layer: dict[LayerSpec, list[LayerExactDiff]] = {layer: [] for layer in selected_layers}
        for diff in stripe_diffs:
            by_layer[diff.layer].append(diff)
        diffs = tuple(
            _merge_layer_stripes(by_layer[layer]) if by_layer[layer] else LayerExactDiff(layer=layer)
            for layer in selected_layers
        )
    elif worker_count <= 1:
        diffs = tuple(
            _merge_layer_stripes(_exact_layer_diff_task(task) for task in tasks_by_layer[layer])
            if tasks_by_layer[layer]
            else LayerExactDiff(layer=layer)
            for layer in selected_layers
        )
    else:
        context = fork_context()
        global _WORKER_OLD_BY_LAYER, _WORKER_NEW_BY_LAYER, _WORKER_PRECISION
        _WORKER_OLD_BY_LAYER = old_by_layer
        _WORKER_NEW_BY_LAYER = new_by_layer
        _WORKER_PRECISION = precision
        try:
            if context is None:
                stripe_diffs = tuple(_exact_layer_diff_task(task) for task in flat_tasks)
            else:
                try:
                    with context.Pool(processes=worker_count) as pool:
                        outcomes = pool.map(_exact_layer_diff_worker, flat_tasks, chunksize=1)
                except OSError:
                    stripe_diffs = tuple(_exact_layer_diff_task(task) for task in flat_tasks)
                else:
                    failures = [result for result in outcomes if isinstance(result, _BooleanEvidenceError)]
                    for failure in failures:
                        _record_boolean_failure(failure)
                    if failures:
                        raise failures[0]
                    stripe_diffs = tuple(outcomes)
        finally:
            _WORKER_OLD_BY_LAYER = None
            _WORKER_NEW_BY_LAYER = None
        by_layer: dict[LayerSpec, list[LayerExactDiff]] = {layer: [] for layer in selected_layers}
        for diff in stripe_diffs:
            by_layer[diff.layer].append(diff)
        diffs = tuple(
            _merge_layer_stripes(by_layer[layer]) if by_layer[layer] else LayerExactDiff(layer=layer)
            for layer in selected_layers
        )
    return ExactOracleResult(tuple(sorted(diffs, key=lambda diff: diff.layer)))


def _resolve_worker_count(workers: int | None, layer_count: int) -> int:
    if layer_count <= 0:
        return 1
    if workers is None:
        workers = os.cpu_count() or 1
    return max(1, int(workers))


def _run_aligned_sparse_exact_oracle(
    old: PolygonBuffer, new: PolygonBuffer, *, reject_flagged_context: bool = False, isolate_booleans: bool = False,
) -> ExactOracleResult | None:
    """Compare index-aligned buffers without visiting geometry outside the delta and its context."""
    if (
        old.polygon_count == 0
        or not _record_layouts_match(old, new)
        or np.any(old.polygon_offsets[1:] <= old.polygon_offsets[:-1])
    ):
        return None
    changed = np.empty(old.polygon_count, dtype=bool)
    offsets = old.polygon_offsets
    count = 0
    for first in range(0, old.polygon_count, 16384):
        stop = min(first + 16384, old.polygon_count)
        start, end = int(offsets[first]), int(offsets[stop])
        a, b = old.vertices_xy[start:end], new.vertices_xy[start:end]
        vertex_changes = a[:, 0] != b[:, 0]
        vertex_changes |= a[:, 1] != b[:, 1]
        local = changed[first:stop]
        local[:] = np.logical_or.reduceat(vertex_changes, offsets[first:stop].astype(np.intp) - start)
        count += np.count_nonzero(local)
        if count > _ALIGNED_SPARSE_MAX_CHANGED:
            return None

    # Both sides contain the same off-delta polygons. They can only mask
    # a difference inside a changed polygon, so keep all same-layer context
    # whose bbox has closed contact with either side's changed geometry.
    changed_layers = set(old.layer_ids[changed].tolist())
    tasks = []
    context_vertices = 0
    for layer_id, layer in enumerate(old.layer_table.layers):
        if layer_id not in changed_layers:
            continue
        layer_indices = np.flatnonzero(old.layer_ids == layer_id)
        keep = changed[layer_indices]
        dirty = layer_indices[keep]
        dirty_boxes = np.unique(np.concatenate((old.bboxes[dirty], new.bboxes[dirty])), axis=0)
        if len(dirty_boxes) * len(layer_indices) > 1_000_000_000:
            return None
        x0, y0, x1, y1 = np.ascontiguousarray(old.bboxes[layer_indices].T)
        for left, bottom, right, top in dirty_boxes:
            keep |= (x0 <= right) & (x1 >= left) & (y0 <= top) & (y1 >= bottom)
        indices = layer_indices[keep]
        if len(indices) > 20_000:
            return None
        context_vertices += 2 * int((offsets[indices + 1] - offsets[indices]).sum())
        if context_vertices > _ALIGNED_SPARSE_MAX_CONTEXT_VERTICES:
            return None
        if reject_flagged_context and (old.flags[indices].any() or new.flags[indices].any()):
            return None

        def points(buffer: PolygonBuffer) -> tuple[tuple[tuple[int, int], ...], ...]:
            return tuple(tuple((int(x), int(y)) for x, y in buffer.polygon_vertices(index)) for index in indices)

        tasks.append(ExactLayerTask(layer, 1.0, points(old), points(new)))
    if isolate_booleans and tasks:
        return run_cpu_recovery(_compare_aligned_context, tuple(tasks), old.layer_table.layers)
    return _compare_aligned_context(tasks, old.layer_table.layers)


def _compare_aligned_context(tasks, layers):
    diffs = {task.layer: _exact_layer_diff_task(task, stage="aligned-sparse-coverage") for task in tasks}
    return ExactOracleResult(tuple(diffs.get(layer, LayerExactDiff(layer)) for layer in sorted(layers)))


def _record_layouts_match(old: PolygonBuffer, new: PolygonBuffer) -> bool:
    return (
        old.layer_table == new.layer_table
        and np.array_equal(old.polygon_offsets, new.polygon_offsets)
        and np.array_equal(old.layer_ids, new.layer_ids)
    )


def _layer_task_specs(
    layer: LayerSpec,
    old_points: list[tuple[tuple[int, int], ...]] | tuple[tuple[tuple[int, int], ...], ...],
    new_points: list[tuple[tuple[int, int], ...]] | tuple[tuple[tuple[int, int], ...], ...],
    precision: float,
    worker_count: int,
    component_partition: bool = False,
    prefer_rectangle_pairs: bool = False,
    force_small_component_partition: bool = False,
) -> tuple[ExactLayerTask, ...]:
    old_tuple = tuple(old_points)
    new_tuple = tuple(new_points)
    total = len(old_tuple) + len(new_tuple)
    if not force_small_component_partition and (worker_count <= 1 or total < 2048):
        return (ExactLayerTask(layer, precision, old_tuple, new_tuple),)
    if component_partition:
        if prefer_rectangle_pairs:
            rectangle_pair_tasks = _rectangle_pair_task_specs(layer, old_tuple, new_tuple, precision)
            if rectangle_pair_tasks is not None:
                return rectangle_pair_tasks
            sparse_rectangle_tasks = _sparse_rectangle_residual_task_specs(layer, old_tuple, new_tuple, precision)
            if sparse_rectangle_tasks is not None:
                return sparse_rectangle_tasks
        component_tasks, component_applicable = _component_task_specs_result(layer, old_tuple, new_tuple, precision)
        if component_applicable and (prefer_rectangle_pairs or len(component_tasks) > 1 or not component_tasks):
            return component_tasks
    if worker_count <= 1 or total < 2048:
        return (ExactLayerTask(layer, precision, old_tuple, new_tuple),)
    bbox = _points_bbox(old_tuple + new_tuple)
    if bbox is None:
        return (ExactLayerTask(layer, precision, old_tuple, new_tuple),)
    stripes = _stripe_tasks(layer, old_tuple, new_tuple, precision, bbox, worker_count)
    return stripes or (ExactLayerTask(layer, precision, old_tuple, new_tuple),)


def _component_task_specs(
    layer: LayerSpec,
    old_tuple: tuple[tuple[tuple[int, int], ...], ...],
    new_tuple: tuple[tuple[tuple[int, int], ...], ...],
    precision: float,
) -> tuple[ExactLayerTask, ...]:
    return _component_task_specs_result(layer, old_tuple, new_tuple, precision)[0]


def _component_task_specs_result(
    layer: LayerSpec,
    old_tuple: tuple[tuple[tuple[int, int], ...], ...],
    new_tuple: tuple[tuple[tuple[int, int], ...], ...],
    precision: float,
) -> tuple[tuple[ExactLayerTask, ...], bool]:
    components = _independent_bbox_components(old_tuple, new_tuple)
    if len(components) <= 1:
        return (), False
    tasks = []
    for old_component, new_component in components:
        if _is_identical_component_source_set(old_component, new_component):
            continue
        tasks.append(ExactLayerTask(layer, precision, old_component, new_component, partition="bbox-component"))
    return tuple(tasks), True


def _rectangle_pair_task_specs(
    layer: LayerSpec,
    old_tuple: tuple[tuple[tuple[int, int], ...], ...],
    new_tuple: tuple[tuple[tuple[int, int], ...], ...],
    precision: float,
) -> tuple[ExactLayerTask, ...] | None:
    if len(old_tuple) != len(new_tuple) or not old_tuple:
        return None
    tasks = []
    for old_points, new_points in zip(old_tuple, new_tuple):
        old_rect = _axis_aligned_rectangle_bbox(old_points)
        new_rect = _axis_aligned_rectangle_bbox(new_points)
        if old_rect is None or new_rect is None:
            return None
        if old_rect == new_rect:
            continue
        tasks.append(ExactLayerTask(layer, precision, (old_points,), (new_points,), partition="rectangle-pair"))
    return tuple(tasks)


def _sparse_rectangle_residual_task_specs(
    layer: LayerSpec,
    old_tuple: tuple[tuple[tuple[int, int], ...], ...],
    new_tuple: tuple[tuple[tuple[int, int], ...], ...],
    precision: float,
) -> tuple[ExactLayerTask, ...] | None:
    old_rects, old_non_rects = _split_rectangles(old_tuple)
    new_rects, new_non_rects = _split_rectangles(new_tuple)
    if not old_rects and not new_rects:
        return None
    common_rects = set(old_rects) & set(new_rects)
    if not common_rects:
        return None
    old_residual: list[tuple[tuple[int, int], ...]] = list(old_non_rects)
    new_residual: list[tuple[tuple[int, int], ...]] = list(new_non_rects)
    residual_bboxes = [polygon_bbox(points) for points in old_non_rects + new_non_rects]
    for rect, old_polygons in old_rects.items():
        if rect not in new_rects:
            residual_bboxes.append(rect)
            old_residual.append(old_polygons[0])
    for rect, new_polygons in new_rects.items():
        if rect not in old_rects:
            residual_bboxes.append(rect)
            new_residual.append(new_polygons[0])
    for rect, old_polygons in old_rects.items():
        if rect in new_rects and _bbox_overlaps_any(rect, residual_bboxes):
            old_residual.append(old_polygons[0])
    for rect, new_polygons in new_rects.items():
        if rect in old_rects and _bbox_overlaps_any(rect, residual_bboxes):
            new_residual.append(new_polygons[0])
    if len(old_residual) == len(old_tuple) and len(new_residual) == len(new_tuple):
        return None
    if not old_residual and not new_residual:
        return ()
    component_tasks, component_applicable = _component_task_specs_result(layer, tuple(old_residual), tuple(new_residual), precision)
    if component_applicable:
        return component_tasks
    return (ExactLayerTask(layer, precision, tuple(old_residual), tuple(new_residual), partition="rectangle-residual"),)


def _split_rectangles(
    polygons: tuple[tuple[tuple[int, int], ...], ...],
) -> tuple[dict[tuple[int, int, int, int], list[tuple[tuple[int, int], ...]]], list[tuple[tuple[int, int], ...]]]:
    rects: dict[tuple[int, int, int, int], list[tuple[tuple[int, int], ...]]] = {}
    non_rects: list[tuple[tuple[int, int], ...]] = []
    for points in polygons:
        rect = _axis_aligned_rectangle_bbox(points)
        if rect is None:
            non_rects.append(points)
        else:
            rects.setdefault(rect, []).append(points)
    return rects, non_rects


def _bbox_overlaps_any(
    bbox: tuple[int, int, int, int],
    others: list[tuple[int, int, int, int]],
) -> bool:
    return any(_bbox_overlaps_closed(bbox, other) for other in others)


def _is_axis_aligned_rectangle_points(points: tuple[tuple[int, int], ...]) -> bool:
    return _axis_aligned_rectangle_bbox(points) is not None


def _axis_aligned_rectangle_bbox(points: tuple[tuple[int, int], ...]) -> tuple[int, int, int, int] | None:
    if len(points) != 4:
        return None
    xs = {point[0] for point in points}
    ys = {point[1] for point in points}
    if len(xs) != 2 or len(ys) != 2:
        return None
    x0, x1 = sorted(xs)
    y0, y1 = sorted(ys)
    if set(points) != {(x0, y0), (x0, y1), (x1, y0), (x1, y1)}:
        return None
    return x0, y0, x1, y1


def _is_identical_single_rectangle_component(
    old_component: tuple[tuple[tuple[int, int], ...], ...],
    new_component: tuple[tuple[tuple[int, int], ...], ...],
) -> bool:
    if len(old_component) != 1 or len(new_component) != 1:
        return False
    old_rect = _axis_aligned_rectangle_bbox(old_component[0])
    new_rect = _axis_aligned_rectangle_bbox(new_component[0])
    return old_rect is not None and old_rect == new_rect


def _is_identical_component_source_set(
    old_component: tuple[tuple[tuple[int, int], ...], ...],
    new_component: tuple[tuple[tuple[int, int], ...], ...],
) -> bool:
    if not old_component and not new_component:
        return True
    if _is_identical_single_rectangle_component(old_component, new_component):
        return True
    return {_canonical_polygon_key(points) for points in old_component} == {
        _canonical_polygon_key(points) for points in new_component
    }


def _canonical_polygon_key(points: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    return _canonical_valid_points(_clean_polygon_points(points))


def _clean_polygon_points(points: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    cleaned: list[tuple[int, int]] = []
    for point in points:
        if not cleaned or cleaned[-1] != point:
            cleaned.append(point)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return tuple(cleaned)


def _independent_bbox_components(
    old_points: tuple[tuple[tuple[int, int], ...], ...],
    new_points: tuple[tuple[tuple[int, int], ...], ...],
) -> tuple[tuple[tuple[tuple[tuple[int, int], ...], ...], tuple[tuple[tuple[int, int], ...], ...]], ...]:
    records: list[tuple[int, int, tuple[int, int, int, int], tuple[tuple[int, int], ...]]] = []
    for side, polygons in ((0, old_points), (1, new_points)):
        for index, points in enumerate(polygons):
            records.append((side, index, polygon_bbox(points), points))
    if not records:
        return ()
    order = sorted(range(len(records)), key=lambda idx: records[idx][2][0])
    parent = list(range(len(records)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    active: list[int] = []
    for idx in order:
        bbox = records[idx][2]
        active = [other for other in active if records[other][2][2] >= bbox[0]]
        for other in active:
            if _bbox_overlaps_closed(bbox, records[other][2]):
                union(idx, other)
        active.append(idx)
    grouped: dict[int, tuple[list[tuple[tuple[int, int], ...]], list[tuple[tuple[int, int], ...]]]] = {}
    for idx, record in enumerate(records):
        root = find(idx)
        old_group, new_group = grouped.setdefault(root, ([], []))
        if record[0] == 0:
            old_group.append(record[3])
        else:
            new_group.append(record[3])
    return tuple((tuple(old_group), tuple(new_group)) for old_group, new_group in grouped.values())


def _points_bbox(polygons: tuple[tuple[tuple[int, int], ...], ...]) -> tuple[int, int, int, int] | None:
    if not polygons:
        return None
    bboxes = [polygon_bbox(points) for points in polygons if points]
    if not bboxes:
        return None
    return (
        min(bbox[0] for bbox in bboxes),
        min(bbox[1] for bbox in bboxes),
        max(bbox[2] for bbox in bboxes),
        max(bbox[3] for bbox in bboxes),
    )


def _stripe_tasks(
    layer: LayerSpec,
    old_tuple: tuple[tuple[tuple[int, int], ...], ...],
    new_tuple: tuple[tuple[tuple[int, int], ...], ...],
    precision: float,
    bbox: tuple[int, int, int, int],
    worker_count: int,
) -> tuple[ExactLayerTask, ...]:
    x0, y0, x1, y1 = bbox
    if x0 == x1:
        return ()
    stripe_count = worker_count
    width = x1 - x0 + 1
    tasks = []
    for index in range(stripe_count):
        sx0 = x0 + (width * index) // stripe_count
        sx1 = x0 + (width * (index + 1)) // stripe_count - 1
        if index == stripe_count - 1:
            sx1 = x1
        core = (sx0, y0, sx1, y1)
        tasks.append(ExactLayerTask(layer, precision, clip_bbox=core, partition="stripe"))
    return tuple(tasks)


def _bbox_overlaps_closed(left: tuple[int, int, int, int], right: tuple[int, int, int, int]) -> bool:
    return not (left[2] < right[0] or right[2] < left[0] or left[3] < right[1] or right[3] < left[1])


def _exact_layer_diff_worker(task: ExactLayerTask) -> LayerExactDiff | _BooleanEvidenceError:
    try:
        return _exact_layer_diff_task(task)
    except _BooleanEvidenceError as exc:
        return exc


def _exact_layer_diff_task(task: ExactLayerTask, *, stage: str = "full-oracle") -> LayerExactDiff:
    layer = task.layer
    if task.old_points is None or task.new_points is None:
        if _WORKER_OLD_BY_LAYER is None or _WORKER_NEW_BY_LAYER is None:
            raise RuntimeError("exact oracle worker globals are not initialized")
        old_points = tuple(_WORKER_OLD_BY_LAYER.get(layer, ()))
        new_points = tuple(_WORKER_NEW_BY_LAYER.get(layer, ()))
        precision = _WORKER_PRECISION
    else:
        old_points = task.old_points
        new_points = task.new_points
        precision = task.precision
    clip_bbox = task.clip_bbox
    if clip_bbox is not None:
        old_points = tuple(points for points in old_points if _bbox_overlaps_closed(polygon_bbox(points), clip_bbox))
        new_points = tuple(points for points in new_points if _bbox_overlaps_closed(polygon_bbox(points), clip_bbox))
        if not old_points and not new_points:
            return LayerExactDiff(layer=layer)
    origin = _layer_origin(old_points, new_points)
    old_polys = _to_gdstk_polygons(old_points, layer, origin)
    new_polys = _to_gdstk_polygons(new_points, layer, origin)
    boolean_options = {"precision": precision, "stage": stage, "layer": layer}
    old_minus = _checked_gdstk_boolean(old_polys, new_polys, "not", **boolean_options)
    new_minus = _checked_gdstk_boolean(new_polys, old_polys, "not", **boolean_options)
    if clip_bbox is not None:
        clip_rect = [_bbox_rectangle(clip_bbox, layer, origin)]
        old_minus = _checked_gdstk_boolean(old_minus, clip_rect, "and", **boolean_options)
        new_minus = _checked_gdstk_boolean(new_minus, clip_rect, "and", **boolean_options)
    old_fragments, new_fragments = _cancel_symmetric_direction_fragments(
        _fragments_from_gdstk(old_minus, origin),
        _fragments_from_gdstk(new_minus, origin),
    )
    return LayerExactDiff(
        layer=layer,
        old_minus_new=old_fragments,
        new_minus_old=new_fragments,
        xor=tuple(sorted(old_fragments + new_fragments, key=_fragment_sort_key)),
    )


def _merge_layer_stripes(stripes) -> LayerExactDiff:
    stripes = tuple(stripes)
    if not stripes:
        raise ValueError("cannot merge empty layer stripe list")
    if len(stripes) == 1:
        return stripes[0]
    layer = stripes[0].layer
    old_minus_points = tuple(fragment.points for stripe in stripes for fragment in stripe.old_minus_new)
    new_minus_points = tuple(fragment.points for stripe in stripes for fragment in stripe.new_minus_old)
    old_minus = _union_fragments(old_minus_points, layer)
    new_minus = _union_fragments(new_minus_points, layer)
    old_minus, new_minus = _cancel_symmetric_direction_fragments(old_minus, new_minus)
    xor = _union_fragments(tuple(fragment.points for fragment in old_minus + new_minus), layer)
    return LayerExactDiff(layer=layer, old_minus_new=old_minus, new_minus_old=new_minus, xor=xor)


def _union_fragments(polygons: tuple[tuple[tuple[int, int], ...], ...], layer: LayerSpec) -> tuple[DiffFragment, ...]:
    if not polygons:
        return ()
    origin = _layer_origin(polygons)
    merged = _checked_gdstk_boolean(
        _to_gdstk_polygons(polygons, layer, origin), [], "or", precision=1.0, stage="full-oracle-merge", layer=layer,
    )
    return _fragments_from_gdstk(merged, origin)


def _cancel_symmetric_direction_fragments(
    old_fragments: tuple[DiffFragment, ...],
    new_fragments: tuple[DiffFragment, ...],
) -> tuple[tuple[DiffFragment, ...], tuple[DiffFragment, ...]]:
    if not old_fragments or not new_fragments:
        return old_fragments, new_fragments
    common_signatures = {(fragment.bbox, fragment.twice_area) for fragment in old_fragments}.intersection(
        (fragment.bbox, fragment.twice_area) for fragment in new_fragments
    )
    if not common_signatures:
        return old_fragments, new_fragments

    def keys(fragments):
        return tuple(
            _direction_fragment_key(fragment) if (fragment.bbox, fragment.twice_area) in common_signatures else None
            for fragment in fragments
        )

    old_keys, new_keys = keys(old_fragments), keys(new_fragments)
    old_counts = Counter(key for key in old_keys if key is not None)
    new_counts = Counter(key for key in new_keys if key is not None)
    old_out = []
    for fragment, key in zip(old_fragments, old_keys):
        if new_counts[key]:
            new_counts[key] -= 1
        else:
            old_out.append(fragment)
    new_out = []
    for fragment, key in zip(new_fragments, new_keys):
        if old_counts[key]:
            old_counts[key] -= 1
        else:
            new_out.append(fragment)
    return tuple(old_out), tuple(new_out)


def _direction_fragment_key(fragment: DiffFragment) -> tuple[tuple[int, int, int, int], int, tuple[tuple[int, int], ...]]:
    return fragment.bbox, fragment.twice_area, _canonical_polygon_key(fragment.points)


def _fragment_sort_key(fragment: DiffFragment) -> tuple[tuple[int, int, int, int], int, tuple[tuple[int, int], ...]]:
    return fragment.bbox, fragment.twice_area, fragment.points


def _bbox_rectangle(bbox: tuple[int, int, int, int], layer: LayerSpec, origin: tuple[int, int]) -> gdstk.Polygon:
    import gdstk

    ox, oy = origin
    x0, y0, x1, y1 = bbox
    return gdstk.rectangle((x0 - ox, y0 - oy), (x1 + 1 - ox, y1 + 1 - oy), layer=layer.layer, datatype=layer.datatype)




def format_twice_area(twice_area: int) -> str:
    whole, remainder = divmod(abs(twice_area), 2)
    sign = "-" if twice_area < 0 else ""
    if remainder:
        return f"{sign}{whole}.5"
    return f"{sign}{whole}"


def _buffer_points_by_layer(buffer: PolygonBuffer) -> dict[LayerSpec, list[tuple[tuple[int, int], ...]]]:
    worker_count = _resolve_worker_count(None, buffer.polygon_count)
    if worker_count <= 1 or buffer.polygon_count < 4096:
        return _buffer_points_by_layer_range(buffer, 0, buffer.polygon_count)

    chunk_count = max(worker_count, worker_count * 8)
    chunk_size = max(1, (buffer.polygon_count + chunk_count - 1) // chunk_count)
    chunks = tuple((start, min(start + chunk_size, buffer.polygon_count)) for start in range(0, buffer.polygon_count, chunk_size))
    context = fork_context()
    if context is None:
        return _buffer_points_by_layer_range(buffer, 0, buffer.polygon_count)

    global _WORKER_BUFFER
    _WORKER_BUFFER = buffer
    try:
        try:
            with context.Pool(processes=worker_count) as pool:
                chunk_results = pool.map(_buffer_points_by_layer_worker, chunks, chunksize=1)
        except OSError:
            return _buffer_points_by_layer_range(buffer, 0, buffer.polygon_count)
    finally:
        _WORKER_BUFFER = None

    out: dict[LayerSpec, list[tuple[tuple[int, int], ...]]] = {}
    for chunk in chunk_results:
        for layer, polygons in chunk.items():
            out.setdefault(layer, []).extend(polygons)
    return out


def _buffer_points_by_layer_worker(chunk: tuple[int, int]) -> dict[LayerSpec, list[tuple[tuple[int, int], ...]]]:
    if _WORKER_BUFFER is None:
        raise RuntimeError("exact oracle buffer worker globals are not initialized")
    start, stop = chunk
    return _buffer_points_by_layer_range(_WORKER_BUFFER, start, stop)


def _buffer_points_by_layer_range(
    buffer: PolygonBuffer,
    start: int,
    stop: int,
) -> dict[LayerSpec, list[tuple[tuple[int, int], ...]]]:
    out: dict[LayerSpec, list[tuple[tuple[int, int], ...]]] = {}
    for index in range(start, stop):
        layer = buffer.layer_table.layers[int(buffer.layer_ids[index])]
        vertices = tuple((int(x), int(y)) for x, y in buffer.polygon_vertices(index))
        out.setdefault(layer, []).append(vertices)
    return out


def _layer_origin(*collections: list[tuple[tuple[int, int], ...]] | tuple[tuple[tuple[int, int], ...], ...]) -> tuple[int, int]:
    xs = []
    ys = []
    for polygons in collections:
        for points in polygons:
            xs.extend(point[0] for point in points)
            ys.extend(point[1] for point in points)
    if not xs:
        return 0, 0
    return min(xs), min(ys)


def _to_gdstk_polygons(
    polygons: list[tuple[tuple[int, int], ...]] | tuple[tuple[tuple[int, int], ...], ...],
    layer: LayerSpec,
    origin: tuple[int, int],
) -> list[gdstk.Polygon]:
    import gdstk

    ox, oy = origin
    return [
        gdstk.Polygon([(x - ox, y - oy) for x, y in points], layer=layer.layer, datatype=layer.datatype)
        for points in polygons
    ]


def _gdstk_points_to_global_dbu(
    vertices: np.ndarray, origin: tuple[int, int],
) -> tuple[tuple[int, int], ...]:
    ox, oy = origin
    # Integer DBU output is already snapped. Keep decimal rounding and
    # range checks for fractional, nonfinite, or large coordinates.
    integer_vertices = vertices.astype(np.int64) if np.abs(vertices).max(initial=0) <= (1 << 52) else None
    if integer_vertices is not None and np.array_equal(vertices, integer_vertices):
        return tuple((x + ox, y + oy) for x, y in integer_vertices.tolist())
    return tuple((snap_to_grid(x, 1) + ox, snap_to_grid(y, 1) + oy) for x, y in vertices)


def _fragments_from_gdstk(polygons: list[gdstk.Polygon], origin: tuple[int, int]) -> tuple[DiffFragment, ...]:
    fragments = []
    for polygon in polygons:
        points = _gdstk_points_to_global_dbu(polygon.points, origin)
        if points:
            fragments.append(DiffFragment(points=points, bbox=polygon_bbox(points), twice_area=polygon_twice_area(points)))
    return tuple(fragments)
