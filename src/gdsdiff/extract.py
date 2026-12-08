from __future__ import annotations

import os
from array import array
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import LayerSpec, parse_layer_selector
from ._environment import get_environment
from .gds_metadata import decimal_from_number
from .geometry import LayerTable, PolygonBuffer, normalize_polygon_points, polygon_bbox, polygon_flags
from .grid import DEFAULT_COORDINATE_SAFETY_LIMIT, snap_to_grid
from .inventory import select_top_cell
from .multiprocessing_support import fork_context
from .semantics import PathPolicy

_WORKER_RAW_POLYGONS = None
_WORKER_SELECTED_LAYERS = None
_WORKER_GRID = None
_WORKER_UNIT = None
_WORKER_FAST_SCALE = None
_NORMALIZATION_BATCH_VERTICES = 65536
_NORMALIZATION_BATCH_RECORDS = 4096


@dataclass(frozen=True)
class ExtractionStats:
    raw_polygon_count: int
    kept_polygon_count: int
    vertex_count: int
    max_snap_error_dbu: Decimal

    def to_json(self) -> dict[str, object]:
        return {
            "raw_polygon_count": self.raw_polygon_count,
            "kept_polygon_count": self.kept_polygon_count,
            "vertex_count": self.vertex_count,
            "max_snap_error_dbu": str(self.max_snap_error_dbu),
        }


@dataclass(frozen=True)
class ExtractionResult:
    path: Path
    top_name: str
    buffer: PolygonBuffer
    stats: ExtractionStats


def extract_gds_polygons(
    path: str | Path,
    *,
    top_name: str | None = None,
    layers: str | LayerSpec | Iterable[str | tuple[int, int] | LayerSpec] = "all",
    meters_per_dbu: Decimal | str | float | None = None,
    path_policy: PathPolicy | str = PathPolicy.GDSTK,
) -> ExtractionResult:
    import gdstk

    path = Path(path)
    path_policy = PathPolicy.coerce(path_policy)
    if path_policy == PathPolicy.REPORT_ONLY:
        raise ValueError("report-only path policy cannot produce a passing extraction")
    lib = gdstk.read_gds(str(path))
    top = select_top_cell(lib, top_name=top_name)
    if path_policy == PathPolicy.REJECT and top.get_paths():
        raise ValueError("selected geometry contains paths and path_policy='reject'")
    grid = decimal_from_number(meters_per_dbu) if meters_per_dbu is not None else decimal_from_number(lib.precision)
    unit = decimal_from_number(lib.unit)
    raw_polygons = top.get_polygons(apply_repetitions=True, include_paths=True)
    top_name = top.name
    del top, lib
    selected_layers = _selected_layer_set(layers, raw_polygons)
    buffer, stats = _pack_gdstk_polygons(raw_polygons, selected_layers, grid, unit)
    return ExtractionResult(path=path, top_name=top_name, buffer=buffer, stats=stats)


def _offsets(repetition):
    if repetition is None or not repetition.size:
        yield 0.0, 0.0
    elif repetition.columns is not None:
        if repetition.spacing is None:
            a, b = repetition.v1, repetition.v2
        else:
            a, b = (repetition.spacing[0], 0.0), (0.0, repetition.spacing[1])
        for col in range(repetition.columns):
            for row in range(repetition.rows):
                yield col * a[0] + row * b[0], col * a[1] + row * b[1]
    else:
        yield from repetition.get_offsets()


def _cell_polygons(cell, layer):
    for polygon in cell.polygons:
        if (polygon.layer, polygon.datatype) == (layer.layer, layer.datatype):
            yield polygon
    for path in cell.paths:
        if not any(layer.layer == a and layer.datatype == b for a, b in zip(path.layers, path.datatypes)):
            continue
        for polygon in path.to_polygons():
            if (polygon.layer, polygon.datatype) == (layer.layer, layer.datatype):
                yield polygon


def _placed_polygons(cell, layer):
    import gdstk

    # GDSTK orders complete child polygons before applying a reference's
    # repetitions. Deferred transforms keep that order without a child array.
    for polygon in _cell_polygons(cell, layer):
        yield polygon, ()
    for ref in cell.references:
        if not isinstance(ref.cell, gdstk.Cell):
            continue
        for polygon, transforms in _placed_polygons(ref.cell, layer):
            for x, y in _offsets(ref.repetition):
                yield polygon, (*transforms, (ref.magnification, ref.x_reflection, ref.rotation,
                                             (ref.origin[0] + x, ref.origin[1] + y)))


def _pack_gdstk_polygons(raw_polygons, selected_layers, grid, unit) -> tuple[PolygonBuffer, ExtractionStats]:
    """Consume GDSTK's copies while packing, without retaining Python vertices."""
    layer_table = LayerTable(tuple(sorted(selected_layers)))
    layer_index = layer_table.index_by_layer
    tags = {(spec.layer, spec.datatype): index for spec, index in layer_index.items()}
    scale = _fast_integer_snap_scale(unit, grid)
    vertices, offsets, bboxes = array("q"), array("Q", [0]), array("q")
    layer_ids, flags, source_ids = array("I"), array("I"), array("Q")
    max_error = Decimal(0)
    if isinstance(raw_polygons, list):
        raw_polygons.reverse()
        def consume():
            while raw_polygons:
                yield raw_polygons.pop()
        polygons = consume()
    else:
        polygons = iter(raw_polygons)
    raw_count = 0
    exhausted = False
    while not exhausted:
        batch, lengths, ids, sources = [], [], [], []
        count = 0
        while len(batch) < _NORMALIZATION_BATCH_RECORDS and count < _NORMALIZATION_BATCH_VERTICES:
            polygon = next(polygons, None)
            if polygon is None:
                exhausted = True
                break
            source = raw_count
            raw_count += 1
            tag = tags.get((polygon.layer, polygon.datatype))
            if tag is not None and polygon.size:
                batch.append(polygon.points if scale is not None else polygon)
                lengths.append(polygon.size)
                count += polygon.size
                ids.append(tag)
                sources.append(source)
        if not batch:
            continue
        if scale is None:
            records, error = _extract_polygon_records_serial(batch, selected_layers, grid, unit)
            for local, spec, points, bbox, flag in records:
                vertices.extend(value for point in points for value in point)
                offsets.append(len(vertices) // 2)
                bboxes.extend(bbox)
                flags.append(flag)
                layer_ids.append(layer_index[spec])
                source_ids.append(sources[local])
        else:
            points, ends, boxes, zero_flags, error = _normalize_integer_batch(batch, lengths, scale)
            ends += len(vertices) // 2
            for out, data in ((vertices, points), (offsets, ends), (bboxes, boxes), (flags, zero_flags)):
                out.frombytes(memoryview(data).cast("B"))
            layer_ids.extend(ids)
            source_ids.extend(sources)
        max_error = max(max_error, error)

    buffer = PolygonBuffer(
        vertices_xy=np.frombuffer(vertices, dtype=np.int64).reshape((-1, 2)),
        polygon_offsets=np.frombuffer(offsets, dtype=np.uint64),
        layer_ids=np.frombuffer(layer_ids, dtype=np.uint32),
        bboxes=np.frombuffer(bboxes, dtype=np.int64).reshape((-1, 4)),
        flags=np.frombuffer(flags, dtype=np.uint32),
        source_ids=np.frombuffer(source_ids, dtype=np.uint64),
        layer_table=layer_table,
    )
    return buffer, ExtractionStats(raw_count, buffer.polygon_count, buffer.vertex_count, max_error)


def _normalize_integer_batch(batch, lengths, scale):
    ends = np.cumsum(lengths, dtype=np.intp)
    starts = ends - lengths
    scaled = np.concatenate(batch) * float(scale)
    rounded = _round_half_away_from_zero(scaled)
    if not np.isfinite(rounded).all() or np.max(np.abs(rounded)) > DEFAULT_COORDINATE_SAFETY_LIMIT:
        raise OverflowError("coordinate exceeds configured safety limit")
    error = Decimal(str(float(np.max(np.abs(scaled - rounded)))))
    points = rounded.astype(np.int64)

    keep = np.empty(len(points), dtype=bool)
    keep[1:] = np.any(points[1:] != points[:-1], axis=1)
    keep[starts] = True
    sizes = np.add.reduceat(keep, starts, dtype=np.intp)
    points = points[keep]
    ends = np.cumsum(sizes, dtype=np.intp)
    closes = (sizes > 1) & np.all(points[ends - 1] == points[ends - sizes], axis=1)
    if np.any(closes):
        keep = np.ones(len(points), dtype=bool)
        keep[ends[closes] - 1] = False
        points = points[keep]
        sizes -= closes
        ends = np.cumsum(sizes, dtype=np.intp)
    starts = ends - sizes
    x, y = points.T
    boxes = np.column_stack((np.minimum.reduceat(x, starts), np.minimum.reduceat(y, starts),
                             np.maximum.reduceat(x, starts), np.maximum.reduceat(y, starts)))

    # A nonzero shoelace sum modulo 2**64 proves nonzero area. Only zero
    # residues need exact arithmetic (including degenerate polygons).
    following = np.roll(points, -1, axis=0)
    following[ends - 1] = points[starts]
    cross = x * following[:, 1] - y * following[:, 0]
    flags = np.zeros(len(starts), dtype=np.uint32)
    for i in np.flatnonzero(np.add.reduceat(cross, starts, dtype=np.int64) == 0):
        flags[i] = polygon_flags(tuple(map(tuple, points[starts[i]:ends[i]].tolist())))
    return points, ends.astype(np.uint64), boxes, flags, error


def _selected_layer_set(layers, raw_polygons: list[gdstk.Polygon]) -> set[LayerSpec]:
    if layers == "all":
        return {LayerSpec(polygon.layer, polygon.datatype) for polygon in raw_polygons}
    parsed = parse_layer_selector(layers)
    if parsed == "all":
        return {LayerSpec(polygon.layer, polygon.datatype) for polygon in raw_polygons}
    return set(parsed)


def _extract_polygon_records(
    raw_polygons: list[gdstk.Polygon],
    selected_layers: set[LayerSpec],
    grid: Decimal,
    unit: Decimal,
) -> tuple[
    list[tuple[int, LayerSpec, tuple[tuple[int, int], ...], tuple[int, int, int, int], int]],
    Decimal,
]:
    fast_scale = _fast_integer_snap_scale(unit, grid)
    if fast_scale is not None:
        return _extract_polygon_records_fast(raw_polygons, selected_layers, fast_scale)

    worker_count = _resolve_extract_worker_count(len(raw_polygons))
    if worker_count <= 1:
        return _extract_polygon_records_serial(raw_polygons, selected_layers, grid, unit)

    chunk_count = max(worker_count, worker_count * 8)
    chunk_size = max(1, (len(raw_polygons) + chunk_count - 1) // chunk_count)
    chunks = tuple((start, min(start + chunk_size, len(raw_polygons))) for start in range(0, len(raw_polygons), chunk_size))
    context = fork_context()
    if context is None:
        return _extract_polygon_records_serial(raw_polygons, selected_layers, grid, unit)

    global _WORKER_RAW_POLYGONS, _WORKER_SELECTED_LAYERS, _WORKER_GRID, _WORKER_UNIT
    _WORKER_RAW_POLYGONS = raw_polygons
    _WORKER_SELECTED_LAYERS = selected_layers
    _WORKER_GRID = grid
    _WORKER_UNIT = unit
    try:
        try:
            with context.Pool(processes=worker_count) as pool:
                chunk_results = pool.map(_extract_polygon_records_worker, chunks, chunksize=1)
        except OSError:
            return _extract_polygon_records_serial(raw_polygons, selected_layers, grid, unit)
    finally:
        _WORKER_RAW_POLYGONS = None
        _WORKER_SELECTED_LAYERS = None
        _WORKER_GRID = None
        _WORKER_UNIT = None

    records = []
    max_error = Decimal(0)
    for chunk_records, chunk_max_error in chunk_results:
        records.extend(chunk_records)
        max_error = max(max_error, chunk_max_error)
    records.sort(key=lambda record: record[0])
    return records, max_error


def _fast_integer_snap_scale(unit: Decimal, grid: Decimal) -> int | None:
    if get_environment("GDSDIFF_EXTRACT_DECIMAL", "GDS_GPU_COMPARE_EXTRACT_DECIMAL") == "1":
        return None
    try:
        ratio = Fraction(unit) / Fraction(grid)
    except (ArithmeticError, ValueError):
        return None
    if ratio.denominator != 1:
        return None
    scale = ratio.numerator
    if scale <= 0:
        return None
    return scale


def _extract_polygon_records_fast(
    raw_polygons: list[gdstk.Polygon],
    selected_layers: set[LayerSpec],
    scale: int,
) -> tuple[
    list[tuple[int, LayerSpec, tuple[tuple[int, int], ...], tuple[int, int, int, int], int]],
    Decimal,
]:
    worker_count = _resolve_extract_worker_count(len(raw_polygons))
    if worker_count <= 1:
        return _extract_polygon_records_fast_from_range(raw_polygons, selected_layers, scale, 0, len(raw_polygons))

    chunk_count = max(worker_count, worker_count * 8)
    chunk_size = max(1, (len(raw_polygons) + chunk_count - 1) // chunk_count)
    chunks = tuple((start, min(start + chunk_size, len(raw_polygons))) for start in range(0, len(raw_polygons), chunk_size))
    context = fork_context()
    if context is None:
        return _extract_polygon_records_fast_from_range(raw_polygons, selected_layers, scale, 0, len(raw_polygons))

    global _WORKER_RAW_POLYGONS, _WORKER_SELECTED_LAYERS, _WORKER_FAST_SCALE
    _WORKER_RAW_POLYGONS = raw_polygons
    _WORKER_SELECTED_LAYERS = selected_layers
    _WORKER_FAST_SCALE = scale
    try:
        try:
            with context.Pool(processes=worker_count) as pool:
                chunk_results = pool.map(_extract_polygon_records_fast_worker, chunks, chunksize=1)
        except OSError:
            return _extract_polygon_records_fast_from_range(raw_polygons, selected_layers, scale, 0, len(raw_polygons))
    finally:
        _WORKER_RAW_POLYGONS = None
        _WORKER_SELECTED_LAYERS = None
        _WORKER_FAST_SCALE = None

    records = []
    max_error = Decimal(0)
    for chunk_records, chunk_max_error in chunk_results:
        records.extend(chunk_records)
        max_error = max(max_error, chunk_max_error)
    records.sort(key=lambda record: record[0])
    return records, max_error


def _extract_polygon_records_fast_worker(
    chunk: tuple[int, int],
) -> tuple[
    list[tuple[int, LayerSpec, tuple[tuple[int, int], ...], tuple[int, int, int, int], int]],
    Decimal,
]:
    if _WORKER_RAW_POLYGONS is None or _WORKER_SELECTED_LAYERS is None or _WORKER_FAST_SCALE is None:
        raise RuntimeError("fast extraction worker globals are not initialized")
    start, stop = chunk
    return _extract_polygon_records_fast_from_range(
        _WORKER_RAW_POLYGONS,
        _WORKER_SELECTED_LAYERS,
        _WORKER_FAST_SCALE,
        start,
        stop,
    )


def _extract_polygon_records_fast_from_range(
    raw_polygons: list[gdstk.Polygon],
    selected_layers: set[LayerSpec],
    scale: int,
    start: int,
    stop: int,
) -> tuple[
    list[tuple[int, LayerSpec, tuple[tuple[int, int], ...], tuple[int, int, int, int], int]],
    Decimal,
]:
    records = []
    max_error = 0.0
    float_scale = float(scale)
    for source_id in range(start, stop):
        polygon = raw_polygons[source_id]
        spec = LayerSpec(polygon.layer, polygon.datatype)
        if spec not in selected_layers:
            continue
        points = np.asarray(polygon.points, dtype=np.float64)
        if points.size == 0:
            continue
        scaled = points * float_scale
        snapped = _round_half_away_from_zero(scaled)
        if snapped.size and np.max(np.abs(snapped)) > DEFAULT_COORDINATE_SAFETY_LIMIT:
            raise OverflowError("coordinate exceeds configured safety limit")
        max_error = max(max_error, float(np.max(np.abs(scaled - snapped))))
        snapped_points = tuple((int(x), int(y)) for x, y in snapped.astype(np.int64, copy=False))
        normalized = normalize_polygon_points(snapped_points)
        if not normalized:
            continue
        records.append((source_id, spec, normalized, polygon_bbox(normalized), polygon_flags(normalized)))
    return records, Decimal(str(max_error))


def _round_half_away_from_zero(values: np.ndarray) -> np.ndarray:
    return np.copysign(np.floor(np.abs(values) + 0.5), values)


def _resolve_extract_worker_count(raw_polygon_count: int) -> int:
    if raw_polygon_count < _parallel_min_polygons():
        return 1
    return max(1, os.cpu_count() or 1)


def _parallel_min_polygons() -> int:
    try:
        value = int(
            get_environment(
                "GDSDIFF_PARALLEL_MIN_POLYGONS",
                "GDS_GPU_COMPARE_PARALLEL_MIN_POLYGONS",
                "",
            )
            or ""
        )
    except ValueError:
        return 30_000
    return value if value > 0 else 30_000


def _extract_polygon_records_serial(
    raw_polygons: list[gdstk.Polygon],
    selected_layers: set[LayerSpec],
    grid: Decimal,
    unit: Decimal,
) -> tuple[
    list[tuple[int, LayerSpec, tuple[tuple[int, int], ...], tuple[int, int, int, int], int]],
    Decimal,
]:
    return _extract_polygon_records_from_range(raw_polygons, selected_layers, grid, unit, 0, len(raw_polygons))


def _extract_polygon_records_worker(
    chunk: tuple[int, int],
) -> tuple[
    list[tuple[int, LayerSpec, tuple[tuple[int, int], ...], tuple[int, int, int, int], int]],
    Decimal,
]:
    if (
        _WORKER_RAW_POLYGONS is None
        or _WORKER_SELECTED_LAYERS is None
        or _WORKER_GRID is None
        or _WORKER_UNIT is None
    ):
        raise RuntimeError("extraction worker globals are not initialized")
    start, stop = chunk
    return _extract_polygon_records_from_range(
        _WORKER_RAW_POLYGONS,
        _WORKER_SELECTED_LAYERS,
        _WORKER_GRID,
        _WORKER_UNIT,
        start,
        stop,
    )


def _extract_polygon_records_from_range(
    raw_polygons: list[gdstk.Polygon],
    selected_layers: set[LayerSpec],
    grid: Decimal,
    unit: Decimal,
    start: int,
    stop: int,
) -> tuple[
    list[tuple[int, LayerSpec, tuple[tuple[int, int], ...], tuple[int, int, int, int], int]],
    Decimal,
]:
    records = []
    max_error = Decimal(0)
    for source_id in range(start, stop):
        polygon = raw_polygons[source_id]
        spec = LayerSpec(polygon.layer, polygon.datatype)
        if spec not in selected_layers:
            continue
        snapped_points: list[tuple[int, int]] = []
        for point in polygon.points:
            x_physical = decimal_from_number(float(point[0])) * unit
            y_physical = decimal_from_number(float(point[1])) * unit
            x = snap_to_grid(x_physical, grid)
            y = snap_to_grid(y_physical, grid)
            max_error = max(max_error, abs(x_physical / grid - Decimal(x)), abs(y_physical / grid - Decimal(y)))
            snapped_points.append((x, y))
        normalized = normalize_polygon_points(snapped_points)
        if not normalized:
            continue
        records.append((source_id, spec, normalized, polygon_bbox(normalized), polygon_flags(normalized)))
    return records, max_error
