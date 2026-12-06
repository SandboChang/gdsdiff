"""Cell-local GDSTK normalization for input outside the integer native reader."""
from __future__ import annotations

from array import array
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import gdstk
import numpy as np

from .backends.cuda_exact import (
    CudaExactDiffError, FileEvidence, _JoinedEvidence, _host_work_limit, run_cuda_resident_diff,
)
from ._recovery_worker import run_cpu_recovery
from .config import LayerSpec
from .extract import _extract_polygon_records_fast_from_range, _extract_polygon_records_serial, _fast_integer_snap_scale
from .gds_metadata import GdsMetadata, decimal_from_number
from .geometry import LayerTable, PolygonBuffer
from .grid import resolve_comparison_grid
from .inventory import select_top_cell
from .semantics import PathPolicy


class _HostAdmission:
    def __init__(self, limit: int):
        self.limit = limit
        self.planned = 0

    def require(self, size: int, stage: str) -> None:
        self.planned = max(self.planned, size)
        if size > self.limit:
            raise CudaExactDiffError(
                f"{stage} exceeds host memory budget ({size} bytes planned, {self.limit} bytes available)",
                {"host_memory": {"limit_bytes": self.limit, "planned_peak_bytes": self.planned,
                                 "rejected_bytes": size, "rejected_stage": stage}},
            )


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


@dataclass
class _Source:
    library: gdstk.Library
    metadata: GdsMetadata

    @classmethod
    def read(cls, path):
        lib = gdstk.read_gds(str(path))
        return cls(lib, GdsMetadata(path, decimal_from_number(lib.unit), decimal_from_number(lib.precision),
                                    len(lib.cells), tuple(cell.name for cell in lib.top_level())))


def _reachable_layers(top, path_policy):
    visited, visiting, layers = set(), set(), set()

    def visit(cell):
        if cell.name in visiting:
            raise ValueError(f"hierarchy cycle detected at cell {cell.name!r}")
        if cell.name in visited:
            return
        visiting.add(cell.name)
        for polygon in cell.polygons:
            layers.add(LayerSpec(polygon.layer, polygon.datatype))
        for path in cell.paths:
            if path_policy == PathPolicy.REJECT:
                raise ValueError("selected geometry contains paths and path_policy='reject'")
            layers.update(LayerSpec(a, b) for a, b in zip(path.layers, path.datatypes))
        for ref in cell.references:
            if isinstance(ref.cell, gdstk.Cell):
                visit(ref.cell)
        visiting.remove(cell.name)
        visited.add(cell.name)

    visit(top)
    return layers


def _pack(top, layer, unit, grid, admission, already_reserved):
    scale = _fast_integer_snap_scale(unit, grid)
    chosen = {layer}
    vertices, offsets, boxes, flags = array("q"), array("Q", [0]), array("q"), array("I")
    error = 0
    raw_count = 0
    for polygon, transforms in _placed_polygons(top, layer):
        raw_count += 1
        # GDSTK and Python use transient arrays while transforming/snapping
        # one element; account for them before copying the element.
        estimated = len(vertices) * 8 + len(offsets) * 64 + polygon.size * 256
        admission.require(already_reserved + 2 * estimated, "GDSTK normalization batch")
        if transforms:
            polygon = polygon.copy()
            for transform in transforms:
                polygon.transform(*transform)
        if scale is not None:
            rows, snap_error = _extract_polygon_records_fast_from_range([polygon], chosen, scale, 0, 1)
        else:
            rows, snap_error = _extract_polygon_records_serial([polygon], chosen, grid, unit)
        error = max(error, snap_error)
        if not rows:
            continue
        _, _, points, bbox, flag = rows[0]
        vertices.extend(chain.from_iterable(points))
        offsets.append(len(vertices) // 2)
        boxes.extend(bbox)
        flags.append(flag)
    count = len(flags)
    admission.require(already_reserved + 2 * (len(vertices) * 8 + len(offsets) * 64), "GDSTK packed layer")
    return PolygonBuffer(
        vertices_xy=np.frombuffer(vertices, dtype=np.int64).reshape((-1, 2)),
        polygon_offsets=np.frombuffer(offsets, dtype=np.uint64),
        layer_ids=np.zeros(count, dtype=np.uint32),
        bboxes=np.frombuffer(boxes, dtype=np.int64).reshape((-1, 4)),
        flags=np.frombuffer(flags, dtype=np.uint32),
        source_ids=np.arange(count, dtype=np.uint64),
        layer_table=LayerTable((layer,) if count else ()),
    ), raw_count, error


def _packed_size(buffer):
    return sum(getattr(buffer, name).nbytes for name in
               ("vertices_xy", "polygon_offsets", "layer_ids", "bboxes", "flags", "source_ids"))


_ARRAYS = ("vertices_xy", "polygon_offsets", "layer_ids", "bboxes", "flags", "source_ids")


def _write_compatible_inputs(config, root: Path, limit: int):
    admission = _HostAdmission(limit)
    # GDSTK owns its cell-local allocations. Reserve conservatively before
    # loading them; expanded placements and path copies are never stored here.
    library_reserve = 65536 + 16 * (config.old_path.stat().st_size + config.new_path.stat().st_size)
    admission.require(library_reserve, "GDSTK cell-local inputs")
    start = perf_counter()
    old, new = _Source.read(config.old_path), _Source.read(config.new_path)
    old_top, new_top = config.old_top or config.top, config.new_top or config.top
    if old_top is None and new_top is None:
        common = set(old.metadata.top_names) & set(new.metadata.top_names)
        if len(common) == 1:
            old_top = new_top = next(iter(common))
    a, b = select_top_cell(old.library, top_name=old_top), select_top_cell(new.library, top_name=new_top)
    if config.require_top_name_match and a.name != b.name:
        raise ValueError("selected top names differ")
    grid = resolve_comparison_grid(old.metadata, new.metadata, dbu=config.dbu, precision=config.precision).grid.meters_per_dbu
    discovered = _reachable_layers(a, config.path_policy) | _reachable_layers(b, config.path_policy)
    if config.layers != "all":
        discovered &= set(config.layers)
    parse = perf_counter() - start

    counts, totals, raw, errors = {}, [0, 0], [0, 0], [0, 0]
    retained = 0
    layers = tuple(sorted(discovered)) or (LayerSpec(0, 0),)
    for layer in layers:
        start = perf_counter()
        already_reserved = library_reserve
        p, p_raw, p_error = _pack(a, layer, old.metadata.unit_m, grid, admission, already_reserved)
        q, q_raw, q_error = _pack(b, layer, new.metadata.unit_m, grid, admission, already_reserved + 2 * _packed_size(p))
        parse += perf_counter() - start
        admission.require(already_reserved + 2 * (_packed_size(p) + _packed_size(q)), "GDSTK compatibility buffers")
        if p.polygon_count or q.polygon_count:
            counts[layer] = p.polygon_count, q.polygon_count
        for i, (buf, n, e) in enumerate(((p, p_raw, p_error), (q, q_raw, q_error))):
            totals[i] += buf.vertex_count
            raw[i] += n
            errors[i] = max(errors[i], e)
        del buf
        for side, buf in enumerate((p, q)):
            for name in _ARRAYS:
                array_view = getattr(buf, name)
                retained += array_view.nbytes + 4096
                admission.require(retained, "GDSTK packed transfer")
                np.save(root / f"{layer.layer}-{layer.datatype}-{side}-{name}.npy", array_view, allow_pickle=False)
        del p, q, buf, array_view
    if config.layers != "all" and not config.allow_empty_selected_layer:
        absent = set(config.layers) - set(counts)
        if absent:
            raise ValueError(f"selected layer(s) absent in both inputs: {', '.join(str(x) for x in sorted(absent))}")

    return layers, a.name, b.name, counts, tuple(totals), parse, (old.metadata, new.metadata), tuple(raw), tuple(errors), admission.planned


def _read_compatible_layer(root, layer, side, count):
    packed = {name: np.load(root / f"{layer.layer}-{layer.datatype}-{side}-{name}.npy", mmap_mode="r", allow_pickle=False)
              for name in _ARRAYS}
    return PolygonBuffer(**packed, layer_table=LayerTable((layer,) if count else ()))


@contextmanager
def run_cuda_compat_diff(config, *, diff_gds: bool):
    if config.path_policy == PathPolicy.REPORT_ONLY:
        raise ValueError("report-only path policy cannot produce a passing extraction")
    limit = _host_work_limit(config.memory_budget_bytes)
    with TemporaryDirectory(prefix="gdsdiff-compat-") as directory:
        root = Path(directory)
        layers, old, new, counts, totals, parse, meta, raw, errors, planned = run_cpu_recovery(
            _write_compatible_inputs, config, root, limit, limit=limit,
        )
        admission = _HostAdmission(limit)
        builder = _JoinedEvidence(limit, admission.require)
        for layer in layers:
            before, after = counts.get(layer, (0, 0))
            p, q = (_read_compatible_layer(root, layer, side, count) for side, count in enumerate((before, after)))
            reserved = _packed_size(p) + _packed_size(q)
            admission.require(reserved + builder.size + 1, "mapped GDSTK compatibility buffers")
            with run_cuda_resident_diff(
                p, q, config.allowed_regions, memory_budget_bytes=config.memory_budget_bytes, total_budget=True,
                diff_gds=diff_gds, host_limit=limit - reserved - builder.size,
            ) as evidence:
                del p, q
                builder.append(evidence, reserved)
        evidence = builder.finish(max(planned, admission.planned))
        yield FileEvidence(evidence, old, new, counts, totals, parse), meta, raw, errors
