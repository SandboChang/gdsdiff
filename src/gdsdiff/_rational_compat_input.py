"""Bounded normalization of non-native input; all comparison stays on CUDA."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import gdstk

from ._cuda_compat_input import _HostAdmission, _Source, _reachable_layers
from ._recovery_worker import run_cpu_recovery
from ._temp_storage import disk_temp_directory
from .backends.cuda_exact import CudaInputNeedsGdstk, _COMPAT_SPILL_LIMIT, _host_work_limit, run_cuda_file_diff
from .extract import (
    _extract_polygon_records_fast_from_range, _extract_polygon_records_serial, _fast_integer_snap_scale, _placed_polygons,
)
from .grid import resolve_comparison_grid
from .inventory import select_top_cell
from .semantics import PathPolicy

_TOP = "GDSDIFF_NORMALIZED"
_CELL_VERTICES = 1 << 16


def _stamp(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _write_side(source, top, layers, grid, target, admission, reserved, disk_room):
    library_top = gdstk.Cell(_TOP)
    scale = _fast_integer_snap_scale(source.metadata.unit_m, grid)
    serial, count, predicted = 0, 0, 4096
    chunk = gdstk.Cell("N0")
    writer = gdstk.GdsWriter(target, unit=1, precision=1, max_points=8190)

    def flush():
        nonlocal serial, count, chunk
        if not count:
            return
        writer.write(chunk)
        library_top.add(gdstk.Reference(chunk.name))
        serial += 1
        chunk = gdstk.Cell(f"N{serial}")
        count = 0

    error = 0
    try:
        for layer in layers:
            for polygon, transforms in _placed_polygons(top, layer):
                admission.require(reserved + 512 * (polygon.size + count) + (serial+1)*256,
                                  "rational compatibility normalization window")
                if transforms:
                    polygon = polygon.copy()
                    for transform in transforms:
                        polygon.transform(*transform)
                if scale is None:
                    rows, snap = _extract_polygon_records_serial([polygon], {layer}, grid, source.metadata.unit_m)
                else:
                    rows, snap = _extract_polygon_records_fast_from_range([polygon], {layer}, scale, 0, 1)
                error = max(error, snap)
                if not rows:
                    continue
                _, _, points, bounds, _ = rows[0]
                if len(points) > 8190 or not all(-(1<<31) <= c < (1<<31) for c in bounds):
                    raise CudaInputNeedsGdstk("normalized polygon exceeds the exact GDS boundary record range", {})
                predicted += 8 * len(points) + 256
                if predicted > disk_room:
                    raise CudaInputNeedsGdstk("rational compatibility inputs exceed the private disk allowance", {})
                if count + len(points) > _CELL_VERTICES:
                    flush()
                chunk.add(gdstk.Polygon(points, layer=layer.layer, datatype=layer.datatype))
                count += len(points)
        flush()
        writer.write(library_top)
    finally:
        writer.close()
    return predicted, str(error)


def _prepare(config, root, limit):
    old_path, new_path = config.old_path, config.new_path
    before = _stamp(old_path), _stamp(new_path)
    reserved = 65536 + 16 * sum(row[2] for row in before)
    admission = _HostAdmission(limit)
    admission.require(reserved, "rational GDSTK cell-local inputs")
    old, new = _Source.read(old_path), _Source.read(new_path)
    a_name, b_name = config.old_top or config.top, config.new_top or config.top
    if a_name is None and b_name is None:
        common = set(old.metadata.top_names) & set(new.metadata.top_names)
        if len(common) == 1:
            a_name = b_name = next(iter(common))
    a, b = select_top_cell(old.library, top_name=a_name), select_top_cell(new.library, top_name=b_name)
    if config.require_top_name_match and a.name != b.name:
        raise ValueError("selected top names differ")
    layers = _reachable_layers(a, config.path_policy) | _reachable_layers(b, config.path_policy)
    if config.layers != "all":
        layers &= set(config.layers)
    grid = resolve_comparison_grid(old.metadata,new.metadata,dbu=config.dbu,precision=config.precision).grid.meters_per_dbu
    ordered = tuple(sorted(layers))
    spent, e1 = _write_side(old,a,ordered,grid,root / "old.gds",admission,reserved,_COMPAT_SPILL_LIMIT)
    added, e2 = _write_side(new,b,ordered,grid,root / "new.gds",admission,reserved,_COMPAT_SPILL_LIMIT-spent)
    if (_stamp(old_path), _stamp(new_path)) != before:
        raise ValueError("GDS input changed during rational normalization")
    return (a.name,b.name), (e1,e2), admission.planned, spent+added, before


@contextmanager
def run_rational_compatible_diff(config):
    if config.path_policy == PathPolicy.REPORT_ONLY:
        raise CudaInputNeedsGdstk("report-only path policy cannot produce complete coverage", {})
    limit = _host_work_limit(config.memory_budget_bytes)
    with TemporaryDirectory(prefix="gdsdiff-rational-compat-",dir=disk_temp_directory()) as directory:
        root = Path(directory)
        tops, snap, planned, disk, stamp = run_cpu_recovery(_prepare,config,root,limit,limit=limit)
        normalized = replace(config,old_path=root / "old.gds",new_path=root / "new.gds",top=_TOP,old_top=None,new_top=None)
        with run_cuda_file_diff(normalized,rational=True) as packet:
            if (_stamp(config.old_path), _stamp(config.new_path)) != stamp:
                raise ValueError("GDS input changed during rational comparison")
            packet.evidence.stats["compatibility_input"] = {"planned_host_bytes":planned,"disk_bytes_upper_bound":disk,
                                                             "max_snap_error_dbu":snap}
            yield replace(packet,old_top=tops[0],new_top=tops[1])
