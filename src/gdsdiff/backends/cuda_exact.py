from __future__ import annotations

import ctypes as C
import os
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..native_cache import content_addressed_library_path, ensure_cached_native_library
from .cuda_ctypes import CudaCtypesUnavailable, _cuda_build_key, _source_path

if TYPE_CHECKING:
    from ..config import AllowedRegion, LayerSpec
    from ..exact_oracle import DiffFragment
    from ..geometry import PolygonBuffer


class _Point(C.Structure):
    _fields_ = [("x", C.c_int64), ("y", C.c_int64)]


class _Box(C.Structure):
    _fields_ = [("x0", C.c_int64), ("y0", C.c_int64), ("x1", C.c_int64), ("y1", C.c_int64)]

    def tuple(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x1, self.y1


class _Row(C.Structure):
    _fields_ = [
        ("box", _Box), ("twice_area_low", C.c_uint64), ("twice_area_high", C.c_int64),
        ("vertex_offset", C.c_uint), ("vertex_count", C.c_uint), ("task", C.c_uint), ("kind", C.c_uint),
    ]

    @property
    def twice_area(self) -> int:
        return (self.twice_area_high << 64) | self.twice_area_low


class _Counts(C.Structure):
    _fields_ = [("vertices", C.c_uint), ("rows", C.c_uint), ("holes", C.c_uint)]


class _SweepTask(C.Structure):
    _fields_ = [
        ("origin", _Point), ("first", C.c_uint), ("mid", C.c_uint), ("end", C.c_uint),
        ("kind", C.c_uint), ("operation", C.c_int),
    ]


class _SweepResult(C.Structure):
    _fields_ = [("counts", _Counts), ("rows", C.POINTER(_Row)), ("points", C.POINTER(_Point))]


class _PolygonInput(C.Structure):
    _fields_ = [
        ("points", C.POINTER(_Point)), ("offsets", C.POINTER(C.c_uint64)), ("layers", C.POINTER(C.c_uint)),
        ("boxes", C.POINTER(_Box)), ("layer_map", C.POINTER(C.c_uint)),
        ("polygon_count", C.c_uint), ("local_layer_count", C.c_uint), ("point_count", C.c_uint64),
    ]


class _Allowance(C.Structure):
    _fields_ = [("box", _Box), ("layer", C.c_uint), ("directions", C.c_uint), ("whole_layer", C.c_uint),
                ("halo", C.c_uint64)]


class _ResidentStats(C.Structure):
    _fields_ = [
        *((name, C.c_double) for name in ("input_s", "inventory_s", "context_s", "coverage_s", "policy_s",
                                          "gds_s", "download_s", "cleanup_s")),
        ("input_bytes", C.c_uint64),
        *((name, C.c_uint) for name in ("changed_records", "hash_collisions", "swept_layers", "coverage_tasks", "coverage_batches",
                                        "context_groups", "context_records", "sparse_decline",
                                        "policy_tasks", "holes", "invalid_task", "status")),
    ]

    def to_dict(self) -> dict[str, int | float]:
        return {name: getattr(self, name) for name, _ in self._fields_}


class _ResidentResult(C.Structure):
    _fields_ = [("coverage", _SweepResult), ("policy", _SweepResult), ("inventory", _SweepResult),
                ("gds", _SweepResult), ("stats", _ResidentStats)]


class CudaExactDiffError(CudaCtypesUnavailable):
    def __init__(self, message: str, stats: dict[str, int | float]):
        super().__init__(message)
        self.stats = stats


@dataclass(frozen=True)
class ResidentEvidence:
    layers: tuple[LayerSpec, ...]
    result: _ResidentResult

    @property
    def changed_count(self) -> int:
        return self.result.inventory.counts.rows

    @property
    def stats(self) -> dict[str, int | float]:
        return self.result.stats.to_dict()

    def geometry(self, packet: _SweepResult) -> Iterator[tuple[LayerSpec, int, DiffFragment]]:
        from ..exact_oracle import DiffFragment

        count = packet.counts.vertices
        vertices = (
            np.ctypeslib.as_array(C.cast(packet.points, C.POINTER(C.c_int64)), shape=(count * 2,)).reshape(-1, 2)
            if count else np.empty((0, 2), dtype=np.int64)
        )
        for i in range(packet.counts.rows):
            row = packet.rows[i]
            start, end = row.vertex_offset, row.vertex_offset + row.vertex_count
            polygon = tuple(map(tuple, vertices[start:end].tolist()))
            yield self.layers[row.task], row.kind, DiffFragment(polygon, row.box.tuple(), row.twice_area)

    def write_inventory(self, markdown: Path, sidecar: Path, preview: int) -> None:
        if not self.changed_count:
            return
        lib = _library()
        layers = np.asarray([(layer.layer, layer.datatype) for layer in self.layers], dtype=np.uint32)
        status = lib.gds_cuda_exact_write_inventory(
            C.byref(self.result.inventory), layers.ctypes.data_as(C.POINTER(C.c_uint)), preview,
            os.fsencode(markdown), os.fsencode(sidecar),
        )
        if status:
            error = lib.gds_cuda_exact_last_error()
            raise CudaExactDiffError(error.decode("utf-8") if error else "unable to write packed CUDA inventory", self.stats)


@contextmanager
def run_cuda_resident_diff(
    old: PolygonBuffer, new: PolygonBuffer, allowed_regions: tuple[AllowedRegion, ...] = (),
    *, memory_budget_bytes: int | None = None, diff_gds: bool = False,
) -> Iterator[ResidentEvidence]:
    from ..semantics import DifferenceDirection

    layers = tuple(sorted(set(old.layer_table.layers) | set(new.layer_table.layers)))
    indices = {layer: i for i, layer in enumerate(layers)}
    # The packed parser already emits contiguous DBU arrays. Keep their NumPy
    # owners alive for the native call, including the tiny layer translations.
    def input_view(buffer: PolygonBuffer) -> _PolygonInput:
        point = np.ascontiguousarray(buffer.vertices_xy)
        offsets = np.ascontiguousarray(buffer.polygon_offsets)
        ids = np.ascontiguousarray(buffer.layer_ids)
        boxes = np.ascontiguousarray(buffer.bboxes)
        layer_map = np.asarray([indices[layer] for layer in buffer.layer_table.layers], dtype=np.uint32)
        return _PolygonInput(
            point.ctypes.data_as(C.POINTER(_Point)), offsets.ctypes.data_as(C.POINTER(C.c_uint64)),
            ids.ctypes.data_as(C.POINTER(C.c_uint)), boxes.ctypes.data_as(C.POINTER(_Box)),
            layer_map.ctypes.data_as(C.POINTER(C.c_uint)), len(ids), len(layer_map), len(point),
        )

    masks = []
    for region in allowed_regions:
        bits = {DifferenceDirection.ADDITION: 2, DifferenceDirection.REMOVAL: 1}.get(region.direction, 3)
        box = region.bbox if region.bbox is not None else (0, 0, 0, 0)
        if any(not -(1 << 63) <= v < (1 << 63) for v in box) or region.halo_dbu >= (1 << 64):
            raise CudaExactDiffError("allowance exceeds packed DBU range", {})
        for layer in region.layers:
            if layer in indices:
                masks.append(_Allowance(_Box(*box), indices[layer], bits, int(region.whole_layer), region.halo_dbu))
    native_masks = (_Allowance * len(masks))(*masks)
    a, b = input_view(old), input_view(new)
    result = _ResidentResult()
    library = _library()
    try:
        status = library.gds_cuda_exact_diff(C.byref(a), C.byref(b), len(layers), native_masks, len(masks),
                                            memory_budget_bytes or 0, int(diff_gds), C.byref(result))
        if status:
            message = library.gds_cuda_exact_last_error()
            raise CudaExactDiffError(message.decode("utf-8") if message else "CUDA exact diff failed", result.stats.to_dict())
        yield ResidentEvidence(layers, result)
    finally:
        library.gds_cuda_exact_release_result(C.byref(result))


@dataclass(frozen=True)
class SweepTask:
    old: Sequence[Sequence[tuple[int, int]]]
    new: Sequence[Sequence[tuple[int, int]]]
    origin: tuple[int, int]
    intersection: bool = False


@dataclass(frozen=True)
class SweepEvidence:
    tasks: tuple[tuple[DiffFragment, ...], ...]
    statuses: tuple[int, ...]
    holes: int


def cuda_exact_available() -> bool:
    try:
        return bool(_library().gds_cuda_exact_available())
    except (CudaCtypesUnavailable, OSError):
        return False


def run_cuda_sweep_tasks(
    tasks: Sequence[SweepTask], *, scratch_bytes_per_vertex: int = 1024, max_output_vertices: int | None = None,
) -> SweepEvidence:
    """Qualify raw CUDA Boolean results; comparison code uses resident buffers."""
    from ..exact_oracle import DiffFragment

    if not tasks:
        return SweepEvidence((), (), 0)
    points = []
    offsets = [0]
    native_tasks = (_SweepTask * len(tasks))()
    for i, task in enumerate(tasks):
        first = len(offsets) - 1
        for polygon in (*task.old, *task.new):
            points.extend(polygon)
            offsets.append(len(points))
        native_tasks[i] = _SweepTask(
            _Point(*task.origin), first, first + len(task.old), len(offsets) - 1, 0, 0 if task.intersection else 2,
        )
    xy = np.array(points, dtype=np.int64).reshape(-1, 2)
    offsets = np.array(offsets, dtype=np.uint32)
    statuses = (C.c_uint * len(tasks))()
    result = _SweepResult()
    library = _library()
    status = library.gds_cuda_exact_sweep(
        xy.ctypes.data_as(C.POINTER(_Point)), len(xy), offsets.ctypes.data_as(C.POINTER(C.c_uint)), len(offsets) - 1,
        native_tasks, len(tasks), scratch_bytes_per_vertex,
        max_output_vertices if max_output_vertices is not None else len(xy) * 16,
        len(xy) * 4, statuses, C.byref(result),
    )
    try:
        if status:
            message = library.gds_cuda_exact_last_error()
            raise CudaCtypesUnavailable(message.decode("utf-8") if message else "CUDA exact sweep failed")
        fragments: list[list[DiffFragment]] = [[] for _ in tasks]
        for i in range(result.counts.rows):
            row = result.rows[i]
            polygon = tuple((p.x, p.y) for p in result.points[row.vertex_offset:row.vertex_offset + row.vertex_count])
            fragments[row.task].append(DiffFragment(polygon, row.box.tuple(), row.twice_area))
        return SweepEvidence(tuple(map(tuple, fragments)), tuple(statuses), result.counts.holes)
    finally:
        library.gds_cuda_exact_free_sweep(C.byref(result))


def _build_contract() -> tuple[tuple[str, ...], tuple[Path, ...]]:
    command = _cuda_build_key()
    flags = (*[part for part in command if not part.startswith("NVCC_")],
             "--fmad=false", "--extended-lambda", "-Xcompiler=-pthread")
    source_dir = _source_path().parent
    sources = tuple(source_dir / name for name in (
        "cuda_exact.cu", "cuda_exact_geometry.cuh", "cuda_exact_records.cuh", "cuda_exact_context.cuh",
        "cuda_orthogonal.cuh", "cuda_clipper.cuh", "cuda_clipper_workspace.cuh", "cuda_exact_artifacts.hpp",
        "cuda_exact_fracture.cuh",
    ))
    return flags, sources


def prepared_cuda_exact_library_path() -> Path:
    flags, sources = _build_contract()
    return content_addressed_library_path("_gds_compare_cuda_exact.so", sources=sources, build_key=flags)


@lru_cache(maxsize=1)
def _library() -> C.CDLL:
    flags, sources = _build_contract()

    def build(path: Path) -> None:
        # The unchecked CUDA tools can accept custom NVCC options. This
        # comparison depends on the pinned sweep's rounding and no FMA.
        env = {key: value for key, value in os.environ.items() if key not in {"NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"}}
        completed = subprocess.run(
            [*flags, str(sources[0]), "-o", str(path)], check=False, text=True, capture_output=True, env=env,
        )
        if completed.returncode:
            raise CudaCtypesUnavailable((completed.stderr or completed.stdout).strip() or "nvcc failed")

    path = ensure_cached_native_library(
        "_gds_compare_cuda_exact.so",
        sources=sources,
        build_key=flags,
        builder=build,
    )
    library = C.CDLL(str(path))
    library.gds_cuda_exact_available.argtypes = []
    library.gds_cuda_exact_available.restype = C.c_int
    library.gds_cuda_exact_last_error.argtypes = []
    library.gds_cuda_exact_last_error.restype = C.c_char_p
    library.gds_cuda_exact_free_sweep.argtypes = [C.POINTER(_SweepResult)]
    library.gds_cuda_exact_free_sweep.restype = None
    library.gds_cuda_exact_sweep.argtypes = [
        C.POINTER(_Point), C.c_uint, C.POINTER(C.c_uint), C.c_uint, C.POINTER(_SweepTask), C.c_uint,
        C.c_uint, C.c_uint, C.c_uint, C.POINTER(C.c_uint), C.POINTER(_SweepResult),
    ]
    library.gds_cuda_exact_sweep.restype = C.c_int
    library.gds_cuda_exact_diff.argtypes = [
        C.POINTER(_PolygonInput), C.POINTER(_PolygonInput), C.c_uint, C.POINTER(_Allowance), C.c_uint,
        C.c_uint64, C.c_uint, C.POINTER(_ResidentResult),
    ]
    library.gds_cuda_exact_diff.restype = C.c_int
    library.gds_cuda_exact_release_result.argtypes = [C.POINTER(_ResidentResult)]
    library.gds_cuda_exact_release_result.restype = None
    library.gds_cuda_exact_write_inventory.argtypes = [
        C.POINTER(_SweepResult), C.POINTER(C.c_uint), C.c_uint, C.c_char_p, C.c_char_p,
    ]
    library.gds_cuda_exact_write_inventory.restype = C.c_int
    return library
