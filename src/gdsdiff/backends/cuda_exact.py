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
    from ..config import AllowedRegion, CompareConfig, LayerSpec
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


class _MemoryStats(C.Structure):
    _fields_ = [
        *((name, C.c_uint64) for name in ("limit", "planned_peak", "allocated_total", "peak_live", "live",
                                         "rejected_bytes")),
        ("rejected_stage", C.c_uint),
    ]

    def to_dict(self) -> dict[str, int]:
        return {f"{name}_bytes" if name not in {"rejected_stage", "rejected_bytes"} else name: getattr(self, name)
                for name, _ in self._fields_}


class _RecoveryScope(C.Structure):
    _fields_ = [("box", _Box), ("vertices", C.c_uint64), ("workspace", C.c_uint64),
                *((name, C.c_uint) for name in ("records", "layer", "direction", "reason"))]

    def to_dict(self):
        if not self.reason:
            return None
        return {"bbox_dbu": self.box.tuple(), "vertices": self.vertices, "workspace_bytes": self.workspace,
                "records": self.records, "layer_index": self.layer,
                "direction": ("before-only", "after-only")[self.direction] if self.direction < 2 else None,
                "reason_code": self.reason}


class _ResidentStats(C.Structure):
    _fields_ = [
        *((name, C.c_double) for name in ("input_s", "inventory_s", "context_s", "coverage_s", "policy_s",
                                          "gds_s", "download_s", "cleanup_s")),
        ("input_bytes", C.c_uint64),
        *((name, C.c_uint) for name in ("changed_records", "hash_collisions", "swept_layers", "coverage_tasks", "coverage_batches",
                                        "context_groups", "context_records", "sparse_decline",
                                        "policy_tasks", "holes", "invalid_task", "status", "orthogonal_groups",
                                        "diagonal_groups", "mixed_diagonal_groups", "policy_contained",
                                        "cleanup_status", "sensitive_layers")),
        *((name, C.c_uint64) for name in ("paired_cells", "paired_shapes", "proof_batches",
                                         "replay_bands", "replay_identical_bands", "replay_largest_vertices",
                                         "replay_largest_workspace", "sparse_declined_groups", "sparse_fractional_groups")),
        ("sparse_witness", _RecoveryScope), ("replay_failure", _RecoveryScope),
        ("device_memory", _MemoryStats), ("host_memory", _MemoryStats),
    ]

    def to_dict(self, *, layer_keys=False, layers=()) -> dict[str, object]:
        result = {name: getattr(self, name).to_dict() if kind in {_MemoryStats, _RecoveryScope} else getattr(self, name)
                  for name, kind in self._fields_}
        for field in ("sparse_witness", "replay_failure"):
            if scope := result[field]:
                reasons = (
                    ("ok", "invalid-input", "split-budget", "arc-budget", "diagonal", "off-grid",
                     "boundary-topology", "winding", "hole-bridge", "fractional-crossing")
                    if field == "sparse_witness" else
                    ("ok", "workspace-exhausted", "coordinate-range", "invalid-sweep", "hole-link", "output-exhausted")
                )
                code = scope["reason_code"]
                scope["reason"] = reasons[code] if code < len(reasons) else "unknown"
                index = scope["layer_index"]
                if layer_keys:
                    scope.update(layer=index >> 16, datatype=index & 0xffff)
                    del scope["layer_index"]
                elif index < len(layers):
                    scope.update(layer=layers[index].layer, datatype=layers[index].datatype)
        return result


class _ResidentResult(C.Structure):
    _fields_ = [("coverage", _SweepResult), ("policy", _SweepResult), ("inventory", _SweepResult),
                ("gds", _SweepResult), ("stats", _ResidentStats)]


class _LayerInventory(C.Structure):
    _fields_ = [*((name, C.c_uint64) for name in ("old_count", "old_vertices", "new_count", "new_vertices")),
                ("key", C.c_uint)]


class _FileResult(C.Structure):
    _fields_ = [("geometry", _ResidentResult), ("layers", C.POINTER(_LayerInventory)), ("old_top", C.c_char_p),
                ("new_top", C.c_char_p), ("layer_count", C.c_uint), ("ingest_s", C.c_double)]


class CudaExactDiffError(CudaCtypesUnavailable):
    def __init__(self, message: str, stats: dict[str, object]):
        super().__init__(message)
        self.stats = stats


class CudaInputNeedsGdstk(CudaExactDiffError):
    pass


class _PackedPoints(Sequence):
    """A CLI-only view; the native packet must outlive serialization."""

    __slots__ = ("_xy", "_hash")

    def __init__(self, xy):
        self._xy = xy
        self._hash = None

    def __len__(self):
        return len(self._xy)

    def __iter__(self):
        return (tuple(point) for point in self._xy.tolist())

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(map(tuple, self._xy[key].tolist()))
        return tuple(self._xy[key].tolist())

    def __lt__(self, other):
        if not isinstance(other, _PackedPoints):
            return NotImplemented
        return tuple(self) < tuple(other)

    def __eq__(self, other):
        if not isinstance(other, _PackedPoints):
            return NotImplemented
        return bool(np.array_equal(self._xy, other._xy))

    def __hash__(self):
        if self._hash is None:
            self._hash = hash(tuple(self))
        return self._hash


@dataclass(frozen=True)
class ResidentEvidence:
    layers: tuple[LayerSpec, ...]
    result: _ResidentResult
    summary_stats: dict[str, object] | None = None

    @property
    def changed_count(self) -> int:
        return self.result.inventory.counts.rows

    @property
    def stats(self) -> dict[str, object]:
        return self.summary_stats if self.summary_stats is not None else self.result.stats.to_dict(layers=self.layers)

    def geometry(self, packet: _SweepResult, *, packed: bool = False) -> Iterator[tuple[LayerSpec, int, DiffFragment]]:
        from ..exact_oracle import DiffFragment

        count = packet.counts.vertices
        vertices = (
            np.ctypeslib.as_array(C.cast(packet.points, C.POINTER(C.c_int64)), shape=(count * 2,)).reshape(-1, 2)
            if count else np.empty((0, 2), dtype=np.int64)
        )
        for i in range(packet.counts.rows):
            row = packet.rows[i]
            start, end = row.vertex_offset, row.vertex_offset + row.vertex_count
            xy = vertices[start:end]
            polygon = _PackedPoints(xy) if packed else tuple(map(tuple, xy.tolist()))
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


def _allowances(allowed_regions, indices):
    from ..semantics import DifferenceDirection

    masks = []
    for region in allowed_regions:
        bits = {DifferenceDirection.ADDITION: 2, DifferenceDirection.REMOVAL: 1}.get(region.direction, 3)
        box = region.bbox if region.bbox is not None else (0, 0, 0, 0)
        if any(not -(1 << 63) <= v < (1 << 63) for v in box) or region.halo_dbu >= (1 << 64):
            raise CudaExactDiffError("allowance exceeds packed DBU range", {})
        for layer in region.layers:
            if layer in indices:
                masks.append(_Allowance(_Box(*box), indices[layer], bits, int(region.whole_layer), region.halo_dbu))
    return (_Allowance * len(masks))(*masks)


def _available_host_bytes() -> int:
    candidates = []
    try:
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        pass
    else:
        if available >= 0:
            candidates.append(available)
    if os.path.isfile("/proc/self/cgroup"):
        try:
            data = Path("/proc/self/cgroup").read_text()
            path = next((line.split(":", 2)[-1] for line in data.splitlines() if line.startswith("0::")), None)
            if path is not None:
                root = Path("/sys/fs/cgroup")
                bound = root / path.lstrip("/")
                while bound == root or root in bound.parents:
                    limit_file = bound / "memory.max"
                    if limit_file.exists():
                        limit = limit_file.read_text().strip()
                        if limit != "max":
                            remaining = int(limit) - int((bound / "memory.current").read_text())
                            candidates.append(max(0, remaining))
                    if bound == root:
                        break
                    bound = bound.parent
        except (OSError, ValueError):
            pass
    return min(candidates, default=0)


def _host_work_limit(requested: int | None) -> int:
    free = _available_host_bytes()
    if not free:
        raise CudaExactDiffError("No bounded host allocation limit is available", {})
    usable = free - free // 8
    return min(requested, usable) if requested else usable


@dataclass(frozen=True)
class FileEvidence:
    evidence: ResidentEvidence
    old_top: str
    new_top: str
    counts: dict[LayerSpec, tuple[int, int]]
    vertex_counts: tuple[int, int]
    ingest_s: float


@contextmanager
def run_cuda_file_diff(config: CompareConfig, *, diff_gds: bool = False) -> Iterator[FileEvidence]:
    from ..config import LayerSpec

    key = lambda layer: (layer.layer << 16) | layer.datatype
    selected = () if config.layers == "all" else tuple(sorted(map(key, config.layers)))
    regions = {layer: key(layer) for region in config.allowed_regions for layer in region.layers
               if max(layer.layer, layer.datatype) <= 65535}
    native_masks = _allowances(config.allowed_regions, regions)
    keys = (C.c_uint * len(selected))(*selected)
    budget = config.memory_budget_bytes or 0
    host_limit = _host_work_limit(budget)
    result = _FileResult()
    library = _library()
    try:
        status = library.gds_cuda_exact_files(
            os.fsencode(config.old_path), os.fsencode(config.new_path),
            (config.old_top or config.top or "").encode(), (config.new_top or config.top or "").encode(),
            keys, len(keys), native_masks, len(native_masks), budget, host_limit,
            int(config.allow_empty_selected_layer), int(config.require_top_name_match), int(diff_gds), C.byref(result),
        )
        if status:
            message = library.gds_cuda_exact_last_error()
            error = CudaInputNeedsGdstk if status == 2 else CudaExactDiffError
            raise error(message.decode("utf-8") if message else "bounded CUDA comparison failed",
                        result.geometry.stats.to_dict(layer_keys=True))
        rows = tuple(result.layers[i] for i in range(result.layer_count))
        layers = tuple(LayerSpec(row.key >> 16, row.key & 0xffff) for row in rows)
        yield FileEvidence(
            ResidentEvidence(layers, result.geometry, result.geometry.stats.to_dict(layer_keys=True)),
            result.old_top.decode(), result.new_top.decode(),
            {layer: (row.old_count, row.new_count) for layer, row in zip(layers, rows, strict=True)},
            (sum(row.old_vertices for row in rows), sum(row.new_vertices for row in rows)), result.ingest_s,
        )
    finally:
        library.gds_cuda_exact_release_files(C.byref(result))


@contextmanager
def run_cuda_resident_diff(
    old: PolygonBuffer, new: PolygonBuffer, allowed_regions: tuple[AllowedRegion, ...] = (),
    *, memory_budget_bytes: int | None = None, diff_gds: bool = False, total_budget: bool = False,
    host_limit: int | None = None,
) -> Iterator[ResidentEvidence]:
    requested = memory_budget_bytes if total_budget else None
    host_limit = min(host_limit, _host_work_limit(requested)) if host_limit is not None else _host_work_limit(requested)
    if host_limit <= 0:
        raise CudaExactDiffError("No host budget remains for resident comparison", {})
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

    native_masks = _allowances(allowed_regions, indices)
    a, b = input_view(old), input_view(new)
    result = _ResidentResult()
    library = _library()
    try:
        status = library.gds_cuda_exact_diff(C.byref(a), C.byref(b), len(layers), native_masks, len(native_masks),
                                            memory_budget_bytes or 0, int(diff_gds), int(total_budget), host_limit or 0,
                                            C.byref(result))
        if status:
            message = library.gds_cuda_exact_last_error()
            raise CudaExactDiffError(message.decode("utf-8") if message else "CUDA exact diff failed",
                                     result.stats.to_dict(layers=layers))
        del a, b, old, new
        yield ResidentEvidence(layers, result)
    finally:
        library.gds_cuda_exact_release_result(C.byref(result))


_PACKETS = ("coverage", "policy", "inventory", "gds")


class _JoinedEvidence:
    """Own completed layer packets, not the normalized inputs."""

    def __init__(self, limit, admit):
        self.limit = limit
        self.admit = admit
        self.layers = []
        self.packets = {name: [] for name in _PACKETS}
        self.stats = _ResidentStats().to_dict()
        self.size = 0
        self.peak = 0

    def append(self, evidence: ResidentEvidence, reservation: int):
        layer = len(self.layers)
        self.layers.extend(evidence.layers)
        stats = evidence.stats
        for name in self.stats:
            if name == "device_memory":
                for key, value in stats[name].items():
                    if key == "allocated_total_bytes":
                        self.stats[name][key] += value
                    elif key != "limit_bytes":
                        self.stats[name][key] = max(self.stats[name][key], value)
                    else:
                        self.stats[name][key] = max(self.stats[name][key], value)
            elif name == "host_memory":
                self.peak = max(self.peak, self.size + stats[name]["peak_live_bytes"])
                self.stats[name]["allocated_total_bytes"] += stats[name]["allocated_total_bytes"]
            elif name.startswith("replay_largest_"):
                self.stats[name] = max(self.stats[name], stats[name])
            elif name in ("sparse_decline", "invalid_task", "status", "cleanup_status", "sparse_witness", "replay_failure"):
                self.stats[name] = stats[name] or self.stats[name]
            else:
                self.stats[name] += stats[name]
        for name in _PACKETS:
            packet = getattr(evidence.result, name)
            counts = packet.counts
            row_bytes, point_bytes = counts.rows * C.sizeof(_Row), counts.vertices * C.sizeof(_Point)
            if not row_bytes:
                continue
            self.admit(reservation + self.size + stats["host_memory"]["live_bytes"] + row_bytes + point_bytes,
                       "GDSTK compatibility evidence")
            rows = (_Row * counts.rows)()
            points = (_Point * counts.vertices)()
            C.memmove(rows, packet.rows, row_bytes)
            C.memmove(points, packet.points, point_bytes)
            self.packets[name].append((layer, counts.holes, rows, points))
            self.size += row_bytes + point_bytes

    def finish(self, planned: int):
        self.admit(2 * self.size, "joined CUDA evidence")
        result = _ResidentResult()
        for name, pieces in self.packets.items():
            if not pieces:
                continue
            rows = (_Row * sum(len(p[2]) for p in pieces))()
            points = (_Point * sum(len(p[3]) for p in pieces))()
            row_offset = point_offset = holes = 0
            for layer, hole_count, chunk, xy in pieces:
                C.memmove(C.byref(rows, row_offset * C.sizeof(_Row)), chunk, C.sizeof(chunk))
                C.memmove(C.byref(points, point_offset * C.sizeof(_Point)), xy, C.sizeof(xy))
                for i in range(row_offset, row_offset + len(chunk)):
                    rows[i].task += layer
                    rows[i].vertex_offset += point_offset
                row_offset += len(chunk)
                point_offset += len(xy)
                holes += hole_count
            setattr(result, name, _SweepResult(_Counts(len(points), len(rows), holes), rows, points))
        self.packets.clear()
        self.stats["host_memory"].update(
            limit_bytes=self.limit, planned_peak_bytes=max(planned, 2 * self.size),
            peak_live_bytes=max(self.peak, 2 * self.size), live_bytes=self.size,
        )
        return ResidentEvidence(tuple(self.layers), result, self.stats)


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
        "cuda_exact_fracture.cuh", "cuda_exact_hierarchy.hpp", "cuda_exact_replay.hpp",
    )) + (source_dir.parent / "gds_hierarchical_input.hpp",)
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
        C.c_uint64, C.c_uint, C.c_uint, C.c_uint64, C.POINTER(_ResidentResult),
    ]
    library.gds_cuda_exact_diff.restype = C.c_int
    library.gds_cuda_exact_files.argtypes = [
        C.c_char_p, C.c_char_p, C.c_char_p, C.c_char_p, C.POINTER(C.c_uint), C.c_uint,
        C.POINTER(_Allowance), C.c_uint, C.c_uint64, C.c_uint64, C.c_uint, C.c_uint, C.c_uint, C.POINTER(_FileResult),
    ]
    library.gds_cuda_exact_files.restype = C.c_int
    library.gds_cuda_exact_release_files.argtypes = [C.POINTER(_FileResult)]
    library.gds_cuda_exact_release_files.restype = None
    library.gds_cuda_exact_release_result.argtypes = [C.POINTER(_ResidentResult)]
    library.gds_cuda_exact_release_result.restype = None
    library.gds_cuda_exact_write_inventory.argtypes = [
        C.POINTER(_SweepResult), C.POINTER(C.c_uint), C.c_uint, C.c_char_p, C.c_char_p,
    ]
    library.gds_cuda_exact_write_inventory.restype = C.c_int
    return library
