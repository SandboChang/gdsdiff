from __future__ import annotations

import ctypes as C
import hashlib
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from operator import index
from pathlib import Path
from tempfile import TemporaryFile
from typing import TYPE_CHECKING

import numpy as np

from .._host_memory import available_host_bytes
from .._temp_storage import disk_temp_directory, read_spill_at
from ..native import cuda_devices_hidden
from ..native_cache import content_addressed_library_path, ensure_cached_native_library, run_native_compiler
from .cuda_ctypes import CudaCtypesUnavailable, _cuda_build_key, _source_path

if TYPE_CHECKING:
    from ..config import AllowedRegion, CompareConfig, LayerSpec
    from ..exact_oracle import DiffFragment
    from ..geometry import PolygonBuffer


_blocking_command_waits = ContextVar("blocking_cuda_command_waits", default=False)


@contextmanager
def _cuda_command_wait_policy():
    token = _blocking_command_waits.set(True)
    try:
        yield
    finally:
        _blocking_command_waits.reset(token)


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


class _EvidenceSpan(C.Structure):
    _fields_ = [*((name, C.c_uint64) for name in ("start", "vertices", "area_low", "area_high")),
                ("rows", C.c_uint), ("bounds", _Box)]


class _EvidencePreview(C.Structure):
    _fields_ = [*((name, C.c_uint64) for name in ("start", "low", "high")),
                ("vertices", C.c_uint), ("ordinal", C.c_uint)]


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
        ("rejected_stage", C.c_uint), ("largest_allocation", C.c_uint64), ("stage_peak", C.c_uint64 * 8),
    ]

    def to_dict(self) -> dict[str, int]:
        out = {f"{name}_bytes" if name not in {"rejected_stage", "rejected_bytes"} else name: getattr(self, name)
               for name, _ in self._fields_ if name != "stage_peak"}
        out["stage_peak_bytes"] = dict(zip(("input", "inventory", "context", "coverage", "policy", "fracture", "download"),
                                           self.stage_peak[1:]))
        return out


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
        *((name, C.c_uint64) for name in ("streamed_directions", "replay_largest_edge_pool",
                                         "replay_largest_topology_reservation", "replay_largest_topology_used",
                                         "dense_parallel_bands")),
        ("dense_band_wall_s", C.c_double),
        ("indexed_contact_vertices", C.c_uint64),
        ("boundary_graph_arcs", C.c_uint64),
        ("routed_inventory_records", C.c_uint64),
        ("projected_groups", C.c_uint64), ("projected_declines", C.c_uint64),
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
                ("key", C.c_uint), *((name, C.c_uint64 * 2) for name in ("changed", "area_low", "area_high"))]


class _FileResult(C.Structure):
    _fields_ = [("geometry", _ResidentResult), ("layers", C.POINTER(_LayerInventory)), ("old_top", C.c_char_p),
                ("new_top", C.c_char_p), ("layer_count", C.c_uint), ("ingest_s", C.c_double),
                ("spill_fd_plus_one", C.c_int), ("largest_spilled_row", C.c_uint),
                ("inventory_spill_peak", C.c_uint64), ("spill_peak", C.c_uint64),
                ("geometry_fd_plus_one", C.c_int * 3), ("geometry_largest", C.c_uint * 3)]


class _RationalMetrics(C.Structure):
    _fields_ = [*((name, C.c_double) for name in ("input_s", "index_s", "contacts_s", "stitch_s", "download_s",
                                               "inventory_total_s", "coverage_total_s", "raw_device_upload_s")),
                *((name, C.c_uint64) for name in ("bands", "edges", "deferred_edges", "elementary_arcs", "rings", "vertices",
                                                 "holes", "uniform_policy_bands", "reused_bands", "referenced_bands",
                                                 "inventory_reference_rows", "gpu_prepared_bands", "pooled_device_peak_bytes"))]

    def to_dict(self):
        return {name: getattr(self, name) for name, _ in self._fields_}


class _RationalInventorySnapshot(C.Structure):
    _fields_ = [("data", C.c_void_p), ("size", C.c_uint64)]


class _RationalEvidence(C.Structure):
    _fields_ = [("fd_plus_one", C.c_int), ("bytes", C.c_uint64), ("metrics", _RationalMetrics),
                ("snapshots", _RationalInventorySnapshot * 2)]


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
        for i in range(0, len(self), 1024):
            yield from map(tuple, self._xy[i:i + 1024].tolist())

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(map(tuple, self._xy[key].tolist()))
        return tuple(self._xy[key].tolist())

    def __lt__(self, other):
        if not isinstance(other, _PackedPoints):
            return NotImplemented
        for i in range(0, min(len(self), len(other)), 1024):
            a, b = self[i:i + 1024], other[i:i + 1024]
            if a != b:
                return a < b
        return len(self) < len(other)

    def __eq__(self, other):
        if not isinstance(other, _PackedPoints):
            return NotImplemented
        return bool(np.array_equal(self._xy, other._xy))

    def __hash__(self):
        if self._hash is None:
            # CLI packet equality is byte-exact within this type. Hash the
            # contiguous DBUs directly, not an entire tuple of Python points.
            self._hash = int.from_bytes(hashlib.blake2b(self._xy, digest_size=8).digest(), "little", signed=True)
        return self._hash


class _SpilledPoints(Sequence):
    """Read vertices by offset so a retained preview never pins a contour."""

    __slots__ = ("fd", "offset", "count", "_hash")

    def __init__(self, fd, offset, count):
        self.fd = fd
        self.offset = offset
        self.count = count
        self._hash = None

    def __len__(self):
        return self.count

    def _read(self, first, count):
        data = read_spill_at(self.fd, 16 * count, self.offset + 16 * first)
        if len(data) != 16 * count:
            raise ValueError("truncated geometry spill vertices")
        return data

    def __getitem__(self, key):
        if isinstance(key, slice):
            first, end, step = key.indices(self.count)
            if step != 1:
                return tuple(self[i] for i in range(first, end, step))
            data = self._read(first, max(0, end - first))
            return tuple(map(tuple, np.frombuffer(data, dtype=np.int64).reshape(-1, 2).tolist()))
        at = index(key)
        if not -self.count <= at < self.count:
            raise IndexError("vertex out of range")
        return tuple(np.frombuffer(self._read(at % self.count, 1), dtype=np.int64).tolist())

    def __iter__(self):
        for first in range(0, self.count, 1024):
            yield from self[first:first + 1024]

    def __lt__(self, other):
        if not isinstance(other, _SpilledPoints):
            return NotImplemented
        count = min(len(self), len(other))
        for first in range(0, count, 1024):
            end = min(first + 1024, count)
            a, b = self[first:end], other[first:end]
            if a != b:
                return a < b
        return len(self) < len(other)

    def __eq__(self, other):
        if not isinstance(other, _SpilledPoints):
            return NotImplemented
        if self.count != other.count:
            return False
        if self.fd == other.fd and self.offset == other.offset:
            return True
        return all(self._read(first, min(1024, self.count - first)) ==
                   other._read(first, min(1024, self.count - first)) for first in range(0, self.count, 1024))

    def __hash__(self):
        if self._hash is None:
            digest = hashlib.blake2b(digest_size=8)
            for first in range(0, self.count, 1024):
                digest.update(self._read(first, min(1024, self.count - first)))
            self._hash = int.from_bytes(digest.digest(), "little", signed=True)
        return self._hash


@dataclass(frozen=True)
class _GeometrySpill:
    fd: int
    largest: int
    native_index: bool = False

    def index(self, packet, layers, *, classified, preview_count=0):
        if not self.native_index:
            return None
        kinds = 4 if classified else 2
        items = (_EvidenceSpan * (layers * kinds))()
        preview = (_EvidencePreview * (preview_count + 2))()
        lib = _library()
        status = lib.gds_cuda_exact_index_spill(self.fd, packet.counts.rows, packet.counts.vertices,
                                                 self.largest, layers, classified, items, preview, preview_count)
        if status == 2:
            return None
        if status:
            error = lib.gds_cuda_exact_last_error()
            raise ValueError(error.decode("utf-8") if error else "unable to index CUDA geometry spill")
        first_kind = 2 if classified else 0
        spans = {(i // kinds, i % kinds + first_kind): row for i, row in enumerate(items) if row.rows}
        return spans, preview[:preview_count], preview[preview_count:]

    def rows(self, count, vertices, *, first=0, entire=True):
        at, cached_at = first, -1
        cache = b""
        end = os.fstat(self.fd).st_size
        size = C.sizeof(_Row)
        for _ in range(count):
            if not cached_at <= at <= cached_at + len(cache) - size:
                cache = read_spill_at(self.fd, 256 << 10, at)
                cached_at = at
            if len(cache) < at - cached_at + size:
                raise ValueError("truncated geometry spill header")
            row = _Row.from_buffer_copy(cache, at - cached_at)
            at += size
            n = row.vertex_count
            if not 0 < n <= min(vertices, self.largest) or at + 16 * n > end or row.vertex_offset:
                raise ValueError("invalid geometry spill row")
            yield row, _SpilledPoints(self.fd, at, n)
            at += 16 * n
            vertices -= n
        if vertices or (entire and at != end):
            raise ValueError("geometry spill does not match its complete counts")


@dataclass(frozen=True)
class ResidentEvidence:
    layers: tuple[LayerSpec, ...]
    result: _ResidentResult
    summary_stats: dict[str, object] | None = None
    spill_fd: int | None = None
    spill_summary: tuple = ()
    largest_spilled_row: int = 0
    geometry_spills: tuple = (None, None, None)

    @property
    def changed_count(self) -> int:
        return self.result.inventory.counts.rows

    @property
    def stats(self) -> dict[str, object]:
        return self.summary_stats if self.summary_stats is not None else self.result.stats.to_dict(layers=self.layers)

    def spill_for(self, packet: _SweepResult) -> _GeometrySpill | None:
        if packet.rows or not packet.counts.rows:
            return None
        if C.addressof(packet) == C.addressof(self.result.inventory):
            if self.spill_fd is not None:
                return _GeometrySpill(self.spill_fd, self.largest_spilled_row)
        else:
            for name, spill in zip(("coverage", "policy", "gds"), self.geometry_spills):
                if C.addressof(packet) == C.addressof(getattr(self.result, name)) and spill:
                    return spill
        raise ValueError("missing complete CUDA geometry packet")

    def geometry(self, packet: _SweepResult, *, packed: bool = False) -> Iterator[tuple[LayerSpec, int, DiffFragment]]:
        from ..exact_oracle import DiffFragment

        if spill := self.spill_for(packet):
            for row, points in spill.rows(packet.counts.rows, packet.counts.vertices):
                yield self.layers[row.task], row.kind, DiffFragment(points if packed else points[:],
                                                                  row.box.tuple(), row.twice_area)
            return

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

    def write_inventory(self, markdown: Path, sidecar: Path, preview: int, *, concurrency: int = 8,
                        direct_ids: bool = False, rational_snapshots=None) -> None:
        if not self.changed_count:
            return
        lib = _library()
        layers = np.asarray([(layer.layer, layer.datatype) for layer in self.layers], dtype=np.uint32)
        if self.spill_fd is None:
            writer = lib.gds_cuda_exact_write_inventory
        else:
            writer = lib.gds_cuda_rational_write_inventory if direct_ids else lib.gds_cuda_exact_write_spill
        status = writer(
            C.byref(self.result.inventory) if self.spill_fd is None else self.spill_fd,
            layers.ctypes.data_as(C.POINTER(C.c_uint)), preview,
            os.fsencode(markdown), os.fsencode(sidecar),
            *((concurrency,) if self.spill_fd is not None else ()),
            *((rational_snapshots,) if direct_ids and self.spill_fd is not None else ()),
        )
        if status:
            error = lib.gds_cuda_exact_last_error()
            raise CudaExactDiffError(error.decode("utf-8") if error else "unable to write packed CUDA inventory", self.stats)

    def write_coverage(self, sidecar: Path, *, concurrency: int) -> None:
        packet = self.result.policy
        spill = self.spill_for(packet)
        if spill is None:
            raise ValueError("missing classified coverage spill")
        lib = _library()
        layers = np.asarray([(layer.layer, layer.datatype) for layer in self.layers], dtype=np.uint32)
        if lib.gds_cuda_exact_write_coverage_spill(
            spill.fd, layers.ctypes.data_as(C.POINTER(C.c_uint)), os.fsencode(sidecar), concurrency, packet.counts.rows,
        ):
            error = lib.gds_cuda_exact_last_error()
            raise CudaExactDiffError(error.decode("utf-8") if error else "unable to write packed CUDA coverage", self.stats)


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


_DEFAULT_WORKSPACE_BYTES = 2 << 30


def _host_work_limit(requested: int | None) -> int:
    free = available_host_bytes()
    if not free:
        raise CudaExactDiffError("No bounded host allocation limit is available", {})
    usable = free - free // 8
    return min(requested or _DEFAULT_WORKSPACE_BYTES, usable)


@dataclass(frozen=True)
class RationalRenderPaths:
    sidecar: Path
    markdown: Path
    summary: Path


@dataclass(frozen=True)
class FileEvidence:
    evidence: ResidentEvidence
    old_top: str
    new_top: str
    counts: dict[LayerSpec, tuple[int, int]]
    vertex_counts: tuple[int, int]
    ingest_s: float
    rational_fd: int | None = None
    rational_bytes: int = 0
    rational_snapshots: C.Array | None = None

    def render_rational(self, summary: Path, sidecar: Path | None, markdown: Path | None, budget: int) -> int:
        library = _library()
        layers = (C.c_uint * (2 * len(self.evidence.layers)))(
            *(part for layer in self.evidence.layers for part in (layer.layer, layer.datatype))
        )
        peak = C.c_uint64()
        if library.gds_cuda_rational_render(
            self.rational_fd if self.rational_fd is not None else -1, self.rational_bytes, layers, len(self.evidence.layers),
            os.fsencode(sidecar) if sidecar is not None else None, os.fsencode(markdown) if markdown is not None else None,
            os.fsencode(summary), budget, C.byref(peak),
        ):
            message = library.gds_cuda_exact_last_error()
            raise CudaExactDiffError(message.decode("utf-8") if message else "could not render rational evidence",
                                    self.evidence.stats)
        return int(peak.value)


@contextmanager
def run_cuda_file_diff(config: CompareConfig, *, diff_gds: bool = False, rational: bool = False) -> Iterator[FileEvidence]:
    from ..config import LayerSpec

    key = lambda layer: (layer.layer << 16) | layer.datatype
    selected = () if config.layers == "all" else tuple(sorted(map(key, config.layers)))
    regions = {layer: key(layer) for region in config.allowed_regions for layer in region.layers
               if max(layer.layer, layer.datatype) <= 65535}
    native_masks = _allowances(config.allowed_regions, regions)
    keys = (C.c_uint * len(selected))(*selected)
    budget = config.memory_budget_bytes or _DEFAULT_WORKSPACE_BYTES
    host_limit = _host_work_limit(budget)
    result = _FileResult()
    rational_packet = _RationalEvidence()
    library = _library()
    try:
        arguments = (
            os.fsencode(config.old_path), os.fsencode(config.new_path),
            (config.old_top or config.top or "").encode(), (config.new_top or config.top or "").encode(),
            keys, len(keys), native_masks, len(native_masks), budget, host_limit,
            int(config.allow_empty_selected_layer), int(config.require_top_name_match),
        )
        standalone = int(_blocking_command_waits.get())
        if rational:
            status = library.gds_cuda_rational_files(*arguments, standalone, C.byref(result), C.byref(rational_packet))
        else:
            status = library.gds_cuda_exact_files(*arguments, int(diff_gds), standalone, C.byref(result))
        stats = result.geometry.stats.to_dict(layer_keys=True) | {
            "inventory_spill_peak_bytes": result.inventory_spill_peak, "evidence_spill_peak_bytes": result.spill_peak,
        }
        if rational:
            stats["rational"] = rational_packet.metrics.to_dict()
        if status:
            message = library.gds_cuda_exact_last_error()
            error = CudaInputNeedsGdstk if status == 2 else CudaExactDiffError
            raise error(message.decode("utf-8") if message else "bounded CUDA comparison failed",
                        stats)
        rows = tuple(result.layers[i] for i in range(result.layer_count))
        layers = tuple(LayerSpec(row.key >> 16, row.key & 0xffff) for row in rows)
        yield FileEvidence(
            ResidentEvidence(layers, result.geometry, stats,
                             result.spill_fd_plus_one - 1 if result.spill_fd_plus_one else None,
                             tuple((layer.layer, layer.datatype, *row.changed,
                                    *((hi << 64) | lo for hi, lo in zip(row.area_high, row.area_low)))
                                   for row, layer in zip(rows, layers) if any(row.changed)), result.largest_spilled_row,
                             tuple(_GeometrySpill(fd - 1, n, native_index=True) if fd else None
                                   for fd, n in zip(result.geometry_fd_plus_one, result.geometry_largest))),
            result.old_top.decode(), result.new_top.decode(),
            {layer: (row.old_count, row.new_count) for layer, row in zip(layers, rows, strict=True)},
            (sum(row.old_vertices for row in rows), sum(row.new_vertices for row in rows)), result.ingest_s,
            rational_packet.fd_plus_one - 1 if rational_packet.fd_plus_one else None, rational_packet.bytes,
            rational_packet.snapshots if rational else None,
        )
    finally:
        library.gds_cuda_exact_release_files(C.byref(result))
        if rational:
            library.gds_cuda_rational_release(C.byref(rational_packet))


@contextmanager
def run_cuda_resident_diff(
    old: PolygonBuffer, new: PolygonBuffer, allowed_regions: tuple[AllowedRegion, ...] = (),
    *, memory_budget_bytes: int | None = None, diff_gds: bool = False, total_budget: bool = False,
    host_limit: int | None = None,
) -> Iterator[ResidentEvidence]:
    if memory_budget_bytes is None:
        memory_budget_bytes, total_budget = _DEFAULT_WORKSPACE_BYTES, True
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
_COMPAT_SPILL_LIMIT = 16 << 30


class _JoinedEvidence:
    """Own completed layer packets, not the normalized inputs."""

    def __init__(self, limit, admit, *, stack, normalized_disk_bytes):
        self.limit = limit
        self.admit = admit
        self.layers = []
        self.packets = {name: [] for name in _PACKETS}
        self.stats = _ResidentStats().to_dict()
        self.size = 0
        self.peak = 0
        self._stack = stack
        self._disk_left = _COMPAT_SPILL_LIMIT - normalized_disk_bytes
        self._spill_bytes = 0
        self._files = {}
        self._largest = dict.fromkeys(_PACKETS, 0)
        self._inventory = {}
        self._spooled = _ResidentResult()

    def _write(self, name, layer, holes, rows, points, size, vertices):
        if not size:
            return
        counts = getattr(self._spooled, name).counts
        if max(counts.rows + size, counts.vertices + vertices, counts.holes + holes) >= 1 << 31:
            raise CudaExactDiffError("compatible CUDA evidence exceeds packed output index range", self.stats)
        needed = C.sizeof(_Row) * size + C.sizeof(_Point) * vertices
        if needed > self._disk_left:
            raise CudaExactDiffError("compatible CUDA evidence exceeds its private disk allowance", self.stats)
        self._disk_left -= needed
        self._spill_bytes += needed
        stream = self._files[name]
        xy = np.ctypeslib.as_array(C.cast(points, C.POINTER(C.c_int64)), shape=(2 * vertices,))
        raw = memoryview(xy).cast("B")
        for i in range(size):
            row = _Row.from_buffer_copy(rows[i])
            first = row.vertex_offset * 16
            row.task += layer
            row.vertex_offset = 0
            stream.write(bytes(row))
            stream.write(raw[first:first + 16 * row.vertex_count])
            self._largest[name] = max(self._largest[name], row.vertex_count)
            if name == "inventory":
                v = self._inventory.setdefault(row.task, [0, 0, 0, 0])
                v[row.kind] += 1
                v[row.kind + 2] += row.twice_area
        counts.rows += size
        counts.vertices += vertices
        counts.holes += holes

    def _start_spill(self):
        base = disk_temp_directory()
        self._files = {name: self._stack.enter_context(TemporaryFile(dir=base)) for name in _PACKETS}
        for name, pieces in self.packets.items():
            for layer, holes, rows, points in pieces:
                self._write(name, layer, holes, rows, points, len(rows), len(points))
            pieces.clear()
        self.size = 0

    def append(self, evidence: ResidentEvidence, reservation: int):
        layer = len(self.layers)
        self.layers.extend(evidence.layers)
        stats = evidence.stats
        for name in self.stats:
            if name == "device_memory":
                for key, value in stats[name].items():
                    if key == "stage_peak_bytes":
                        for stage, peak in value.items():
                            self.stats[name][key][stage] = max(self.stats[name][key][stage], peak)
                    elif key == "allocated_total_bytes":
                        self.stats[name][key] += value
                    else:
                        self.stats[name][key] = max(self.stats[name][key], value)
            elif name == "host_memory":
                self.peak = max(self.peak, self.size + stats[name]["peak_live_bytes"])
                largest = "largest_allocation_bytes"
                self.stats[name][largest] = max(self.stats[name][largest], stats[name][largest])
                for stage, peak in stats[name]["stage_peak_bytes"].items():
                    if peak:
                        peaks = self.stats[name]["stage_peak_bytes"]
                        peaks[stage] = max(peaks[stage], self.size + peak)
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
            if not self._files and self.size + row_bytes + point_bytes > min(8 << 20, self.limit // 8):
                self._start_spill()
            if self._files:
                self._write(name, layer, counts.holes, packet.rows, packet.points, counts.rows, counts.vertices)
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
        if self._files:
            spills = {}
            for name, stream in self._files.items():
                stream.flush()
                if self._largest[name]:
                    spills[name] = _GeometrySpill(stream.fileno(), self._largest[name])
            self.stats["host_memory"].update(limit_bytes=self.limit, planned_peak_bytes=max(planned, self.peak),
                                             peak_live_bytes=self.peak, live_bytes=0)
            self.stats["evidence_spill_peak_bytes"] = self._spill_bytes
            inv = spills.get("inventory")
            inventory = tuple((self.layers[i].layer, self.layers[i].datatype, *row)
                              for i, row in sorted(self._inventory.items()))
            self.stats["inventory_spill_peak_bytes"] = self._spooled.inventory.counts.rows * C.sizeof(_Row) + (
                self._spooled.inventory.counts.vertices * C.sizeof(_Point)
            )
            return ResidentEvidence(tuple(self.layers), self._spooled, self.stats, inv.fd if inv else None,
                                    inventory, inv.largest if inv else 0,
                                    tuple(spills.get(name) for name in ("coverage", "policy", "gds")))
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
    if cuda_devices_hidden():
        return False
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
             "--fmad=false", "--extended-lambda", "--default-stream=per-thread", "-Xcompiler=-pthread")
    source_dir = _source_path().parent
    sources = tuple(source_dir / name for name in (
        "cuda_exact.cu", "cuda_exact_workspace.hpp", "cuda_exact_geometry.cuh", "cuda_exact_records.cuh", "cuda_exact_context.cuh",
        "cuda_rational_layer.cu", "cuda_rational_layer.hpp", "cuda_rational_arrangement.hpp", "rational_boundary.hpp",
        "cuda_rational_render.cu", "rational_area.hpp", "evidence_sha256.hpp", "cuda_edge_primitives.cuh",
        "cuda_orthogonal.cuh", "cuda_exact_edge_index.cuh", "cuda_exact_boundary_graph.cuh",
        "cuda_exact_topology.cuh",
        "cuda_clipper.cuh", "cuda_clipper_workspace.cuh", "cuda_contour_index.cuh", "cuda_difference_event.cuh",
        "cuda_exact_artifacts.hpp", "private_spill_file.hpp",
        "cuda_exact_fracture.cuh", "cuda_exact_hierarchy.hpp", "cuda_exact_replay.hpp", "cuda_exact_spool.hpp",
        "cuda_exact_band_input.hpp", "cuda_exact_stream_replay.hpp", "cuda_exact_contour_batches.hpp",
        "geometry_cycle.hpp", "render_inventory_spill.hpp", "rational_inventory_snapshot.hpp",
        "cuda_exact_projected_groups.hpp", "cuda_projected_event_order.cuh",
    )) + (source_dir.parent / "gds_hierarchical_input.hpp",)
    return flags, sources


def prepared_cuda_exact_library_path() -> Path:
    flags, sources = _build_contract()
    return content_addressed_library_path("_gds_compare_cuda_exact.so", sources=sources, build_key=flags)


@lru_cache(maxsize=1)
def _library() -> C.CDLL:
    if cuda_devices_hidden():
        raise CudaCtypesUnavailable("no CUDA devices are visible")
    flags, sources = _build_contract()

    def build(path: Path) -> None:
        # The unchecked CUDA tools can accept custom NVCC options. This
        # comparison depends on the pinned sweep's rounding and no FMA.
        env = {key: value for key, value in os.environ.items() if key not in {"NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"}}
        completed = run_native_compiler([*flags, *(str(src) for src in sources if src.suffix == ".cu"), "-o", str(path)], env=env)
        if completed.returncode:
            raise CudaCtypesUnavailable(f"bounded CUDA backend preparation failed ({completed.returncode}): "
                                        f"{completed.stderr.strip()}")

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
        C.POINTER(_Allowance), C.c_uint, C.c_uint64, C.c_uint64, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
        C.POINTER(_FileResult),
    ]
    library.gds_cuda_exact_files.restype = C.c_int
    library.gds_cuda_rational_files.argtypes = [*library.gds_cuda_exact_files.argtypes[:-3], C.c_uint,
                                              C.POINTER(_FileResult), C.POINTER(_RationalEvidence)]
    library.gds_cuda_rational_files.restype = C.c_int
    library.gds_cuda_rational_release.argtypes = [C.POINTER(_RationalEvidence)]
    library.gds_cuda_rational_release.restype = None
    library.gds_cuda_rational_render.argtypes = [C.c_int, C.c_uint64, C.POINTER(C.c_uint), C.c_uint,
                                                C.c_char_p, C.c_char_p, C.c_char_p, C.c_uint64, C.POINTER(C.c_uint64)]
    library.gds_cuda_rational_render.restype = C.c_int
    library.gds_cuda_exact_release_files.argtypes = [C.POINTER(_FileResult)]
    library.gds_cuda_exact_release_files.restype = None
    library.gds_cuda_exact_release_result.argtypes = [C.POINTER(_ResidentResult)]
    library.gds_cuda_exact_release_result.restype = None
    library.gds_cuda_exact_write_inventory.argtypes = [
        C.POINTER(_SweepResult), C.POINTER(C.c_uint), C.c_uint, C.c_char_p, C.c_char_p,
    ]
    library.gds_cuda_exact_write_inventory.restype = C.c_int
    library.gds_cuda_exact_write_spill.argtypes = [
        C.c_int, *library.gds_cuda_exact_write_inventory.argtypes[1:], C.c_uint,
    ]
    library.gds_cuda_exact_write_spill.restype = C.c_int
    library.gds_cuda_rational_write_inventory.argtypes = [*library.gds_cuda_exact_write_spill.argtypes,
                                                          C.POINTER(_RationalInventorySnapshot)]
    library.gds_cuda_rational_write_inventory.restype = C.c_int
    library.gds_cuda_exact_write_coverage_spill.argtypes = [
        C.c_int, C.POINTER(C.c_uint), C.c_char_p, C.c_uint, C.c_uint,
    ]
    library.gds_cuda_exact_write_coverage_spill.restype = C.c_int
    library.gds_cuda_exact_index_spill.argtypes = [
        C.c_int, *(C.c_uint,) * 5, C.POINTER(_EvidenceSpan), C.POINTER(_EvidencePreview), C.c_uint,
    ]
    library.gds_cuda_exact_index_spill.restype = C.c_int
    return library
