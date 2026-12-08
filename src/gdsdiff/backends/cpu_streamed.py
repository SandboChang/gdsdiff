"""Optional host-only Clipper replay for a dense, normalized layer."""
from __future__ import annotations

import ctypes as C
import os
from functools import lru_cache
from pathlib import Path
import shutil
import sys

from .._recovery_worker import RecoveryResourceError
from ..native_cache import ensure_cached_native_library, run_native_compiler


class CpuStreamUnavailable(RuntimeError):
    pass


class _Input(C.Structure):
    _fields_ = [("points", C.c_void_p), ("offsets", C.c_void_p), ("boxes", C.c_void_p), ("count", C.c_uint)]


class _Stats(C.Structure):
    _fields_ = [*((name, C.c_uint64) for name in ("peak", "largest", "bands", "rows", "vertices", "bytes")),
                ("largest_row", C.c_uint)]


@lru_cache(maxsize=1)
def _library():
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None or sys.platform not in ("linux", "darwin"):
        raise CpuStreamUnavailable("the optional CPU stream needs a host C++ compiler")
    root = Path(__file__).resolve().parents[1] / "native_src"
    sources = (root / "cpu_streamed_sweep.cpp", *(root / "gdsdiff" / name for name in
               ("cuda_exact_geometry.cuh", "cuda_clipper.cuh", "cuda_clipper_workspace.cuh", "cuda_contour_index.cuh", "geometry_cycle.hpp",
                "render_inventory_spill.hpp", "cuda_exact_artifacts.hpp", "evidence_sha256.hpp", "rational_inventory_snapshot.hpp")))
    flags = (compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-pthread")

    def build(path):
        proc = run_native_compiler([*flags, str(sources[0]), "-o", str(path)])
        if proc.returncode:
            raise CpuStreamUnavailable(f"bounded host backend preparation failed ({proc.returncode}): {proc.stderr.strip()}")

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    path = ensure_cached_native_library(f"_gds_cpu_streamed{ext}", sources=sources, build_key=flags, builder=build)
    lib = C.CDLL(str(path))
    lib.gds_cpu_streamed_sweep.argtypes = [
        C.POINTER(_Input), C.POINTER(_Input), C.c_int64, C.c_int64, C.c_uint, C.c_uint64, C.c_uint64, C.c_char_p,
        C.POINTER(_Stats), C.c_char_p, C.c_size_t,
    ]
    lib.gds_cpu_streamed_sweep.restype = C.c_int
    lib.gds_cpu_streamed_inventory.argtypes = [
        C.POINTER(_Input), C.POINTER(_Input), C.c_uint, C.c_uint64, C.c_uint64, C.c_char_p,
        C.POINTER(_Stats), C.c_char_p, C.c_size_t,
    ]
    lib.gds_cpu_streamed_inventory.restype = C.c_int
    lib.gds_cpu_render_inventory.argtypes = [
        C.c_int, C.POINTER(C.c_uint), C.c_uint, C.c_char_p, C.c_char_p, C.c_uint, C.c_char_p, C.c_size_t,
    ]
    lib.gds_cpu_render_inventory.restype = C.c_int
    return lib


def _sweep_layer(old, new, *, task, path, memory, disk, inventory=False):
    lib = _library()
    if inventory:
        function, origin = lib.gds_cpu_streamed_inventory, ()
    else:
        function = lib.gds_cpu_streamed_sweep
        frame = tuple(buf.bboxes[:, :2].min(axis=0) for buf in (old, new) if buf.polygon_count)
        origin = tuple(map(int, map(min, zip(*frame)))) if frame else (0, 0)
    a, b = (_Input(buf.vertices_xy.ctypes.data, buf.polygon_offsets.ctypes.data, buf.bboxes.ctypes.data, buf.polygon_count)
            for buf in (old, new))
    err = C.create_string_buffer(512)
    stats = _Stats()
    if function(C.byref(a), C.byref(b), *origin, task, memory, disk, os.fsencode(path), C.byref(stats), err, len(err)):
        Path(path).unlink(missing_ok=True)
        raise RecoveryResourceError(err.value.decode(errors="replace"))
    return stats


def _write_inventory(fd, layers, markdown, sidecar, preview, *, concurrency=8):
    lib = _library()
    pairs = (C.c_uint * (2 * len(layers)))(*(v for layer in layers for v in (layer.layer, layer.datatype)))
    err = C.create_string_buffer(512)
    if lib.gds_cpu_render_inventory(fd, pairs, preview, os.fsencode(markdown), os.fsencode(sidecar), concurrency, err, len(err)):
        raise RecoveryResourceError(err.value.decode(errors="replace"))
