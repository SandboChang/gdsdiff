from __future__ import annotations

import ctypes as C
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import gdstk
import pytest

from gdsdiff._rational_audit import certify_small_partition
from gdsdiff.native import cuda_devices_hidden, nvcc_architecture_flags, resolve_nvcc_path


class _XY(C.Structure):
    _fields_ = [("x", C.c_int), ("y", C.c_int)]


class _Vertex(C.Structure):
    _fields_ = _XY._fields_ + [(name, C.c_uint64) for name in ("rx", "ry", "den")]


class _Ring(C.Structure):
    _fields_ = ([(name, C.c_uint) for name in ("first", "count", "tag")] +
                [(name, C.c_int) for name in ("sign", "x0", "y0", "x1", "y1")] + [("parent", C.c_uint)])


_RESULT = C.CFUNCTYPE(None, C.POINTER(_Ring), C.c_uint, C.POINTER(_Vertex), C.c_uint)


@pytest.fixture(scope="module")
def native_arrangement(tmp_path_factory):
    nvcc = resolve_nvcc_path()
    if sys.platform != "linux" or cuda_devices_hidden() or nvcc is None:
        pytest.skip("requires a visible CUDA device and nvcc on Linux")
    tests = Path(__file__).resolve().parent
    native = tests.parent / "src/gdsdiff/native_src/gdsdiff"
    library = tmp_path_factory.mktemp("rational-native") / "probe.so"
    cmd = (nvcc, "-O3", "-std=c++17", *nvcc_architecture_flags(), "--extended-lambda", "--expt-relaxed-constexpr",
           "--default-stream", "per-thread", "-Xcompiler=-fPIC", "-shared", "-I", str(native),
           str(tests / "rational_arrangement_probe.cu"), "-o", str(library))
    build = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    assert build.returncode == 0, build.stderr
    probe = C.CDLL(str(library))
    if not probe.rational_probe_device_count():
        pytest.skip("no visible CUDA device")
    fn = probe.rational_arrangement_probe
    fn.argtypes = [C.POINTER(_XY), C.POINTER(C.c_uint), C.POINTER(C.c_ubyte), C.c_uint, C.c_uint,
                   C.c_uint, C.c_uint, C.c_uint64, C.c_uint, _RESULT, C.POINTER(C.c_double), C.POINTER(C.c_uint64),
                   C.POINTER(C.c_char), C.c_uint]
    fn.restype = C.c_int
    arc_order = probe.rational_probe_arc_order
    arc_order.argtypes = [C.c_int]
    arc_order.restype = C.c_int

    def run(scene, budget=64 << 20, contact_limit=1 << 18):
        scene = tuple(scene)
        flat = [p for _, path in scene for p in path]
        points = (_XY * len(flat))(*(_XY(*p) for p in flat))
        offsets = [0]
        for _, path in scene:
            offsets.append(offsets[-1]+len(path))
        rings, unowned = [], []

        @_RESULT
        def emit(rows, count, vertices, _):
            for j in range(count):
                ring = rows[j]
                if ring.sign < 0 and (ring.parent >= count or rows[ring.parent].sign != 1 or
                                      rows[ring.parent].tag != ring.tag):
                    unowned.append(j)
                path = []
                for i in range(ring.first, ring.first + ring.count):
                    v = vertices[i]
                    path.append((v.x + Fraction(v.rx, v.den), v.y + Fraction(v.ry, v.den)))
                rings.append((ring.tag, tuple(path)))

        error = C.create_string_buffer(1024)
        code = fn(points, (C.c_uint * len(offsets))(*offsets), (C.c_ubyte * len(scene))(*(key for key, _ in scene)),
                  len(flat), len(scene), max((x for x, _ in flat), default=0), max((y for _, y in flat), default=0),
                  budget, contact_limit, emit, None, None, error, len(error))
        assert not unowned
        return code, tuple(rings), error.value.decode()

    run.arc_order = arc_order
    return run


def _box(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _result(run, scene):
    code, rows, message = run(scene)
    assert code == 0, message
    return rows


def _gdstk_difference(old, new, left=2, right=3):
    def rings(a, b, tag):
        for polygon in gdstk.boolean(a, b, "not", precision=1):
            row = tuple((int(x), int(y)) for x, y in polygon.points)
            assert len(row) >= 3
            yield tag, row

    return (*rings(old, new, left), *rings(new, old, right))


def test_independent_rational_audit_rejects_an_unreported_sliver():
    old, new = _box(0, 0, 9, 9), ((1, 1), (11, 2), (1, 10))
    with pytest.raises(ValueError, match="partition mismatch"):
        certify_small_partition(((1, old), (2, new)), _gdstk_difference([old], [new]))


def test_rational_cuda_matches_stock_gdstk_when_crossings_are_integral(native_arrangement):
    old = [_box(0, 0, 30, 24), _box(23, 19, 39, 32)]
    new = [_box(4, 4, 12, 12), _box(18, 15, 24, 20), _box(39, 32, 40, 33)]
    source = tuple((1, p) for p in old) + tuple((2, p) for p in new)
    gpu_areas = certify_small_partition(source, _result(native_arrangement, source))
    assert certify_small_partition(source, _gdstk_difference(old, new)) == gpu_areas


def test_rational_cuda_keeps_fractional_geometry_and_mask_boundaries(native_arrangement):
    old, new = _box(0, 0, 9, 9), ((1, 1), (11, 2), (1, 10))
    scene = ((1, old), (2, new), (12, _box(2, 2, 5, 6)), (4, _box(0, 0, 3, 10)),
             (8, _box(1, 3, 13, 6)))
    rows = _result(native_arrangement, scene)
    assert any(p.denominator > 1 for _, ring in rows for vertex in ring for p in vertex)
    totals = certify_small_partition(scene, rows)
    assert totals[2] > 0 and totals[4] > 0
    assert totals[3] + totals[5] > 0
    permuted = tuple((channel, ring[::-1]) for channel, ring in scene[::-1])
    assert _result(native_arrangement, permuted) == rows


def test_rational_cuda_coincident_atoms_and_point_contacts(native_arrangement):
    scene = ((1, _box(1, 1, 9, 9)), (1, _box(1, 1, 9, 9)), (1, _box(9, 9, 14, 14)),
             (2, _box(2, 2, 8, 3)), (2, _box(2, 3, 5, 8)), (4, _box(6, 6, 8, 8)))
    rows = _result(native_arrangement, scene)
    assert certify_small_partition(scene, rows)[2] == 64+25-6-15-4
    assert len(rows) >= 3


def test_rational_cuda_random_mixed_arrangements(native_arrangement):
    rng = random.Random(21963)
    for _ in range(48):
        scene = []
        for key in (1, 1, 1, 2, 2, 2, 4, 8):
            x, y = rng.randrange(14), rng.randrange(14)
            w, h = rng.randrange(1, 12), rng.randrange(1, 12)
            points = _box(x, y, x+w, y+h) if key >= 4 or rng.randrange(2) else ((x, y), (x+w, y+1), (x, y+h))
            scene.append((key, points))
        certify_small_partition(scene, _result(native_arrangement, scene))


def test_rational_cuda_budget_failure_does_not_emit(native_arrangement):
    code, rows, error = native_arrangement(((1, _box(0, 0, 2, 2)),), budget=32)
    assert code == 2 and not rows and "memory budget" in error


def test_rational_cuda_radix_order_refines_exact_ties_and_declines_large_runs(native_arrangement):
    assert native_arrangement.arc_order(0) == 0
    assert native_arrangement.arc_order(1) == 0


def test_rational_cuda_repartitions_contact_work_without_partial_edges(native_arrangement):
    scene = ((1, _box(0, 0, 41, 11)),) + tuple(
        (2, ((x, 1), (x+2, 10), (x, 13))) for x in range(2, 38, 4)
    )
    expected = _result(native_arrangement, scene)
    status, actual, error = native_arrangement(scene, contact_limit=1)
    assert status == 0, error
    assert actual == expected
    certify_small_partition(scene, actual)


def test_rational_cuda_wide_compact_winding_keeps_the_exact_sign(native_arrangement):
    n = (1 << 29)-17
    old = ((0,0),(n,13),(n-1,n),(0,n-1))
    new = ((3,0),(n-2,7),(n,n-2),(1,n))
    scene = ((1,old),(2,new),(12,_box(1,3,n-2,n-4)))
    rows = _result(native_arrangement,scene)
    assert certify_small_partition(scene,rows)


def test_rational_cuda_winding_distinguishes_a_fraction_that_rounds_to_grid(native_arrangement):
    n = (1 << 29)-17
    old = _box(1,n-2,3,n)
    new = ((0,n),(n,n-1),(0,n-4))
    scene = ((1,old),(2,new),(12,_box(1,n-1,2,n)))
    rows = _result(native_arrangement,scene)
    assert any(y < n and float(y) == n for _, ring in rows for _, y in ring)
    assert certify_small_partition(scene,rows)


def test_rational_cuda_fill_is_stable_under_refracture_and_distant_equal_geometry(native_arrangement):
    old = _box(2,2,20,9)
    new = ((3,3),(16,2),(19,9),(2,8))
    common = _box(22,3,30,10)
    parts = ((1,_box(22,3,26,10)),(1,_box(26,3,30,10)))
    separated = _box(100,70,149,95)
    base = _result(native_arrangement,((1,old),(2,new),(1,common),(2,common)))
    modified = ((1,separated),(2,common),*parts,(2,new),(1,old),(2,separated))
    assert _result(native_arrangement,modified) == base
    assert certify_small_partition(modified,base)
