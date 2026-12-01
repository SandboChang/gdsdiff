from collections import Counter

import gdstk
import numpy as np
import pytest

from gdsdiff import CompareConfig, compare_gds_files
from gdsdiff.backends.cuda_ctypes import cuda_ctypes_available, run_cuda_bbox_groups
from gdsdiff.config import AllowedRegion, LayerSpec
from gdsdiff.exact_diff_markdown import _canonical_inventory_points
from gdsdiff.exact_oracle import ExactOracleResult, LayerExactDiff
from gdsdiff.orthogonal_coverage import _Group, _run_groups, classify_cuda_orthogonal_allowances
from gdsdiff.policy import classify_exact_differences
from gdsdiff.polygon_components import _sweep_bbox_groups
from gdsdiff.semantics import DifferenceDirection, FailurePolicy


@pytest.fixture(scope="module", autouse=True)
def require_cuda():
    if not cuda_ctypes_available():
        pytest.skip("CUDA orthogonal coverage backend unavailable")


def _rect(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _group(*polygons):
    x, y = zip(*(p for _, polygon in polygons for p in polygon))
    return _Group((min(x), min(y), max(x), max(y)), polygons)


def _canonical(polygons):
    return Counter(_canonical_inventory_points(tuple((int(x), int(y)) for x, y in points)) for points in polygons)


def _reference(group, side):
    a = [gdstk.Polygon(p) for d, p in group.polygons if d == side]
    b = [gdstk.Polygon(p) for d, p in group.polygons if d != side]
    return gdstk.boolean(a, b, "not", precision=1.0)


def _assert_parity(groups, evidence):
    assert evidence.stats["unresolved_group_count"] == 0
    for index, group in enumerate(groups):
        for side in (0, 1):
            wanted = _reference(group, side)
            actual = [f.points for d, f in evidence.groups[index] if d == side]
            assert _canonical(actual) == _canonical(p.points for p in wanted)
            assert not gdstk.boolean([gdstk.Polygon(p) for p in actual], wanted, "xor", precision=1.0)


def test_cuda_batches_signed_stepped_rings_in_both_directions():
    outer = ((0, 0), (40, 0), (40, 30), (30, 30), (30, 35), (0, 35))
    inner = ((1, 1), (39, 1), (39, 29), (29, 29), (29, 34), (1, 34))
    groups = (_group((0, outer), (1, inner)), _group((1, outer[::-1]), (0, inner[3:] + inner[:3])))
    evidence = _run_groups(groups)
    assert evidence.stats["hole_kernel_count"] == 1
    assert evidence.stats["contour_count"] == 4
    assert evidence.stats["hole_count"] == evidence.stats["hole_group_count"] == 2
    _assert_parity(groups, evidence)
    for g, side in enumerate((0, 1)):
        ((direction, ring),) = evidence.groups[g]
        assert direction == side
        assert gdstk.inside([(20, 10), (0.5, 10)], [gdstk.Polygon(ring.points)]) == (False, True)


def test_cuda_multiple_holes_island_and_unchanged_donut():
    solid = _rect(0, 0, 50, 60)
    inner = _rect(5, 5, 20, 40)
    island = _rect(10, 11, 15, 15)
    donut = tuple((int(x), int(y)) for x, y in gdstk.boolean([gdstk.Polygon(inner)], [gdstk.Polygon(island)], "not", precision=1.0)[0].points)
    groups = (
        _group((0, solid), (1, donut), (1, _rect(24, 10, 44, 34))),
        _group((0, donut), (1, donut[::-1])),
        _group((0, solid), (1, _rect(5, 5, 20, 35)), (1, _rect(24, 5, 44, 35))),
    )
    evidence = _run_groups(groups)
    assert evidence.stats["hole_count"] == 4
    assert not evidence.groups[1]
    _assert_parity(groups, evidence)


def test_cuda_keeps_diagonal_source_context_and_disjoint_nested_boxes():
    low = ((0, 0), (20, 0), (0, 20))
    high = ((20, 20), (0, 20), (20, 0))
    concave = ((0, 0), (15, 0), (15, 3), (3, 3), (3, 15), (0, 15))
    groups = (
        _group((0, low), (0, high), (0, low[::-1]), (1, _rect(4, 4, 15, 15))),
        _group((0, concave), (0, _rect(5, 5, 12, 12))),
    )
    evidence = _run_groups(groups)
    assert evidence.stats["hole_count"] == 1
    assert len(evidence.groups[1]) == 2
    _assert_parity(groups, evidence)


def test_cuda_local_arithmetic_and_declined_groups_do_not_return_fragments():
    x, y = -(1 << 60), 1 << 60
    groups = (
        _group((0, _rect(x, y, x + 30, y + 30)), (1, _rect(x + 1, y + 1, x + 29, y + 29))),
        _group((0, _rect(0, 0, 4, 4)), (0, _rect(4, 4, 7, 7))),
        _group((0, _rect(0, 0, 1 << 27, 10))),
        _group((0, _rect(0, 0, 10, 10)), (1, ((3, -1), (7, 4), (8, -1)))),
    )
    evidence = _run_groups(groups)
    ((_, fragment),) = evidence.groups[0]
    assert fragment.bbox == (x, y, x + 30, y + 30)
    assert fragment.twice_area == 232
    assert evidence.stats["unresolved_reasons"] == {
        "coordinate-range": 1, "off-grid-boundary": 1, "touching-or-open-boundary": 1,
    }
    assert set(evidence.groups) == {0}
    limited = _run_groups(groups[:1], memory_budget_bytes=512)
    assert limited.stats["unresolved_reasons"] == {"group-vertex-budget": 1}
    assert not limited.groups


@pytest.mark.parametrize("touching", (False, True))
def test_cuda_bbox_connectivity_matches_closed_or_open_sweep(touching):
    rng = np.random.default_rng(42)
    lows = rng.integers(-50, 50, (259, 2))
    highs = lows + rng.integers(0, 6, (259, 2))
    boxes = tuple(map(tuple, np.hstack((lows, highs)).tolist())) + (
        (1 << 60, 0, (1 << 60) + 4, 4), ((1 << 60) + 4, 4, (1 << 60) + 8, 8),
        ((1 << 60) + 6, 6, (1 << 60) + 9, 9),
    )
    labels, kernels, _, _ = run_cuda_bbox_groups(np.asarray(boxes), touching=touching)
    groups = {}
    for i, root in enumerate(labels.tolist()):
        groups.setdefault(root, []).append(i)
    assert tuple(map(tuple, groups.values())) == _sweep_bbox_groups(boxes, touching=touching)
    assert kernels > 0


def test_cuda_clips_allowances_without_filling_ring_interior():
    layer = LayerSpec(0, 3)
    evidence = _run_groups((_group((1, _rect(0, 0, 40, 40)), (0, _rect(3, 3, 37, 37))),))
    ((direction, ring),) = evidence.groups[0]
    assert direction == 1
    exact = ExactOracleResult((LayerExactDiff(layer, new_minus_old=(ring,), xor=(ring,)),))
    allowed = (AllowedRegion((layer,), DifferenceDirection.ADDITION, (2, -1, 20, 30), halo_dbu=1),)
    cpu = classify_exact_differences(exact, allowed)
    gpu, stats = classify_cuda_orthogonal_allowances(exact, allowed, failure_policy=FailurePolicy.FAIL_ON_UNEXPECTED)
    assert gpu is not None
    assert stats["arrangement_kernel_count"] > 0
    for field in ("expected_components", "unexpected_components"):
        assert _canonical(c.points for c in getattr(gpu.layers[0], field)) == _canonical(c.points for c in getattr(cpu.layers[0], field))
    assert exact.layers[0].new_minus_old == (ring,)


def test_cuda_reports_verified_coverage_and_audit_without_cpu_hole_correction(tmp_path, monkeypatch):
    old, new = tmp_path / "old.gds", tmp_path / "new.gds"
    before = [((0, 0), (20, 0), (0, 20)), ((20, 20), (0, 20), (20, 0))]
    after = [_rect(1, 1, 19, 19)]
    for path, polygons in ((old, before), (new, after)):
        lib = gdstk.Library(unit=1e-6, precision=1e-6)
        lib.new_cell("top").add(*(gdstk.Polygon(p, layer=1, datatype=3) for p in polygons))
        lib.write_gds(path)
    allowed = (AllowedRegion((LayerSpec(1, 3),), DifferenceDirection.REMOVAL, (-1, -1, 12, 21)),)
    config = CompareConfig(old, new, backend="cuda", require_gpu=True, allowed_regions=allowed)

    def forbid_cpu_boolean(*args, **kwargs):
        pytest.fail("qualified coverage and allowance clipping must not call a CPU Boolean")

    with monkeypatch.context() as patch:
        patch.setattr(gdstk, "boolean", forbid_cpu_boolean)
        unaudited = compare_gds_files(config)

    result = compare_gds_files(config, audit_cpu_oracle=True)
    assert unaudited.exact_result == result.exact_result
    assert unaudited.policy_result == result.policy_result
    assert result.exit_code == 1
    assert result.report.exact_verification_complete
    report = result.report.exact_fallback
    assert report["mode"] == "gpu-polygon-cuda-orthogonal-source-coverage"
    assert not report["failures"]
    assert not report["source_edge_cpu_oracle_fallback"]
    assert report["cuda_orthogonal_coverage"]["hole_count"] == 1
    assert report["cuda_orthogonal_coverage"]["exterior_multiset_verified"]
    assert report["cuda_orthogonal_coverage"]["exterior_proof_backend"] == "cuda-record-delta"
    assert report["surplus_bbox_grouping"]["cuda_tasks"] > 0
    assert report["cuda_orthogonal_policy"]["used"]
    assert report["cpu_oracle_audit"]["match"]
    assert report["cpu_oracle_audit"]["policy_match"]
    assert result.report.inventory_delta_count == 3
