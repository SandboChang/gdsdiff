from collections import Counter
from dataclasses import replace
from random import Random

import pytest
import numpy as np

from gdsdiff._boolean_evidence import _BooleanEvidenceError, _checked_gdstk_boolean
from gdsdiff._filled_coverage_audit import same_filled_coverage, same_orthogonal_filled_coverage
from gdsdiff.backends.cuda_exact import CudaExactDiffError, SweepTask, cuda_exact_available, run_cuda_resident_diff, run_cuda_sweep_tasks
from gdsdiff.config import AllowedRegion, LayerSpec
from gdsdiff.exact_diff_markdown import _canonical_inventory_points, build_polygon_inventory_delta
from gdsdiff.exact_oracle import (
    ExactLayerTask, ExactOracleResult, _exact_layer_diff_task, _fragments_from_gdstk,
    _run_unsplit_checked_oracle, _to_gdstk_polygons,
)
from gdsdiff.geometry import LayerTable, PolygonBuffer, polygon_bbox, polygon_flags
from gdsdiff.policy import classify_exact_differences
from gdsdiff.semantics import DifferenceDirection


@pytest.fixture(scope="module", autouse=True)
def require_cuda():
    if not cuda_exact_available():
        pytest.skip("CUDA exact sweep unavailable")


def _polygon(*points):
    return points


def _rect(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _task(old, new, intersection=False):
    points = [p for shape in (*old, *new) for p in shape]
    origin = (min(x for x, _ in points), min(y for _, y in points)) if points else (0, 0)
    return SweepTask(old, new, origin, intersection)


def _compare_to_oracle(tasks):
    results = run_cuda_sweep_tasks(tasks)
    layer = LayerSpec(0, 0)
    for task, status, polygons in zip(tasks, results.statuses, results.tasks, strict=True):
        operands = tuple(_to_gdstk_polygons(points, layer, task.origin) for points in (task.old, task.new))
        try:
            reference = _checked_gdstk_boolean(*operands, "and" if task.intersection else "not", precision=1)
        except _BooleanEvidenceError:
            assert status
            continue
        assert status == 0
        want = _fragments_from_gdstk(reference, task.origin)
        key = lambda f: (f.bbox, f.twice_area, _canonical_inventory_points(f.points))
        assert Counter(map(key, polygons)) == Counter(map(key, want))
    return results


def test_cuda_matches_checked_fractional_intersections_and_touching_vertices():
    triangle = _polygon((0, 0), (7, 0), (0, 5))
    crossing = _polygon((0, 2), (8, -2), (3, 6))
    quad = _polygon((-4, -1), (4, -1), (8, 4), (0, 9))
    rect = _rect(1, 1, 6, 6)
    tasks = [
        _task([triangle], []),
        _task([triangle], [crossing, rect]),
        _task([crossing, rect], [triangle]),
        _task([quad], [triangle, crossing], True),
        _task([_rect(0, 0, 4, 4), _rect(4, 4, 8, 8)], []),
        _task([_rect(0, 0, 4, 4), _rect(4, 0, 8, 4)], []),
        _task([triangle, triangle[::-1]], [triangle]),
        _task([], []),
        _task([((0, 0), (0, 1), (0, 2), (0, 1))], []),
    ]
    results = _compare_to_oracle(tasks)
    assert results.tasks[0][0].twice_area == 35


def test_cuda_preserves_a_rounded_knot_on_a_hidden_horizontal_seam():
    clip = ((-13, 43), (30, -102), (100, 43))
    split = [_rect(-100, -102, 100, 0), _rect(-100, 0, 100, 43)]
    joined = [_rect(-100, -102, 100, 43)]
    assert same_filled_coverage(split, joined)
    result = _compare_to_oracle([_task(split, [clip]), _task(joined, [clip])])
    # Integer sweep output records the crossing of the old internal seam,
    # even when exact winding would keep the exposed diagonal straight.
    a, b = result.tasks
    assert any((0, 0) in row.points for row in a)
    assert not same_filled_coverage((row.points for row in a), (row.points for row in b))


def test_cuda_preserves_rounding_of_near_coincident_edges_without_a_contact():
    old = ((0, -500), (10, -500), (10, 900), (-1, 765), (0, 0))
    after = ((0, -500), (10, -500), (10, 900), (-1, 871), (0, 36))
    assert not same_filled_coverage([old], [after])
    result = _compare_to_oracle([_task([old], [after]), _task([after], [old])])
    assert not result.tasks[0] and result.tasks[1]


def test_cuda_preserves_overlapping_rounded_coverage_not_even_odd_fill():
    old = [((8, 1), (12, 2), (14, 8)), ((6, 7), (7, 7), (12, 13)), ((9, 3), (11, 4), (5, 11))]
    new = [((5, 5), (10, 5), (12, 7)), ((4, 4), (9, 7), (8, 5))]
    result = _compare_to_oracle([_task(old, new)])

    def winding(points):
        # The exact rational witness (168/16, 61/16) is strictly inside
        # two rounded output contours. An even-odd mask loses valid fill.
        value = 0
        for (x, y), (u, v) in zip(points, points[1:] + points[:1], strict=True):
            side = (u-x)*(61-16*y) - (v-y)*(168-16*x)
            if 16*y <= 61 < 16*v and side > 0:
                value += 1
            elif 16*v <= 61 < 16*y and side < 0:
                value -= 1
        return value

    assert sum(bool(winding(fragment.points)) for fragment in result.tasks[0]) == 2


def test_cuda_matches_checked_bridges_for_diagonal_holes_and_islands():
    outer = ((0, 0), (80, 0), (100, 100), (20, 100))
    inner = ((20, 20), (55, 30), (27, 61))
    island = _rect(28, 32, 31, 35)
    clipped = _compare_to_oracle([_task([inner], [island])]).tasks[0][0].points
    right = ((60, 53), (90, 66), (70, 77))
    specs = (
        _task([outer], [inner, right]),
        _task([outer[::-1]], [clipped, right]),
        _task([clipped, right], [outer[::-1]]),
        _task([outer], [_rect(x, y, x + 1, y + 1) for y in range(20, 70, 6) for x in range(20, 70, 6)]),
    )
    results = _compare_to_oracle(specs)
    assert results.holes > 30
    assert len(results.tasks[1]) == 2


def test_cuda_matches_checked_at_large_local_and_global_coordinates():
    x, y = -(1 << 61), 1 << 61
    width = 1 << 42
    a = _rect(x, y, x + width, y + width)
    b = _rect(x + 2, y + 3, x + width - 2, y + width - 3)
    results = _compare_to_oracle([_task([a], [b]), _task([a], [])])
    assert results.tasks[1][0].twice_area == 2 * width**2


def test_cuda_checked_sweep_with_many_tied_scanbeams():
    rng = Random(3085)
    tasks = []
    for i in range(170):
        groups = ([], [])
        for j in range(rng.randrange(2, 32)):
            x, y = rng.randrange(0, 220), rng.randrange(0, 20) * 4
            width, height = rng.randrange(1, 25), rng.randrange(1, 12) * 4
            shape = ((x, y), (x + width, y), (x + rng.randrange(-8, 8), y + height))
            groups[rng.randrange(2)].append(shape if j % 2 else shape[::-1])
        tasks.append(_task(*groups, intersection=i % 4 == 0))
    _compare_to_oracle(tasks)


def test_cuda_discards_failed_sweep_geometry_instead_of_returning_partial_results():
    good = _task([_rect(0, 0, 10, 10)], [])
    out_of_range = _task([_rect(0, 0, 1 << 53, 10)], [])
    limited = _task([_rect(i * 9, 0, i * 9 + 3, 10) for i in range(16)], [])
    results = run_cuda_sweep_tasks([good, out_of_range, limited], scratch_bytes_per_vertex=0)
    assert results.statuses == (0, 2, 1)
    assert results.tasks == ((), (), ())
    results = run_cuda_sweep_tasks([good], max_output_vertices=1)
    assert results.statuses == (5,)
    assert results.tasks == ((),)


def _buffer(polygons, layer=LayerSpec(0, 0)):
    count = len(polygons)
    return PolygonBuffer(
        vertices_xy=np.array([p for poly in polygons for p in poly], np.int64).reshape(-1, 2),
        polygon_offsets=np.array((0, *np.cumsum([len(p) for p in polygons]).tolist()), np.uint64),
        layer_ids=np.zeros(count, np.uint32),
        bboxes=np.array([polygon_bbox(p) for p in polygons], np.int64).reshape(-1, 4),
        flags=np.array([polygon_flags(p) for p in polygons], np.uint32),
        source_ids=np.arange(count, dtype=np.uint64),
        layer_table=LayerTable((layer,)),
    )


def _with_unchanged_layer(shapes):
    raw = _buffer(shapes + (_rect(20, 20, 22, 22),) * 17000)
    ids = np.ones(raw.polygon_count, np.uint32)
    ids[:len(shapes)] = 0
    return replace(raw, layer_ids=ids, layer_table=LayerTable((LayerSpec(0, 0), LayerSpec(7, 0))))


def _directional_vertices(older, newer):
    return Counter((direction, _canonical_inventory_points(f.points))
                   for direction, rows in enumerate((older, newer)) for f in rows)


def test_cuda_resident_inventory_general_coverage_and_policy():
    layer = LayerSpec(3, 5)
    outer = ((0, 0), (80, 0), (100, 100), (20, 100))
    inner = ((20, 20), (55, 30), (27, 61))
    extra = ((15, 6), (110, 55), (20, 15))
    old_poly = (outer, outer, outer[1:] + outer[:1])
    new_poly = (extra, inner)
    old, new = _buffer(old_poly, layer), _buffer(new_poly, layer)
    regions = (
        AllowedRegion((layer,), DifferenceDirection.BOTH, (30, 10, 72, 54), halo_dbu=1),
        AllowedRegion((layer,), DifferenceDirection.REMOVAL, (5, 30, 30, 65)),
    )
    reference = _exact_layer_diff_task(ExactLayerTask(layer, 1.0, old_poly, new_poly))
    policy = classify_exact_differences(ExactOracleResult((reference,)), regions).layers[0]
    inventory = build_polygon_inventory_delta(old, new)
    with run_cuda_resident_diff(old, new, regions) as result:
        assert result.stats["coverage_tasks"] == 2
        assert result.stats["policy_tasks"] > 0
        assert result.changed_count == inventory.changed_count
        key = lambda f: (f.bbox, f.twice_area, _canonical_inventory_points(f.points))
        raw = list(result.geometry(result.result.coverage))
        for direction, components in enumerate((reference.old_minus_new, reference.new_minus_old)):
            assert Counter(key(row[2]) for row in raw if row[1] == direction) == Counter(map(key, components))
        classified = list(result.geometry(result.result.policy))
        for offset, components in ((2, policy.unexpected_components), (4, policy.expected_components)):
            assert Counter((row[1] - offset, key(row[2])) for row in classified if offset <= row[1] < offset + 2) == Counter(
                (int(c.direction == DifferenceDirection.ADDITION), key(c)) for c in components
            )
        assert Counter((row[1], row[2].points) for row in result.geometry(result.result.inventory)) == Counter(
            (int(c.direction == DifferenceDirection.ADDITION), c.points) for c in (*inventory.removed, *inventory.added)
        )


def test_cuda_resident_handles_empty_inputs_and_fail_closed_workspace():
    empty = _buffer(())
    with run_cuda_resident_diff(empty, empty) as result:
        assert result.stats["coverage_tasks"] == result.changed_count == 0
    populated = _buffer((_rect(0, 0, 7, 9),))
    with pytest.raises(CudaExactDiffError, match="coverage.*workspace"):
        with run_cuda_resident_diff(populated, empty, memory_budget_bytes=64):
            pytest.fail("resource failure must not publish results")


def test_cuda_limits_batch_workspace_without_splitting_layer_geometry():
    before = _buffer((_rect(0, 0, 10, 10),))
    after = _buffer((_rect(1, -1, 8, 12),))
    with run_cuda_resident_diff(before, after) as parallel:
        expected = list(parallel.geometry(parallel.result.coverage))
        assert parallel.stats["coverage_batches"] == 1
    # Each direction fits alone but both will not fit at once.
    with run_cuda_resident_diff(before, after, memory_budget_bytes=12_000) as bounded:
        assert bounded.stats["coverage_batches"] == 2
        assert bounded.stats["coverage_tasks"] == 2
        assert list(bounded.geometry(bounded.result.coverage)) == expected


@pytest.mark.parametrize("diagonal", (False, True))
def test_cuda_sparse_proof_preserves_context_or_uses_unsplit_sweep(diagonal):
    layer = LayerSpec(0, 0)
    context = _rect(-1, -1, 10, 10)
    polygon = ((2, 2), (8, 2), (2, 7)) if diagonal else _rect(2, 2, 8, 7)

    # The same context touches the surplus on both sides but only partly
    # covers it. The rest of the layer must not be treated as changed.
    proposal = tuple((x + 7, y) for x, y in polygon)
    before, after = (context,), (context, proposal)
    reference = _exact_layer_diff_task(ExactLayerTask(layer, 1.0, before, after))
    with run_cuda_resident_diff(_with_unchanged_layer(before), _with_unchanged_layer(after)) as result:
        assert result.changed_count == 1
        assert result.stats["context_groups"] == 1
        assert bool(result.stats["sparse_decline"]) == diagonal
        assert result.stats["swept_layers"] == int(diagonal)
        rows = list(result.geometry(result.result.coverage))
        assert [(layer, side) for layer, side, _ in rows] == [(layer, 1)]
        assert Counter(_canonical_inventory_points(row[2].points) for row in rows) == Counter(
            _canonical_inventory_points(f.points) for f in reference.new_minus_old
        )


def test_cuda_unsplit_includes_distant_scanbeam_events():
    old = (((4, 6), (12, 8), (8, 13)),)
    new = (((6, 4), (13, 2), (10, 12)),)
    distant = (_rect(100, 9, 120, 10),)
    isolated = _run_unsplit_checked_oracle(_buffer(old), _buffer(new)).layers[0]
    full = _run_unsplit_checked_oracle(_buffer(old + distant), _buffer(new + distant)).layers[0]
    assert sum(f.twice_area for f in isolated.old_minus_new) == sum(f.twice_area for f in full.old_minus_new) + 1
    expected = _directional_vertices(full.old_minus_new, full.new_minus_old)
    with run_cuda_resident_diff(_with_unchanged_layer(old + distant), _with_unchanged_layer(new + distant)) as result:
        assert result.stats["swept_layers"] == 1
        assert Counter((d, _canonical_inventory_points(f.points)) for _, d, f in result.geometry(result.result.coverage)) == expected


@pytest.mark.parametrize("copies", (2048, 8192))
def test_cuda_replays_fractional_crossing_without_sweeping_unrelated_bands(copies):
    old = (((4, 6), (12, 8), (8, 13)),)
    new = (((6, 4), (13, 2), (10, 12)),)
    # This rectangle changes scanbeam rounding although it does not contact
    # the triangles. The later, Y-separated unchanged band must not inflate
    # the size of the recovery task.
    distant = (_rect(100, 9, 120, 10),)
    unchanged = tuple(_rect(i * 10, 100, i * 10 + 4, 105) for i in range(copies))
    a, b = (_buffer(polys + distant + unchanged) for polys in (old, new))
    reference = _run_unsplit_checked_oracle(a, b).layers[0]
    expected = _directional_vertices(reference.old_minus_new, reference.new_minus_old)
    budget = 6 << 20
    with run_cuda_resident_diff(a, b, memory_budget_bytes=budget, total_budget=True) as result:
        stats = result.stats
        assert stats["replay_bands"] == 2
        assert stats["replay_largest_vertices"] == 14
        assert stats["replay_largest_workspace"] < 10_000
        assert stats["device_memory"]["peak_live_bytes"] <= budget
        assert stats["device_memory"]["live_bytes"] == stats["cleanup_status"] == 0
        assert Counter((d, _canonical_inventory_points(f.points))
                       for _, d, f in result.geometry(result.result.coverage)) == expected


def test_cuda_retains_certified_groups_outside_replayed_band():
    old = (((4, 6), (12, 8), (8, 13)), _rect(2, 80, 22, 88))
    new = (((6, 4), (13, 2), (10, 12)), _rect(2, 80, 19, 88))
    reference = _run_unsplit_checked_oracle(_buffer(old), _buffer(new)).layers[0]
    with run_cuda_resident_diff(_with_unchanged_layer(old), _with_unchanged_layer(new)) as result:
        stats = result.stats
        assert stats["sparse_fractional_groups"] == stats["orthogonal_groups"] == stats["replay_bands"] == 1
        assert stats["replay_largest_vertices"] == 6
        rows = tuple(result.geometry(result.result.coverage))
        assert same_filled_coverage((f.points for _, d, f in rows if d == 0), (f.points for f in reference.old_minus_new))
        assert same_filled_coverage((f.points for _, d, f in rows if d == 1), (f.points for f in reference.new_minus_old))


def test_cuda_parallel_replay_preserves_shared_scanbeams_and_tied_crossings():
    old = ((4, 6), (12, 8), (8, 13))
    new = ((6, 4), (13, 2), (10, 12))
    distant = tuple(_rect(1000 + 12 * i, 9, 1005 + 12 * i, 10) for i in range(540))
    a, b = (_buffer(tuple(tuple((x + 40 * i, y) for x, y in poly) for i in range(20)) + distant)
            for poly in (old, new))
    ref = _run_unsplit_checked_oracle(a, b).layers[0]
    wanted = _directional_vertices(ref.old_minus_new, ref.new_minus_old)
    with run_cuda_resident_diff(a, b, memory_budget_bytes=8 << 20, total_budget=True) as result:
        got = Counter((d, _canonical_inventory_points(f.points))
                      for _, d, f in result.geometry(result.result.coverage))
        assert result.stats["replay_bands"] == 1
        assert got == wanted


@pytest.mark.parametrize("reverse", (False, True))
def test_cuda_keeps_one_sided_diagonal_fractures_local(reverse):
    shapes = (
        ((-20, -20), (-4, -20), (-4, -3)),
        ((-20, -20), (-4, -3), (-20, -3)),
        ((18, -20), (25, -20), (18, -9)),
        _rect(30, -8, 39, 1),
    )
    a, b = (shapes, ()) if reverse else ((), shapes)
    with run_cuda_resident_diff(_with_unchanged_layer(a), _with_unchanged_layer(b)) as result:
        assert result.stats["diagonal_groups"] == 1
        assert result.stats["orthogonal_groups"] == 2
        assert result.stats["sparse_decline"] == result.stats["swept_layers"] == 0
        assert result.changed_count == 4
        rows = list(result.geometry(result.result.coverage))
        assert {direction for _, direction, _ in rows} == {int(not reverse)}
        assert same_filled_coverage((f.points for _, _, f in rows), shapes)


def test_cuda_certifies_a_diagonal_contact_with_matched_context():
    old = (((0, 0), (20, 0), (20, 10)),)
    added = ((0, 0), (20, 10), (0, 10))
    before, after = _with_unchanged_layer(old), _with_unchanged_layer(old + (added,))
    with run_cuda_resident_diff(before, after) as result:
        assert result.changed_count == 1
        assert result.stats["context_records"] == 3
        assert result.stats["mixed_diagonal_groups"] == result.stats["diagonal_groups"] == 1
        assert result.stats["swept_layers"] == 0
        (_, direction, fragment), = result.geometry(result.result.coverage)
        assert direction == 1 and same_filled_coverage([fragment.points], [added])


def test_cuda_sparse_coverage_preserves_a_ring_from_mixed_source_edges():
    old = (((0, 0), (12, 0), (12, 12)), ((0, 0), (12, 12), (0, 12)))
    new = (_rect(2, 2, 10, 10),)
    with run_cuda_resident_diff(_with_unchanged_layer(old), _with_unchanged_layer(new)) as result:
        assert result.stats["coverage_tasks"] == result.stats["holes"] == 1
        assert result.stats["sparse_decline"] == result.stats["swept_layers"] == 0
        (_, direction, ring), = result.geometry(result.result.coverage)
        assert direction == 0 and ring.twice_area == 160
        bands = (_rect(0, 0, 2, 12), _rect(2, 0, 10, 2), _rect(2, 10, 10, 12), _rect(10, 0, 12, 12))
        assert same_orthogonal_filled_coverage([ring.points], bands)


def test_cuda_sparse_coverage_does_not_retain_zero_width_links_between_lobes():
    matching = _rect(4, 7, 9, 11)
    old = (_rect(4, 4, 9, 11), matching, _rect(2, 8, 9, 13))
    new = (matching,)
    full = _run_unsplit_checked_oracle(_buffer(old), _buffer(new)).layers[0]
    assert len(full.old_minus_new) == 1 and not full.new_minus_old
    with run_cuda_resident_diff(_with_unchanged_layer(old), _with_unchanged_layer(new)) as result:
        assert result.stats["sparse_decline"] == result.stats["swept_layers"] == 0
        rows = list(result.geometry(result.result.coverage))
        assert [direction for _, direction, _ in rows] == [0, 0]
        assert same_orthogonal_filled_coverage((f.points for _, _, f in rows), [full.old_minus_new[0].points])


def test_cuda_sweep_respects_python_operand_order_and_resident_identity_proof():
    old = (
        ((7, 4), (11, 4), (11, 12)), ((4, 6), (5, 5), (2, 9)), ((7, 5), (11, 4), (11, 12)),
        ((2, 7), (9, 5), (1, 11)), ((3, 6), (10, 8), (6, 10)),
    )
    new = tuple(old[i][shift:] + old[i][:shift] for i, shift in ((1, 1), (4, 1), (3, 1), (0, 1), (2, 2)))
    distant = tuple(_rect(100, y, 120, y + 1) for y in (2, 5, 7, 8))
    before, after = old + distant, new + distant
    sweeps = _compare_to_oracle([_task(before, after), _task(after, before)])
    # Clipper's rounded sweep can create apparent differences for the same
    # shape multiset. The resident engine can prove there is no change first.
    assert sweeps.tasks[0] and not sweeps.tasks[1]
    with run_cuda_resident_diff(_buffer(before), _buffer(after)) as result:
        assert result.changed_count == result.stats["swept_layers"] == 0
        assert not list(result.geometry(result.result.coverage))


def test_cuda_inventory_resolves_record_hash_collision_with_exact_vertices():
    mask = (1 << 64) - 1

    def mix(value):
        value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & mask
        value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & mask
        return value ^ (value >> 31)

    # For one-vertex records the final FNV multiplication receives the
    # same bits for these different coordinates. They must not cancel.
    start, prime = mix(1), 0x100000001b3
    y = ((start * prime) & mask) ^ (((start ^ 1) * prime) & mask)
    if y >= 1 << 63:
        y -= 1 << 64
    a, b = ((0, 0),), ((1, y),)
    with run_cuda_resident_diff(_buffer((a,)), _buffer((b,))) as result:
        assert result.stats["hash_collisions"] == 1
        assert result.changed_count == 2
        assert not list(result.geometry(result.result.coverage))
        assert {(direction, f.points) for _, direction, f in result.geometry(result.result.inventory)} == {(0, a), (1, b)}
