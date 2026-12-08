import json
from math import pi
import os
import shutil
import sys

import gdstk
import pytest

from gdsdiff import CompareConfig, LayerSpec, extract_gds_polygons
from gdsdiff import _cpu_reference, sparse_coverage
from gdsdiff._filled_coverage_audit import _proves_directional_fill
from gdsdiff._recovery_worker import RecoveryResourceError
from gdsdiff.cuda_diff import _coverage_parity, _coverage_rows, _inventory_keys
from gdsdiff.exact_diff_markdown import build_polygon_inventory_delta
from gdsdiff.exact_oracle import DiffFragment, _run_checked_layer_sweeps


@pytest.fixture
def cpu_streamed():
    from gdsdiff.backends.cpu_streamed import _library

    if sys.platform not in ("linux", "darwin") or not shutil.which(os.environ.get("CXX", "c++")):
        pytest.skip("optional host compiler unavailable")
    _library()


def _write(tmp_path, shapes):
    paths = tmp_path / "old.gds", tmp_path / "new.gds"
    for path, polygons in zip(paths, shapes):
        library = gdstk.Library(unit=1e-6, precision=1e-6)
        leaf = library.new_cell("LEAF")
        leaf.add(gdstk.FlexPath([(0, 0), (3, 0)], 1, simple_path=True, layer=2, datatype=5))
        top = library.new_cell("TOP")
        top.add(gdstk.Reference(leaf, (100, 20), x_reflection=True, rotation=pi / 2), *polygons)
        library.new_cell("UNSELECTED").add(gdstk.rectangle((1, 1), (2, 2), layer=100))
        library.write_gds(path)
    return paths


def test_layer_reference_keeps_touching_context_inventory_and_selection(tmp_path, monkeypatch):
    common = gdstk.rectangle((0, 0), (8, 6), layer=7, datatype=3)
    a = gdstk.rectangle((4, 0), (12, 6), layer=7, datatype=3)
    b = gdstk.rectangle((4, 0), (14, 6), layer=7, datatype=3)
    paths = _write(tmp_path, ((a, common, a.copy()), (common.copy(), b)))
    buffers = tuple(extract_gds_polygons(path, top_name="TOP").buffer for path in paths)
    expected = _run_checked_layer_sweeps(*buffers)
    expected_inventory = build_polygon_inventory_delta(*buffers)
    monkeypatch.setattr(_cpu_reference, "_PROOF_MIN_VERTICES", 1)
    monkeypatch.setattr(_cpu_reference, "_UNSPLIT_WORK_BYTES", 0)
    result = _cpu_reference._run_file_cpu_reference(CompareConfig(*paths, top="TOP"))
    assert result.scope == {"identical_record_layers": 1, "winding_certified_layers": 1,
                            "partition_exact_layers": 0, "unsplit_layers": 0}
    assert result.counts == {LayerSpec(2, 5): (1, 1), LayerSpec(7, 3): (3, 2)}
    assert _coverage_parity(_coverage_rows(result.exact_result), _coverage_rows(expected))[0]
    assert _inventory_keys(result.inventory) == _inventory_keys(expected_inventory)
    assert len(result.inventory.removed) == 2 and len(result.inventory.added) == 1


def test_fractional_group_uses_checked_unsplit_or_fails_closed(tmp_path, monkeypatch):
    a = gdstk.Polygon(((0, 0), (7, 0), (0, 5)), layer=7)
    b = gdstk.Polygon(((0, 2), (8, -2), (3, 6)), layer=7)
    paths = _write(tmp_path, ((a,), (b,)))
    config = CompareConfig(*paths, top="TOP", layers="7:0")
    expected = _run_checked_layer_sweeps(*(extract_gds_polygons(path, top_name="TOP", layers="7:0").buffer for path in paths))
    monkeypatch.setattr(_cpu_reference, "_PROOF_MIN_VERTICES", 1)
    result = _cpu_reference._run_file_cpu_reference(config)
    assert result.exact_result == expected
    assert result.scope == {"identical_record_layers": 0, "winding_certified_layers": 0,
                            "partition_exact_layers": 0, "unsplit_layers": 1}
    monkeypatch.setattr(_cpu_reference, "_UNSPLIT_WORK_BYTES", 0)
    with pytest.raises(RecoveryResourceError, match="layer 7:0.*oversized unsplit GDSTK sweep"):
        _cpu_reference._run_file_cpu_reference(config)


def test_oversized_layer_can_compare_complete_regions_across_strict_x_gaps(tmp_path, monkeypatch):
    paths = _write(tmp_path, tuple(tuple(gdstk.rectangle((i, 0), (i + width, 5), layer=7)
                                       for i in range(0, 1200, 20)) for width in (5, 7)))
    config = CompareConfig(*paths, top="TOP", layers="7:0")
    buffers = tuple(extract_gds_polygons(path, top_name="TOP", layers="7:0").buffer for path in paths)
    monkeypatch.setattr(_cpu_reference, "_UNSPLIT_WORK_BYTES", 20_000)
    result = _cpu_reference._run_file_cpu_reference(config)
    assert result.scope["partition_exact_layers"] == 1
    assert _coverage_parity(_coverage_rows(result.exact_result), _coverage_rows(_run_checked_layer_sweeps(*buffers)))[0]
    assert _inventory_keys(result.inventory) == _inventory_keys(build_polygon_inventory_delta(*buffers))


def test_inventory_does_not_treat_a_crossed_four_corner_path_as_a_rectangle(tmp_path):
    rectangle = gdstk.rectangle((0, 0), (3, 4), layer=7)
    crossed = gdstk.Polygon(((0, 0), (3, 4), (0, 4), (3, 0)), layer=7)
    paths = _write(tmp_path, ((rectangle,), (crossed,)))
    old, new = (extract_gds_polygons(path, top_name="TOP", layers="7:0").buffer for path in paths)
    assert build_polygon_inventory_delta(old, new).changed_count == 2


def test_directional_proof_verifies_the_hole_and_rejects_double_counted_coverage():
    def rect(x0, y0, x1, y1):
        return (x0, y0), (x1, y0), (x1, y1), (x0, y1)

    outer, inner = rect(0, 0, 10, 10), rect(2, 2, 8, 8)
    frame = rect(0, 0, 2, 10), rect(8, 0, 10, 10), rect(2, 0, 8, 2), rect(2, 8, 8, 10)
    assert _proves_directional_fill((outer[::-1],), (inner,), frame)
    assert not _proves_directional_fill((outer,), (inner,), (outer, inner[::-1]))
    assert not _proves_directional_fill((outer,), (inner,), (*frame, frame[0]))


def test_certification_discards_silently_wrong_hole_output(monkeypatch):
    outer = ((0, 0), (12, 0), (0, 12))
    inner = ((2, 2), (5, 2), (2, 5))
    difference = sparse_coverage._difference
    artificial_output = DiffFragment(outer, (0, 0, 12, 12), 144)

    def unchecked_hole(layer, subject, clip, *, reflect):
        return (artificial_output,) if reflect == (1, 1) else difference(layer, subject, clip, reflect=reflect)

    monkeypatch.setattr(sparse_coverage, "_difference", unchecked_hole)
    fragments, reflected = sparse_coverage._certified_difference(LayerSpec(7, 0), (outer,), (inner,))
    assert reflected and sum(fragment.twice_area for fragment in fragments) == 135
    assert _proves_directional_fill((outer,), (inner,), (f.points for f in fragments))


def test_small_symbolic_input_routes_a_large_expansion_to_layer_reference(tmp_path):
    path = tmp_path / "array.gds"
    library = gdstk.Library(unit=1e-6, precision=1e-6)
    leaf = library.new_cell("LEAF")
    leaf.add(gdstk.rectangle((0, 0), (2, 2), layer=1))
    library.new_cell("TOP").add(gdstk.Reference(leaf, columns=1000, rows=1000, spacing=(10, 20)))
    library.write_gds(path)
    assert path.stat().st_size < 1000
    assert _cpu_reference._large_reference_inputs(CompareConfig(path, path, top="TOP"))


def test_reference_refuses_a_giant_repetition_before_gdstk_flattening(tmp_path):
    from gdsdiff.gds_metadata import read_gds_metadata

    path = tmp_path / "array.gds"
    library = gdstk.Library(unit=1e-6, precision=1e-6)
    leaf = library.new_cell("leaf")
    leaf.add(gdstk.rectangle((0, 0), (1, 1), layer=7))
    library.new_cell("TOP").add(gdstk.Reference(leaf, columns=32000, rows=32000, spacing=(2, 2)))
    library.write_gds(path)
    meta = read_gds_metadata(path)
    with pytest.raises(RecoveryResourceError, match="1,024,000,000 records.*no layer was flattened"):
        _cpu_reference._read_layer(meta, "TOP", LayerSpec(7, 0), meta.precision_m, True)


def test_layer_reference_rejects_input_changes_between_reads(tmp_path, monkeypatch):
    a = gdstk.rectangle((0, 0), (3, 4), layer=7)
    paths = _write(tmp_path, ((a,), (a.copy(),)))
    read = _cpu_reference._read_layer

    def changed(*args):
        result = read(*args)
        state = paths[1].stat()
        os.utime(paths[1], ns=(state.st_atime_ns, state.st_mtime_ns + 1_000_000_000))
        return result

    monkeypatch.setattr(_cpu_reference, "_read_layer", changed)
    with pytest.raises(ValueError, match="GDS input changed"):
        _cpu_reference._run_file_cpu_reference(CompareConfig(*paths, top="TOP"))


def test_host_replay_keeps_full_minima_order_and_fractional_crossings(tmp_path, cpu_streamed):
    from gdsdiff.backends.cpu_streamed import _sweep_layer
    from gdsdiff.backends.cuda_exact import _GeometrySpill

    layer = LayerSpec(7, 0)
    triangles = (((0, 0), (7, 0), (0, 5)), ((0, 2), (8, -2), (3, 6)))
    shapes = tuple(tuple(gdstk.Polygon([(i * 12 + x, 20 * j + y) for x, y in points], layer=7)
                         for j in range(6) for i in range(450)) for points in triangles)
    paths = _write(tmp_path, shapes)
    buffers = tuple(extract_gds_polygons(path, top_name="TOP", layers="7:0").buffer for path in paths)
    packed = tmp_path / "sweep"
    stats = _sweep_layer(*buffers, task=0, path=packed, memory=32 << 20, disk=16 << 20)
    assert stats.bands > 1 and stats.peak <= 32 << 20
    with packed.open("rb") as f:
        spill = _GeometrySpill(f.fileno(), stats.largest_row)
        rows = (((layer, row.kind), DiffFragment(points[:], row.box.tuple(), row.twice_area))
                for row, points in spill.rows(stats.rows, stats.vertices))
        assert _coverage_parity(rows, _coverage_rows(_run_checked_layer_sweeps(*buffers)))[0]
    with pytest.raises(RecoveryResourceError, match="scratch allowance"):
        _sweep_layer(*buffers, task=0, path=packed, memory=1 << 20, disk=16 << 20)
    assert not packed.exists()


def test_streamed_cpu_emits_exact_policy_and_inventory_without_a_gpu(tmp_path, monkeypatch, cpu_streamed):
    from time import perf_counter

    from gdsdiff import AllowedRegion, DifferenceDirection, classify_exact_differences
    from gdsdiff import api
    from gdsdiff.cuda_diff import _policy_rows
    from gdsdiff.report import _report_samples_only

    paths = _write(tmp_path, (
        [gdstk.rectangle((0, 0), (12, 8), layer=7), gdstk.rectangle((22, 8), (27, 12), layer=7)],
        [gdstk.rectangle((1, 1), (5, 6), layer=7), gdstk.rectangle((21, 8), (26, 12), layer=7)],
    ))
    layer = LayerSpec(7, 0)
    masks = (AllowedRegion(layers=(layer,), direction=DifferenceDirection.BOTH, bbox=(0, 0, 8, 8)),)
    config = CompareConfig(*paths, top="TOP", layers="7:0", backend="cpu", allowed_regions=masks)
    buffers = tuple(extract_gds_polygons(path, top_name="TOP", layers="7:0").buffer for path in paths)
    expected = _run_checked_layer_sweeps(*buffers)
    expected_policy = classify_exact_differences(expected, masks)
    expected_inventory = build_polygon_inventory_delta(*buffers)

    def refuse(*args, **kwargs):
        raise RecoveryResourceError("simulated oversized GDSTK sweep")

    monkeypatch.setattr(api, "_compare_gds_files", refuse)
    monkeypatch.setattr(api, "_large_reference_inputs", lambda *_a, **_k: True)
    options = dict(exact=False, audit_cpu_oracle=False, exact_component_backend="none", backend_info={"name": "cpu"},
                   start=perf_counter(), command=(), exact_diff_markdown_path=tmp_path / "exact_diff.md",
                   diff_gds_path=tmp_path / "diff.gds", markdown_path=tmp_path / "history.md")
    result = api._bounded_cpu_attempt(config, options, False, None)
    assert result.report.exact_verification_complete
    assert result.report.exact_fallback["cpu_streamed"]["used"]
    assert _coverage_parity(_coverage_rows(result.exact_result), _coverage_rows(expected))[0]
    assert _coverage_parity(_policy_rows(result.policy_result), _policy_rows(expected_policy))[0]
    assert result.report.inventory_delta_count == expected_inventory.changed_count
    rows = result.report.to_json_dict()["layers"]
    options.update(diff_gds_path=None)
    with _report_samples_only(True):
        cli = api._bounded_cpu_attempt(config, options, True, None)
    assert not cli.exact_result.layers
    assert cli.report.to_json_dict()["layers"] == rows
    assert cli.report.artifacts["vertex_sidecar"]


def test_host_replay_checks_dense_contour_joins_and_holes(tmp_path, cpu_streamed):
    from gdsdiff.backends.cpu_streamed import _sweep_layer
    from gdsdiff.backends.cuda_exact import _GeometrySpill

    count = 2200
    marker = gdstk.rectangle((20, -1), (21, count * 12 + 10), layer=7)
    frames = [gdstk.rectangle((a, y + b), (u, y + v), layer=7)
              for y in range(0, count * 12, 12)
              for a, b, u, v in ((0, 0, 10, 2), (0, 0, 2, 10), (8, 0, 10, 10), (0, 8, 10, 10))]
    paths = _write(tmp_path, ((marker,), (marker.copy(), *frames)))
    bounds = "7:0"
    buffers = tuple(extract_gds_polygons(path, top_name="TOP", layers=bounds).buffer for path in paths)
    target = tmp_path / "joined"
    stats = _sweep_layer(*buffers, task=0, path=target, memory=64 << 20, disk=16 << 20)
    assert stats.rows == count
    with target.open("rb") as f:
        spill = _GeometrySpill(f.fileno(), stats.largest_row)
        for row, points in spill.rows(stats.rows, stats.vertices):
            assert row.kind == 1 and row.twice_area == 2 * (100 - 36)
            assert len(points) > 8, "the covered outer contour must preserve a linked hole"


def test_inventory_renderer_keeps_duplicate_anchors_across_batches(tmp_path, cpu_streamed):
    from gdsdiff.backends.cpu_streamed import _sweep_layer, _write_inventory

    cycle = ((0, 0), (6, 0), (6, 3), (0, 3))
    rotated = cycle[1:] + cycle[:1]
    shapes = [gdstk.Polygon((cycle, rotated)[i % 2], layer=7) for i in range(2053)]
    shapes.append(gdstk.rectangle((10, 1), (15, 9), layer=7))
    paths = _write(tmp_path, ((), shapes))
    buffers = tuple(extract_gds_polygons(path, top_name="TOP", layers="7:0").buffer for path in paths)
    spill, md, sidecar = (tmp_path / name for name in ("spill", "inventory.md", "vertices.jsonl"))
    _sweep_layer(*buffers, task=0, path=spill, memory=16 << 20, disk=16 << 20, inventory=True)
    with spill.open("rb") as f:
        _write_inventory(f.fileno(), (LayerSpec(7, 0),), md, sidecar, 2)
    rows = list(map(json.loads, sidecar.read_text().splitlines()))
    assert len(rows) == 2054
    assert [row["id"] for row in rows] == [f"inventory-{i:06d}" for i in range(1, 2055)]
    assert rows[-1]["bbox_dbu"] == [10, 1, 15, 9]
    anchors = {row["points_sha256"]: row["id"] for row in rows}
    assert len(anchors) == 3
    for row, markdown in zip(rows, md.read_text().splitlines(), strict=True):
        assert f"`{anchors[row['points_sha256']]}`" in markdown
