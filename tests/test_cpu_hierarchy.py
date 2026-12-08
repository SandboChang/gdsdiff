from collections import Counter
import json
from math import pi
import os
import subprocess
import sys
import weakref

import gdstk
import pytest

from gdsdiff import CompareConfig, LayerSpec, compare_gds_files, extract_gds_polygons
from gdsdiff import api
from gdsdiff._cpu_hierarchy import _try_cpu_hierarchy
from gdsdiff._cpu_reference import _large_reference_inputs, _run_file_cpu_reference
from gdsdiff._streamed_gds import Source
from gdsdiff.backends import cuda_ctypes
from gdsdiff.backends.polygon_extract_ctypes import NativePolygonExtraction
from gdsdiff.cli import main
from gdsdiff.exact_diff_markdown import _canonical_inventory_points
from gdsdiff.native import NativeCapabilities


LAYER = LayerSpec(7, 3)


def _rectangle(corner, far):
    return gdstk.rectangle(corner, far, layer=LAYER.layer, datatype=LAYER.datatype)


def _pair(tmp_path, populate):
    paths = (tmp_path / "old.gds", tmp_path / "new.gds")
    for side, path in enumerate(paths):
        library = gdstk.Library(unit=1e-6, precision=1e-6)
        populate(library, library.new_cell("top"), side)
        library.write_gds(path, max_points=0)
    return paths


def _exact_rows(result):
    return Counter((layer.layer, side, _canonical_inventory_points(fragment.points)) for layer in result.exact_result.layers
                   for side, group in enumerate((layer.old_minus_new, layer.new_minus_old)) for fragment in group)


def _inventory_rows(result):
    return Counter((row.layer, row.datatype, row.direction, _canonical_inventory_points(row.points))
                   for row in result.inventory.removed + result.inventory.added)


def _stream_matches_reference(config):
    expected = _run_file_cpu_reference(config)
    actual, why = _try_cpu_hierarchy(config)
    assert actual is not None, why
    assert _exact_rows(actual) == _exact_rows(expected)
    assert _inventory_rows(actual) == _inventory_rows(expected)
    assert actual.counts == expected.counts
    for a, b in zip(actual.inputs, expected.inputs):
        assert (a["polygon_count"], a["vertex_count"], a["selected_top"]) == (
            b["polygon_count"], b["vertex_count"], b["selected_top"],
        )
    return actual


@pytest.mark.parametrize("reverse", (False, True))
def test_cpu_hierarchy_keeps_touching_context_and_full_multiplicity(tmp_path, reverse):
    def panels(lib, top, side):
        leaf = lib.new_cell(("stable_before", "stable_after")[side])
        leaf.add(_rectangle((6, -3), (9, 10)))
        top.add(gdstk.Reference(leaf), gdstk.Reference(leaf, (50, 50)))
        if side:
            top.add(_rectangle((1, 0), (11, 10)))
        else:
            top.add(_rectangle((0, 0), (8, 10)), _rectangle((0, 0), (8, 10)))
        # Selected layers, not the library's aggregate tags.
        top.add(gdstk.rectangle((600, side), (610, side + 1), layer=3, datatype=7))

    inputs = _pair(tmp_path, panels)
    result = _stream_matches_reference(CompareConfig(*(inputs[::-1] if reverse else inputs), layers="7:3"))
    assert result.scope["paired_cells"] == 2
    assert result.scope["skipped_records"] >= 4
    assert result.scope["changed_records"] == 3
    assert result.scope["context_records"] == 5
    layer, = result.exact_result.layers
    assert (layer.old_minus_new_twice_area, layer.new_minus_old_twice_area) == ((40, 20) if reverse else (20, 40))


@pytest.mark.parametrize("zero_pitch", (False, True))
def test_cpu_hierarchy_reconciles_split_arrays_as_full_record_multisets(tmp_path, zero_pitch):
    pitch = 0 if zero_pitch else 10

    def populate(lib, top, side):
        leaf = lib.new_cell("leaf")
        leaf.add(_rectangle((0, 0), (3, 4)))
        parts = ((0, 80), (80, 160)) if side else ((0, 240),)
        for start, length in parts:
            top.add(gdstk.Reference(leaf, (start * pitch, 0), columns=length, rows=1, spacing=(pitch, 0)))

    result = _stream_matches_reference(CompareConfig(*_pair(tmp_path, populate)))
    assert result.exact_result.equivalent and result.inventory.changed_count == 0
    assert result.scope["residual_records"] == 480
    assert result.scope["residual_visits"] == (3 if zero_pitch else 480)
    assert result.scope["context_records"] == 0


def test_cpu_hierarchy_reconciles_different_child_placements_and_rotated_arrays(tmp_path):
    def populate(lib, top, side):
        leaf = lib.new_cell("leaf")
        leaf.add(_rectangle((0, 0), (3, 4)))
        branch = lib.new_cell("branch")
        branch.add(gdstk.Reference(leaf, (8, 0), columns=5, rows=4, spacing=(8, 7),
                                   rotation=pi / 2, x_reflection=True))
        positions = [(20, -10), (80, 100)]
        top.add(*(gdstk.Reference(branch, position) for position in (reversed(positions) if side else positions)))
        # Reflexively pair the common branches regardless of order. The
        # extra branch has an entirely different placement.
        if side:
            top.add(gdstk.Reference(branch, (140, 100)))

    result = _stream_matches_reference(CompareConfig(*_pair(tmp_path, populate)))
    assert result.scope["paired_cells"] == 3
    assert result.scope["skipped_records"] == 80
    assert result.scope["changed_records"] == 20


def test_cpu_hierarchy_checks_vertices_even_when_all_record_metadata_matches(tmp_path):
    def populate(lib, top, side):
        triangle = ((0, 0), (10, 0), (10 * side, 10))
        top.add(gdstk.Polygon(triangle, layer=7, datatype=3))

    result = _stream_matches_reference(CompareConfig(*_pair(tmp_path, populate)))
    assert result.scope["changed_records"] == 2
    assert result.scope["skipped_records"] == 0
    (layer,) = result.exact_result.layers
    assert (layer.old_minus_new_twice_area, layer.new_minus_old_twice_area) == (50, 50)


def test_cpu_hierarchy_keeps_context_at_closed_bbox_boundaries(tmp_path):
    def populate(lib, top, side):
        leaf = lib.new_cell("leaf")
        leaf.add(_rectangle((8, 0), (10, 2)))
        top.add(gdstk.Reference(leaf), _rectangle((side, 0), (8 - side, 2)))

    result = _stream_matches_reference(CompareConfig(*_pair(tmp_path, populate)))
    assert result.scope["context_records"] == 4
    assert result.exact_result.layers[0].old_minus_new_twice_area == 8


def test_cpu_hierarchy_invalidates_work_if_source_changes(tmp_path, monkeypatch):
    inputs = _pair(tmp_path, lambda lib, top, side: top.add(_rectangle((side, 0), (8 + side, 10))))
    read = Source.raw

    def modified(self, row):
        result = read(self, row)
        path = self.file.path
        state = path.stat()
        os.utime(path, ns=(state.st_atime_ns, state.st_mtime_ns + 1_000_000_000))
        return result

    monkeypatch.setattr(Source, "raw", modified)
    with pytest.raises(ValueError, match="GDS input changed"):
        _try_cpu_hierarchy(CompareConfig(*inputs))


def test_cpu_hierarchy_does_not_hide_fractional_rounding_with_a_local_boolean(tmp_path):
    def populate(lib, top, side):
        points = ((0, 2), (8, -2), (3, 6)) if side else ((0, 0), (7, 0), (0, 5))
        top.add(gdstk.Polygon(points, layer=7, datatype=3))

    config = CompareConfig(*_pair(tmp_path, populate))
    result, why = _try_cpu_hierarchy(config)
    assert result is None and "unrounded source fill" in why


def test_oversized_cpu_array_refuses_before_expanding_or_opening_the_oracle(tmp_path, monkeypatch):
    from gdsdiff import _cpu_hierarchy
    from gdsdiff._recovery_worker import RecoveryResourceError

    def populate(lib, top, side):
        leaf = lib.new_cell("leaf")
        leaf.add(_rectangle((0, 0), (2 + side, 2)))
        top.add(gdstk.Reference(leaf, columns=32000, rows=32000, spacing=(10, 10)))

    def forbidden(*args, **kwargs):
        pytest.fail("attempted to enumerate a billion placements")

    monkeypatch.setattr(_cpu_hierarchy, "_residual_records", forbidden)
    config = CompareConfig(*_pair(tmp_path, populate), memory_budget_bytes=256 << 20)
    with pytest.raises(RecoveryResourceError, match="packed layer 7:3.*no layer was flattened"):
        _try_cpu_hierarchy(config)


@pytest.mark.parametrize("feature", ("path", "angle"))
def test_unsupported_cpu_stream_input_delegates_to_gdstk(tmp_path, monkeypatch, feature):
    def populate(lib, top, side):
        if feature == "path":
            top.add(gdstk.FlexPath([(0, 0), (10 + side, 0)], 2, layer=7, datatype=3, simple_path=True))
        else:
            leaf = lib.new_cell("leaf")
            leaf.add(_rectangle((0, 0), (8 + side, 10)))
            top.add(gdstk.Reference(leaf, rotation=pi / 7))

    inputs = _pair(tmp_path, populate)
    monkeypatch.setattr(api, "_large_reference_inputs", lambda config, **kwargs: True)
    # Inject the routing decision in the same interpreter as the comparison.
    monkeypatch.setattr(api, "_isolated_cpu_job", api._cpu_job)
    output = tmp_path / "report.json"
    assert main([*map(str, inputs), "--backend", "cpu", "--quiet", "--json-report", str(output)]) == 1
    report = json.loads(output.read_text())
    assert report["exact_verification_complete"]
    assert report["backend"]["evidence_engine_selected"] == "gdstk-oracle"
    hierarchy = report["exact_fallback"]["cpu_hierarchy"]
    assert not hierarchy["used"] and ("0x09" if feature == "path" else "reference angle") in hierarchy["decline_reason"]


def test_normal_cpu_fallback_skips_a_million_placements_without_native_tools(tmp_path):
    def populate(lib, top, side):
        leaf = lib.new_cell("leaf")
        leaf.add(_rectangle((0, 0), (3, 4)))
        top.add(gdstk.Reference(leaf, columns=1000, rows=1000, spacing=(10, 20)))
        if side:
            top.add(_rectangle((9100, 3), (9108, 7)))

    out = tmp_path / "out"
    command = [sys.executable, "-m", "gdsdiff", *map(str, _pair(tmp_path, populate)), "--quiet", "--output-dir", str(out)]
    result = subprocess.run(command, env=os.environ | {"CUDA_VISIBLE_DEVICES": "", "PATH": "", "OPENBLAS_NUM_THREADS": "1"},
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 1, result.stderr
    report = json.loads((out / "report.json").read_text())
    assert report["backend"]["evidence_engine_selected"] == "cpu-hierarchy"
    assert not report["backend"]["gpu_work_performed"]
    assert report["exact_verification_complete"] and report["coverage_component_count"] == 1
    stats = report["exact_fallback"]["cpu_hierarchy"]
    assert stats["skipped_records"] == 2_000_000 and stats["residual_visits"] == 1
    assert stats["changed_records"] == 1 and stats["context_records"] == 3
    assert 0 < stats["worker"]["host_peak_rss_bytes"] < 128 << 20
    assert report["old_input"]["polygon_count"] == 1_000_000
    assert report["layers"][0]["new_minus_old_area_dbu2"] == "29"


def test_production_admission_does_not_assume_equal_sized_cell_definitions(tmp_path):
    def populate(lib, top, side):
        leaf = lib.new_cell("large_leaf")
        leaf.add(*(_rectangle((0, 3 * i), (2, 3 * i + 2)) for i in range(660)))
        top.add(gdstk.Reference(leaf, columns=900, rows=1, spacing=(10, 0)))
        for i in range(29):
            lib.new_cell(f"unused_{i}")

    paths = _pair(tmp_path, populate)
    config = CompareConfig(*paths, backend="cpu", top="top")
    assert not _large_reference_inputs(config)
    assert _large_reference_inputs(config, conservative=True)
    result = compare_gds_files(config)
    assert result.exit_code == 0
    assert result.report.exact_fallback["cpu_hierarchy"]["skipped_records"] == 1_188_000


@pytest.mark.parametrize("required", (False, True))
def test_gpu_vram_failure_releases_buffers_before_starting_cpu_stream(tmp_path, monkeypatch, required):
    paths = _pair(tmp_path, lambda lib, cell, side: cell.add(_rectangle((side, 0), (8 + side, 10))))
    monkeypatch.setattr(api, "discover_native_capabilities",
                        lambda: NativeCapabilities("test", False, False, True, False, False, False, ()))
    monkeypatch.setattr(api, "_large_reference_inputs", lambda config, **kwargs: True)
    events = []
    buffers = []

    def native_inputs(*args, **kwargs):
        pair = tuple(NativePolygonExtraction(p, "top", extract_gds_polygons(p).buffer) for p in paths)
        buffers.extend(weakref.ref(item.buffer) for item in pair)
        return (*pair, {})

    def device_memory_exhausted(*args):
        events.append("oom")
        raise cuda_ctypes.CudaCtypesUnavailable("CUDA error: out of memory")

    def in_process(target, *args, worker_memory=None, **kwargs):
        assert all(ref() is None for ref in buffers)
        if target is api._cpu_job:
            return target(*args)
        assert target is _try_cpu_hierarchy
        events.append("cpu")
        return target(*args, **kwargs)

    monkeypatch.setattr(api, "_gpu_polygon_native_inputs", native_inputs)
    monkeypatch.setattr(api, "_native_buffers_rectangle_coverage_eligible", lambda *args: False)
    monkeypatch.setattr(cuda_ctypes, "run_cuda_polygon_record_delta", device_memory_exhausted)
    monkeypatch.setattr(cuda_ctypes, "release_cuda_device_memory", lambda: events.append("release"))
    monkeypatch.setattr(api, "run_cpu_recovery", in_process)
    result = compare_gds_files(CompareConfig(*paths, backend="cuda", evidence_engine="gpu-polygon", require_gpu=required))
    assert events == ["oom", "release", "cpu"]
    assert result.exit_code == (2 if required else 1)
    assert result.report.exact_verification_complete and not result.report.backend["gpu_work_performed"]
    assert result.report.exact_fallback["cpu_hierarchy"]["used"]
    assert result.report.exact_fallback["failures"] == [{"stage": "gpu-record-delta", "reason": "CUDA error: out of memory"}]


def test_explicit_gdstk_reference_does_not_use_production_stream(tmp_path, monkeypatch):
    paths = _pair(tmp_path, lambda lib, cell, side: cell.add(_rectangle((side, 0), (8 + side, 10))))
    monkeypatch.setattr(api, "_large_reference_inputs", lambda config: True)

    def forbidden(*args, **kwargs):
        pytest.fail("independent reference called the production hierarchy stream")

    monkeypatch.setattr("gdsdiff._cpu_hierarchy._try_cpu_hierarchy", forbidden)
    result = compare_gds_files(CompareConfig(*paths, backend="cpu", evidence_engine="gdstk-oracle"))
    assert result.report.exact_verification_complete
    assert "cpu_hierarchy" not in result.report.exact_fallback
