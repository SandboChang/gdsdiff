from __future__ import annotations

import json
from datetime import date, datetime, timezone

import gdstk
import numpy as np
import pytest

from gdsdiff import (
    AllowedRegion,
    CompareReport,
    CompareStatus,
    DifferenceDirection,
    DiffFragment,
    ExactOracleResult,
    LayerExactDiff,
    LayerSpec,
    build_polygon_inventory_delta,
    classify_exact_differences,
    render_design_history_entry,
    render_exact_diff_markdown,
    run_full_exact_oracle,
    validate_report_dict,
    write_diff_gds,
    write_exact_diff_markdown,
)
from gdsdiff.geometry import LayerTable, PolygonBuffer, polygon_bbox, polygon_twice_area
from gdsdiff.report import build_layer_reports


def test_positioned_spill_read_preserves_the_shared_cursor(tmp_path):
    from gdsdiff._temp_storage import _read_spill_at_with_seek

    with (tmp_path / "packet").open("w+b", buffering=0) as source:
        source.write(b"0123456789")
        source.seek(7)
        assert _read_spill_at_with_seek(source.fileno(), 4, 1) == b"1234"
        assert source.read() == b"789"


def test_vertex_json_streams_one_contour_in_bounded_chunks_and_keeps_original_bytes():
    import hashlib
    from io import StringIO
    from types import SimpleNamespace
    from gdsdiff.exact_diff_markdown import _VERTEX_CHUNK, _write_sidecar_row

    class Points:
        def __len__(self):
            return 2 * _VERTEX_CHUNK + 1

        def __getitem__(self, key):
            assert isinstance(key, slice) and key.stop - key.start <= _VERTEX_CHUNK
            return tuple((i, -i) for i in range(*key.indices(len(self))))

    rows = Points()
    xy = [[i, -i] for i in range(len(rows))]
    digest = hashlib.sha256(json.dumps(xy, separators=(",", ":")).encode()).hexdigest()
    dst = StringIO()
    record = SimpleNamespace(points=rows, bbox=(0, -len(rows) + 1, len(rows) - 1, 0), area_dbu2_string="0", twice_area=0)
    _write_sidecar_row(dst, record, "coverage-000001", "coverage_component", "coverage_after_only", 1, 0)
    expected = dict(id="coverage-000001", kind="coverage_component", direction="coverage_after_only", layer=1,
                    datatype=0, bbox_dbu=record.bbox, area_dbu2="0", twice_area_dbu2=0, vertex_count=len(rows),
                    points_sha256=digest, vertices_dbu=xy)
    assert dst.getvalue() == json.dumps(expected, sort_keys=True, separators=(",", ":")) + "\n"


def test_cli_report_sample_never_builds_all_summaries_and_matches_public_api(monkeypatch):
    from gdsdiff import report
    from gdsdiff.policy import LayerPolicyResult

    layer = LayerSpec(7, 0)
    fragments = tuple(DiffFragment(((i, 0), (i + 1, 0), (i, 1)), (i, 0, i + 1, 1), 1) for i in range(150))
    exact = ExactOracleResult((LayerExactDiff(layer, fragments, (), fragments),))
    policy = classify_exact_differences(exact, ())
    full, = build_layer_reports(exact, policy_result=policy)
    monkeypatch.setattr(LayerPolicyResult, "components", property(lambda *_: pytest.fail("computed the full summary")))
    with report._report_samples_only(True):
        short, = build_layer_reports(exact, policy_result=policy)
    assert len(short.components) == 100 and len(full.components) == 150
    assert short.to_json() == full.to_json()


def test_spilled_policy_preserves_preview_anchors_and_report(tmp_path):
    from ctypes import c_int64
    from gdsdiff import CompareConfig
    from gdsdiff.backends.cuda_exact import ResidentEvidence, _Box, _ResidentResult, _Row, _GeometrySpill
    from gdsdiff.cuda_diff import _classify, _materialize
    from gdsdiff.exact_diff_markdown import _PackedInventorySummary, _write_packed_exact_diff_markdown
    from gdsdiff.report import _report_samples_only

    layer = LayerSpec(7, 0)
    xy = ((0, 0), (1, 0), (0, 1))
    cases = [(5, xy)] + [(2, xy)] * 101 + [(2, ((3, 0), (4, 0), (3, 1)))]
    temporary = tmp_path / "packed"
    data = _ResidentResult()
    data.policy.counts.rows = len(cases)
    data.policy.counts.vertices = 3 * len(cases)
    with temporary.open("w+b") as stream:
        for kind, points in cases:
            stream.write(bytes(_Row(_Box(*polygon_bbox(points)), 1, 0, 0, 3, 0, kind)))
            stream.write(bytes((c_int64 * 6)(*(v for point in points for v in point))))
        stream.flush()
        evidence = ResidentEvidence((layer,), data, geometry_spills=(None, _GeometrySpill(stream.fileno(), 3), None))
        config = CompareConfig(tmp_path / "a.gds", tmp_path / "b.gds")
        exact, policy = _materialize(evidence, config, packed=True)
        full_exact, full_policy = _materialize(evidence, config)
        assert policy.expected_twice_area == 1 and policy.unexpected_twice_area == 102
        with _report_samples_only(True):
            short = build_layer_reports(exact, policy_result=policy)
        assert short[0].to_json() == build_layer_reports(full_exact, policy_result=full_policy)[0].to_json()

        options = dict(title="Test", source_mode="test", inventory=_PackedInventorySummary(0, 0, ()),
                       append_inventory=lambda *_: None, generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
        path = tmp_path / "exact_diff.md"
        first = _write_packed_exact_diff_markdown(full_policy, path, **options)
        expected = path.read_bytes(), first.vertex_sidecar_path.read_bytes()
        second = _write_packed_exact_diff_markdown(
            policy, path, **options,
            ordered_components=(_classify(tag, k, f) for tag, k, f in evidence.geometry(data.policy, packed=True)),
        )
        assert (path.read_bytes(), second.vertex_sidecar_path.read_bytes()) == expected
        assert b"`coverage-000102`" in expected[0]
        stream.truncate(stream.tell() - 1)
        with pytest.raises(ValueError, match="invalid geometry spill"):
            tuple(evidence.geometry(data.policy, packed=True))


def test_compatible_packets_spill_without_rebuilding_full_output():
    from contextlib import ExitStack
    from gdsdiff.backends.cuda_exact import (
        ResidentEvidence, _Box, _Counts, _JoinedEvidence, _Point, _ResidentResult, _Row, _SweepResult,
    )

    count = 85
    xy = (_Point * 3)(*(_Point(*p) for p in ((0, 0), (1, 0), (0, 1))))
    rows = (_Row * count)(*(_Row(_Box(0, 0, 1, 1), 1, 0, 0, 3, 0, 1) for _ in range(count)))
    # Normal resident packets pack one vertex sequence per output row.
    points = (_Point * (count * 3))(*(p for _ in rows for p in xy))
    for i, row in enumerate(rows):
        row.vertex_offset = 3 * i
    packet = _SweepResult(_Counts(count * 3, count, 0), rows, points)
    evidence = _ResidentResult()
    evidence.inventory = packet
    with ExitStack() as stack:
        joined = _JoinedEvidence(128 << 10, lambda *_: None, stack=stack, normalized_disk_bytes=0)
        first, second = LayerSpec(3, 0), LayerSpec(8, 5)
        joined.append(ResidentEvidence((first,), evidence), 0)
        assert joined.size > 0
        joined.append(ResidentEvidence((second,), evidence), 0)
        packed = joined.finish(0)
        assert joined.size == 0 and packed.spill_fd is not None
        assert packed.spill_summary == ((3, 0, 0, count, 0, count), (8, 5, 0, count, 0, count))
        converted = tuple(packed.geometry(packed.result.inventory))
        assert len(converted) == count * 2
        assert tuple(tag for tag, _, _ in converted) == (first,) * count + (second,) * count
        assert all(kind == 1 and fragment.points == ((0, 0), (1, 0), (0, 1))
                   for _, kind, fragment in converted)


def _buffer(polygons, layer=LayerSpec(1, 0)):
    vertices = []
    offsets = [0]
    bboxes = []
    for polygon in polygons:
        vertices.extend(polygon)
        offsets.append(len(vertices))
        bboxes.append([min(x for x, _ in polygon), min(y for _, y in polygon), max(x for x, _ in polygon), max(y for _, y in polygon)])
    return PolygonBuffer(
        vertices_xy=np.asarray(vertices, dtype=np.int64).reshape((-1, 2)),
        polygon_offsets=np.asarray(offsets, dtype=np.uint64),
        layer_ids=np.zeros(len(polygons), dtype=np.uint32),
        bboxes=np.asarray(bboxes, dtype=np.int64).reshape((len(polygons), 4)),
        flags=np.zeros(len(polygons), dtype=np.uint32),
        source_ids=np.arange(len(polygons), dtype=np.uint64),
        layer_table=LayerTable((layer,)),
    )


def _rect(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _shift_exact(layer=LayerSpec(1, 0)):
    old = _buffer([_rect(0, 0, 10, 10)], layer)
    new = _buffer([_rect(2, 0, 12, 10)], layer)
    return run_full_exact_oracle(old, new)


def _classified_shift():
    layer = LayerSpec(1, 0)
    exact = _shift_exact(layer)
    policy = (
        AllowedRegion(layers=(layer,), direction=DifferenceDirection.REMOVAL, bbox=(0, 0, 2, 10)),
    )
    return exact, classify_exact_differences(exact, policy)


def test_build_layer_reports_validates_json_schema():
    exact, policy = _classified_shift()
    layer_reports = build_layer_reports(
        exact,
        policy_result=policy,
        presence_by_layer={LayerSpec(1, 0): (True, True)},
        polygon_counts_by_layer={LayerSpec(1, 0): (1, 1)},
        candidate_tile_counts_by_layer={LayerSpec(1, 0): 2},
        exact_window_counts_by_layer={LayerSpec(1, 0): 2},
    )
    report = CompareReport(
        status=policy.status,
        exact_verification_complete=True,
        old_input={"path": "old.gds"},
        new_input={"path": "new.gds"},
        semantics={"dbu": "1"},
        selection={"layers": [{"layer": 1, "datatype": 0}]},
        backend={"name": "cpu"},
        prefilter={"candidate_tile_count": 2},
        exact_fallback={"window_count": 2},
        layers=layer_reports,
        allowed_policy=policy.effective_policy,
        unexpected_summary={"unexpected_area_dbu2": "20"},
    )

    data = report.to_json_dict()

    validate_report_dict(data)
    assert data["layers"][0]["old_minus_new_area_dbu2"] == "20"
    assert data["layers"][0]["expected_area_dbu2"] == "20"
    assert data["layers"][0]["unexpected_area_dbu2"] == "20"
    assert {component["classification"] for component in data["layers"][0]["components"]} == {"expected", "unexpected"}


def test_diff_gds_empty_result_writes_top_cell(tmp_path):
    exact = ExactOracleResult(())
    policy = classify_exact_differences(exact, ())

    result = write_diff_gds(policy, tmp_path / "empty_diff.gds")
    lib = gdstk.read_gds(result.path)

    assert result.component_count == 0
    assert result.category_cells == ()
    assert {cell.name for cell in lib.cells} == {"GDS_GPU_COMPARE_DIFF"}


def test_diff_gds_preserves_layer_datatype_and_category_coverage(tmp_path):
    exact, policy = _classified_shift()

    result = write_diff_gds(policy, tmp_path / "diff.gds")
    lib = gdstk.read_gds(result.path)
    cell_names = {cell.name for cell in lib.cells}
    polygons = []
    for top in lib.top_level():
        polygons.extend(top.get_polygons(apply_repetitions=True))

    assert {"EXPECTED_REMOVAL", "UNEXPECTED_ADDITION"} <= cell_names
    assert result.component_count == 2
    assert {(polygon.layer, polygon.datatype) for polygon in polygons} == {(1, 0)}
    assert round(sum(polygon.area() for polygon in polygons)) == 40


def test_output_helpers_handle_multiple_layers():
    layer1 = LayerSpec(1, 0)
    layer2 = LayerSpec(2, 0)
    points1 = _rect(0, 0, 10, 10)
    points2 = _rect(20, 0, 30, 10)
    exact = ExactOracleResult(
        (
            LayerExactDiff(
                layer=layer1,
                new_minus_old=((_fragment(points1)),),
                xor=((_fragment(points1)),),
            ),
            LayerExactDiff(
                layer=layer2,
                old_minus_new=((_fragment(points2)),),
                xor=((_fragment(points2)),),
            ),
        )
    )
    policy = classify_exact_differences(
        exact,
        (
            AllowedRegion(layers=(layer1,), direction=DifferenceDirection.ADDITION, whole_layer=True),
            AllowedRegion(layers=(layer2,), direction=DifferenceDirection.REMOVAL, whole_layer=True),
        ),
    )

    reports = build_layer_reports(exact, policy_result=policy)

    assert [report.layer for report in reports] == [layer1, layer2]
    assert [report.expected_area_dbu2 for report in reports] == ["100", "100"]
    assert policy.status == CompareStatus.EXPECTED_DIFFERENCES_ONLY


def test_design_history_markdown_is_stable():
    _, policy = _classified_shift()

    markdown = render_design_history_entry(
        "GPU comparator check",
        policy,
        diff_gds_path="outputs/diff.gds",
        tests_run=("pytest gdsdiff",),
        notes=("classified crossing geometry exactly",),
        entry_date=date(2026, 6, 24),
    )

    assert markdown == (
        "### 2026-06-24 - GPU comparator check\n"
        "\n"
        "- Status: unexpected-differences.\n"
        "- Expected diff area dbu^2: 20.\n"
        "- Unexpected diff area dbu^2: 20.\n"
        "- Diff GDS: `outputs/diff.gds`.\n"
        "- Tests run:\n"
        "  - `pytest gdsdiff`\n"
        "- Notes:\n"
        "  - classified crossing geometry exactly\n"
        "- Layer summary:\n"
        "  - 1:0 expected=20 unexpected=20 components=2\n"
    )


def test_exact_diff_markdown_includes_polygon_vertices(tmp_path):
    exact, policy = _classified_shift()
    old = _buffer([_rect(0, 0, 10, 10)])
    new = _buffer([_rect(2, 0, 12, 10)])
    delta = build_polygon_inventory_delta(old, new)

    markdown = render_exact_diff_markdown(
        policy,
        title="Exact evidence",
        source_mode="full",
        exact_verification_complete=True,
        polygon_inventory_delta=delta,
        inventory_limit=None,
        component_detail_mode="full",
        generated_at=datetime(2026, 6, 25, tzinfo=timezone.utc),
    )

    assert "# Exact evidence" in markdown
    assert "- source_mode: `full`" in markdown
    assert "- exact_verification_complete: `true`" in markdown
    assert "- component_count: `2`" in markdown
    assert "## Agent Review Checklist" in markdown
    assert "- locality_check: `" in markdown
    assert "- directionality_check: `" in markdown
    assert "- reviewer_classification_required: `" in markdown
    assert "## Polygon Components" in markdown
    assert '"classification": "expected"' in markdown
    assert '"classification": "unexpected"' in markdown
    assert '"vertices_dbu": [' in markdown
    assert '"bbox_dbu": [' in markdown
    assert "- points_sha256: `" in markdown
    assert "## Input Polygon Inventory Delta" in markdown
    assert "- removed_polygon_records: `1`" in markdown
    assert "- added_polygon_records: `1`" in markdown
    assert "- exact_coverage_xor_area_dbu2: `40`" in markdown

    target = tmp_path / "exact_diff.md"
    written = write_exact_diff_markdown(
        policy,
        target,
        title="Exact evidence",
        source_mode="full",
        exact_verification_complete=True,
        polygon_inventory_delta=delta,
        inventory_limit=None,
        component_detail_mode="full",
        generated_at=datetime(2026, 6, 25, tzinfo=timezone.utc),
    )

    assert written.path == target
    assert written.component_count == 2
    assert written.vertex_sidecar_path is not None
    assert written.vertex_sidecar_path.exists()
    written_markdown = target.read_text(encoding="utf-8")
    assert "# Exact evidence" in written_markdown
    assert "- vertex_sidecar_path: `" in written_markdown
    sidecar_records = [json.loads(line) for line in written.vertex_sidecar_path.read_text(encoding="utf-8").splitlines()]
    assert {record["kind"] for record in sidecar_records} == {"coverage_component", "source_polygon_inventory"}
    assert len(sidecar_records) == 4
    assert all(record["vertices_dbu"] for record in sidecar_records)


def test_exact_diff_markdown_includes_directional_review_summaries():
    _, policy = _classified_shift()

    markdown = render_exact_diff_markdown(
        policy,
        title="Directional evidence",
        source_mode="full",
        exact_verification_complete=True,
        generated_at=datetime(2026, 6, 25, tzinfo=timezone.utc),
    )

    assert "- recommended_minimum_sections: `Comparator Evidence`, `Agent Minimal Read`, `Agent Review Checklist`, `Layer Summary`" in markdown
    assert "- coverage_component_counts_by_direction: `coverage_before_only=1, coverage_after_only=1`" in markdown
    assert "### Affected Layer Digest" in markdown
    assert "| layer | datatype | coverage_xor_area_dbu2 | coverage_before_only_area_dbu2 | coverage_after_only_area_dbu2 | before_only_components | after_only_components | before_only_bbox_union_dbu | after_only_bbox_union_dbu | coverage_xor_bbox_union_dbu | components |" in markdown
    assert "| 1 | 0 | 40 | 20 | 20 | 1 | 1 | `[0,0,2,10]` | `[10,0,12,10]` | `[0,0,12,10]` | 2 |" in markdown
    assert "### Largest Directional Components" in markdown
    assert "| `coverage_before_only` | 1 | 0 | `[0,0,2,10]` | `20` | 4 | `" in markdown
    assert "| `coverage_after_only` | 1 | 0 | `[10,0,12,10]` | `20` | 4 | `" in markdown
    assert "## Layer Summary" in markdown
    assert "| 1 | 0 | 20 | 20 | 1 | 1 | `[0,0,2,10]` | `[10,0,12,10]` | 2 |" in markdown


def test_exact_diff_markdown_reports_polygon_split_with_zero_coverage_change():
    layer = LayerSpec(1, 0)
    old = _buffer([_rect(0, 0, 10, 10)], layer)
    new = _buffer([_rect(0, 0, 5, 10), _rect(5, 0, 10, 10)], layer)
    exact = run_full_exact_oracle(old, new)
    policy = classify_exact_differences(exact)
    delta = build_polygon_inventory_delta(old, new)

    markdown = render_exact_diff_markdown(
        policy,
        title="Split evidence",
        source_mode="full",
        exact_verification_complete=True,
        polygon_inventory_delta=delta,
        inventory_limit=None,
        component_detail_mode="full",
        generated_at=datetime(2026, 6, 25, tzinfo=timezone.utc),
    )

    assert policy.status == CompareStatus.EQUIVALENT
    assert "- component_count: `0`" in markdown
    assert "No polygon-level differences were found." in markdown
    assert "## Input Polygon Inventory Delta" in markdown
    assert "- removed_polygon_records: `1`" in markdown
    assert "- added_polygon_records: `2`" in markdown
    assert "- exact_coverage_xor_area_dbu2: `0`" in markdown
    assert "- coverage_equal_but_inventory_changed: `true`" in markdown
    assert '"direction": "inventory_before_only"' in markdown
    assert '"direction": "inventory_after_only"' in markdown
    assert '"vertices_dbu": [' in markdown


def test_exact_diff_markdown_truncates_inventory_records_explicitly():
    layer = LayerSpec(1, 0)
    old = _buffer([_rect(index * 20, 0, index * 20 + 10, 10) for index in range(3)], layer)
    new = _buffer([_rect(index * 20 + 1, 0, index * 20 + 11, 10) for index in range(3)], layer)
    exact = run_full_exact_oracle(old, new)
    policy = classify_exact_differences(exact)
    delta = build_polygon_inventory_delta(old, new)

    markdown = render_exact_diff_markdown(
        policy,
        polygon_inventory_delta=delta,
        inventory_limit=2,
        generated_at=datetime(2026, 6, 25, tzinfo=timezone.utc),
    )

    assert "- changed_polygon_records: `6`" in markdown
    assert "### Inventory Truncation" in markdown
    assert "- omitted_polygon_record_count: `4`" in markdown


def test_exact_diff_markdown_warns_when_verification_is_incomplete():
    _, policy = _classified_shift()

    markdown = render_exact_diff_markdown(
        policy,
        source_mode="windowed",
        exact_verification_complete=False,
        component_limit=1,
        vertex_limit=2,
        component_detail_mode="full",
        generated_at=datetime(2026, 6, 25, tzinfo=timezone.utc),
    )

    assert "## Evidence Completeness Warning" in markdown
    assert "- omitted_component_count: `1`" in markdown
    assert "- omitted_vertex_count: `2`" in markdown


def test_json_write_failure_does_not_replace_existing_target(tmp_path, monkeypatch):
    exact, policy = _classified_shift()
    report = CompareReport(
        status=policy.status,
        exact_verification_complete=True,
        old_input={},
        new_input={},
        semantics={},
        selection={},
        backend={},
        prefilter={},
        exact_fallback={},
        layers=build_layer_reports(exact, policy_result=policy),
    )
    target = tmp_path / "report.json"
    target.write_text("old report\n", encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr("gdsdiff.report.os.replace", fail_replace)

    with pytest.raises(OSError, match="simulated"):
        report.write_json(target)

    assert target.read_text(encoding="utf-8") == "old report\n"


def _fragment(points):
    return DiffFragment(
        points=points,
        bbox=polygon_bbox(points),
        twice_area=polygon_twice_area(points),
    )
