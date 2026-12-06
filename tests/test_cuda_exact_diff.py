import json
import os
from datetime import datetime, timezone
from math import pi

import gdstk
import pytest

from gdsdiff import CompareConfig, compare_gds_files
from gdsdiff.backends.cuda_ctypes import CudaCtypesUnavailable
from gdsdiff.backends.cuda_exact import cuda_exact_available, run_cuda_resident_diff
from gdsdiff.cli import main
from gdsdiff.cuda_diff import _inventory_summary, _materialize, _materialize_inventory
from gdsdiff.exact_diff_markdown import _write_packed_exact_diff_markdown, write_exact_diff_markdown
from gdsdiff.exact_oracle import _run_unsplit_checked_oracle
from gdsdiff.extract import extract_gds_polygons


def _files(tmp_path, old, new, layer=7, datatype=3):
    paths = tuple(tmp_path / (name + ".gds") for name in ("old", "new"))
    for path, polygons in zip(paths, (old, new)):
        library = gdstk.Library(unit=1e-6, precision=1e-6)
        cell = library.new_cell("TOP")
        cell.add(*(gdstk.Polygon(points, layer=layer, datatype=datatype) for points in polygons))
        library.write_gds(path, max_points=0)
    return paths


def _run(paths, out, *args):
    return main([*map(str, paths), "--require-gpu-diff", "--top", "TOP", "--output-dir", str(out), "--quiet", *args])


def _read_report(directory):
    return json.loads((directory / "report.json").read_text())


def test_cuda_exact_never_attempts_legacy_comparison_when_unavailable(tmp_path, monkeypatch):
    from gdsdiff import api
    from gdsdiff.backends import cuda_exact

    paths = _files(tmp_path, [((0, 0), (7, 0), (0, 5))], [])

    def unavailable():
        raise CudaCtypesUnavailable("test CUDA unavailable")

    def forbidden(*args, **kwargs):
        pytest.fail("strict CUDA attempted another comparison engine")

    monkeypatch.setattr(cuda_exact, "_library", unavailable)
    monkeypatch.setattr(api, "_compare_gds_files", forbidden)
    monkeypatch.setattr(gdstk, "boolean", forbidden)
    output = tmp_path / "output"
    assert _run(paths, output, "--backend", "cuda") == 2
    report = _read_report(output)
    assert not report["backend"]["gpu_diff_complete"]
    assert not report["exact_verification_complete"]
    assert report["exact_fallback"]["failures"][0]["reason"] == "test CUDA unavailable"
    assert not (output / "diff_vertices.jsonl").exists()


@pytest.mark.parametrize("options", (("--backend", "cpu"), ("--backend", "metal"), ("--exact",),
                                     ("--evidence-engine", "gdstk-oracle"), ("--structural-guard",)))
def test_cuda_exact_rejects_conflicting_options(tmp_path, options):
    paths = _files(tmp_path, [], [])
    assert _run(paths, tmp_path / "out", *options) == 2


@pytest.mark.parametrize("installed", ("1.0.0", "1.0.3", "2.0.0"))
def test_cuda_audit_reference_requires_a_qualified_gdstk(tmp_path, monkeypatch, installed):
    paths = _files(tmp_path, [((0, 0), (7, 0), (0, 5))], [])
    before, after = (extract_gds_polygons(path, top_name="TOP").buffer for path in paths)
    monkeypatch.setattr(gdstk, "__version__", installed)

    def forbidden(*args, **kwargs):
        pytest.fail("audit ran a Boolean with an unqualified GDSTK version")

    monkeypatch.setattr(gdstk, "boolean", forbidden)
    with pytest.raises(ValueError) as exc_info:
        _run_unsplit_checked_oracle(before, after)
    message = str(exc_info.value)
    assert installed in message and "1.0.1 or 1.0.2" in message and "gdsdiff[cuda-audit]" in message


@pytest.fixture
def require_cuda():
    if not cuda_exact_available():
        pytest.skip("CUDA exact backend unavailable")


@pytest.fixture
def in_process_cuda_audit(monkeypatch):
    from gdsdiff import cuda_diff

    monkeypatch.setattr(cuda_diff, "run_cpu_recovery",
                        lambda target, *args, limit=None, worker_memory=None, **kwargs: target(*args, **kwargs))


def test_cuda_exact_compares_general_polygons_without_cpu_boolean(require_cuda, tmp_path, monkeypatch):
    from gdsdiff import api

    paths = _files(tmp_path, [((0, 0), (7, 0), (0, 5))], [((0, 2), (8, -2), (3, 6))])

    def forbidden(*args, **kwargs):
        pytest.fail("strict CUDA called a CPU diff")

    with monkeypatch.context() as m:
        m.setattr(api, "_compare_gds_files", forbidden)
        m.setattr(gdstk, "boolean", forbidden)
        output = tmp_path / "output"
        assert _run(paths, output, "--allow-region", "7:3,both,1,1,7,4,1") == 1
        r = _read_report(output)
        assert r["backend"]["gpu_diff_complete"] and r["exact_fallback"]["cuda_resident"]["swept_layers"] == 1
        assert r["exact_fallback"]["cuda_resident"]["policy_tasks"] > 0
    assert _run(paths, tmp_path / "audit", "--audit-cpu-oracle", "--allow-region", "7:3,both,1,1,7,4,1") == 1
    audit = _read_report(tmp_path / "audit")["exact_fallback"]["cpu_oracle_audit"]
    assert audit["match"] and audit["engine"] == f"gdstk-{gdstk.__version__}-unsplit-checked"


def test_cuda_audit_fails_closed_on_unqualified_gdstk_without_affecting_no_audit(
    require_cuda, tmp_path, monkeypatch, in_process_cuda_audit,
):
    paths = _files(tmp_path, [((0, 0), (7, 0), (0, 5))], [])
    monkeypatch.setattr(gdstk, "__version__", "1.0.3")
    out = tmp_path / "audit"
    gds = tmp_path / "diff.gds"
    assert _run(paths, out, "--audit-cpu-oracle", "--diff-gds", str(gds)) == 2
    report = _read_report(out)
    assert not report["exact_verification_complete"] and not report["backend"]["gpu_diff_complete"]
    failure, = report["exact_fallback"]["failures"]
    assert failure["stage"] == "independent-unsplit-audit" and "gdsdiff[cuda-audit]" in failure["reason"]
    assert not (out / "diff_vertices.jsonl").exists() and not gds.exists()
    unaudited = tmp_path / "unaudited"
    assert _run(paths, unaudited) == 1
    assert _read_report(unaudited)["backend"]["gpu_diff_complete"]


def test_cuda_audits_hierarchy_on_the_resolved_common_dbu(require_cuda, tmp_path):
    p, q = (tmp_path / name for name in ("before.gds", "after.gds"))
    for path, precision, size in ((p, 1e-9, 6), (q, 2e-9, 7)):
        library = gdstk.Library(unit=1e-6, precision=precision)
        leaf = library.new_cell("leaf")
        leaf.add(gdstk.Polygon(((0, 0), (size, 1), (1, 9)), layer=7, datatype=3))
        library.new_cell("TOP").add(gdstk.Reference(leaf, (8, 2), rotation=pi / 9, x_reflection=True))
        library.write_gds(path)

    output = tmp_path / "audit"
    assert _run((p, q), output, "--audit-cpu-oracle") == 1
    report = _read_report(output)
    assert report["backend"]["gpu_diff_complete"]
    assert report["old_input"].get("native_polygon_parse_complete") is None
    assert report["exact_fallback"]["cpu_oracle_audit"]["match"]


def test_cuda_bounds_the_stream_and_fails_before_reserving_oversized_memory(require_cuda, tmp_path):
    paths = _files(tmp_path, [], [((0, 0), (7, 0), (0, 5))])
    out = tmp_path / "limited"
    assert _run(paths, out, "--memory-budget-bytes", "512") == 2
    report = _read_report(out)
    stats = report["exact_fallback"]["cuda_resident"]
    assert not report["exact_verification_complete"]
    assert stats["host_memory"]["rejected_bytes"] > stats["host_memory"]["limit_bytes"] == 512
    assert stats["host_memory"]["peak_live_bytes"] <= 512
    assert stats["device_memory"]["live_bytes"] == stats["cleanup_status"] == 0
    assert not (out / "diff_vertices.jsonl").exists()


def test_cuda_rejects_an_indivisible_sweep_before_large_allocation(require_cuda, tmp_path):
    shapes = [((i, 0), (i + 40, 3), (i + 20, 40)) for i in range(340)]
    paths = _files(tmp_path, shapes, [])
    out = tmp_path / "limited"
    assert _run(paths, out, "--memory-budget-bytes", str(256 << 10)) == 2
    report = _read_report(out)
    stats = report["exact_fallback"]["cuda_resident"]
    memory = stats["device_memory"]
    assert memory["limit_bytes"] >= memory["peak_live_bytes"]
    scope = stats["replay_failure"]
    assert scope["vertices"] == 3 * len(shapes) and scope["records"] == len(shapes)
    assert scope["layer"] == 7 and scope["datatype"] == 3
    assert memory["live_bytes"] == stats["cleanup_status"] == 0
    assert not report["exact_verification_complete"]
    assert not (out / "diff_vertices.jsonl").exists()


@pytest.mark.parametrize("spacing", (0, 20))
def test_cuda_partitions_exact_inventory_across_different_repetition_layouts(require_cuda, tmp_path, spacing):
    p, q = (tmp_path / name for name in ("before.gds", "after.gds"))
    for path, spans in ((p, ((0, 20000),)), (q, ((0, 10000), (10000, 10000)))):
        library = gdstk.Library(unit=1e-6, precision=1e-6)
        leaf = library.new_cell("leaf")
        leaf.add(gdstk.rectangle((1, 1), (6, 7), layer=7, datatype=3))
        top = library.new_cell("TOP")
        for start, length in spans:
            top.add(gdstk.Reference(leaf, (start * spacing, 0), columns=length, rows=1, spacing=(spacing, 0)))
        library.write_gds(path)
    out = tmp_path / "proof"
    cap = 2 << 20
    assert _run((p, q), out, "--memory-budget-bytes", str(cap)) == 0
    report = _read_report(out)
    stats = report["exact_fallback"]["cuda_resident"]
    assert report["exact_verification_complete"]
    assert report["old_input"]["input_mode"] == "native-hierarchy-stream"
    assert report["old_input"]["polygon_count"] == report["new_input"]["polygon_count"] == 20000
    assert stats["paired_cells"] == stats["changed_records"] == stats["swept_layers"] == 0
    assert stats["proof_batches"] > 1
    assert max(stats[f"{domain}_memory"]["peak_live_bytes"] for domain in ("host", "device")) <= cap


def test_cuda_streams_a_sparse_edit_over_a_large_symbolic_array(require_cuda, tmp_path):
    p, q = (tmp_path / name for name in ("before.gds", "after.gds"))
    for path in (p, q):
        library = gdstk.Library(unit=1e-6, precision=1e-6)
        leaf = library.new_cell("leaf")
        leaf.add(gdstk.rectangle((0, 0), (3, 4), layer=7, datatype=3))
        top = library.new_cell("TOP")
        top.add(gdstk.Reference(leaf, (0, 0), columns=1000, rows=1000, spacing=(10, 20)))
        if path == q:
            top.add(gdstk.Polygon(((10100, 5), (10111, 6), (10101, 9)), layer=7, datatype=3))
        library.write_gds(path)
    out = tmp_path / "proof"
    assert _run((p, q), out, "--memory-budget-bytes", str(2 << 20)) == 1
    report = _read_report(out)
    stats = report["exact_fallback"]["cuda_resident"]
    assert report["old_input"]["polygon_count"] == 1000000
    assert report["inventory_delta_count"] == stats["paired_shapes"] == stats["diagonal_groups"] == 1
    assert stats["context_records"] == 1 and stats["swept_layers"] == 0
    if os.name == "posix":
        out = tmp_path / "audit"
        assert _run((p, q), out, "--audit-cpu-oracle", "--memory-budget-bytes", str(2 << 20)) == 1
        audited = _read_report(out)
        summary = audited["exact_fallback"]["cpu_oracle_audit"]
        assert summary["match"] and summary["reference_scope"]["winding_certified_layers"] == 1
        assert audited["memory"]["cpu_audit_worker"]["host_peak_rss_bytes"] < 1536 << 20
        assert (out / "diff_vertices.jsonl").read_bytes() == (tmp_path / "proof" / "diff_vertices.jsonl").read_bytes()


def test_cuda_compatible_path_normalization_keeps_inventory_and_fill(require_cuda, tmp_path):
    p, q = (tmp_path / name for name in ("before.gds", "after.gds"))
    for path in (p, q):
        library = gdstk.Library(unit=1e-6, precision=1e-9)
        leaf = library.new_cell("leaf")
        leaf.add(gdstk.FlexPath([(0, 0), (5, 0), (5, 5 if path == p else 6)], 1.0,
                                simple_path=True, ends="round", layer=7, datatype=3))
        library.new_cell("TOP").add(gdstk.Reference(leaf, (8, 2), rotation=pi / 4, magnification=1.2))
        library.write_gds(path)
    out = tmp_path / "audit"
    assert _run((p, q), out, "--audit-cpu-oracle") == 1
    report = _read_report(out)
    assert report["old_input"]["input_mode"] == "gdstk-cell-local"
    assert report["exact_fallback"]["cpu_oracle_audit"]["match"]


def test_cuda_exact_does_not_publish_an_audit_mismatch(require_cuda, tmp_path, monkeypatch, in_process_cuda_audit):
    from gdsdiff import cuda_diff

    paths = _files(tmp_path, [((0, 0), (7, 0), (0, 5))], [])
    reference_dir = tmp_path / "shifted-reference"
    reference_dir.mkdir()
    shifted_paths = _files(reference_dir, [((1, 0), (8, 0), (1, 5))], [])
    reference_buffers = tuple(extract_gds_polygons(path, top_name="TOP").buffer for path in shifted_paths)
    monkeypatch.setattr(cuda_diff, "_run_unsplit_checked_oracle", lambda *args: _run_unsplit_checked_oracle(*reference_buffers))
    out = tmp_path / "out"
    gds = tmp_path / "diff.gds"
    assert _run(paths, out, "--audit-cpu-oracle", "--diff-gds", str(gds)) == 2
    report = _read_report(out)
    assert report["status"] == "internal-mismatch"
    assert not report["exact_verification_complete"]
    assert report["backend"]["gpu_work_performed"] and not report["backend"]["gpu_diff_complete"]
    audit = report["exact_fallback"]["cpu_oracle_audit"]
    assert audit["inventory_vertices_match"] and not audit["coverage_match"]
    assert not (out / "diff_vertices.jsonl").exists() and not gds.exists()


@pytest.mark.parametrize("shift", (0, 1))
def test_cuda_exact_audit_distinguishes_path_partition_from_changed_coverage(
    require_cuda, tmp_path, monkeypatch, shift, in_process_cuda_audit,
):
    from gdsdiff import cuda_diff
    from gdsdiff.config import LayerSpec
    from gdsdiff.exact_oracle import DiffFragment, ExactOracleResult, LayerExactDiff

    def rectangle(x0, x1):
        return ((x0, 0), (x1, 0), (x1, 10), (x0, 10))

    paths = _files(tmp_path, [rectangle(0, 10)], [])

    def partitioned_reference(*args):
        fragments = tuple(DiffFragment(rectangle(a, b), (a, 0, b, 10), (b - a) * 20)
                          for a, b in ((shift, 5 + shift), (5 + shift, 10 + shift)))
        return ExactOracleResult((LayerExactDiff(LayerSpec(7, 3), fragments, (), fragments),))

    monkeypatch.setattr(cuda_diff, "_run_unsplit_checked_oracle", partitioned_reference)
    out = tmp_path / "audit"
    assert _run(paths, out, "--audit-cpu-oracle", "--allow-region", "7:3,removal,0,0,3,10,0") == (2 if shift else 1)
    audit = _read_report(out)["exact_fallback"]["cpu_oracle_audit"]
    assert audit["inventory_vertices_match"]
    assert not audit["coverage_vertices_match"] and not audit["policy_vertices_match"]
    assert audit["coverage_match"] == audit["policy_match"] == audit["match"] == (not shift)
    assert (out / "diff_vertices.jsonl").exists() == (not shift)


def test_cuda_packed_writer_preserves_exact_markdown_and_lossless_sidecar(require_cuda, tmp_path):
    # Duplicate records retain both rows but use the same last-id anchor as
    # the standard writer. Some loops contain half-DBU-squared areas.
    t = ((-10, -1), (17, -1), (-10, 8))
    old_shapes = [t, t, t[1:] + t[:1]]
    new_shapes = [((i * 20, 20), (i * 20 + 7, 20), (i * 20 + 2, 25)) for i in range(103)]
    paths = _files(tmp_path, old_shapes, new_shapes)
    old, new = (extract_gds_polygons(path, top_name="TOP").buffer for path in paths)
    config = CompareConfig(*paths)
    when = datetime(2026, 1, 1, tzinfo=timezone.utc)
    markdown = tmp_path / "exact_diff.md"
    with run_cuda_resident_diff(old, new) as packed:
        _, policy = _materialize(packed, config)
        reference = write_exact_diff_markdown(policy, markdown, generated_at=when,
                                              polygon_inventory_delta=_materialize_inventory(packed))
        expected = markdown.read_bytes(), reference.vertex_sidecar_path.read_bytes()
        actual = _write_packed_exact_diff_markdown(
            policy, markdown, title="GDS exact diff", source_mode="exact",
            inventory=_inventory_summary(packed), append_inventory=packed.write_inventory, generated_at=when,
        )
        assert (markdown.read_bytes(), actual.vertex_sidecar_path.read_bytes()) == expected


def test_cuda_checked_hole_warning_fails_without_partial_evidence(require_cuda, tmp_path):
    old = [((0, 8), (7, 4), (6, 0))]
    new = [((8, 3), (2, 1), (1, 5)), ((3, 5), (4, 6), (2, 5))]
    paths = _files(tmp_path, old, new)
    out = tmp_path / "out"
    assert _run(paths, out) == 2
    report = _read_report(out)
    assert not report["backend"]["gpu_diff_complete"]
    assert "unable to link hole" in report["exact_fallback"]["failures"][0]["reason"]
    assert not (out / "diff_vertices.jsonl").exists()


def test_cuda_fractures_diff_gds_on_device_and_preserves_readback(require_cuda, tmp_path, monkeypatch):
    from collections import Counter

    from gdsdiff.diff_gds import write_diff_gds
    from gdsdiff.exact_diff_markdown import _canonical_inventory_points

    staircase = [(0, 0), (123, 0), (123, 123)]
    for x in range(122, -1, -1):
        staircase.extend(((x, x + 1), (x, x)))
    paths = _files(tmp_path, [tuple(staircase)], [])
    config = CompareConfig(*paths, top="TOP", require_gpu_diff=True)
    cpu_path, gpu_path = tmp_path / "cpu_reference.gds", tmp_path / "cuda.gds"
    result = compare_gds_files(config)
    assert result.exit_code == 1
    assert len(result.policy_result.layers[0].components[0].points) > 199
    write_diff_gds(result.policy_result, cpu_path)

    def forbidden(*args, **kwargs):
        pytest.fail("strict CUDA called a CPU Boolean for a diff GDS")

    monkeypatch.setattr(gdstk, "boolean", forbidden)
    result = compare_gds_files(config, diff_gds_path=gpu_path)
    assert result.exit_code == 1 and result.report.backend["gpu_diff_complete"]

    def read_polygons(path):
        library = gdstk.read_gds(path)
        points = library.top_level()[0].get_polygons()
        assert points and max(len(p.points) for p in points) <= 199
        return Counter((p.layer, p.datatype, _canonical_inventory_points(tuple(
            (round(x * 1000), round(y * 1000)) for x, y in p.points))) for p in points)

    assert read_polygons(cpu_path) == read_polygons(gpu_path)


def test_cuda_fails_closed_when_diff_gds_cannot_encode_coordinates(require_cuda, tmp_path):
    paths = _files(tmp_path, [((3_000_000, 0), (3_000_010, 0), (3_000_000, 10))], [])
    out, gds = tmp_path / "out", tmp_path / "diff.gds"
    assert _run(paths, out, "--diff-gds", str(gds)) == 2
    report = _read_report(out)
    assert "CUDA diff GDS" in report["exact_fallback"]["failures"][0]["reason"]
    assert not (out / "diff_vertices.jsonl").exists() and not gds.exists()


def test_cuda_does_not_publish_staged_gds_when_markdown_fails(require_cuda, tmp_path):
    paths = _files(tmp_path, [((0, 0), (10, 0), (0, 10))], [])
    out, gds = tmp_path / "out", tmp_path / "diff.gds"
    (out / "exact_diff.md").mkdir(parents=True)
    assert _run(paths, out, "--diff-gds", str(gds)) == 2
    assert not _read_report(out)["backend"]["gpu_diff_complete"]
    assert not (out / "diff_vertices.jsonl").exists() and not gds.exists()
