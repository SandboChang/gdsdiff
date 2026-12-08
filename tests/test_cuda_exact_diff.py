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
    return main([*map(str, paths), "--require-gpu-diff", "--coverage-convention", "legacy-rounded",
                 "--top", "TOP", "--output-dir", str(out), "--quiet", *args])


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


def test_disabled_cuda_does_not_trigger_exact_preparation(monkeypatch):
    from gdsdiff.backends import cuda_exact

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(cuda_exact, "_build_contract", lambda: pytest.fail("CUDA preparation entered with no visible devices"))
    assert not cuda_exact.cuda_exact_available()
    with pytest.raises(CudaCtypesUnavailable, match="no CUDA devices are visible"):
        cuda_exact._library.__wrapped__()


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
        for ledger in ("host_memory", "device_memory"):
            assert 0 < r["exact_fallback"]["cuda_resident"][ledger]["limit_bytes"] <= 2 << 30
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


def test_paired_template_is_not_removed_at_a_moved_occurrence(require_cuda, tmp_path):
    paths = tmp_path / "a.gds", tmp_path / "b.gds"
    for side, path in enumerate(paths):
        lib = gdstk.Library(unit=1e-6, precision=1e-6)
        leaf = lib.new_cell("leaf")
        leaf.add(gdstk.rectangle((0, 0), (2, 2), layer=7))
        parent = lib.new_cell("parent")
        parent.add(gdstk.Reference(leaf, columns=160, rows=1, spacing=(5, 0)))
        top = lib.new_cell("TOP")
        top.add(gdstk.Reference(parent), gdstk.Reference(parent, (0, 20 + side)))
        lib.write_gds(path)
    out = tmp_path / "result"
    assert _run(paths, out, "--audit-cpu-oracle") == 1
    report = _read_report(out)
    assert report["inventory_delta_count"] == 320
    assert report["exact_fallback"]["cuda_resident"]["paired_shapes"] == 1
    assert report["exact_fallback"]["cpu_oracle_audit"]["match"]


def test_oversized_same_bbox_bucket_is_sorted_once_and_verified_on_cuda(require_cuda, tmp_path):
    from gdsdiff.backends.cuda_exact import run_cuda_file_diff

    paths = tmp_path / "old.gds", tmp_path / "new.gds"
    keys = [*range(1, 14001), *([1] * 3200)]
    for side, path in enumerate(paths):
        lib = gdstk.Library(unit=1e-6, precision=1e-6)
        cell = lib.new_cell("TOP")
        for k in reversed(keys) if side else keys:
            cell.add(gdstk.Polygon(((0, 0), (32000, 0), (32000, 32000), (k, 31999), (0, 32000)), layer=7))
        lib.write_gds(path)
    with run_cuda_file_diff(CompareConfig(*paths, top="TOP", require_gpu_diff=True,
                                          memory_budget_bytes=12 << 20)) as run:
        assert not run.evidence.changed_count
        assert run.evidence.stats["inventory_spill_peak_bytes"] > 0
        assert 1 < run.evidence.stats["proof_batches"] < 1000


def test_cuda_dense_decode_transforms_and_normalizes_repeated_paths(require_cuda, tmp_path):
    from gdsdiff.backends.cuda_exact import run_cuda_file_diff

    old, new = tmp_path / "empty.gds", tmp_path / "placed.gds"
    before = gdstk.Library(unit=1e-6, precision=1e-6)
    before.new_cell("TOP")
    before.write_gds(old)
    after = gdstk.Library(unit=1e-6, precision=1e-6)
    leaf = after.new_cell("LEAF")
    path = ((0, 0), (4, 0), (5, 1), (5, 3), (3, 5), (0, 4), (-1, 2))
    leaf.add(gdstk.Polygon(path[:2] + (path[1],) + path[2:], layer=7),
             gdstk.Polygon(tuple((x + 9, y) for x, y in path), layer=7))
    after.new_cell("TOP").add(gdstk.Reference(leaf, (8, 2), rotation=pi / 2, x_reflection=True,
                                             columns=100, rows=100, spacing=(20, 20)))
    after.write_gds(new)

    with run_cuda_file_diff(CompareConfig(old, new, top="TOP", require_gpu_diff=True)) as result:
        evidence = result.evidence
        assert evidence.changed_count == 20000
        assert evidence.result.coverage.counts.rows == evidence.changed_count
        for layer, kind, fragment in evidence.geometry(evidence.result.inventory, packed=True):
            assert (layer.layer, layer.datatype, kind) == (7, 0, 1)
            x0, y0, x1, y1 = fragment.bbox
            assert (x1 - x0, y1 - y0) == (5, 6)
            assert tuple((x - x0, y - y0) for x, y in fragment.points) == tuple((y, x + 1) for x, y in path)


def test_cuda_indexed_edge_contacts_keep_full_directional_fill(require_cuda, tmp_path):
    from gdsdiff.backends.cuda_exact import run_cuda_file_diff

    paths = tmp_path / "a.gds", tmp_path / "b.gds"
    cols, rows = 55, 60
    for side, path in enumerate(paths):
        lib = gdstk.Library(unit=1e-9, precision=1e-9)
        leaf = lib.new_cell("leaf")
        for x in range(0, 12, 2):
            leaf.add(gdstk.rectangle((x, side), (x + 2, 8 + side), layer=7, datatype=3))
        lib.new_cell("TOP").add(gdstk.Reference(leaf, (-81, -33), columns=cols, rows=rows, spacing=(24, 28)))
        lib.write_gds(path)

    with run_cuda_file_diff(CompareConfig(*paths, top="TOP", require_gpu_diff=True)) as run:
        evidence = run.evidence
        assert evidence.stats["indexed_contact_vertices"] == cols * rows * 48
        assert evidence.stats["boundary_graph_arcs"] == cols * rows * 28
        assert not evidence.stats["swept_layers"]
        assert evidence.changed_count == cols * rows * 12
        assert evidence.result.coverage.counts.rows == 2 * cols * rows
        expected = {(direction, (x, y + direction * 8, x + 12, y + direction * 8 + 1))
                    for direction in (0, 1)
                    for x in range(-81, -81 + cols * 24, 24)
                    for y in range(-33, -33 + rows * 28, 28)}
        for layer, kind, fragment in evidence.geometry(evidence.result.coverage, packed=True):
            assert (layer.layer, layer.datatype) == (7, 3)
            x, y, right, top = fragment.bbox
            assert set(fragment.points) == {(x, y), (right, y), (right, top), (x, top)}
            assert fragment.twice_area == 24
            expected.remove((kind, fragment.bbox))
        assert not expected


def test_cuda_inventory_spill_does_not_widen_coverage(require_cuda, tmp_path):
    from gdsdiff.backends.cuda_exact import run_cuda_file_diff

    paths = tmp_path / "a.gds", tmp_path / "b.gds"
    for side, path in enumerate(paths):
        lib = gdstk.Library(unit=1e-9, precision=1e-9)
        leaf = lib.new_cell("leaf")
        for _ in range(1 + side * 8):
            leaf.add(gdstk.rectangle((0, 0), (2, 2), layer=7))
        # An unchanged layer region far from the duplicated records still
        # participates in the exact inventory proof, not in local coverage.
        lib.new_cell("TOP").add(gdstk.Reference(leaf, columns=2, rows=4125, spacing=(5, 5)),
                               gdstk.Polygon(((10_000, -1), (20_000, 20_000), (15_000, 25_000)), layer=7))
        lib.write_gds(path)

    config = CompareConfig(*paths, top="TOP", require_gpu_diff=True, memory_budget_bytes=192 << 20)
    with run_cuda_file_diff(config) as run:
        evidence = run.evidence
        assert evidence.stats["inventory_spill_peak_bytes"] > 8 << 20
        assert evidence.changed_count == 66000
        assert evidence.stats["context_records"] == 82500
        assert evidence.stats["orthogonal_groups"] == 8250
        assert not evidence.stats["replay_bands"]
        assert evidence.result.coverage.counts.rows == 0


def test_cuda_inventory_routing_verifies_full_keys_across_source_order(require_cuda, tmp_path):
    from gdsdiff.backends.cuda_exact import run_cuda_file_diff

    paths = tmp_path / "a.gds", tmp_path / "b.gds"
    points = ((0, 0), (2, 0), (2, 2), (0, 2))
    for side, path in enumerate(paths):
        lib = gdstk.Library(unit=1e-9, precision=1e-9)
        leaf = lib.new_cell("leaf")
        leaf.add(gdstk.Polygon(points if side == 0 else points[::-1], layer=7))
        top = lib.new_cell("TOP")
        top.add(gdstk.Reference(leaf, (-1000, -1000), columns=200, rows=400, spacing=(5, 5)))
        if side:
            top.add(gdstk.rectangle((100, 20), (103, 24), layer=7))
        lib.write_gds(path)

    with run_cuda_file_diff(CompareConfig(*paths, top="TOP", require_gpu_diff=True)) as run:
        evidence = run.evidence
        assert evidence.stats["routed_inventory_records"] == 160001
        assert 1 < evidence.stats["proof_batches"] < 10
        assert evidence.changed_count == evidence.result.coverage.counts.rows == 1
        _, kind, fragment = next(evidence.geometry(evidence.result.coverage))
        assert kind == 1
        assert fragment.bbox == (100, 20, 103, 24) and fragment.twice_area == 24


@pytest.mark.parametrize("context_kind", ("single", "coincident", "tied-crossings", "batched-y"))
def test_cuda_projected_groups_preserve_foreign_beams_and_fractional_fill(require_cuda, tmp_path, context_kind):
    from collections import Counter
    from itertools import pairwise

    from gdsdiff.backends.cuda_exact import run_cuda_file_diff
    from gdsdiff.exact_diff_markdown import _canonical_inventory_points

    originals = (((4, 6), (12, 8), (8, 13)), ((6, 4), (13, 2), (10, 12)))
    paths = tmp_path / "a.gds", tmp_path / "b.gds"
    factor, rows = (32, 8) if context_kind == "batched-y" else (256, 1)
    copies, step, pitch = 800, 40*factor, 4096
    context = ((40000, 9), (40020, 9), (40020, 10), (40000, 10)) if context_kind == "coincident" else (
        (40000, 9), (40020, 10), (40016, 11))
    distant = tuple((x*factor, y*factor) for x, y in context)
    reference_polys = []
    for side, path in enumerate(paths):
        triangle = originals[side]
        scaled = tuple((x*factor, y*factor) for x, y in triangle)
        points = tuple((x*factor+(u-x)*t, y*factor+(v-y)*t)
                       for (x, y), (u, v) in pairwise(triangle + triangle[:1]) for t in range(factor))
        lib = gdstk.Library(unit=1e-6, precision=1e-6)
        leaf = lib.new_cell("leaf")
        leaf.add(gdstk.Polygon(points, layer=7, datatype=3))
        top = lib.new_cell("TOP")
        top.add(gdstk.Reference(leaf, columns=copies, rows=rows, spacing=(step, pitch)))
        extras = (distant,) if not side or context_kind == "coincident" else ()
        if context_kind == "tied-crossings":
            # Two contributing crossings occur at equal rounded Y within
            # one closed group. They have no independent ordering proof.
            neighbor = tuple((x+20*factor, y) for x, y in scaled)
            bridge = ((4*factor, 6*factor), (33*factor, 6*factor+1), (4*factor, 6*factor+2))
            extras += (neighbor, bridge)
        top.add(*(gdstk.Polygon(points, layer=7, datatype=3) for points in extras))
        lib.write_gds(path, max_points=0)
        # The checked oracle strips exactly these collinear subdivisions;
        # it still receives the complete geometry and foreign beam levels.
        reference_polys.append(tuple(tuple((x+i*step, y+j*pitch) for x, y in scaled)
                                     for i in range(copies) for j in range(rows)) + extras)
    reference_paths = _files(tmp_path, *reference_polys)
    expected, = _run_unsplit_checked_oracle(*(extract_gds_polygons(path, top_name="TOP").buffer
                                             for path in reference_paths)).layers
    key = lambda points: _canonical_inventory_points(tuple(points))
    wanted = Counter((direction,key(f.points))
                     for direction, fragments in enumerate((expected.old_minus_new, expected.new_minus_old))
                     for f in fragments)
    with run_cuda_file_diff(CompareConfig(*paths, top="TOP", require_gpu_diff=True)) as run:
        evidence = run.evidence
        assert evidence.changed_count == copies*2*rows + {"coincident": 0, "tied-crossings": 3}.get(context_kind,1)
        if context_kind == "tied-crossings":
            assert evidence.stats["projected_declines"]
        else:
            assert not evidence.stats["projected_declines"]
        assert evidence.stats["projected_groups"] >= copies*rows and not evidence.stats["replay_bands"]
        assert Counter((direction,key(f.points))
                       for _, direction, f in evidence.geometry(evidence.result.coverage)) == wanted


def test_cuda_projected_groups_use_unchanged_foreign_beam_for_rounded_tie(require_cuda, tmp_path):
    from collections import Counter

    from gdsdiff._filled_coverage_audit import same_filled_coverage
    from gdsdiff.backends.cuda_exact import run_cuda_file_diff
    from gdsdiff.exact_diff_markdown import _canonical_inventory_points

    old = ((10, 3), (1, 22), (16, 22))
    new = ((2, 8), (11, 10), (20, 24))
    foreign = ((2000000, 12), (2000003, 12), (2000003, 13), (2000000, 13))
    copies, step, start = 800, 2048, 100
    paths = tmp_path / "a.gds", tmp_path / "b.gds"
    reference = []
    for side, (polygon, path) in enumerate(zip((old, new), paths, strict=True)):
        library = gdstk.Library(unit=1e-6, precision=1e-6)
        leaf = library.new_cell("leaf")
        # Separate dense rectangle groups force the band path without
        # changing the near-tie witness or adding any new beam heights.
        x = side*24
        box = ((x, 3), (x+768, 3), (x+768, 24), (x, 24))
        padded = tuple((x+i, 3) for i in range(768)) + box[1:]
        leaf.add(gdstk.Polygon(padded, layer=7, datatype=3))
        top = library.new_cell("TOP")
        top.add(gdstk.Reference(leaf, (start, 0), columns=copies, rows=1, spacing=(step, 0)),
                gdstk.Polygon(polygon, layer=7, datatype=3),
                gdstk.Polygon(foreign, layer=7, datatype=3))
        library.write_gds(path, max_points=0)
        reference.append((polygon,) + tuple(tuple((u+start+i*step,y) for u,y in box) for i in range(copies)))

    def oracle(before, after):
        operands = _files(tmp_path, before, after)
        layer, = _run_unsplit_checked_oracle(*(extract_gds_polygons(p, top_name="TOP").buffer for p in operands)).layers
        return layer.old_minus_new, layer.new_minus_old

    plain = oracle(*reference)
    expected = oracle(*(polygons + (foreign,) for polygons in reference))
    assert not same_filled_coverage((f.points for f in plain[0] if f.bbox[0] < start),
                                    (f.points for f in expected[0] if f.bbox[0] < start))
    wanted = Counter((kind, _canonical_inventory_points(f.points)) for kind, rows in enumerate(expected) for f in rows)
    with run_cuda_file_diff(CompareConfig(*paths, top="TOP", require_gpu_diff=True)) as run:
        evidence = run.evidence
        assert evidence.stats["projected_groups"] >= copies
        assert not evidence.stats["replay_bands"]
        assert Counter((kind, _canonical_inventory_points(f.points))
                       for _, kind, f in evidence.geometry(evidence.result.coverage)) == wanted


@pytest.mark.parametrize("contours", (False, True))
def test_dense_inventory_spill_preserves_duplicates_and_reuses_live_edges(require_cuda, tmp_path, contours):
    from gdsdiff.backends.cuda_exact import run_cuda_file_diff

    paths = tmp_path / "a.gds", tmp_path / "b.gds"
    for side, path in enumerate(paths):
        lib = gdstk.Library(unit=1e-6, precision=1e-6)
        leaf = lib.new_cell("leaf")
        for i in range(1 + side * 8):
            points = ((0, 0), (2, 0), (2, 2), (0, 2))
            leaf.add(gdstk.Polygon(points[i % 4:] + points[:i % 4], layer=7))
        top = lib.new_cell("TOP")
        top.add(gdstk.Reference(leaf, columns=1, rows=8250, spacing=(0, 5)),
                gdstk.rectangle((2, -1), (12, 42000), layer=7))
        if contours and not side:
            for a, b in [((20, 1), (60, 5)), ((20, 5), (24, 25)),
                         ((56, 5), (60, 25)), ((20, 25), (60, 30))]:
                top.add(gdstk.rectangle(a, b, layer=7))
            top.add(gdstk.Polygon(((65, 1), (78, 2), (80, 17), (67, 18)), layer=7))
        if contours and side:
            top.add(gdstk.Polygon(((67, 2), (83, 19), (66, 14)), layer=7))
        if contours:
            # Strict X gaps but shared Y beams. Exercise both half-warp
            # subdivisions and foreign beams which don't end a local edge.
            for j in range(11):
                x, y = 100 + 32 * j, j * 4
                points = ((x, y), (x + 21, y + 3), (x + 3, y + 46))
                if side:
                    points = ((x + 1, y + 8), (x + 18, y + 1), (x + 19, y + 44))
                top.add(gdstk.Polygon(points, layer=7))
            # Keep a wide queue in one subdivision. Its horizontal joins
            # overlap locally, and bounding-box pruning must keep their order.
            top.add(gdstk.rectangle((500, -2), (4000, -1), layer=7))
            for j in range(160):
                x = 600 + 17 * j
                boxes = (((x, 120), (x + 10, 130)), ((x + 3, 130), (x + 12, 135)))
                if side:
                    boxes = (((x + 1, 121), (x + 9, 134)), ((x + 4, 128), (x + 15, 133)))
                top.add(*(gdstk.rectangle(a, b, layer=7) for a, b in boxes))
            triangle = (((3350, 119), (3381, 123), (3357, 137)) if not side else
                        ((3354, 126), (3376, 117), (3381, 134)))
            top.add(gdstk.Polygon(triangle, layer=7))
        lib.write_gds(path)
    config = CompareConfig(*paths, top="TOP", require_gpu_diff=True, memory_budget_bytes=192 << 20)
    with run_cuda_file_diff(config) as run:
        evidence = run.evidence
        assert evidence.spill_fd is not None and evidence.stats["inventory_spill_peak_bytes"] > 8 << 20
        if contours:
            assert evidence.stats["streamed_directions"] == 2
            from gdsdiff._cpu_reference import _run_file_cpu_reference
            from gdsdiff._recovery_worker import run_cpu_recovery
            from gdsdiff.cuda_diff import _coverage_parity, _coverage_rows

            actual, _ = _materialize(evidence, config)
            reference = run_cpu_recovery(_run_file_cpu_reference, config, include_inventory=False)
            assert evidence.changed_count == 66030 + 4 * 160
            frame = next(f for _, f in _coverage_rows(actual) if f.bbox == (20, 1, 60, 30))
            assert frame.twice_area == 2 * (40 * 29 - 32 * 20)
            assert _coverage_parity(_coverage_rows(actual), _coverage_rows(reference.exact_result))[0]
            return
        assert evidence.changed_count == 66000 and evidence.result.coverage.counts.rows == 0
        assert _inventory_summary(evidence).changed_count == 66000
        md, vertices = tmp_path / "inventory.md", tmp_path / "vertices.jsonl"
        evidence.write_inventory(md, vertices, 4)
        with vertices.open() as f, md.open() as table:
            for row in range(8250):
                copies = [json.loads(next(f)) for _ in range(8)]
                by_vertices = {str(item["vertices_dbu"]): item["id"] for item in copies}
                for item in copies:
                    assert item["bbox_dbu"] == [0, 5 * row, 2, 5 * row + 2]
                    assert by_vertices[str(item["vertices_dbu"])] in next(table)
            assert not f.readline() and not table.readline()


def test_cuda_spills_coverage_policy_and_fractured_gds_without_losing_rows(require_cuda, tmp_path, monkeypatch):
    from gdsdiff import cuda_diff

    paths = tmp_path / "a.gds", tmp_path / "b.gds"
    for side, path in enumerate(paths):
        lib = gdstk.Library(unit=1e-9, precision=1e-9)
        top = lib.new_cell("TOP")
        top.add(gdstk.rectangle((-20, -20), (-18, -18), layer=7, datatype=3))
        if side:
            leaf = lib.new_cell("leaf")
            leaf.add(gdstk.rectangle((0, 0), (2, 2), layer=7, datatype=3))
            top.add(gdstk.Reference(leaf, columns=250, rows=268, spacing=(4, 5)))
        lib.write_gds(path)

    out = tmp_path / "out"
    diff = tmp_path / "diff.gds"
    with monkeypatch.context() as m:
        m.setattr(cuda_diff, "_NATIVE_COVERAGE_ROW_LIMIT", 0)
        assert _run(paths, out, "--memory-budget-bytes", str(128 << 20), "--diff-gds", str(diff)) == 1
    report = _read_report(out)
    assert report["exact_verification_complete"]
    assert report["backend"]["gpu_diff_complete"]
    resident = report["exact_fallback"]["cuda_resident"]
    assert resident["evidence_spill_peak_bytes"] >= 4 * 67000 * 128
    assert report["coverage_component_count"] == report["inventory_delta_count"] == 67000
    layer, = report["layers"]
    assert layer["truncated_component_count"] == 66900
    assert layer["new_minus_old_area_dbu2"] == layer["unexpected_area_dbu2"] == "268000"
    with (out / "diff_vertices.jsonl").open() as sidecar:
        for kind, prefix in (("coverage_component", "coverage"), ("source_polygon_inventory", "inventory")):
            for i in range(67000):
                row = json.loads(next(sidecar))
                x, y = i // 268 * 4, i % 268 * 5
                assert row["id"] == f"{prefix}-{i + 1:06d}"
                assert row["kind"] == kind and row["bbox_dbu"] == [x, y, x + 2, y + 2]
                assert row["twice_area_dbu2"] == 8 and len(row["vertices_dbu"]) == 4
        assert not sidecar.readline()
    directions, = [c for c in gdstk.read_gds(diff).cells if c.name == "UNEXPECTED_ADDITION"]
    assert len(directions.polygons) == 67000
    # Both budgets can certify independent closed contexts without band
    # replay. Spilling the result must still preserve order and IDs.
    parallel = tmp_path / "parallel"
    assert _run(paths, parallel, "--memory-budget-bytes", str(1024 << 20)) == 1
    fast_resident = _read_report(parallel)["exact_fallback"]["cuda_resident"]
    assert not fast_resident["replay_bands"]
    assert fast_resident["orthogonal_groups"] > 0
    import filecmp

    assert filecmp.cmp(out / "diff_vertices.jsonl", parallel / "diff_vertices.jsonl", shallow=False)
    with (out / "exact_diff.md").open() as slow, (parallel / "exact_diff.md").open() as fast:
        for a, b in zip(slow, fast, strict=True):
            if not a.startswith(("- generated_at_utc:", "- vertex_sidecar_path:")):
                assert a == b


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


def test_cuda_coverage_writer_streams_long_rows_without_changing_hash_or_ids(require_cuda, tmp_path):
    import ctypes as C
    import os

    from gdsdiff import LayerSpec
    from gdsdiff.backends.cuda_exact import _Box, _Point, _Row, _library
    from gdsdiff.cuda_diff import _classify
    from gdsdiff.exact_diff_markdown import _write_sidecar_row
    from gdsdiff.exact_oracle import DiffFragment

    spill, native, reference = (tmp_path / name for name in ("spill", "native.jsonl", "python.jsonl"))
    with spill.open("wb") as packed, reference.open("w") as manual:
        for i, count in enumerate((5, 9200, 13), start=1):
            points = tuple((j * 317 - 70_000, j % 127 - 95) for j in range(count))
            bbox = (min(x for x, _ in points), min(y for _, y in points),
                    max(x for x, _ in points), max(y for _, y in points))
            packed.write(bytes(_Row(_Box(*bbox), 375, 0, 0, count, 0, 5)))
            packed.write(bytes((_Point * count)(*(_Point(*p) for p in points))))
            component = _classify(LayerSpec(7, 3), 5, DiffFragment(points, bbox, 375))
            _write_sidecar_row(manual, component, f"coverage-{i:06d}", "coverage_component",
                               "coverage_after_only", 7, 3)
    with spill.open("rb") as packed:
        pairs = (C.c_uint * 2)(7, 3)
        assert _library().gds_cuda_exact_write_coverage_spill(packed.fileno(), pairs, os.fsencode(native), 8, 3) == 0
    assert native.read_bytes() == reference.read_bytes()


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
    config = CompareConfig(*paths, top="TOP", require_gpu_diff=True, coverage_convention="legacy-rounded")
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
