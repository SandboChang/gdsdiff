from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from fractions import Fraction

import gdstk
import pytest

from gdsdiff._rational_audit import certify_small_partition
from gdsdiff.backends.cuda_exact import prepared_cuda_exact_library_path
from gdsdiff.cli import main
from gdsdiff.config import CompareConfig, LayerSpec
from gdsdiff.native import cuda_devices_hidden
from gdsdiff.rational_evidence import RationalArea


OLD = ((0, 0), (10, 0), (10, 10), (0, 10))
NEW = ((1, 1), (11, 2), (1, 10))
MASK = ((0, 0), (5, 0), (5, 8), (0, 8))


@pytest.fixture
def layouts(tmp_path):
    def write(path, points):
        library = gdstk.Library(unit=1e-6, precision=1e-9)
        library.new_cell("TOP").add(gdstk.Polygon([(x/1000, y/1000) for x, y in points], layer=4))
        library.write_gds(path)

    old, new = tmp_path / "before.gds", tmp_path / "after.gds"
    write(old, OLD)
    write(new, NEW)
    return old, new


def _area(value):
    return sum(Fraction(n, d) for n,d in RationalArea.from_json(value).terms)/2


def _check_exact(directory, *, gpu):
    report = json.loads((directory / "report.json").read_text())
    assert report["schema_version"] == "gdsdiff-report-v2"
    assert report["exact_verification_complete"] is True
    assert report["inventory_delta_count"] == 2
    assert report["backend"]["gpu_diff_complete"] == gpu
    rows = [json.loads(line) for line in (directory / "diff_vertices.jsonl").read_text().splitlines()]
    regions = []
    inventory = []
    for row in rows:
        if row["kind"] != "coverage_component":
            inventory.append(row)
            continue
        tag = (4 if row["classification"] == "allowed" else 2) + (row["direction"] == "coverage_after_only")
        rings = row["rings_dbu"]
        assert row["points_sha256"] == hashlib.sha256(json.dumps(rings,separators=(",",":")).encode("ascii")).hexdigest()
        regions.extend((tag,ring) for ring in rings)
    assert len(inventory) == 2
    assert {tuple(tuple(p) for p in row["vertices_dbu"]) for row in inventory} == {OLD,NEW}
    assert any(isinstance(x,str) for _,ring in regions for vertex in ring for x in vertex)
    actual = certify_small_partition(((1,OLD),(2,NEW),(12,MASK)),regions)
    layer = report["layers"][0]
    assert _area(layer["old_minus_new_area_dbu2"]) == actual[2]+actual[4]
    assert _area(layer["new_minus_old_area_dbu2"]) == actual[3]+actual[5]
    assert _area(layer["expected_area_dbu2"]) == actual[4]+actual[5]
    assert _area(layer["unexpected_area_dbu2"]) == actual[2]+actual[3]
    return report


def test_rational_cpu_command_preserves_fractional_coverage_on_no_cuda(tmp_path, layouts, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    directory = tmp_path / "cpu"
    assert main([*(str(p) for p in layouts),"--top","TOP","--backend","cpu","--coverage-convention","exact-rational",
                 "--allow-region","4:0,both,0,0,5,8","--output-dir",str(directory)]) == 1
    _check_exact(directory,gpu=False)


def test_rational_preview_is_a_non_authoritative_gds(tmp_path, layouts):
    directory = tmp_path / "cpu-preview"
    output = tmp_path / "diff.gds"
    assert main([*(str(p) for p in layouts),"--backend","cpu","--coverage-convention","exact-rational",
                 "--diff-gds",str(output),"--output-dir",str(directory)]) == 1
    report = json.loads((directory / "report.json").read_text())
    assert report["exact_fallback"]["diff_gds_preview"]["authoritative"] is False
    assert gdstk.read_gds(output).top_level()[0].get_polygons()


def test_rational_cuda_command_with_independent_audit(tmp_path, layouts):
    if sys.platform != "linux" or cuda_devices_hidden() or not prepared_cuda_exact_library_path().is_file():
        pytest.skip("prepared CUDA comparator required")
    from gdsdiff.backends.cuda_exact import cuda_exact_available

    if not cuda_exact_available():
        pytest.skip("no CUDA device")
    directory = tmp_path / "cuda"
    assert main([*(str(p) for p in layouts),"--top","TOP","--backend","cuda","--require-gpu-diff",
                 "--coverage-convention","exact-rational","--audit-cpu-oracle","--allow-region","4:0,both,0,0,5,8",
                 "--output-dir",str(directory)]) == 1
    report = _check_exact(directory,gpu=True)
    assert report["exact_fallback"]["independent_cpu_audit"] == "passed"


def test_strict_cuda_default_budget_refusal_has_no_cpu_fallback(tmp_path, layouts):
    directory = tmp_path / "cuda-refusal"
    assert main([*map(str, layouts), "--require-gpu-diff", "--memory-budget-bytes", "1",
                 "--output-dir", str(directory)]) == 2
    report = json.loads((directory / "report.json").read_text())
    assert report["schema_version"] == "gdsdiff-report-v2"
    assert report["semantics"]["coverage_convention"] == "exact-rational"
    assert not report["exact_verification_complete"]
    assert not report["backend"]["cpu_neutral_fallback"]
    assert not (directory / "diff_vertices.jsonl").exists()


@pytest.mark.parametrize("arguments", [
    ["--backend", "cpu"], ["--require-gpu-diff", "--coverage-convention", "legacy-rounded"],
    ["--require-gpu-diff", "--output-dir", "out"], ["--require-gpu-diff", "--exact-diff-markdown", "full.md"],
])
def test_vertex_stream_rejects_invalid_modes(tmp_path, layouts, arguments, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main([*map(str, layouts), "--stream-vertices", "--json-report", "report.json", *arguments]) == 2
    messages = capsys.readouterr()
    assert not messages.out and "--stream-vertices" in messages.err
    assert set(tmp_path.iterdir()) == set(layouts)


def _stream_command(layouts, report):
    return [sys.executable, "-m", "gdsdiff", *map(str, layouts), "--backend", "cuda", "--require-gpu-diff",
            "--allow-region", "4:0,both,0,0,5,8", "--stream-vertices", "--json-report", str(report)]


def test_vertex_stream_requires_pipe(tmp_path, layouts):
    report = tmp_path / "report.json"
    result = subprocess.run(_stream_command(layouts, report), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert result.returncode == 2 and b"requires a pipe" in result.stderr
    assert not report.exists()


@pytest.fixture
def prepared_cuda():
    if sys.platform != "linux" or cuda_devices_hidden() or not prepared_cuda_exact_library_path().is_file():
        pytest.skip("prepared CUDA comparator required")
    from gdsdiff.backends.cuda_exact import cuda_exact_available

    if not cuda_exact_available():
        pytest.skip("no CUDA device")


@pytest.mark.parametrize("case", ["fractional", "identical", "inventory-only", "hole"])
def test_cuda_stream_matches_full_export(tmp_path, layouts, prepared_cuda, case):
    before, after = layouts
    if case == "identical":
        layouts = before, before
    elif case in ("inventory-only", "hole"):
        lib = gdstk.read_gds(before) if case == "inventory-only" else gdstk.Library()
        if case == "inventory-only":
            lib["TOP"].add(lib["TOP"].polygons[0].copy())
        else:
            lib.new_cell("TOP").add(gdstk.rectangle((.006, .002), (.008, .007), layer=4))
        lib.write_gds(after)
    full = tmp_path / "full"
    report = tmp_path / "stream" / "report.json"
    command = _stream_command(layouts, report)
    expected_exit = main([*command[3:-3], "--output-dir", str(full)])
    assert expected_exit in (0, 1)
    with subprocess.Popen(command, stdout=subprocess.PIPE) as run, (full / "diff_vertices.jsonl").open("rb") as oracle:
        for actual, expected in zip(run.stdout, oracle, strict=True):
            assert actual == expected
        assert run.wait(timeout=30) == expected_exit
    original = json.loads((full / "report.json").read_text())
    streamed = json.loads(report.read_text())
    for key in ("status", "backend", "selection", "layers", "coverage_component_count", "inventory_delta_count"):
        assert streamed[key] == original[key]
    assert streamed["backend"]["gpu_diff_complete"] and streamed["exact_verification_complete"]
    assert streamed["vertex_sidecar_path"] is None and streamed["artifacts"] == {"json_report": str(report)}
    assert list(report.parent.iterdir()) == [report]


def test_cuda_stream_broken_pipe_is_incomplete(tmp_path, layouts, prepared_cuda):
    report = tmp_path / "report.json"
    with subprocess.Popen(_stream_command(layouts, report), stdout=subprocess.PIPE) as run:
        run.stdout.close()
        assert run.wait(timeout=30) == 2
    evidence = json.loads(report.read_text())
    assert not evidence["exact_verification_complete"] and not evidence["backend"]["gpu_diff_complete"]
    assert evidence["errors"] and not evidence["vertex_sidecar_path"]


@pytest.fixture
def normalized_layouts(tmp_path):
    files = tmp_path / "native-path.gds", tmp_path / "native-reference.gds"
    for path, precision, y in zip(files,(1e-9,2e-9),(0,.010),strict=True):
        library = gdstk.Library(unit=1e-6,precision=precision)
        geometry = library.new_cell("CHILD")
        geometry.add(gdstk.FlexPath([(0,y),(.100,y)],.020,layer=4,simple_path=True))
        library.new_cell("TOP").add(gdstk.Reference(geometry,rotation=.25))
        library.write_gds(path)
    return files


def test_rational_compatibility_preserves_normalized_source_paths(tmp_path, normalized_layouts):
    from gdsdiff._rational_compat_input import _TOP, _prepare

    config = CompareConfig(*normalized_layouts,top="TOP",dbu="1e-9",coverage_convention="exact-rational")
    ends, errors, planned, stored, _ = _prepare(config,tmp_path,64 << 20)
    assert ends == ("TOP","TOP")
    assert len(errors) == 2 and 0 < planned < 64 << 20 and stored > 0
    for name in ("old.gds","new.gds"):
        library = gdstk.read_gds(tmp_path / name)
        assert len(library[_TOP].get_polygons(layer=4,datatype=0)) == 1
        assert not library[_TOP].get_paths()


def test_rational_cuda_normalizes_paths_and_nonorthogonal_references(tmp_path, normalized_layouts):
    if sys.platform != "linux" or cuda_devices_hidden() or not prepared_cuda_exact_library_path().is_file():
        pytest.skip("prepared CUDA comparator required")
    from gdsdiff.backends.cuda_exact import cuda_exact_available

    if not cuda_exact_available():
        pytest.skip("no CUDA device")
    directory = tmp_path / "normalized-output"
    assert main([*(str(p) for p in normalized_layouts),"--top","TOP","--backend","cuda",
                 "--require-gpu-diff","--coverage-convention","exact-rational","--audit-cpu-oracle",
                 "--output-dir",str(directory)]) == 1
    report = json.loads((directory / "report.json").read_text())
    assert report["backend"]["gpu_diff_complete"]
    assert not report["backend"]["cpu_neutral_fallback"]
    assert report["exact_fallback"]["independent_cpu_audit"] == "passed"
    assert report["old_input"]["input_mode"] == "gdstk-normalized"
    assert report["old_input"]["selected_top"] == "TOP"
    assert report["inventory_delta_count"] == 2


def test_cpu_exact_index_admits_sparse_work_without_a_cartesian_product():
    from gdsdiff._rational_cpu import _area as exact_area, _assemble

    scene = tuple((1,((x,0),(x+2,0),(x+2,2),(x,2))) for x in range(0,1600,4))
    components = tuple(_assemble(scene,LayerSpec(4,0),250_000,8192))
    assert len(components) == len(scene)
    assert all(not row.addition and not row.allowed and _area(exact_area(row).to_json()) == 4 for row in components)


def test_resident_cuda_normalizes_and_expands_sparse_packets(tmp_path):
    if sys.platform != "linux" or cuda_devices_hidden() or not prepared_cuda_exact_library_path().is_file():
        pytest.skip("prepared CUDA comparator required")
    from gdsdiff.backends.cuda_exact import cuda_exact_available

    if not cuda_exact_available():
        pytest.skip("no CUDA device")
    rows, columns = 180, 200
    files = tmp_path / "old.gds", tmp_path / "new.gds"
    for path, shift in zip(files,(0,1),strict=True):
        library = gdstk.Library(unit=1e-6,precision=1e-9)
        top = library.new_cell("TOP")
        for j in range(rows):
            for i in range(columns):
                x, y = 4*i, 4*j+shift
                top.add(gdstk.rectangle((x/1000,y/1000),((x+2)/1000,(y+2)/1000),layer=4))
        library.write_gds(path)
    directory = tmp_path / "resident"
    assert main([*(str(p) for p in files),"--backend","cuda","--require-gpu-diff",
                 "--output-dir",str(directory),
                 "--allow-region",f"4:0,removal,0,0,1,{4*rows}"]) == 1
    report = json.loads((directory / "report.json").read_text())
    assert report["schema_version"] == "gdsdiff-report-v2"
    assert report["backend"]["gpu_diff_complete"]
    assert not report["backend"]["cpu_neutral_fallback"] and not report["backend"]["audit_cpu_oracle"]
    assert report["coverage_component_count"] == 2*rows*columns+rows
    assert report["inventory_delta_count"] == 2*rows*columns
    assert _area(report["layers"][0]["old_minus_new_area_dbu2"]) == 2*rows*columns
    assert _area(report["layers"][0]["new_minus_old_area_dbu2"]) == 2*rows*columns
    assert _area(report["layers"][0]["expected_area_dbu2"]) == rows
    metrics = report["exact_fallback"]["cuda_resident"]["rational"]
    assert metrics["gpu_prepared_bands"] > 0
    geometry, inventory = 0, 0
    with (directory / "diff_vertices.jsonl").open() as sidecar:
        for line in sidecar:
            item = json.loads(line)
            if item["kind"] == "coverage_component":
                geometry += 1
                assert item["vertex_count"] == 4
            else:
                inventory += 1
                assert item["vertex_count"] == 4
    assert (geometry,inventory) == (2*rows*columns+rows,2*rows*columns)
