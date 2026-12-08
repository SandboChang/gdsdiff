from __future__ import annotations

import importlib.util
import json
import os
import sys
from tempfile import TemporaryFile
from pathlib import Path

import gdstk
import pytest


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = ROOT / "benchmarks" / "gdsdiff" / "run_benchmarks.py"
SPEC = importlib.util.spec_from_file_location("run_gds_benchmarks", BENCHMARK_PATH)
benchmarks = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = benchmarks
SPEC.loader.exec_module(benchmarks)


def _write(path: Path, *, changed: bool = False) -> None:
    lib = gdstk.Library(unit=1e-6, precision=1e-6)
    cell = lib.new_cell("TOP")
    cell.add(gdstk.rectangle((0, 0), (10, 10), layer=1, datatype=0))
    if changed:
        cell.add(gdstk.rectangle((20, 0), (30, 10), layer=1, datatype=0))
    lib.write_gds(path)


def test_benchmark_result_schema_and_smoke_run(tmp_path):
    before = tmp_path / "before.gds"
    after = tmp_path / "after.gds"
    _write(before)
    _write(after, changed=True)
    pair = benchmarks.BenchmarkPair("tiny", before, after)

    result = benchmarks.run_benchmarks((pair,), modes=("windowed", "exact"), tile_sizes=(8,), repeats=1)

    benchmarks.validate_benchmark_result(result)
    assert result["schema_version"] == benchmarks.SCHEMA_VERSION
    assert [row["mode"] for row in result["results"]] == ["windowed", "exact"]
    assert all(row["pair"] == "tiny" for row in result["results"])
    assert all(row["mean_wall_s"] >= row["mean_total_s"] >= 0 for row in result["results"])


def test_benchmark_cli_writes_json(tmp_path):
    before = tmp_path / "before.gds"
    after = tmp_path / "after.gds"
    output = tmp_path / "benchmark.json"
    _write(before)
    _write(after, changed=True)

    exit_code = benchmarks.main(
        [
            "--pair",
            f"tiny:{before}:{after}",
            "--mode",
            "windowed",
            "--tile-size",
            "8",
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    text = output.read_text(encoding="utf-8")
    assert "gdsdiff-benchmark-v1" in text


def test_benchmark_pair_parser_accepts_windows_drive_letters():
    pair = benchmarks._parse_pairs([r"tiny:C:\layouts\before.gds:D:\layouts\after.gds"])[0]
    assert pair.name == "tiny"
    assert str(pair.before) == r"C:\layouts\before.gds"
    assert str(pair.after) == r"D:\layouts\after.gds"


def test_streamed_winding_proof_checks_split_coverage_without_comparing_only_area():
    from array import array
    from contextlib import closing
    import sqlite3

    sys.path.insert(0, str(BENCHMARK_PATH.parent))
    try:
        from qualify_cuda_memory import same_boundary_winding
    finally:
        sys.path.pop(0)

    def rect(x, y, u, v):
        return array("q", (x, y, u, y, u, v, x, v)).tobytes()

    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("ATTACH ':memory:' AS other; CREATE TABLE coverage(raw); CREATE TABLE other.coverage(raw);")
        db.execute("INSERT INTO coverage VALUES (?)", (rect(0, 0, 10, 10),))
        db.executemany("INSERT INTO other.coverage VALUES (?)", [(rect(0, 0, 3, 10),), (rect(3, 0, 10, 10),)])
        assert same_boundary_winding(db, "", ())
        db.execute("UPDATE other.coverage SET raw=? WHERE rowid=2", (rect(4, 0, 11, 10),))
        assert not same_boundary_winding(db, "", ())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux process sampling")
def test_disk_sampler_counts_anonymous_spills_and_staged_artifacts_once(tmp_path):
    sys.path.insert(0, str(BENCHMARK_PATH.parent))
    try:
        from measure_process import temporary_disk_bytes
    finally:
        sys.path.pop(0)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    output = tmp_path / "output"
    staging = output / ".gdsdiff-vertices-test"
    staging.mkdir(parents=True)
    staged = staging / "diff_vertices.jsonl"
    staged.write_bytes(b"0" * 8192)
    (workspace / "same-inode").hardlink_to(staged)
    finished = output / "exact_diff.md"
    finished.write_bytes(b"0" * 8192)
    with TemporaryFile(dir=workspace) as anonymous:
        before = temporary_disk_bytes({os.getpid()}, workspace, output)
        assert temporary_disk_bytes(set(), workspace, output) == staged.stat().st_blocks * 512
        anonymous.write(b"0" * 8192)
        anonymous.flush()
        assert temporary_disk_bytes({os.getpid()}, workspace, output) - before == os.fstat(anonymous.fileno()).st_blocks * 512


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux CUDA qualification")
@pytest.mark.parametrize("failure", ["full", "comparison", "missing"])
def test_cuda_latency_gate_requires_every_pair_measurement(tmp_path, monkeypatch, failure):
    monkeypatch.syspath_prepend(str(BENCHMARK_PATH.parent))
    import qualify_cuda_memory as qualify

    case = tmp_path / "case.json"
    case.write_text(json.dumps({"argv": [sys.executable, "-m", "gdsdiff", "a.gds", "b.gds", "--output-dir", "old"]}))
    output = tmp_path / "qualification"
    wall = iter([2.0] + [1.0] * 6 + [12.0 if failure == "full" else 3.0])
    comparison = iter([0.7] * 7 + [{"full": 0.7, "comparison": 2.5, "missing": None}[failure]])

    def run(args, cwd, log_path, env):
        folder = Path(args[args.index("--output-dir") + 1])
        assert folder.is_dir() and not tuple(folder.iterdir())
        for name, content in (("exact_diff.md", "Complete evidence"), ("diff_vertices.jsonl", "")):
            staged = folder / f".{name}.staged"
            staged.write_text(content)
            staged.replace(folder / name)
        (folder / "report.json").write_text(json.dumps({
            "exact_verification_complete": True,
            "backend": {"gpu_diff_complete": True, "gpu_work_performed": True},
            "exact_fallback": {"cuda_resident": {"device_memory": {"peak_live_bytes": 1}}},
            "timings": {"cuda_complete_evidence_s": next(comparison)},
        }))
        return {"exit_code": 1, "wall_s": next(wall), "host_rss_bytes": 1}

    monkeypatch.setattr(qualify, "run_process", run)
    monkeypatch.setattr(qualify, "signature", lambda folder: folder)
    monkeypatch.setattr(qualify, "verify", lambda actual, expected: None)
    monkeypatch.setattr(sys, "argv", ["qualify", str(case), "--output", str(output), "--full-wall-limit", "10",
                                    "--comparison-wall-limit", "2"])
    assert qualify.main() == 2
    evidence = json.loads((output / "qualification.json").read_text())
    assert evidence["summary"]["candidate"]["median_s"] == 1
    assert evidence["artifact_directory_initially_empty"]
    assert evidence["checks"] == {
        "full_command_wall": failure != "full", "complete_evidence_wall": failure == "full",
    }
