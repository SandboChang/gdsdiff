"""Fresh-process strict CUDA qualification (Linux wait4, no fixture copies)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
from time import perf_counter

from gdsdiff._filled_coverage_audit import same_filled_coverage
from gdsdiff.exact_diff_markdown import _canonical_inventory_points


_EMPTY_RUNTIME = """
import json
import subprocess
import numpy as np
from gdsdiff.cli import main
from gdsdiff.cuda_diff import ResidentEvidence
from gdsdiff.backends.cuda_exact import run_cuda_resident_diff
from gdsdiff.geometry import LayerTable, PolygonBuffer

empty = PolygonBuffer(np.empty((0, 2), np.int64), np.zeros(1, np.uint64), np.empty(0, np.uint32),
                      np.empty((0, 4), np.int64), np.empty(0, np.uint32), np.empty(0, np.uint64), LayerTable(()))
with run_cuda_resident_diff(empty, empty) as run:
    stats = run.stats
try:
    snapshot = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True,
    )
except (OSError, subprocess.CalledProcessError):
    snapshot = None
print(json.dumps({"device": stats.get("device_memory"), "fixed_board_snapshot_mib": snapshot}))
"""


def run_process(args, cwd, log_path, env):
    with log_path.open("wb") as log:
        start = perf_counter()
        process = subprocess.Popen([sys.executable, "-B", *args], cwd=cwd, stdout=log, stderr=log, env=env)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    return {"exit_code": process.returncode, "wall_s": perf_counter() - start, "host_rss_bytes": usage.ru_maxrss * 1024}


def signature(folder):
    report = json.loads((folder / "report.json").read_text())
    inventory, coverage = Counter(), defaultdict(list)
    if not report["exact_verification_complete"]:
        raise RuntimeError(f"incomplete strict evidence in {folder}")
    with (folder / "diff_vertices.jsonl").open() as file:
        for line in file:
            item = json.loads(line)
            key = item["layer"], item["datatype"], item["direction"]
            vertices = tuple(map(tuple, item["vertices_dbu"]))
            if item["kind"] == "source_polygon_inventory":
                inventory[(*key, _canonical_inventory_points(vertices))] += 1
            else:
                coverage[key].append(vertices)
    return report["status"], report["unexpected_summary"], inventory, coverage


def verify(a, b):
    if a[:3] != b[:3]:
        raise RuntimeError("verdict, allowance totals, or complete inventory differ")
    for key in a[3].keys() | b[3].keys():
        x, y = a[3].get(key, ()), b[3].get(key, ())
        if Counter(map(_canonical_inventory_points, x)) == Counter(map(_canonical_inventory_points, y)):
            continue
        if not same_filled_coverage(x, y):
            raise RuntimeError(f"directional filled coverage differs for {key}")


def stats(samples):
    values = sorted(run["wall_s"] for run in samples)
    median = statistics.median(values)
    p25, _, p75 = statistics.quantiles(values, n=4, method="inclusive")
    return {"median_s": median, "p90_s": values[math.ceil(0.9 * len(values)) - 1],
            "iqr_s": p75 - p25, "max_host_rss_bytes": max(run["host_rss_bytes"] for run in samples)}


def cuda_allocation_high_water(path):
    """Reconstruct owned device allocation lifetimes from a CUPTI export."""
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        records = db.execute(
            "SELECT globalPid, deviceId, contextId, address, bytes, memKind, memoryOperationType "
            "FROM CUDA_GPU_MEMORY_USAGE_EVENTS ORDER BY start, rowid"
        )
        live, peak, total, fixed = 0, 0, 0, 0
        active = {}
        for process, device, context, address, count, kind, operation in records:
            if kind in (5, 6):
                if operation == 0:
                    fixed += count
                continue
            if kind not in (2, 3, 4):
                continue
            key = process, device, context, address
            if operation == 0:
                if key in active:
                    raise ValueError("CUDA trace allocated an already-live address")
                active[key] = count
                live += count
                total += count
                peak = max(peak, live)
            elif operation == 1:
                if active.pop(key) != count:
                    raise ValueError("CUDA trace released a different allocation size")
                live -= count
            else:
                raise ValueError("unrecognized CUDA allocation operation")
        if not total or active or live:
            raise ValueError("CUDA trace did not capture a complete allocation lifecycle")
        return {"peak_live_bytes": peak, "allocated_total_bytes": total, "static_module_bytes": fixed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command_json", type=Path, help="CLI arguments array or a prior report with its command.")
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-src", type=Path)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--absolute-host-limit", type=int)
    parser.add_argument("--gds-dependent-limit", type=int)
    parser.add_argument("--device-limit", type=int)
    parser.add_argument("--allocation-trace", type=Path,
                        help="Nsight Systems SQLite export from a separate run with identical inputs/options.")
    options = parser.parse_args()
    if not sys.platform.startswith("linux") or options.repeats < 7:
        parser.error("requires Linux and at least seven measured runs")
    source = Path(__file__).resolve().parents[2] / "src"
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = json.loads(options.command_json.read_text())
    args = list(data["command"][1:] if isinstance(data, dict) else data)
    if "--audit-cpu-oracle" in args or "--output-dir" not in args:
        parser.error("time unaudited --output-dir runs; run independent audits separately")
    variants = {"candidate": source}
    if options.reference_src:
        variants["reference"] = options.reference_src.resolve()
    cases = {name: [] for name in variants}
    empty_runs = []

    def trial(name, round_number):
        folder = output / name
        args[args.index("--output-dir") + 1] = str(folder)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(variants[name]), env.get("PYTHONPATH"))))
        result = run_process(["-m", "gdsdiff", *args], options.cwd, output / f"{name}-{round_number}.log", env)
        if result["exit_code"] not in (0, 1):
            raise RuntimeError(f"{name} exit {result['exit_code']}, see {output / f'{name}-{round_number}.log'}")
        report = json.loads((folder / "report.json").read_text())
        if not (report["exact_verification_complete"] and report["backend"]["gpu_diff_complete"]):
            raise RuntimeError(f"{name} did not complete strict CUDA evidence")
        result["device"] = report["exact_fallback"]["cuda_resident"].get("device_memory")
        return result

    for name in variants:
        trial(name, "warmup")
    expected = signature(output / "candidate")
    if "reference" in variants:
        verify(expected, signature(output / "reference"))
    for repeat in range(options.repeats):
        order = tuple(variants)
        for name in order if repeat % 2 == 0 else reversed(order):
            cases[name].append(trial(name, repeat))
        if options.gds_dependent_limit:
            log = output / f"empty-{repeat}.log"
            empty_runs.append(run_process(["-c", _EMPTY_RUNTIME], options.cwd, log, os.environ))
            empty_runs[-1].update(json.loads(log.read_text()))
            if empty_runs[-1]["exit_code"]:
                raise RuntimeError("no-GDS CUDA runtime baseline failed")

    verify(expected, signature(output / "candidate"))
    summaries = {name: stats(runs) for name, runs in cases.items()}
    candidate = summaries["candidate"]
    candidate["max_cuda_owned_bytes"] = max(run["device"]["peak_live_bytes"] for run in cases["candidate"])
    checks = {}
    if options.absolute_host_limit:
        checks["absolute_host_rss"] = candidate["max_host_rss_bytes"] <= options.absolute_host_limit
    if options.device_limit:
        checks["cuda_owned"] = candidate["max_cuda_owned_bytes"] <= options.device_limit
    if empty_runs:
        candidate["gds_dependent_host_rss_bytes"] = max(
            0, candidate["max_host_rss_bytes"] - min(run["host_rss_bytes"] for run in empty_runs),
        )
        candidate["gds_dependent_cuda_owned_bytes"] = max(
            0, candidate["max_cuda_owned_bytes"] - min(run["device"]["peak_live_bytes"] for run in empty_runs),
        )
        checks["gds_dependent_host_rss"] = candidate["gds_dependent_host_rss_bytes"] <= options.gds_dependent_limit
        checks["gds_dependent_cuda_owned"] = candidate["gds_dependent_cuda_owned_bytes"] <= options.gds_dependent_limit
    if reference := summaries.get("reference"):
        for key in ("median_s", "p90_s"):
            checks[key] = candidate[key] <= reference[key] + reference["iqr_s"]
    trace = cuda_allocation_high_water(options.allocation_trace) if options.allocation_trace else None
    if trace:
        checks["allocation_trace"] = (
            trace["peak_live_bytes"] == candidate["max_cuda_owned_bytes"] and
            trace["allocated_total_bytes"] in {run["device"]["allocated_total_bytes"] for run in cases["candidate"]}
        )
    evidence = {"command": args, "cuda_module_loading": os.environ.get("CUDA_MODULE_LOADING", "driver-default"),
                "allocation_trace": trace,
                "runs": cases, "empty_runtime_runs": empty_runs, "summary": summaries, "checks": checks}
    (output / "qualification.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps({"summary": summaries, "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
