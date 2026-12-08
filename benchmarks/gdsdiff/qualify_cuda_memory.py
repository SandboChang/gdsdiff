"""Fresh-process strict CUDA qualification (Linux wait4, no fixture copies)."""
from __future__ import annotations

import argparse
from array import array
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from gdsdiff._filled_coverage_audit import same_filled_coverage
from gdsdiff._recovery_worker import run_cpu_recovery
from gdsdiff.exact_diff_markdown import _canonical_inventory_points


_EMPTY_RUNTIME = """
import json
import os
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
try:
    entries = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], text=True,
    )
    process_gpu_bytes = sum(int(mib) << 20 for pid, mib in map(lambda row: row.split(","), entries.splitlines())
                            if int(pid) == os.getpid())
except (OSError, ValueError, subprocess.CalledProcessError):
    process_gpu_bytes = None
print(json.dumps({"device": stats.get("device_memory"), "fixed_board_snapshot_mib": snapshot,
                  "process_gpu_bytes": process_gpu_bytes}))
"""


def run_process(args, cwd, log_path, env):
    with log_path.open("wb") as log:
        start = perf_counter()
        process = subprocess.Popen([sys.executable, "-B", *args], cwd=cwd, stdout=log, stderr=log, env=env)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    return {"exit_code": process.returncode, "wall_s": perf_counter() - start, "host_rss_bytes": usage.ru_maxrss * 1024,
            "user_cpu_s": usage.ru_utime, "system_cpu_s": usage.ru_stime}


@dataclass
class Signature:
    status: str
    totals: dict
    directory: TemporaryDirectory

    @property
    def path(self):
        return Path(self.directory.name) / "evidence.sqlite"


@dataclass(frozen=True)
class RationalSignature:
    status: str
    totals: dict
    sidecar_sha256: str


def signature(folder, *, neutral=False):
    report = json.loads((folder / "report.json").read_text())
    if not report["exact_verification_complete"]:
        raise RuntimeError(f"incomplete strict evidence in {folder}")
    # The neutral vertex sidecar intentionally has no policy labels. Compare
    # classification per layer in the report, not just the overall verdict.
    layer_fields = ("present_old", "present_new", "polygon_count_old", "polygon_count_new",
                    "old_minus_new_area_dbu2", "new_minus_old_area_dbu2", "xor_area_dbu2",
                    "expected_area_dbu2", "unexpected_area_dbu2", "exact_status")
    totals = {"summary": report["unexpected_summary"], "layers": {
        (layer["layer"], layer["datatype"]): tuple(layer[field] for field in layer_fields)
        for layer in report["layers"]}}
    if report.get("schema_version") == "gdsdiff-report-v2":
        # For a frozen rational binary, compare every expanded byte outside
        # the timing interval. Cross-convention accuracy requires a separate
        # geometric certificate, not equality with rounded GDSTK output.
        totals["counts"] = report["coverage_component_count"],report["inventory_delta_count"]
        digest = hashlib.sha256()
        with (folder / "diff_vertices.jsonl").open("rb") as source:
            while block := source.read(1 << 20):
                digest.update(block)
        return RationalSignature(report["evidence_status" if neutral else "status"],totals,digest.hexdigest())
    result = Signature(report["evidence_status" if neutral else "status"], totals,
                       TemporaryDirectory(prefix="gdsdiff-qualify-"))
    expected_remaining = {(layer["layer"], layer["datatype"]): int(2 * Decimal(layer["expected_area_dbu2"]))
                          for layer in report["layers"]}
    coverage_count = inventory_count = 0
    with closing(sqlite3.connect(result.path)) as db, (folder / "diff_vertices.jsonl").open() as file:
        db.executescript("""
            PRAGMA cache_size=-8192; PRAGMA temp_store=FILE; PRAGMA journal_mode=OFF;
            PRAGMA max_page_count=4194304;
            CREATE TABLE rows(kind TEXT, layer INTEGER, dt INTEGER, dir TEXT, class TEXT, points BLOB,
                              n INTEGER, PRIMARY KEY(kind,layer,dt,dir,class,points)) WITHOUT ROWID;
            CREATE TABLE coverage(layer INTEGER,dt INTEGER,dir TEXT,class TEXT,x0 INTEGER,x1 INTEGER,raw BLOB);
            CREATE INDEX region ON coverage(layer,dt,dir,class,x0);
        """)
        while line := file.readline((32 << 20) + 1):
            if len(line) > 32 << 20:
                raise RuntimeError("one contour exceeds the qualification reader's working allowance")
            item = json.loads(line)
            layer = item["layer"], item["datatype"]
            vertices = tuple(map(tuple, item["vertices_dbu"]))
            is_inventory = item["kind"] == "source_polygon_inventory"
            if is_inventory:
                inventory_count += 1
                expected_id = f"inventory-{inventory_count:06d}"
                classification = ""
            else:
                coverage_count += 1
                expected_id = f"coverage-{coverage_count:06d}"
                # The neutral sidecar orders expected components before
                # unexpected components within a layer. Recover that prefix
                # using exact half-DBU-squared report totals.
                classification = "expected" if expected_remaining[layer] else "unexpected"
                if classification == "expected":
                    expected_remaining[layer] -= item["twice_area_dbu2"]
                    if expected_remaining[layer] < 0:
                        raise RuntimeError(f"unclassifiable coverage sidecar prefix in {folder} for {layer}")
            key = *layer, item["direction"], classification
            raw_json = json.dumps(vertices, separators=(",", ":")).encode("ascii")
            if (item["id"] != expected_id or item["vertex_count"] != len(vertices) or
                    item["points_sha256"] != hashlib.sha256(raw_json).hexdigest()):
                raise RuntimeError(f"corrupt vertex sidecar row {expected_id} in {folder}")

            def packed(points):
                return array("q", (v for pair in points for v in pair)).tobytes()
            db.execute("INSERT INTO rows VALUES(?,?,?,?,?,?,1) ON CONFLICT DO UPDATE SET n=n+1",
                       (item["kind"], *key, packed(_canonical_inventory_points(vertices))))
            if not is_inventory:
                box = item["bbox_dbu"]
                db.execute("INSERT INTO coverage VALUES(?,?,?,?,?,?,?)", (*key, box[0], box[2], packed(vertices)))
        db.commit()
    if (coverage_count, inventory_count) != (report["coverage_component_count"], report["inventory_delta_count"]):
        raise RuntimeError(f"sidecar row counts differ from the complete report in {folder}")
    if any(expected_remaining.values()):
        raise RuntimeError(f"sidecar does not contain the complete expected area in {folder}")
    return result


def verify(a, b):
    if isinstance(a,RationalSignature) or isinstance(b,RationalSignature):
        if a != b:
            raise RuntimeError("expanded rational evidence differs; certify geometric parity independently")
        return
    if (a.status,a.totals) != (b.status,b.totals):
        raise RuntimeError("verdict or allowance totals differ")
    with closing(sqlite3.connect(a.path)) as db:
        db.execute("ATTACH ? AS other", (str(b.path),))
        # Compare full byte strings and multiplicities, never hashes alone.
        where = "WHERE kind='source_polygon_inventory'"
        def differs(where, params=()):
            for x,y in (("main","other"),("other","main")):
                if db.execute(f"SELECT 1 FROM {x}.rows a LEFT JOIN {y}.rows b "
                              "USING(kind,layer,dt,dir,class,points) " + where +
                              " AND (b.n IS NULL OR a.n!=b.n) LIMIT 1", params).fetchone():
                    return True
            return False
        if differs(where):
            raise RuntimeError("complete inventory vertices or multiplicities differ")
        for key in db.execute("SELECT DISTINCT layer,dt,dir,class FROM coverage UNION "
                              "SELECT DISTINCT layer,dt,dir,class FROM other.coverage"):
            cond = "WHERE layer=? AND dt=? AND dir=? AND class=?"
            if not differs(cond + " AND kind!='source_polygon_inventory'", key):
                continue
            if same_boundary_winding(db, cond, key):
                continue
            select = "SELECT x0,x1,raw,{} AS side FROM {}.coverage " + cond
            rows = db.execute(select.format(0,"main") + " UNION ALL " + select.format(1,"other") + " ORDER BY x0",
                              (*key,*key))
            paths, high, size = ([], []), None, 0
            def check_group():
                if not run_cpu_recovery(same_filled_coverage, *paths):
                    raise RuntimeError(f"directional filled coverage differs for {key}")
            for low,end,raw,side in rows:
                if high is not None and low>high:
                    check_group()
                    paths, high, size = ([], []), None, 0
                high = end if high is None else max(high,end)
                size += len(raw)
                if size > 16 << 20:
                    raise RuntimeError(f"coverage parity group exceeds the bounded qualification window for {key}")
                xy = iter(memoryview(raw).cast("q"))
                paths[side].append(tuple(zip(xy,xy)))
            check_group()


def same_boundary_winding(db, where, params):
    """Prove equal filled boundaries without keeping a whole connected region."""
    def events():
        for side, schema in ((1, "main"), (-1, "other")):
            for (raw,) in db.execute(f"SELECT raw FROM {schema}.coverage " + where, params):
                xy = iter(memoryview(raw).cast("q"))
                vertices = tuple(zip(xy, xy))
                signed = sum(x * v - y * u for (x, y), (u, v) in zip(vertices, vertices[1:] + vertices[:1]))
                if not signed:
                    raise ValueError("orientation of a zero-area contour cannot prove winding")
                sense = side if signed > 0 else -side
                for (x, y), (u, v) in zip(vertices, vertices[1:] + vertices[:1]):
                    dx, dy = u - x, v - y
                    g = math.gcd(dx, dy)
                    if not g:
                        continue
                    if dx < 0 or (not dx and dy < 0):
                        dx, dy = -dx, -dy
                    dx, dy = dx // g, dy // g
                    line = (dx * y - dy * x).to_bytes(17, "big", signed=True)
                    yield dx, dy, line, x if dx else y, sense
                    yield dx, dy, line, u if dx else v, -sense

    with TemporaryDirectory(prefix="gdsdiff-winding-") as directory, closing(
        sqlite3.connect(Path(directory) / "edges.db")
    ) as edge:
        edge.executescript("""PRAGMA journal_mode=OFF; PRAGMA cache_size=-8192; PRAGMA max_page_count=2097152;
            CREATE TABLE edge(dx INTEGER,dy INTEGER,line BLOB,position INTEGER,weight INTEGER,
                              PRIMARY KEY(dx,dy,line,position)) WITHOUT ROWID;""")
        try:
            edge.executemany("INSERT INTO edge VALUES(?,?,?,?,?) ON CONFLICT DO UPDATE SET weight=weight+excluded.weight",
                             events())
        except (ValueError, OverflowError, sqlite3.Error):
            return False
        return edge.execute("SELECT 1 FROM edge WHERE weight!=0 LIMIT 1").fetchone() is None


def stats(samples):
    values = sorted(run["wall_s"] for run in samples)
    median = statistics.median(values)
    p25, _, p75 = statistics.quantiles(values, n=4, method="inclusive")
    return {"median_s": median, "p90_s": values[math.ceil(0.9 * len(values)) - 1],
            "max_wall_s": values[-1], "iqr_s": p75 - p25,
            "max_host_rss_bytes": max(run["host_rss_bytes"] for run in samples)}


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
    from measure_process import command_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command_json", type=Path, help="CLI arguments array or a prior report with its command.")
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-src", type=Path, help="Use a frozen candidate source tree instead of the working tree.")
    parser.add_argument("--reference-src", type=Path)
    parser.add_argument("--reference-evidence", type=Path,
                        help="Check against existing complete artifacts without retiming the reference.")
    parser.add_argument("--full-wall-limit", type=float,
                        help="Maximum seconds allowed for each measured candidate command, including artifact writes.")
    parser.add_argument("--comparison-wall-limit", type=float,
                        help="Maximum seconds allowed to prepare complete exact CUDA evidence, before report rendering.")
    parser.add_argument("--budget", type=int, help="Use the same explicit workspace budget for both variants.")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--absolute-host-limit", type=int)
    parser.add_argument("--gds-dependent-limit", type=int)
    parser.add_argument("--device-limit", type=int)
    parser.add_argument("--allocation-trace", type=Path,
                        help="Nsight Systems SQLite export from a separate run with identical inputs/options.")
    options = parser.parse_args()
    if not sys.platform.startswith("linux") or options.repeats < 7:
        parser.error("requires Linux and at least seven measured runs")
    if options.full_wall_limit is not None and (not math.isfinite(options.full_wall_limit) or options.full_wall_limit <= 0):
        parser.error("--full-wall-limit must be a positive finite number")
    if options.comparison_wall_limit is not None and (
            not math.isfinite(options.comparison_wall_limit) or options.comparison_wall_limit <= 0):
        parser.error("--comparison-wall-limit must be a positive finite number")
    source = options.candidate_src.resolve() if options.candidate_src else Path(__file__).resolve().parents[2] / "src"
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = json.loads(options.command_json.read_text())
    args = list(command_args(data))
    if options.budget is not None:
        if "--memory-budget-bytes" in args:
            args[args.index("--memory-budget-bytes") + 1] = str(options.budget)
        else:
            args += ["--memory-budget-bytes", str(options.budget)]
    if "--audit-cpu-oracle" in args or "--output-dir" not in args or any(
        arg.split("=",1)[0] == "--geometry-cache-dir" for arg in args
    ):
        parser.error("time unaudited --output-dir runs; run independent audits separately")
    variants = {"candidate": source}
    if options.reference_src:
        variants["reference"] = options.reference_src.resolve()
    cases = {name: [] for name in variants}
    empty_runs = []

    def trial(name, round_number):
        folder = output / name
        folder.mkdir(exist_ok=False)
        args[args.index("--output-dir") + 1] = str(folder)
        artifacts = tuple(folder / artifact for artifact in ("exact_diff.md","diff_vertices.jsonl"))
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(variants[name]), env.get("PYTHONPATH"))))
        result = run_process(["-m", "gdsdiff", *args], options.cwd, output / f"{name}-{round_number}.log", env)
        if result["exit_code"] not in (0, 1):
            raise RuntimeError(f"{name} exit {result['exit_code']}, see {output / f'{name}-{round_number}.log'}")
        report = json.loads((folder / "report.json").read_text())
        backend = report["backend"]
        if not (report["exact_verification_complete"] and backend["gpu_diff_complete"] and backend["gpu_work_performed"]):
            raise RuntimeError(f"{name} did not complete strict CUDA evidence")
        if backend.get("audit_cpu_oracle") or backend.get("cpu_neutral_fallback"):
            raise RuntimeError(f"{name} used CPU audit or CPU comparison")
        for path in artifacts:
            if not path.is_file():
                raise RuntimeError(f"{name} did not freshly publish {path.name}")
        result["device"] = report["exact_fallback"]["cuda_resident"].get("device_memory")
        result["complete_evidence_s"] = report.get("timings", {}).get("cuda_complete_evidence_s")
        return result

    for name in variants:
        trial(name, "warmup")
    expected = signature(output / "candidate")
    if "reference" in variants:
        verify(expected, signature(output / "reference"))
    if options.reference_evidence:
        verify(expected, signature(options.reference_evidence))
    for repeat in range(options.repeats):
        order = tuple(variants)
        for name in order if repeat % 2 == 0 else reversed(order):
            # Publish into an empty directory in every fresh process. Keep
            # the last output without timing deletion of earlier artifacts.
            shutil.rmtree(output / name)
            cases[name].append(trial(name, repeat))
            if isinstance(expected,RationalSignature):
                verify(expected,signature(output / name))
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
    if options.full_wall_limit is not None:
        checks["full_command_wall"] = candidate["max_wall_s"] < options.full_wall_limit
    comparison = [run["complete_evidence_s"] for run in cases["candidate"]]
    measured = all(value is not None and math.isfinite(value) and value >= 0 for value in comparison)
    if measured:
        candidate.update(median_complete_evidence_s=statistics.median(comparison), max_complete_evidence_s=max(comparison))
    if options.comparison_wall_limit is not None:
        checks["complete_evidence_wall"] = measured and candidate["max_complete_evidence_s"] <= options.comparison_wall_limit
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
        checks["median_5_percent"] = candidate["median_s"] <= 1.05 * reference["median_s"]
    trace = cuda_allocation_high_water(options.allocation_trace) if options.allocation_trace else None
    if trace:
        checks["allocation_trace"] = (
            trace["peak_live_bytes"] == candidate["max_cuda_owned_bytes"] and
            trace["allocated_total_bytes"] in {run["device"]["allocated_total_bytes"] for run in cases["candidate"]}
        )
    evidence = {"command": args, "artifact_directory_initially_empty": True,
                "cuda_module_loading": os.environ.get("CUDA_MODULE_LOADING", "driver-default"),
                "allocation_trace": trace, "full_wall_limit_s": options.full_wall_limit,
                "comparison_wall_limit_s": options.comparison_wall_limit,
                "runs": cases, "empty_runtime_runs": empty_runs, "summary": summaries, "checks": checks}
    (output / "qualification.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps({"summary": summaries, "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
