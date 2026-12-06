from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import gdstk
import jsonschema

import gdsdiff


_OUTER = ((0, 0), (20, 20))
_INNER = ((6, 6), (14, 14))
_ALLOWANCE = (0, 0, 16, 20)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify an installed gdsdiff wheel outside the checkout.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cpu-audit", action="store_true", help="Exercise the strict audit's CPU oracle without CUDA.")
    modes.add_argument("--cuda-exact", action="store_true", help="Require real CUDA and check strict diffs with and without an audit.")
    args = parser.parse_args()

    package_path = Path(gdsdiff.__file__).resolve()
    if "site-packages" not in package_path.parts:
        raise RuntimeError(f"gdsdiff did not resolve from site-packages: {package_path}")
    if gdsdiff.__version__ != version("gdsdiff"):
        raise RuntimeError("runtime and distribution versions differ")
    schema = json.loads(files("gdsdiff").joinpath("schemas/gdsdiff_report-v1.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)

    with tempfile.TemporaryDirectory(prefix="gdsdiff-installed-smoke-") as directory:
        root = Path(directory)
        before = _write_gds(root / "before.gds", *_OUTER)
        identical = _write_gds(root / "identical.gds", *_OUTER)
        changed = _write_gds(root / "changed.gds", *_INNER)
        report = root / "report.json"
        _run((str(before), str(identical), "--backend", "cpu"), 0)
        _run((str(before), str(changed), "--backend", "cpu", "--json-report", str(report)), 1)
        _run((str(root / "missing.gds"), str(changed), "--backend", "cpu"), 2)
        jsonschema.validate(json.loads(report.read_text(encoding="utf-8")), schema)
        _check_cpu_hierarchy(root, schema)
        if args.cpu_audit or args.cuda_exact:
            _check_cpu_audit_oracle(before, changed)
        if args.cuda_exact:
            _check_cuda_exact(before, changed, root, schema)
    mode = "CPU"
    if args.cuda_exact:
        mode = "CPU and strict CUDA with/without audit"
    elif args.cpu_audit:
        mode = "CPU and audit oracle"
    print(f"Installed gdsdiff {gdsdiff.__version__}: {mode} smoke passed (GDSTK {gdstk.__version__})")
    return 0


def _write_gds(path: Path, lower: tuple[int, int], upper: tuple[int, int]) -> Path:
    library = gdstk.Library(unit=1e-6, precision=1e-6)
    top = library.new_cell("TOP")
    top.add(gdstk.rectangle(lower, upper, layer=1, datatype=0))
    library.write_gds(path)
    return path


def _rectangle(x0: int, y0: int, x1: int, y1: int) -> tuple[tuple[int, int], ...]:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _check_cpu_hierarchy(root: Path, schema: dict) -> None:
    before, after = (root / name for name in ("array-before.gds", "array-after.gds"))
    for path in (before, after):
        library = gdstk.Library(unit=1e-6, precision=1e-6)
        leaf = library.new_cell("LEAF")
        leaf.add(gdstk.rectangle((0, 0), (3, 4), layer=1))
        top = library.new_cell("TOP")
        top.add(gdstk.Reference(leaf, columns=1000, rows=1000, spacing=(10, 20)))
        if path == after:
            top.add(gdstk.rectangle((9100, 3), (9108, 7), layer=1))
        library.write_gds(path)

    output = root / "array-report.json"
    _run((str(before), str(after), "--backend", "cpu", "--json-report", str(output)), 1)
    report = json.loads(output.read_text(encoding="utf-8"))
    jsonschema.validate(report, schema)
    hierarchy = report["exact_fallback"].get("cpu_hierarchy", {})
    layer, = report["layers"]
    if not (
        report["exact_verification_complete"]
        and report["backend"].get("evidence_engine_selected") == "cpu-hierarchy"
        and hierarchy.get("skipped_records") == 2_000_000
        and hierarchy.get("context_records") == 3
        and layer["new_minus_old_area_dbu2"] == "29"
        and report["inventory_delta_count"] == 1
    ):
        raise RuntimeError(f"installed CPU comparison did not verify the sparse array edit: {hierarchy}")


def _check_filled_ring(paths) -> None:
    from gdsdiff._filled_coverage_audit import same_orthogonal_filled_coverage

    # Four rectangles describe the expected ring without relying on a
    # particular hole bridge or just comparing the summed area.
    tiles = (
        _rectangle(0, 0, 6, 20), _rectangle(14, 0, 20, 20),
        _rectangle(6, 0, 14, 6), _rectangle(6, 14, 14, 20),
    )
    if not same_orthogonal_filled_coverage(paths, tiles):
        raise RuntimeError("installed comparison produced the wrong filled ring")


def _check_cpu_audit_oracle(before: Path, after: Path) -> None:
    from gdsdiff.exact_oracle import _run_unsplit_checked_oracle
    from gdsdiff.policy import classify_exact_differences

    buffers = (gdsdiff.extract_gds_polygons(path, top_name="TOP").buffer for path in (before, after))
    exact = _run_unsplit_checked_oracle(*buffers)
    layer, = exact.layers
    if layer.new_minus_old or layer.old_minus_new_twice_area != 672:
        raise RuntimeError("installed CPU audit oracle gave the wrong directional coverage")
    _check_filled_ring(fragment.points for fragment in layer.old_minus_new)
    allowance = gdsdiff.AllowedRegion(((1, 0),), "removal", _ALLOWANCE)
    policy = classify_exact_differences(exact, (allowance,))
    if (policy.expected_twice_area, policy.unexpected_twice_area) != (512, 160):
        raise RuntimeError("installed CPU audit oracle gave the wrong allowance evidence")


def _check_cuda_exact(before: Path, after: Path, root: Path, schema: dict) -> None:
    from collections import Counter

    from gdsdiff.exact_diff_markdown import _canonical_inventory_points

    inventory = Counter({
        ("inventory_before_only", 1, 0, _canonical_inventory_points(_rectangle(*_OUTER[0], *_OUTER[1]))): 1,
        ("inventory_after_only", 1, 0, _canonical_inventory_points(_rectangle(*_INNER[0], *_INNER[1]))): 1,
    })
    for audited in (False, True):
        output = root / ("audited" if audited else "unaudited")
        options = ("--audit-cpu-oracle",) if audited else ()
        _run((str(before), str(after), "--backend", "cuda", "--top", "TOP", "--require-gpu-diff",
              "--allow-region", "1:0,removal,0,0,16,20,0", "--output-dir", str(output), *options), 1)
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        jsonschema.validate(report, schema)
        stages = report["exact_fallback"]
        backend = report["backend"]
        if not (report["exact_verification_complete"] and backend["gpu_diff_complete"] and backend["gpu_work_performed"]
                and not backend["cpu_neutral_fallback"] and stages["mode"] == "cuda-exact-resident"
                and not stages["failures"] and stages["cuda_resident"]["holes"] == 1
                and stages["cuda_resident"]["policy_tasks"] > 0):
            raise RuntimeError("installed CUDA diff did not complete the ring and policy on device")
        layer, = report["layers"]
        areas = tuple(layer[key] for key in ("old_minus_new_area_dbu2", "new_minus_old_area_dbu2",
                                             "expected_area_dbu2", "unexpected_area_dbu2"))
        if areas != ("336", "0", "256", "80"):
            raise RuntimeError(f"incorrect CUDA directional or allowance areas: {areas}")
        audit = stages.get("cpu_oracle_audit")
        if audited:
            if (audit is None or audit["engine"] != f"gdstk-{gdstk.__version__}-unsplit-checked" or
                    not all(audit[key] for key in ("match", "coverage_match", "policy_match", "inventory_vertices_match"))):
                raise RuntimeError(f"installed CUDA audit did not verify the result: {audit}")
        elif audit is not None:
            raise RuntimeError("unaudited CUDA comparison unexpectedly ran an audit")

        with Path(report["artifacts"]["vertex_sidecar"]).open(encoding="utf-8") as sidecar:
            rows = [json.loads(line) for line in sidecar]
        coverage = [row for row in rows if row["kind"] == "coverage_component"]
        if sorted((row["direction"], row["twice_area_dbu2"], tuple(row["bbox_dbu"])) for row in coverage) != [
            ("coverage_before_only", 160, (16, 0, 20, 20)),
            ("coverage_before_only", 512, (0, 0, 16, 20)),
        ]:
            raise RuntimeError("installed CUDA diff did not emit both clipped pieces")
        _check_filled_ring(tuple(map(tuple, row["vertices_dbu"])) for row in coverage)
        observed = Counter(
            (row["direction"], row["layer"], row["datatype"], _canonical_inventory_points(tuple(map(tuple, row["vertices_dbu"]))))
            for row in rows if row["kind"] == "source_polygon_inventory"
        )
        if observed != inventory or report["inventory_delta_count"] != 2:
            raise RuntimeError("installed CUDA diff did not retain full source vertex evidence")


def _run(arguments: tuple[str, ...], expected: int) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "gdsdiff", *arguments], check=False, text=True, capture_output=True
    )
    if completed.returncode != expected:
        raise RuntimeError(
            f"unexpected gdsdiff exit {completed.returncode}, expected {expected}: {completed.stderr or completed.stdout}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
