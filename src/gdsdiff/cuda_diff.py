from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ._filled_coverage_audit import same_orthogonal_filled_coverage
from .api import (
    CompareRunResult, _GpuComparisonUnavailable, _extract_pair, _gpu_polygon_native_inputs,
    _input_json, _layer_summaries, _native_polygon_input_json, _neutral_compare_status,
    _neutral_evidence_report_fields, _record_exact_markdown_artifacts, _validate_native_comparison_grid,
    _write_gpu_polygon_unavailable_markdown,
)
from .backends.cuda_exact import CudaExactDiffError, ResidentEvidence, run_cuda_resident_diff
from .backends.polygon_extract_ctypes import PolygonExtractCtypesUnavailable
from .config import CompareConfig
from .diff_gds import write_diff_gds
from .exact_diff_markdown import (
    PolygonInventoryDelta, PolygonInventoryRecord, _PackedInventorySummary, _canonical_inventory_points,
    _write_packed_exact_diff_markdown, build_polygon_inventory_delta,
)
from .exact_oracle import ExactOracleResult, LayerExactDiff, _fragment_sort_key, _run_unsplit_checked_oracle, format_twice_area
from .gds_metadata import read_gds_metadata
from .grid import resolve_comparison_grid
from .policy import (
    LayerPolicyResult, PolicyClassificationResult, _component_from_fragment,
    _effective_policy_json, classify_exact_differences,
)
from .report import CompareReport, build_layer_reports
from .semantics import CompareStatus, DifferenceDirection, PathPolicy
from .tiling import CpuTilePrefilterResult


_MODE = "cuda-exact-resident"
_DIRECTIONS = (DifferenceDirection.REMOVAL, DifferenceDirection.ADDITION)


def _independent_inputs(config: CompareConfig):
    a, b = read_gds_metadata(config.old_path), read_gds_metadata(config.new_path)
    old_top, new_top = config.old_top or config.top, config.new_top or config.top
    if old_top is None and new_top is None:
        common = set(a.top_names) & set(b.top_names)
        if len(common) == 1:
            old_top = new_top = next(iter(common))
    grid = resolve_comparison_grid(a, b, dbu=config.dbu, precision=config.precision)
    old, new = _extract_pair(replace(config, dbu=grid.grid.meters_per_dbu), old_top_name=old_top, new_top_name=new_top)
    return old, new, _input_json(old, a.to_json()), _input_json(new, b.to_json())


def _inputs(config: CompareConfig):
    old_top, new_top = config.old_top or config.top, config.new_top or config.top
    native_eligible = (
        old_top is not None and new_top is not None and config.path_policy == PathPolicy.GDSTK
        and (config.layers == "all" or all(max(layer.layer, layer.datatype) <= 32767 for layer in config.layers))
    )
    if native_eligible:
        try:
            _validate_native_comparison_grid(config)
            old, new, native_timings = _gpu_polygon_native_inputs(
                replace(config, geometry_cache_dir=None), old_top_name=old_top, new_top_name=new_top, compute_hashes=False,
            )
        except (PolygonExtractCtypesUnavailable, _GpuComparisonUnavailable, OSError):
            pass
        else:
            if old.oracle_reuse_eligible and new.oracle_reuse_eligible:
                return (old, new, _native_polygon_input_json(config.old_path, old_top, old),
                        _native_polygon_input_json(config.new_path, new_top, new), native_timings)
    # Parsing, path polygonization, and grid normalization may use GDSTK.
    # Neither parsing route invokes its Boolean engine or computes the delta.
    return (*_independent_inputs(config), {})


def _materialize(evidence: ResidentEvidence, config: CompareConfig) -> tuple[ExactOracleResult, PolicyClassificationResult]:
    coverage = defaultdict(lambda: ([], []))
    classified = defaultdict(lambda: ([], []))
    for layer, direction, fragment in evidence.geometry(evidence.result.coverage):
        coverage[layer][direction].append(fragment)
    for layer, kind, fragment in evidence.geometry(evidence.result.policy):
        expected = kind >= 4
        classified[layer][expected].append(
            _component_from_fragment(layer, _DIRECTIONS[kind % 2], "expected" if expected else "unexpected", fragment)
        )
    layer_diffs = []
    policy_layers = []
    for layer in evidence.layers:
        left, right = map(tuple, coverage[layer])
        layer_diffs.append(LayerExactDiff(layer, left, right, tuple(sorted(left + right, key=_fragment_sort_key))))
        outside, allowed = classified[layer]
        policy_layers.append(LayerPolicyResult(layer, tuple(allowed), tuple(outside)))
    return ExactOracleResult(tuple(layer_diffs)), PolicyClassificationResult(
        tuple(policy_layers), _effective_policy_json(config.allowed_regions), config.failure_policy,
    )


def _materialize_inventory(evidence: ResidentEvidence) -> PolygonInventoryDelta:
    inventory = ([], [])
    for layer, direction, fragment in evidence.geometry(evidence.result.inventory):
        inventory[direction].append(PolygonInventoryRecord(
            layer.layer, layer.datatype, _DIRECTIONS[direction], fragment.points, fragment.bbox, fragment.twice_area,
        ))
    return PolygonInventoryDelta(tuple(inventory[0]), tuple(inventory[1]))


def _gds_serialization_rows(evidence: ResidentEvidence, policy: PolicyClassificationResult) -> PolicyClassificationResult:
    parts = defaultdict(lambda: ([], []))
    for layer, kind, fragment in evidence.geometry(evidence.result.gds):
        expected = kind >= 4
        parts[layer][expected].append(_component_from_fragment(
            layer, _DIRECTIONS[kind % 2], "expected" if expected else "unexpected", fragment,
        ))
    return replace(policy, layers=tuple(LayerPolicyResult(layer, tuple(allowed), tuple(outside))
                                        for layer, (outside, allowed) in sorted(parts.items())))


@contextmanager
def _stage_diff_gds(path: str | Path | None, evidence: ResidentEvidence, policy: PolicyClassificationResult):
    if path is None:
        yield
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_dir():
        raise IsADirectoryError(target)
    with TemporaryDirectory(prefix=".gdsdiff-gds-", dir=target.parent) as dirpath:
        temporary = Path(dirpath) / "diff.gds"
        rows = _gds_serialization_rows(evidence, policy)
        write_diff_gds(rows, temporary, _device_packed=True, _point_scale=1000)
        yield
        temporary.replace(target)


def _inventory_summary(evidence: ResidentEvidence) -> _PackedInventorySummary:
    counts = [[0, 0, 0, 0] for _ in evidence.layers]
    for i in range(evidence.changed_count):
        row = evidence.result.inventory.rows[i]
        counts[row.task][row.kind] += 1
        counts[row.task][row.kind + 2] += row.twice_area
    layers = tuple((layer.layer, layer.datatype, *row) for layer, row in zip(evidence.layers, counts) if row[0] or row[1])
    return _PackedInventorySummary(sum(row[0] for row in counts), sum(row[1] for row in counts), layers)


def _key(fragment):
    return fragment.bbox, fragment.twice_area, _canonical_inventory_points(fragment.points)


def _coverage_rows(exact):
    for layer in exact.layers:
        for direction, fragments in enumerate((layer.old_minus_new, layer.new_minus_old)):
            for fragment in fragments:
                yield (layer.layer, direction), fragment


def _policy_rows(policy):
    return (((layer.layer, c.direction, c.classification), c) for layer in policy.layers for c in layer.components)


def _coverage_parity(actual_rows, reference_rows):
    groups = defaultdict(list), defaultdict(list)
    for grouped, rows in zip(groups, (actual_rows, reference_rows)):
        for key, fragment in rows:
            grouped[key].append(fragment)
    exact_vertices = same_fill = True
    for key in groups[0].keys() | groups[1].keys():
        actual, reference = (grouped.get(key, ()) for grouped in groups)
        if Counter(map(_key, actual)) == Counter(map(_key, reference)):
            continue
        exact_vertices = False
        if (sum(f.twice_area for f in actual) != sum(f.twice_area for f in reference) or
                not same_orthogonal_filled_coverage((f.points for f in actual), (f.points for f in reference))):
            same_fill = False
    return same_fill, exact_vertices


def _inventory_keys(inventory):
    return Counter((row.layer, row.datatype, row.direction, _key(row)) for row in (*inventory.removed, *inventory.added))


def _audit(config, exact, policy, inventory):
    import gdstk

    before, after, _, _ = _independent_inputs(config)
    reference = _run_unsplit_checked_oracle(before.buffer, after.buffer)
    reference_policy = classify_exact_differences(reference, config.allowed_regions, failure_policy=config.failure_policy)
    reference_inventory = build_polygon_inventory_delta(before.buffer, after.buffer)
    coverage_match, coverage_vertices_match = _coverage_parity(_coverage_rows(exact), _coverage_rows(reference))
    policy_match, policy_vertices_match = _coverage_parity(_policy_rows(policy), _policy_rows(reference_policy))
    inventory_match = _inventory_keys(inventory) == _inventory_keys(reference_inventory)
    return {
        "engine": f"gdstk-{gdstk.__version__}-unsplit-checked",
        "match": coverage_match and policy_match and inventory_match,
        "coverage_match": coverage_match, "policy_match": policy_match,
        "coverage_vertices_match": coverage_vertices_match, "policy_vertices_match": policy_vertices_match,
        "inventory_vertices_match": inventory_match,
    }


def _compare_cuda_exact(
    config: CompareConfig,
    *,
    diff_gds_path: str | Path | None,
    markdown_path: str | Path | None,
    exact_diff_markdown_path: str | Path | None,
    audit_cpu_oracle: bool,
    command: tuple[str, ...],
    start: float,
) -> CompareRunResult:
    prefilter = CpuTilePrefilterResult(candidate_tiles=())
    backend = {
        "requested": config.backend.value, "name": "cuda", "exact_mode": True, "fallback_reason": None,
        "evidence_engine_requested": config.evidence_engine.value, "evidence_engine_selected": _MODE,
        "gpu_work_performed": False, "gpu_requirement_met": False, "gpu_diff_complete": False,
        "cpu_neutral_fallback": False, "audit_cpu_oracle": audit_cpu_oracle,
    }
    stages = {
        "mode": _MODE, "engine": _MODE, "engine_status": "failed", "window_count": 0, "escalated_layers": [],
        "failures": [], "audit_cpu_oracle": audit_cpu_oracle,
    }
    timings = {}
    semantics = config.to_json_dict()
    old_input, new_input = {"path": str(config.old_path)}, {"path": str(config.new_path)}
    selection = {"old_top": config.old_top or config.top, "new_top": config.new_top or config.top, "layers": semantics["layers"]}
    artifacts: dict[str, str] = {}
    errors = ()
    exact = ExactOracleResult(())
    policy = PolicyClassificationResult((), _effective_policy_json(config.allowed_regions), config.failure_policy)
    layer_reports = ()
    stage = "normalized-input"
    try:
        ingest = perf_counter()
        old, new, old_input, new_input, input_timings = _inputs(config)
        timings.update(input_timings)
        timings["native_parse_s"] = perf_counter() - ingest
        selection.update(old_top=old.top_name, new_top=new.top_name)
        if config.require_top_name_match and old.top_name != new.top_name:
            raise ValueError("selected top names differ")
        presence, counts = _layer_summaries(old.buffer, new.buffer)
        if config.layers != "all" and not config.allow_empty_selected_layer:
            absent = set(config.layers) - set(presence)
            if absent:
                raise ValueError(f"selected layer(s) absent in both inputs: {', '.join(str(x) for x in sorted(absent))}")
        stage = "cuda-resident-diff"
        with run_cuda_resident_diff(old.buffer, new.buffer, config.allowed_regions,
                                    memory_budget_bytes=config.memory_budget_bytes, diff_gds=diff_gds_path is not None) as evidence:
            backend["gpu_work_performed"] = True
            stages["cuda_resident"] = evidence.stats
            stages["coverage_convention"] = (
                "gdstk-compatible-unsplit" if evidence.stats["swept_layers"] else
                "integer-orthogonal-filled" if evidence.stats["coverage_tasks"] else "identical-normalized-records"
            )
            timings.update({f"cuda_{key}": value for key, value in evidence.stats.items() if key.endswith("_s")})
            timings["cuda_release_s"] = evidence.stats["cleanup_s"]
            exact, policy = _materialize(evidence, config)
            if audit_cpu_oracle:
                stage = "independent-unsplit-audit"
                audit_start = perf_counter()
                stages["cpu_oracle_audit"] = audit = _audit(config, exact, policy, _materialize_inventory(evidence))
                timings["cpu_oracle_audit_s"] = perf_counter() - audit_start
                if not audit["match"]:
                    raise ValueError("independent unsplit GDSTK audit disagrees with CUDA geometry or inventory")
            stage = "evidence-artifacts"
            with _stage_diff_gds(diff_gds_path, evidence, policy):
                if exact_diff_markdown_path is not None:
                    format_start = perf_counter()
                    written = _write_packed_exact_diff_markdown(
                        policy, exact_diff_markdown_path, title="GDS comparator CUDA exact diff",
                        source_mode=_MODE, inventory=_inventory_summary(evidence), append_inventory=evidence.write_inventory,
                    )
                    _record_exact_markdown_artifacts(artifacts, written)
                    timings["markdown_format_s"] = perf_counter() - format_start
            if diff_gds_path is not None:
                artifacts["diff_gds"] = str(diff_gds_path)
            status = _neutral_compare_status(policy, polygon_inventory_delta=evidence, exact_complete=True)
            neutral = _neutral_evidence_report_fields(status, policy, polygon_inventory_delta=evidence, exact_complete=True,
                                                      unsupported_feature_count=0, vertex_sidecar_path=artifacts.get("vertex_sidecar"))
            layer_reports = build_layer_reports(exact, policy_result=policy, presence_by_layer=presence, polygon_counts_by_layer=counts)
        stages["engine_status"] = "complete"
        backend.update(gpu_requirement_met=True, gpu_diff_complete=True)
    except (MemoryError, OSError, ValueError, RuntimeError) as exc:
        if isinstance(exc, CudaExactDiffError):
            stages["cuda_resident"] = exc.stats
            backend["gpu_work_performed"] |= bool(exc.stats.get("inventory_s"))
        reason = str(exc) or type(exc).__name__
        status = CompareStatus.INCOMPLETE_EVIDENCE
        if stage == "independent-unsplit-audit" and isinstance(exc, ValueError) and stages.get("cpu_oracle_audit"):
            status = CompareStatus.INTERNAL_MISMATCH
        errors = (reason,)
        stages["failures"] = [{"stage": stage, "reason": reason}]
        exact, policy = ExactOracleResult(()), PolicyClassificationResult((), _effective_policy_json(config.allowed_regions), config.failure_policy)
        neutral = {"evidence_status": status.value, "differences_found": False}
        artifacts.clear()
        if exact_diff_markdown_path is not None:
            try:
                _write_gpu_polygon_unavailable_markdown(exact_diff_markdown_path, reason)
            except OSError:
                pass
            else:
                artifacts["exact_diff_markdown"] = str(exact_diff_markdown_path)
    if markdown_path is not None:
        md = Path(markdown_path)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(f"### GDS comparator CUDA exact diff\n\n- Status: `{status.value}`.\n", encoding="utf-8")
        artifacts["markdown"] = str(md)
    timings["total_s"] = perf_counter() - start
    report = CompareReport(
        status=status, exact_verification_complete=backend["gpu_diff_complete"], old_input=old_input, new_input=new_input,
        semantics=semantics, selection=selection, backend=backend, prefilter=prefilter.to_json(), exact_fallback=stages,
        layers=layer_reports, allowed_policy=policy.effective_policy,
        unexpected_summary={"expected_area_dbu2": format_twice_area(policy.expected_twice_area),
                            "unexpected_area_dbu2": format_twice_area(policy.unexpected_twice_area)},
        timings=timings, errors=errors, warnings=errors, artifacts=artifacts, command=command,
        failure_policy=config.failure_policy, **neutral,
    )
    return CompareRunResult(status, report, exact, policy, prefilter, (), artifacts, timings)
