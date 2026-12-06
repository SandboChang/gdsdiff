from __future__ import annotations

import sys
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ._filled_coverage_audit import same_filled_coverage
from ._cpu_reference import _run_file_cpu_reference
from ._recovery_worker import run_cpu_recovery
from .api import (
    CompareRunResult, _GpuComparisonUnavailable, _neutral_compare_status,
    _neutral_evidence_report_fields, _record_exact_markdown_artifacts, _validate_native_comparison_grid,
    _write_gpu_polygon_unavailable_markdown,
)
from .backends.cuda_exact import CudaExactDiffError, CudaInputNeedsGdstk, ResidentEvidence, run_cuda_file_diff
from .config import CompareConfig
from .diff_gds import _write_packed_diff_gds
from .exact_diff_markdown import (
    PolygonInventoryDelta, PolygonInventoryRecord, _PackedInventorySummary, _canonical_inventory_points,
    _write_packed_exact_diff_markdown,
)
from .exact_oracle import (
    ExactOracleResult, LayerExactDiff, _fragment_sort_key, _require_qualified_gdstk, _run_unsplit_checked_oracle,
    format_twice_area,
)
from .policy import (
    LayerPolicyResult, PolicyClassificationResult, _component_from_fragment,
    _effective_policy_json, classify_exact_differences,
)
from .report import CompareReport, build_layer_reports
from .semantics import CompareStatus, DifferenceDirection, PathPolicy
from .tiling import CpuTilePrefilterResult


_MODE = "cuda-exact-resident"
_DIRECTIONS = (DifferenceDirection.REMOVAL, DifferenceDirection.ADDITION)


@contextmanager
def _resident_inputs(config: CompareConfig, *, diff_gds: bool):
    with ExitStack() as stack:
        bounded = None
        native_eligible = config.path_policy == PathPolicy.GDSTK and (
            config.layers == "all" or all(max(layer.layer, layer.datatype) <= 65535 for layer in config.layers)
        )
        if native_eligible:
            try:
                _validate_native_comparison_grid(config)
                bounded = stack.enter_context(run_cuda_file_diff(config, diff_gds=diff_gds))
            except (CudaInputNeedsGdstk, _GpuComparisonUnavailable):
                pass
        if bounded is not None:
            counts = bounded.counts

            def summary(index, path, name):
                selected = [layer.to_json() for layer, pair in counts.items() if pair[index]]
                return {"path": str(path), "selected_top": name, "input_mode": "native-hierarchy-stream",
                        "native_polygon_parse_complete": True, "layers": selected,
                        "polygon_count": sum(pair[index] for pair in counts.values()),
                        "vertex_count": bounded.vertex_counts[index]}

            yield (bounded.evidence, summary(0, config.old_path, bounded.old_top),
                   summary(1, config.new_path, bounded.new_top), counts, bounded.ingest_s)
            return

        from ._cuda_compat_input import run_cuda_compat_diff

        compatible, metadata, raw, errors = stack.enter_context(run_cuda_compat_diff(config, diff_gds=diff_gds))
        counts = compatible.counts
        inputs = []
        for i, name in enumerate((compatible.old_top, compatible.new_top)):
            inputs.append(metadata[i].to_json() | {
                "selected_top": name, "input_mode": "gdstk-cell-local",
                "layers": [layer.to_json() for layer, pair in counts.items() if pair[i]],
                "raw_polygon_count": raw[i], "polygon_count": sum(pair[i] for pair in counts.values()),
                "vertex_count": compatible.vertex_counts[i], "max_snap_error_dbu": str(errors[i]),
            })
        yield compatible.evidence, *inputs, counts, compatible.ingest_s


def _admit_python_evidence(evidence: ResidentEvidence, stats: dict, want_gds: bool, packed: bool) -> None:
    host = stats["host_memory"]
    packets = (evidence.result.coverage, evidence.result.policy, evidence.result.gds, evidence.result.inventory)
    # Tuple vertices are substantially larger than packed int64 pairs. Reserve
    # for both Python results and the working row used by the serializers.
    counts = [item.counts for item in packets[:3 if want_gds else 2]]
    requested = sum(int(c.rows) * 1024 for c in counts)
    if packed:
        largest = max((packet.rows[i].vertex_count for packet in packets for i in range(packet.counts.rows)), default=0)
        inventory = evidence.result.inventory.counts
        requested += 480 * largest + 192 * int(inventory.rows)
        if inventory.rows:
            requested += 8 * 128 * min(inventory.vertices, max(16384, largest))
    else:
        requested += sum(int(c.vertices) * 160 for c in counts) + 160 * int(evidence.result.inventory.counts.vertices)
    planned = host["live_bytes"] + requested
    host["planned_python_evidence_bytes"] = requested
    host["planned_peak_bytes"] = max(host["planned_peak_bytes"], planned)
    if host["limit_bytes"] and planned > host["limit_bytes"]:
        host.update(rejected_bytes=requested, rejected_stage="python-evidence")
        raise CudaExactDiffError("Python evidence exceeds host memory budget", stats)


def _materialize(evidence: ResidentEvidence, config: CompareConfig, *, packed: bool = False) -> tuple[ExactOracleResult, PolicyClassificationResult]:
    coverage = defaultdict(lambda: ([], []))
    classified = defaultdict(lambda: ([], []))
    for layer, direction, fragment in evidence.geometry(evidence.result.coverage, packed=packed):
        coverage[layer][direction].append(fragment)
    for layer, kind, fragment in evidence.geometry(evidence.result.policy, packed=packed):
        expected = kind >= 4
        classified[layer][expected].append(
            _component_from_fragment(layer, _DIRECTIONS[kind % 2], "expected" if expected else "unexpected", fragment)
        )
    layer_diffs = []
    policy_layers = []
    for layer in evidence.layers:
        left, right = map(tuple, coverage[layer])
        xor = left + right if packed else tuple(sorted(left + right, key=_fragment_sort_key))
        layer_diffs.append(LayerExactDiff(layer, left, right, xor))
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


@contextmanager
def _stage_diff_gds(path: str | Path | None, evidence: ResidentEvidence):
    if path is None:
        yield
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_dir():
        raise IsADirectoryError(target)
    with TemporaryDirectory(prefix=".gdsdiff-gds-", dir=target.parent) as dirpath:
        temporary = Path(dirpath) / "diff.gds"
        _write_packed_diff_gds(lambda: evidence.geometry(evidence.result.gds, packed=True), temporary)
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
                not same_filled_coverage((f.points for f in actual), (f.points for f in reference))):
            same_fill = False
    return same_fill, exact_vertices


def _inventory_keys(inventory):
    return Counter((row.layer, row.datatype, row.direction, _key(row)) for row in (*inventory.removed, *inventory.added))


def _audit(config, exact, policy, inventory):
    import gdstk

    _require_qualified_gdstk()
    reference = _run_file_cpu_reference(config, full_oracle=_run_unsplit_checked_oracle)
    reference_policy = classify_exact_differences(reference.exact_result, config.allowed_regions, failure_policy=config.failure_policy)
    coverage_match, coverage_vertices_match = _coverage_parity(_coverage_rows(exact), _coverage_rows(reference.exact_result))
    policy_match, policy_vertices_match = _coverage_parity(_policy_rows(policy), _policy_rows(reference_policy))
    inventory_match = _inventory_keys(inventory) == _inventory_keys(reference.inventory)
    method = "unsplit-checked"
    if reference.scope["partition_exact_layers"]:
        method = "partition-checked"
    elif reference.scope["winding_certified_layers"]:
        method = "winding-certified"
    return {
        "engine": f"gdstk-{gdstk.__version__}-{method}",
        "reference_scope": reference.scope,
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
    report_only: bool = False,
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
    audit_memory: dict[str, int] = {}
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
        with _resident_inputs(config, diff_gds=diff_gds_path is not None) as inputs:
            evidence, old_input, new_input, counts, ingest = inputs
            timings["native_parse_s"] = ingest
            selection.update(old_top=old_input["selected_top"], new_top=new_input["selected_top"])
            presence = {layer: (old > 0, new > 0) for layer, (old, new) in counts.items()}
            stage = "cuda-resident-diff"
            backend["gpu_work_performed"] = True
            stages["cuda_resident"] = evidence.stats
            stats = stages["cuda_resident"]
            stages["coverage_convention"] = (
                "mixed-checked-cuda" if stats["swept_layers"] and (stats["diagonal_groups"] or stats["orthogonal_groups"]) else
                "gdstk-compatible-unsplit" if stats["swept_layers"] else
                "checked-closed-context" if stats["diagonal_groups"] else
                "integer-orthogonal-filled" if stats["coverage_tasks"] else "identical-normalized-records"
            )
            timings.update({f"cuda_{key}": value for key, value in stats.items() if key.endswith("_s")})
            timings["cuda_release_s"] = stats["cleanup_s"]
            stage = "evidence-budget"
            packed = report_only and not audit_cpu_oracle
            _admit_python_evidence(evidence, stats, diff_gds_path is not None, packed)
            exact, policy = _materialize(evidence, config, packed=packed)
            if audit_cpu_oracle:
                stage = "independent-unsplit-audit"
                audit_start = perf_counter()
                try:
                    stages["cpu_oracle_audit"] = audit = run_cpu_recovery(
                        _audit, config, exact, policy, _materialize_inventory(evidence),
                        worker_memory=audit_memory,
                    )
                finally:
                    timings["cpu_oracle_audit_s"] = perf_counter() - audit_start
                if not audit["match"]:
                    raise ValueError("independent unsplit GDSTK audit disagrees with CUDA geometry or inventory")
            status = _neutral_compare_status(policy, polygon_inventory_delta=evidence, exact_complete=True)
            layer_reports = build_layer_reports(exact, policy_result=policy, presence_by_layer=presence, polygon_counts_by_layer=counts)
            stage = "evidence-artifacts"
            with _stage_diff_gds(diff_gds_path, evidence):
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
            neutral = _neutral_evidence_report_fields(status, policy, polygon_inventory_delta=evidence, exact_complete=True,
                                                      unsupported_feature_count=0, vertex_sidecar_path=artifacts.get("vertex_sidecar"))
        stages["engine_status"] = "complete"
        backend.update(gpu_requirement_met=True, gpu_diff_complete=True)
    except (MemoryError, OSError, ValueError, RuntimeError, OverflowError) as exc:
        if isinstance(exc, CudaExactDiffError):
            stages["cuda_resident"] = exc.stats
            backend["gpu_work_performed"] |= bool(exc.stats.get("proof_batches") or exc.stats.get("input_bytes"))
            if stage == "normalized-input" and exc.stats.get("device_memory", {}).get("allocated_total_bytes"):
                stage = "cuda-resident-diff"
        reason = str(exc) or type(exc).__name__
        status = CompareStatus.INCOMPLETE_EVIDENCE
        if stage == "independent-unsplit-audit" and isinstance(exc, ValueError) and stages.get("cpu_oracle_audit"):
            status = CompareStatus.INTERNAL_MISMATCH
        errors = (reason,)
        stages["failures"] = [{"stage": stage, "reason": reason}]
        exact, policy = ExactOracleResult(()), PolicyClassificationResult((), _effective_policy_json(config.allowed_regions), config.failure_policy)
        layer_reports = ()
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
    memory = {}
    try:
        from resource import RUSAGE_SELF, getrusage
    except ImportError:
        pass
    else:
        rss = getrusage(RUSAGE_SELF).ru_maxrss
        memory = {"host_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
                  "host_peak_rss_scope": "process-through-report", "includes_cpu_audit": False}
    if audit_memory:
        memory["cpu_audit_worker"] = audit_memory
    report = CompareReport(
        status=status, exact_verification_complete=backend["gpu_diff_complete"], old_input=old_input, new_input=new_input,
        semantics=semantics, selection=selection, backend=backend, prefilter=prefilter.to_json(), exact_fallback=stages,
        layers=layer_reports, allowed_policy=policy.effective_policy,
        unexpected_summary={"expected_area_dbu2": format_twice_area(policy.expected_twice_area),
                            "unexpected_area_dbu2": format_twice_area(policy.unexpected_twice_area)},
        timings=timings, memory=memory, errors=errors, warnings=errors, artifacts=artifacts, command=command,
        failure_policy=config.failure_policy, **neutral,
    )
    if report_only:
        exact, policy = ExactOracleResult(()), replace(policy, layers=())
    return CompareRunResult(status, report, exact, policy, prefilter, (), artifacts, timings)
