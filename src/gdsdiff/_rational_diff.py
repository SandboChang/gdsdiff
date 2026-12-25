from __future__ import annotations

import json
import os
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory
from time import perf_counter

from ._temp_storage import disk_temp_directory, read_spill_at
from .api import CompareRunResult, _GpuComparisonUnavailable, _validate_native_comparison_grid
from .backends.cuda_exact import (
    CudaExactDiffError, CudaInputNeedsGdstk, RationalRenderPaths, run_cuda_file_diff,
)
from .backends.cuda_ctypes import CudaCtypesUnavailable
from .exact_diff_markdown import _default_vertex_sidecar_path
from .policy import _effective_policy_json
from .rational_evidence import (
    RationalArea, RationalComponent, RationalExactResult, RationalLayerDiff, RationalLayerPolicy, RationalPolicyResult,
)
from .report import CompareReport, LayerReport
from .semantics import Backend, CompareStatus, PathPolicy
from .tiling import CpuTilePrefilterResult

_MODE = "cuda-exact-rational"
_BAND = Struct("=qqIIIIIIQ")
_RING = Struct("=IIIiiiiiI")
_VERTEX = Struct("=iiQQQ")
_INTEGER_VERTEX = Struct("=ii")
_FRACTION_VERTEX = Struct("=IIQQQ")


def _read_at(fd, n, offset):
    data = read_spill_at(fd, n, offset)
    if len(data) != n:
        raise ValueError("incomplete rational evidence packet")
    return data


def _components(packet, room, *, materialize=True):
    metrics = packet.evidence.stats["rational"]
    # Python geometry is optional. It must not silently copy an arbitrarily
    # large native result when the command only needs streamed artifacts.
    cost = metrics["vertices"] * 448 + metrics["rings"] * 608 + (2 << 20)
    if materialize and room < cost:
        raise CudaExactDiffError("materialized rational evidence exceeds host budget; use CLI artifacts", packet.evidence.stats)
    pos = 0
    while pos < packet.rational_bytes:
        header = _BAND.unpack(_read_at(packet.rational_fd,_BAND.size,pos))
        origin_x, origin_y, layer_id, ring_count, count, holes, nfrac, sparse, back = header
        if (back > pos or layer_id >= len(packet.evidence.layers) or not ring_count or ring_count > count//3 or
                holes >= ring_count or sparse > 1 or nfrac > count or (nfrac and not sparse)):
            raise ValueError("invalid rational evidence packet")
        if count*448+ring_count*608+(2 << 20) > room:
            raise CudaExactDiffError("one rational output band exceeds the admitted presentation memory",packet.evidence.stats)
        data_at = pos + _BAND.size - back
        stride = _INTEGER_VERTEX.size if sparse else _VERTEX.size
        vertex_at = data_at+ring_count*_RING.size
        fraction_at = vertex_at+count*stride
        end = fraction_at+nfrac*_FRACTION_VERTEX.size
        if back:
            prior = _BAND.unpack(_read_at(packet.rational_fd,_BAND.size,pos-back))
            if prior[2:] != (*header[2:-1],0) or end > pos:
                raise ValueError("rational evidence reference differs from its admitted template")
        elif end > packet.rational_bytes:
            raise ValueError("truncated rational evidence payload")
        pos += _BAND.size
        rings = list(_RING.iter_unpack(_read_at(packet.rational_fd, ring_count*_RING.size, data_at)))
        vertices = _read_at(packet.rational_fd,count*stride,vertex_at)
        extra = {}
        if nfrac:
            previous = -1
            for i, reserved, rx, ry, d in _FRACTION_VERTEX.iter_unpack(_read_at(packet.rational_fd,end-fraction_at,fraction_at)):
                if not previous < i < count or reserved or not 0 < d < 1 << 61 or max(rx,ry) >= d or not (rx or ry):
                    raise ValueError("invalid fractional coordinates in a sparse rational packet")
                extra[i] = rx, ry, d
                previous = i
        if not back:
            pos = end
        children = defaultdict(list)
        for i, ring in enumerate(rings):
            if ring[3] < 0:
                children[ring[-1]].append(i)

        def unpack(ring):
            first, n = ring[:2]
            result = []
            for k in range(first, first+n):
                if sparse:
                    x, y = _INTEGER_VERTEX.unpack_from(vertices,k*stride)
                    rx, ry, d = extra.get(k,(0,0,1))
                else:
                    x, y, rx, ry, d = _VERTEX.unpack_from(vertices,k*stride)
                result.append((origin_x+x+(Fraction(rx, d) if rx else 0), origin_y+y+(Fraction(ry, d) if ry else 0)))
            return tuple(result)

        for i, ring in enumerate(rings):
            _, _, tag, sign, x0, y0, x1, y1, _ = ring
            if sign < 0:
                continue
            yield RationalComponent(packet.evidence.layers[layer_id], bool(tag&1), bool(tag&4),
                                    (unpack(ring), *(unpack(rings[j]) for j in children[i])),
                                    (origin_x+x0, origin_y+y0, origin_x+x1, origin_y+y1))


def _results(components, layers):
    grouped = defaultdict(list)
    for component in components:
        grouped[component.layer].append(component)
    first, second = [], []
    for layer in layers:
        rows = grouped[layer]
        first.append(RationalLayerDiff(layer, tuple(p for p in rows if not p.addition), tuple(p for p in rows if p.addition)))
        second.append(RationalLayerPolicy(layer, tuple(p for p in rows if p.allowed), tuple(p for p in rows if not p.allowed)))
    return RationalExactResult(tuple(first)), RationalPolicyResult(tuple(second))


def _summary(path, packet, room):
    if path.stat().st_size * 24 > room:
        raise CudaExactDiffError("rational area summary exceeds host budget", packet.evidence.stats)
    rows = json.loads(path.read_text(encoding="ascii"))
    if not isinstance(rows, list) or len(rows) != len(packet.evidence.layers):
        raise ValueError("missing exact rational area evidence")
    result = []
    for row in rows:
        counts = row["counts"]
        if len(counts) != 4 or any(type(n) is not int or n < 0 for n in counts) or len(row["areas"]) != 4:
            raise ValueError("invalid exact rational area evidence")
        result.append((counts, tuple(map(RationalArea.from_json, row["areas"]))))
    stats = packet.evidence.stats["rational"]
    if sum(sum(counts) for counts, _ in result) != stats["rings"] - stats["holes"]:
        raise ValueError("rational component counts disagree with the device packets")
    return result


def _preview(components, temporary, config, *, budget=None):
    import gdstk

    from .gds_metadata import read_gds_metadata
    from .grid import resolve_comparison_grid

    source = read_gds_metadata(config.old_path)
    other = read_gds_metadata(config.new_path)
    grid = resolve_comparison_grid(source,other,dbu=config.dbu,precision=config.precision).grid.meters_per_dbu
    scale = float(grid/source.unit_m)
    top = gdstk.Cell("GDS_GPU_COMPARE_DIFF")
    writer = gdstk.GdsWriter(temporary,unit=float(source.unit_m),precision=float(grid))
    pending = {}
    names = defaultdict(int)
    room = budget or config.memory_budget_bytes or (1 << 30)
    cap = min(16 << 20,room//16)
    collapsed = 0

    def snap(q):
        num, den = q.as_integer_ratio()
        value = (2*abs(num)+den)//(2*den)
        value *= -1 if num < 0 else 1
        if not -(1 << 31) <= value < (1 << 31):
            raise ValueError("rational preview exceeds GDSII integer coordinate range")
        return value

    def flush(kind):
        cell, _ = pending.pop(kind)
        writer.write(cell)
        top.add(gdstk.Reference(cell.name))

    try:
        for component in components:
            kept = []
            for ring in component.rings:
                row = []
                for p in ring:
                    rounded = snap(p[0]), snap(p[1])
                    if not row or rounded != row[-1]:
                        row.append(rounded)
                if row and row[-1] == row[0]:
                    row.pop()
                signed = sum(x*v-u*y for (x, y), (u, v) in zip(row, row[1:]+row[:1]))
                if len(row) < 3 or not signed:
                    collapsed += 1
                    if ring is component.rings[0]:
                        break
                    continue
                kept.append(row)
            if not kept:
                continue
            outer, *holes = kept
            path = [outer[0]]
            for hole in holes:
                path.extend((*hole, hole[0], outer[0]))
            path.extend(outer[1:])
            kind = f"{'EXPECTED' if component.allowed else 'UNEXPECTED'}_{'ADDITION' if component.addition else 'REMOVAL'}"
            size = len(path)*256+512
            if size > room//4:
                raise ValueError("one projected rational component exceeds the GDS preview workspace")
            if kind in pending and pending[kind][1]+size > cap:
                flush(kind)
            if kind not in pending:
                if (sum(names.values())+1)*256 > room//8:
                    raise ValueError("projected GDS cell table exceeds the admitted preview workspace")
                i = names[kind]
                names[kind] += 1
                pending[kind] = gdstk.Cell(kind if not i else f"{kind}_{i}"), 0
            cell, used = pending[kind]
            cell.add(gdstk.Polygon([(x*scale, y*scale) for x, y in path],
                                   layer=component.layer.layer, datatype=component.layer.datatype))
            pending[kind] = cell, used+size
            if size > cap:
                flush(kind)
        for kind in tuple(pending):
            flush(kind)
        writer.write(top)
    finally:
        writer.close()
    return {"authoritative": False, "rounding": "nearest-ties-away-from-zero", "collapsed_rings": collapsed}


@dataclass
class _Artifacts:
    paths: dict[str, str] = field(default_factory=dict)
    sidecar: str | None = None
    preview: dict | None = None


def _workspace(exact, resources):
    if exact is not None:
        exact.parent.mkdir(parents=True,exist_ok=True)
    directory = exact.parent if exact else disk_temp_directory()
    temp = Path(resources.enter_context(TemporaryDirectory(prefix=".gdsdiff-rational-",dir=directory)))
    if exact is None:
        return temp / "areas.json", None
    render = RationalRenderPaths(temp / "vertices.jsonl", temp / "review.md", temp / "areas.json")
    render.markdown.write_text("# GDS Exact Diff\n\nCoverage convention: `exact-rational`.\n\n"
                               "Full rational coverage and source records: `" + _default_vertex_sidecar_path(exact).name + "`.\n",
                               encoding="utf-8")
    return render.summary, render


def _render(packet, *, exact, markdown, diff_gds, config, report_only, audit, timings, facts, render, vertex_stream):
    evidence = packet.evidence
    host = evidence.stats["host_memory"]
    room = host["limit_bytes"]-host["live_bytes"]
    if room <= 1 << 20:
        raise CudaExactDiffError("no room to render rational evidence", evidence.stats)
    if audit:
        from ._rational_audit import SMALL_AUDIT_SOURCE_VERTICES

        if sum(packet.vertex_counts) > SMALL_AUDIT_SOURCE_VERTICES:
            raise CudaExactDiffError("independent rational CLI audit exceeds the small-scene segment limit",evidence.stats)
    make_data = not report_only or audit
    components = tuple(_components(packet, room//2)) if make_data else ()
    products = _Artifacts()
    with ExitStack() as staging:
        def temporary(parent):
            return Path(staging.enter_context(TemporaryDirectory(prefix=".gdsdiff-rational-",dir=parent)))

        publish = []
        md, side = (render.markdown,render.sidecar) if render else (None,vertex_stream)
        started = perf_counter()
        peak = packet.render_rational(facts,side,md,room//2 if make_data else room)
        timings["rational_coverage_render_s"] = perf_counter()-started
        host["rational_render_peak_bytes"] = peak
        for key in ("peak_live_bytes", "planned_peak_bytes"):
            host[key] = max(host[key], host["live_bytes"]+peak)
        areas = _summary(facts,packet,room//2)
        if audit:
            started = perf_counter()
            _audit(config,packet,components)
            timings["rational_cpu_audit_s"] = perf_counter()-started
        if side is not None:
            started = perf_counter()
            if md is not None:
                with md.open("a", encoding="utf-8") as out:
                    out.write("\n## Source Polygon Inventory\n\n")
                    out.write(f"Changed records: {evidence.changed_count}.\n")
            if evidence.changed_count:
                concurrency = 2 if host["limit_bytes"] <= 512 << 20 else 8
                workers = min(concurrency, max(1, (room- (4<<20))//(24<<20)))
                # Unlike the coverage writer, the packed inventory writer
                # requires a Markdown sink even for a JSON-only pipe.
                evidence.write_inventory(md or Path(os.devnull),side,4,concurrency=workers,direct_ids=True,
                                         rational_snapshots=packet.rational_snapshots)
            if exact is not None:
                side_path = _default_vertex_sidecar_path(exact)
                publish.extend(((side,side_path),(md,exact)))
                products.sidecar = str(side_path)
                products.paths["exact_diff_markdown"] = str(exact)
            timings["rational_inventory_render_s"] = perf_counter()-started
        if diff_gds is not None:
            output = Path(diff_gds)
            output.parent.mkdir(parents=True, exist_ok=True)
            preview = temporary(output.parent) / "preview.gds"
            shapes = components if make_data else _components(packet,room//2,materialize=False)
            products.preview = _preview(shapes,preview,config,budget=room//2)
            publish.append((preview,output))
            products.paths["diff_gds"] = str(output)
        if markdown is not None:
            output = Path(markdown)
            output.parent.mkdir(parents=True, exist_ok=True)
            overview = temporary(output.parent) / "comparison.md"
            overview.write_text(f"# GDS Comparison\n\nCoverage convention: `exact-rational`.\n\n"
                                f"Coverage components: {sum(sum(counts) for counts, _ in areas)}.\n\n"
                                f"Changed source records: {evidence.changed_count}.\n", encoding="utf-8")
            publish.append((overview,output))
            products.paths["markdown"] = str(output)
        started = perf_counter()
        for staged,target in publish:
            staged.replace(target)
        timings["rational_artifact_publish_s"] = perf_counter()-started
    return areas, components, products


def _audit(config, packet, components):
    from ._rational_cpu import verify_small_file_evidence
    from ._recovery_worker import run_cpu_recovery

    return run_cpu_recovery(verify_small_file_evidence,config,packet.old_top,packet.new_top,components,
                            packet.vertex_counts,limit=config.memory_budget_bytes)


def _reports(packet, rows):
    reports, expected, outside = [], [], []
    for layer, (_, areas) in zip(packet.evidence.layers,rows,strict=True):
        a, b = packet.counts[layer]
        before, after = RationalArea.sum((areas[0],areas[2])), RationalArea.sum((areas[1],areas[3]))
        within, without = RationalArea.sum(areas[2:]), RationalArea.sum(areas[:2])
        expected.append(within)
        outside.append(without)
        reports.append(LayerReport(layer,bool(a),bool(b),RationalArea.sum((before,after)), before,after,within,without,
                                   polygon_count_old=a,polygon_count_new=b,exact_status="complete"))
    return tuple(reports), {"expected_area_dbu2": RationalArea.sum(expected).to_json(),
                            "unexpected_area_dbu2": RationalArea.sum(outside).to_json()}


@contextmanager
def _cuda_input(config):
    if config.layers != "all" and any(max(layer.layer,layer.datatype) > 65535 for layer in config.layers):
        raise ValueError("GDSII layer and datatype selections must be in 0..65535")
    with ExitStack() as stack:
        if config.path_policy == PathPolicy.GDSTK:
            try:
                _validate_native_comparison_grid(config)
                packet = stack.enter_context(run_cuda_file_diff(config,rational=True))
            except (_GpuComparisonUnavailable, CudaInputNeedsGdstk):
                pass
            else:
                yield packet
                return
        from ._rational_compat_input import run_rational_compatible_diff

        yield stack.enter_context(run_rational_compatible_diff(config))


def compare_rational(config, *, exact_diff_markdown_path, markdown_path, diff_gds_path, audit_cpu_oracle,
                     report_only, command, start, vertex_stream=None):
    if config.backend == Backend.CPU:
        from ._rational_cpu import compare_rational_cpu

        return compare_rational_cpu(config, exact_diff_markdown_path=exact_diff_markdown_path, markdown_path=markdown_path,
                                    diff_gds_path=diff_gds_path, report_only=report_only, command=command,start=start)
    backend = {"requested": config.backend.value, "name": "cuda", "exact_mode": True, "gpu_work_performed": False,
               "gpu_requirement_met": False, "gpu_diff_complete": False, "cpu_neutral_fallback": False,
               "audit_cpu_oracle": audit_cpu_oracle}
    stages = {"mode": _MODE, "engine": _MODE, "coverage_convention": "exact-rational", "failures": []}
    selection = {"old_top": config.old_top or config.top, "new_top": config.new_top or config.top,
                 "layers": config.to_json_dict()["layers"]}
    old, new = {"path": str(config.old_path)}, {"path": str(config.new_path)}
    products = _Artifacts()
    complete = False
    errors = ()
    exact, policy = _results((), ())
    layer_reports, unexpected = (), {}
    coverage = inventory = None
    stats, timings = {}, {}
    stage = "rational-artifacts"
    try:
        with ExitStack() as resources:
            exact_path = Path(exact_diff_markdown_path) if exact_diff_markdown_path else None
            facts, render = _workspace(exact_path, resources)
            stage = "cuda-rational-diff"
            pair_start = perf_counter()
            packet = resources.enter_context(_cuda_input(config))
            timings["cuda_complete_evidence_s"] = perf_counter()-pair_start
            timings["native_parse_s"] = packet.ingest_s
            stats = packet.evidence.stats
            stage = "rational-artifacts"
            fmt = perf_counter()
            rows, components, products = _render(packet,exact=exact_path,markdown=markdown_path,
                diff_gds=diff_gds_path,config=config,report_only=report_only,audit=audit_cpu_oracle,timings=timings,
                facts=facts,render=render,vertex_stream=vertex_stream)
            timings["markdown_format_s"] = perf_counter()-fmt
            exact, policy = _results(components,packet.evidence.layers)
            layer_reports, unexpected = _reports(packet,rows)
            coverage = sum(sum(counts) for counts, _ in rows)
            inventory = packet.evidence.changed_count
            selection.update(old_top=packet.old_top,new_top=packet.new_top)
            compat = stats.get("compatibility_input")
            for direction, data, top in ((0,old,packet.old_top),(1,new,packet.new_top)):
                data.update(selected_top=top, input_mode="gdstk-normalized" if compat else "native-hierarchy-stream",
                            native_polygon_parse_complete=not compat,
                            layers=[l.to_json() for l, pair in packet.counts.items() if pair[direction]],
                            polygon_count=sum(pair[direction] for pair in packet.counts.values()),
                            vertex_count=packet.vertex_counts[direction])
                if compat:
                    data["max_snap_error_dbu"] = compat["max_snap_error_dbu"][direction]
            timings["cuda_inventory_s"] = stats["inventory_s"]
            timings.update({f"cuda_rational_{k}": v for k, v in stats["rational"].items() if k.endswith("_s")})
            status = CompareStatus.DIFFERENCES_FOUND if coverage or inventory else CompareStatus.IDENTICAL
            backend.update(gpu_work_performed=True,gpu_requirement_met=True,gpu_diff_complete=True)
            if audit_cpu_oracle:
                stages["independent_cpu_audit"] = "passed"
            complete = True
    except (CudaCtypesUnavailable, _GpuComparisonUnavailable, OSError, ValueError, RuntimeError, MemoryError) as exc:
        stats = getattr(exc,"stats",stats)
        if not config.require_gpu_diff and stage == "cuda-rational-diff":
            from ._rational_cpu import compare_rational_cpu

            cpu = compare_rational_cpu(config,exact_diff_markdown_path=exact_diff_markdown_path,markdown_path=markdown_path,
                                       diff_gds_path=diff_gds_path,report_only=report_only,command=command,start=start)
            report = cpu.report
            failed = {"stage":stage,"reason":str(exc)}
            status = CompareStatus.INCOMPLETE_EVIDENCE if config.require_gpu else cpu.status
            report = replace(report, status=status, backend=report.backend | {"cpu_neutral_fallback":True},
                             exact_fallback=report.exact_fallback | {"failures":[failed],"cpu_evidence_status":cpu.status.value},
                             warnings=(*report.warnings,f"CUDA rational comparison could not complete: {exc}"))
            return replace(cpu,status=status,report=report)
        status = (CompareStatus.UNSUPPORTED_INPUT if isinstance(exc,CudaInputNeedsGdstk) else CompareStatus.INCOMPLETE_EVIDENCE)
        errors = (str(exc),)
        stages["failures"].append({"stage": stage,"reason": str(exc)})
    stages["engine_status"] = "complete" if complete else "failed"
    stages["cuda_resident"] = stats
    if products.preview is not None:
        stages["diff_gds_preview"] = products.preview
    timings["total_s"] = perf_counter()-start
    report = CompareReport(status=status, exact_verification_complete=complete, old_input=old, new_input=new,
                           semantics=config.to_json_dict(), selection=selection, backend=backend, prefilter={},
                           exact_fallback=stages, layers=layer_reports,
                           allowed_policy=_effective_policy_json(config.allowed_regions), unexpected_summary=unexpected,
                           timings=timings, memory={key: stats[key] for key in ("host_memory","device_memory") if key in stats},
                           errors=errors, artifacts=products.paths, coverage_changed=bool(coverage),
                           inventory_changed=bool(inventory) if complete else None,
                           coverage_equal_but_inventory_changed=bool(inventory and not coverage) if complete else None,
                           coverage_component_count=coverage, inventory_delta_count=inventory, vertex_sidecar_path=products.sidecar,
                           failure_policy=config.failure_policy, command=command)
    return CompareRunResult(status,report,exact,policy,CpuTilePrefilterResult(()),(),products.paths,timings)
