"""Compiler-free, resource-limited exact coverage and independent small audit."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from fractions import Fraction
from functools import cmp_to_key
from itertools import pairwise
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ._rational_audit import SMALL_AUDIT_SOURCE_VERTICES, certify_small_partition
from ._recovery_worker import RecoveryResourceError, in_recovery_worker, run_cpu_recovery
from ._cpu_reference import _run_file_cpu_reference, _same_ordered_records
from .exact_diff_markdown import (
    _default_vertex_sidecar_path, _polygon_inventory_delta_from_records, _polygon_inventory_records, _write_sidecar_row,
)
from .geometry import polygon_bbox
from .rational_evidence import RationalArea, RationalComponent
from .semantics import DifferenceDirection


def _rectangles(config, layer, frame):
    for rule in config.allowed_regions:
        if layer not in rule.layers:
            continue
        x, y, u, v = frame
        if not rule.whole_layer:
            a, b, c, d = rule.bbox
            h = rule.halo_dbu
            x, y, u, v = max(x, a-h), max(y, b-h), min(u, c+h), min(v, d+h)
        if x < u and y < v:
            mask = {DifferenceDirection.REMOVAL: 4, DifferenceDirection.ADDITION: 8}.get(rule.direction, 12)
            yield mask, ((x, y), (u, y), (u, v), (x, v))


def _points(buffer):
    for i in range(buffer.polygon_count):
        yield tuple((int(x), int(y)) for x, y in buffer.polygon_vertices(i))


def _bounds(points):
    return floor(min(p[0] for p in points)), floor(min(p[1] for p in points)), \
        ceil(max(p[0] for p in points)), ceil(max(p[1] for p in points))


def _overlap(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _vec(a, b):
    return b[0]-a[0], b[1]-a[1]


def _cross(a, b):
    return a[0]*b[1]-a[1]*b[0]


def _at(a, vector, t):
    return a[0]+vector[0]*t, a[1]+vector[1]*t


class _Work:
    def __init__(self, remaining):
        self.remaining = remaining

    def charge(self, count):
        self.remaining -= count
        if self.remaining < 0:
            raise RecoveryResourceError("connected rational CPU region exceeds the admitted comparison work")


class _BoxIndex:
    """Median-split index with linear storage and bounded candidate visits."""

    def __init__(self, boxes):
        self.boxes = boxes
        self.nodes = []
        self.order = list(range(len(boxes)))
        if boxes:
            self._build(0,len(boxes))

    def _build(self, first, stop):
        iterator = iter(range(first,stop))
        x,y,u,v = self.boxes[self.order[next(iterator)]]
        for pos in iterator:
            a,b,c,d = self.boxes[self.order[pos]]
            x,y,u,v = min(x,a),min(y,b),max(u,c),max(v,d)
        node = len(self.nodes)
        self.nodes.append(((x,y,u,v),first,stop,0))
        if stop-first > 8:
            axis = int(v-y > u-x)
            self.order[first:stop] = sorted(self.order[first:stop],key=lambda i: self.boxes[i][axis]+self.boxes[i][axis+2])
            mid = (first+stop)//2
            self._build(first,mid)
            right = len(self.nodes)
            self._build(mid,stop)
            self.nodes[node] = ((x,y,u,v),first,stop,right)

    def overlaps(self, bounds, work):
        pending = [0] if self.nodes else []
        while pending:
            node = pending.pop()
            box,first,stop,right = self.nodes[node]
            work.charge(1)
            if not _overlap(bounds,box):
                continue
            if right:
                pending.extend((right,node+1))
            else:
                work.charge(stop-first)
                for pos in range(first,stop):
                    item = self.order[pos]
                    if _overlap(bounds,self.boxes[item]):
                        yield item


def _certified_masks(config, layer, scene):
    if not scene:
        return ()
    bounds = [polygon_bbox(path) for _, path in scene]
    frame = (min(b[0] for b in bounds), min(b[1] for b in bounds), max(b[2] for b in bounds), max(b[3] for b in bounds))
    return tuple(_rectangles(config, layer, frame))


def verify_small_file_evidence(config, old_top, new_top, components, counts):
    if sum(counts) > SMALL_AUDIT_SOURCE_VERTICES:
        raise RecoveryResourceError("independent rational CLI audit exceeds the small-scene segment limit")
    del old_top, new_top  # Selection is independently resolved from the original files.
    grouped = defaultdict(list)
    for row in components:
        tag = (4 if row.allowed else 2) + row.addition
        grouped[row.layer].extend((tag, ring) for ring in row.rings)

    def verify(layer, a, b):
        source = tuple((1, p) for p in _points(a)) + tuple((2, p) for p in _points(b))
        certify_small_partition(source + _certified_masks(config, layer, source), grouped.pop(layer, ()))

    _run_file_cpu_reference(config, include_inventory=False, _layer_visitor=verify)
    if grouped:
        raise ValueError("unexpected layer in rational coverage evidence")


def _winding(path, point, step):
    value = 0
    for a, b in pairwise(path+path[:1]):
        sy, ey = a[1]-point[1], b[1]-point[1]
        above_a = sy > 0 or (not sy and step[1] < 0)
        above_b = ey > 0 or (not ey and step[1] < 0)
        if above_a != above_b:
            line = _vec(a,b)
            signed = _cross(line,_vec(a,point)) or _cross(line,step)
            value += int(not above_a and signed > 0)-int(above_a and signed < 0)
    return value


def _label(mask):
    return {1: 4 if mask&4 else 2, 2: 5 if mask&8 else 3}.get(mask&3,0)


def _angle(a, b):
    def half(v):
        return v[1] < 0 or (v[1] == 0 and v[0] < 0)

    if half(a) != half(b):
        return 1 if half(a) else -1
    d = _cross(a,b)
    return (d < 0)-(d > 0)


def _collect_rings(arcs):
    tails = defaultdict(list)
    for tag, a, b in arcs:
        tails[tag,a].append(b)
    for (_, a), outgoing in tails.items():
        outgoing.sort(key=cmp_to_key(lambda l,r: _angle(_vec(a,l), _vec(a,r))))
    for seed in sorted(arcs):
        if seed not in arcs:
            continue
        tag = seed[0]
        ring = []
        link = seed
        while link in arcs:
            arcs.remove(link)
            _, a, b = link
            ring.append(a)
            candidates = tails.get((tag,b), ())
            if not candidates:
                raise ValueError("unclosed rational CPU boundary")
            reverse = _vec(b,a)
            first, stop = 0, len(candidates)
            while first < stop:
                mid = (first+stop)//2
                if _angle(_vec(b,candidates[mid]),reverse) < 0:
                    first = mid+1
                else:
                    stop = mid
            link = tag,b,candidates[first-1]
        if link != seed:
            raise ValueError("non-permutation rational CPU boundary")
        reduced = tuple(b for i,b in enumerate(ring) if _cross(_vec(ring[i-1],b),_vec(b,ring[(i+1)%len(ring)])))
        if len(reduced) < 3:
            raise ValueError("empty rational CPU boundary")
        j = reduced.index(min(reduced))
        reduced = reduced[j:]+reduced[:j]
        ccw = _cross(_vec(reduced[-1],reduced[0]),_vec(reduced[0],reduced[1])) > 0
        yield tag, ccw, reduced


def _sample(path, ccw):
    a, b = path[:2]
    dx, dy = _vec(a,b)
    return _at(a,(dx,dy),Fraction(1,2)), (-dy,dx) if ccw else (dy,-dx)


def _assemble(scene, layer, max_work, max_arcs):
    bounds = [polygon_bbox(path) for _,path in scene]
    edges = [(a,b,_vec(a,b),_bounds((a,b))) for _,path in scene for a,b in pairwise(path+path[:1]) if a != b]
    edge_index = _BoxIndex([row[-1] for row in edges])
    shape_index = _BoxIndex(bounds)
    arcs = set()
    work = _Work(max_work)
    for n,(a,b,line,box) in enumerate(edges):
        cuts = {Fraction(0),Fraction(1)}
        for i in edge_index.overlaps(box,work):
            if i == n:
                continue
            c,d,other,_ = edges[i]
            delta = _vec(a,c)
            determinant = _cross(line,other)
            if determinant:
                t, u = Fraction(_cross(delta,other),determinant), Fraction(_cross(delta,line),determinant)
                if 0 < t < 1 and 0 <= u <= 1:
                    cuts.add(t)
            elif not _cross(delta,line):
                k = 0 if line[0] else 1
                cuts.update(t for p in (c,d) if 0 < (t := Fraction(p[k]-a[k],line[k])) < 1)
            if len(cuts) > max_arcs:
                raise RecoveryResourceError("rational CPU edge contacts exceed the admitted evidence memory")
        for cut,next_cut in pairwise(sorted(cuts)):
            point = _at(a,line,(cut+next_cut)/2)
            normal = -line[1],line[0]
            l, r = 0, 0
            for i in shape_index.overlaps((*point,*point),work):
                mask,path = scene[i]
                if l&mask != mask:
                    work.charge(len(path))
                    if _winding(path,point,normal):
                        l |= mask
                if r&mask != mask:
                    work.charge(len(path))
                    if _winding(path,point,(-normal[0],-normal[1])):
                        r |= mask
                if l&3 == r&3 == 3:
                    break
            x, y = _label(l), _label(r)
            if x != y:
                first, last = _at(a,line,cut), _at(a,line,next_cut)
                if x:
                    arcs.add((x,first,last))
                if y:
                    arcs.add((y,last,first))
                if len(arcs) > max_arcs:
                    raise RecoveryResourceError("rational CPU boundary exceeds the admitted evidence memory")
    exteriors, holes = defaultdict(list), defaultdict(list)
    for tag,ccw,ring in _collect_rings(arcs):
        (exteriors if ccw else holes)[tag].append(ring)
    for tag in (2,3,4,5):
        parents = defaultdict(list)
        index = _BoxIndex([_bounds(ring) for ring in exteriors[tag]])
        for hole in holes[tag]:
            point, step = _sample(hole,False)
            owner = None
            for i in index.overlaps((*point,*point),work):
                ring = exteriors[tag][i]
                work.charge(len(ring))
                if _winding(ring,point,step):
                    if owner is None:
                        owner = ring
                    else:
                        work.charge(len(owner))
                        if _winding(owner,*_sample(ring,True)):
                            owner = ring
            if owner is None:
                raise ValueError("unowned hole in rational CPU evidence")
            parents[owner].append(hole)
        for ring in exteriors[tag]:
            yield RationalComponent(layer,bool(tag&1),bool(tag&4),(ring,*parents[ring]),_bounds(ring))


def _closed(groups, axis):
    rows = sorted(groups,key=lambda row: row[2][axis])
    first = 0
    while first < len(rows):
        stop = first+1
        extent = rows[first][2][axis+2]
        while stop < len(rows) and rows[stop][2][axis] <= extent:
            extent = max(extent,rows[stop][2][axis+2])
            stop += 1
        yield rows[first:stop]
        first = stop


def _compute(config):
    coverage, inventory = [], []
    limit = min(1 << 30, config.memory_budget_bytes or 1 << 30)
    used = 0

    def visit(layer, a, b):
        nonlocal used
        if _same_ordered_records(a,b):
            return
        count = a.vertex_count+b.vertex_count
        if count*256 > limit//2:
            raise RecoveryResourceError("rational CPU layer exceeds admitted exact working memory")
        delta = _polygon_inventory_delta_from_records(_polygon_inventory_records(a,DifferenceDirection.REMOVAL),
                                                     _polygon_inventory_records(b,DifferenceDirection.ADDITION))
        if not delta.changed_count:
            return
        for row in (*delta.removed,*delta.added):
            used += 192+96*len(row.points)
            if used > limit//4:
                raise RecoveryResourceError("rational CPU output exceeds admitted evidence memory")
            inventory.append(row)
        dirty = (min(x.bbox[0] for x in (*delta.removed,*delta.added)),min(x.bbox[1] for x in (*delta.removed,*delta.added)),
                 max(x.bbox[2] for x in (*delta.removed,*delta.added)),max(x.bbox[3] for x in (*delta.removed,*delta.added)))
        scene = [(side,path,box) for side, buffer in ((1,a),(2,b)) for path in _points(buffer)
                 if _overlap((box := polygon_bbox(path)),dirty)]
        for row in _closed(scene,1):
            for col in _closed(row,0):
                source = tuple((side,path) for side,path,_ in col)
                for component in _assemble(source+_certified_masks(config,layer,source),layer,
                                           min(limit//8,32_000_000),(limit//4-used)//1024):
                    used += sum(len(ring)*352 for ring in component.rings)+512
                    if used > limit//4:
                        raise RecoveryResourceError("rational CPU output exceeds admitted evidence memory")
                    coverage.append(component)

    meta = _run_file_cpu_reference(config,include_inventory=False,_layer_visitor=visit)
    if not config.allow_empty_selected_layer and config.layers != "all" and any(not sum(pair) for pair in meta.counts.values()):
        raise ValueError("selected layer absent in both inputs")
    return meta,tuple(coverage),tuple(inventory)


def _area(component):
    return RationalArea.sum(RationalArea(((n.numerator,n.denominator),)) for ring in component.rings
                            for a,b in pairwise(ring+ring[:1]) if (n := _cross(a,b)))


def _wire(q):
    return int(q) if q.denominator == 1 else str(q)


def _render_cpu(components, inventory, exact, diff_gds, config):
    from ._rational_diff import _Artifacts, _preview

    out = _Artifacts()
    with ExitStack() as staging:
        publish = []
        if exact:
            exact = Path(exact)
            exact.parent.mkdir(parents=True,exist_ok=True)
            sidecar = _default_vertex_sidecar_path(exact)
            folder = staging.enter_context(TemporaryDirectory(prefix=".gdsdiff-rational-cpu-",dir=exact.parent))
            md, side = Path(folder)/"diff.md", Path(folder)/"vertices.jsonl"
            with md.open("w",encoding="utf-8") as report, side.open("w",encoding="utf-8") as vertices:
                report.write("# GDS Exact Diff\n\nCoverage convention: `exact-rational`.\n\n## Filled Coverage\n\n")
                for i,row in enumerate(components,1):
                    key = f"coverage-{i}"
                    rings = tuple(tuple(tuple(map(_wire,p)) for p in r) for r in row.rings)
                    sha = hashlib.sha256(json.dumps(rings,separators=(",",":")).encode("ascii")).hexdigest()
                    direction = "coverage_after_only" if row.addition else "coverage_before_only"
                    vertices.write(json.dumps({"id": key,"kind": "coverage_component","direction": direction,
                        "classification": "allowed" if row.allowed else "outside-allowance", "layer": row.layer.layer,
                        "datatype": row.layer.datatype,"rings_dbu":rings,"vertex_count": sum(map(len,rings)),
                        "points_sha256": sha,"bbox_dbu": row.bbox,"area_dbu2": _area(row).to_json()},separators=(",",":"))+"\n")
                    report.write(f"- `{key}` {direction} {row.layer.layer}/{row.layer.datatype} `{sha}`\n")
                report.write("\n## Source Polygon Inventory\n\n")
                for i,row in enumerate(inventory,1):
                    key = f"inventory-{i:06d}"
                    direction = "inventory_after_only" if row.direction == DifferenceDirection.ADDITION else "inventory_before_only"
                    _write_sidecar_row(vertices,row,key,"source_polygon_inventory",direction,row.layer,row.datatype)
                    report.write(f"- `{key}` {direction} {row.layer}/{row.datatype}\n")
            publish.extend(((side,sidecar),(md,exact)))
            out.sidecar = str(sidecar)
            out.paths["exact_diff_markdown"] = str(exact)
        if diff_gds is not None:
            target = Path(diff_gds)
            target.parent.mkdir(parents=True,exist_ok=True)
            folder = staging.enter_context(TemporaryDirectory(prefix=".gdsdiff-rational-preview-",dir=target.parent))
            preview = Path(folder)/"preview.gds"
            out.preview = _preview(components,preview,config)
            publish.append((preview,target))
            out.paths["diff_gds"] = str(target)
        for path,target in publish:
            path.replace(target)
    return out


def compare_rational_cpu(config, *, exact_diff_markdown_path, markdown_path, diff_gds_path, report_only, command, start):
    options = dict(exact_diff_markdown_path=exact_diff_markdown_path, markdown_path=markdown_path,
                   diff_gds_path=diff_gds_path, report_only=report_only, command=command, start=start)
    worker = {}
    try:
        if in_recovery_worker():
            return _compare_worker(config, **options)
        result = run_cpu_recovery(_compare_worker,config,**options,limit=config.memory_budget_bytes,worker_memory=worker)
        return replace(result,report=replace(result.report,memory={"cpu_comparison_worker": worker}))
    except (RecoveryResourceError, MemoryError, OSError) as exc:
        return _compare_worker(config,**options,worker_error=str(exc))


def _compare_worker(config, *, exact_diff_markdown_path, markdown_path, diff_gds_path, report_only, command, start,
                    worker_error=None):
    from .api import CompareRunResult
    from ._rational_diff import _Artifacts, _reports, _results
    from .policy import _effective_policy_json
    from .report import CompareReport
    from .semantics import CompareStatus
    from .tiling import CpuTilePrefilterResult
    from types import SimpleNamespace

    mode = "cpu-exact-rational"
    backend = {"requested": config.backend.value,"name": "cpu","exact_mode":True,"gpu_work_performed":False,
               "gpu_requirement_met":False,"gpu_diff_complete":False,"cpu_neutral_fallback":False}
    exact, policy = _results((),())
    status, errors, products = CompareStatus.INCOMPLETE_EVIDENCE, (), _Artifacts()
    reports, summary, inputs = (), {}, ({"path": str(config.old_path)},{"path": str(config.new_path)})
    selection = {"old_top":config.old_top or config.top,"new_top":config.new_top or config.top,"layers":config.to_json_dict()["layers"]}
    n_coverage = n_inventory = None
    try:
        if worker_error is not None:
            raise RecoveryResourceError(worker_error)
        meta, coverage, inventory = _compute(config)
        inputs = meta.inputs
        selection.update(old_top=inputs[0]["selected_top"],new_top=inputs[1]["selected_top"])
        grouped = defaultdict(lambda: [[],[],[],[]])
        for row in coverage:
            grouped[row.layer][int(row.addition)+2*int(row.allowed)].append(_area(row))
        layers = tuple(meta.counts)
        rows = [([len(p) for p in grouped[layer]],tuple(RationalArea.sum(p) for p in grouped[layer])) for layer in layers]
        reports, summary = _reports(SimpleNamespace(evidence=SimpleNamespace(layers=layers),counts=meta.counts),rows)
        products = _render_cpu(coverage,inventory,exact_diff_markdown_path,diff_gds_path,config)
        if markdown_path is not None:
            md = Path(markdown_path)
            md.parent.mkdir(parents=True,exist_ok=True)
            md.write_text(f"# GDS Comparison\n\nCoverage components: {len(coverage)}.\n",encoding="utf-8")
            products.paths["markdown"] = str(md)
        exact, policy = _results(coverage if not report_only else (),layers)
        n_coverage, n_inventory = len(coverage), len(inventory)
        status = CompareStatus.DIFFERENCES_FOUND if coverage or inventory else CompareStatus.IDENTICAL
    except (RuntimeError,OSError,ValueError,MemoryError) as exc:
        errors = (str(exc),)
    complete = not errors
    timings = {"total_s":perf_counter()-start}
    stages = {"mode":mode,"engine":mode,"engine_status":"complete" if complete else "failed"}
    if products.preview is not None:
        stages["diff_gds_preview"] = products.preview
    report = CompareReport(status,complete,*inputs,config.to_json_dict(),selection,backend,{},stages,
                           layers=reports,allowed_policy=_effective_policy_json(config.allowed_regions),unexpected_summary=summary,
                           timings=timings,errors=errors,artifacts=products.paths,coverage_changed=bool(n_coverage),
                           inventory_changed=bool(n_inventory) if complete else None,
                           coverage_component_count=n_coverage,inventory_delta_count=n_inventory,vertex_sidecar_path=products.sidecar,
                           coverage_equal_but_inventory_changed=bool(n_inventory and not n_coverage) if complete else None,
                           failure_policy=config.failure_policy,command=command)
    return CompareRunResult(status,report,exact,policy,CpuTilePrefilterResult(()),(),products.paths,timings)
