"""Bounded disk packets from an independently normalized CPU input."""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from ctypes import sizeof
from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
from struct import Struct
import sys
from tempfile import TemporaryDirectory

import numpy as np

from ._cpu_reference import _run_file_cpu_reference, _same_ordered_records
from ._recovery_worker import RecoveryResourceError
from ._temp_storage import TempStorageError, disk_temp_directory, read_spill_at
from .backends.cpu_streamed import _library, _sweep_layer, _write_inventory
from .backends.cuda_exact import ResidentEvidence, _Box, _GeometrySpill, _ResidentResult, _Row
from .exact_diff_markdown import _canonical_inventory_points
from .exact_oracle import DiffFragment, _clean_polygon_points
from .geometry import polygon_bbox, polygon_twice_area
from .policy import _compile_policy, _split_fragment_by_regions
from .semantics import DifferenceDirection
from .spatial import bboxes_intersect


_PACKED_FIELDS = ("vertices_xy", "polygon_offsets", "layer_ids", "bboxes", "flags", "source_ids")
_SPOOL_DISK_LIMIT = 16 << 30
_ROW_BYTES = sizeof(_Row)
_BOX = Struct(">QQQQ")
_SIGN = 1 << 63
_DIRECTIONS = (DifferenceDirection.REMOVAL, DifferenceDirection.ADDITION)


@dataclass(frozen=True)
class _Packet:
    rows: int
    vertices: int
    bytes: int
    largest: int


def _scratch_left(config, a, b):
    allowance = min(config.memory_budget_bytes or (2 << 30), 2 << 30)
    resident = sum(getattr(p, name).nbytes for p in (a, b) for name in _PACKED_FIELDS)
    spare = allowance - resident - (48 << 20)
    if sys.platform == "linux":
        from resource import RLIMIT_AS, RLIM_INFINITY, getrlimit

        hard = getrlimit(RLIMIT_AS)[0]
        if hard != RLIM_INFINITY:
            live = int(Path("/proc/self/statm").read_bytes().split(maxsplit=1)[0]) * os.sysconf("SC_PAGE_SIZE")
            spare = min(spare, hard - live - (16 << 20))
    if spare <= 0:
        raise RecoveryResourceError("no CPU scratch remains after bounded layer packing")
    return spare


def _spool_cpu_layers(config, root, *, include_inventory=True):
    # Warm the optional compiler before reading large GDSTK input buffers.
    _library()
    total_bytes = peak_scratch = largest = bands = 0
    packets = {}

    def layer_output(layer, a, b):
        nonlocal total_bytes, peak_scratch, largest, bands
        task = len(packets)
        if _same_ordered_records(a, b):
            packets[layer] = (None, None)
            return
        limit = _scratch_left(config, a, b)
        print(f"gdsdiff: CPU layer {layer.layer}/{layer.datatype}, {a.vertex_count + b.vertex_count} source vertices, "
              f"scratch_limit={limit}",
              file=sys.stderr, flush=True)
        entries = []
        for suffix in ("coverage", "inventory"):
            if suffix == "inventory" and not include_inventory:
                entries.append(None)
                break
            path = root / f"{task}.{suffix}"
            try:
                stats = _sweep_layer(a, b, task=task, path=path, memory=limit, disk=_SPOOL_DISK_LIMIT - total_bytes,
                                     inventory=suffix == "inventory")
            except RecoveryResourceError as exc:
                raise RecoveryResourceError(f"CPU {suffix} layer {layer.layer}/{layer.datatype}: {exc}") from None
            total_bytes += stats.bytes
            peak_scratch = max(peak_scratch, stats.peak)
            largest = max(largest, stats.largest)
            bands += stats.bands
            entries.append(_Packet(stats.rows, stats.vertices, stats.bytes, stats.largest_row))
        packets[layer] = tuple(entries)

    reference = _run_file_cpu_reference(config, include_inventory=False, _layer_visitor=layer_output)
    return reference, packets, {"packed_spill_bytes": total_bytes, "peak_scratch_bytes": peak_scratch,
                                "largest_scratch_allocation_bytes": largest, "replay_bands": bands}


class _CpuEvidence(ResidentEvidence):
    def write_inventory(self, markdown, sidecar, preview, *, concurrency=8):
        if self.spill_fd is not None:
            _write_inventory(self.spill_fd, self.layers, markdown, sidecar, preview, concurrency=concurrency)


class _Disk:
    def __init__(self, used):
        self.used = self.peak = used

    @property
    def free(self):
        return _SPOOL_DISK_LIMIT - self.used

    def allocate(self, n):
        if n > self.free:
            raise RecoveryResourceError("CPU geometry exceeds its aggregate private disk allowance")
        self.used += n
        self.peak = max(self.peak, self.used)


class _PacketOutput:
    def __init__(self, stream, disk, counts):
        self.stream, self.disk, self.counts = stream, disk, counts
        self.largest = 0

    def append(self, row, raw):
        if self.counts.rows >= (1 << 31) - 1 or self.counts.vertices + row.vertex_count >= 1 << 31:
            raise RecoveryResourceError("complete CPU evidence exceeds its packed output index range")
        self.disk.allocate(_ROW_BYTES + len(raw))
        self.stream.write(bytes(row))
        self.stream.write(raw)
        self.counts.rows += 1
        self.counts.vertices += row.vertex_count
        self.largest = max(self.largest, row.vertex_count)

    def finish(self):
        self.stream.flush()
        return _GeometrySpill(self.stream.fileno(), self.largest) if self.counts.rows else None


def _box_key(box):
    return _BOX.pack(*(v + _SIGN for v in box))


def _ordered_vertices(raw):
    values = np.frombuffer(raw, dtype=np.uint64) ^ np.uint64(_SIGN)
    return values.astype(">u8", copy=False).tobytes()


def _sources_for_direction(database, side):
    return database.execute("SELECT bbox,area,canonical,header,offset FROM candidates WHERE direction=? "
                            "ORDER BY bbox,area,canonical,seq", (side,))


_OPPOSITE = ("SELECT 1 FROM raw other WHERE other.direction=1-row.direction "
             "AND other.bbox=row.bbox AND other.area=row.area")


def _uncancelled(database, side):
    yield from database.execute(f"SELECT header,offset FROM raw row WHERE direction=? AND NOT EXISTS ({_OPPOSITE}) "
                                "ORDER BY bbox,area,seq", (side,))
    # Merge the full exact cyclic keys, not their hashes or just areas.
    # Discard balanced duplicate pairs without retaining a geometry group.
    left, right = map(iter, (_sources_for_direction(database, side), _sources_for_direction(database, 1 - side)))
    a, b = next(left, None), next(right, None)
    while a is not None:
        if b is not None and b[:3] < a[:3]:
            b = next(right, None)
        elif b is not None and b[:3] == a[:3]:
            a, b = next(left, None), next(right, None)
        else:
            yield a[3], a[4]
            a = next(left, None)


def _prepared_regions(allowed, layer, side):
    key = layer, _DIRECTIONS[side]
    regions = []
    for region in allowed.bbox_regions.get(key, ()):
        x, y, u, v = region.bbox
        halo = region.halo_dbu
        regions.append(((x - halo, y - halo, u + halo, v + halo), region))
    return key in allowed.whole_layer, tuple(regions)


def _classified(row, payload, layer, whole, regions):
    box = row.box.tuple()
    kind = row.kind
    if not row.twice_area:
        return
    if whole or any(x <= box[0] and y <= box[1] and u >= box[2] and v >= box[3] for (x, y, u, v), _ in regions):
        row.kind += 4
        yield row, payload
        return
    if regions:
        points = np.frombuffer(payload, dtype=np.int64).reshape(-1, 2)
        contact = tuple(region for bounds, region in regions if bboxes_intersect(bounds, box))
        if len(contact) != len(regions):
            # Nonintersecting mask scanbeams can still affect diagonal rounding.
            steps = points[:-1] != points[1:]
            diagonal = steps.all(axis=1).any() or (points[0] != points[-1]).all()
            if diagonal:
                contact = tuple(region for _, region in regions)
        if contact:
            fragment = DiffFragment(tuple(map(tuple, points.tolist())), box, row.twice_area)
            allowed, outside = _split_fragment_by_regions(fragment, contact, layer, precision=1.0)
            for shift, parts in ((4, allowed), (2, outside)):
                for xy in parts:
                    area = polygon_twice_area(xy)
                    packed = np.asarray(xy, dtype=np.int64).tobytes()
                    yield _Row(_Box(*polygon_bbox(xy)), area & ((1 << 64) - 1), area >> 64,
                               0, len(xy), row.task, kind + shift), packed
            return
    row.kind += 2
    yield row, payload


def _finish_coverage(path, packet, raw_output, policy_output, allowed, layer, disk, cap):
    if packet.rows == 0:
        return
    db_file = path.with_suffix(".db")
    with closing(sqlite3.connect(db_file)) as db, path.open("rb") as source:
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA cache_size=-8192")
        page = db.execute("PRAGMA page_size").fetchone()[0]
        # Leave the other half for the final two packet streams.
        maximum = (disk.free // 2) // page
        if maximum < 4:
            raise RecoveryResourceError("no private disk allowance for CPU packet ordering")
        db.execute(f"PRAGMA max_page_count={maximum}")
        db.execute("""CREATE TABLE raw(direction INTEGER, bbox BLOB, area BLOB, seq INTEGER, header BLOB,
                    offset INTEGER, PRIMARY KEY(direction,bbox,area,seq)) WITHOUT ROWID""")
        db.execute("""CREATE TABLE candidates(direction INTEGER, bbox BLOB, area BLOB, canonical BLOB,
                    seq INTEGER, header BLOB, offset INTEGER, PRIMARY KEY(direction,bbox,area,canonical,seq)) WITHOUT ROWID""")
        db.execute("""CREATE TABLE policy(kind INTEGER, bbox BLOB, ordered BLOB, seq INTEGER,
                    header BLOB, PRIMARY KEY(kind,bbox,ordered,seq)) WITHOUT ROWID""")
        # Charge the DB's full limit while it grows, then only its actual
        # length when accounting the combined disk high-water mark.
        peak_before_database = disk.peak
        disk.allocate(maximum * page)
        spill = _GeometrySpill(source.fileno(), packet.largest)

        def rows():
            for seq, (row, view) in enumerate(spill.rows(packet.rows, packet.vertices)):
                if 640 * row.vertex_count > cap // 3:
                    raise RecoveryResourceError("one CPU coverage contour exceeds the policy working allowance")
                yield row.kind, _box_key(row.box.tuple()), row.twice_area.to_bytes(16, "big"), seq, bytes(row), view.offset

        db.executemany("INSERT INTO raw VALUES(?,?,?,?,?,?)", rows())

        def read_points(header, offset):
            row = _Row.from_buffer_copy(header)
            raw = read_spill_at(source.fileno(), 16 * row.vertex_count, offset)
            if len(raw) != 16 * row.vertex_count:
                raise ValueError("truncated CPU coverage packet")
            return row, raw

        def candidates():
            for direction, bbox, area, seq, header, offset in db.execute(
                f"SELECT * FROM raw row WHERE EXISTS ({_OPPOSITE})"
            ):
                _, raw = read_points(header, offset)
                xy = tuple(map(tuple, np.frombuffer(raw, dtype=np.int64).reshape(-1, 2).tolist()))
                key = np.asarray(_canonical_inventory_points(_clean_polygon_points(xy)), dtype=np.int64).tobytes()
                yield direction, bbox, area, key, seq, header, offset

        # Bounding boxes and area rule out most pairs without reading a
        # point. A matching signature is only a candidate, not cancellation.
        db.executemany("INSERT INTO candidates VALUES(?,?,?,?,?,?,?)", candidates())

        def components():
            seq = 0
            for side in range(2):
                whole, masks = _prepared_regions(allowed, layer, side)
                for header, offset in _uncancelled(db, side):
                    row, raw = read_points(header, offset)
                    raw_output.append(row, raw)
                    for r, payload in _classified(row, raw, layer, whole, masks):
                        yield -r.kind, _box_key(r.box.tuple()), _ordered_vertices(payload), seq, bytes(r)
                        seq += 1

        db.executemany("INSERT INTO policy VALUES(?,?,?,?,?)", components())
        for header, key in db.execute("SELECT header,ordered FROM policy ORDER BY kind,bbox,ordered,seq"):
            # One lossless payload serves as both the sort key and points.
            points = np.frombuffer(key, dtype=">u8").astype(np.uint64) ^ np.uint64(_SIGN)
            policy_output.append(_Row.from_buffer_copy(header), points.tobytes())
        db.commit()
        # At this point both the final files and the maximum DB allocation
        # are present. Report actual written bytes rather than a reservation.
        disk.used -= maximum * page
        disk.peak = max(peak_before_database, disk.used + db_file.stat().st_size)
    db_file.unlink()


@contextmanager
def _cpu_packets(config, *, include_inventory, root=None):
    with ExitStack() as stack:
        if root is None:
            try:
                base = disk_temp_directory()
            except TempStorageError as exc:
                raise RecoveryResourceError(str(exc)) from exc
            root = Path(stack.enter_context(TemporaryDirectory(prefix="gdsdiff-host-stream-", dir=base)))
        reference, packets, stats = _spool_cpu_layers(config, root, include_inventory=include_inventory)
        layers = tuple(packets)
        disk = _Disk(stats["packed_spill_bytes"])
        result = _ResidentResult()
        outputs = {
            name: _PacketOutput(stack.enter_context((root / f"combined.{name}").open("w+b")),
                                disk, getattr(result, name).counts)
            for name in ("coverage", "policy", "inventory")
        }
        cap = min(config.memory_budget_bytes or (2 << 30), 2 << 30)
        compiled = _compile_policy(config.allowed_regions)
        summary = []
        for task, (layer, (coverage, inventory)) in enumerate(packets.items()):
            if coverage is not None:
                path = root / f"{task}.coverage"
                _finish_coverage(path, coverage, outputs["coverage"], outputs["policy"], compiled, layer, disk, cap)
                path.unlink(missing_ok=True)
                disk.used -= coverage.bytes
            if inventory is not None:
                path = root / f"{task}.inventory"
                counts = [0, 0, 0, 0]
                with path.open("rb") as f:
                    spill = _GeometrySpill(f.fileno(), inventory.largest)
                    for row, view in spill.rows(inventory.rows, inventory.vertices):
                        outputs["inventory"].append(row, view._read(0, row.vertex_count))
                        counts[row.kind] += 1
                        counts[row.kind + 2] += row.twice_area
                path.unlink()
                disk.used -= inventory.bytes
                if any(counts):
                    summary.append((layer.layer, layer.datatype, *counts))
        raw, policy, inv = (output.finish() for output in outputs.values())
        stats["evidence_spill_peak_bytes"] = disk.peak
        evidence = _CpuEvidence(layers, result, {"host_memory": {"live_bytes": 0, "planned_peak_bytes": 0, "limit_bytes": cap}},
                                inv.fd if inv else None, tuple(summary), inv.largest if inv else 0, (raw, policy, None))
        yield evidence, reference, stats


@contextmanager
def _stage_cpu_diff_gds(path, evidence):
    import gdstk
    from .diff_gds import _write_packed_diff_gds

    if path is None:
        yield
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_dir():
        raise IsADirectoryError(target)

    def rows():
        for layer, kind, fragment in evidence.geometry(evidence.result.policy, packed=True):
            if any(not -(1 << 31) <= coordinate * 1000 < (1 << 31) for coordinate in fragment.bbox):
                raise ValueError("CPU diff GDS cannot encode the exact output coordinates")
            points = fragment.points
            # The public CPU diff GDS writer treats DBU coordinates as
            # micrometers, with a nanometer stream precision.
            parts = (gdstk.Polygon(points[:]).fracture(max_points=199, precision=0.001)
                     if len(points) > 199 else None)
            for xy in (tuple(p.points for p in parts) if parts is not None else (points,)):
                yield layer, kind, DiffFragment(tuple((round(x * 1000), round(y * 1000)) for x, y in xy),
                                                fragment.bbox, fragment.twice_area)

    with TemporaryDirectory(prefix=".gdsdiff-host-gds-", dir=target.parent) as directory:
        staged = Path(directory) / "diff.gds"
        _write_packed_diff_gds(rows, staged)
        yield
        staged.replace(target)


def _run_cpu_streamed_comparison(config, options, report_only, previous):
    from dataclasses import replace
    from time import perf_counter
    from .api import (
        CompareRunResult, _neutral_compare_status, _neutral_evidence_report_fields, _policy_area_summary,
        _record_exact_markdown_artifacts,
    )
    from .cuda_diff import _admit_python_evidence, _classify, _inventory_summary, _materialize
    from .exact_diff_markdown import _write_packed_exact_diff_markdown
    from .report import CompareReport, build_layer_reports
    from .semantics import CompareStatus
    from .tiling import CpuTilePrefilterResult

    mode = "cpu-streamed-checked"
    md = options["exact_diff_markdown_path"]
    gds = options["diff_gds_path"]
    artifacts = {}
    with _cpu_packets(config, include_inventory=md is not None or previous is not None) as (evidence, ref, stats):
        workers = _admit_python_evidence(evidence, evidence.stats, gds is not None, report_only,
                                         render_spill=md is not None and evidence.spill_fd is not None)
        exact, policy = _materialize(evidence, config, packed=report_only)
        layers = build_layer_reports(exact, policy_result=policy, polygon_counts_by_layer=ref.counts,
                                     presence_by_layer={k: (a > 0, b > 0) for k, (a, b) in ref.counts.items()})
        stages = {"mode": mode, "engine": mode, "engine_status": "complete", "cpu_streamed": {"used": True, **stats},
                  "failures": [], "window_count": 0, "escalated_layers": []}
        backend = options["backend_info"] | {"name": "cpu", "evidence_engine_selected": mode, "exact_mode": True}
        warnings = ()
        if previous is None:
            status = policy.status
        else:
            backend = previous.report.backend | {"evidence_engine_selected": mode}
            warnings = previous.report.warnings[1:]
            status = _neutral_compare_status(policy, polygon_inventory_delta=evidence, exact_complete=True)
            stages = previous.report.exact_fallback | stages | {
                "failures": previous.report.exact_fallback["failures"], "cpu_evidence_status": status.value,
            }
            if config.require_gpu and not backend["gpu_work_performed"]:
                status = CompareStatus.INCOMPLETE_EVIDENCE
        with _stage_cpu_diff_gds(gds, evidence):
            if md is not None:
                written = _write_packed_exact_diff_markdown(
                    policy, md, title="GDS comparator CPU exact diff", source_mode=mode,
                    inventory=_inventory_summary(evidence),
                    append_inventory=lambda target, sidecar, preview: evidence.write_inventory(
                        target, sidecar, preview, concurrency=workers),
                    ordered_components=(_classify(tag, kind, fragment) for tag, kind, fragment in
                                        evidence.geometry(evidence.result.policy, packed=True))
                    if report_only and evidence.geometry_spills[1] else None,
                )
                _record_exact_markdown_artifacts(artifacts, written)
        if gds is not None:
            artifacts["diff_gds"] = str(gds)
        if options["markdown_path"] is not None:
            from .design_history import render_design_history_entry

            path = Path(options["markdown_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_design_history_entry("GDS comparator result", policy, diff_gds_path=artifacts.get("diff_gds"),
                                                        tests_run=("gdsdiff",)), encoding="utf-8")
            artifacts["markdown"] = str(path)
        semantics = config.to_json_dict()
        old, new = ref.inputs
        prefilter = CpuTilePrefilterResult(())
        timings = {"extract_s": ref.extract_s, "exact_s": ref.exact_s, "total_s": perf_counter() - options["start"]}
        report = CompareReport(
            status, True, old, new, semantics, {"old_top": old["selected_top"], "new_top": new["selected_top"],
                                               "layers": semantics["layers"]}, backend, prefilter.to_json(), stages,
            layers=layers, allowed_policy=policy.effective_policy, unexpected_summary=_policy_area_summary(policy),
            timings=timings, errors=warnings if status == CompareStatus.INCOMPLETE_EVIDENCE else (), warnings=warnings,
            artifacts=artifacts, command=options["command"], failure_policy=config.failure_policy,
            **_neutral_evidence_report_fields(status, policy, polygon_inventory_delta=evidence, exact_complete=True,
                                              unsupported_feature_count=0, vertex_sidecar_path=artifacts.get("vertex_sidecar")),
        )
        if report_only:
            exact, policy = replace(exact, layers=()), replace(policy, layers=())
        return CompareRunResult(status, report, exact, policy, prefilter, (), artifacts, timings)
