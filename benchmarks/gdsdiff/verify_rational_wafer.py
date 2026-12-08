"""Exhaustively verify an expanded rational result on native-normalized GDSII.

Build rational_boundary_certificate.cpp using g++ -O3 -std=c++20 -pthread
and -Isrc/gdsdiff/native_src. The independently indexed CPU geometry pass
uses no output verdict, old sidecar, or GPU algorithm as its fill oracle.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from struct import Struct
from time import perf_counter

from gdsdiff.config import parse_allowed_region, parse_allowed_whole_layer
from gdsdiff.semantics import DifferenceDirection

_HEADER = Struct("=qqqq")
_RING = Struct("=IIIiiiiiI")
_POINT = Struct("=iiQQQ")


@dataclass
class Band:
    low: int
    high: int
    origin: tuple[int, int]
    path: Path
    rings: int = 0
    vertices: int = 0


class Writers:
    def __init__(self):
        self.files = OrderedDict()

    def append(self, band, suffix, data):
        path = band.path.with_suffix(suffix)
        file = self.files.pop(path, None)
        if file is None:
            if len(self.files) == 32:
                self.files.popitem(last=False)[1].close()
            file = path.open("ab")
        self.files[path] = file
        file.write(data)

    def close(self):
        for file in self.files.values():
            file.close()
        self.files.clear()


def argv_option(argv, key, default=None):
    values = [value for field, value in zip(argv, argv[1:]) if field == key]
    return values[-1] if values else default


def covers(target, boxes):
    """Independent rectangular-union proof over the band's closed bbox."""
    x0, y0, x1, y1 = target
    for a,b,c,d in boxes:
        if a <= x0 and b <= y0 and c >= x1 and d >= y1:
            return True
    events = sorted({x0, x1, *(x for b in boxes for x in (b[0], b[2]) if x0 < x < x1)})
    for a,b in zip(events,events[1:]):
        y = y0
        for low,high in sorted((lo,hi) for x,lo,u,hi in boxes if x <= a and u >= b):
            if low > y:
                break
            y = max(y,high)
        if y < y1:
            return False
    return True


def canonical_inventory(row):
    points = row["vertices_dbu"]
    data = json.dumps(points,separators=(",",":")).encode("ascii")
    if len(points) != row["vertex_count"] or hashlib.sha256(data).hexdigest() != row["points_sha256"]:
        raise ValueError(f"source evidence checksum mismatch: {row['id']}")
    return f"{row['layer']}:{row['datatype']}:{row['direction']}:".encode("ascii") + data + b"\n"


def encode(point, origin):
    x, y = tuple(Fraction(c) if isinstance(c,str) else c for c in point)
    a,b = x-origin[0], y-origin[1]
    i,j = math.floor(a), math.floor(b)
    den = math.lcm(a.denominator,b.denominator)
    if den >= 1 << 61 or not (0 <= i < 1<<30 and 0 <= j < 1<<30):
        raise ValueError("published evidence vertex exceeds the verified compact frame")
    return _POINT.pack(i,j,int((a-i)*den),int((b-j)*den),den), (x,y)


def check_partition(data, exe, case, bands, scratch, inventory_reference):
    old, new, top, argv = case
    report = json.loads((data / "report.json").read_text())
    if not report["exact_verification_complete"] or report["semantics"]["coverage_convention"] != "exact-rational":
        raise ValueError("the artifact does not claim complete rational evidence")
    if {(row["layer"],row["datatype"]) for row in report["layers"]} != set(bands):
        raise ValueError("report does not contain every independently discovered layer")
    allow = [parse_allowed_region(v) if key == "--allow-region" else parse_allowed_whole_layer(v)
             for key,v in zip(argv,argv[1:]) if key in {"--allow-region", "--allow-whole-layer"}]
    covered = {}
    for key in bands:
        for addition in (False,True):
            direction = DifferenceDirection.ADDITION if addition else DifferenceDirection.REMOVAL
            rules = [r for r in allow if r.direction in {direction,DifferenceDirection.BOTH,DifferenceDirection.XOR}
                     and any((l.layer,l.datatype)==key for l in r.layers)]
            covered[key,addition] = (any(r.whole_layer for r in rules),
                [(x-r.halo_dbu,y-r.halo_dbu,u+r.halo_dbu,v+r.halo_dbu) for r in rules if r.bbox
                 for x,y,u,v in [r.bbox]])
    starts = {key: [b.low for b in rows] for key,rows in bands.items()}
    count = inv = 0
    writers = Writers()
    totals = defaultdict(Counter)

    def exact_area(terms):
        return sum((Fraction(n,d) for d,n in terms.items() if n),Fraction(0))/2

    def terms(value):
        return Counter({int(d): int(n) for n,d in value["twice_dbu2_terms"]})

    with contextlib.ExitStack() as stack:
        stack.callback(writers.close)
        inventory = stack.enter_context((scratch / "inventory-actual").open("wb")) if inventory_reference else None
        stream = stack.enter_context((data / "diff_vertices.jsonl").open())
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "source_polygon_inventory":
                inv += 1
                if inventory:
                    inventory.write(canonical_inventory(row))
                continue
            key = row["layer"],row["datatype"]
            x,y,u,v = row["bbox_dbu"]
            j = bisect.bisect_right(starts[key],y)-1
            if j < 0 or v > bands[key][j].high:
                raise ValueError(f"coverage spans a source-free interval: {row['id']}")
            band = bands[key][j]
            if row["direction"] not in {"coverage_before_only","coverage_after_only"} or row["classification"] not in {
                "allowed", "outside-allowance",
            }:
                raise ValueError(f"invalid rational coverage tag: {row['id']}")
            addition = row["direction"] == "coverage_after_only"
            whole, boxes = covered[key,addition]
            allowed = row["classification"] == "allowed"
            if allowed and not (whole or covers((x,y,u,v),boxes)):
                raise ValueError(f"could not certify the allowance for {row['id']}")
            if not allowed and (whole or any(a<u and c>x and b<v and d>y for a,b,c,d in boxes)):
                raise ValueError(f"could not certify the outside classification for {row['id']}")
            rings = row["rings_dbu"]
            if hashlib.sha256(json.dumps(rings,separators=(",",":")).encode("ascii")).hexdigest() != row["points_sha256"]:
                raise ValueError(f"coverage checksum mismatch: {row['id']}")
            local_rings, vertices = bytearray(), bytearray()
            for index,ring in enumerate(rings):
                before = len(vertices)//_POINT.size
                minimum = [math.inf,math.inf]
                maximum = [-math.inf,-math.inf]
                for p in ring:
                    encoded, coords = encode(p,band.origin)
                    vertices.extend(encoded)
                    for axis in (0,1):
                        minimum[axis] = min(minimum[axis],coords[axis])
                        maximum[axis] = max(maximum[axis],coords[axis])
                box = (*map(math.floor,minimum),*map(math.ceil,maximum))
                if not index and box != (x,y,u,v):
                    raise ValueError(f"coverage bbox disagrees with its vertices: {row['id']}")
                ox,oy = band.origin
                local_rings.extend(_RING.pack(band.vertices+before,len(ring),2+addition,-1 if index else 1,
                                              box[0]-ox,box[1]-oy,box[2]-ox,box[3]-oy,band.rings if index else (1<<32)-1))
            if len(vertices)//_POINT.size != row["vertex_count"]:
                raise ValueError(f"published vertex count differs: {row['id']}")
            totals[key,addition,allowed].update(terms(row["area_dbu2"]))
            writers.append(band,".rings",local_rings)
            writers.append(band,".points",vertices)
            band.rings += len(rings)
            band.vertices += row["vertex_count"]
            count += 1
    if count != report["coverage_component_count"] or inv != report["inventory_delta_count"]:
        raise ValueError("report counts differ from expanded artifact counts")
    expected_total, outside_total = Fraction(0), Fraction(0)
    for row in report["layers"]:
        key = row["layer"],row["datatype"]
        ee, eo, ne, no = (exact_area(totals[key,side,allowed]) for side,allowed in
                          ((False,True),(False,False),(True,True),(True,False)))
        for field, measured in (("old_minus_new_area_dbu2",ee+eo),("new_minus_old_area_dbu2",ne+no),
                                 ("expected_area_dbu2",ee+ne),("unexpected_area_dbu2",eo+no)):
            if exact_area(terms(row[field])) != measured:
                raise ValueError(f"report area differs from expanded exact terms: {key} {field}")
        expected_total += ee+ne
        outside_total += eo+no
    for field, measured in (("expected_area_dbu2",expected_total),("unexpected_area_dbu2",outside_total)):
        if exact_area(terms(report["unexpected_summary"][field])) != measured:
            raise ValueError(f"report global area differs from expanded exact terms: {field}")
    for (layer,datatype), groups in bands.items():
        for band in groups:
            packet = "-"
            if band.rings:
                with band.path.open("wb") as file:
                    file.write(_HEADER.pack(*band.origin,band.rings,band.vertices))
                    for suffix in (".rings",".points"):
                        with band.path.with_suffix(suffix).open("rb") as section:
                            shutil.copyfileobj(section,file,1<<20)
                        band.path.with_suffix(suffix).unlink()
                packet = str(band.path)
            subprocess.run(["prlimit","--as=3221225472",exe,old,new,top,f"{layer}:{datatype}",packet,"raw",
                            str(band.low),str(band.high)],check=True)
            print(f"verified layer={layer}:{datatype} y={band.low}:{band.high} rings={band.rings}",flush=True)
            if band.rings:
                band.path.unlink()
    if inventory_reference:
        expected = scratch / "inventory-expected"
        with expected.open("wb") as out, open(inventory_reference) as stream:
            for line in stream:
                row = json.loads(line)
                if row["kind"] == "source_polygon_inventory":
                    out.write(canonical_inventory(row))
        for source in (expected,scratch / "inventory-actual"):
            subprocess.run(["sort","--buffer-size=128M","--temporary-directory",str(scratch),
                            "--output",str(source.with_suffix(".sorted")),str(source)],
                           env=os.environ | {"LC_ALL":"C"},check=True)
        subprocess.run(["cmp","-s",str(expected.with_suffix(".sorted")),str((scratch / "inventory-actual").with_suffix(".sorted"))],check=True)
    return {"coverage_components":count,"inventory_records":inv,"inventory_compared":bool(inventory_reference),
            "allowance_rules":len(allow),"area_totals_compared":True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate",required=True)
    parser.add_argument("--command",type=Path,required=True)
    parser.add_argument("--artifact",type=Path,required=True)
    parser.add_argument("--scratch",type=Path,required=True)
    parser.add_argument("--inventory-reference",type=Path)
    parser.add_argument("--certificate-report",type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(exist_ok=False,parents=True)
    start = perf_counter()
    raw = json.loads(args.command.read_text())["argv"]
    argv = raw[raw.index("-m")+2:]
    old,new = argv[:2]
    top = argv_option(argv,"--top")
    if top is None or argv_option(argv,"--layers","all") != "all":
        parser.error("the exhaustive wafer harness expects one common selected top and all layers")
    layers = json.loads(subprocess.check_output([args.certificate,old,new,top,"0","-","layers"]))
    bands = {}
    for layer,datatype in layers:
        key = f"{layer}:{datatype}"
        plan = json.loads(subprocess.check_output([args.certificate,old,new,top,key,"-","list"]))
        bands[layer,datatype] = [Band(low,high,tuple(plan["origin"]),args.scratch / f"{layer}-{datatype}-{i}")
                                for i,(low,high,_) in enumerate(plan["bands"])]
    result = check_partition(args.artifact,args.certificate,(old,new,top,argv),bands,args.scratch,args.inventory_reference)
    verdict = json.dumps(result | {"exact_certificate_passed":True,"layers":len(layers),"seconds":perf_counter()-start})
    if args.certificate_report:
        with args.certificate_report.open("x",encoding="ascii") as certificate:
            certificate.write(verdict+"\n")
    print(verdict,flush=True)


if __name__ == "__main__":
    main()
