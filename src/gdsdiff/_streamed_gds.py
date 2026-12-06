"""Bounded, portable input index for the integer GDS hierarchy path."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from struct import Struct

import numpy as np

from .spatial import BBox


class StreamDeclined(ValueError):
    """This input needs the general GDSTK reference."""


_HEADER = Struct(">HBB")
_U16 = Struct(">H")
_COLROW = Struct(">HH")
_SREF_XY = Struct(">ii")
_AREF_XY = Struct(">iiiiii")
_SHAPE = np.dtype([("xy", "u8"), ("tag", "u4"), ("raw", "u2"), ("count", "u2"), ("box", "4i4")])
_WINDOW = 1 << 20
_INDEX_BUDGET = 128 << 20
_MAX_DEPTH = 128
_COORD_LIMIT = 1 << 40
_COUNT_LIMIT = (1 << 63) - 1


def _state(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class _File:
    def __init__(self, stream, path):
        self.stream, self.path = stream, path
        self.stamp = _state(os.fstat(stream.fileno()))
        self.size = self.stamp[2]
        self.first = 0
        self.data = b""

    def window(self, offset, size):
        at = offset - self.first
        if at < 0 or at + size > len(self.data):
            self.stream.seek(offset)
            self.data = self.stream.read(min(_WINDOW, self.size - offset))
            self.first, at = offset, 0
        if at + size > len(self.data):
            raise StreamDeclined("truncated GDS record")
        return self.data, at

    def read(self, offset, size):
        data, at = self.window(offset, size)
        return data[at:at + size]

    def unchanged(self):
        # Windows can report a different file identity for stat(path) and fstat(fd).
        with self.path.open("rb", buffering=0) as current:
            on_path = _state(os.fstat(current.fileno()))
        if self.stamp != on_path or self.stamp != _state(os.fstat(self.stream.fileno())):
            raise ValueError("GDS input changed during the streamed CPU comparison")


@dataclass(frozen=True, slots=True)
class Placement:
    a: int = 1
    b: int = 0
    c: int = 0
    d: int = 1
    x: int = 0
    y: int = 0

    def point(self, x, y):
        return self.a * x + self.b * y + self.x, self.c * x + self.d * y + self.y

    def box(self, box: BBox) -> BBox:
        x, y = self.point(box[0], box[1])
        u, v = self.point(box[2], box[3])
        return min(x, u), min(y, v), max(x, u), max(y, v)

    def compose(self, other):
        return Placement(self.a * other.a + self.b * other.c, self.a * other.b + self.b * other.d,
                         self.c * other.a + self.d * other.c, self.c * other.b + self.d * other.d,
                         *self.point(other.x, other.y))

    def inverse(self):
        return Placement(self.a, self.c, self.b, self.d, -self.a * self.x - self.c * self.y,
                         -self.b * self.x - self.d * self.y)


IDENTITY = Placement()


@dataclass(frozen=True, slots=True)
class Repetition:
    place: Placement
    columns: int
    rows: int
    dc: tuple[int, int]
    dr: tuple[int, int]

    def at(self, column, row):
        p = self.place
        return Placement(p.a, p.b, p.c, p.d, p.x + column * self.dc[0] + row * self.dr[0],
                         p.y + column * self.dc[1] + row * self.dr[1])

    def box(self, box, first=0, last=None, bottom=0, top=None):
        last = self.columns - 1 if last is None else last
        top = self.rows - 1 if top is None else top
        lo = self.at(first, bottom).box(box)
        x, y = (last - first) * self.dc[0], (last - first) * self.dc[1]
        u, v = (top - bottom) * self.dr[0], (top - bottom) * self.dr[1]
        return (lo[0] + min(0, x) + min(0, u), lo[1] + min(0, y) + min(0, v),
                lo[2] + max(0, x) + max(0, u), lo[3] + max(0, y) + max(0, v))

    @property
    def shape(self):
        # Equal positions caused by zero pitch stay symbolic.
        c, r = self.columns if any(self.dc) else 1, self.rows if any(self.dr) else 1
        return c, r, (self.columns // c) * (self.rows // r)


@dataclass(frozen=True, slots=True)
class Reference:
    name: str
    repetition: Repetition


@dataclass(frozen=True, slots=True)
class Extent:
    records: int
    vertices: int
    box: BBox


def _merge(extents, tag, records, vertices, box, budget):
    if tag in extents:
        previous = extents[tag]
        records += previous.records
        vertices += previous.vertices
        a, b, c, d = previous.box
        box = min(a, box[0]), min(b, box[1]), max(c, box[2]), max(d, box[3])
    else:
        budget.add(192)
    if records > _COUNT_LIMIT or vertices > _COUNT_LIMIT or max(map(abs, box)) > _COORD_LIMIT:
        raise StreamDeclined("expanded hierarchy exceeds the integer stream range")
    extents[tag] = Extent(records, vertices, box)


@dataclass(slots=True)
class Cell:
    begin: int
    end: int = 0
    records: np.ndarray | None = None
    refs: list[Reference] = field(default_factory=list)
    extents: dict[int, Extent] | None = None


class IndexBudget:
    def __init__(self):
        self.used = 0

    def add(self, size):
        self.used += size
        if self.used > _INDEX_BUDGET:
            raise StreamDeclined("compact hierarchy index exceeds the CPU streaming allowance")


def _name(data):
    try:
        result = data.rstrip(b"\0").decode("ascii")
    except UnicodeError as exc:
        raise StreamDeclined("non-ASCII cell name") from exc
    if not result or "\0" in result:
        raise StreamDeclined("empty or invalid cell name")
    return result


def _turn(data):
    if not any(data):
        return 0
    mantissa = int.from_bytes(data[1:], "big")
    shift = 56 - 4 * ((data[0] & 127) - 64)
    if not 0 < shift < 56 or mantissa % (1 << shift):
        raise StreamDeclined("reference angle needs GDSTK normalization")
    angle = (mantissa >> shift) * (-1 if data[0] & 128 else 1)
    if angle % 90:
        raise StreamDeclined("reference angle needs GDSTK normalization")
    return (angle % 360) // 90


def _reference(fields, kind):
    required = {0x10, 0x12} if kind == 0x0a else {0x10, 0x12, 0x13}
    if not required <= fields.keys():
        raise StreamDeclined("incomplete GDS reference")
    name = _name(fields[0x12])
    raw = fields[0x10]
    magnification = fields.get(0x1b, b"\x41\x10\0\0\0\0\0\0")
    flags = _U16.unpack(fields.get(0x1a, b"\0\0"))[0]
    if flags & 0x7fff or magnification != b"\x41\x10\0\0\0\0\0\0":
        raise StreamDeclined("absolute or scaled reference needs GDSTK normalization")
    a, b, c, d = ((1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0))[_turn(fields.get(0x1c, b"\0" * 8))]
    if flags & 0x8000:
        b, d = -b, -d
    columns, rows, dc, dr = 1, 1, (0, 0), (0, 0)
    if kind == 0x0a:
        x, y = _SREF_XY.unpack(raw)
    else:
        x, y, u, v, w, z = _AREF_XY.unpack(raw)
        columns, rows = _COLROW.unpack(fields[0x13])
        if not (0 < columns <= 32767 and 0 < rows <= 32767):
            raise StreamDeclined("invalid array dimensions")
        if (u - x) % columns or (v - y) % columns or (w - x) % rows or (z - y) % rows:
            raise StreamDeclined("fractional array pitch needs GDSTK normalization")
        dc, dr = ((u - x) // columns, (v - y) // columns), ((w - x) // rows, (z - y) // rows)
    return Reference(name, Repetition(Placement(a, b, c, d, x, y), columns, rows, dc, dr))


_SHAPE_FIELDS = {0x0d: (2, 2), 0x0e: (2, 2), 0x10: (3, None)}
_REF_FIELDS = {0x10: (3, None), 0x12: (6, None), 0x1a: (1, 2), 0x1b: (5, 8), 0x1c: (5, 8)}
_ARRAY_FIELDS = _REF_FIELDS | {0x13: (2, 4)}
_TEXT_FIELDS = frozenset((0x0d, 0x0f, 0x10, 0x16, 0x17, 0x19, 0x1a, 0x1b, 0x1c, 0x21))
_ELEMENT_AUX = frozenset((0x26, 0x2b, 0x2c, 0x2f))
_LIBRARY_AUX = frozenset((0x00, 0x01, 0x02, 0x03))


def _index_batch(batch, output, budget):
    if not batch:
        return
    budget.add(len(batch) * _SHAPE.itemsize)
    # Keep Python/NumPy point objects only for this batch. Counting the
    # transitions in a closed loop gives its normalized vertex count.
    xy = np.concatenate([points for _, _, points in batch])
    counts = np.fromiter((len(points) for _, _, points in batch), dtype=np.intp, count=len(batch))
    ends = counts.cumsum()
    starts = ends - counts
    if not np.array_equal(xy[starts], xy[ends - 1]):
        raise StreamDeclined("nonclosed boundary needs GDSTK normalization")
    changes = np.empty(len(xy), dtype=bool)
    changes[1:] = np.any(xy[1:] != xy[:-1], axis=1)
    changes[starts] = False
    entries = np.empty(len(batch), dtype=_SHAPE)
    entries["xy"] = [offset for offset, _, _ in batch]
    entries["tag"] = [tag for _, tag, _ in batch]
    entries["raw"] = counts
    entries["count"] = np.maximum(1, np.add.reduceat(changes, starts, dtype=np.intp))
    entries["box"][:, :2] = np.minimum.reduceat(xy, starts, axis=0)
    entries["box"][:, 2:] = np.maximum.reduceat(xy, starts, axis=0)
    output.extend(memoryview(entries).cast("B"))
    batch.clear()


class Source:
    def __init__(self, stream, path, selected, budget):
        self.file = _File(stream, path)
        self.budget = budget
        self.cells: dict[str, Cell] = {}
        self.top_names: tuple[str, ...] = ()
        self._scan(selected, budget)

    def _scan(self, selected, budget):
        file = self.file
        batch, size, storage = [], 0, bytearray()
        offset = kind = xy_offset = 0
        fields = {}
        in_cell, cell = False, None
        referenced = set()
        seen_units = False
        while offset < file.size:
            data, at = file.window(offset, 4)
            length, record, data_type = _HEADER.unpack_from(data, at)
            end = offset + length
            if length < 4 or length % 2 or end > file.size:
                raise StreamDeclined("invalid GDS record length")
            payload, payload_size = offset + 4, length - 4
            offset = end
            if kind:
                if record == 0x11 and length == 4 and data_type == 0:
                    if kind == 0x08:
                        if not _SHAPE_FIELDS.keys() <= fields.keys():
                            raise StreamDeclined("incomplete GDS boundary")
                        tag = (_U16.unpack(fields[0x0d])[0] << 16) | _U16.unpack(fields[0x0e])[0]
                        if selected is None or tag in selected:
                            raw = fields[0x10]
                            if len(raw) < 32 or len(raw) % 8:
                                raise StreamDeclined("short or invalid BOUNDARY")
                            points = np.frombuffer(raw, dtype=">i4").reshape((-1, 2))
                            batch.append((xy_offset, tag, points))
                            size += len(points)
                            if len(batch) >= 4096 or size >= 65536:
                                _index_batch(batch, storage, budget)
                                size = 0
                    elif kind != 0x0c:
                        ref = _reference(fields, kind)
                        # Include the temporary reference-pair map as well as
                        # the stored placement and target name.
                        budget.add(1024 + len(ref.name))
                        referenced.add(ref.name)
                        cell.refs.append(ref)
                    kind = 0
                    fields.clear()
                elif record not in _ELEMENT_AUX:
                    if kind == 0x0c and record in _TEXT_FIELDS:
                        continue
                    allowed = _SHAPE_FIELDS if kind == 0x08 else _REF_FIELDS if kind == 0x0a else _ARRAY_FIELDS
                    if record not in allowed or record in fields:
                        raise StreamDeclined("unsupported or duplicate element field")
                    expected_type, expected_size = allowed[record]
                    if data_type != expected_type or (expected_size is not None and payload_size != expected_size):
                        raise StreamDeclined("invalid GDS element field")
                    fields[record] = file.read(payload, payload_size)
                    if record == 0x10:
                        xy_offset = payload
                continue
            if record in (0x08, 0x0a, 0x0b, 0x0c) and cell is not None and length == 4 and data_type == 0:
                kind = record
            elif record == 0x04 and length == 4 and data_type == 0 and not in_cell and end == file.size and seen_units:
                self.top_names = tuple(name for name in self.cells if name not in referenced)
                if not referenced <= self.cells.keys():
                    raise StreamDeclined("unresolved GDS reference")
                return
            elif record == 0x05 and not in_cell:
                in_cell = True
            elif record == 0x06 and in_cell and cell is None and data_type == 6:
                name = _name(file.read(payload, payload_size))
                if name in self.cells:
                    raise StreamDeclined("duplicate GDS structure name")
                budget.add(256 + len(name))
                cell = self.cells[name] = Cell(end)
            elif record == 0x07 and cell is not None and length == 4 and data_type == 0:
                _index_batch(batch, storage, budget)
                size = 0
                cell.records = np.frombuffer(storage, dtype=_SHAPE)
                storage = bytearray()
                cell.end = end
                in_cell, cell = False, None
            elif not in_cell and record in _LIBRARY_AUX:
                if record == 0x03:
                    if seen_units or length != 20 or data_type != 5:
                        raise StreamDeclined("invalid GDS units")
                    seen_units = True
            else:
                raise StreamDeclined(f"GDS record 0x{record:02x} needs GDSTK normalization")
        raise StreamDeclined("missing or invalid ENDLIB")

    def summarize(self, name, active=frozenset()):
        if name in active or len(active) >= _MAX_DEPTH:
            raise StreamDeclined("reference cycle or excessive hierarchy depth")
        cell = self.cells[name]
        if cell.extents is not None:
            return cell.extents
        extents = {}
        rows = cell.records
        for tag in np.unique(rows["tag"]):
            mask = rows["tag"] == tag
            boxes = rows["box"][mask]
            box = tuple(map(int, (*boxes[:, :2].min(axis=0), *boxes[:, 2:].max(axis=0))))
            _merge(extents, int(tag), len(boxes), int(rows["count"][mask].sum()), box, self.budget)
        for ref in cell.refs:
            rep = ref.repetition
            multiplier = rep.columns * rep.rows
            for tag, child in self.summarize(ref.name, active | {name}).items():
                _merge(extents, tag, multiplier * child.records, multiplier * child.vertices, rep.box(child.box), self.budget)
        cell.extents = extents
        return extents

    def raw(self, row):
        return self.file.read(int(row["xy"]), 8 * int(row["raw"]))

    def points(self, row, place):
        pairs = np.frombuffer(self.raw(row), dtype=">i4").reshape((-1, 2)).tolist()
        kept = [place.point(*pairs[0])]
        for x, y in pairs[1:]:
            point = place.point(x, y)
            if point != kept[-1]:
                kept.append(point)
        if len(kept) > 1:
            kept.pop()  # Closure was checked during indexing.
        if len(kept) != int(row["count"]):
            raise ValueError("GDS vertices changed during the streamed CPU comparison")
        return tuple(kept)
