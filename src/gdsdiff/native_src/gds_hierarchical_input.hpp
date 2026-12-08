#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <memory_resource>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <sys/stat.h>

namespace gdsdiff::hierarchical_input {

struct Unsupported : std::runtime_error { using std::runtime_error::runtime_error; };
using Layer = std::uint32_t;

struct Point {
    std::int64_t x, y;
    bool operator==(Point b) const { return x == b.x && y == b.y; }
};
struct Box { std::int64_t x0, y0, x1, y1; };
struct LocalBox { std::int32_t x0, y0, x1, y1; };

inline Box unite(Box a, Box b) {
    return {std::min(a.x0, b.x0), std::min(a.y0, b.y0), std::max(a.x1, b.x1), std::max(a.y1, b.y1)};
}

inline bool touches(Box a, Box b) {
    return a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
}

inline Box widen(LocalBox box) { return {box.x0, box.y0, box.x1, box.y1}; }

inline std::uint16_t u16(const unsigned char* p) { return (unsigned(p[0]) << 8) | p[1]; }

inline std::int32_t i32(const unsigned char* p) {
    const auto word = (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | p[3];
    return static_cast<std::int32_t>(word);
}

inline Point xy(const unsigned char* p) { return {i32(p), i32(p + 4)}; }

inline std::int64_t checked_coord(__int128 v) {
    if (v < INT64_MIN || v > INT64_MAX) throw std::range_error("hierarchy coordinate exceeds signed DBU range");
    return std::int64_t(v);
}

inline std::uint64_t plus(std::uint64_t a, std::uint64_t b) {
    if (b > UINT64_MAX - a) throw std::range_error("hierarchy count overflow");
    return a + b;
}

inline std::uint64_t times(std::uint64_t a, std::uint64_t b) {
    if (a && b > UINT64_MAX / a) throw std::range_error("hierarchy count overflow");
    return a * b;
}

struct Placement {
    int a = 1, b = 0, c = 0, d = 1;
    Point shift{};

    Point apply(Point p) const {
        return {checked_coord(__int128(a) * p.x + __int128(b) * p.y + shift.x),
                checked_coord(__int128(c) * p.x + __int128(d) * p.y + shift.y)};
    }
    Box bounds(Box box) const {
        const auto lo = apply({box.x0, box.y0}), hi = apply({box.x1, box.y1});
        return {std::min(lo.x, hi.x), std::min(lo.y, hi.y), std::max(lo.x, hi.x), std::max(lo.y, hi.y)};
    }
    Placement compose(Placement child) const {
        return {a * child.a + b * child.c, a * child.b + b * child.d,
                c * child.a + d * child.c, c * child.b + d * child.d, apply(child.shift)};
    }
    bool operator==(Placement v) const {
        return a == v.a && b == v.b && c == v.c && d == v.d && shift == v.shift;
    }
};

struct Reference {
    Placement local;
    Point dc{}, dr{};
    unsigned child = UINT32_MAX, columns = 1, rows = 1;
    // A template proof applies only along a chain of paired occurrences.
    bool paired = false;

    Placement at(unsigned column, unsigned row) const {
        auto instance = local;
        instance.shift.x = checked_coord(__int128(local.shift.x) + __int128(column) * dc.x + __int128(row) * dr.x);
        instance.shift.y = checked_coord(__int128(local.shift.y) + __int128(column) * dc.y + __int128(row) * dr.y);
        return instance;
    }
    bool same_placements(const Reference& other) const {
        return local == other.local && dc == other.dc && dr == other.dr && columns == other.columns && rows == other.rows;
    }
};

struct Shape {
    std::uint64_t offset;
    LocalBox box;
    Layer layer;
    std::uint16_t raw_count, points;
    bool paired = false;
};

struct Bounds {
    std::uint64_t polygons = 0, vertices = 0;
    Box box{};

    void add(Box bounds, std::uint64_t n, std::uint64_t v) {
        box = polygons ? unite(box, bounds) : bounds;
        polygons = plus(polygons, n);
        vertices = plus(vertices, v);
    }
};

struct Cell {
    std::pmr::string name;
    std::pmr::vector<Shape> shapes;
    std::pmr::vector<Reference> refs;
    std::pmr::map<Layer, Bounds> layers, residual;
    bool defined = false, referenced = false;
    unsigned state = 0;

    Cell(std::string_view id, std::pmr::memory_resource* memory) :
        name(id, memory), shapes(memory), refs(memory), layers(memory), residual(memory) {}
};

class File {
    struct Close { void operator()(std::FILE* p) const { if (p) std::fclose(p); } };
    struct ReleaseBytes {
        std::pmr::memory_resource* memory;
        std::size_t size = 0;
        void operator()(unsigned char* p) const { memory->deallocate(p,size,alignof(unsigned char)); }
    };
    std::unique_ptr<std::FILE, Close> file_;
    std::unique_ptr<unsigned char, ReleaseBytes> resident_;
    std::pmr::vector<unsigned char> buffer_;
    struct stat stamp_{};
    std::uint64_t start_ = 0;
    size_t count_ = 0;

public:
    File(const char* path, std::pmr::memory_resource* memory, size_t buffer_size, std::uint64_t resident_limit = 0)
        : file_(std::fopen(path, "rb")), resident_(nullptr,ReleaseBytes{memory}), buffer_(memory) {
        if (!file_ || fstat(fileno(file_.get()), &stamp_) || stamp_.st_size < 0)
            throw std::runtime_error("unable to open or stat GDS input");
        std::setvbuf(file_.get(), nullptr, _IONBF, 0);
        if (size() > buffer_size && size() <= resident_limit && size() <= SIZE_MAX) {
            resident_.get_deleter().size = std::size_t(size());
            resident_.reset(static_cast<unsigned char*>(memory->allocate(std::size_t(size()),alignof(unsigned char))));
            if (std::fread(resident_.get(),1,std::size_t(size()),file_.get()) != size())
                throw std::runtime_error("unable to read admitted GDS input");
            verify_unchanged();
        } else buffer_.resize(std::max<std::size_t>(65536, buffer_size));
    }

    std::uint64_t size() const { return stamp_.st_size; }
    bool resident() const { return bool(resident_); }
    const unsigned char* resident_data() const { return resident_.get(); }

    // The owner of the admitted memory resource transfers its allocation
    // to a result with the same lifetime accounting as other evidence.
    unsigned char* take_resident() { return resident_.release(); }

    void verify_unchanged() const {
        struct stat now{};
        if (fstat(fileno(file_.get()), &now) || now.st_size != stamp_.st_size ||
            now.st_mtim.tv_sec != stamp_.st_mtim.tv_sec || now.st_mtim.tv_nsec != stamp_.st_mtim.tv_nsec ||
            now.st_ctim.tv_sec != stamp_.st_ctim.tv_sec || now.st_ctim.tv_nsec != stamp_.st_ctim.tv_nsec)
            throw std::runtime_error("GDS input changed during comparison");
    }

    const unsigned char* read(std::uint64_t offset, std::size_t length) {
        if (offset > size() || length > size() - offset)
            throw std::runtime_error("invalid GDS record bounds");
        if (resident_) return resident_.get()+offset;
        if (length > buffer_.size()) throw std::runtime_error("invalid GDS record bounds");
        if (offset >= start_ && offset - start_ <= count_ && length <= count_ - (offset - start_))
            return buffer_.data() + (offset - start_);
        start_ = offset;
        count_ = std::min<std::uint64_t>(buffer_.size(), size() - offset);
        if (fseeko(file_.get(), static_cast<off_t>(offset), SEEK_SET) ||
            std::fread(buffer_.data(), 1, count_, file_.get()) != count_)
            throw std::runtime_error("unable to read GDS record");
        return buffer_.data();
    }
};

inline unsigned quarter_turn(const unsigned char* data) {
    std::uint64_t mantissa = 0;
    for (unsigned i = 1; i != 8; ++i) mantissa = (mantissa << 8) | data[i];
    if (!mantissa && !data[0]) return 0;
    const int shift = 4 * (int(data[0] & 127) - 64) - 56;
    if (shift >= 0 || shift <= -56 || (mantissa & ((1ull << -shift) - 1)))
        throw Unsupported("reference angle requires GDSTK normalization");
    const auto angle = unsigned((mantissa >> -shift) % 360);
    if (angle % 90) throw Unsupported("reference angle requires GDSTK normalization");
    return ((data[0] & 128) ? (360 - angle) % 360 : angle) / 90;
}

inline void orient(Placement& p, unsigned turn, bool mirror) {
    constexpr int matrix[4][4] = {{1, 0, 0, 1}, {0, -1, 1, 0}, {-1, 0, 0, -1}, {0, 1, -1, 0}};
    p.a = matrix[turn][0]; p.b = matrix[turn][1] * (mirror ? -1 : 1);
    p.c = matrix[turn][2]; p.d = matrix[turn][3] * (mirror ? -1 : 1);
}

class Source {
    std::pmr::memory_resource* memory_;
    std::pmr::map<std::pmr::string, unsigned, std::less<>> names_;

    unsigned intern(std::string_view name) {
        if (name.empty()) throw std::runtime_error("GDS cell name is empty");
        const auto it = names_.find(name);
        if (it != names_.end()) return it->second;
        if (cells.size() >= UINT32_MAX) throw std::range_error("too many GDS cells");
        const unsigned i = unsigned(cells.size());
        names_.emplace(std::pmr::string(name, memory_), i);
        cells.emplace_back(name, memory_);
        return i;
    }

    void scan(const Layer* selected, unsigned count) {
        Reference reference;
        unsigned cell = UINT32_MAX, kind = 0, turn = 0;
        bool reflect = false, in_cell = false, ended = false;
        unsigned layer = 0, datatype = 0, transform_records = 0;
        std::uint64_t offset = 0, xy_offset = 0;
        unsigned vertices = 0;
        for (; offset < file.size();) {
            const auto* header = file.read(offset, 4);
            const unsigned length = u16(header), type = header[2], data_type = header[3];
            if (length < 4 || length % 2 || length > file.size() - offset)
                throw std::runtime_error("invalid GDS record length");
            const auto position = offset + 4;
            const auto size = length - 4;
            const auto* p = file.read(position, size);
            offset += length;
            const auto name = [&]() {
                std::string_view value(reinterpret_cast<const char*>(p), size);
                while (!value.empty() && !value.back()) value.remove_suffix(1);
                return value;
            };
            const auto exact = [&](unsigned n, unsigned tag) {
                if (size != n || data_type != tag) throw std::runtime_error("invalid GDS record payload");
            };
            switch (type) {
            case 0x04: // ENDLIB
                ended = true;
                if (in_cell || kind) throw std::runtime_error("unclosed GDS structure");
                if (offset != file.size()) throw Unsupported("trailing GDS records require GDSTK normalization");
                break;
            case 0x05: // BGNSTR
                if (in_cell) throw std::runtime_error("nested GDS structure definition");
                in_cell = true;
                cell = UINT32_MAX;
                break;
            case 0x06: // STRNAME
                if (!in_cell || cell != UINT32_MAX) throw std::runtime_error("invalid GDS structure name");
                cell = intern(name());
                if (cells[cell].defined) throw Unsupported("duplicate GDS structure name");
                cells[cell].defined = true;
                break;
            case 0x07: // ENDSTR
                if (cell == UINT32_MAX || kind) throw std::runtime_error("invalid end of GDS structure");
                cell = UINT32_MAX;
                in_cell = false;
                break;
            case 0x09: // PATH
                throw Unsupported("PATH requires GDSTK normalization");
            case 0x08: case 0x0a: case 0x0b: case 0x0c: case 0x2d: // BOUNDARY, SREF, AREF, TEXT, BOX
                if (kind || cell == UINT32_MAX) throw std::runtime_error("invalid GDS element position");
                kind = type;
                layer = datatype = vertices = turn = transform_records = 0;
                reflect = false;
                reference = {};
                break;
            case 0x0d:
                if (kind == 0x08 || kind == 0x2d) { exact(2, 2); layer = u16(p); }
                break;
            case 0x0e: case 0x2e:
                if (kind == 0x08 || kind == 0x2d) { exact(2, 2); datatype = u16(p); }
                break;
            case 0x10:
                if (data_type != 3 || size % 8 || vertices) throw std::runtime_error("invalid GDS XY payload");
                xy_offset = position;
                vertices = size / 8;
                break;
            case 0x12:
                if (kind == 0x0a || kind == 0x0b) reference.child = intern(name());
                break;
            case 0x13:
                if (kind == 0x0b) {
                    exact(4, 2);
                    reference.columns = u16(p);
                    reference.rows = u16(p + 2);
                    if (!reference.columns || !reference.rows || reference.columns > 32767 || reference.rows > 32767)
                        throw std::runtime_error("invalid GDS repetition");
                }
                break;
            case 0x1a: case 0x1b: case 0x1c:
                if (kind == 0x0a || kind == 0x0b) {
                    const unsigned bit = 1u << (type - 0x1a);
                    if (transform_records & bit) throw std::runtime_error("duplicate GDS transform record");
                    transform_records |= bit;
                    if (type == 0x1a) {
                        exact(2, 1);
                        if (u16(p) & 0x7fff) throw Unsupported("absolute reference transform requires GDSTK normalization");
                        reflect = bool(u16(p) & 0x8000);
                    } else {
                        exact(8, 5);
                        if (type == 0x1c) turn = quarter_turn(p);
                        else {
                            constexpr unsigned char one[] = {0x41, 0x10, 0, 0, 0, 0, 0, 0};
                            if (std::memcmp(p, one, sizeof(one)))
                                throw Unsupported("reference magnification requires GDSTK normalization");
                        }
                    }
                }
                break;
            case 0x11: // ENDEL
                if (!kind || cell == UINT32_MAX) throw std::runtime_error("invalid end of GDS element");
                if (kind == 0x08 || kind == 0x2d) {
                    const Layer key = (layer << 16) | datatype;
                    if (count && !std::binary_search(selected, selected + count, key)) { kind = 0; break; }
                    if (vertices < 4) throw Unsupported("short boundary requires GDSTK normalization");
                    const auto* points = file.read(xy_offset, 8ull * vertices);
                    const auto first = xy(points);
                    if (!(first == xy(points + 8ull * (vertices - 1))))
                        throw Unsupported("unclosed boundary requires GDSTK normalization");
                    auto previous = first;
                    LocalBox bounds{int(first.x), int(first.y), int(first.x), int(first.y)};
                    unsigned kept = 1;
                    for (unsigned j = 1; j < vertices; ++j) {
                        const auto q = xy(points + 8ull * j);
                        if (q == previous) continue;
                        previous = q;
                        ++kept;
                        bounds = {std::min(bounds.x0, int(q.x)), std::min(bounds.y0, int(q.y)),
                                  std::max(bounds.x1, int(q.x)), std::max(bounds.y1, int(q.y))};
                    }
                    if (kept > 1) --kept;
                    cells[cell].shapes.push_back({xy_offset, bounds, key, std::uint16_t(vertices), std::uint16_t(kept)});
                } else if (kind == 0x0a || kind == 0x0b) {
                    if (reference.child == UINT32_MAX || vertices != (kind == 0x0a ? 1u : 3u))
                        throw std::runtime_error("invalid GDS reference");
                    const auto* points = file.read(xy_offset, 8ull * vertices);
                    reference.local.shift = xy(points);
                    orient(reference.local, turn, reflect);
                    if (kind == 0x0b) {
                        const auto pitch = [&](Point end, unsigned n) {
                            const auto dx = end.x - reference.local.shift.x, dy = end.y - reference.local.shift.y;
                            if (dx % n || dy % n) throw Unsupported("fractional array pitch requires GDSTK normalization");
                            return Point{dx / n, dy / n};
                        };
                        reference.dc = pitch(xy(points + 8), reference.columns);
                        reference.dr = pitch(xy(points + 16), reference.rows);
                    }
                    cells[reference.child].referenced = true;
                    cells[cell].refs.push_back(reference);
                }
                kind = 0;
                break;
            case 0x00: case 0x01: case 0x02: case 0x03: case 0x16: case 0x17: case 0x19:
            case 0x26: case 0x2b: case 0x2c: case 0x2f:
                break;
            default:
                throw Unsupported("GDS record type requires GDSTK normalization");
            }
        }
        if (!ended) throw std::runtime_error("GDS input missing ENDLIB");
    }

    void summarize(unsigned id, bool residual_only, unsigned depth) {
        if (depth >= 1024) throw std::range_error("GDS hierarchy depth exceeds reader limit");
        auto& cell = cells[id];
        if (!cell.defined) throw std::runtime_error("GDS reference has no target cell");
        if (cell.state == 1) throw std::runtime_error("GDS hierarchy contains a reference cycle");
        if (cell.state == 2) return;
        cell.state = 1;
        auto& summaries = residual_only ? cell.residual : cell.layers;
        Bounds* run = nullptr;
        Layer layer = 0;
        for (const auto& shape : cell.shapes) {
            if (residual_only && shape.paired) continue;
            if (!run || shape.layer != layer) run = &summaries[layer = shape.layer];
            run->add(widen(shape.box), 1, shape.points);
        }
        for (const auto& ref : cell.refs) {
            summarize(ref.child, residual_only, depth + 1);
            const auto& child = cells[ref.child];
            for (const auto& [layer, range] : (residual_only && ref.paired ? child.residual : child.layers)) {
                auto box = ref.at(0, 0).bounds(range.box);
                box = unite(box, ref.at(0, ref.rows - 1).bounds(range.box));
                box = unite(box, ref.at(ref.columns - 1, 0).bounds(range.box));
                box = unite(box, ref.at(ref.columns - 1, ref.rows - 1).bounds(range.box));
                const auto copies = std::uint64_t(ref.columns) * ref.rows;
                summaries[layer].add(box, times(range.polygons, copies), times(range.vertices, copies));
            }
        }
        cell.state = 2;
    }

    template<class Query, class Emit>
    void visit_repeated(unsigned id, Placement outer, Layer layer, bool residual, const Query& query, const Emit& emit,
                        const Reference** chain, unsigned depth) {
        const auto& cell = cells[id];
        const auto& ranges = residual ? cell.residual : cell.layers;
        if (!ranges.count(layer)) return;
        const auto instances = [&](const auto& self, unsigned level, Placement place, const Shape& shape) -> void {
            if (!level) {
                const auto world = outer.compose(place);
                const auto box = world.bounds(widen(shape.box));
                if (query(box)) emit(shape, world, box);
                return;
            }
            const auto& ref = *chain[level - 1];
            for (unsigned col = 0; col < ref.columns; ++col)
                for (unsigned row = 0; row < ref.rows; ++row)
                    self(self, level - 1, ref.at(col, row).compose(place), shape);
        };
        for (const auto& shape : cell.shapes)
            if (shape.layer == layer && (!residual || !shape.paired)) instances(instances, depth, {}, shape);
        for (const auto& ref : cell.refs) {
            chain[depth] = &ref;
            visit_repeated(ref.child, outer, layer, residual && ref.paired, query, emit, chain, depth + 1);
        }
    }

public:
    File file;
    std::pmr::vector<Cell> cells;

    Source(const char* path, const Layer* selected, unsigned count, std::pmr::memory_resource* memory,
           size_t io_buffer, std::uint64_t resident_limit = 0)
        : memory_(memory), names_(memory), file(path, memory, io_buffer, resident_limit), cells(memory) {
        scan(selected, count);
    }

    unsigned select_top(std::string_view requested) const {
        if (!requested.empty()) {
            const auto it = names_.find(requested);
            if (it == names_.end() || !cells[it->second].defined) throw std::runtime_error("requested GDS top not found");
            return it->second;
        }
        unsigned top = UINT32_MAX;
        for (unsigned i = 0; i < cells.size(); ++i) {
            if (!cells[i].defined || cells[i].referenced) continue;
            if (top != UINT32_MAX) throw std::runtime_error("expected exactly one GDS top cell");
            top = i;
        }
        if (top == UINT32_MAX) throw std::runtime_error("no GDS top cell");
        return top;
    }

    void summarize(unsigned top, bool residual = false) {
        for (auto& cell : cells) cell.state = 0;
        summarize(top, residual, 0);
        if (!residual) {
            constexpr std::int64_t limit = 1ll << 40;
            for (const auto& [_, b] : cells[top].layers)
                if (b.box.x0 < -limit || b.box.x1 > limit || b.box.y0 < -limit || b.box.y1 > limit)
                    throw Unsupported("wide transformed DBU requires GDSTK normalization");
        }
    }

    template<class Query, class Emit>
    void visit(unsigned id, Placement place, Layer layer, bool residual, const Query& query, const Emit& emit) {
        const auto& cell = cells[id];
        const auto& ranges = residual ? cell.residual : cell.layers;
        const auto range = ranges.find(layer);
        if (range == ranges.end() || !query(place.bounds(range->second.box))) return;
        for (const auto& shape : cell.shapes) {
            if (shape.layer != layer || (residual && shape.paired)) continue;
            const auto box = place.bounds(widen(shape.box));
            if (query(box)) emit(shape, place, box);
        }
        for (const auto& ref : cell.refs) {
            const bool child_residual = residual && ref.paired;
            const auto& child_ranges = child_residual ? cells[ref.child].residual : cells[ref.child].layers;
            const auto found = child_ranges.find(layer);
            if (found == child_ranges.end()) continue;
            if (ref.columns == 1 && ref.rows == 1) {
                visit(ref.child, place.compose(ref.local), layer, child_residual, query, emit);
                continue;
            }
            auto box = ref.at(0, 0).bounds(found->second.box);
            box = unite(box, ref.at(ref.columns - 1, 0).bounds(found->second.box));
            box = unite(box, ref.at(0, ref.rows - 1).bounds(found->second.box));
            box = unite(box, ref.at(ref.columns - 1, ref.rows - 1).bounds(found->second.box));
            if (!query(place.bounds(box))) continue;
            // GDSTK orders a child's polygons before the copies of each
            // polygon. Preserve that order without allocating any copy list.
            const Reference* chain[1024] = {&ref};
            visit_repeated(ref.child, place, layer, child_residual, query, emit, chain, 1);
        }
    }
};

}  // namespace gdsdiff::hierarchical_input
