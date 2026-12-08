#pragma once

#include <deque>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>

#include "geometry_cycle.hpp"
#include "cuda_exact_artifacts.hpp"
#include "rational_inventory_snapshot.hpp"

namespace gdsdiff::cuda_exact {

struct EvidenceSpan {
    std::uint64_t start, vertices, area_low, area_high;
    unsigned rows;
    Box bounds;
};

struct EvidencePreview {
    std::uint64_t start, low, high;
    unsigned vertices, ordinal;
};

inline bool index_geometry_spill(int fd, unsigned rows, unsigned vertices, unsigned largest,
                                 unsigned layers, bool classified, EvidenceSpan* spans,
                                 EvidencePreview* preview, unsigned preview_count) {
    struct stat state{};
    const auto expected = std::uint64_t(rows) * sizeof(GeometryRow) + std::uint64_t(vertices) * sizeof(Point);
    if (fstat(fd, &state) || state.st_size < 0 || std::uint64_t(state.st_size) != expected)
        throw std::runtime_error("geometry spill does not match its complete counts");
    std::vector<unsigned char> buffer(256u << 10);
    std::uint64_t at = 0, base = 0, cached = 0;
    const auto kinds = classified ? 4u : 2u, first_kind = classified ? 2u : 0u;
    std::uint64_t previous = UINT64_MAX;
    for (unsigned i = 0; i < rows; ++i) {
        GeometryRow row;
        if (at - base + sizeof(row) > cached) {
            const auto n = pread(fd, buffer.data(), buffer.size(), off_t(at));
            if (n < std::int64_t(sizeof(row))) throw std::runtime_error("truncated geometry spill header");
            base = at;
            cached = n;
        }
        std::memcpy(&row, buffer.data() + (at - base), sizeof(row));
        if (row.task >= layers || row.kind < first_kind || row.kind >= first_kind + kinds)
            throw std::runtime_error("invalid task in CUDA geometry spill");
        if (!row.vertex_count || row.vertex_count > largest || row.vertex_count > vertices || row.vertex_offset)
            throw std::runtime_error("invalid geometry spill row");
        const auto slot = std::uint64_t(row.task) * kinds + row.kind - first_kind;
        auto& span = spans[slot];
        if (slot != previous) {
            if (span.rows) throw std::runtime_error("disordered task in CUDA geometry spill");
            previous = slot;
            span.start = at;
        }
        const auto low = span.area_low + row.twice_area_low;
        const auto carry = unsigned(low < span.area_low);
        // Unusually wide cumulative areas can still use Python integers.
        if (row.twice_area_high < 0 || UINT64_MAX - span.area_high < std::uint64_t(row.twice_area_high) + carry)
            return false;
        span.area_low = low;
        span.area_high += std::uint64_t(row.twice_area_high) + carry;
        const auto b = span.bounds;
        span.bounds = span.rows ? Box{std::min(b.x0, row.box.x0), std::min(b.y0, row.box.y0),
                                     std::max(b.x1, row.box.x1), std::max(b.y1, row.box.y1)} : row.box;
        ++span.rows;
        span.vertices += row.vertex_count;
        if (classified && preview_count) {
            const EvidencePreview sample{at, row.twice_area_low, std::uint64_t(row.twice_area_high),
                                         row.vertex_count, i + 1};
            const auto larger = [](const EvidencePreview& a, const EvidencePreview& b) {
                if (!b.ordinal || a.high != b.high) return !b.ordinal || a.high > b.high;
                return a.low > b.low;
            };
            auto& direction = preview[preview_count + (row.kind & 1)];
            if (larger(sample, direction)) direction = sample;
            // Input order is already the display tie order.
            if (larger(sample, preview[preview_count - 1])) {
                unsigned j = preview_count - 1;
                while (j && larger(sample, preview[j - 1])) {
                    preview[j] = preview[j - 1];
                    --j;
                }
                preview[j] = sample;
            }
        }
        at += sizeof(row) + std::uint64_t(row.vertex_count) * sizeof(Point);
        vertices -= row.vertex_count;
    }
    if (vertices || at != expected) throw std::runtime_error("geometry spill does not match its complete counts");
    return true;
}

inline void render_long_coverage(const GeometryRow& row, const unsigned* layers, unsigned id, FILE* input,
                                std::ofstream& output) {
    const auto start = ftello(input);
    if (start < 0) throw std::runtime_error("cannot locate large coverage contour");
    const auto render_vertices = [&](auto write) {
        std::array<Point, 2048> batch;
        std::string text;
        text.reserve(44 * batch.size());
        for (unsigned first = 0; first < row.vertex_count;) {
            const auto n = std::min(unsigned(batch.size()), row.vertex_count - first);
            if (std::fread(batch.data(), sizeof(Point), n, input) != n)
                throw std::runtime_error("truncated large coverage contour");
            text.clear();
            if (!first) text += '[';
            for (unsigned i = 0; i < n; ++i) {
                if (first || i) text += ',';
                text += '['; artifacts::number(text, batch[i].x);
                text += ','; artifacts::number(text, batch[i].y); text += ']';
            }
            first += n;
            if (first == row.vertex_count) text += ']';
            write(text);
        }
    };
    artifacts::StreamingSha256 hash;
    render_vertices([&](std::string_view text) { hash.update(text); });
    if (fseeko(input, start, SEEK_SET)) throw std::runtime_error("cannot rewind large coverage contour");
    std::string head, bbox, area;
    artifacts::bbox(bbox, row.box);
    artifacts::area(area, row);
    artifacts::json_row_header(head, row, layers, id, true, hash.finish(), bbox, area);
    output << head;
    render_vertices([&](const std::string& text) { output.write(text.data(), text.size()); });
    output << "}\n";
}

// An equal canonical group can contain many occurrences of the same raw
// cycles. The cycle start and sense identify a raw ordering within the
// group. Store only their last sidecar IDs; replay the group from disk.
inline void render_spill(int fd, const unsigned* layers, unsigned preview, const char* md_path, const char* json_path,
                         bool coverage = false, unsigned concurrency = 8, unsigned expected = 0, bool direct_ids = false,
                         const RationalInventorySnapshot* snapshots = nullptr) {
    struct Item {
        GeometryRow row{};
        std::vector<Point> points;
        bool read(FILE* f, bool coverage = false, const RationalInventorySnapshot* snapshots = nullptr) {
            const auto n = std::fread(&row, 1, sizeof(row), f);
            if (!n && std::feof(f) && !std::ferror(f)) return false;
            if (n != sizeof(row) || !row.vertex_count || row.vertex_count > (coverage ? unsigned(INT_MAX) : 8191u))
                throw std::runtime_error("invalid inventory spill row");
            if (coverage && row.vertex_count > 8191) return true;
            points.resize(row.vertex_count);
            if (row.vertex_offset == UINT_MAX) {
                RationalInventoryReference ref{};
                if (!snapshots || row.kind > 1 || std::fread(&ref,sizeof(ref),1,f) != 1)
                    throw std::runtime_error("invalid staged rational inventory reference");
                const auto& source = snapshots[row.kind];
                if (!source.data || ref.raw < 2 || ref.raw > 8191 || ref.orientation > 7 ||
                    ref.x < -(1ll<<41) || ref.x > (1ll<<41) || ref.y < -(1ll<<41) || ref.y > (1ll<<41) ||
                    ref.offset > source.size || 8ull*ref.raw > source.size-ref.offset)
                    throw std::runtime_error("rational inventory reference exceeds its immutable source bytes");
                const auto* raw = source.data+ref.offset;
                const auto i32 = [](const unsigned char* p) {
                    return std::int32_t((std::uint32_t(p[0])<<24)|(std::uint32_t(p[1])<<16)|(std::uint32_t(p[2])<<8)|p[3]);
                };
                const auto xy = [&](const unsigned char* p) { return Point{i32(p),i32(p+4)}; };
                auto prior = xy(raw);
                unsigned i = 0;
                const auto append = [&](Point p) {
                    if (i == row.vertex_count) throw std::runtime_error("too many vertices in rational inventory reference");
                    if (ref.orientation&1) std::swap(p.x,p.y);
                    const auto x = ref.x+((ref.orientation&2) ? -p.x : p.x);
                    const auto y = ref.y+((ref.orientation&4) ? -p.y : p.y);
                    if (x < row.box.x0 || x > row.box.x1 || y < row.box.y0 || y > row.box.y1)
                        throw std::runtime_error("rational inventory vertex exceeds the verified source bounds");
                    points[i++] = {x,y};
                };
                for (unsigned j = 1; j < ref.raw; ++j) {
                    const auto p = xy(raw+8ull*j);
                    if (p.x == prior.x && p.y == prior.y) continue;
                    append(prior);
                    prior = p;
                }
                if (!i) append(prior);
                if (i != row.vertex_count) throw std::runtime_error("incomplete rational inventory reference");
            } else if (std::fread(points.data(), sizeof(Point), points.size(), f) != points.size())
                throw std::runtime_error("truncated inventory spill");
            return true;
        }
    };
    struct Batch {
        std::vector<GeometryRow> rows;
        std::vector<Point> points;
        std::vector<unsigned> ids;
        unsigned first = 0;
    };
    const auto workers = std::min(concurrency, std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    const unsigned row_limit = workers ? 2048 : 1, point_limit = workers ? 32768 : 8191;
    std::vector<char> read_buffer(1u << 20);
    const int copy = dup(fd);
    if (copy < 0) throw std::runtime_error("cannot open inventory spill");
    std::unique_ptr<FILE, int(*)(FILE*)> input(fdopen(copy, "rb"), std::fclose);
    if (!input) { close(copy); throw std::runtime_error("cannot read inventory spill"); }
    auto* f = input.get();
    std::setvbuf(f, read_buffer.data(), _IOFBF, read_buffer.size());
    const auto seek = [&](auto offset) {
        if (offset < 0 || fseeko(f, offset, SEEK_SET)) throw std::runtime_error("unable to seek inventory spill");
    };
    seek(0);
    std::ofstream md, json(json_path, std::ios::binary | std::ios::app);
    md.exceptions(std::ios::failbit | std::ios::badbit);
    json.exceptions(std::ios::failbit | std::ios::badbit);
    if (!coverage) md.open(md_path, std::ios::binary | std::ios::app);
    Batch batch;
    std::deque<std::future<artifacts::Block>> pending;
    const auto write = [&](const artifacts::Block& block) {
        if (!coverage) md.write(block.markdown.data(), block.markdown.size());
        json.write(block.jsonl.data(), block.jsonl.size());
    };
    const auto drain = [&] {
        write(pending.front().get());
        pending.pop_front();
    };
    const auto flush = [&] {
        if (batch.rows.empty()) return;
        auto render = [part = std::move(batch), layers, preview, coverage] {
            return artifacts::render(part.rows.data(), part.points.data(), layers, part.ids.data(),
                                     0, unsigned(part.rows.size()), preview, part.first, coverage);
        };
        if (workers <= 1) write(render());
        else {
            if (pending.size() >= workers) drain();
            pending.push_back(std::async(std::launch::async | std::launch::deferred, std::move(render)));
        }
        batch = {};
    };
    Item current, next;
    unsigned ordinal = 0;
    const auto emit = [&](const Item& item, unsigned ref) {
        if (batch.rows.size() == row_limit || batch.points.size() + item.points.size() > point_limit) flush();
        if (batch.rows.empty()) batch.first = ordinal;
        auto row = item.row;
        row.vertex_offset = unsigned(batch.points.size());
        batch.rows.push_back(row);
        batch.points.insert(batch.points.end(), item.points.begin(), item.points.end());
        batch.ids.push_back(ref);
        ++ordinal;
    };
    bool valid = current.read(f,coverage,snapshots);
    while (valid) {
        if (direct_ids) {
            emit(current,ordinal+1);
            valid = current.read(f,false,snapshots);
            continue;
        }
        if (coverage) {
            if (current.row.vertex_count <= 8191) emit(current, 0);
            else {
                // Preserve file order before hashing and writing a long
                // contour in fixed-size chunks.
                flush();
                while (!pending.empty()) drain();
                render_long_coverage(current.row, layers, ++ordinal, f, json);
            }
            valid = current.read(f, true);
            continue;
        }
        bool more = next.read(f);
        const auto equal = [&] { return more && !inventory_order(current.row, current.points.data(), next.row, next.points.data()); };
        if (equal()) {
            // Duplicate anchors can cross batch boundaries. Find the last
            // raw cycle ID for the complete group before queuing any of it.
            const auto after_first = ftello(f) - off_t(sizeof(GeometryRow) + next.points.size() * sizeof(Point));
            std::map<unsigned, unsigned> ids;
            const auto key = [](const Item& row) { return canonical_cycle({row.points.data(), row.row.vertex_count}); };
            unsigned count = 1;
            ids[key(current)] = ordinal + 1;
            do {
                ids[key(next)] = ordinal + ++count;
                more = next.read(f);
            } while (equal());
            const auto resume = ftello(f);
            seek(after_first);
            emit(current, ids.at(key(current)));
            for (unsigned i = 1; i < count; ++i) {
                if (!current.read(f)) throw std::runtime_error("incomplete duplicate inventory group");
                emit(current, ids.at(key(current)));
            }
            seek(resume);
        } else emit(current, ordinal + 1);
        std::swap(current, next);
        valid = more;
    }
    if (expected && ordinal != expected) throw std::runtime_error("geometry spill does not match its complete row count");
    flush();
    while (!pending.empty()) drain();
    if (!coverage) md.close();
    json.close();
}

}  // namespace gdsdiff::cuda_exact
