#pragma once

#include "../gds_hierarchical_input.hpp"
#include "cuda_rational_layer.hpp"
#include <functional>
#include <future>
#include <unistd.h>

// Included after the resident comparison primitives in cuda_exact.cu.
namespace gdsdiff::cuda_exact {
namespace hierarchy = hierarchical_input;

struct LayerInventory {
    std::uint64_t old_count, old_vertices, new_count, new_vertices;
    unsigned key;
    std::uint64_t changed[2]{}, area_low[2]{}, area_high[2]{};
};

struct FileResult {
    ResidentResult geometry;
    LayerInventory* layers;
    char* old_top;
    char* new_top;
    unsigned layer_count;
    double ingest_s;
    int spill_fd_plus_one;
    unsigned largest_spilled_row;
    std::uint64_t inventory_spill_peak, spill_peak;
    int geometry_fd_plus_one[3];
    unsigned geometry_largest[3];
};

struct PairRange {
    unsigned first, count;
};

struct ArchivePair {
    unsigned before, after, words;
};

__global__ void prove_raw_pairs(const std::uint64_t* before, const std::uint64_t* after, const PairRange* ranges,
                                unsigned count, unsigned char* equal) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto span = ranges[i];
    bool match = true;
    for (unsigned k = span.first; match && k < span.first + span.count; ++k) match = before[k] == after[k];
    equal[i] = match;
}

__global__ void prove_archive_pairs(RationalRawDeviceInput archive, const ArchivePair* ranges,
                                   unsigned count, unsigned char* equal) {
    // XY payloads start on two-byte boundaries. Compare the bytes directly,
    // without copying each candidate into another pair of staging buffers.
    constexpr unsigned lanes = 8;
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x, i = thread / lanes;
    if (i >= count) return;
    const unsigned lane = thread % lanes;
    const auto span = ranges[i];
    const auto* before = reinterpret_cast<const std::uint16_t*>(archive.data[0] + span.before);
    const auto* after = reinterpret_cast<const std::uint16_t*>(archive.data[1] + span.after);
    bool match = true;
    for (unsigned j = lane; match && j < span.words; j += lanes) match = before[j] == after[j];
    const unsigned mask = 0xffu << (threadIdx.x % 32 - lane);
    const bool all = __all_sync(mask, match);
    if (!lane) equal[i] = all;
}

bool align_placements(hierarchy::Source& old, hierarchy::Source& latest, unsigned a, unsigned b,
                      std::pmr::vector<unsigned>& left, std::pmr::vector<unsigned>& right) {
    if (left[a] != UINT32_MAX || right[b] != UINT32_MAX) return left[a] == b && right[b] == a;
    left[a] = b;
    right[b] = a;
    auto& ar = old.cells[a].refs;
    auto& br = latest.cells[b].refs;
    for (size_t i = 0; i < std::min(ar.size(), br.size()); ++i) {
        if (ar[i].same_placements(br[i]) && align_placements(old, latest, ar[i].child, br[i].child, left, right))
            ar[i].paired = br[i].paired = true;
    }
    // Reordered references can still be proven. Never pair two occurrences
    // against one, even if the template is shared elsewhere in the tree.
    const auto key = [](const hierarchy::Reference& r, const hierarchy::Source& s) {
        const auto& p = r.local;
        return std::make_tuple(std::string_view(s.cells[r.child].name), p.a,p.b,p.c,p.d,p.shift.x,p.shift.y,
                               r.dc.x,r.dc.y,r.dr.x,r.dr.y,r.columns,r.rows);
    };
    std::pmr::multimap<decltype(key(hierarchy::Reference{}, old)), size_t> rest(host_allocator());
    for (size_t i = 0; i < br.size(); ++i) if (!br[i].paired) rest.emplace(key(br[i], latest), i);
    for (auto& r : ar) if (!r.paired) {
        const auto it = rest.find(key(r, old));
        if (it == rest.end()) continue;
        auto& s = br[it->second];
        if (align_placements(old, latest, r.child, s.child, left, right)) r.paired = s.paired = true;
        rest.erase(it);
    }
    return true;
}

bool raw_candidate(const hierarchy::Shape& a, const hierarchy::Shape& b) {
    return a.layer == b.layer && a.raw_count == b.raw_count &&
        a.box.x0 == b.box.x0 && a.box.y0 == b.box.y0 && a.box.x1 == b.box.x1 && a.box.y1 == b.box.y1;
}

void prove_aligned(hierarchy::Source& old, hierarchy::Source& latest, unsigned old_top, unsigned new_top,
                   ResidentStats& stats, const RationalRawDeviceInput* archive) {
    auto* mem = host_allocator();
    std::pmr::vector<unsigned> a(old.cells.size(), UINT32_MAX, mem), b(latest.cells.size(), UINT32_MAX, mem);
    if (!align_placements(old, latest, old_top, new_top, a, b)) return;
    const auto available = std::min(host_budget->remaining() / 5, device_budget->remaining() / 3);
    if (available < 128 * 1024) return;
    const auto small_pair = old.file.size() + latest.file.size() <= (16ull << 20);
    const size_t capacity = std::min<std::uint64_t>(small_pair ? 192 * 1024 : 1024 * 1024, available) / sizeof(std::uint64_t);
    const unsigned pair_limit = archive ? std::min<std::uint64_t>(available / 32, 65536) :
                                          std::min<size_t>(capacity / 4, 32768);
    const auto staged = archive ? 0 : capacity;
    std::pmr::vector<std::uint64_t> before(staged, mem), after(staged, mem);
    std::pmr::vector<PairRange> ranges(mem);
    std::pmr::vector<ArchivePair> archived(mem);
    std::pmr::vector<std::pair<hierarchy::Shape*, hierarchy::Shape*>> shapes(mem);
    std::pmr::vector<unsigned char> equal(pair_limit, mem);
    if (archive) archived.reserve(pair_limit);
    else ranges.reserve(pair_limit);
    shapes.reserve(pair_limit);
    DeviceBuffer<std::uint64_t> d_before(staged), d_after(staged);
    DeviceBuffer<PairRange> d_ranges(archive ? 0 : pair_limit);
    DeviceBuffer<ArchivePair> d_archived(archive ? pair_limit : 0);
    DeviceBuffer<unsigned char> d_equal(pair_limit);
    size_t words = 0;
    const auto flush = [&]() {
        if (shapes.empty()) return;
        const auto n = unsigned(shapes.size());
        if (archive) {
            d_archived.upload(archived.data(),n);
            prove_archive_pairs<<<blocks(n*8),256>>>(*archive,d_archived.get(),n,d_equal.get());
            stats.input_bytes += n*sizeof(ArchivePair);
        } else {
            d_before.upload(before.data(), words);
            d_after.upload(after.data(), words);
            d_ranges.upload(ranges.data(), n);
            prove_raw_pairs<<<blocks(n), 256>>>(d_before.get(),d_after.get(),d_ranges.get(),n,d_equal.get());
            stats.input_bytes += 2*words*sizeof(std::uint64_t)+n*sizeof(PairRange);
        }
        d_equal.download(equal.data(), n);
        ++stats.proof_batches;
        for (size_t i = 0; i < shapes.size(); ++i) {
            if (!equal[i]) continue;
            shapes[i].first->paired = shapes[i].second->paired = true;
            ++stats.paired_shapes;
        }
        words = 0;
        ranges.clear();
        archived.clear();
        shapes.clear();
    };
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == UINT32_MAX) continue;
        auto& left = old.cells[i].shapes;
        auto& right = latest.cells[a[i]].shapes;
        if ((!left.empty() && !right.empty()) || std::any_of(old.cells[i].refs.begin(),old.cells[i].refs.end(),
                                                             [](const auto& r){return r.paired;}))
            ++stats.paired_cells;
        size_t x = 0, y = 0;
        while (x < left.size() && y < right.size()) {
            if (!raw_candidate(left[x], right[y])) {
                // Ordered pairing is an optimization, not proof that either
                // of the unmatched records belongs to the inventory delta.
                constexpr size_t lookahead = 8;
                size_t skip = 1;
                for (; skip <= lookahead; ++skip) {
                    if (y + skip < right.size() && raw_candidate(left[x], right[y + skip])) { y += skip; break; }
                    if (x + skip < left.size() && raw_candidate(left[x + skip], right[y])) { x += skip; break; }
                }
                if (skip > lookahead) { ++x; ++y; }
                continue;
            }
            auto& p = left[x++];
            auto& q = right[y++];
            if (!archive && p.raw_count > capacity) continue;
            if (shapes.size() == pair_limit || (!archive && words+p.raw_count > capacity)) flush();
            if (archive) archived.push_back({unsigned(p.offset),unsigned(q.offset),4u*p.raw_count});
            else {
                const auto bytes = size_t(p.raw_count) * sizeof(std::uint64_t);
                std::memcpy(before.data() + words, old.file.read(p.offset, bytes), bytes);
                std::memcpy(after.data() + words, latest.file.read(q.offset, bytes), bytes);
                ranges.push_back({unsigned(words), p.raw_count});
                words += p.raw_count;
            }
            shapes.emplace_back(&p, &q);
        }
    }
    flush();
}

Box device_box(hierarchy::Box box) { return {box.x0, box.y0, box.x1, box.y1}; }
hierarchy::Box source_box(Box box) { return {box.x0, box.y0, box.x1, box.y1}; }

struct PackedLayer {
    std::pmr::vector<Point> points{host_allocator()};
    std::pmr::vector<std::uint64_t> offsets{host_allocator()};
    std::pmr::vector<unsigned> layers{host_allocator()};
    std::pmr::vector<Box> boxes{host_allocator()};
    unsigned map = 0;

    static std::uint64_t bytes(std::uint64_t count, std::uint64_t vertices) {
        return hierarchy::plus(sizeof(std::uint64_t), hierarchy::plus(
            hierarchy::times(count, sizeof(std::uint64_t) + sizeof(unsigned) + sizeof(Box)),
            hierarchy::times(vertices, sizeof(Point))));
    }

    void reserve(std::uint64_t count, std::uint64_t vertices) {
        if (count > INT_MAX || vertices > INT_MAX) throw std::range_error("bounded layer exceeds packed DBU batch range");
        host_budget->admit(bytes(count, vertices));
        points.reserve(vertices);
        offsets.reserve(count + 1);
        layers.reserve(count);
        boxes.reserve(count);
        offsets.push_back(0);
    }

    void append(hierarchy::Source& source, const hierarchy::Shape& shape, hierarchy::Placement place, hierarchy::Box box) {
        const auto* raw = source.file.read(shape.offset, 8ull * shape.raw_count);
        auto previous = hierarchy::xy(raw);
        const auto first = points.size();
        const auto add = [&](hierarchy::Point value) {
            const auto q = place.apply(value);
            points.push_back({q.x, q.y});
        };
        for (unsigned j = 1; j < shape.raw_count; ++j) {
            const auto p = hierarchy::xy(raw + 8ull * j);
            if (p == previous) continue;
            add(previous);
            previous = p;
        }
        if (points.size() == first) add(previous);
        if (points.size() - first != shape.points) throw std::runtime_error("native GDS record changed during materialization");
        offsets.push_back(points.size());
        layers.push_back(0);
        boxes.push_back(device_box(box));
    }

    PolygonInput input() const {
        return {points.data(), offsets.data(), layers.data(), boxes.data(), &map, unsigned(boxes.size()), 1, points.size()};
    }

    void append_points(const std::pmr::vector<Point>& path, Box box) {
        points.insert(points.end(), path.begin(), path.end());
        offsets.push_back(points.size());
        layers.push_back(0);
        boxes.push_back(box);
    }

    void clear() {
        points.clear();
        offsets.resize(1);
        offsets[0] = 0;
        layers.clear();
        boxes.clear();
    }
};

struct AllBoxes { bool operator()(hierarchy::Box) const { return true; } };

class WindowIndex {
    std::pmr::vector<hierarchy::Bounds> tree_{host_allocator()};
    unsigned leaves_ = 1;

    template<class Hit>
    bool visit(unsigned node, hierarchy::Box box, const Hit& hit) const {
        const auto& entry = tree_[node];
        if (!entry.polygons || !hierarchy::touches(box, entry.box)) return true;
        if (node >= leaves_) return hit(node - leaves_);
        return visit(node * 2, box, hit) && visit(node * 2 + 1, box, hit);
    }

    bool any(unsigned node, hierarchy::Box box) const {
        const auto& entry = tree_[node];
        if (!entry.polygons || !hierarchy::touches(box, entry.box)) return false;
        return node >= leaves_ || any(node * 2, box) || any(node * 2 + 1, box);
    }

    void build(const std::pmr::vector<hierarchy::Box>& boxes) {
        while (leaves_ < boxes.size()) leaves_ *= 2;
        tree_.clear();
        tree_.resize(2ull * leaves_);
        for (size_t i = 0; i < boxes.size(); ++i) tree_[leaves_ + i].add(boxes[i], 1, 0);
        for (unsigned i = leaves_ - 1; i; --i) {
            for (const auto child : {2 * i, 2 * i + 1}) {
                if (const auto b = tree_[child]; b.polygons) tree_[i].add(b.box, b.polygons, 0);
            }
        }
    }

public:
    explicit WindowIndex(std::pmr::vector<hierarchy::Box>&& input, bool binned) {
        auto boxes = std::move(input);
        const auto key = [](auto b) { return std::make_tuple(b.x0,b.y0,b.x1,b.y1); };
        const auto order = [&](auto a, auto b) { return key(a) < key(b); };
        std::sort(boxes.begin(), boxes.end(), order);
        boxes.erase(std::unique(boxes.begin(), boxes.end(), [&](auto a, auto b){ return key(a)==key(b); }), boxes.end());
        build(boxes);
        if (binned) return;
        std::pmr::vector<unsigned> parents(boxes.size(), host_allocator());
        for (unsigned i = 0; i < parents.size(); ++i) parents[i] = i;
        const auto root = [&](unsigned i) {
            while (i != parents[i]) { parents[i] = parents[parents[i]]; i = parents[i]; }
            return i;
        };
        size_t contacts = 0;
        for (unsigned i = 0; i < boxes.size(); ++i) {
            if (!visit(1, boxes[i], [&](unsigned j) {
                if (j < i) parents[root(i)] = root(j);
                return ++contacts <= std::max<size_t>(8192, 64*boxes.size());
            })) {
                // A dense overlap graph may have quadratically many pairs.
                // Broaden the context, never omit an unvisited toucher.
                boxes.assign(1, tree_[1].box);
                leaves_ = 1;
                build(boxes);
                return;
            }
        }
        for (unsigned i = 0; i < boxes.size(); ++i) {
            const auto r = root(i);
            if (i != r) boxes[r] = hierarchy::unite(boxes[r], boxes[i]);
        }
        size_t live = 0;
        for (unsigned i = 0; i < boxes.size(); ++i)
            if (parents[i] == i) boxes[live++] = boxes[i];
        boxes.resize(live);
        std::sort(boxes.begin(), boxes.end(), order);
        build(boxes);
    }

    bool operator()(hierarchy::Box box) const { return any(1, box); }
};

// The inventory writer never owns the geometry scope. Keep exact surplus
// bounds for sparse jobs, and promote to conservative fixed-size envelopes
// for dense ones. A long polygon is stored whole in one bin, not per tile.
class CoverageWindows {
    std::pmr::vector<hierarchy::Box> boxes_{host_allocator()};
    Box frame_;
    unsigned width_ = 1;
    bool binned_ = false;
    std::uint64_t count_ = 0;

    unsigned coordinate(std::int64_t x, std::int64_t lo, std::int64_t hi) const {
        const auto value = std::uint64_t(x)-std::uint64_t(lo), span = std::uint64_t(hi)-std::uint64_t(lo);
        if (span < UINT64_MAX/width_) return unsigned(value*width_/(span+1));
        return unsigned((static_cast<unsigned __int128>(value)*width_)/(static_cast<unsigned __int128>(span)+1));
    }

    void include(hierarchy::Box box) {
        if (box.x0 < frame_.x0 || box.x1 > frame_.x1 || box.y0 < frame_.y0 || box.y1 > frame_.y1)
            throw std::runtime_error("surplus polygon lies outside the verified layer frame");
        const auto x = coordinate(box.x0, frame_.x0, frame_.x1);
        const auto y = coordinate(box.y0, frame_.y0, frame_.y1);
        auto& bin = boxes_[size_t(y) * width_ + x];
        bin = hierarchy::unite(bin, box);
    }

public:
    explicit CoverageWindows(Box frame) : frame_(frame) {
        const auto limit = host_budget->remaining() / 512;
        while (width_ < 128 && 4ull * width_ * width_ <= limit) width_ *= 2;
    }

    void add(const SweepResult& packet) {
        for (unsigned i = 0; i < packet.counts.rows; ++i) {
            const auto& row = packet.rows[i];
            if (row.vertex_count < 3) continue;
            ++count_;
            const auto box = source_box(row.box);
            if (!binned_ && boxes_.size() == size_t(width_) * width_) {
                auto exact = std::move(boxes_);
                // A moved-from pmr::vector retains its allocator.
                boxes_.assign(size_t(width_) * width_, source_box(empty_box()));
                for (auto b : exact) include(b);
                binned_ = true;
            }
            if (binned_) include(box);
            else boxes_.push_back(box);
        }
    }

    std::uint64_t count() const { return count_; }

    bool quick_hit(hierarchy::Box box) const {
        if (!binned_ || box.x0 < frame_.x0 || box.x0 > frame_.x1 || box.y0 < frame_.y0 || box.y0 > frame_.y1)
            return false;
        const auto x = coordinate(box.x0,frame_.x0,frame_.x1), y = coordinate(box.y0,frame_.y0,frame_.y1);
        return hierarchy::touches(box,boxes_[size_t(y)*width_+x]);
    }

    WindowIndex take_index(bool merge = true, bool preserve_bins = false) {
        if (binned_) {
            if (preserve_bins) {
                std::pmr::vector<hierarchy::Box> compact(host_allocator());
                compact.reserve(boxes_.size());
                for (const auto box : boxes_) if (box.x0 <= box.x1) compact.push_back(box);
                return WindowIndex(std::move(compact),true);
            }
            boxes_.erase(std::remove_if(boxes_.begin(), boxes_.end(),
                [](auto box) { return box.x1 < box.x0; }), boxes_.end());
        }
        return WindowIndex(std::move(boxes_), binned_ || !merge);
    }
};

hierarchy::Bounds layer_bounds(const hierarchy::Cell& cell, hierarchy::Layer layer, bool residual = false) {
    const auto& map = residual ? cell.residual : cell.layers;
    const auto found = map.find(layer);
    return found == map.end() ? hierarchy::Bounds{} : found->second;
}

template<class Query>
hierarchy::Bounds count_layer(hierarchy::Source& source, unsigned top, hierarchy::Layer layer, bool residual, const Query& query) {
    hierarchy::Bounds size{};
    if constexpr (std::is_same_v<Query, AllBoxes>) {
        size = layer_bounds(source.cells[top], layer, residual);
    } else {
        source.visit(top, {}, layer, residual, query,
                     [&](const hierarchy::Shape& s, auto, auto box) { size.add(box, 1, s.points); });
    }
    return size;
}

struct RawPathJob {
    Box box;
    Point shift;
    std::uint64_t first;
    unsigned offset, raw_count, points, orientation;
};

__device__ inline Point raw_gds_point(const std::uint32_t* raw) {
    return {std::int32_t(__byte_perm(raw[0], 0, 0x0123)), std::int32_t(__byte_perm(raw[1], 0, 0x0123))};
}

template <bool Archive>
__global__ void decode_raw_paths(const unsigned char* raw, const RawPathJob* jobs, unsigned count, unsigned first,
                                 ResidentInput::Destination output, unsigned* invalid) {
    const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= count) return;
    const auto job = jobs[i];
    const auto* input = raw + (Archive ? std::uint64_t(job.offset) : 4ull*job.offset);
    const auto read = [&](unsigned index) {
        if constexpr (Archive) {
            const auto* p = input+8ull*index;
            const auto coordinate = [](const unsigned char* q) {
                return std::int32_t((unsigned(q[0])<<24)|(unsigned(q[1])<<16)|(unsigned(q[2])<<8)|q[3]);
            };
            return Point{coordinate(p),coordinate(p+4)};
        } else return raw_gds_point(reinterpret_cast<const std::uint32_t*>(input)+2ull*index);
    };
    const auto emit = [&](unsigned at, Point p) {
        const auto x = job.orientation & 1 ? p.y : p.x;
        const auto y = job.orientation & 1 ? p.x : p.y;
        output.points[job.first + at] = {job.shift.x + (job.orientation & 2 ? -x : x),
                                         job.shift.y + (job.orientation & 4 ? -y : y)};
    };
    if (!lane) {
        output.offsets[first + i] = job.first;
        output.layers[first + i] = 0;
        output.boxes[first + i] = job.box;
        if (i + 1 == count) output.offsets[first + count] = job.first + job.points;
    }
    if (job.raw_count == job.points + 1) {
        for (auto j = lane; j < job.points; j += 32) emit(j,read(j));
    } else if (!lane) {
        auto previous = read(0);
        unsigned kept = 0;
        for (unsigned j = 1; j < job.raw_count; ++j) {
            const auto p = read(j);
            if (same_point(p, previous)) continue;
            if (kept == job.points) { atomicExch(invalid, 1u); return; }
            emit(kept++, previous);
            previous = p;
        }
        if (!kept) emit(kept++, previous);
        if (kept != job.points) atomicExch(invalid, 1u);
    }
}

template<class Walk>
void decode_records(hierarchy::Source& source, const Walk& visit, hierarchy::Bounds size, ResidentInput& resident,
                    const unsigned char* archive = nullptr) {
    constexpr unsigned raw_limit = 1u << 18;
    const unsigned job_limit = archive ? 16384 : 4096;
    struct Slot {
        std::uint64_t key = UINT64_MAX;
        unsigned offset = 0;
    };
    auto* mem = host_allocator();
    std::pmr::vector<std::uint32_t> raw(archive ? 0 : raw_limit,mem);
    std::pmr::vector<Slot> seen(archive ? 0 : 2*job_limit,mem);
    std::pmr::vector<RawPathJob> jobs(mem);
    jobs.reserve(job_limit);
    DeviceBuffer<std::uint32_t> bytes(archive ? 0 : raw_limit);
    DeviceBuffer<RawPathJob> manifest(job_limit);
    DeviceBuffer<unsigned> invalid(1);
    invalid.clear(1);
    unsigned words = 0, polygons = 0;
    std::uint64_t vertices = 0;
    const auto flush = [&] {
        if (jobs.empty()) return;
        manifest.upload(jobs.data(), jobs.size());
        if (archive) decode_raw_paths<true><<<blocks(unsigned(jobs.size())*32),256>>>(
            archive,manifest.get(),jobs.size(),polygons,resident.destination(),invalid.get());
        else {
            bytes.upload(raw.data(),words);
            decode_raw_paths<false><<<blocks(unsigned(jobs.size())*32),256>>>(
                reinterpret_cast<const unsigned char*>(bytes.get()),manifest.get(),jobs.size(),polygons,
                resident.destination(),invalid.get());
        }
        polygons += unsigned(jobs.size());
        jobs.clear();
        words = 0;
        std::fill(seen.begin(), seen.end(), Slot{});
    };
    const auto locate = [&](std::uint64_t key) {
        const auto mask = unsigned(seen.size() - 1);
        auto i = unsigned(((key >> 1) * 0x9e3779b97f4a7c15ull) >> 32) & mask;
        while (seen[i].key != UINT64_MAX && seen[i].key != key) i = (i + 1) & mask;
        return i;
    };
    visit([&](const auto& shape, auto place, auto box) {
        if (jobs.size() == job_limit) flush();
        unsigned offset = unsigned(shape.offset);
        if (!archive) {
            auto at = locate(shape.offset);
            const unsigned length = 2u*shape.raw_count;
            if (seen[at].key == UINT64_MAX && words+length > raw_limit) {
                flush();
                at = locate(shape.offset);
            }
            auto& entry = seen[at];
            if (entry.key == UINT64_MAX) {
                // Placements can share the local record bytes even when
                // their complete world DBU keys differ.
                entry = {shape.offset,words};
                std::memcpy(raw.data()+words,source.file.read(shape.offset,4ull*length),4ull*length);
                words += length;
            }
            offset = entry.offset;
        }
        if (polygons + jobs.size() >= size.polygons || shape.points > size.vertices - vertices)
            throw std::runtime_error("normalized input exceeds planned hierarchy counts");
        const unsigned orientation = unsigned(!place.a) | (unsigned(place.a < 0 || place.b < 0) << 1) |
            (unsigned(place.c < 0 || place.d < 0) << 2);
        jobs.push_back({device_box(box), {place.shift.x, place.shift.y}, vertices,
                       offset, shape.raw_count, shape.points, orientation});
        vertices += shape.points;
    });
    flush();
    unsigned bad = 0;
    invalid.download(&bad, 1);
    if (bad || polygons != size.polygons || vertices != size.vertices)
        throw std::runtime_error("CUDA normalized input does not match planned hierarchy counts");
}

template<class Walk>
std::unique_ptr<ResidentInput> upload_records(hierarchy::Source& source, const Walk& visit, hierarchy::Bounds size,
                                              const unsigned char* archive = nullptr) {
    if (size.polygons > INT_MAX || size.vertices > INT_MAX)
        throw std::range_error("exact sweep requires a layer within the packed CUDA index range");
    device_budget->admit(PackedLayer::bytes(size.polygons, size.vertices) + sizeof(unsigned));
    const unsigned layer_map = 0;
    auto resident = std::make_unique<ResidentInput>(size.polygons, size.vertices, &layer_map, 1);
    if (size.vertices >= 65536 && device_budget->remaining() >= (4u << 20) && host_budget->remaining() >= (4u << 20)) {
        decode_records(source,visit,size,*resident,archive);
        return resident;
    }
    const auto window = std::min<std::uint64_t>(512 * 1024, host_budget->remaining() / 2);
    const auto vertex_limit = std::min(size.vertices, std::max<std::uint64_t>(8192, window / (2 * sizeof(Point))));
    const auto record_limit = std::min(size.polygons, std::max<std::uint64_t>(1, window / 88));
    PackedLayer batch;
    batch.reserve(record_limit, vertex_limit);
    std::uint64_t vertices = 0;
    unsigned polygons = 0;
    const auto flush = [&]() {
        for (auto& offset : batch.offsets) offset += vertices;
        resident->upload(batch.input(), polygons, vertices);
        vertices += batch.points.size();
        polygons += batch.boxes.size();
        batch.clear();
    };
    visit([&](const auto& shape, auto place, auto box) {
        if (batch.boxes.size() == record_limit || batch.points.size() + shape.points > vertex_limit) flush();
        batch.append(source, shape, place, box);
    });
    if (!batch.boxes.empty() || !polygons) flush();
    if (polygons != size.polygons || vertices != size.vertices)
        throw std::runtime_error("normalized input does not match planned hierarchy counts");
    return resident;
}

template<class Query, class Accept>
std::unique_ptr<ResidentInput> upload_layer(hierarchy::Source& source, unsigned top, hierarchy::Layer layer,
        bool residual, const Query& query, const Accept& accept, hierarchy::Bounds size) {
    return upload_records(source, [&](auto emit) {
        source.visit(top, {}, layer, residual, query, [&](const auto& shape, auto place, auto box) {
            if (accept(shape, box)) emit(shape, place, box);
        });
    }, size);
}

struct AllRecords { bool operator()(const hierarchy::Shape&, hierarchy::Box) const { return true; } };

struct GeometryBuilder {
    std::pmr::vector<GeometryRow> rows{host_allocator()};
    std::pmr::vector<Point> points{host_allocator()};
    unsigned holes = 0;

    void append(const SweepResult& packet, unsigned layer) {
        if (rows.size() + packet.counts.rows > INT_MAX || points.size() + packet.counts.vertices > INT_MAX)
            throw std::range_error("CUDA evidence exceeds packed output range");
        const auto first = points.size();
        for (unsigned i = 0; i < packet.counts.rows; ++i) {
            auto row = packet.rows[i];
            row.task = layer;
            row.vertex_offset += unsigned(first);
            rows.push_back(row);
        }
        if (packet.counts.vertices) points.insert(points.end(), packet.points, packet.points + packet.counts.vertices);
        holes += packet.counts.holes;
    }

    void finish(DownloadedGeometry& target) const {
        auto out_rows = host_array<GeometryRow>(rows.size());
        auto out_points = host_array<Point>(points.size());
        std::copy(rows.begin(), rows.end(), out_rows.get());
        std::copy(points.begin(), points.end(), out_points.get());
        target.result = {{unsigned(points.size()), unsigned(rows.size()), holes}, out_rows.release(), out_points.release()};
    }
};

#include "cuda_exact_spool.hpp"

struct LayerProofOutput {
    InventoryStore& store;
    LayerInventory& summary;
    unsigned index;
    CoverageWindows& windows;
    GeometryBuilder parts;
    bool spilled = false;

    void spill_pending() {
        if (spilled) return;
        sort_inventory(parts);
        store.append(parts.rows.data(),parts.rows.size(),parts.points.data(),parts.points.size(),index,summary);
        GeometryBuilder empty;
        empty.rows.swap(parts.rows);
        empty.points.swap(parts.points);
        spilled = true;
    }

    void append(const SweepResult& packet, unsigned) {
        if (!packet.counts.rows) return;
        windows.add(packet);
        if (!spilled) {
            const auto size = (parts.rows.size() + packet.counts.rows) * sizeof(GeometryRow) +
                              (parts.points.size() + packet.counts.vertices) * sizeof(Point);
            if (size <= std::min<std::uint64_t>(8u << 20, host_budget->remaining() / 4)) {
                parts.append(packet,index);
                return;
            }
            spill_pending();
        }
        store.append(packet.rows, packet.counts.rows, packet.points, packet.counts.vertices, index, summary);
    }

    template <class Reference>
    void append_references(const SweepResult& packet, Reference reference) {
        if (!packet.counts.rows) return;
        windows.add(packet);
        spill_pending();
        store.append_references(packet.rows,packet.counts.rows,index,summary,reference);
    }
};

void accumulate(ResidentStats& result, const ResidentStats& layer) {
    result.input_s += layer.input_s;
    result.inventory_s += layer.inventory_s;
    result.context_s += layer.context_s;
    result.coverage_s += layer.coverage_s;
    result.policy_s += layer.policy_s;
    result.gds_s += layer.gds_s;
    result.download_s += layer.download_s;
    result.input_bytes += layer.input_bytes;
    result.changed_records += layer.changed_records;
    result.hash_collisions += layer.hash_collisions;
    result.swept_layers += layer.swept_layers;
    result.coverage_tasks += layer.coverage_tasks;
    result.coverage_batches += layer.coverage_batches;
    result.context_groups += layer.context_groups;
    result.context_records += layer.context_records;
    result.sparse_decline = layer.sparse_decline ? layer.sparse_decline : result.sparse_decline;
    result.policy_tasks += layer.policy_tasks;
    result.holes += layer.holes;
    result.orthogonal_groups += layer.orthogonal_groups;
    result.diagonal_groups += layer.diagonal_groups;
    result.mixed_diagonal_groups += layer.mixed_diagonal_groups;
    result.policy_contained += layer.policy_contained;
    result.sensitive_layers += layer.sensitive_layers;
    result.proof_batches += layer.proof_batches;
    result.replay_bands += layer.replay_bands;
    result.replay_identical_bands += layer.replay_identical_bands;
    result.replay_largest_vertices = std::max(result.replay_largest_vertices, layer.replay_largest_vertices);
    result.replay_largest_workspace = std::max(result.replay_largest_workspace, layer.replay_largest_workspace);
    result.streamed_directions += layer.streamed_directions;
    result.replay_largest_edge_pool = std::max(result.replay_largest_edge_pool, layer.replay_largest_edge_pool);
    result.replay_largest_topology_reservation = std::max(result.replay_largest_topology_reservation,
                                                         layer.replay_largest_topology_reservation);
    result.replay_largest_topology_used = std::max(result.replay_largest_topology_used, layer.replay_largest_topology_used);
    result.dense_parallel_bands = std::max(result.dense_parallel_bands, layer.dense_parallel_bands);
    result.dense_band_wall_s += layer.dense_band_wall_s;
    result.sparse_declined_groups += layer.sparse_declined_groups;
    result.sparse_fractional_groups += layer.sparse_fractional_groups;
    result.indexed_contact_vertices += layer.indexed_contact_vertices;
    result.boundary_graph_arcs += layer.boundary_graph_arcs;
    result.routed_inventory_records += layer.routed_inventory_records;
    result.projected_groups += layer.projected_groups;
    result.projected_declines += layer.projected_declines;
    if (layer.sparse_witness.reason) result.sparse_witness = layer.sparse_witness;
    if (layer.replay_failure.reason) result.replay_failure = layer.replay_failure;
    if (layer.status != Status::ok) {
        result.status = layer.status;
        result.invalid_task = layer.invalid_task;
    }
}

using ProofKey = std::array<std::int64_t, 5>;

ProofKey proof_key(const hierarchy::Shape& shape, hierarchy::Box box) {
    return {box.x0, box.y0, box.x1, box.y1, shape.points};
}

struct ProofSlice {
    ProofKey low{INT64_MIN, INT64_MIN, INT64_MIN, INT64_MIN, 0};
    ProofKey high{INT64_MAX, INT64_MAX, INT64_MAX, INT64_MAX, INT64_MAX};

    bool operator()(hierarchy::Box box) const {
        return box.x1 >= low[0] && box.x0 <= high[0] && box.y1 >= low[1] && box.y0 <= high[1] &&
               box.x1 >= low[2] && box.x0 <= high[2] && box.y1 >= low[3] && box.y0 <= high[3];
    }

    bool includes(const hierarchy::Shape& shape, hierarchy::Box box) const {
        const auto key = proof_key(shape, box);
        for (unsigned i = 0; i < key.size(); ++i) if (key[i] < low[i] || key[i] > high[i]) return false;
        return true;
    }
};

struct ProofLayer {
    hierarchy::Source& old;
    hierarchy::Source& latest;
    unsigned a, b;
    hierarchy::Layer layer;
    Box frame;
    const RationalRawDeviceInput* archive = nullptr;
};

RationalInventoryReference source_reference(const hierarchy::Shape& shape, hierarchy::Placement pose) {
    const unsigned orientation = unsigned(!pose.a) | (unsigned(pose.a < 0 || pose.b < 0)<<1) |
        (unsigned(pose.c < 0 || pose.d < 0)<<2);
    return {shape.offset,pose.shift.x,pose.shift.y,shape.raw_count,orientation};
}

__global__ void verify_repeated_key(const Point* points, unsigned count, const Point* key, unsigned length, unsigned* bad) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const PathRef path{points + size_t(i) * length, length};
    const auto cycle = canonical_cycle(path);
    for (unsigned j = 0; j < length; ++j) {
        if (!same_point(path.points[cycle_index(cycle, j, length)], key[j])) {
            atomicExch(bad, 1u);
            return;
        }
    }
}

void prove_oversized_key(const ProofLayer& input, const ProofSlice& slice, unsigned length,
                         LayerProofOutput& output, ResidentStats& stats) {
    auto* mem = host_allocator();
    PackedLayer polygon;
    polygon.reserve(1, length);
    std::pmr::vector<Point> pivot(mem);
    const auto canonical = [&](const auto& points) {
        const auto cycle = canonical_cycle({points.data(), length});
        pivot.resize(length);
        for (unsigned i = 0; i < length; ++i) pivot[i] = points[cycle_index(cycle, i, length)];
    };
    const auto visit = [&](auto emit) {
        for (unsigned side = 0; side < 2; ++side) {
            auto& source = side ? input.latest : input.old;
            source.visit(side ? input.b : input.a, {}, input.layer, true, slice,
                [&](const auto& shape, auto place, auto box) {
                    if (!slice.includes(shape, box)) return;
                    polygon.clear();
                    polygon.append(source, shape, place, box);
                    emit(side, device_box(box), polygon.points);
                });
        }
    };
    const auto target = std::min<std::uint64_t>({512u << 10, host_budget->remaining() / 6, device_budget->remaining() / 4});
    const auto row_bytes = length * sizeof(Point);
    if (!length || row_bytes > target) throw std::runtime_error("one full vertex key exceeds inventory proof budget");
    const unsigned limit = unsigned(std::max<std::uint64_t>(1, target / (row_bytes + sizeof(GeometryRow))));
    PackedLayer packed[2];
    for (auto& p : packed) p.reserve(0, 0);
    const auto flush = [&] {
        if (packed[0].boxes.empty() && packed[1].boxes.empty()) return;
        DownloadedGeometry raw, policy, delta, gds;
        Clock::time_point release;
        ResidentStats stage{};
        compare_resident(packed[0].input(), packed[1].input(), 1, nullptr, 0, 0, false,
                         stage, raw, policy, delta, gds, release, ResidentMode::inventory, &input.frame);
        ++stage.proof_batches;
        accumulate(stats, stage);
        output.append(delta.result, 0);
        for (auto& p : packed) p.clear();
    };
    const auto enqueue = [&](unsigned side, Box box, const auto& points) {
        if (packed[0].boxes.size() + packed[1].boxes.size() == limit) flush();
        packed[side].append_points(points, box);
    };

    // A single canonical group may itself be larger than any batch. Every
    // original path is checked on CUDA before emitting the first surplus
    // occurrences in source order. No list of copies is needed.
    const auto prove_one = [&](auto walk) {
        flush();
        std::uint64_t counts[2]{};
        std::pmr::vector<Point> first(mem), batch(mem);
        bool reordered = false;
        Box box{};
        {
            DeviceBuffer<Point> key(length), paths(size_t(limit) * length);
            DeviceBuffer<unsigned> bad(1);
            key.upload(pivot.data(), length);
            bad.clear(1);
            batch.reserve(size_t(limit) * length);
            const auto verify = [&] {
                if (batch.empty()) return;
                const auto n = unsigned(batch.size() / length);
                paths.upload(batch.data(), batch.size());
                verify_repeated_key<<<blocks(n), 256>>>(paths.get(), n, key.get(), length, bad.get());
                unsigned mismatch = 0;
                bad.download(&mismatch, 1);
                if (mismatch) throw std::runtime_error("CUDA full-vertex key proof failed");
                stats.input_bytes += batch.size() * sizeof(Point);
                ++stats.proof_batches;
                batch.clear();
            };
            walk([&](unsigned side, Box bounds, const auto& points) {
                if (first.empty()) { first = points; box = bounds; }
                else reordered |= !std::equal(points.begin(), points.end(), first.begin(), same_point);
                if (batch.size() == size_t(limit) * length) verify();
                batch.insert(batch.end(), points.begin(), points.end());
                counts[side] = hierarchy::plus(counts[side], 1);
            });
            verify();
        }
        if (length >= 3 && (reordered || counts[0] != counts[1])) {
            const auto w = std::uint64_t(box.x1) - std::uint64_t(box.x0), h = std::uint64_t(box.y1) - std::uint64_t(box.y0);
            if (double(w) * double(h) * (2.0 * length) >= 0x1p52) stats.sensitive_layers = 1;
            else {
                __int128 area = 0;
                const auto o = pivot[0];
                for (unsigned i = 0; i < length; ++i) {
                    const auto a = pivot[i], b = pivot[(i + 1) % length];
                    area += (__int128(a.x)-o.x)*(__int128(b.y)-o.y) - (__int128(a.y)-o.y)*(__int128(b.x)-o.x);
                }
                if (!area) stats.sensitive_layers = 1;
            }
        }
        const unsigned side = counts[1] > counts[0];
        auto surplus = counts[side] - counts[1 - side];
        if (surplus) {
            walk([&](unsigned s, Box b, const auto& points) {
                if (s == side && surplus) { enqueue(s, b, points); --surplus; }
            });
            if (surplus) throw std::runtime_error("verified record multiplicity changed during evidence replay");
            flush();
        }
    };
    bool mixed = false;
    visit([&](unsigned, Box, const auto& points) {
        if (mixed) return;
        if (pivot.empty()) { canonical(points); return; }
        const auto cycle = canonical_cycle({points.data(), length});
        for (unsigned i = 0; i < length; ++i)
            if (!same_point(points[cycle_index(cycle, i, length)], pivot[i])) { mixed = true; break; }
    });
    if (!mixed) { prove_one(visit); return; }

    // Equal bbox and length are routing hints, not identity. External full
    // key order keeps each group contiguous even under complete hash
    // collision. Never rescan the hierarchy once per distinct polygon.
    InventoryStore routing(output.store.session);
    LayerInventory ignored{};
    {
        GeometryBuilder run;
        const auto write = [&] {
            sort_inventory(run);
            routing.append(run.rows.data(), run.rows.size(), run.points.data(), run.points.size(), 0, ignored);
            run.rows.clear();
            run.points.clear();
        };
        visit([&](unsigned side, Box box, const auto& points) {
            if (run.rows.size() == limit) write();
            // The area slot is private routing metadata until GPU proof.
            run.rows.push_back({box, side, 0, unsigned(run.points.size()), length, 0, 0});
            run.points.insert(run.points.end(), points.begin(), points.end());
        });
        write();
    }
    auto sorted = routing.finish_run();
    const off_t stride = sizeof(GeometryRow) + row_bytes;
    SpillRow anchor, row;
    for (unsigned first = 0, end = 0; first < routing.counts.rows; first = end) {
        position_spill(sorted.get(), stride * first);
        if (!anchor.read(sorted.get())) throw std::runtime_error("missing polygon routing key");
        for (end = first + 1; end < routing.counts.rows; ++end) {
            if (!row.read(sorted.get())) throw std::runtime_error("truncated polygon routing run");
            if (inventory_order(anchor.row, anchor.points.data(), row.row, row.points.data())) break;
        }
        const auto walk = [&](auto emit) {
            position_spill(sorted.get(), stride * first);
            for (unsigned i = first; i < end; ++i) {
                if (!row.read(sorted.get())) throw std::runtime_error("truncated polygon routing group");
                emit(unsigned(row.row.twice_area_low), row.row.box, row.points);
            }
        };
        if (end - first > limit) { canonical(anchor.points); prove_one(walk); }
        else {
            if (packed[0].boxes.size() + packed[1].boxes.size() + end - first > limit) flush();
            walk(enqueue);
        }
    }
    flush();
}

std::uint64_t proof_bytes(hierarchy::Bounds a, hierarchy::Bounds b) {
    const auto records = hierarchy::plus(a.polygons, b.polygons), vertices = hierarchy::plus(a.vertices, b.vertices);
    return hierarchy::plus(1024, hierarchy::plus(hierarchy::times(records, 256), hierarchy::times(vertices, 32)));
}

std::uint64_t proof_window(bool rational) {
    const auto host = host_budget->remaining();
    const auto target = rational && host >= (1ull<<30) ? (128ull<<20) : (32ull<<20);
    return std::min<std::uint64_t>({target,device_budget->remaining(),host/2});
}

void prove_slice(const ProofLayer& input, ProofSlice slice, LayerProofOutput& output, ResidentStats& stats) {
    hierarchy::Bounds size[2]{};
    ProofKey low{INT64_MAX, INT64_MAX, INT64_MAX, INT64_MAX, INT64_MAX};
    ProofKey high{INT64_MIN, INT64_MIN, INT64_MIN, INT64_MIN, INT64_MIN};
    const auto accepts = [&](const auto& shape, auto box) { return slice.includes(shape, box); };
    for (unsigned side = 0; side < 2; ++side) {
        (side ? input.latest : input.old).visit(side ? input.b : input.a, {}, input.layer, true, slice,
            [&](const auto& shape, auto, auto box) {
                if (!accepts(shape, box)) return;
                size[side].add(box, 1, shape.points);
                const auto key = proof_key(shape, box);
                for (unsigned i = 0; i < key.size(); ++i) {
                    low[i] = std::min(low[i], key[i]);
                    high[i] = std::max(high[i], key[i]);
                }
            });
    }
    if (!size[0].polygons && !size[1].polygons) return;
    const auto limit = proof_window(output.store.append_only);
    if (proof_bytes(size[0], size[1]) <= limit || size[0].polygons + size[1].polygons == 1) {
        const auto start = Clock::now();
        auto p = upload_layer(input.old, input.a, input.layer, true, slice, accepts, size[0]);
        auto q = upload_layer(input.latest, input.b, input.layer, true, slice, accepts, size[1]);
        const double load_s = elapsed(start);
        DownloadedGeometry raw, policy, delta, gds;
        Clock::time_point release;
        ResidentStats stage{};
        compare_resident({}, {}, 1, nullptr, 0, 0, false, stage, raw, policy, delta, gds, release,
                         ResidentMode::inventory, &input.frame, std::move(p), std::move(q));
        stage.input_s += load_s;
        ++stage.proof_batches;
        accumulate(stats, stage);
        output.append(delta.result, 0);
        return;
    }
    unsigned axis = 0;
    for (unsigned i = 1; i < low.size(); ++i)
        if (std::uint64_t(high[i]) - std::uint64_t(low[i]) > std::uint64_t(high[axis]) - std::uint64_t(low[axis])) axis = i;
    if (high[axis] == low[axis]) {
        prove_oversized_key(input, slice, unsigned(low[4]), output, stats);
        return;
    }
    const auto span = std::uint64_t(high[axis]) - std::uint64_t(low[axis]);
    const auto mid = low[axis] + std::int64_t(span / 2);
    auto left = slice;
    left.high[axis] = mid;
    slice.low[axis] = mid + 1;
    prove_slice(input, left, output, stats);
    prove_slice(input, slice, output, stats);
}

struct InventoryRoute {
    struct Occurrence { const hierarchy::Shape* shape; hierarchy::Placement pose; };
    struct Batch {
        std::int64_t low, high;
        unsigned first, next;
        hierarchy::Bounds sizes[2]{};
        bool split = false;
    };
    std::pmr::vector<Occurrence> records{host_allocator()};
    std::pmr::vector<unsigned> order{host_allocator()};
    std::pmr::vector<Batch> batches{host_allocator()};
    unsigned old_count = 0;
};

bool prove_resident_references(const ProofLayer& input, const hierarchy::Bounds& left, const hierarchy::Bounds& right,
                               LayerProofOutput& output, ResidentStats& stats) {
    const auto count = hierarchy::plus(left.polygons,right.polygons);
    if (!output.store.append_only || count < 32768 || count > INT_MAX || !input.old.file.resident() ||
        !input.latest.file.resident() ||
        count*(sizeof(RationalInventoryReference)+sizeof(GeometryRow)+2) > host_budget->remaining()/3 ||
        proof_bytes(left,right) > device_budget->remaining()*3/4) return false;
    std::pmr::vector<RationalInventoryReference> source(host_allocator());
    std::pmr::vector<std::uint16_t> lengths(host_allocator());
    ResidentStats stage{};
    DownloadedGeometry raw, policy, delta, gds;
    Clock::time_point release;
    try {
        const auto start = Clock::now();
        source.reserve(count);
        lengths.reserve(count);
        const auto load = [&](hierarchy::Source& ib, unsigned top, hierarchy::Bounds bounds, unsigned side) {
            return upload_records(ib,[&](auto emit) {
                ib.visit(top,{},input.layer,true,AllBoxes{},[&](const auto& shape, auto pose, auto box) {
                    source.push_back(source_reference(shape,pose));
                    lengths.push_back(shape.points);
                    emit(shape,pose,box);
                });
            },bounds,input.archive ? input.archive->data[side] : nullptr);
        };
        auto p = load(input.old,input.a,left,0);
        auto q = load(input.latest,input.b,right,1);
        if (source.size() != count) throw std::runtime_error("resident rational source count differs from the admitted layer");
        const auto load_s = elapsed(start);
        compare_resident({}, {}, 1, nullptr, 0, 0, false, stage, raw, policy, delta, gds, release,
                         ResidentMode::inventory, &input.frame, std::move(p), std::move(q),nullptr,nullptr,true);
        stage.input_s += load_s;
    } catch (const WorkspaceLimit&) {
        return false;
    }
    ++stage.proof_batches;
    stage.routed_inventory_records = count;
    accumulate(stats,stage);
    output.append_references(delta.result,[&](const GeometryRow& row) {
        const auto i = row.vertex_offset;
        if (i >= count || row.kind != unsigned(i >= left.polygons) || row.vertex_count != lengths[i])
            throw std::runtime_error("resident rational inventory source no longer matches its proof");
        return source[i];
    });
    return true;
}

bool route_inventory(const ProofLayer& input, const hierarchy::Bounds& left, const hierarchy::Bounds& right,
                     InventoryRoute& route, bool rational) {
    const auto count = hierarchy::plus(left.polygons, right.polygons);
    constexpr auto record_bytes = sizeof(InventoryRoute::Occurrence) + sizeof(std::int64_t) + 2 * sizeof(unsigned);
    if (count < 32768 || count > INT_MAX || count * record_bytes > host_budget->remaining() / 4 ||
        count * 32 > device_budget->remaining() / 4) return false;
    auto* mem = host_allocator();
    route.records.reserve(count);
    std::pmr::vector<std::int64_t> keys(mem);
    keys.reserve(count);
    for (unsigned side = 0; side < 2; ++side) {
        auto& source = side ? input.latest : input.old;
        source.visit(side ? input.b : input.a, {}, input.layer, true, AllBoxes{},
            [&](const auto& shape, auto pose, auto box) {
                if (route.records.size() >= count) throw std::runtime_error("inventory route exceeds source counts");
                keys.push_back(box.x0);
                route.records.push_back({&shape,pose});
            });
        const auto expected = side ? count : left.polygons;
        if (keys.size() != expected) throw std::runtime_error("inventory route differs from source counts");
    }
    route.old_count = unsigned(left.polygons);
    route.order.resize(count);
    {
        DeviceBuffer<std::int64_t> x(count);
        DeviceBuffer<unsigned> order(count);
        x.upload(keys.data(),count);
        thrust::sequence(policy_device(),order.begin(),order.begin()+count,0u);
        thrust::sort_by_key(policy_device(),x.begin(),x.begin()+count,order.begin());
        x.download(keys.data(),count);
        order.download(route.order.data(),count);
    }
    const auto limit = proof_window(rational);
    std::pmr::vector<unsigned> by_source(count, UINT_MAX, mem);
    unsigned next = 0;
    for (unsigned first = 0, end = 0; first < count; first = end) {
        InventoryRoute::Batch group{keys[first],keys[first],next,next};
        for (end = first; end < count && keys[end] == group.low; ++end) {
            const unsigned id = route.order[end];
            auto& sizes = group.sizes[id >= route.old_count];
            ++sizes.polygons;
            sizes.vertices += route.records[id].shape->points;
        }
        group.split = proof_bytes(group.sizes[0],group.sizes[1]) > limit;
        bool combine = !group.split && !route.batches.empty() && !route.batches.back().split;
        if (combine) {
            const auto& prev = route.batches.back();
            for (unsigned side = 0; side < 2; ++side) {
                group.sizes[side].polygons += prev.sizes[side].polygons;
                group.sizes[side].vertices += prev.sizes[side].vertices;
            }
            combine = proof_bytes(group.sizes[0],group.sizes[1]) <= limit;
            if (combine) {
                group.low = prev.low;
                group.first = group.next = prev.first;
                route.batches.pop_back();
            } else {
                for (unsigned side = 0; side < 2; ++side) {
                    group.sizes[side].polygons -= prev.sizes[side].polygons;
                    group.sizes[side].vertices -= prev.sizes[side].vertices;
                }
            }
        }
        const unsigned bin = unsigned(route.batches.size());
        route.batches.push_back(group);
        if (!group.split) {
            for (unsigned i = first; i < end; ++i) by_source[route.order[i]] = bin;
            next += end-first;
        }
    }
    // Scatter in traversal order, preserving duplicate order without a
    // full-key sort on the host or rewalking the hierarchy per batch.
    for (unsigned i = 0; i < count; ++i)
        if (by_source[i] != UINT_MAX) route.order[route.batches[by_source[i]].next++] = i;
    return true;
}

void prove_routed_inventory(const ProofLayer& input, const hierarchy::Bounds& left, const hierarchy::Bounds& right,
                            LayerProofOutput& output, ResidentStats& stats) {
    std::optional<InventoryRoute> candidate;
    const auto plan = Clock::now();
    try {
        candidate.emplace();
        if (!route_inventory(input,left,right,*candidate,output.store.append_only)) candidate.reset();
    } catch (const WorkspaceLimit&) {
        candidate.reset();
    }
    if (!candidate) {
        prove_slice(input, {}, output, stats);
        return;
    }
    const auto& route = *candidate;
    stats.inventory_s += elapsed(plan);
    const bool references = output.store.append_only && input.old.file.resident() && input.latest.file.resident();
    for (const auto& batch : route.batches) {
        const auto fallback = [&] {
            ProofSlice slice;
            slice.low[0] = batch.low;
            slice.high[0] = batch.high;
            prove_slice(input, slice, output, stats);
        };
        if (batch.split) { fallback(); continue; }
        ResidentStats stage{};
        DownloadedGeometry raw, policy, delta, gds;
        Clock::time_point release;
        try {
            const auto start = Clock::now();
            const auto middle = batch.first + batch.sizes[0].polygons;
            const auto upload = [&](unsigned side, unsigned first, unsigned stop) {
                return upload_records(side ? input.latest : input.old, [&](auto emit) {
                    for (auto i = first; i < stop; ++i) {
                        const auto& r = route.records[route.order[i]];
                        emit(*r.shape,r.pose,r.pose.bounds(hierarchy::widen(r.shape->box)));
                    }
                },batch.sizes[side],input.archive ? input.archive->data[side] : nullptr);
            };
            auto p = upload(0,batch.first,middle);
            auto q = upload(1,middle,batch.next);
            const double load_s = elapsed(start);
            compare_resident({}, {}, 1, nullptr, 0, 0, false, stage, raw, policy, delta, gds, release,
                             ResidentMode::inventory, &input.frame, std::move(p), std::move(q),nullptr,nullptr,references);
            stage.input_s += load_s;
        } catch (const WorkspaceLimit&) {
            fallback();
            continue;
        }
        ++stage.proof_batches;
        stage.routed_inventory_records = batch.next-batch.first;
        accumulate(stats, stage);
        if (references) {
            output.append_references(delta.result,
                [&](const GeometryRow& row) {
                    const auto id = row.vertex_offset;
                    if (id >= batch.next-batch.first || unsigned(id >= batch.sizes[0].polygons) != row.kind)
                        throw std::runtime_error("CUDA source inventory reference differs from the admitted input order");
                    const auto& occurrence = route.records[route.order[batch.first+id]];
                    const auto* shape = occurrence.shape;
                    if (shape->points != row.vertex_count)
                        throw std::runtime_error("CUDA source inventory proof changed its reference vertex count");
                    return source_reference(*shape,occurrence.pose);
                });
        } else output.append(delta.result, 0);
    }
}

#include "cuda_exact_band_input.hpp"

std::pair<unsigned, unsigned> choose_tops(const hierarchy::Source& old, const hierarchy::Source& latest,
                                          std::string_view a, std::string_view b) {
    if (a.empty() && b.empty()) {
        std::string_view common;
        for (const auto& x : old.cells) {
            if (x.defined && !x.referenced && std::any_of(latest.cells.begin(), latest.cells.end(),
                [&](const auto& y) { return y.defined && !y.referenced && y.name == x.name; })) {
                if (!common.empty()) { common = {}; break; }
                common = x.name;
            }
        }
        if (!common.empty()) return {old.select_top(common), latest.select_top(common)};
    }
    return {old.select_top(a), latest.select_top(b)};
}

struct RationalSpool {
    SpillSession& session;
    SpillFile file;

    explicit RationalSpool(SpillSession& s) : session(s), file(nullptr,SpillClose{&s,0,false}) {}

    static void write(void* opaque, const void* data, size_t size) {
        auto& self = *static_cast<RationalSpool*>(opaque);
        auto& disk = self.session;
        if (size > disk.limit-disk.live) throw WorkspaceLimit("complete rational evidence exceeds private spill allowance");
        if (!self.file) self.file = spill_file(disk,false);
        disk.live += size;
        disk.peak = std::max(disk.peak,disk.live);
        self.file.get_deleter().bytes += size;
        if (std::fwrite(data,1,size,self.file.get()) != size)
            throw std::runtime_error("unable to write rational evidence staging packet");
    }

    void finish(RationalEvidence& output) {
        if (!file) return;
        finish_spill(file.get());
        const int fd = dup(fileno(file.get()));
        if (fd < 0) throw std::runtime_error("unable to retain rational evidence staging packet");
        output.fd_plus_one = fd+1;
        output.bytes = file.get_deleter().bytes;
    }
};

void compare_files(const char* a_path, const char* b_path, const char* a_name, const char* b_name,
        const hierarchy::Layer* selected, unsigned selected_count, const Allowance* allowances, unsigned allowance_count,
        bool allow_empty, bool require_same_top, bool want_gds, bool standalone, FileResult& result, Clock::time_point& release,
        RationalEvidence* rational, std::future<std::uint64_t>& device_admission) {
    auto* mem = host_allocator();
    set_stage(Stage::input);
    const auto start = Clock::now();
    const auto window = size_t(std::min<std::uint64_t>(256 * 1024, host_budget->remaining() / 8));
    const auto resident = rational && host_budget->remaining() >= (1ull<<30) ? host_budget->remaining()/6 : 0;
    std::future<hierarchy::Source> future;
    if (resident >= (128u<<20)) {
        struct stat left{}, right{};
        if (!stat(a_path,&left) && !stat(b_path,&right) && left.st_size >= (16u<<20) && right.st_size >= (16u<<20))
            future = std::async(std::launch::async,[=] { return hierarchy::Source(b_path,selected,selected_count,mem,window,resident); });
    }
    hierarchy::Source old(a_path, selected, selected_count, mem, window, resident);
    hierarchy::Source latest = future.valid() ? future.get() :
        hierarchy::Source(b_path,selected,selected_count,mem,window,resident);
    const auto [a, b] = choose_tops(old, latest, a_name ? a_name : "", b_name ? b_name : "");
    const auto& before = old.cells[a];
    const auto& after = latest.cells[b];
    if (require_same_top && before.name != after.name) throw std::invalid_argument("selected top names differ");
    const auto summarize = [&](bool residual) {
        if (old.file.resident() && latest.file.resident() &&
            old.file.size() >= (16u<<20) && latest.file.size() >= (16u<<20)) {
            auto other = std::async(std::launch::async,[&] { latest.summarize(b,residual); });
            old.summarize(a,residual);
            other.get();
        } else {
            old.summarize(a,residual);
            latest.summarize(b,residual);
        }
    };
    summarize(false);
    std::pmr::map<hierarchy::Layer, LayerInventory> layers(mem);
    for (const auto& [key, bounds] : before.layers)
        layers[key] = {bounds.polygons, bounds.vertices, 0, 0, key};
    for (const auto& [key, bounds] : after.layers) {
        auto& row = layers[key];
        row.new_count = bounds.polygons;
        row.new_vertices = bounds.vertices;
        row.key = key;
    }
    if (!allow_empty) {
        for (unsigned i = 0; i < selected_count; ++i) {
            if (!layers.count(selected[i])) {
                throw std::invalid_argument("selected layer absent in both inputs: " +
                    std::to_string(selected[i] >> 16) + ":" + std::to_string(selected[i] & 0xffff));
            }
        }
    }
    std::uint64_t total_records = 0;
    for (const auto& [_, info] : layers)
        total_records = hierarchy::plus(total_records, hierarchy::plus(info.old_count, info.new_count));
    result.ingest_s = elapsed(start);
    if (device_admission.valid()) device_budget->set_initial_limit(device_admission.get());
    const bool resident_tier = rational && device_budget->remaining() >= (2ull<<30) && total_records >= 32768;
    DeviceAsyncPool async_pool(resident_tier,rational ? &rational->metrics.pooled_device_peak_bytes : nullptr);
    DeviceAllocationCache reuse(resident_tier && !async_pool.active());
    auto& stats = result.geometry.stats;
    struct ProgressScope {
        bool previous = dense_progress;
        ~ProgressScope() { dense_progress = previous; }
    } progress_scope;
    dense_progress = false;
    set_stage(Stage::inventory);
    const auto proof_start = Clock::now();
    std::unique_ptr<DeviceBuffer<unsigned char>> raw_buffers[2];
    RationalRawDeviceInput raw_device{};
    bool raw_attempted = false;
    const auto ensure_archive = [&] {
        if (raw_attempted) return;
        raw_attempted = true;
        const auto budget = device_budget->remaining();
        if (budget < (1536ull<<20) || !old.file.resident() || !latest.file.resident() || old.file.size() > UINT_MAX ||
            latest.file.size() > UINT_MAX || hierarchy::plus(old.file.size(),latest.file.size()) > budget/3) return;
        const auto upload = Clock::now();
        try {
            const hierarchy::File* file[] = {&old.file,&latest.file};
            for (unsigned side = 0; side < 2; ++side) {
                raw_buffers[side] = std::make_unique<DeviceBuffer<unsigned char>>(file[side]->size());
                raw_buffers[side]->upload(file[side]->resident_data(),file[side]->size());
                raw_device.data[side] = raw_buffers[side]->get();
                raw_device.size[side] = file[side]->size();
            }
        } catch (const WorkspaceLimit&) {
            raw_buffers[0].reset(); raw_buffers[1].reset(); raw_device = {};
        }
        rational->metrics.raw_device_upload_s += elapsed(upload);
    };
    if (resident_tier && hierarchy::plus(old.file.size(),latest.file.size()) >= (64ull<<20) &&
        std::any_of(layers.begin(),layers.end(),[](const auto& entry) {
            return hierarchy::plus(entry.second.old_count,entry.second.new_count) >= 32768;
        })) ensure_archive();
    if (total_records >= 256) prove_aligned(old,latest,a,b,stats,raw_device.data[0] ? &raw_device : nullptr);
    summarize(true);
    const auto proof_s = elapsed(proof_start);
    stats.inventory_s += proof_s;
    if (rational) rational->metrics.inventory_total_s += proof_s;

    SpillSession disk(result.spill_peak, result.inventory_spill_peak);
    RationalSpool rational_spool(disk);
    GeometryOutput coverage(disk, false), policy(disk, true), gds(disk, true);
    GeometryBuilder inventory;
    InventoryStore store(disk,rational != nullptr);
    DownloadedGeometry final_coverage, final_policy, final_inventory, final_gds;
    const auto residual_layers = std::count_if(layers.begin(), layers.end(), [&](const auto& entry) {
        return before.residual.count(entry.first) || after.residual.count(entry.first);
    });
    const auto keep = [&](DownloadedGeometry& packet, unsigned index, auto& builder, DownloadedGeometry& target) {
        if (residual_layers > 1) {
            builder.append(packet.result, index);
        } else {
            for (unsigned j = 0; j < packet.result.counts.rows; ++j) packet.result.rows[j].task = index;
            target.result = packet.release();
        }
    };
    const auto keep_geometry = [&](DownloadedGeometry& packet, unsigned index, GeometryOutput& builder,
                                   DownloadedGeometry& target) {
        const auto n = packet.result.counts;
        if (std::uint64_t(n.rows) * sizeof(GeometryRow) + std::uint64_t(n.vertices) * sizeof(Point) >
                std::min<std::uint64_t>(8u << 20, host_budget->remaining() / 4)) {
            builder.append(packet.result, index);
        } else keep(packet, index, builder, target);
    };
    const auto keep_inventory = [&](DownloadedGeometry& packet, unsigned index, LayerInventory& info) {
        const auto& d = packet.result;
        const auto bytes = (inventory.rows.size() + d.counts.rows) * sizeof(GeometryRow) +
                           (inventory.points.size() + d.counts.vertices) * sizeof(Point);
        if (store.bytes || bytes > std::min<std::uint64_t>(8u << 20, host_budget->remaining() / 4))
            store.append(d.rows, d.counts.rows, d.points, d.counts.vertices, index, info);
        else keep(packet, index, inventory, final_inventory);
    };
    unsigned layer_id = 0;
    bool banded_output = false;
    for (auto& [key, info] : layers) {
        const unsigned index = layer_id++;
        const auto whole_old = layer_bounds(before, key), whole_after = layer_bounds(after, key);
        const auto left = layer_bounds(before, key, true), right = layer_bounds(after, key, true);
        progress_layer = key;
        dense_progress = proof_bytes(left,right) >= (128ull << 20);
        progress("source-inventory",0,left.polygons + right.polygons,true);
        if (!left.polygons && !right.polygons) continue;
        const Box frame = device_box(whole_old.polygons ?
            (whole_after.polygons ? hierarchy::unite(whole_old.box, whole_after.box) : whole_old.box) : whole_after.box);
        std::pmr::vector<Allowance> masks(mem);
        for (unsigned i = 0; i < allowance_count; ++i) {
            if (allowances[i].layer != key) continue;
            auto mask = allowances[i];
            mask.layer = 0;
            masks.push_back(mask);
        }
        DownloadedGeometry raw, classified, delta, gds_rows;
        DeferredCoverage deferred;
        const auto launch = [&](auto query, bool residual, ResidentMode mode, ResidentStats& stage_stats,
                                DownloadedGeometry& input_delta,
                                const std::array<hierarchy::Bounds, 2>* sizes = nullptr,
                                unsigned* context_surplus = nullptr) {
            set_stage(Stage::input);
            const auto load = Clock::now();
            auto p = upload_layer(old, a, key, residual, query, AllRecords{},
                                  sizes ? (*sizes)[0] : count_layer(old, a, key, residual, query));
            auto q = upload_layer(latest, b, key, residual, query, AllRecords{},
                                  sizes ? (*sizes)[1] : count_layer(latest, b, key, residual, query));
            const double input_s = elapsed(load);
            const bool proof = mode == ResidentMode::inventory;
            const auto tag_layer = [&] {
                stage_stats.sparse_witness.layer = key;
                stage_stats.replay_failure.layer = key;
            };
            bool complete;
            try {
                complete = compare_resident({}, {}, 1, proof ? nullptr : masks.data(),
                    proof ? 0 : unsigned(masks.size()), 0, !proof && want_gds, stage_stats,
                    raw, classified, input_delta, gds_rows, release, mode, &frame, std::move(p), std::move(q),
                    &deferred, context_surplus);
            } catch (...) {
                tag_layer();
                throw;
            }
            tag_layer();
            stage_stats.input_s += input_s;
            return complete;
        };
        bool reduced = rational || total_records >= 32768 || proof_bytes(left,right) > (32ull << 20);
        const bool proved_inventory = reduced;
        bool spilled = false;
        bool context_too_large = false;
        bool replay_sensitive = false;
        const auto resident_limit = std::min(device_budget->remaining(), host_budget->remaining());
        if (reduced) {
            const auto inventory_started = Clock::now();
            if (rational && left.polygons+right.polygons >= 32768) ensure_archive();
            ResidentStats proof{};
            CoverageWindows damage(frame);
            try {
                if (proof_bytes(left, right) <= proof_window(rational != nullptr)) {
                    launch(AllBoxes{}, true, ResidentMode::inventory, proof, delta);
                    const auto& d = delta.result;
                    damage.add(d);
                    if (d.counts.rows * sizeof(GeometryRow) + d.counts.vertices * sizeof(Point) >
                            std::min<std::uint64_t>(8u << 20, host_budget->remaining() / 4)) {
                        store.append(d.rows, d.counts.rows, d.points, d.counts.vertices, index, info);
                        DownloadedGeometry retired;
                        retired.result = delta.release();
                        spilled = true;
                    }
                } else {
                    LayerProofOutput parts{store, info, index, damage};
                    const ProofLayer task{old,latest,a,b,key,frame,raw_device.data[0] ? &raw_device : nullptr};
                    if (!prove_resident_references(task,left,right,parts,proof))
                        prove_routed_inventory(task,left,right,parts,proof);
                    spilled = parts.spilled;
                    if (!spilled) {
                        sort_inventory(parts.parts);
                        parts.parts.finish(delta);
                    }
                }
            } catch (...) {
                accumulate(stats, proof);
                throw;
            }
            accumulate(stats, proof);
            replay_sensitive = proof.sensitive_layers != 0;
            progress("verified-inventory",proof.changed_records,left.polygons + right.polygons,true);
            if (disk.live) progress("private-spill-bytes", disk.live, SpillSession::limit, true);
            if (rational) {
                const auto coverage_started = Clock::now();
                rational->metrics.inventory_total_s += elapsed(inventory_started);
                if (damage.count()) {
                    auto windows = damage.take_index(false,true);
                    struct Scope { const CoverageWindows& bins; const WindowIndex& tree; } scope{damage,windows};
                    std::pmr::vector<RationalMask> policy_masks(mem);
                    for (const auto& mask : masks)
                        policy_masks.push_back({source_box(mask.box),mask.directions,mask.whole_layer,mask.halo});
                    compare_rational_layer(old,a,latest,b,key,index,policy_masks.data(),unsigned(policy_masks.size()),
                        &scope,[](const void* ctx, RationalBox box) {
                            const auto& lookup = *static_cast<const Scope*>(ctx);
                            return lookup.bins.quick_hit(box) || lookup.tree(box);
                        },
                        damage.count(),raw_device.data[0] ? &raw_device : nullptr,&rational_spool,RationalSpool::write,
                        rational->metrics);
                }
                rational->metrics.coverage_total_s += elapsed(coverage_started);
                if (!spilled) keep_inventory(delta,index,info);
                continue;
            }
            // Inventory was already counted across the complete layer.
            if (!proof.sensitive_layers) {
                set_stage(Stage::context);
                const auto context_start = Clock::now();
                if (!damage.count()) {
                    if (!spilled) keep_inventory(delta, index, info);
                    continue;
                }
                auto windows = damage.take_index();
                const std::array sizes{count_layer(old, a, key, false, std::cref(windows)),
                                       count_layer(latest, b, key, false, std::cref(windows))};
                const auto bytes = proof_bytes(sizes[0], sizes[1]);
                // A broad context would repeat most of the complete layer's
                // inventory proof. Admit it directly in bounded Y bands.
                context_too_large = bytes > std::min(device_budget->remaining(), host_budget->remaining()) ||
                    (bytes > (128u << 20) && bytes >= proof_bytes(whole_old, whole_after) / 2);
                const double context_s = elapsed(context_start);
                ResidentStats local{};
                DownloadedGeometry unused;
                unsigned selected_surplus = 0;
                const auto decline_context = [&] {
                    raw.clear();
                    classified.clear();
                    gds_rows.clear();
                    deferred.pending.clear();
                    deferred.settled.clear();
                    local.status = Status::ok;
                    local.sparse_decline = 2;
                    context_too_large = true;
                    reduced = false;
                };
                try {
                    reduced = !context_too_large && launch(std::cref(windows), false, ResidentMode::closed_context,
                                                           local, unused, &sizes, &selected_surplus);
                } catch (const WorkspaceLimit&) {
                    // Admission for optional context index/sort scratch can
                    // be tighter than the packed source estimate.
                    decline_context();
                } catch (const std::runtime_error&) {
                    if (local.status != Status::workspace_exhausted) {
                        accumulate(stats, local);
                        throw;
                    }
                    decline_context();
                } catch (...) {
                    accumulate(stats, local);
                    throw;
                }
                local.context_s += context_s;
                if (!context_too_large && selected_surplus != damage.count())
                    throw std::runtime_error("closed context inventory does not match the full proof");
                local.changed_records = 0;
                if (!reduced) local.coverage_batches = 0;
                accumulate(stats, local);
            } else {
                reduced = false;
            }
        }
        if (!reduced) {
            set_stage(Stage::input);
            ResidentStats full{};
            try {
                // Large undecided coverage needs streamed source edge slots
                // and original global minima, regardless of output storage.
                if (context_too_large || (proved_inventory && proof_bytes(whole_old, whole_after) >
                                          std::min<std::uint64_t>(16u << 20, resident_limit))) {
                    banded_output = true;
                    dense_layer({old,latest,a,b,key,frame},masks.data(),masks.size(),want_gds,!replay_sensitive,
                                standalone,coverage,policy,gds,index,full,release);
                } else if (proved_inventory) {
                    DownloadedGeometry unused;
                    launch(AllBoxes{}, false, ResidentMode::coverage_only, full, unused);
                } else launch(AllBoxes{}, false, ResidentMode::unsplit, full, delta);
            } catch (...) {
                accumulate(stats, full);
                throw;
            }
            accumulate(stats, full);
        }
        set_stage(Stage::download);
        keep_geometry(raw, index, coverage, final_coverage);
        keep_geometry(classified, index, policy, final_policy);
        if (!spilled) keep_inventory(delta, index, info);
        keep_geometry(gds_rows, index, gds, final_gds);
    }
    if (!total_records) {
        PackedLayer empty;
        empty.reserve(0, 0);
        DownloadedGeometry a, b, c, d;
        ResidentStats probe{};
        auto input = empty.input();
        input.local_layer_count = 0;
        compare_resident(input, input, 0, nullptr, 0, 0, false, probe, a, b, c, d, release, ResidentMode::inventory);
        accumulate(stats, probe);
    }
    old.file.verify_unchanged();
    latest.file.verify_unchanged();
    set_stage(Stage::download);
    if (residual_layers > 1 || banded_output || coverage.spilled)
        coverage.finish(final_coverage, result.geometry_fd_plus_one[0], result.geometry_largest[0], banded_output);
    if (residual_layers > 1 || banded_output || policy.spilled)
        policy.finish(final_policy, result.geometry_fd_plus_one[1], result.geometry_largest[1], banded_output);
    if (!store.bytes && residual_layers > 1) inventory.finish(final_inventory);
    if (residual_layers > 1 || banded_output || gds.spilled)
        gds.finish(final_gds, result.geometry_fd_plus_one[2], result.geometry_largest[2], banded_output);
    if (store.bytes) {
        unsigned first = 0;
        unsigned layer = 0;
        for (auto& [_,info] : layers) {
            unsigned end = first, vertices = 0;
            while (end < inventory.rows.size() && inventory.rows[end].task == layer)
                vertices += inventory.rows[end++].vertex_count;
            if (end > first) store.append(inventory.rows.data()+first,end-first,inventory.points.data(),vertices,layer,info);
            first = end;
            ++layer;
        }
    }
    auto a_string = host_array<char>(before.name.size() + 1);
    auto b_string = host_array<char>(after.name.size() + 1);
    std::memcpy(a_string.get(), before.name.c_str(), before.name.size() + 1);
    std::memcpy(b_string.get(), after.name.c_str(), after.name.size() + 1);
    auto layer_rows = host_array<LayerInventory>(layers.size());
    unsigned i = 0;
    for (const auto& [_, info] : layers) layer_rows.get()[i++] = info;
    if (store.bytes) {
        result.spill_fd_plus_one = store.finish() + 1;
        result.largest_spilled_row = store.largest;
        result.spill_peak = disk.peak;
    }
    if (rational) {
        rational_spool.finish(*rational);
        if (store.referenced_rows) {
            rational->metrics.inventory_reference_rows = store.referenced_rows;
            rational->snapshots[0] = {old.file.take_resident(),old.file.size()};
            rational->snapshots[1] = {latest.file.take_resident(),latest.file.size()};
        }
    }
    result.layers = layer_rows.release();
    result.layer_count = unsigned(layers.size());
    result.old_top = a_string.release();
    result.new_top = b_string.release();
    result.geometry.coverage = final_coverage.release();
    result.geometry.policy = final_policy.release();
    result.geometry.inventory = final_inventory.release();
    if (store.bytes) result.geometry.inventory.counts = store.counts;
    result.geometry.gds = final_gds.release();
    release = Clock::now();
}

}  // namespace gdsdiff::cuda_exact
