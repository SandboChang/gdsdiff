#pragma once

#include "../gds_hierarchical_input.hpp"
#include <functional>

// Included after the resident comparison primitives in cuda_exact.cu.
namespace gdsdiff::cuda_exact {
namespace hierarchy = hierarchical_input;

struct LayerInventory {
    std::uint64_t old_count, old_vertices, new_count, new_vertices;
    unsigned key;
};

struct FileResult {
    ResidentResult geometry;
    LayerInventory* layers;
    char* old_top;
    char* new_top;
    unsigned layer_count;
    double ingest_s;
};

struct PairRange {
    unsigned first, count;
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

bool align_placements(const hierarchy::Source& old, const hierarchy::Source& latest, unsigned a, unsigned b,
                      std::pmr::vector<unsigned>& left, std::pmr::vector<unsigned>& right) {
    if (left[a] != UINT32_MAX || right[b] != UINT32_MAX) return left[a] == b && right[b] == a;
    left[a] = b;
    right[b] = a;
    const auto& ar = old.cells[a].refs;
    const auto& br = latest.cells[b].refs;
    if (ar.size() != br.size()) return false;
    for (size_t i = 0; i < ar.size(); ++i) {
        if (!ar[i].same_placements(br[i]) || !align_placements(old, latest, ar[i].child, br[i].child, left, right)) return false;
    }
    return true;
}

bool raw_candidate(const hierarchy::Shape& a, const hierarchy::Shape& b) {
    return a.layer == b.layer && a.raw_count == b.raw_count &&
        a.box.x0 == b.box.x0 && a.box.y0 == b.box.y0 && a.box.x1 == b.box.x1 && a.box.y1 == b.box.y1;
}

void prove_aligned(hierarchy::Source& old, hierarchy::Source& latest, unsigned old_top, unsigned new_top,
                   ResidentStats& stats) {
    auto* mem = host_allocator();
    std::pmr::vector<unsigned> a(old.cells.size(), UINT32_MAX, mem), b(latest.cells.size(), UINT32_MAX, mem);
    if (!align_placements(old, latest, old_top, new_top, a, b)) return;
    const auto available = std::min(host_budget->remaining() / 5, device_budget->remaining() / 3);
    if (available < 128 * 1024) return;
    const auto small_pair = old.file.size() + latest.file.size() <= (16ull << 20);
    const size_t capacity = std::min<std::uint64_t>(small_pair ? 192 * 1024 : 1024 * 1024, available) / sizeof(std::uint64_t);
    const unsigned pair_limit = std::min<size_t>(capacity / 4, 32768);
    std::pmr::vector<std::uint64_t> before(capacity, mem), after(capacity, mem);
    std::pmr::vector<PairRange> ranges(mem);
    std::pmr::vector<std::pair<hierarchy::Shape*, hierarchy::Shape*>> shapes(mem);
    std::pmr::vector<unsigned char> equal(pair_limit, mem);
    ranges.reserve(pair_limit);
    shapes.reserve(pair_limit);
    DeviceBuffer<std::uint64_t> d_before(capacity), d_after(capacity);
    DeviceBuffer<PairRange> d_ranges(pair_limit);
    DeviceBuffer<unsigned char> d_equal(pair_limit);
    size_t words = 0;
    const auto flush = [&]() {
        if (ranges.empty()) return;
        d_before.upload(before.data(), words);
        d_after.upload(after.data(), words);
        d_ranges.upload(ranges.data(), ranges.size());
        prove_raw_pairs<<<blocks(unsigned(ranges.size())), 256>>>(
            d_before.get(), d_after.get(), d_ranges.get(), unsigned(ranges.size()), d_equal.get());
        d_equal.download(equal.data(), ranges.size());
        stats.input_bytes += 2 * words * sizeof(std::uint64_t) + ranges.size() * sizeof(PairRange);
        ++stats.proof_batches;
        for (size_t i = 0; i < shapes.size(); ++i) {
            if (!equal[i]) continue;
            shapes[i].first->paired = shapes[i].second->paired = true;
            ++stats.paired_shapes;
        }
        words = 0;
        ranges.clear();
        shapes.clear();
    };
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == UINT32_MAX) continue;
        ++stats.paired_cells;
        auto& left = old.cells[i].shapes;
        auto& right = latest.cells[a[i]].shapes;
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
            if (words + p.raw_count > capacity || ranges.size() == pair_limit) flush();
            const auto bytes = size_t(p.raw_count) * sizeof(std::uint64_t);
            std::memcpy(before.data() + words, old.file.read(p.offset, bytes), bytes);
            std::memcpy(after.data() + words, latest.file.read(q.offset, bytes), bytes);
            ranges.push_back({unsigned(words), p.raw_count});
            shapes.emplace_back(&p, &q);
            words += p.raw_count;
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
    void visit(unsigned node, hierarchy::Box box, const Hit& hit) const {
        const auto& entry = tree_[node];
        if (!entry.polygons || !hierarchy::touches(box, entry.box)) return;
        if (node >= leaves_) hit(node - leaves_);
        else { visit(node * 2, box, hit); visit(node * 2 + 1, box, hit); }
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
    explicit WindowIndex(const SweepResult& surplus) {
        std::pmr::vector<hierarchy::Box> boxes(host_allocator());
        boxes.reserve(surplus.counts.rows);
        for (unsigned i = 0; i < surplus.counts.rows; ++i)
            if (surplus.rows[i].vertex_count >= 3) boxes.push_back(source_box(surplus.rows[i].box));
        const auto order = [](auto a, auto b) { return a.x0 != b.x0 ? a.x0 < b.x0 : a.y0 < b.y0; };
        std::sort(boxes.begin(), boxes.end(), order);
        build(boxes);
        std::pmr::vector<unsigned> parents(boxes.size(), host_allocator());
        for (unsigned i = 0; i < parents.size(); ++i) parents[i] = i;
        const auto root = [&](unsigned i) {
            while (i != parents[i]) { parents[i] = parents[parents[i]]; i = parents[i]; }
            return i;
        };
        for (unsigned i = 0; i < boxes.size(); ++i)
            visit(1, boxes[i], [&](unsigned j) { if (j < i) parents[root(i)] = root(j); });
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
    bool empty() const { return !tree_[1].polygons; }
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

template<class Query, class Accept>
std::unique_ptr<ResidentInput> upload_layer(hierarchy::Source& source, unsigned top, hierarchy::Layer layer,
        bool residual, const Query& query, const Accept& accept, hierarchy::Bounds size) {
    if (size.polygons > INT_MAX || size.vertices > INT_MAX)
        throw std::range_error("exact sweep requires a layer within the packed CUDA index range");
    device_budget->admit(PackedLayer::bytes(size.polygons, size.vertices) + sizeof(unsigned));
    const unsigned layer_map = 0;
    auto resident = std::make_unique<ResidentInput>(size.polygons, size.vertices, &layer_map, 1);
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
    source.visit(top, {}, layer, residual, query, [&](const auto& shape, auto place, auto box) {
        if (!accept(shape, box)) return;
        if (batch.boxes.size() == record_limit || batch.points.size() + shape.points > vertex_limit) flush();
        batch.append(source, shape, place, box);
    });
    if (!batch.boxes.empty() || !polygons) flush();
    if (polygons != size.polygons || vertices != size.vertices)
        throw std::runtime_error("normalized input does not match planned hierarchy counts");
    return resident;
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
    result.sparse_declined_groups += layer.sparse_declined_groups;
    result.sparse_fractional_groups += layer.sparse_fractional_groups;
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
};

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
                        GeometryBuilder& output, ResidentStats& stats) {
    auto* alloc = host_allocator();
    PackedLayer polygon;
    polygon.reserve(1, length);
    std::pmr::vector<Point> previous(alloc), pivot(alloc), key(alloc);
    previous.reserve(length); pivot.reserve(length); key.reserve(length);
    const auto walk = [&](const auto& emit) {
        for (unsigned side = 0; side < 2; ++side) {
            auto& source = side ? input.latest : input.old;
            source.visit(side ? input.b : input.a, {}, input.layer, true, slice,
                [&](const auto& shape, auto place, auto box) {
                    if (!slice.includes(shape, box)) return;
                    polygon.clear();
                    polygon.append(source, shape, place, box);
                    const PathRef path{polygon.points.data(), length};
                    const auto cycle = canonical_cycle(path);
                    key.clear();
                    for (unsigned i = 0; i < length; ++i) key.push_back(path.points[cycle_index(cycle, i, length)]);
                    emit(side, source, shape, place, box);
                });
        }
    };
    const auto less = [](const auto& a, const auto& b) {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(), less_point);
    };
    for (;;) {
        // Anchor and length can coincide for arbitrarily many distinct
        // records. Route by the full canonical key when that bucket is too
        // large. The routing pass does not certify any match.
        pivot.clear();
        walk([&](auto, auto&, const auto&, auto, auto) {
            if ((previous.empty() || less(previous, key)) && (pivot.empty() || less(key, pivot))) pivot = key;
        });
        if (pivot.empty()) return;
        const auto at_pivot = [&]() { return std::equal(key.begin(), key.end(), pivot.begin(), same_point); };
        const auto path_bytes = std::uint64_t(length) * sizeof(Point);
        const auto target = std::min({512ull * 1024, static_cast<unsigned long long>(host_budget->remaining() / 3),
                                      static_cast<unsigned long long>(device_budget->remaining() / 3)});
        if (path_bytes > target) throw std::runtime_error("one full vertex key exceeds inventory proof budget");
        const unsigned limit = unsigned(target / path_bytes);
        std::uint64_t counts[2]{};
        {
            set_stage(Stage::inventory);
            DeviceBuffer<Point> d_key(length), d_paths(size_t(limit) * length);
            DeviceBuffer<unsigned> bad(1);
            d_key.upload(pivot.data(), length);
            bad.clear(1);
            std::pmr::vector<Point> batch(alloc);
            std::pmr::vector<Point> first_path(alloc);
            batch.reserve(size_t(limit) * length);
            unsigned copies = 0;
            std::uint64_t pending[2]{};
            const auto flush = [&]() {
                if (!copies) return;
                d_paths.upload(batch.data(), batch.size());
                verify_repeated_key<<<blocks(copies), 256>>>(d_paths.get(), copies, d_key.get(), length, bad.get());
                unsigned mismatch = 0;
                bad.download(&mismatch, 1);
                if (mismatch) throw std::runtime_error("CUDA full-vertex key proof failed");
                for (unsigned side = 0; side < 2; ++side) {
                    counts[side] = hierarchy::plus(counts[side], pending[side]);
                    pending[side] = 0;
                }
                ++stats.proof_batches;
                stats.input_bytes += batch.size() * sizeof(Point);
                copies = 0;
                batch.clear();
            };
            bool reordered = false;
            walk([&](unsigned side, auto&, const auto&, auto, auto) {
                if (!at_pivot()) return;
                if (first_path.empty()) first_path = polygon.points;
                else reordered |= !std::equal(polygon.points.begin(), polygon.points.end(), first_path.begin(), same_point);
                if (copies == limit) flush();
                batch.insert(batch.end(), polygon.points.begin(), polygon.points.end());
                ++copies;
                ++pending[side];
            });
            flush();
            if (length >= 3 && (reordered || counts[0] != counts[1])) {
                const auto box = polygon.boxes[0];
                const auto w = std::uint64_t(box.x1) - std::uint64_t(box.x0), h = std::uint64_t(box.y1) - std::uint64_t(box.y0);
                __int128 area = 0;
                for (unsigned i = 0; i < length; ++i) {
                    const auto p = pivot[i], q = pivot[(i + 1) % length];
                    area += __int128(p.x) * q.y - __int128(p.y) * q.x;
                }
                if (!area || double(w) * double(h) * (2.0 * length) >= 0x1p52) stats.sensitive_layers = 1;
            }
        }
        const unsigned surplus_side = counts[1] > counts[0];
        auto surplus = counts[surplus_side] - counts[1 - surplus_side];
        if (surplus) {
            PackedLayer batch, empty;
            empty.reserve(0, 0);
            const unsigned max_rows = std::min<std::uint64_t>(limit, surplus);
            batch.reserve(max_rows, length * std::uint64_t(max_rows));
            const auto flush = [&]() {
                if (batch.boxes.empty()) return;
                const auto before = surplus_side ? empty.input() : batch.input();
                const auto after = surplus_side ? batch.input() : empty.input();
                DownloadedGeometry raw, policy, delta, gds;
                Clock::time_point release;
                ResidentStats stage{};
                compare_resident(before, after, 1, nullptr, 0, 0, false, stage, raw, policy, delta, gds, release,
                                 ResidentMode::inventory, &input.frame);
                accumulate(stats, stage);
                output.append(delta.result, 0);
                batch.clear();
            };
            walk([&](unsigned side, auto& source, const auto& shape, auto place, auto box) {
                if (side != surplus_side || !surplus || !at_pivot()) return;
                batch.append(source, shape, place, box);
                --surplus;
                if (batch.boxes.size() == max_rows) flush();
            });
            flush();
            if (surplus) throw std::runtime_error("verified record multiplicity changed during evidence replay");
        }
        previous.swap(pivot);
    }
}

std::uint64_t proof_bytes(hierarchy::Bounds a, hierarchy::Bounds b) {
    const auto records = hierarchy::plus(a.polygons, b.polygons), vertices = hierarchy::plus(a.vertices, b.vertices);
    return hierarchy::plus(1024, hierarchy::plus(hierarchy::times(records, 256), hierarchy::times(vertices, 32)));
}

void prove_slice(const ProofLayer& input, ProofSlice slice, GeometryBuilder& output, ResidentStats& stats) {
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
    const auto limit = std::min<std::uint64_t>(32ull << 20, device_budget->remaining());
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
    const auto mid = low[axis] + (high[axis] - low[axis]) / 2;
    auto left = slice;
    left.high[axis] = mid;
    slice.low[axis] = mid + 1;
    prove_slice(input, left, output, stats);
    prove_slice(input, slice, output, stats);
}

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

void compare_files(const char* a_path, const char* b_path, const char* a_name, const char* b_name,
        const hierarchy::Layer* selected, unsigned selected_count, const Allowance* allowances, unsigned allowance_count,
        bool allow_empty, bool require_same_top, bool want_gds, FileResult& result, Clock::time_point& release) {
    auto* mem = host_allocator();
    set_stage(Stage::input);
    const auto start = Clock::now();
    const auto window = size_t(std::min<std::uint64_t>(256 * 1024, host_budget->remaining() / 8));
    hierarchy::Source old(a_path, selected, selected_count, mem, window);
    hierarchy::Source latest(b_path, selected, selected_count, mem, window);
    const auto [a, b] = choose_tops(old, latest, a_name ? a_name : "", b_name ? b_name : "");
    const auto& before = old.cells[a];
    const auto& after = latest.cells[b];
    if (require_same_top && before.name != after.name) throw std::invalid_argument("selected top names differ");
    old.summarize(a);
    latest.summarize(b);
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
    auto& stats = result.geometry.stats;
    set_stage(Stage::inventory);
    const auto proof_start = Clock::now();
    if (total_records >= 256) prove_aligned(old, latest, a, b, stats);
    old.summarize(a, true);
    latest.summarize(b, true);
    stats.inventory_s += elapsed(proof_start);

    GeometryBuilder coverage, policy, inventory, gds;
    DownloadedGeometry final_coverage, final_policy, final_inventory, final_gds;
    const auto residual_layers = std::count_if(layers.begin(), layers.end(), [&](const auto& entry) {
        return before.residual.count(entry.first) || after.residual.count(entry.first);
    });
    const auto keep = [&](DownloadedGeometry& packet, unsigned index, GeometryBuilder& builder, DownloadedGeometry& target) {
        if (residual_layers > 1) {
            builder.append(packet.result, index);
        } else {
            for (unsigned j = 0; j < packet.result.counts.rows; ++j) packet.result.rows[j].task = index;
            target.result = packet.release();
        }
    };
    unsigned layer_id = 0;
    for (const auto& [key, info] : layers) {
        const unsigned index = layer_id++;
        const auto whole_old = layer_bounds(before, key), whole_after = layer_bounds(after, key);
        const auto left = layer_bounds(before, key, true), right = layer_bounds(after, key, true);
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
                                DownloadedGeometry& input_delta) {
            set_stage(Stage::input);
            const auto load = Clock::now();
            auto p = upload_layer(old, a, key, residual, query, AllRecords{}, count_layer(old, a, key, residual, query));
            auto q = upload_layer(latest, b, key, residual, query, AllRecords{}, count_layer(latest, b, key, residual, query));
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
                    raw, classified, input_delta, gds_rows, release, mode, &frame, std::move(p), std::move(q), &deferred);
            } catch (...) {
                tag_layer();
                throw;
            }
            tag_layer();
            stage_stats.input_s += input_s;
            return complete;
        };
        bool reduced = total_records >= 32768;
        if (reduced) {
            ResidentStats proof{};
            try {
                if (proof_bytes(left, right) <= std::min<std::uint64_t>(32ull << 20, device_budget->remaining())) {
                    launch(AllBoxes{}, true, ResidentMode::inventory, proof, delta);
                } else {
                    GeometryBuilder parts;
                    prove_slice({old, latest, a, b, key, frame}, {}, parts, proof);
                    // Partition order is an allocator choice, not an artifact order.
                    std::sort(parts.rows.begin(), parts.rows.end(), [&](const auto& x, const auto& y) {
                        if (x.kind != y.kind) return x.kind > y.kind;
                        if (x.box.x0 != y.box.x0) return x.box.x0 < y.box.x0;
                        if (x.box.y0 != y.box.y0) return x.box.y0 < y.box.y0;
                        if (x.box.x1 != y.box.x1) return x.box.x1 < y.box.x1;
                        if (x.box.y1 != y.box.y1) return x.box.y1 < y.box.y1;
                        const PathRef a{parts.points.data() + x.vertex_offset, x.vertex_count};
                        const PathRef b{parts.points.data() + y.vertex_offset, y.vertex_count};
                        const auto ai = canonical_cycle(a), bi = canonical_cycle(b);
                        for (unsigned i = 0; i < std::min(a.count, b.count); ++i) {
                            const auto p = a.points[cycle_index(ai, i, a.count)], q = b.points[cycle_index(bi, i, b.count)];
                            if (!same_point(p, q)) return less_point(p, q);
                        }
                        if (a.count != b.count) return a.count < b.count;
                        return x.vertex_offset < y.vertex_offset;
                    });
                    parts.finish(delta);
                }
            } catch (...) {
                accumulate(stats, proof);
                throw;
            }
            accumulate(stats, proof);
            // Inventory was already counted across the complete layer.
            stats.changed_records -= proof.changed_records;
            if (!proof.sensitive_layers) {
                set_stage(Stage::context);
                const auto context_start = Clock::now();
                WindowIndex windows(delta.result);
                if (windows.empty()) {
                    keep(delta, index, inventory, final_inventory);
                    stats.changed_records += proof.changed_records;
                    continue;
                }
                const double context_s = elapsed(context_start);
                ResidentStats local{};
                DownloadedGeometry repeated_inventory;
                try {
                    reduced = launch(std::cref(windows), false, ResidentMode::closed_context, local, repeated_inventory);
                } catch (...) {
                    accumulate(stats, local);
                    throw;
                }
                local.context_s += context_s;
                if (reduced) {
                    const auto active = [](const SweepResult& packet) {
                        unsigned count = 0;
                        for (unsigned i = 0; i < packet.counts.rows; ++i)
                            count += packet.rows[i].vertex_count >= 3;
                        return count;
                    };
                    if (active(delta.result) != active(repeated_inventory.result))
                        throw std::runtime_error("closed context inventory does not match the full proof");
                }
                local.changed_records = 0;
                if (!reduced) local.coverage_batches = 0;
                accumulate(stats, local);
            } else {
                reduced = false;
            }
            if (reduced) stats.changed_records += proof.changed_records;
        }
        if (!reduced) {
            GeometryDelete{}(&delta.result);
            delta.result = {};
            set_stage(Stage::input);
            ResidentStats full{};
            try {
                launch(AllBoxes{}, false, ResidentMode::unsplit, full, delta);
            } catch (...) {
                accumulate(stats, full);
                throw;
            }
            accumulate(stats, full);
        }
        set_stage(Stage::download);
        keep(raw, index, coverage, final_coverage);
        keep(classified, index, policy, final_policy);
        keep(delta, index, inventory, final_inventory);
        keep(gds_rows, index, gds, final_gds);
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
    if (residual_layers > 1) {
        coverage.finish(final_coverage);
        policy.finish(final_policy);
        inventory.finish(final_inventory);
        gds.finish(final_gds);
    }
    auto a_string = host_array<char>(before.name.size() + 1);
    auto b_string = host_array<char>(after.name.size() + 1);
    std::memcpy(a_string.get(), before.name.c_str(), before.name.size() + 1);
    std::memcpy(b_string.get(), after.name.c_str(), after.name.size() + 1);
    auto layer_rows = host_array<LayerInventory>(layers.size());
    unsigned i = 0;
    for (const auto& [_, info] : layers) layer_rows.get()[i++] = info;
    result.layers = layer_rows.release();
    result.layer_count = unsigned(layers.size());
    result.old_top = a_string.release();
    result.new_top = b_string.release();
    result.geometry.coverage = final_coverage.release();
    result.geometry.policy = final_policy.release();
    result.geometry.inventory = final_inventory.release();
    result.geometry.gds = final_gds.release();
    release = Clock::now();
}

}  // namespace gdsdiff::cuda_exact
