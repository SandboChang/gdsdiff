#pragma once

#include "cuda_exact_geometry.cuh"

namespace gdsdiff::cuda_exact {

struct PolygonInput {
    const Point* points;
    const std::uint64_t* offsets;
    const unsigned* layers;
    const Box* boxes;
    const unsigned* layer_map;
    unsigned polygon_count;
    unsigned local_layer_count;
    std::uint64_t point_count;
};

struct Record {
    PathRef path;
    Box box;
    unsigned layer;
    unsigned cycle;
    unsigned orientation_sensitive;
};

struct LayerInfo {
    Box box;
    unsigned changes;
    unsigned unsplit_sensitive;
};

__host__ __device__ bool same_point(Point a, Point b) { return a.x == b.x && a.y == b.y; }

__host__ __device__ bool less_point(Point a, Point b) { return a.x < b.x || (a.x == b.x && a.y < b.y); }

__host__ __device__ unsigned cycle_index(unsigned start, unsigned advance, unsigned n) {
    if (start & 0x80000000) {
        start &= 0x7fffffff;
        return advance <= start ? start - advance : n - (advance - start);
    }
    return advance < n - start ? start + advance : advance - (n - start);
}

__host__ __device__ unsigned least_cycle(PathRef path, bool reverse) {
    const unsigned n = path.count;
    unsigned i = 0, j = 1, prefix = 0;
    while (i < n && j < n && prefix < n) {
        const unsigned a = cycle_index(i, prefix, n);
        const unsigned b = cycle_index(j, prefix, n);
        const auto p = path.points[reverse ? n - 1 - a : a];
        const auto q = path.points[reverse ? n - 1 - b : b];
        if (same_point(p, q)) {
            ++prefix;
            continue;
        }
        if (less_point(p, q)) {
            j += prefix + 1;
            if (j <= i) j = i + 1;
        } else {
            i += prefix + 1;
            if (i <= j) i = j + 1;
        }
        prefix = 0;
    }
    const unsigned start = i < j ? i : j;
    return reverse ? (n - 1 - start) | 0x80000000 : start;
}

__host__ __device__ unsigned canonical_cycle(PathRef path) {
    if (!path.count) return 0;
    const auto forward = least_cycle(path, false);
    const auto reverse = least_cycle(path, true);
    for (unsigned i = 0; i < path.count; ++i) {
        const auto a = path.points[cycle_index(forward, i, path.count)];
        const auto b = path.points[cycle_index(reverse, i, path.count)];
        if (!same_point(a, b)) return less_point(a, b) ? forward : reverse;
    }
    return forward;
}

__device__ Point canonical_point(const Record& record, unsigned i) {
    return record.path.points[cycle_index(record.cycle, i, record.path.count)];
}

__device__ int compare_cycles(const Record& a, const Record& b) {
    const unsigned count = min(a.path.count, b.path.count);
    for (unsigned i = 0; i < count; ++i) {
        const auto p = canonical_point(a, i);
        const auto q = canonical_point(b, i);
        if (!same_point(p, q)) return less_point(p, q) ? -1 : 1;
    }
    return (a.path.count > b.path.count) - (a.path.count < b.path.count);
}

__device__ bool equal_records(const Record& a, const Record& b) {
    if (a.path.count != b.path.count || a.layer != b.layer ||
        a.box.x0 != b.box.x0 || a.box.x1 != b.box.x1 || a.box.y0 != b.box.y0 || a.box.y1 != b.box.y1)
        return false;
    return compare_cycles(a, b) == 0;
}

__host__ __device__ Box empty_box() { return {INT64_MAX, INT64_MAX, INT64_MIN, INT64_MIN}; }

__device__ bool contact(Box a, Box b) {
    return a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
}

__host__ __device__ Box box_union(Box a, Box b) {
    return {min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1)};
}

__device__ int compare_box(Box a, Box b) {
    if (a.x0 != b.x0) return a.x0 < b.x0 ? -1 : 1;
    if (a.y0 != b.y0) return a.y0 < b.y0 ? -1 : 1;
    if (a.x1 != b.x1) return a.x1 < b.x1 ? -1 : 1;
    return (a.y1 > b.y1) - (a.y1 < b.y1);
}

__device__ void include_box(Box& a, Box b) {
    // CUDA's signed min/max overload takes long long on platforms with 64-bit long.
    atomicMin(reinterpret_cast<long long*>(&a.x0), b.x0);
    atomicMin(reinterpret_cast<long long*>(&a.y0), b.y0);
    atomicMax(reinterpret_cast<long long*>(&a.x1), b.x1);
    atomicMax(reinterpret_cast<long long*>(&a.y1), b.y1);
}

__device__ std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void init_layers(LayerInfo* layers, unsigned count) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < count) layers[id] = {empty_box(), 0, 0};
}

__global__ void prepare_records(PolygonInput old, PolygonInput latest, Record* records,
                                std::uint64_t* hashes, unsigned* indices, LayerInfo* layers,
                                unsigned layer_count, unsigned* invalid) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= old.polygon_count + latest.polygon_count) return;
    const bool after = id >= old.polygon_count;
    const auto input = after ? latest : old;
    const unsigned index = after ? id - old.polygon_count : id;
    const auto begin = input.offsets[index];
    const auto end = input.offsets[index + 1];
    const auto lid = input.layers[index];
    if (end < begin || end > input.point_count || end - begin > INT_MAX ||
        lid >= input.local_layer_count || input.layer_map[lid] >= layer_count) {
        atomicExch(invalid, 1u);
        return;
    }
    const unsigned layer = input.layer_map[lid];
    const PathRef path{end == begin ? nullptr : input.points + begin, unsigned(end - begin)};
    const auto cycle = canonical_cycle(path);
    const auto box = input.boxes[index];
    auto h = mix((std::uint64_t(layer) << 32) | path.count);
    for (unsigned i = 0; i < path.count; ++i) {
        const Point point = path.points[cycle_index(cycle, i, path.count)];
        h = (h ^ std::uint64_t(point.x)) * 0x100000001b3ULL;
        h = (h ^ std::uint64_t(point.y)) * 0x100000001b3ULL;
    }
    // Exact cyclic/winding equivalence is safe for coverage if the signed
    // triangle fan is integer-exact in the oracle and has nonzero sign.
    unsigned sensitive = 0;
    if (path.count >= 3) {
        long long w, h;
        if (!local_coordinate(box.x1, box.x0, w) || !local_coordinate(box.y1, box.y0, h) ||
            w < 0 || h < 0 || double(w) * double(h) * (2.0 * path.count) >= 0x1p52) {
            sensitive = 1;
        } else {
            long long area = 0;
            const Point base = path.points[0];
            Point a = path.points[1];
            for (unsigned i = 2; i < path.count; ++i) {
                const Point b = path.points[i];
                area += (a.x - base.x) * (b.y - base.y) - (a.y - base.y) * (b.x - base.x);
                a = b;
            }
            sensitive = area == 0;
        }
    }
    records[id] = {path, box, layer, cycle, sensitive};
    hashes[id] = mix(h);
    indices[id] = id;
    if (path.count) include_box(layers[layer].box, box);
}

__global__ void detect_hash_collisions(const Record* records, const unsigned* indices,
                                       const std::uint64_t* hashes, unsigned count, unsigned* collision) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id && id < count && hashes[id] == hashes[id - 1] &&
        !equal_records(records[indices[id]], records[indices[id - 1]]))
        atomicExch(collision, 1u);
}

struct FullKeyLess {
    const Record* records;
    __device__ bool operator()(unsigned x, unsigned y) const {
        const Record& a = records[x];
        const Record& b = records[y];
        if (a.layer != b.layer) return a.layer < b.layer;
        const int bb = compare_box(a.box, b.box);
        if (bb) return bb < 0;
        if (a.path.count != b.path.count) return a.path.count < b.path.count;
        const int key = compare_cycles(a, b);
        return key ? key < 0 : x < y;
    }
};

struct InventoryLess {
    const Record* records;
    unsigned old_count;
    __device__ bool operator()(unsigned x, unsigned y) const {
        const Record& a = records[x];
        const Record& b = records[y];
        if (a.layer != b.layer) return a.layer < b.layer;
        if ((x < old_count) != (y < old_count)) return y < old_count;  // additions sort first
        const int bb = compare_box(a.box, b.box);
        if (bb) return bb < 0;
        const int key = compare_cycles(a, b);
        return key ? key < 0 : x < y;
    }
};

__global__ void find_surplus(const Record* records, const unsigned* indices, const std::uint64_t* hashes,
                             unsigned count, unsigned old_count, bool hash_order, LayerInfo* layers,
                             unsigned char* seed, unsigned* delta, unsigned* delta_count) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const Record& record = records[indices[id]];
    if (!record.path.count) return;
    const auto same_key = [=] __device__ (unsigned other) {
        return hash_order ? hashes[id] == hashes[other] : equal_records(record, records[indices[other]]);
    };
    if (id && same_key(id - 1)) return;

    // Move across small runs directly, but use binary search for many copies.
    unsigned end = id + 1;
    for (; end < count && end - id < 16 && same_key(end); ++end) {}
    if (end < count && end - id == 16 && same_key(end)) {
        unsigned lo = end + 1, hi = count;
        while (lo < hi) {
            const unsigned m = lo + (hi - lo) / 2;
            if (same_key(m)) lo = m + 1; else hi = m;
        }
        end = lo;
    }
    unsigned lo = id, hi = end;
    while (lo < hi) {
        const unsigned m = lo + (hi - lo) / 2;
        if (indices[m] < old_count) lo = m + 1; else hi = m;
    }
    const unsigned before = lo - id, after = end - lo;
    if (record.orientation_sensitive) {
        const unsigned paired = min(before, after);
        bool identical = before == after;
        for (unsigned j = 0; identical && j < paired; ++j) {
            const auto a = records[indices[id + j]].path;
            const auto b = records[indices[lo + j]].path;
            for (unsigned k = 0; identical && k < a.count; ++k) identical &= same_point(a.points[k], b.points[k]);
        }
        if (!identical) atomicExch(&layers[record.layer].unsplit_sensitive, 1u);
    }
    if (before == after) return;
    const unsigned first = before > after ? id : lo;
    const unsigned surplus = before > after ? before - after : after - before;
    const unsigned begin = atomicAdd(delta_count, surplus);
    atomicAdd(&layers[record.layer].changes, surplus);
    for (unsigned j = 0; j < surplus; ++j) {
        const unsigned source = indices[first + j];
        delta[begin + j] = source;
        seed[source] = 1;
    }
}

struct InventorySize {
    const Record* records;
    __device__ std::uint64_t operator()(unsigned id) const { return records[id].path.count; }
};

__global__ void emit_inventory(const Record* records, const unsigned* indices, const std::uint64_t* offsets,
                               unsigned count, unsigned old_count, GeometryRow* rows, Point* points,
                               unsigned* invalid) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const unsigned source = indices[id];
    const auto& record = records[source];
    const auto path = record.path;
    const unsigned first = unsigned(offsets[id]);
    const auto base = path.points[0];
    Int128 area(0);
    for (unsigned i = 0; i < path.count; ++i) {
        Point a = path.points[i], b = path.points[(i + 1) % path.count];
        // GDS is normally well inside this bound; reject values which could
        // exceed the supported exact area accumulator.
        if (!local_coordinate(a.x, base.x, a.x) || !local_coordinate(a.y, base.y, a.y) ||
            !local_coordinate(b.x, base.x, b.x) || !local_coordinate(b.y, base.y, b.y)) {
            atomicExch(invalid, 1u);
            return;
        }
        if (!area_add(area, Int128Mul(a.x, b.y) - Int128Mul(a.y, b.x))) {
            atomicExch(invalid, 1u);
            return;
        }
        points[first + i] = path.points[i];
    }
    if (area.hi < 0) area = -area;
    rows[id] = {record.box, area.lo, area.hi, first, path.count, record.layer, unsigned(source >= old_count)};
}

}  // namespace gdsdiff::cuda_exact
