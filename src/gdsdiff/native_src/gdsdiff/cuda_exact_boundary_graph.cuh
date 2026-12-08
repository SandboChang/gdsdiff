#pragma once

namespace orthogonal_coverage {

struct DirectedArc {
    Point a, b;
    unsigned group, direction;

    __host__ __device__ int start_compare(const DirectedArc& other) const {
        if (group != other.group) return group < other.group ? -1 : 1;
        if (direction != other.direction) return direction < other.direction ? -1 : 1;
        if (a.x != other.a.x) return a.x < other.a.x ? -1 : 1;
        if (a.y != other.a.y) return a.y < other.a.y ? -1 : 1;
        return 0;
    }
    __host__ __device__ bool operator<(const DirectedArc& other) const {
        const int cmp = start_compare(other);
        if (cmp) return cmp < 0;
        if (b.x != other.b.x) return b.x < other.b.x;
        return b.y < other.b.y;
    }
    __host__ __device__ bool operator==(const DirectedArc& other) const {
        return start_compare(other) == 0 && b.x == other.b.x && b.y == other.b.y;
    }
};

__global__ void count_arc_groups(const Group* stats, unsigned groups, unsigned* starts) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < groups) starts[i+1] = stats[i].error ? 0u : stats[i].arc_count;
}

__global__ void gather_arcs(const unsigned* offsets, const unsigned* groups, const unsigned* starts,
        const Arc* sparse_arcs, unsigned count, unsigned group_count, DirectedArc* arcs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned lo = 0, hi = group_count;
    while (lo+1 < hi) {
        const auto mid = (lo+hi)/2;
        if (i < starts[mid]) hi = mid; else lo = mid;
    }
    const auto arc = sparse_arcs[kArcFactor * offsets[groups[lo]] + (i-starts[lo])];
    arcs[i] = {arc.start(), arc.end(), lo, unsigned(arc.direction)};
}

__global__ void graph_successors(const DirectedArc* arcs, unsigned count, unsigned* next,
        unsigned* parents, unsigned* incoming, Group* stats) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    parents[i] = i;
    const auto& a = arcs[i];
    const DirectedArc endpoint{a.b, {}, a.group, a.direction};
    unsigned lo = 0, hi = count;
    while (lo < hi) {
        const auto mid = (lo+hi)/2;
        if (arcs[mid].start_compare(endpoint) < 0) lo = mid+1; else hi = mid;
    }
    if (lo == count || arcs[lo].start_compare(endpoint) ||
        (lo+1 < count && !arcs[lo+1].start_compare(endpoint)) || atomicAdd(incoming + lo, 1u)) {
        atomicMax(&stats[a.group].error, unsigned(kBoundaryTopology));
        next[i] = UINT_MAX;
        return;
    }
    const auto b = arcs[lo].b;
    if (a.a.x == b.x && a.a.y == b.y) {
        atomicMax(&stats[a.group].error, unsigned(kBoundaryTopology));
        next[i] = UINT_MAX;
        return;
    }
    next[i] = lo;
}

__global__ void label_arc_cycles(const DirectedArc* arcs, unsigned count, const unsigned* next,
        unsigned* parents, const Group* stats) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && !stats[arcs[i].group].error)
        gdsdiff::cuda_exact::link_boxes(parents, i, next[i]);
}

__global__ void trace_arc_cycles(const DirectedArc* arcs, const unsigned* next, unsigned* parents,
        unsigned count, const unsigned* offsets, const unsigned* groups, Point* all_points,
        Contour* all_contours, Group* stats) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto g = arcs[i].group;
    if (atomicAdd(&stats[g].error, 0u) || gdsdiff::cuda_exact::root_of(parents,i) != i) return;
    const auto start = offsets[groups[g]], vertices = offsets[groups[g+1]] - start;
    const auto cap = kArcFactor * vertices;
    auto box = bounds(arcs[i].a, arcs[i].a);
    unsigned edge = i, length = 0, traversed = 0, minimum = 0;
    Point leftmost{INT_MAX,INT_MAX};
    Wide area = 0;
    do {
        const auto& p = arcs[edge];
        const auto& q = arcs[next[edge]];
        // Elementary segments can be coalesced after connectivity is known.
        if ((p.a.x == p.b.x) != (q.a.x == q.b.x)) {
            if (p.b < leftmost) { leftmost = p.b; minimum = length; }
            extend(box,p.b);
            ++length;
        }
        area += cross(p.a.x,p.a.y,p.b.x,p.b.y);
        edge = next[edge];
        if (++traversed > cap) {
            atomicMax(&stats[g].error, unsigned(kBoundaryTopology));
            return;
        }
    } while (edge != i);
    if (length < 4 || !area || area > INT64_MAX || area < -INT64_MAX) {
        atomicMax(&stats[g].error, unsigned(kBoundaryTopology));
        return;
    }
    const auto slot = atomicAdd(&stats[g].contour_count, 1u);
    const auto base = atomicAdd(&stats[g].edge_count, length);
    if (slot >= vertices || base > cap || length > cap-base) {
        atomicMax(&stats[g].error, unsigned(kArcBudget));
        return;
    }
    Point* points = all_points + kArcFactor * start + base;
    unsigned written = 0;
    do {
        const auto& p = arcs[edge];
        const auto& q = arcs[next[edge]];
        if ((p.a.x == p.b.x) != (q.a.x == q.b.x)) points[written++] = p.b;
        edge = next[edge];
    } while (edge != i);
    all_contours[start+slot] = {base, length, minimum, -1, int(arcs[i].direction), box, std::int64_t(area)};
}

}  // namespace orthogonal_coverage
