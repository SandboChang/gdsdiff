#pragma once

#include "cuda_edge_primitives.cuh"

namespace orthogonal_coverage {

__global__ void locate_edges(const Point* points, const unsigned* offsets, const unsigned* groups,
        const Poly* polys, const Box* boxes, const Group* stats, unsigned polygons, unsigned vertices,
        EdgeLocation* locations, std::uint64_t* keys, unsigned* order) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vertices) return;
    unsigned lo = 0, hi = polygons;
    while (lo + 1 < hi) {
        const unsigned mid = (hi + lo) / 2;
        if (i < offsets[mid]) hi = mid; else lo = mid;
    }
    const unsigned g = polys[lo].group;
    order[i] = i;
    const auto j = i + 1 == offsets[lo + 1] ? offsets[lo] : i + 1;
    locations[i] = {j, lo};
    unsigned key = 0;
    if (stats[g].error == kOk) {
        const auto root = boxes[4 * groups[g] + 1];
        const auto a = points[i], b = points[j];
        // Morton order is only for pruning. Contact tests use the original
        // closed integer boxes, never the spatial key.
        const auto normalize = [](int a, int b, int stop) {
            const int shift = max(0, 17 - __clz(unsigned(stop) + 1));
            return unsigned(a + b) >> shift;
        };
        key = morton16(normalize(a.x, b.x, root.x1)) | (morton16(normalize(a.y, b.y, root.y1)) << 1);
    }
    keys[i] = (std::uint64_t(g) << 32) | key;
}

__global__ void build_edge_index(const Point* points, const EdgeLocation* locations, const unsigned* order,
        const unsigned* offsets, const unsigned* groups, const Group* stats, Box* edge_trees) {
    const unsigned g = blockIdx.x;
    if (stats[g].error) return;
    const unsigned start = offsets[groups[g]], count = offsets[groups[g+1]] - start;
    const unsigned leaves = leaf_count(count);
    Box* tree = edge_trees + 4ull * start;
    for (unsigned j = threadIdx.x; j < leaves; j += blockDim.x) {
        if (j >= count) {
            tree[leaves + j] = {INT_MAX, INT_MAX, INT_MIN, INT_MIN};
        } else {
            const unsigned i = order[start + j];
            tree[leaves + j] = bounds(points[i], points[locations[i].next]);
        }
    }
    for (unsigned level = leaves / 2; level; level /= 2) {
        __syncthreads();
        for (unsigned i = level + threadIdx.x; i < 2 * level; i += blockDim.x) {
            const Box a = tree[2*i], b = tree[2*i+1];
            tree[i] = {min(a.x0,b.x0), min(a.y0,b.y0), max(a.x1,b.x1), max(a.y1,b.y1)};
        }
    }
}

template<class Emit>
__device__ Error indexed_edge(Point a, Point b, const Point* points, const EdgeLocation* locations,
        const EdgeIndex& edges, const unsigned* offsets, const Poly* polys, const unsigned char* sides,
        const Index& polygons, bool elementary, Emit emit) {
    if (a == b) return kOk;
    const auto box = bounds(a,b);
    Param cur{0,1}, starts[2]{};
    int prior[2]{};
    unsigned steps = 0;
    unsigned work = 32768;
    for (;;) {
        SplitFrontier frontier;
        frontier.cursor = cur;
        bool off_grid = false;
        if (!edges.query(box, [&](unsigned j) {
            off_grid = !contact_splits(frontier, a, b, points[j], points[locations[j].next], true);
            return !off_grid;
        }, &work)) return off_grid ? kFractionalCrossing : kSplitBudget;
        for (const auto next : frontier.points) {
            if (++steps > kSplitLimit) return kSplitBudget;
            const Param mid{cur.numerator + next.numerator, cur.denominator + next.denominator};
            int left[2]{}, right[2]{};
            occupancies(a, b, mid, points, offsets, polys, sides, polygons, left, right);
            const int senses[] = {
                (left[0] != 0 && left[1] == 0) - (right[0] != 0 && right[1] == 0),
                (left[1] != 0 && left[0] == 0) - (right[1] != 0 && right[0] == 0),
            };
            for (int dir = 0; dir < 2; ++dir) {
                if (elementary) {
                    if (senses[dir]) {
                        const auto error = emit(a, b, cur, next, dir, senses[dir]);
                        if (error) return error;
                    }
                    continue;
                }
                if (prior[dir] != senses[dir]) {
                    if (prior[dir]) {
                        const auto error = emit(a, b, starts[dir], cur, dir, prior[dir]);
                        if (error) return error;
                    }
                    starts[dir] = cur;
                    prior[dir] = senses[dir];
                }
            }
            if (next.numerator == next.denominator) {
                for (int dir = 0; dir < 2; ++dir) {
                    if (prior[dir]) {
                        const auto error = emit(a, b, starts[dir], next, dir, prior[dir]);
                        if (error) return error;
                    }
                }
                return kOk;
            }
            cur = next;
        }
    }
}

__global__ void arrange_indexed(const Point* points, const unsigned* offsets, const unsigned* groups,
        const unsigned char* sides, const Poly* polys, const PolyRef* refs, const Box* boxes,
        const EdgeLocation* locations, const unsigned* order, const Box* edge_trees,
        unsigned vertices, bool elementary, Arc* arcs, Group* stats) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vertices) return;
    const auto& loc = locations[i];
    const unsigned g = polys[loc.polygon].group;
    if (atomicAdd(&stats[g].error, 0u) == kInput) return;
    const unsigned first = groups[g], last = groups[g+1];
    const unsigned start = offsets[first], count = offsets[last] - start;
    const EdgeIndex edges{order + start, edge_trees + 4ull * start, leaf_count(count)};
    const Index polygons{refs + first, boxes + 4 * first, leaf_count(last-first)};
    const auto status = indexed_edge(points[i], points[loc.next], points, locations, edges, offsets,
        polys, sides, polygons, elementary, [&](Point a, Point b, Param p, Param q, int direction, int sense) {
            return emit_arc(a, b, p, q, direction, sense, arcs + kArcFactor * start,
                            kArcFactor * count, stats + g);
        });
    if (status) atomicMax(&stats[g].error, static_cast<unsigned>(status));
}

}  // namespace orthogonal_coverage
