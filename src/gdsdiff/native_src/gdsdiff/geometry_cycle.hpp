#pragma once

#include "cuda_exact_geometry.cuh"

namespace gdsdiff::cuda_exact {

__host__ __device__ inline bool same_point(Point a, Point b) { return a.x == b.x && a.y == b.y; }

__host__ __device__ inline bool less_point(Point a, Point b) { return a.x < b.x || (a.x == b.x && a.y < b.y); }

__host__ __device__ inline unsigned cycle_index(unsigned start, unsigned advance, unsigned n) {
    if (start & 0x80000000) {
        start &= 0x7fffffff;
        return advance <= start ? start - advance : n - (advance - start);
    }
    return advance < n - start ? start + advance : advance - (n - start);
}

__host__ __device__ inline unsigned least_cycle(PathRef path, bool reverse) {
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

__host__ __device__ inline unsigned canonical_cycle(PathRef path) {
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

__host__ __device__ inline int compare_box(Box a, Box b) {
    if (a.x0 != b.x0) return a.x0 < b.x0 ? -1 : 1;
    if (a.y0 != b.y0) return a.y0 < b.y0 ? -1 : 1;
    if (a.x1 != b.x1) return a.x1 < b.x1 ? -1 : 1;
    return (a.y1 > b.y1) - (a.y1 < b.y1);
}

__host__ __device__ inline int compare_cycles(PathRef a, unsigned ai, PathRef b, unsigned bi) {
    for (unsigned i = 0, n = a.count < b.count ? a.count : b.count; i < n; ++i) {
        const auto p = a.points[cycle_index(ai, i, a.count)], q = b.points[cycle_index(bi, i, b.count)];
        if (!same_point(p, q)) return less_point(p, q) ? -1 : 1;
    }
    return (a.count > b.count) - (a.count < b.count);
}

inline int inventory_order(const GeometryRow& a, const Point* ap, const GeometryRow& b, const Point* bp) {
    if (a.task != b.task) return a.task < b.task ? -1 : 1;
    if (a.kind != b.kind) return a.kind > b.kind ? -1 : 1;
    if (const auto box = compare_box(a.box, b.box)) return box;
    const PathRef x{ap, a.vertex_count}, y{bp, b.vertex_count};
    return compare_cycles(x, canonical_cycle(x), y, canonical_cycle(y));
}

}  // namespace gdsdiff::cuda_exact
