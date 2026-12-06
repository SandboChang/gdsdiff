#pragma once

#include <cstdint>

#include "cuda_clipper.cuh"

namespace gdsdiff::cuda_exact {

using cuda_clipper::Clipper;
using cuda_clipper::ClipType;
using cuda_clipper::Int128;
using cuda_clipper::Int128Mul;
using cuda_clipper::IntPoint;
using cuda_clipper::Path;
using cuda_clipper::PolyNode;
using cuda_clipper::PolyTree;
using cuda_clipper::PolyType;
using cuda_clipper::Status;
using cuda_clipper::Vector;
using cuda_clipper::Workspace;

struct Point {
    std::int64_t x, y;
};

struct Box {
    std::int64_t x0, y0, x1, y1;
};

struct PathRef {
    const Point* points;
    unsigned count;
};

struct GeometryRow {
    Box box;
    std::uint64_t twice_area_low;
    std::int64_t twice_area_high;
    unsigned vertex_offset;
    unsigned vertex_count;
    unsigned task;
    unsigned kind;
};

struct GeometryCounts {
    unsigned vertices;
    unsigned rows;
    unsigned holes;
};

struct GeometrySink {
    GeometryCounts* counts;
    GeometryRow* rows;
    Point* points;
    unsigned row_capacity;
    unsigned point_capacity;
};

__device__ bool reserve_geometry(GeometrySink sink, unsigned count, unsigned& row, unsigned& first) {
    first = atomicAdd(&sink.counts->vertices, 0);
    while (first <= sink.point_capacity && count <= sink.point_capacity - first) {
        const unsigned previous = atomicCAS(&sink.counts->vertices, first, first + count);
        if (previous == first) break;
        first = previous;
    }
    row = atomicAdd(&sink.counts->rows, 0);
    while (row < sink.row_capacity) {
        const unsigned previous = atomicCAS(&sink.counts->rows, row, row + 1);
        if (previous == row) break;
        row = previous;
    }
    return row < sink.row_capacity && first <= sink.point_capacity && count <= sink.point_capacity - first;
}

// Match GDSTK's local-double DBU conversion. Reject coordinates beyond the
// exact integer range rather than rounding already-normalized DBU inputs.
template <class T>
__device__ bool local_coordinate(std::int64_t raw, std::int64_t origin, T& local) {
    const bool negative = raw < origin;
    const auto a = std::uint64_t(negative ? origin : raw);
    const auto b = std::uint64_t(negative ? raw : origin);
    if (a - b > (std::uint64_t{1} << 52)) return false;
    local = static_cast<long long>(a - b) * (negative ? -1 : 1);
    return true;
}

__device__ bool area_add(Int128& total, const Int128& term) {
    const auto low = total.lo + term.lo;
    const auto high = std::uint64_t(total.hi) + std::uint64_t(term.hi) + (low < total.lo);
    const auto signed_high = static_cast<std::int64_t>(high);
    if ((total.hi < 0) == (term.hi < 0) && (signed_high < 0) != (total.hi < 0)) return false;
    total.hi = signed_high;
    total.lo = low;
    // The minimum signed value has no representable positive magnitude.
    return total.hi != INT64_MIN || total.lo;
}

__device__ __noinline__ void add_polygon(Workspace& workspace, cuda_clipper::ClipperBase& clipper, Path& path, PathRef polygon,
                            Point origin, PolyType type) {
    if (!workspace.ok() || polygon.count < 3) return;
    if (polygon.count > unsigned(INT_MAX) || !path.reserve(polygon.count)) {
        workspace.fail(Status::workspace_exhausted);
        return;
    }
    path.clear();
    for (unsigned i = 0; i < polygon.count; ++i) {
        IntPoint local;
        if (!local_coordinate(polygon.points[i].x, origin.x, local.X) ||
            !local_coordinate(polygon.points[i].y, origin.y, local.Y)) {
            workspace.fail(Status::coordinate_range);
            return;
        }
        path.push_back(local);
    }
    // GDSTK orients each input by a triangle fan, including bridged paths.
    double signed_area = 0;
    const auto base = path[0];
    double x = double(path[1].X - base.X);
    double y = double(path[1].Y - base.Y);
    for (unsigned i = 2; i < polygon.count; ++i) {
        const double next_x = double(path[i].X - base.X);
        const double next_y = double(path[i].Y - base.Y);
        signed_area += x * next_y - y * next_x;
        x = next_x;
        y = next_y;
    }
    if (signed_area < 0) {
        for (unsigned i = 0; i < polygon.count / 2; ++i)
            cuda_clipper::swap(path[i], path[polygon.count - 1 - i]);
    }
    clipper.AddPath(path, type);
}

/*
 * Hole order and link construction are adapted from GDSTK v1.0.1
 * src/clipper_tools.cpp and include/gdstk/sort.hpp.
 * Copyright 2020, 2021 Lucas Heitzmann Gabrielli.
 * Boost Software License 1.0 (BOOST_LICENSE_1_0.txt).
 */
struct Hole {
    Path* path;
    IntPoint* leftmost;
};

__device__ bool point_less(IntPoint a, IntPoint b) {
    return a.X < b.X || (a.X == b.X && a.Y < b.Y);
}

__device__ bool hole_less(Hole a, Hole b) { return point_less(*a.leftmost, *b.leftmost); }

__device__ void sift_holes(Hole* holes, int root, int end) {
    int leaf = root;
    while (leaf < end / 2) {
        const auto left = 2 * leaf + 1;
        leaf = hole_less(holes[left], holes[left + 1]) ? left + 1 : left;
    }
    if (2 * leaf + 1 <= end) leaf = 2 * leaf + 1;
    while (hole_less(holes[leaf], holes[root])) leaf = (leaf - 1) / 2;
    Hole value = holes[leaf];
    holes[leaf] = holes[root];
    while (leaf > root) {
        const int parent = (leaf - 1) / 2;
        cuda_clipper::swap(value, holes[parent]);
        leaf = parent;
    }
}

__device__ void sort_holes(Hole* holes, int count) {
    struct Range { Hole* holes; int count; int depth; };
    Range pending[64];
    int depth = 0;
    for (int n = count; n > 1; n >>= 1) depth += 2;
    int top = 0;
    pending[top++] = {holes, count, depth};
    while (top) {
        auto [items, n, remaining] = pending[--top];
        while (n > 16 && remaining) {
            const int hi = n - 1, mid = hi >> 2;
            if (hole_less(items[hi], items[0])) cuda_clipper::swap(items[0], items[hi]);
            if (hole_less(items[mid], items[0])) cuda_clipper::swap(items[0], items[mid]);
            if (hole_less(items[hi], items[mid])) cuda_clipper::swap(items[mid], items[hi]);
            const Hole pivot = items[mid];
            int a = -1, b = n;
            for (;;) {
                do { ++a; } while (hole_less(items[a], pivot));
                do { --b; } while (hole_less(pivot, items[b]));
                if (a >= b) break;
                cuda_clipper::swap(items[a], items[b]);
            }
            const int split = b + 1;
            --remaining;
            pending[top++] = {items + split, n - split, remaining};
            n = split;
        }
        if (n > 16) {
            for (int root = n / 2 - 1; root >= 0; --root) sift_holes(items, root, n - 1);
            for (int end = n - 1; end > 0; --end) {
                cuda_clipper::swap(items[0], items[end]);
                sift_holes(items, 0, end - 1);
            }
        } else {
            for (int i = 1; i < n; ++i) {
                const Hole item = items[i];
                int j = i;
                while (j && hole_less(item, items[j - 1])) {
                    items[j] = items[j - 1];
                    --j;
                }
                items[j] = item;
            }
        }
    }
}

__device__ bool link_holes(Workspace& workspace, PolyNode& node) {
    if (node.Childs.empty()) return true;
    auto* holes = workspace.allocate<Hole>(node.Childs.size());
    if (!holes) return false;
    Path& contour = node.Contour;
    size_t reserve = contour.size();
    for (size_t i = 0; i < node.Childs.size(); ++i) {
        auto& path = node.Childs[i]->Contour;
        auto* leftmost = path.begin();
        for (auto* p = path.begin() + 1; p != path.end(); ++p)
            if (point_less(*p, *leftmost)) leftmost = p;
        ::new (holes + i) Hole{&path, leftmost};
        reserve += path.size() + 3;
    }
    if (!contour.reserve(reserve)) return false;
    sort_holes(holes, int(node.Childs.size()));
    for (size_t i = 0; i < node.Childs.size(); ++i) {
        const auto low = holes[i].leftmost;
        auto* previous = contour.end() - 1;
        auto* closest = contour.end();
        long long bridge_x = 0;
        for (auto* next = contour.begin(); next != contour.end(); previous = next++) {
            if ((next->Y <= low->Y && low->Y < previous->Y) ||
                (previous->Y < low->Y && low->Y <= next->Y)) {
                const double delta = double(previous->X - next->X) * double(low->Y - next->Y) /
                                     double(previous->Y - next->Y);
                const long long x = next->X + llround(delta);
                if ((x > bridge_x || closest == contour.end()) && x <= low->X) {
                    bridge_x = x;
                    closest = next;
                }
            } else if (next->Y == low->Y && previous->Y == low->Y &&
                       ((next->X <= low->X && low->X <= previous->X) ||
                        (previous->X <= low->X && low->X <= next->X))) {
                bridge_x = low->X;
                closest = next;
                break;
            }
        }
        if (closest == contour.end()) {
            workspace.fail(Status::hole_link);
            return false;
        }
        const IntPoint bridge(bridge_x, low->Y);
        if (bridge != *closest) closest = contour.insert(closest, bridge);
        closest = contour.insert(closest, holes[i].path->begin(), low + 1);
        closest = contour.insert(closest, low, holes[i].path->end());
        contour.insert(closest, bridge);
    }
    return workspace.ok();
}

__device__ bool global_coordinate(long long local, std::int64_t origin, std::int64_t& raw) {
    if ((local > 0 && origin > INT64_MAX - local) || (local < 0 && origin < INT64_MIN - local))
        return false;
    raw = local + origin;
    return true;
}

__device__ void emit_path(Workspace& workspace, const Path& contour, Point origin, unsigned task,
                          unsigned kind, GeometrySink sink) {
    const auto count = unsigned(contour.size());
    // Accumulate an exact signed shoelace sum relative to the first point.
    Int128 area(0);
    const auto base = contour[0];
    Box box{INT64_MAX, INT64_MAX, INT64_MIN, INT64_MIN};
    for (unsigned i = 0; i < count; ++i) {
        const auto a = contour[i];
        const auto b = contour[(i + 1) % count];
        if (!area_add(area, Int128Mul(a.X - base.X, b.Y - base.Y) - Int128Mul(a.Y - base.Y, b.X - base.X))) {
            workspace.fail(Status::coordinate_range);
            return;
        }
        box.x0 = cuda_clipper::min(box.x0, std::int64_t(a.X));
        box.y0 = cuda_clipper::min(box.y0, std::int64_t(a.Y));
        box.x1 = cuda_clipper::max(box.x1, std::int64_t(a.X));
        box.y1 = cuda_clipper::max(box.y1, std::int64_t(a.Y));
    }
    if (area.hi < 0) area = -area;
    if (kind >= 2 && !area.hi && !area.lo) return;
    if (!global_coordinate(box.x0, origin.x, box.x0) || !global_coordinate(box.y0, origin.y, box.y0) ||
        !global_coordinate(box.x1, origin.x, box.x1) || !global_coordinate(box.y1, origin.y, box.y1)) {
        workspace.fail(Status::coordinate_range);
        return;
    }
    // Saturating reservations prevent a failed task from wrapping shared counts.
    unsigned first, row;
    if (!reserve_geometry(sink, count, row, first)) {
        workspace.fail(Status::output_exhausted);
        return;
    }
    if (!sink.rows) return; // Sizing pass.
    for (unsigned i = 0; i < count; ++i) {
        Point point;
        global_coordinate(contour[i].X, origin.x, point.x);
        global_coordinate(contour[i].Y, origin.y, point.y);
        sink.points[first + i] = point;
    }
    sink.rows[row] = {box, area.lo, area.hi, first, count, task, kind};
}

__device__ __noinline__ void emit_tree(Workspace& workspace, PolyTree& tree, Point origin, unsigned task,
                          unsigned kind, GeometrySink sink) {
    unsigned holes = 0;
    for (auto* node = tree.GetFirst(); workspace.ok() && node; node = node->GetNext()) {
        if (!node->IsHole()) {
            if (!link_holes(workspace, *node)) return;
            holes += unsigned(node->Childs.size());
            emit_path(workspace, node->Contour, origin, task, kind, sink);
        }
    }
    if (holes) atomicAdd(&sink.counts->holes, holes);
}

}  // namespace gdsdiff::cuda_exact
