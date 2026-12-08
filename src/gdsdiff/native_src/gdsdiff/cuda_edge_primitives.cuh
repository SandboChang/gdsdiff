#pragma once

#include <cstdint>

namespace orthogonal_coverage {

struct Point {
    int x, y;

    __device__ bool operator==(Point b) const { return x == b.x && y == b.y; }
    __device__ bool operator<(Point b) const { return x < b.x || (x == b.x && y < b.y); }
};

struct Box {
    int x0, y0, x1, y1;
};

using Wide = __int128;

struct Param {
    std::int64_t numerator, denominator;

    __device__ bool operator<(Param b) const {
        return static_cast<Wide>(numerator) * b.denominator < static_cast<Wide>(b.numerator) * denominator;
    }
};

__device__ inline std::int64_t cross(int ax, int ay, int bx, int by) {
    return static_cast<std::int64_t>(ax) * by - static_cast<std::int64_t>(ay) * bx;
}

__device__ inline Box bounds(Point p, Point q) {
    return {min(p.x, q.x), min(p.y, q.y), max(p.x, q.x), max(p.y, q.y)};
}

__device__ inline void extend(Box& box, Point p) {
    box = {min(box.x0, p.x), min(box.y0, p.y), max(box.x1, p.x), max(box.y1, p.y)};
}

__device__ inline bool contact(Box a, Box b) {
    return a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
}

__device__ inline unsigned leaf_count(unsigned polygons) {
    return polygons <= 1 ? 1 : 1u << (32 - __clz(polygons - 1));
}

struct EdgeLocation {
    unsigned next, polygon;
};

struct EdgeIndex {
    const unsigned* order;
    const Box* boxes;
    unsigned leaves;

    template<class Visit>
    __device__ bool query(Box box, Visit visit, unsigned* work = nullptr) const {
        for (unsigned node = 1; node;) {
            if (work) {
                if (!*work) return false;
                --*work;
            }
            if (contact(box, boxes[node])) {
                if (node < leaves) {
                    node *= 2;
                    continue;
                }
                if (!visit(order[node - leaves])) return false;
            }
            do {
                if (!(node & 1)) { ++node; break; }
            } while ((node /= 2) != 0);
        }
        return true;
    }
};

__device__ inline unsigned morton16(unsigned x) {
    x = (x | x << 8) & 0x00ff00ffu;
    x = (x | x << 4) & 0x0f0f0f0fu;
    x = (x | x << 2) & 0x33333333u;
    return (x | x << 1) & 0x55555555u;
}

// A small register-sized frontier normally finds all of an edge's contacts
// in one traversal. A full frontier continues at its last exact parameter.
// Neither a long edge nor duplicates can allocate storage per candidate.
struct SplitFrontier {
    static constexpr unsigned size = 4;
    Param points[size]{{1,1}, {1,1}, {1,1}, {1,1}};
    Param cursor;

    __device__ void include(std::int64_t n, std::int64_t d) {
        if (d < 0) { n = -n; d = -d; }
        if (n <= 0 || n >= d) return;
        Param t{n,d};
        if (!(cursor < t)) return;
        #pragma unroll
        for (unsigned i = 0; i < size; ++i) {
            if (t < points[i]) {
                const auto swap = points[i];
                points[i] = t;
                t = swap;
            } else if (!(points[i] < t)) {
                break;
            }
        }
    }
};

struct Contact {
    std::int64_t t, u, denominator;

    __device__ bool on_both() const {
        return denominator > 0 && t >= 0 && t <= denominator && u >= 0 && u <= denominator;
    }
    __device__ bool proper() const {
        return denominator > 0 && t > 0 && t < denominator && u > 0 && u < denominator;
    }
};

__device__ inline Contact intersect_edges(Point a, Point b, Point c, Point d) {
    const int dx = b.x-a.x, dy = b.y-a.y, ex = d.x-c.x, ey = d.y-c.y;
    const int x = c.x-a.x, y = c.y-a.y;
    const auto den = cross(dx,dy,ex,ey);
    const auto t = cross(x,y,ex,ey), u = cross(x,y,dx,dy);
    return den < 0 ? Contact{-t,-u,-den} : Contact{t,u,den};
}

__device__ inline bool contact_splits(SplitFrontier& frontier, Point a, Point b, Point c, Point d, bool grid_proof) {
    const auto split = intersect_edges(a,b,c,d);
    if (!split.denominator) {
        if (!split.u) {
            if (a.x != b.x) {
                frontier.include(c.x-a.x, b.x-a.x);
                frontier.include(d.x-a.x, b.x-a.x);
            } else {
                frontier.include(c.y-a.y, b.y-a.y);
                frontier.include(d.y-a.y, b.y-a.y);
            }
        }
    } else if (split.on_both() && split.t > 0 && split.t < split.denominator) {
        if (grid_proof && ((Wide(b.x-a.x) * split.t) % split.denominator ||
                           (Wide(b.y-a.y) * split.t) % split.denominator)) return false;
        frontier.include(split.t, split.denominator);
    }
    return true;
}

}  // namespace orthogonal_coverage
