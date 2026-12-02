#pragma once

namespace orthogonal_coverage {

// With coordinates below 2^27, segment determinants fit int64, and the
// rational midpoint predicates (including their products) fit signed int128.
constexpr int kCoordinateLimit = 1 << 27;
constexpr unsigned kGroupVertexLimit = 131072;
constexpr unsigned kBatchVertexLimit = 262144;
constexpr unsigned kArcFactor = 4;
constexpr unsigned kOutputFactor = 2 * kArcFactor;
constexpr unsigned kSplitLimit = 128;
constexpr unsigned kCoalescedEdgeLimit = 4096;

enum Error : unsigned {
    kOk = 0, kInput, kSplitBudget, kArcBudget, kDiagonal, kOffGrid,
    kBoundaryTopology, kWinding, kBridge, kFractionalCrossing,
};

struct Point {
    int x, y;

    __device__ bool operator==(Point b) const { return x == b.x && y == b.y; }
    __device__ bool operator<(Point b) const { return x < b.x || (x == b.x && y < b.y); }
};

struct Box {
    int x0, y0, x1, y1;
};

struct Poly {
    Box box;
    int sign;
    unsigned group;
};

struct PolyRef {
    unsigned group, index;
    int x, y;

    __host__ __device__ bool operator<(PolyRef b) const {
        if (group != b.group) return group < b.group;
        if (x != b.x) return x < b.x;
        if (y != b.y) return y < b.y;
        return index < b.index;
    }
};

// Direction 0 is A minus B. Direction 1 is B minus A (or A intersect B
// when the second set holds allowance rectangles).
struct Arc {
    int direction, vertical, line, sense, low, high;

    __device__ bool same_line(Arc b) const {
        return direction == b.direction && vertical == b.vertical && line == b.line && sense == b.sense;
    }
    __device__ bool operator<(Arc b) const {
        if (direction != b.direction) return direction < b.direction;
        if (vertical != b.vertical) return vertical < b.vertical;
        if (line != b.line) return line < b.line;
        if (sense != b.sense) return sense < b.sense;
        if (low != b.low) return low < b.low;
        return high < b.high;
    }
    __device__ Point point(int q) const { return vertical ? Point{line, q} : Point{q, line}; }
    __device__ Point start() const { return point(sense > 0 ? low : high); }
    __device__ Point end() const { return point(sense > 0 ? high : low); }
};

struct Group {
    unsigned error, arc_count, edge_count, contour_count, hole_count, fragment_count, vertex_count;
};

struct Contour {
    unsigned start, count, min_vertex;
    int parent, direction;
    Box box;
    std::int64_t area;
};

struct Fragment {
    std::int64_t twice_area;
    Box box;
    unsigned count;
    int direction;
};

using Wide = __int128;

struct Param {
    std::int64_t numerator, denominator;

    __device__ bool operator<(Param b) const {
        return static_cast<Wide>(numerator) * b.denominator < static_cast<Wide>(b.numerator) * denominator;
    }
};

__device__ std::int64_t cross(int ax, int ay, int bx, int by) {
    return static_cast<std::int64_t>(ax) * by - static_cast<std::int64_t>(ay) * bx;
}

__device__ Box bounds(Point p, Point q) {
    return {min(p.x, q.x), min(p.y, q.y), max(p.x, q.x), max(p.y, q.y)};
}

__device__ void extend(Box& box, Point p) {
    box = {min(box.x0, p.x), min(box.y0, p.y), max(box.x1, p.x), max(box.y1, p.y)};
}

__device__ bool contact(Box a, Box b) {
    return a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
}

struct Index {
    const PolyRef* refs;
    const Box* boxes;
    unsigned leaves;

    __device__ unsigned next(unsigned node) const {
        do { if ((node & 1) == 0) return node + 1; } while ((node /= 2) != 0);
        return 0;
    }
};

__device__ unsigned leaf_count(unsigned polygons) {
    return polygons <= 1 ? 1 : 1u << (32 - __clz(polygons - 1));
}

__device__ void add_split(Param& next, Param cur, std::int64_t n, std::int64_t d) {
    if (d < 0) { d = -d; n = -n; }
    const Param t{n, d};
    if (n > 0 && n < d && cur < t && t < next) next = t;
}

__device__ bool split_at_intersection(Param& next, Param cur, Point a, Point b, Point c, Point d, bool grid_proof) {
    const int sx = b.x - a.x, sy = b.y - a.y;
    const int tx = d.x - c.x, ty = d.y - c.y;
    const int cx = c.x - a.x, cy = c.y - a.y;
    const auto den = cross(sx, sy, tx, ty);
    auto right = cross(cx, cy, sx, sy);
    if (!den) {
        if (!right) {
            if (sx) {
                add_split(next, cur, cx, sx);
                add_split(next, cur, d.x - a.x, sx);
            } else {
                add_split(next, cur, cy, sy);
                add_split(next, cur, d.y - a.y, sy);
            }
        }
    } else {
        if (den < 0) right = -right;
        if (right >= 0 && right <= (den < 0 ? -den : den)) {
            const auto n = cross(cx, cy, tx, ty);
            const auto abs_n = den < 0 ? -n : n;
            if (grid_proof && abs_n > 0 && abs_n < (den < 0 ? -den : den) &&
                ((static_cast<Wide>(sx) * n) % den || (static_cast<Wide>(sy) * n) % den)) return false;
            add_split(next, cur, n, den);
        }
    }
    return true;
}

__global__ void prepare(const Point* points, const unsigned* offsets, const unsigned* groups,
                        const unsigned char* sides, Poly* polys, PolyRef* refs, Group* stats) {
    const unsigned group = blockIdx.x;
    const unsigned first = groups[group], last = groups[group + 1];
    for (unsigned p = first + threadIdx.x; p < last; p += blockDim.x) {
        const unsigned start = offsets[p], end = offsets[p + 1];
        refs[p] = {group, p, 0, 0};
        polys[p].group = group;
        if (end - start < 3 || sides[p] > 1) {
            atomicMax(&stats[group].error, static_cast<unsigned>(kInput));
            continue;
        }
        Box box = bounds(points[start], points[start]);
        for (unsigned i = start + 1; i < end; ++i) extend(box, points[i]);
        if (box.x0 < 0 || box.y0 < 0 || box.x1 >= kCoordinateLimit || box.y1 >= kCoordinateLimit) {
            atomicMax(&stats[group].error, static_cast<unsigned>(kInput));
            continue;
        }
        // Clipper normalizes each input's winding before the NonZero fill.
        Wide area = 0;
        for (unsigned i = start, j = end - 1; i < end; j = i++) {
            area += cross(points[j].x, points[j].y, points[i].x, points[i].y);
        }
        if (!area) atomicMax(&stats[group].error, static_cast<unsigned>(kInput));
        polys[p] = {box, area > 0 ? 1 : -1, group};
        refs[p] = {group, p, box.x0, box.y0};
    }
}

__global__ void build_index(const Poly* polys, const PolyRef* refs, const unsigned* groups, const Group* stats,
                            Box* all_boxes) {
    const unsigned g = blockIdx.x;
    if (stats[g].error) return;
    const unsigned start = groups[g], count = groups[g + 1] - start, leaves = leaf_count(count);
    Box* boxes = all_boxes + 4 * start;
    for (unsigned i = threadIdx.x; i < leaves; i += blockDim.x) {
        boxes[leaves + i] = i < count ? polys[refs[start + i].index].box : Box{INT_MAX, INT_MAX, INT_MIN, INT_MIN};
    }
    for (unsigned level = leaves / 2; level; level /= 2) {
        __syncthreads();
        for (unsigned i = level + threadIdx.x; i < 2 * level; i += blockDim.x) {
            const Box a = boxes[2 * i], b = boxes[2 * i + 1];
            boxes[i] = {min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1)};
        }
    }
}

// Winding on either side of a split edge, using a rational point and
// symbolic +/- epsilon along the normal. No tolerance or grid snapping.
__device__ void occupancies(Point a, Point b, Param t, const Point* points, const unsigned* offsets,
                            const Poly* polys, const unsigned char* sides, const Index& index,
                            int (&left)[2], int (&right)[2]) {
    const int dx = b.x - a.x, dy = b.y - a.y;
    const Wide qx = static_cast<Wide>(a.x) * t.denominator + static_cast<Wide>(dx) * t.numerator;
    const Wide qy = static_cast<Wide>(a.y) * t.denominator + static_cast<Wide>(dy) * t.numerator;
    const auto scale = t.denominator;
    for (unsigned node = 1; node;) {
        const unsigned leaf = node;
        const auto box = index.boxes[node];
        if (qx < static_cast<Wide>(box.x0) * scale || qx > static_cast<Wide>(box.x1) * scale ||
            qy < static_cast<Wide>(box.y0) * scale || qy > static_cast<Wide>(box.y1) * scale) {
            node = index.next(node);
            continue;
        }
        if (node < index.leaves) { node *= 2; continue; }
        node = index.next(node);
        const unsigned p = index.refs[leaf - index.leaves].index;
        int wl = 0, wr = 0;
        for (unsigned i = offsets[p], j = offsets[p + 1] - 1; i < offsets[p + 1]; j = i++) {
            const Point s = points[j], e = points[i];
            const Wide sy = static_cast<Wide>(s.y) * scale - qy;
            const Wide ey = static_cast<Wide>(e.y) * scale - qy;
            const bool sl = sy > 0 || (sy == 0 && dx < 0);
            const bool el = ey > 0 || (ey == 0 && dx < 0);
            const bool sr = sy > 0 || (sy == 0 && dx > 0);
            const bool er = ey > 0 || (ey == 0 && dx > 0);
            if (sl == el && sr == er) continue;
            const Wide turn = static_cast<Wide>(e.x - s.x) * -sy -
                static_cast<Wide>(e.y - s.y) * (qx - static_cast<Wide>(s.x) * scale);
            const auto normal_turn = cross(e.x - s.x, e.y - s.y, -dy, dx);
            const int lturn = turn ? (turn > 0 ? 1 : -1) : (normal_turn > 0) - (normal_turn < 0);
            const int rturn = turn ? lturn : -lturn;
            if (!sl && el && lturn > 0) ++wl;
            if (sl && !el && lturn < 0) --wl;
            if (!sr && er && rturn > 0) ++wr;
            if (sr && !er && rturn < 0) --wr;
        }
        left[sides[p]] += wl * polys[p].sign;
        right[sides[p]] += wr * polys[p].sign;
    }
}

__device__ bool grid_projection(int start, int delta, Param param, int& answer) {
    const Wide numerator = static_cast<Wide>(delta) * param.numerator;
    if (numerator % param.denominator) return false;
    answer = start + static_cast<int>(numerator / param.denominator);
    return true;
}

__device__ Error emit_arc(Point a, Point b, Param first, Param last, int direction, int sense,
                          Arc* arcs, unsigned cap, Group* stats) {
    const bool vertical = a.x == b.x;
    if (!vertical && a.y != b.y) return kDiagonal;
    const int start = vertical ? a.y : a.x, stop = vertical ? b.y : b.x;
    int low, high;
    if (!grid_projection(start, stop - start, first, low) || !grid_projection(start, stop - start, last, high)) {
        return kOffGrid;
    }
    const auto index = atomicAdd(&stats->arc_count, 1u);
    if (index >= cap) return kArcBudget;
    arcs[index] = Arc{direction, vertical, vertical ? a.x : a.y, stop > start ? sense : -sense,
                      min(low, high), max(low, high)};
    return kOk;
}

template<class Emit>
__device__ Error arrange_edge(Point a, Point b, const Point* points, const unsigned* offsets,
                              const Poly* polys, const unsigned char* sides, const Index& index,
                              bool intersection, bool grid_proof, Emit emit) {
    if (a == b) return kOk;
    const Box box = bounds(a, b);
    Param cur{0, 1}, starts[2]{};
    int prior[2]{};
    for (unsigned step = 0; step < kSplitLimit; ++step) {
        Param next{1, 1};
        for (unsigned node = 1; node;) {
            if (!contact(box, index.boxes[node])) { node = index.next(node); continue; }
            if (node < index.leaves) { node *= 2; continue; }
            const unsigned p = index.refs[node - index.leaves].index;
            node = index.next(node);
            for (unsigned i = offsets[p], j = offsets[p + 1] - 1; i < offsets[p + 1]; j = i++) {
                const Point c = points[j], d = points[i];
                if (contact(box, bounds(c, d)) && !split_at_intersection(next, cur, a, b, c, d, grid_proof))
                    return kFractionalCrossing;
            }
        }
        // The mediant is strictly inside the interval without multiplying
        // the denominators or using a floating-point midpoint.
        const Param mid{cur.numerator + next.numerator, cur.denominator + next.denominator};
        int left[2]{}, right[2]{};
        occupancies(a, b, mid, points, offsets, polys, sides, index, left, right);
        const int senses[] = {
            (left[0] != 0 && left[1] == 0) - (right[0] != 0 && right[1] == 0),
            intersection ? (left[0] != 0 && left[1] != 0) - (right[0] != 0 && right[1] != 0)
                         : (left[1] != 0 && left[0] == 0) - (right[1] != 0 && right[0] == 0),
        };
        for (int dir = 0; dir < 2; ++dir) {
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
    return kSplitBudget;
}

__global__ void arrange(const Point* points, const unsigned* offsets, const unsigned* groups,
                        const unsigned char* sides, const Poly* polys, const PolyRef* refs, const Box* boxes,
                        unsigned polygon_count, unsigned vertex_count, bool intersection, Arc* arcs, Group* stats,
                        bool grid_proof = false) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vertex_count) return;
    unsigned lo = 0, hi = polygon_count;
    while (lo + 1 < hi) {
        const unsigned m = (lo + hi) / 2;
        if (i < offsets[m]) hi = m; else lo = m;
    }
    const unsigned g = polys[lo].group;
    if (atomicAdd(&stats[g].error, 0u) == kInput) return;
    const unsigned first = groups[g], last = groups[g + 1];
    const unsigned start = offsets[first], end = offsets[last];
    const Index index{refs + first, boxes + 4 * first, leaf_count(last - first)};
    const Point b = points[i + 1 == offsets[lo + 1] ? offsets[lo] : i + 1];
    const auto error = arrange_edge(points[i], b, points, offsets, polys, sides, index, intersection, grid_proof,
        [&](Point a, Point b, Param p, Param q, int direction, int sense) {
            return emit_arc(a, b, p, q, direction, sense, arcs + kArcFactor * start,
                            kArcFactor * (end - start), stats + g);
        });
    if (error) atomicMax(&stats[g].error, static_cast<unsigned>(error));
}

__device__ void sift(Arc* arcs, unsigned root, unsigned n) {
    for (unsigned child = 2 * root + 1; child < n; child = 2 * root + 1) {
        if (child + 1 < n && arcs[child] < arcs[child + 1]) ++child;
        if (!(arcs[root] < arcs[child])) return;
        const Arc item = arcs[root]; arcs[root] = arcs[child]; arcs[child] = item;
        root = child;
    }
}

__device__ unsigned coalesce(Arc* arcs, unsigned count) {
    for (unsigned i = count / 2; i > 0; --i) sift(arcs, i - 1, count);
    for (unsigned i = count; i > 1; --i) {
        const Arc top = arcs[0]; arcs[0] = arcs[i - 1]; arcs[i - 1] = top;
        sift(arcs, 0, i - 1);
    }
    unsigned size = 0;
    for (unsigned i = 0; i < count; ++i) {
        const Arc a = arcs[i];
        if (size && a.same_line(arcs[size - 1]) && a.low <= arcs[size - 1].high) {
            arcs[size - 1].high = max(arcs[size - 1].high, a.high);
        } else {
            arcs[size++] = a;
        }
    }
    return size;
}

__device__ bool build_successors(const Arc* arcs, unsigned n, int* next) {
    for (unsigned i = 0; i < n; ++i) {
        const Arc a = arcs[i];
        const Point start = a.start(), end = a.end();
        unsigned preceding = 0, following = 0;
        for (unsigned j = 0; j < n; ++j) {
            const Arc b = arcs[j];
            if (i == j || a.direction != b.direction) continue;
            if (!contact(bounds(start, end), bounds(b.start(), b.end()))) continue;
            // Same-axis contacts would be coalesced unless their winding
            // disagreed. A perpendicular contact must be a single join.
            if (a.vertical == b.vertical) return false;
            if (end == b.start()) { next[i] = j; ++following; }
            else if (start == b.end()) ++preceding;
            else return false;
        }
        if (preceding != 1 || following != 1) return false;
    }
    return true;
}

__global__ void trace(const unsigned* offsets, const unsigned* groups, unsigned group_count, Arc* all_arcs, int* all_next,
                      Point* all_points, Contour* all_contours, Group* stats) {
    const unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= group_count || stats[g].error) return;
    const unsigned start = offsets[groups[g]];
    Arc* arcs = all_arcs + kArcFactor * start;
    int* next = all_next + kArcFactor * start;
    Point* points = all_points + kArcFactor * start;
    Contour* contours = all_contours + start;
    const unsigned n = coalesce(arcs, stats[g].arc_count);
    stats[g].edge_count = n;
    if (n > kCoalescedEdgeLimit) { stats[g].error = kArcBudget; return; }
    if (!build_successors(arcs, n, next)) { stats[g].error = kBoundaryTopology; return; }
    unsigned cursor = 0, count = 0;
    for (unsigned seed = 0; seed < n; ++seed) {
        if (next[seed] < 0) continue;
        const Point first = arcs[seed].start();
        Contour contour{cursor, 0, 0, -1, arcs[seed].direction, bounds(first, first), 0};
        Wide area = 0;
        unsigned edge = seed;
        do {
            if (next[edge] < 0) { stats[g].error = kBoundaryTopology; return; }
            const Point a = arcs[edge].start(), b = arcs[edge].end();
            if (!contour.count || a < points[contour.start + contour.min_vertex]) contour.min_vertex = contour.count;
            ++contour.count;
            points[cursor++] = a;
            extend(contour.box, a);
            area += cross(a.x, a.y, b.x, b.y);
            const unsigned following = next[edge]; next[edge] = -1; edge = following;
        } while (edge != seed);
        if (contour.count < 4 || !area || area > INT64_MAX || area < -INT64_MAX) {
            stats[g].error = kBoundaryTopology; return;
        }
        contour.area = static_cast<std::int64_t>(area);
        contours[count++] = contour;
    }
    stats[g].contour_count = count;
}

__device__ bool inside(const Point* path, unsigned count, int x2, int y2) {
    bool in = false;
    for (unsigned i = 0, j = count - 1; i < count; j = i++) {
        const Point a = path[j], b = path[i];
        if ((2 * a.y > y2) != (2 * b.y > y2) && 2 * a.x > x2) in = !in;
    }
    return in;
}

__device__ std::int64_t abs_area(std::int64_t area) { return area < 0 ? -area : area; }

__device__ bool find_parents(Contour* contours, unsigned n, const Point* points) {
    for (unsigned i = 0; i < n; ++i) {
        Contour& c = contours[i];
        const Point probe = points[c.start];
        for (unsigned j = 0; j < n; ++j) {
            const Contour p = contours[j];
            if (c.direction != p.direction || abs_area(c.area) >= abs_area(p.area) ||
                (c.parent >= 0 && abs_area(p.area) >= abs_area(contours[c.parent].area))) continue;
            if (p.box.x0 > c.box.x0 || p.box.y0 > c.box.y0 || p.box.x1 < c.box.x1 || p.box.y1 < c.box.y1) continue;
            // Boundary disjointness was proved before containment, so any
            // vertex of the candidate child suffices as the exact probe.
            if (inside(points + p.start, p.count, 2 * probe.x, 2 * probe.y)) c.parent = j;
        }
        if (c.parent < 0 ? c.area < 0 : (c.area > 0) == (contours[c.parent].area > 0)) return false;
    }
    return true;
}

__device__ bool bridge_clear(Point outer, Point hole, const Point* points, const Contour* contours,
                             unsigned n, int direction) {
    for (unsigned i = 0; i < n; ++i) {
        const Contour c = contours[i];
        if (c.direction != direction || outer.y < c.box.y0 || outer.y > c.box.y1 ||
            hole.x <= c.box.x0 || outer.x >= c.box.x1) continue;
        const Point* path = points + c.start;
        for (unsigned j = 0, k = c.count - 1; j < c.count; k = j++) {
            const Point a = path[k], b = path[j];
            if (a.y == b.y) {
                if (a.y == outer.y && min(a.x, b.x) < hole.x && max(a.x, b.x) > outer.x) return false;
            } else if (outer.x < a.x && a.x < hole.x && min(a.y, b.y) <= outer.y && outer.y <= max(a.y, b.y)) {
                return false;
            }
        }
    }
    return true;
}

__device__ bool insert_hole(Point* path, unsigned& count, const Contour hole, const Point* points,
                            const Contour* contours, unsigned n, const Contour& outer) {
    const Point anchor = points[hole.start + hole.min_vertex];
    int index = -1, x = -1;
    // Use the directed half-open left ray of the GDSTK bridge convention.
    // Earlier holes are already in path, so a ray may attach to one of them.
    for (unsigned i = 0, j = count - 1; i < count; j = i++) {
        const Point a = path[j], b = path[i];
        if (((b.y <= anchor.y && anchor.y < a.y) || (a.y < anchor.y && anchor.y <= b.y)) &&
            a.x < anchor.x && x < a.x) {
            index = i; x = a.x;
        }
    }
    if (index < 0) return false;
    const Point bridge{x, anchor.y};
    if (!bridge_clear(bridge, anchor, points, contours, n, outer.direction) ||
        !inside(points + outer.start, outer.count, x + anchor.x, 2 * anchor.y)) return false;
    for (unsigned i = 0; i < n; ++i) {
        const Contour c = contours[i];
        if (c.parent == hole.parent && inside(points + c.start, c.count, x + anchor.x, 2 * anchor.y)) return false;
    }
    const bool new_endpoint = !(bridge == path[index]);
    const unsigned add = hole.count + 2 + new_endpoint;
    for (unsigned i = count; i > static_cast<unsigned>(index); --i) path[i - 1 + add] = path[i - 1];
    unsigned w = index;
    path[w++] = bridge;
    for (unsigned j = 0; j < hole.count; ++j) path[w++] = points[hole.start + (hole.min_vertex + j) % hole.count];
    path[w++] = anchor;
    if (new_endpoint) path[w++] = bridge;
    count += add;
    return true;
}

__global__ void resolve(const unsigned* offsets, const unsigned* groups, unsigned group_count, const Point* all_points,
                        Contour* all_contours, Point* all_output, Fragment* all_fragments, Group* stats) {
    const unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= group_count || stats[g].error) return;
    const unsigned start = offsets[groups[g]];
    const Point* points = all_points + kArcFactor * start;
    Contour* contours = all_contours + start;
    Point* output = all_output + kOutputFactor * start;
    Fragment* fragments = all_fragments + start;
    const unsigned n = stats[g].contour_count;
    if (!find_parents(contours, n, points)) { stats[g].error = kWinding; return; }
    unsigned used = 0, emitted = 0, holes = 0;
    for (unsigned i = 0; i < n; ++i) {
        const Contour outer = contours[i];
        if (outer.area < 0) continue;
        Point* path = output + used;
        unsigned count = outer.count;
        for (unsigned j = 0; j < count; ++j) path[j] = points[outer.start + j];
        Wide area = outer.area;
        int prior = -1;
        while (true) {
            int child = -1;
            for (unsigned j = 0; j < n; ++j) {
                const Contour c = contours[j];
                if (c.parent != static_cast<int>(i)) continue;
                const Point key = points[c.start + c.min_vertex];
                if (prior >= 0 && !(points[contours[prior].start + contours[prior].min_vertex] < key)) continue;
                if (child < 0 || key < points[contours[child].start + contours[child].min_vertex]) child = j;
            }
            if (child < 0) break;
            if (!insert_hole(path, count, contours[child], points, contours, n, outer)) {
                stats[g].error = kBridge; return;
            }
            area += contours[child].area;
            ++holes;
            prior = child;
        }
        Wide packed_area = 0;
        for (unsigned j = 0, k = count - 1; j < count; k = j++) {
            packed_area += cross(path[k].x, path[k].y, path[j].x, path[j].y);
        }
        if (area <= 0 || area > INT64_MAX || packed_area != area) { stats[g].error = kBridge; return; }
        fragments[emitted++] = {static_cast<std::int64_t>(area), outer.box, count, outer.direction};
        used += count;
    }
    stats[g].hole_count = holes;
    stats[g].fragment_count = emitted;
    stats[g].vertex_count = used;
}

}  // namespace orthogonal_coverage
