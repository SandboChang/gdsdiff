#pragma once

#include "cuda_exact_workspace.hpp"
#include "cuda_edge_primitives.cuh"
#include "rational_boundary.hpp"

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <climits>
#include <memory>

namespace gdsdiff::cuda_exact::rational_gpu {

namespace edges = orthogonal_coverage;
using namespace rational_boundary;
using XY = edges::Point;
using Box = edges::Box;
using Parameter = edges::Param;

constexpr unsigned missing = UINT_MAX;

inline unsigned blocks(unsigned n) { return (n+255u)/256; }
inline unsigned padded_leaves(unsigned n) {
    unsigned leaves = 1;
    while (leaves < n) leaves *= 2;
    return leaves;
}

struct Polygon { Box box; unsigned first, stop, channels; };
struct SpanY { int low, high; };

enum Failure : unsigned { bad_input = 1, split_work = 2, topology = 3 };
struct Discovery { unsigned long long arcs; unsigned failure; };

__global__ void index_polygons(const XY* xy, const unsigned* offsets, const unsigned char* channels,
        unsigned count, unsigned width, unsigned height, Polygon* polygons, std::uint64_t* keys,
        unsigned* order, unsigned* spans, Discovery* status) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const auto first = offsets[i], stop = offsets[i+1];
    auto box = edges::bounds(xy[first],xy[first]);
    for (unsigned j = first+1; j < stop; ++j) edges::extend(box,xy[j]);
    if (box.x0 < 0 || box.y0 < 0 || unsigned(box.x1) > width || unsigned(box.y1) > height) {
        atomicMax(&status->failure,unsigned(bad_input));
        return;
    }
    polygons[i] = {box,first,stop,channels[i]};
    const auto scale = [](unsigned max_value) { return max(0,17-__clz(max_value+1)); };
    keys[i] = edges::morton16(unsigned(box.x0+box.x1)>>scale(width)) |
              (edges::morton16(unsigned(box.y0+box.y1)>>scale(height))<<1);
    order[i] = i;
    spans[i+1] = stop-first >= 32 ? 2*edges::leaf_count(stop-first) : 0;
}

__global__ void index_segments(const XY* xy, const unsigned* offsets, unsigned n, unsigned count,
        unsigned width, unsigned height, edges::EdgeLocation* locations, std::uint64_t* xy_keys,
        unsigned* xy_order, std::uint64_t* y_keys, unsigned* y_order) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    unsigned first = 0, stop = count;
    while (first+1 < stop) {
        const auto mid = first+(stop-first)/2;
        if (offsets[mid] > i) stop=mid; else first=mid;
    }
    const auto j = i+1 == offsets[first+1] ? offsets[first] : i+1;
    const auto a = xy[i], b = xy[j];
    locations[i] = {j,first};
    const auto scale = [](unsigned max_value) { return max(0,17-__clz(max_value+1)); };
    xy_keys[i] = edges::morton16(unsigned(a.x+b.x)>>scale(width)) |
                 (edges::morton16(unsigned(a.y+b.y)>>scale(height))<<1);
    xy_order[i] = i;
    if (y_keys) {
        y_keys[i] = (std::uint64_t(first)<<32)|unsigned(min(a.y,b.y));
        y_order[i] = i;
    }
}

__global__ void index_leaves(const XY* xy, const edges::EdgeLocation* locations, const Polygon* polygons,
        const unsigned* order, unsigned size, unsigned leaves, Box* tree) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= leaves) return;
    if (i >= size) tree[leaves+i] = {INT_MAX,INT_MAX,INT_MIN,INT_MIN};
    else if (polygons) tree[leaves+i] = polygons[order[i]].box;
    else {
        const auto edge = order[i];
        tree[leaves+i] = edges::bounds(xy[edge],xy[locations[edge].next]);
    }
}

__global__ void index_level(unsigned first, Box* tree) {
    const unsigned i = first+blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= 2*first) return;
    const auto a = tree[2*i], b = tree[2*i+1];
    tree[i] = {min(a.x0,b.x0),min(a.y0,b.y0),max(a.x1,b.x1),max(a.y1,b.y1)};
}

__global__ void index_winding_spans(const XY* xy, const edges::EdgeLocation* locations, const Polygon* polygons,
        const unsigned* order, const unsigned* starts, SpanY* tree) {
    const auto scope = polygons[blockIdx.x];
    const auto leaves = (starts[blockIdx.x+1]-starts[blockIdx.x])/2;
    if (!leaves) return;
    auto* rows = tree+starts[blockIdx.x];
    for (unsigned i = threadIdx.x; i < leaves; i += blockDim.x) {
        SpanY y{INT_MAX,INT_MIN};
        if (i < scope.stop-scope.first) {
            const auto e = order[scope.first+i];
            const auto a = xy[e].y, b = xy[locations[e].next].y;
            if (a != b) y = {min(a,b),max(a,b)};
        }
        rows[leaves+i] = y;
    }
    for (unsigned size = leaves/2; size; size /= 2) {
        __syncthreads();
        for (unsigned i = size+threadIdx.x; i < 2*size; i += blockDim.x)
            rows[i] = {min(rows[2*i].low,rows[2*i+1].low),max(rows[2*i].high,rows[2*i+1].high)};
    }
}

__device__ unsigned after_subtree(unsigned i) {
    i >>= __ffs(~i)-1;
    return i ? i+1 : 0;
}

template <class Scalar> struct WindingPoint {
    Scalar x, y, den;
    Ray normal;

    __device__ void count(XY s, XY e, int& left, int& right) const {
        if (s.y == e.y) return;
        const auto sy = Scalar(s.y)*den-y, ey = Scalar(e.y)*den-y;
        const bool sl = sy > 0 || (!sy && normal.y < 0), el = ey > 0 || (!ey && normal.y < 0);
        const bool sr = sy > 0 || (!sy && normal.y > 0), er = ey > 0 || (!ey && normal.y > 0);
        if (sl == el && sr == er) return;
        const Ray ray{e.x-s.x,e.y-s.y};
        const auto value = Scalar(ray.x)*-sy - Scalar(ray.y)*(x-Scalar(s.x)*den);
        const auto epsilon = turn(ray,normal);
        const bool positive_l = value > 0 || (!value && epsilon > 0);
        const bool negative_l = value < 0 || (!value && epsilon < 0);
        const bool positive_r = value > 0 || (!value && epsilon < 0);
        const bool negative_r = value < 0 || (!value && epsilon > 0);
        left += (!sl && el && positive_l) - (sl && !el && negative_l);
        right += (!sr && er && positive_r) - (sr && !er && negative_r);
    }
};
using SymbolicPoint = WindingPoint<Wide>;

struct ArrangementIndex {
    const XY* xy;
    const edges::EdgeLocation* locations;
    edges::EdgeIndex contacts;
    const Polygon* polygons;
    const Box* boxes;
    const unsigned* polygon_order;
    unsigned polygon_leaves;
    const SpanY* winding_spans;
    const unsigned* winding_offsets;
    const unsigned* winding_order;
    std::int64_t narrow_denominator;

    template <class Scalar>
    __device__ int2 labels_at(XY a, XY b, Parameter t, unsigned& remaining) const {
        const auto dx = b.x-a.x, dy = b.y-a.y;
        const WindingPoint<Scalar> q{Scalar(a.x)*t.denominator+Scalar(dx)*t.numerator,
                                     Scalar(a.y)*t.denominator+Scalar(dy)*t.numerator,
                                     t.denominator,{-dy,dx}};
        unsigned l = 0, r = 0;
        for (unsigned node = 1; node;) {
            if (!remaining) return {-1,-1};
            --remaining;
            const auto box = boxes[node];
            if (box.x0 > box.x1 || q.x < Scalar(box.x0)*q.den || q.x > Scalar(box.x1)*q.den ||
                q.y < Scalar(box.y0)*q.den || q.y > Scalar(box.y1)*q.den) {
                node = after_subtree(node);
                continue;
            }
            if (node < polygon_leaves) { node *= 2; continue; }
            const auto p = polygon_order[node-polygon_leaves];
            const auto polygon = polygons[p];
            node = after_subtree(node);
            if ((polygon.channels&l) == polygon.channels && (polygon.channels&r) == polygon.channels) continue;
            int wl = 0, wr = 0;
            const auto leaves = winding_spans ? (winding_offsets[p+1]-winding_offsets[p])/2 : 0;
            if (leaves) {
                const auto* tree = winding_spans+winding_offsets[p];
                for (unsigned j = 1; j;) {
                    if (!remaining) return {-1,-1};
                    --remaining;
                    const auto y = tree[j];
                    if (y.low <= y.high && q.y >= Scalar(y.low)*q.den && q.y <= Scalar(y.high)*q.den) {
                        if (j < leaves) { j *= 2; continue; }
                        const auto e = winding_order[polygon.first+j-leaves];
                        q.count(xy[e],xy[locations[e].next],wl,wr);
                    }
                    j = after_subtree(j);
                }
            } else {
                if (polygon.stop-polygon.first > remaining) return {-1,-1};
                remaining -= polygon.stop-polygon.first;
                for (unsigned e = polygon.first; e < polygon.stop; ++e) q.count(xy[e],xy[locations[e].next],wl,wr);
            }
            if (wl) l |= polygon.channels;
            if (wr) r |= polygon.channels;
            if ((l&3u) == 3u && (r&3u) == 3u) return {0,0};
        }
        return {int(label(l)),int(label(r))};
    }

    __device__ int2 labels(XY a, XY b, Parameter t, unsigned& remaining) const {
        // Interpolation is within the frame. Each signed determinant is
        // bounded by twice its squared extent times the denominator.
        if (t.denominator <= narrow_denominator) return labels_at<std::int64_t>(a,b,t,remaining);
        return labels_at<Wide>(a,b,t,remaining);
    }

    template <class Visit>
    __device__ bool find_contacts(Box box, Visit visit, unsigned& remaining) const {
        for (unsigned node = 1; node;) {
            if (!remaining) return false;
            --remaining;
            if (edges::contact(box,contacts.boxes[node])) {
                if (node < contacts.leaves) { node *= 2; continue; }
                visit(contacts.order[node-contacts.leaves]);
            }
            node = after_subtree(node);
        }
        return true;
    }
};

__device__ void append_interval(XY a, XY b, Parameter first, Parameter last, int2 classes, unsigned edge,
                                Arc* output, unsigned cap, Discovery* status) {
    if (classes.x == classes.y) return;
    const unsigned n = unsigned(classes.x != 0)+unsigned(classes.y != 0);
    const auto active = __activemask();
    const auto pairs = __ballot_sync(active,n == 2);
    const auto lane = threadIdx.x & 31u;
    const auto earlier = (1u<<lane)-1;
    const auto leader = __ffs(active)-1;
    unsigned long long base = 0;
    if (lane == unsigned(leader)) base = atomicAdd(&status->arcs,__popc(active)+static_cast<unsigned long long>(__popc(pairs)));
    const auto slot = __shfl_sync(active,base,leader)+__popc(active&earlier)+__popc(pairs&earlier);
    if (slot+n > cap) return;
    const auto s = at(a,b,first), t = at(a,b,last);
    const Ray ray{b.x-a.x,b.y-a.y};
    if (classes.x) output[slot] = {s,t,ray,a.x,a.y,unsigned(classes.x),edge};
    if (classes.y) output[slot+unsigned(classes.x != 0)] = {t,s,ray.reverse(),a.x,a.y,unsigned(classes.y),edge};
}

__global__ void discover_boundaries(ArrangementIndex index, unsigned n, Arc* output, unsigned cap, Discovery* status,
                                    unsigned char* deferred, unsigned contact_limit) {
    const unsigned lane = blockIdx.x*blockDim.x+threadIdx.x;
    if (lane >= n) return;
    const auto i = index.contacts.order[lane];
    const auto a = index.xy[i], b = index.xy[index.locations[i].next];
    if (a == b) return;
    const auto box = edges::bounds(a,b);
    Parameter cur{0,1};
    unsigned contact_work = contact_limit, winding_work = 1u<<20;
    for (;;) {
        edges::SplitFrontier nexts;
        nexts.cursor = cur;
        if (!index.find_contacts(box,[&](unsigned j) {
            if (j != i) edges::contact_splits(nexts,a,b,index.xy[j],index.xy[index.locations[j].next],false);
        },contact_work)) break;
        for (const auto next : nexts.points) {
            const Parameter mid{cur.numerator+next.numerator,cur.denominator+next.denominator};
            const auto classes = index.labels(a,b,mid,winding_work);
            if (classes.x < 0) {
                deferred[i] = 1;
                return;
            }
            append_interval(a,b,cur,next,classes,i,output,cap,status);
            if (next.numerator == next.denominator) return;
            cur = next;
        }
    }
    deferred[i] = 1;
}

struct DeferredArc {
    const unsigned char* flags;
    __device__ bool operator()(const Arc& row) const { return flags[row.edge]; }
};

struct DeferredEdge {
    const unsigned char* flags;
    __device__ bool operator()(unsigned i) const { return flags[i]; }
};

struct Cut {
    Parameter t;
    unsigned edge;
    __host__ __device__ bool operator<(const Cut& b) const {
        return edge != b.edge ? edge < b.edge : Wide(t.numerator)*b.t.denominator < Wide(b.t.numerator)*t.denominator;
    }
    __host__ __device__ bool operator==(const Cut& b) const { return !(*this < b) && !(b < *this); }
};

template <bool Store>
__global__ void parallel_cuts(ArrangementIndex index, const unsigned* pending, unsigned jobs, unsigned subtrees,
                             std::uint64_t* counts, Cut* cuts) {
    const unsigned task = blockIdx.x*blockDim.x+threadIdx.x;
    if (task >= jobs) return;
    const auto edge = pending[task/subtrees];
    const auto a = index.xy[edge], b = index.xy[index.locations[edge].next];
    const auto box = edges::bounds(a,b);
    const auto root = subtrees+task%subtrees, end = after_subtree(root);
    std::uint64_t n = 0;
    const auto add = [&](Parameter t) {
        if constexpr (Store) cuts[counts[task]+n] = {t,edge};
        ++n;
    };
    if (root == subtrees) { add({0,1}); add({1,1}); }
    for (auto node = root; node != end;) {
        if (edges::contact(box,index.contacts.boxes[node])) {
            if (node < index.contacts.leaves) { node*=2; continue; }
            const auto j = index.contacts.order[node-index.contacts.leaves];
            const auto c = index.xy[j], d = index.xy[index.locations[j].next];
            const auto relation = edges::intersect_edges(a,b,c,d);
            if (relation.denominator) {
                if (relation.on_both() && relation.t>0 && relation.t<relation.denominator)
                    add({relation.t,relation.denominator});
            } else if (!relation.u) {
                const auto inside = [&](XY p) {
                    int segment = a.x!=b.x ? b.x-a.x : b.y-a.y;
                    int at = a.x!=b.x ? p.x-a.x : p.y-a.y;
                    if (segment < 0) { segment=-segment; at=-at; }
                    if (at>0 && at<segment) add({at,segment});
                };
                inside(c); inside(d);
            }
        }
        node = after_subtree(node);
    }
    if constexpr (!Store) counts[task+1] = n;
}

__global__ void winding_cut_intervals(ArrangementIndex index, const Cut* cuts, unsigned count,
        Arc* output, unsigned cap, Discovery* status) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i+1 >= count || cuts[i].edge != cuts[i+1].edge) return;
    const auto a = cuts[i], b = cuts[i+1];
    const auto start = index.xy[a.edge], end = index.xy[index.locations[a.edge].next];
    unsigned remaining = 1u<<22;
    const auto labels = index.labels(start,end,{a.t.numerator+b.t.numerator,a.t.denominator+b.t.denominator},remaining);
    if (labels.x < 0) atomicMax(&status->failure,unsigned(split_work));
    else append_interval(start,end,a.t,b.t,labels,a.edge,output,cap,status);
}

struct SameArc {
    __host__ __device__ bool operator()(const Arc& a,const Arc& b) const { return a.same_boundary(b); }
};

__global__ void match_arcs(const Arc* arcs, unsigned n, unsigned* next, unsigned* previous, Discovery* state) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const auto& a = arcs[i];
    const auto after_head = [&](const Arc& b) {
        return b.tag > a.tag || (b.tag == a.tag && a.last < b.first);
    };
    unsigned lo = 0, hi = n;
    while (lo < hi) {
        const auto mid = lo+(hi-lo)/2;
        if (arcs[mid].tag < a.tag || (arcs[mid].tag == a.tag && arcs[mid].first < a.last)) lo=mid+1;
        else hi=mid;
    }
    const unsigned first = lo;
    const auto reverse = a.ray.reverse();
    hi = n;
    while (lo < hi) {
        const auto mid = lo+(hi-lo)/2;
        if (!after_head(arcs[mid]) && angle_less(arcs[mid].ray,reverse)) lo=mid+1; else hi=mid;
    }
    unsigned following = lo ? lo-1 : missing;
    if (lo == first) {
        hi = n;
        while (lo < hi) {
            const auto mid = lo+(hi-lo)/2;
            if (!after_head(arcs[mid])) lo=mid+1; else hi=mid;
        }
        following = lo == first ? missing : lo-1;
    }
    if (following == missing || arcs[following].tag != a.tag || !(arcs[following].first == a.last) ||
        (!angle_less(arcs[following].ray,reverse) && !angle_less(reverse,arcs[following].ray)) ||
        atomicCAS(previous+following,missing,i) != missing) {
        atomicMax(&state->failure,unsigned(topology));
    } else next[i] = following;
}

struct Jump { unsigned next, value; };

__global__ void start_roots(const unsigned* next, unsigned n, Jump* roots) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) roots[i] = {next[i],i};
}

template <bool Min>
__global__ void double_links(const Jump* before, Jump* after, unsigned n) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const auto a = before[i];
    if (a.next == missing) after[i] = a;
    else {
        const auto b = before[a.next];
        after[i] = {b.next, Min ? min(a.value,b.value) : a.value+b.value};
    }
}

struct Root {
    const Jump* roots;
    __device__ bool operator()(unsigned i) const { return i == roots[i].value; }
};

__device__ bool stays(const Arc& from,const Arc& to) { return turn(from.ray,to.ray) != 0; }

__global__ void start_ranks(const Arc* arcs, const Jump* roots, const unsigned* previous, unsigned n, Jump* rank) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const auto p = previous[i];
    rank[i] = roots[i].value == i ? Jump{missing,0} : Jump{p,unsigned(stays(arcs[previous[p]],arcs[p]))};
}

__global__ void ring_lengths(const Arc* arcs, const unsigned* heads, const Jump* ranks, const unsigned* previous,
        unsigned groups, unsigned* lengths, unsigned* lookup, Discovery* state) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= groups) return;
    const auto head = heads[i], last = previous[head];
    lengths[i+1] = ranks[last].value+unsigned(stays(arcs[previous[last]],arcs[last]));
    lookup[head] = i;
    if (lengths[i+1] < 3 || !stays(arcs[last],arcs[head])) atomicMax(&state->failure,unsigned(topology));
}

__global__ void start_rings(const Arc* arcs, const unsigned* heads, const unsigned* previous, const unsigned* lengths,
        unsigned groups, Ring* rings) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= groups) return;
    const auto j = heads[i];
    const auto sense = turn(arcs[previous[j]].ray,arcs[j].ray);
    rings[i] = {lengths[i],lengths[i+1]-lengths[i],arcs[j].tag,sense > 0 ? 1 : -1,
                INT_MAX,INT_MAX,INT_MIN,INT_MIN,missing};
}

__global__ void store_rings(const Arc* arcs, const Jump* roots, const Jump* ranks, const unsigned* previous,
        const unsigned* lookup, unsigned n, Ring* rings, Vertex* vertices, unsigned* supports) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n || !stays(arcs[previous[i]],arcs[i])) return;
    const auto& arc = arcs[i];
    auto& group = rings[lookup[roots[i].value]];
    const auto p = reduce(arc.first);
    vertices[group.first+ranks[i].value] = p;
    supports[group.first+ranks[i].value] = i;
    atomicMin(&group.x0,p.x);
    atomicMin(&group.y0,p.y);
    atomicMax(&group.x1,p.x+(p.rx != 0));
    atomicMax(&group.y1,p.y+(p.ry != 0));
}

__global__ void ring_keys(const Ring* rings, unsigned groups, unsigned* order, std::uint64_t* keys, unsigned* holes) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= groups) return;
    const auto row = rings[i];
    order[i] = i;
    keys[i] = edges::morton16(unsigned(row.x0+row.x1)>>12) |
              (edges::morton16(unsigned(row.y0+row.y1)>>12)<<1);
    if (row.orientation < 0) atomicAdd(holes,1u);
}

__global__ void exterior_leaves(const Ring* rings, const unsigned* order, unsigned groups, unsigned leaves, Box* tree) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= leaves) return;
    if (i < groups) {
        const auto r = rings[order[i]];
        if (r.orientation > 0) { tree[i+leaves] = {r.x0,r.y0,r.x1,r.y1}; return; }
    }
    tree[i+leaves] = {INT_MAX,INT_MAX,INT_MIN,INT_MIN};
}

struct RingSample {
    SymbolicPoint at;
    int whole_y;
    std::uint64_t rest_y;

    __device__ bool above(Vertex p) const {
        if (p.y != whole_y) return p.y > whole_y;
        const auto lhs = Wide(p.ry)*at.den, rhs = Wide(rest_y)*p.den;
        return lhs > rhs || (lhs == rhs && at.normal.y < 0);
    }
};

__device__ RingSample sample_ring(Ring row, const Vertex* vertices, const Arc* arcs, const unsigned* supports) {
    const auto first = vertices[row.first], next = vertices[row.first+1];
    const auto ray = arcs[supports[row.first]].ray;
    const auto den = first.den+next.den;
    const auto x = Wide(first.x)*first.den+first.rx+Wide(next.x)*next.den+next.rx;
    const auto y = Wide(first.y)*first.den+first.ry+Wide(next.y)*next.den+next.ry;
    const int floor_y = int(y/den);
    return {{x,y,den,{-row.orientation*ray.y,row.orientation*ray.x}},floor_y,std::uint64_t(y-Wide(floor_y)*den)};
}

__device__ bool contains_ring_point(Ring row, RingSample q, const Vertex* vertices, const Arc* arcs,
                                    const unsigned* supports, unsigned& remaining) {
    if (row.count > remaining) { remaining=0; return false; }
    remaining -= row.count;
    int winding = 0;
    bool above = q.above(vertices[row.first]);
    for (unsigned i = row.first; i < row.first+row.count; ++i) {
        const auto j = i+1 == row.first+row.count ? row.first : i+1;
        const bool end_above = q.above(vertices[j]);
        if (above != end_above) {
            const auto arc = arcs[supports[i]];
            const auto cross = Wide(arc.ray.x)*(q.at.y-Wide(arc.base_y)*q.at.den) -
                               Wide(arc.ray.y)*(q.at.x-Wide(arc.base_x)*q.at.den);
            const auto delta = turn(arc.ray,q.at.normal);
            winding += (!above && (cross > 0 || (!cross && delta > 0))) -
                       (above && (cross < 0 || (!cross && delta < 0)));
        }
        above = end_above;
    }
    return winding != 0;
}

__global__ void locate_holes(Ring* rings, unsigned groups, const Vertex* vertices, const Arc* arcs,
        const unsigned* supports, const unsigned* order, const Box* tree, unsigned leaves, Discovery* status) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= groups || rings[i].orientation > 0) return;
    const auto hole = rings[i];
    const auto q = sample_ring(hole,vertices,arcs,supports);
    unsigned owner = missing, remaining = 1u<<22;
    for (unsigned node = 1; node;) {
        const auto box = tree[node];
        if (q.at.x < Wide(box.x0)*q.at.den || q.at.x > Wide(box.x1)*q.at.den ||
            q.at.y < Wide(box.y0)*q.at.den || q.at.y > Wide(box.y1)*q.at.den) {
            node = after_subtree(node);
            continue;
        }
        if (node < leaves) { node *= 2; continue; }
        const auto j = order[node-leaves];
        const auto candidate = rings[j];
        node = after_subtree(node);
        if (candidate.tag != hole.tag || !contains_ring_point(candidate,q,vertices,arcs,supports,remaining)) continue;
        // Same-class exterior rings do not cross. When both contain q,
        // test the new exterior's own boundary to pick the innermost one.
        if (owner == missing || contains_ring_point(rings[owner],sample_ring(candidate,vertices,arcs,supports),
                                                    vertices,arcs,supports,remaining)) owner = j;
    }
    if (!remaining) atomicMax(&status->failure,unsigned(split_work));
    else if (owner == missing) atomicMax(&status->failure,unsigned(topology));
    else rings[i].parent = owner;
}

struct Boundaries {
    std::unique_ptr<DeviceBuffer<Ring>> rings;
    std::unique_ptr<DeviceBuffer<Vertex>> vertices;
    unsigned ring_count = 0, vertex_count = 0, hole_count = 0;
    std::uint64_t elementary_arcs = 0, deferred_edges = 0;
    double indexing_s = 0, contacts_s = 0, stitch_s = 0;
};

__global__ void arc_lattice_keys(const Arc* arcs, unsigned n, std::uint64_t* keys, unsigned* order) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const auto& arc = arcs[i];
    const auto p = arc.first;
    // Keep different x floors in exact order. At an integer x, y floors can
    // also order the runs. At a fractional x, reserve the entire run for
    // the exact comparator rather than guessing a y order from the grid.
    keys[i] = (std::uint64_t(arc.tag)<<61) | (std::uint64_t(p.x)<<31) |
              (p.rx ? (1ull<<30) : unsigned(p.y));
    order[i] = i;
}

__global__ void exact_arc_runs(const Arc* src, const std::uint64_t* keys, const unsigned* order,
                               unsigned n, Arc* dst, unsigned* declined) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    constexpr unsigned limit = 32;
    unsigned first = i, stop = i+1;
    if (i < n) {
        const auto key = keys[i];
        while (first && i-first < limit && keys[first-1] == key) --first;
        while (stop < n && stop-first <= limit && keys[stop] == key) ++stop;
    }
    const bool oversized = i < n && (stop-first > limit || (first && keys[first-1] == keys[i]));
    if (__syncthreads_or(oversized) && !threadIdx.x) atomicExch(declined,1u);
    if (i >= n || oversized) return;
    const auto& arc = src[order[i]];
    unsigned rank = first;
    for (unsigned j = first; j < stop; ++j) {
        if (j == i) continue;
        const auto& b = src[order[j]];
        rank += j < i ? !(arc < b) : b < arc;
    }
    dst[rank] = arc;
}

inline bool radix_order_arcs(std::unique_ptr<DeviceBuffer<Arc>>& arcs, unsigned n) {
    if (n < 32768 || (sizeof(Arc)+32ull)*n > device_budget->remaining()/2) return false;
    try {
        DeviceBuffer<std::uint64_t> keys(n);
        DeviceBuffer<unsigned> order(n), declined(1);
        auto sorted = std::make_unique<DeviceBuffer<Arc>>(n);
        declined.clear(1);
        arc_lattice_keys<<<blocks(n),256>>>(arcs->get(),n,keys.get(),order.get());
        thrust::sort_by_key(policy_device(),keys.begin(),keys.begin()+n,order.begin());
        exact_arc_runs<<<blocks(n),256>>>(arcs->get(),keys.get(),order.get(),n,sorted->get(),declined.get());
        unsigned oversized = 0;
        declined.download(&oversized,1);
        if (oversized) return false;
        arcs = std::move(sorted);
        return true;
    } catch (const WorkspaceLimit&) {
        return false;
    }
}

inline Discovery require_discovery(const DeviceBuffer<Discovery>& status) {
    Discovery state{};
    status.download(&state,1);
    switch (state.failure) {
        case bad_input: throw std::range_error("normalized geometry cannot use the compact rational frame");
        case split_work: throw WorkspaceLimit("rational edge or winding visit exceeded the admitted work window");
        case topology: throw std::runtime_error("invalid rational boundary successor or empty contour");
    }
    return state;
}

inline Boundaries arrange_input(const XY* points, const DeviceBuffer<XY>* resident_points,
        const unsigned* offsets, const unsigned char* channels,
        unsigned n, unsigned count, unsigned width, unsigned height, unsigned contact_limit) {
    if (!host_budget || !device_budget) throw std::logic_error("rational coverage needs admitted budgets");
    if (!count && !n) return {};
    if (!count || !n || n >= (1u<<29) || count > n/3 || offsets[0] || offsets[count] != n ||
        width >= unsigned(coordinate_limit) || height >= unsigned(coordinate_limit))
        throw std::range_error("invalid compact rational coverage input");
    for (unsigned i = 0; i < count; ++i) {
        if (offsets[i+1] > n || offsets[i+1] < offsets[i]+3 ||
            (channels[i] != 1 && channels[i] != 2 && channels[i] != 4 && channels[i] != 8 && channels[i] != 12))
            throw std::range_error("invalid rational polygon offsets or channels");
    }
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](auto start){ return std::chrono::duration<double>(Clock::now()-start).count(); };
    auto start = Clock::now();
    Boundaries result;
    DeviceBuffer<Discovery> status(1);
    status.clear(1);
    std::unique_ptr<DeviceBuffer<Arc>> arcs;
    unsigned used = 0;
    {
        DeviceBuffer<XY> uploaded(resident_points ? 0 : n);
        const auto& xy = resident_points ? *resident_points : uploaded;
        DeviceBuffer<unsigned> positions(count+1), polygon_order(count), edge_order(n), winding_offsets(count+1);
        DeviceBuffer<unsigned char> masks(count);
        DeviceBuffer<Polygon> polygons(count);
        DeviceBuffer<edges::EdgeLocation> locations(n);
        const auto e_leaves = padded_leaves(n), p_leaves = padded_leaves(count);
        DeviceBuffer<Box> e_tree(2ull*e_leaves), p_tree(2ull*p_leaves);
        if (!resident_points) uploaded.upload(points,n);
        positions.upload(offsets,count+1);
        masks.upload(channels,count);
        winding_offsets.clear(1);
        {
            DeviceBuffer<std::uint64_t> keys(count);
            index_polygons<<<blocks(count),256>>>(xy.get(),positions.get(),masks.get(),count,width,height,
                polygons.get(),keys.get(),polygon_order.get(),winding_offsets.get(),status.get());
            require_discovery(status);
            thrust::sort_by_key(policy_device(),keys.begin(),keys.begin()+count,polygon_order.begin());
        }
        thrust::inclusive_scan(policy_device(),winding_offsets.begin()+1,winding_offsets.begin()+count+1,winding_offsets.begin()+1);
        unsigned y_count = 0;
        check(cudaMemcpy(&y_count,winding_offsets.get()+count,sizeof(y_count),cudaMemcpyDeviceToHost),"measure rational winding index");
        if (y_count*sizeof(SpanY)+32ull*n > device_budget->remaining()/2) y_count = 0;
        DeviceBuffer<SpanY> y_tree(y_count);
        DeviceBuffer<unsigned> y_order(y_count ? n : 0);
        {
            DeviceBuffer<std::uint64_t> keys(n), y_keys(y_count ? n : 0);
            index_segments<<<blocks(n),256>>>(xy.get(),positions.get(),n,count,width,height,locations.get(),keys.get(),
                                               edge_order.get(),y_keys.get(),y_order.get());
            thrust::sort_by_key(policy_device(),keys.begin(),keys.begin()+n,edge_order.begin());
            if (y_count) thrust::sort_by_key(policy_device(),y_keys.begin(),y_keys.begin()+n,y_order.begin());
        }
        index_leaves<<<blocks(e_leaves),256>>>(xy.get(),locations.get(),nullptr,edge_order.get(),n,e_leaves,e_tree.get());
        index_leaves<<<blocks(p_leaves),256>>>(nullptr,nullptr,polygons.get(),polygon_order.get(),count,p_leaves,p_tree.get());
        for (unsigned i = e_leaves/2; i; i /= 2) index_level<<<blocks(i),256>>>(i,e_tree.get());
        for (unsigned i = p_leaves/2; i; i /= 2) index_level<<<blocks(i),256>>>(i,p_tree.get());
        if (y_count) index_winding_spans<<<count,32>>>(xy.get(),locations.get(),polygons.get(),y_order.get(),winding_offsets.get(),y_tree.get());
        const auto span = std::max<std::int64_t>(1,std::max(width,height));
        const ArrangementIndex view{xy.get(),locations.get(),{edge_order.get(),e_tree.get(),e_leaves},polygons.get(),p_tree.get(),
                                    polygon_order.get(),p_leaves,y_tree.get(),winding_offsets.get(),y_order.get(),
                                    (INT64_MAX/2)/(span*span)};
        BlockingStreamWait ready;
        ready.wait("build rational edge and winding indexes");
        result.indexing_s = elapsed(start);
        start = Clock::now();
        DeviceBuffer<unsigned char> deferred(n);
        unsigned capacity = unsigned(std::min<std::uint64_t>(2ull*n,device_budget->remaining()/(2*sizeof(Arc))));
        const auto query_size = [&]() {
            const auto found = require_discovery(status);
            if (found.arcs >= (1u<<30)) throw WorkspaceLimit("rational boundary count exceeds the admitted batch index");
            return unsigned(found.arcs);
        };
        const auto discover = [&]() {
            deferred.clear(n);
            arcs = std::make_unique<DeviceBuffer<Arc>>(capacity);
            status.clear(1);
            discover_boundaries<<<blocks(n),256>>>(view,n,arcs->get(),capacity,status.get(),deferred.get(),contact_limit);
            if (n >= 32768) ready.wait("complete rational contact discovery");
            return query_size();
        };
        used = discover();
        if (used > capacity) {
            arcs.reset();
            capacity = used;
            if (discover() != used) throw std::runtime_error("rational boundary sizing changed during emission");
        }
        const auto ids = thrust::make_counting_iterator(0u);
        const unsigned pending_count = unsigned(thrust::count_if(policy_device(),ids,ids+n,DeferredEdge{deferred.get()}));
        if (pending_count) {
            // Never use the prefix of an unfinished edge. Repartition its
            // contact index over disjoint subtrees and classify every cut
            // interval separately so a long edge cannot occupy one lane.
            used = unsigned(thrust::remove_if(policy_device(),arcs->begin(),arcs->begin()+used,
                                               DeferredArc{deferred.get()})-arcs->begin());
            DeviceBuffer<unsigned> pending(pending_count);
            thrust::copy_if(policy_device(),ids,ids+n,pending.begin(),DeferredEdge{deferred.get()});
            const unsigned subtrees = std::max(1u,e_leaves/4096);
            const auto jobs_limit = std::min<std::uint64_t>(1u<<20,device_budget->remaining()/64);
            auto window = unsigned(std::max<std::uint64_t>(1,jobs_limit/subtrees));
            for (unsigned first = 0; first < pending_count;) {
                auto take = std::min(window,pending_count-first);
                const auto jobs = subtrees*take;
                DeviceBuffer<std::uint64_t> positions(std::uint64_t(jobs)+1);
                positions.clear(1);
                parallel_cuts<false><<<blocks(jobs),256>>>(view,pending.get()+first,jobs,subtrees,positions.get(),nullptr);
                thrust::inclusive_scan(policy_device(),positions.begin()+1,positions.begin()+jobs+1,positions.begin()+1);
                std::uint64_t cut_size = 0;
                check(cudaMemcpy(&cut_size,positions.get()+jobs,sizeof(cut_size),cudaMemcpyDeviceToHost),"measure deferred rational contacts");
                if (!cut_size || cut_size >= (1u<<30) || cut_size*sizeof(Cut) > device_budget->remaining()/3) {
                    if (take == 1) throw WorkspaceLimit("one exact rational contact tape exceeds admitted scratch");
                    window = take/2;
                    continue;
                }
                DeviceBuffer<Cut> cuts(cut_size);
                parallel_cuts<true><<<blocks(jobs),256>>>(view,pending.get()+first,jobs,subtrees,positions.get(),cuts.get());
                thrust::sort(policy_device(),cuts.begin(),cuts.begin()+cut_size);
                const auto distinct = unsigned(thrust::unique(policy_device(),cuts.begin(),cuts.begin()+cut_size)-cuts.begin());
                const auto emit_tail = [&]() {
                    const Discovery prefix{used,0};
                    status.upload(&prefix,1);
                    winding_cut_intervals<<<blocks(distinct),256>>>(view,cuts.get(),distinct,arcs->get(),capacity,status.get());
                    return query_size();
                };
                const auto written = emit_tail();
                if (written > capacity) {
                    auto larger = std::make_unique<DeviceBuffer<Arc>>(written);
                    if (used) check(cudaMemcpy(larger->get(),arcs->get(),std::uint64_t(used)*sizeof(Arc),cudaMemcpyDeviceToDevice),
                                    "preserve complete rational edge arcs");
                    arcs = std::move(larger);
                    capacity = written;
                    if (emit_tail() != written) throw std::runtime_error("rational contact sizing changed during emission");
                }
                used = written;
                first += take;
            }
            result.deferred_edges = pending_count;
        }
    }
    result.contacts_s = elapsed(start);
    result.elementary_arcs = used;
    if (!used) return result;
    start = Clock::now();
    if (!radix_order_arcs(arcs,used)) thrust::sort(policy_device(),arcs->begin(),arcs->begin()+used);
    used = unsigned(thrust::unique(policy_device(),arcs->begin(),arcs->begin()+used,SameArc{})-arcs->begin());
    DeviceBuffer<unsigned> next(used), previous(used), heads(used), lookup(used);
    check(cudaMemset(previous.get(),0xff,used*sizeof(unsigned)),"initialize rational predecessors");
    match_arcs<<<blocks(used),256>>>(arcs->get(),used,next.get(),previous.get(),status.get());
    require_discovery(status);
    DeviceBuffer<Jump> a(used), b(used), ranks(used);
    auto* roots = a.get();
    auto* spare = b.get();
    start_roots<<<blocks(used),256>>>(next.get(),used,roots);
    for (unsigned distance = 1; distance < used; distance *= 2) {
        double_links<true><<<blocks(used),256>>>(roots,spare,used);
        std::swap(roots,spare);
    }
    const auto ids = thrust::make_counting_iterator(0u);
    const auto groups = unsigned(thrust::copy_if(policy_device(),ids,ids+used,heads.begin(),Root{roots})-heads.begin());
    if (!groups) throw std::runtime_error("no closed rational boundaries");
    auto* links = ranks.get();
    start_ranks<<<blocks(used),256>>>(arcs->get(),roots,previous.get(),used,links);
    for (unsigned distance = 1; distance < used; distance *= 2) {
        double_links<false><<<blocks(used),256>>>(links,spare,used);
        std::swap(links,spare);
    }
    DeviceBuffer<unsigned> sizes(groups+1);
    sizes.clear(1);
    ring_lengths<<<blocks(groups),256>>>(arcs->get(),heads.get(),links,previous.get(),groups,sizes.get(),lookup.get(),status.get());
    require_discovery(status);
    thrust::inclusive_scan(policy_device(),sizes.begin()+1,sizes.begin()+groups+1,sizes.begin()+1);
    unsigned vertices = 0;
    check(cudaMemcpy(&vertices,sizes.get()+groups,sizeof(vertices),cudaMemcpyDeviceToHost),"measure rational contours");
    result.rings = std::make_unique<DeviceBuffer<Ring>>(groups);
    result.vertices = std::make_unique<DeviceBuffer<Vertex>>(vertices);
    result.ring_count = groups;
    result.vertex_count = vertices;
    DeviceBuffer<unsigned> supports(vertices);
    start_rings<<<blocks(groups),256>>>(arcs->get(),heads.get(),previous.get(),sizes.get(),groups,result.rings->get());
    store_rings<<<blocks(used),256>>>(arcs->get(),roots,links,previous.get(),lookup.get(),used,result.rings->get(),
                                    result.vertices->get(),supports.get());
    DeviceBuffer<unsigned> hole_count(1), order(groups);
    DeviceBuffer<std::uint64_t> keys(groups);
    hole_count.clear(1);
    const auto leaves = padded_leaves(groups);
    ring_keys<<<blocks(groups),256>>>(result.rings->get(),groups,order.get(),keys.get(),hole_count.get());
    unsigned holes = 0;
    hole_count.download(&holes,1);
    result.hole_count = holes;
    if (holes) {
        DeviceBuffer<Box> tree(2ull*leaves);
        thrust::sort_by_key(policy_device(),keys.begin(),keys.begin()+groups,order.begin());
        exterior_leaves<<<blocks(leaves),256>>>(result.rings->get(),order.get(),groups,leaves,tree.get());
        for (unsigned i = leaves/2; i; i /= 2) index_level<<<blocks(i),256>>>(i,tree.get());
        locate_holes<<<blocks(groups),256>>>(result.rings->get(),groups,result.vertices->get(),arcs->get(),
            supports.get(),order.get(),tree.get(),leaves,status.get());
        require_discovery(status);
    }
    BlockingStreamWait completion;
    completion.wait("stitch rational contour boundary");
    result.stitch_s = elapsed(start);
    return result;
}

inline Boundaries arrange(const XY* points, const unsigned* offsets, const unsigned char* channels,
        unsigned n, unsigned count, unsigned width, unsigned height, unsigned contact_limit = 4096) {
    return arrange_input(points,nullptr,offsets,channels,n,count,width,height,contact_limit);
}

}  // namespace gdsdiff::cuda_exact::rational_gpu
