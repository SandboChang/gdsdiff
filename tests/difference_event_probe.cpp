#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstring>
#include <new>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#define __host__
#define __device__
#define __noinline__ __attribute__((noinline))
#define GDSDIFF_CHECK_CLOSED_PREFIX
static unsigned atomicAdd(unsigned* slot, unsigned delta) {
    const auto old = *slot;
    *slot += delta;
    return old;
}
static unsigned atomicCAS(unsigned* slot, unsigned expected, unsigned value) {
    const auto old = *slot;
    if (old == expected) *slot = value;
    return old;
}
#include "cuda_difference_event.cuh"
#include "cuda_exact_geometry.cuh"
#include "cuda_exact_topology.cuh"
#include "cuda_projected_event_order.cuh"

using namespace gdsdiff::cuda_clipper;

constexpr DifferenceBound subject{1, 0, 1, true, false};
constexpr DifferenceBound subject_right{1, 0, -1, true, false};
constexpr DifferenceBound clip{1, 0, -1, false, false};

constexpr auto open = nonzero_difference_crossing(subject, subject_right);
static_assert(open.vertex == DifferenceVertex::open);
static_assert(open.left.winding == -1 && open.right.winding == -1);

constexpr auto quiet = nonzero_difference_crossing({1, 0, 1, false, false}, clip);
static_assert(quiet.vertex == DifferenceVertex::none);

constexpr auto left = nonzero_difference_crossing({1, 0, 1, true, true}, clip);
static_assert(left.vertex == DifferenceVertex::transfer_left);
static_assert(left.left.other == -1 && left.right.other == -1);

constexpr auto right = nonzero_difference_crossing(subject, {1, 0, -1, false, true});
static_assert(right.vertex == DifferenceVertex::transfer_right);

constexpr auto both = nonzero_difference_crossing({1, 0, 1, true, true}, {1, 0, -1, true, true});
static_assert(both.vertex == DifferenceVertex::transfer_both);

constexpr auto close = nonzero_difference_crossing({1, 0, 1, true, true}, {1, 0, -1, false, true});
static_assert(close.vertex == DifferenceVertex::close);

DifferenceBound bounds(const TEdge& edge) {
    return {edge.WindCnt,edge.WindCnt2,edge.WindDelta,edge.PolyTyp == ptSubject,edge.OutIdx >= 0};
}

bool same_bound(DifferenceBound a, DifferenceBound b) {
    return a.winding == b.winding && a.other == b.other && a.delta == b.delta &&
           a.subject == b.subject && a.contributing == b.contributing;
}

constexpr DifferenceBound nonzero_difference_bound(int subject_left, int clip_left, bool subject, int delta) {
    return nonzero_difference_bound({subject_left,clip_left},subject,delta);
}

constexpr bool difference_filled_right(DifferenceBound edge) {
    return (edge.winding < 0) == (edge.delta < 0) ? edge.subject : !edge.subject;
}

void check_crossing_prefixes() {
    for (int s = -5; s <= 5; ++s) for (int c = -5; c <= 5; ++c)
    for (bool a : {false,true}) for (bool b : {false,true}) for (int da : {-1,1}) for (int db : {-1,1}) {
        auto left = nonzero_difference_bound(s,c,a,da);
        auto right = nonzero_difference_bound(s+(a?da:0),c+(a?0:da),b,db);
        auto swapped = nonzero_difference_crossing(left,right);
        switch (swapped.vertex) {
            case DifferenceVertex::open:
            case DifferenceVertex::transfer_both:
                swapped.left.contributing = swapped.right.contributing = true;
                break;
            case DifferenceVertex::close:
                swapped.left.contributing = swapped.right.contributing = false;
                break;
            case DifferenceVertex::transfer_left:
                swapped.left.contributing = false;
                swapped.right.contributing = true;
                break;
            case DifferenceVertex::transfer_right:
                swapped.left.contributing = true;
                swapped.right.contributing = false;
                break;
            case DifferenceVertex::none: break;
        }
        assert(same_bound(swapped.left,nonzero_difference_bound(s+(b?db:0),c+(b?0:db),a,da)));
        assert(same_bound(swapped.right,nonzero_difference_bound(s,c,b,db)));
        if (left.contributing) assert(difference_filled_right(left) == ((s+(a?da:0)) && !(c+(a?0:da))));
    }
}

struct ProjectedOracle : Clipper {
    using Clipper::Clipper;
    std::vector<TEdge*> active() const {
        std::vector<TEdge*> result;
        for (auto* e = m_ActiveEdges; e; e = e->NextInAEL) result.push_back(e);
        return result;
    }
};

void check_live_prefixes(const ProjectedOracle& clipper) {
    int s = 0, c = 0;
    for (const auto* e : clipper.active()) {
        const auto actual = bounds(*e);
        assert(actual.delta == -1 || actual.delta == 1);
        assert(same_bound(actual,nonzero_difference_bound(s,c,actual.subject,actual.delta)));
        (actual.subject ? s : c) += actual.delta;
    }
    assert(!s && !c);
}

void check_projection_intervals() {
    TEdge a{}, b{};
    a.Bot = {0,40}; a.Top = {20,0};
    b.Bot = {10,40}; b.Top = {15,0};
    SetDx(a);
    SetDx(b);
    assert(isolated_projection_interval(a,b,38,30));
    assert(!isolated_projection_interval(a,b,38,12));
    assert(!isolated_projection_interval(a,b,38,0));
    assert(isolated_projection_interval(a,a,38,0));
    const auto x = (1ll<<31);
    a.Bot = {x,40}; a.Top = {x+20,0};
    b.Bot = {x+10,40}; b.Top = {x+15,0};
    assert(!isolated_projection_interval(a,b,38,30));
}

void check_projection_frontier() {
    std::minstd_rand rng(7685);
    for (unsigned trial = 0; trial < 1000; ++trial) {
        const unsigned n = trial & 1 ? 1536 : 2+rng()%48;
        std::vector<TEdge> edges(n);
        std::vector<TEdge*> order(n);
        std::vector<BeamEndpoint> pending(n+1);
        unsigned count = 0;
        for (unsigned i = 0; i < n; ++i) {
            auto* edge = &edges[i];
            edge->Curr.X = trial & 1 ? int(i/2)+int(rng()%17)-30 : int(rng()%19)-13;
            edge->PrevInSEL = i ? edge-1 : nullptr;
            edge->NextInSEL = i+1 < n ? edge+1 : nullptr;
            order[i] = edge;
            if (projection_inversion(edge->PrevInSEL,edge)) pending[count++].edge = edge-1;
        }
        for (unsigned i = count; i > 1; --i) std::swap(pending[i-1],pending[rng()%i]);
        std::vector<IntersectNode> oracle, actual;
        for (unsigned pass = 0; pass+1 < n; ++pass) {
            bool changed = false;
            for (unsigned i = 0; i+pass+1 < n; ++i) {
                auto* a = order[i];
                auto* b = order[i+1];
                if (!projection_inversion(a,b)) continue;
                oracle.push_back({a,b,{},pass,unsigned(oracle.size())});
                std::swap(order[i],order[i+1]);
                changed = true;
            }
            if (!changed) break;
        }
        pending.resize(count+2*oracle.size()+1);
        auto* head = edges.data();
        assert(DrainProjectionFrontier(pending.data(),count,pending.size(),[&](TEdge* a,TEdge* b) {
            if (a->PrevInSEL) a->PrevInSEL->NextInSEL = b; else head = b;
            if (b->NextInSEL) b->NextInSEL->PrevInSEL = a;
            b->PrevInSEL = a->PrevInSEL;
            a->NextInSEL = b->NextInSEL;
            b->NextInSEL = a;
            a->PrevInSEL = b;
        },[&](TEdge* a,TEdge* b) { actual.push_back({a,b,{},0,0}); return true; }));
        for (auto* edge : order) {
            assert(edge == head);
            head = head->NextInSEL;
        }
        assert(!head && actual.size() == oracle.size());
        if (actual.empty()) continue;
        RestoreBubbleOrder(actual.data(),actual.data()+actual.size(),
                           [&](const TEdge* edge) { return 8*(edge-edges.data())+9; });
        for (unsigned i = 0; i < actual.size(); ++i) {
            const auto a = actual[i], b = oracle[i];
            assert(a.Edge1 == b.Edge1 && a.Edge2 == b.Edge2 && a.Pass == b.Pass && a.Order == b.Order);
        }
    }
}

void check_prefix_at_minima() {
    namespace native = gdsdiff::cuda_exact;
    std::minstd_rand rng(29317);
    std::vector<unsigned char> arena(2u<<20);
    for (unsigned trial = 0; trial < 1600; ++trial) {
        Workspace workspace{arena.data(),arena.size()};
        Clipper clipper(workspace);
        Path path(workspace);
        for (unsigned i = 0; i < 24; ++i) {
            const long long x = (rng()%16)*3, y = (rng()%10)*3, w = 1+rng()%24, h = 1+rng()%16;
            native::Point hull[] = {{x,y},{x+w,y},{x+w,y+h},{x,y+h}};
            if ((i+trial)%3 == 0) hull[2].x -= rng()%18;
            if ((i+trial)%7 == 0) std::swap(hull[1],hull[3]);
            if ((i+trial)%11 == 0) std::swap(hull[1],hull[2]);
            native::add_polygon(workspace,clipper,path,{hull,4},{},rng()%2?ptSubject:ptClip);
        }
        PolyTree tree(workspace);
        clipper.Execute(ctDifference,tree,pftNonZero,pftNonZero);
    }
}

void check_requeued_scanbeams() {
    namespace native = gdsdiff::cuda_exact;
    std::vector<unsigned char> arena(1u << 20);
    Workspace workspace{arena.data(),arena.size()};
    Clipper clipper(workspace);
    Path path(workspace);
    for (int i = 0; i < 4; ++i) {
        const auto x = 20*i, y = 15-i;
        const native::Point box[] = {{x,y},{x+10,y},{x+10,y+1},{x,y+1}};
        native::add_polygon(workspace,clipper,path,{box,4},{},ptSubject);
    }
    clipper.StartShared(ctDifference);
    std::vector<long long> observed;
    long long y;
    assert(workspace.ok() && clipper.next_y(y));
    observed.push_back(y);
    clipper.SeedShared(y);
    while (clipper.next_y(y)) {
        observed.push_back(y);
        clipper.CollectShared(y);
        assert(clipper.intersections() == 0);
        clipper.FinishSharedBeam(y);
        assert(workspace.ok());
    }
    const long long distinct[] = {16,15,14,13,12};
    const unsigned candidates[] = {0,1,1,1,1};
    long long schedule[10];
    const auto count = native::expand_requeued_beams(distinct,candidates,5,schedule);
    assert(count == 7 && observed == std::vector<long long>(schedule,schedule+count));
}

void check_projected_tape() {
    namespace native = gdsdiff::cuda_exact;
    using native::ProjectedEvent;
    using native::order_projected_events;
    std::vector<unsigned char> arena(8u << 20);
    Workspace workspace{arena.data(),arena.size()};
    ProjectedOracle clipper(workspace);
    Path path(workspace);
    for (int i = 0; i < 44; ++i) {
        const auto x = 128*i+20;
        const auto j = (i%9)-4;
        const native::Point a[] = {{x,8},{x+18,-1},{x+12,18},{x,12}};
        const native::Point b[] = {{x+4+j,1},{x+20+j,20},{x+2+j,10}};
        native::add_polygon(workspace,clipper,path,{a,4},{},ptSubject);
        native::add_polygon(workspace,clipper,path,{b,3},{},ptClip);
    }
    clipper.StartShared(ctDifference);
    cInt y;
    assert(workspace.ok() && clipper.next_y(y));
    clipper.SeedShared(y);
    check_live_prefixes(clipper);
    bool large_tied_beam = false;
    unsigned paired = 0;
    while (clipper.next_y(y)) {
        clipper.CollectShared(y);
        check_live_prefixes(clipper);
        const auto active = clipper.active();
        // The right operand moves left only once per pass. Its earlier
        // inversions arrive in descending stable projected key order.
        std::vector<std::array<unsigned,3>> predicted;
        for (unsigned right = 0; right < active.size(); ++right) {
            std::vector<unsigned> left;
            for (unsigned i = 0; i < right; ++i)
                if (projection_inversion(active[i],active[right])) left.push_back(i);
            std::sort(left.begin(),left.end(),[&](unsigned a,unsigned b) {
                const auto x = active[a]->Curr.X, y = active[b]->Curr.X;
                return x != y ? x > y : a > b;
            });
            for (unsigned pass = 0; pass < left.size(); ++pass) predicted.push_back({pass,right,left[pass]});
        }
        std::sort(predicted.begin(),predicted.end());
        assert(predicted.size() == clipper.intersections());
        for (unsigned j = 0; j < predicted.size(); ++j) {
            const auto [pass,right,left] = predicted[j];
            const auto& node = clipper.intersection(j);
            assert(node.Pass == pass && node.Order == j && node.Edge1 == active[left] && node.Edge2 == active[right]);
        }
        bool proves_one_pass = true;
        std::vector<const TEdge*> pairs;
        for (const auto* edge : active) {
            const auto prev = edge->PrevInAEL;
            const bool right = projection_inversion(edge,edge->NextInAEL);
            if (right) pairs.push_back(edge);
            if (prev && ((right && projection_inversion(prev,edge)) ||
                         paired_projection_x(*prev) > paired_projection_x(*edge))) proves_one_pass = false;
        }
        if (proves_one_pass) {
            assert(pairs.size() == clipper.intersections());
            for (unsigned j = 0; j < pairs.size(); ++j) {
                const auto& node = clipper.intersection(j);
                assert(node.Pass == 0 && node.Order == j && node.Edge1 == pairs[j] && node.Edge2 == pairs[j]->NextInAEL);
            }
            paired += pairs.size();
        }
        std::vector<unsigned> positions(active.size());
        std::iota(positions.begin(),positions.end(),0u);
        std::vector<IntersectNode> legacy;
        std::vector<ProjectedEvent> tape;
        for (unsigned j = 0; j < clipper.intersections(); ++j) {
            const auto& e = clipper.intersection(j);
            const unsigned a = std::find(active.begin(),active.end(),e.Edge1)-active.begin();
            const unsigned b = std::find(active.begin(),active.end(),e.Edge2)-active.begin();
            assert(a < active.size() && b < active.size());
            const unsigned group = e.Edge1->Bot.X/128;
            assert(group == e.Edge2->Bot.X/128);
            legacy.push_back(e);
            tape.push_back({e.Pt.X,e.Pt.Y,group,0,group,j,e.Pass,e.Order,0,0,a,b,a,b,0});
        }
        // Recover the same pre-sort input from a different grouping order.
        std::reverse(tape.begin(),tape.end());
        std::sort(tape.begin(),tape.end(),native::ProjectedBubbleOrder{});
        assert(order_projected_events(tape.data(),tape.size(),positions.data(),4096));
        if (legacy.size() > 1) {
            sort(legacy.data(),legacy.data()+legacy.size(),[](const auto& a, const auto& b) { return a.Pt.Y > b.Pt.Y; });
            clipper.SharedOrderStart();
            for (size_t i = 0; i < legacy.size(); ++i) {
                if (i && legacy[i-1].Pt.Y == legacy[i].Pt.Y && legacy.size() > 16) large_tied_beam = true;
                size_t j = i;
                while (j < legacy.size() && !clipper.SharedAdjacent(legacy[j])) ++j;
                assert(j < legacy.size());
                swap(legacy[i],legacy[j]);
                clipper.SharedOrderSwap(legacy[i]);
            }
        }
        for (unsigned i = 0; i < legacy.size(); ++i) {
            auto& e = legacy[i];
            assert(tape[i].raw == e.Order && tape[i].sequence == i && tape[i].x == e.Pt.X && tape[i].y == e.Pt.Y);
            clipper.ApplyShared(e);
            check_live_prefixes(clipper);
        }
        clipper.FinishSharedBeam(y);
        assert(workspace.ok());
        check_live_prefixes(clipper);
    }
    assert(large_tied_beam && paired);
    unsigned positions[] = {0,2};
    ProjectedEvent nonadjacent{};
    nonadjacent.second_slot = 1;
    assert(!order_projected_events(&nonadjacent,1,positions,0));
}

int main() {
    namespace native = gdsdiff::cuda_exact;
    check_crossing_prefixes();
    check_projection_intervals();
    check_projection_frontier();
    check_prefix_at_minima();
    std::vector<unsigned char> arena(1u << 20);
    unsigned checked = 0, projected = 0;
    for (int shift = -8; shift <= 8; ++shift) for (bool reverse : {false,true}) {
        Workspace workspace{arena.data(),arena.size()};
        ProjectedOracle clipper(workspace);
        Path input(workspace);
        const native::Point a[] = {{0,8},{18,-1},{12,18},{0,12}};
        const native::Point b[] = {{4+shift,1},{20+shift,20},{2+shift,10}};
        native::add_polygon(workspace,clipper,input,{a,4},{},reverse?ptClip:ptSubject);
        native::add_polygon(workspace,clipper,input,{b,3},{},reverse?ptSubject:ptClip);
        clipper.StartShared(ctDifference);
        cInt y;
        assert(workspace.ok() && clipper.next_y(y));
        clipper.SeedShared(y);
        check_live_prefixes(clipper);
        cInt previous = y;
        while (workspace.ok() && clipper.next_y(y)) {
            const auto before = clipper.active();
            clipper.CollectShared(y);
            check_live_prefixes(clipper);
            std::vector<IntersectNode> nodes;
            for (size_t i = 0; i < clipper.intersections(); ++i) nodes.push_back(clipper.intersection(i));
            const auto ready = clipper.active();
            const auto surviving = [&](const TEdge* e) {
                return e->Bot.Y > previous && std::find(ready.begin(),ready.end(),e) != ready.end();
            };
            std::set<std::pair<TEdge*,TEdge*>> expected;
            for (size_t i = 0; i < before.size(); ++i) {
                const auto first = before[i];
                if (!surviving(first)) continue;
                for (size_t j = i+1; j < before.size(); ++j) {
                    const auto second = before[j];
                    if (surviving(second) && TopX(*first,y) > TopX(*second,y)) expected.emplace(first,second);
                }
            }
            for (const auto& event : nodes) {
                if (!surviving(event.Edge1) || !surviving(event.Edge2)) continue;
                assert(expected.erase({event.Edge1,event.Edge2}) == 1);
                auto a = *event.Edge1, b = *event.Edge2;
                a.Curr.Y = previous;
                IntPoint pt;
                IntersectPoint(a,b,pt);
                if (pt.Y < y) pt = {TopX(a,y),y};
                assert(event.Pt == pt);
                ++projected;
            }
            assert(expected.empty());
            if (nodes.size() > 1) {
                sort(nodes.data(), nodes.data()+nodes.size(), [](const auto& a, const auto& b) {return a.Pt.Y>b.Pt.Y;});
                clipper.SharedOrderStart();
                for (size_t i = 0; i < nodes.size(); ++i) {
                    size_t j = i;
                    while (j < nodes.size() && !clipper.SharedAdjacent(nodes[j])) ++j;
                    assert(j < nodes.size());
                    swap(nodes[i],nodes[j]);
                    clipper.SharedOrderSwap(nodes[i]);
                }
            }
            for (auto& node : nodes) {
                const auto left = bounds(*node.Edge1), right = bounds(*node.Edge2);
                const auto expected = nonzero_difference_crossing(left,right);
                clipper.ApplyShared(node);
                check_live_prefixes(clipper);
                const auto a = bounds(*node.Edge1), b = bounds(*node.Edge2);
                assert(a.winding == expected.left.winding && a.other == expected.left.other);
                assert(b.winding == expected.right.winding && b.other == expected.right.other);
                switch (expected.vertex) {
                    case DifferenceVertex::none:
                        assert(a.contributing == left.contributing && b.contributing == right.contributing);
                        break;
                    case DifferenceVertex::open:
                    case DifferenceVertex::transfer_both:
                        assert(a.contributing && b.contributing);
                        break;
                    case DifferenceVertex::close:
                        assert(!a.contributing && !b.contributing);
                        break;
                    case DifferenceVertex::transfer_left:
                        assert(!a.contributing && b.contributing);
                        break;
                    case DifferenceVertex::transfer_right:
                        assert(a.contributing && !b.contributing);
                        break;
                }
                ++checked;
            }
            clipper.FinishSharedBeam(y);
            check_live_prefixes(clipper);
            previous = y;
        }
        assert(workspace.ok());
    }
    assert(checked > 80);
    assert(projected > 0);
    check_requeued_scanbeams();
    check_projected_tape();
}
