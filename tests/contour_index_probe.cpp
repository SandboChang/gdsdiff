#include <cassert>
#include <climits>
#include <cstring>
#include <random>
#include <vector>

#define __device__
#define __host__
#define __noinline__ __attribute__((noinline))
#include "cuda_clipper.cuh"

using namespace gdsdiff::cuda_clipper;

int main() {
    std::mt19937 rand(71);
    std::vector<OutPt> points(6144);
    std::vector<OutRec> contours(points.size());
    std::vector<OutRec*> rings;
    unsigned char region[65536];
    Workspace workspace{region,sizeof(region)};
    PolyOutList input(workspace);
    constexpr unsigned ring_size = 256, ring_count = 16;
    for (unsigned k = 0; k < ring_count; ++k) {
        const auto first = k * ring_size;
        for (unsigned j = 0; j < ring_size; ++j) {
            auto& p = points[first + j];
            p.Pt = IntPoint(int(rand() % 200) - 100, int(rand() % 200) - 100);
            p.Next = &points[first + (j + 1) % ring_size];
            p.Prev = &points[first + (j + ring_size - 1) % ring_size];
        }
        contours[k].Pts = &points[first];
        input.push_back(&contours[k]);
        rings.push_back(&contours[k]);
    }
    std::vector<std::uint64_t> storage(ContourIndex::bytes(points.size()) / 8);
    ContourIndex index;
    index.prepare(reinterpret_cast<unsigned char*>(storage.data()),storage.size() * 8,input,1024);
    assert(index.active());
    unsigned n = ring_count * ring_size, next_ring = ring_count;
    for (unsigned i = 0; i < 1000; ++i) {
        auto* a = &points[rand() % n];
        auto* b = &points[rand() % n];
        auto* r = index.owner(a);
        auto* s = index.owner(b);
        assert(r && s);
        if (i % 3 == 0) {
            auto* p = &points[n++];
            p->Pt = a->Pt;
            index.insert_after(a,p);
            p->Prev = a;
            p->Next = a->Next;
            a->Next = p;
            p->Next->Prev = p;
            p->Pt.X += 1;
            p->Pt.Y -= 1;
            index.point_changed(p);
        } else if (i % 3 == 1 && a != b) {
            auto* an = a->Next;
            auto* bn = b->Next;
            index.swap_next(a,bn,b,an);
            a->Next = bn;
            bn->Prev = a;
            b->Next = an;
            an->Prev = b;
            r->Pts = a;
            assert(index.bind(r));
            if (r == s) {
                auto* t = &contours[next_ring++];
                t->Pts = b;
                rings.push_back(t);
                assert(index.bind(t));
            } else {
                s->Pts = nullptr;
            }
        } else {
            ReversePolyPtLinks(r->Pts,&index);
        }
        assert(index.active());
        for (const auto* t : rings) if (auto* p = t->Pts) {
            const auto box = contour_bounds(*t);
            const auto indexed = index.bounds(p);
            assert(box.x0 == indexed.x0 && box.x1 == indexed.x1 && box.y0 == indexed.y0 && box.y1 == indexed.y1);
            assert(index.owner(p) == t);
            const IntPoint interior(int(rand() % 200) - 100, int(rand() % 200) - 100);
            assert(index.locate(interior,p) == PointInPolygon(interior,p));
            assert(index.locate(p->Pt,p) == -1);
        }
    }

    // Match both horizontal query predicates, including duplicates, empty
    // and touching intervals, and queues that have already popped entries.
    std::vector<unsigned char> bytes(1 << 20);
    Workspace intervals{bytes.data(),bytes.size()};
    HorizontalRanges queue(intervals);
    std::vector<std::pair<cInt,cInt>> spans(513);
    assert(queue.reset(spans.size()));
    for (auto& [lo,hi] : spans) {
        lo = int(rand() % 99) - 40;
        hi = lo + rand() % 15;
        queue.add(lo,hi);
    }
    queue.finish();
    for (unsigned i = 0; i < 200; ++i) {
        const auto start = rand() % (spans.size() + 1);
        const cInt lo = int(rand() % 99) - 40, hi = lo + int(rand() % 15);
        const auto& hits = queue.find(lo,hi,start);
        unsigned j = 0;
        for (unsigned k = start; k < spans.size(); ++k) {
            if (HorzSegmentsOverlap(lo,hi,spans[k].first,spans[k].second)) {
                assert(j < hits.size() && hits[j++] == k);
            }
        }
        assert(j == hits.size());
    }
    AxisBuckets<64> axis;
    axis.init(LLONG_MIN,LLONG_MAX);
    assert(axis(LLONG_MIN) == 0 && axis(0) == 32 && axis(LLONG_MAX) == 63);
}
