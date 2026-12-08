/*******************************************************************************
 *                                                                              *
 * Author    :  Angus Johnson                                                   *
 * Version   :  6.4.2                                                           *
 * Date      :  27 February 2017                                                *
 * Website   :  http://www.angusj.com                                           *
 * Copyright :  Angus Johnson 2010-2017                                         *
 *                                                                              *
 * License:                                                                     *
 * Use, modification & distribution is subject to Boost Software License Ver 1. *
 * http://www.boost.org/LICENSE_1_0.txt                                         *
 *                                                                              *
 * Attributions:                                                                *
 * The code in this library is an extension of Bala Vatti's clipping algorithm: *
 * "A generic solution to polygon clipping"                                     *
 * Communications of the ACM, Vol 35, Issue 7 (July 1992) pp 56-63.             *
 * http://portal.acm.org/citation.cfm?id=129906                                 *
 *                                                                              *
 * Computer graphics and geometric modeling: implementation and algorithms      *
 * By Max K. Agoston                                                            *
 * Springer; 1 edition (January 4, 2005)                                        *
 * http://books.google.com/books?q=vatti+clipping+agoston                       *
 *                                                                              *
 * See also:                                                                    *
 * "Polygon Offsetting by Computing Winding Numbers"                            *
 * Paper no. DETC2005-85513 pp. 565-575                                         *
 * ASME 2005 International Design Engineering Technical Conferences             *
 * and Computers and Information in Engineering Conference (IDETC/CIE2005)      *
 * September 24-28, 2005 , Long Beach, California, USA                          *
 * http://www.me.berkeley.edu/~mcmains/pubs/DAC05OffsetPolygon.pdf              *
 *                                                                              *
 *******************************************************************************/

/*******************************************************************************
 *                                                                              *
 * This is a translation of the Delphi Clipper library and the naming style     *
 * used has retained a Delphi flavour.                                          *
 *                                                                              *
 *******************************************************************************/

// Adapted from GDSTK v1.0.1 external/clipper (Clipper 6.4.2).
// https://github.com/heitzmann/gdstk/tree/v1.0.1/external/clipper
// Only the default closed polygon sweep and PolyTree result are retained.
// Explicit arenas and checked status replace implicit sweep allocation.

#pragma once

#include <climits>
#include "cuda_clipper_workspace.cuh"
#if defined(__CUDACC__) || defined(GDSDIFF_CHECK_CLOSED_PREFIX)
#include "cuda_difference_event.cuh"
#endif

namespace gdsdiff::cuda_clipper {

enum ClipType { ctIntersection, ctUnion, ctDifference, ctXor };
enum PolyType : unsigned char { ptSubject, ptClip };
// By far the most widely used winding rules for polygon filling are
// EvenOdd & NonZero (GDI, GDI+, XLib, OpenGL, Cairo, AGG, Quartz, SVG, Gr32)
// Others rules include Positive, Negative and ABS_GTR_EQ_TWO (only in OpenGL)
// see http://glprogramming.com/red/chapter11.html
enum PolyFillType { pftEvenOdd, pftNonZero, pftPositive, pftNegative };

typedef signed long long cInt;
static cInt const loRange = 0x3FFFFFFF;
typedef signed long long long64;  // used by Int128 class
typedef unsigned long long ulong64;

struct IntPoint {
    cInt X;
    cInt Y;
    __device__ IntPoint(cInt x = 0, cInt y = 0) : X(x), Y(y){};

    friend __device__ inline bool operator==(const IntPoint& a, const IntPoint& b) {
        return a.X == b.X && a.Y == b.Y;
    }
    friend __device__ inline bool operator!=(const IntPoint& a, const IntPoint& b) {
        return a.X != b.X || a.Y != b.Y;
    }
};
//------------------------------------------------------------------------------

using Path = Vector<IntPoint>;

class PolyNode;
typedef Vector<PolyNode*> PolyNodes;

class PolyNode {
   public:
    __device__ explicit PolyNode(Workspace& workspace);
    Path Contour;
    PolyNodes Childs;
    PolyNode* Parent;
    __device__ PolyNode* GetNext() const;
    __device__ bool IsHole() const;

   private:
    unsigned Index;  // node index in Parent.Childs
    bool m_IsOpen;
    __device__ PolyNode* GetNextSiblingUp() const;
    __device__ void AddChild(PolyNode& child);
    friend class Clipper;  // to access Index
};

class PolyTree : public PolyNode {
   public:
    __device__ explicit PolyTree(Workspace& workspace) : PolyNode(workspace) {}
    __device__ PolyNode* GetFirst() const;

   private:
    friend class Clipper;  // to access AllNodes
};

// enums that are used internally ...
enum EdgeSide : unsigned char { esLeft = 1, esRight = 2 };

// forward declarations (for stuff used internally) ...
struct TEdge;
struct IntersectNode;
struct LocalMinimum;
struct OutPt;
struct OutRec;
struct Join;

typedef Vector<OutRec*> PolyOutList;
typedef Vector<Join*> JoinList;
typedef Vector<IntersectNode> IntersectList;

//------------------------------------------------------------------------------

struct TEdge {
    IntPoint Bot;
    IntPoint Curr;  // current (updated for every new scanbeam)
    IntPoint Top;
    double Dx;
    PolyType PolyTyp;
    EdgeSide Side;  // side only refers to current side of solution poly
#ifdef __CUDACC__
    unsigned LiveIndex;
#endif
    int WindDelta;  // 1 or -1 depending on winding direction
    int WindCnt;
    int WindCnt2;  // winding count of the opposite polytype
    int OutIdx;
    TEdge* Next;
    TEdge* Prev;
    TEdge* NextInLML;
    TEdge* NextInAEL;
    TEdge* PrevInAEL;
    TEdge* NextInSEL;
    TEdge* PrevInSEL;
};

struct BeamEndpoint {
    TEdge* edge;
    std::uint64_t order;
};
constexpr unsigned kBeamEndpoints = 512;

__device__ inline bool projection_inversion(const TEdge* left, const TEdge* right) {
    return left && right && left->Curr.X > right->Curr.X;
}

template <typename Exchange, typename Contact>
__device__ bool DrainProjectionFrontier(BeamEndpoint* pending, unsigned count, unsigned limit,
                                       Exchange exchange, Contact contact) {
    while (count) {
        auto* left = pending[--count].edge;
        auto* right = left->NextInSEL;
        if (!projection_inversion(left,right)) continue;
        if (!contact(left,right)) return false;
        exchange(left,right);
        // These are the only adjacencies that could become inverted by
        // the swap. Existing entries may be stale and are tested again.
        auto* before = right->PrevInSEL;
        if (projection_inversion(before,right)) {
            if (count == limit) return false;
            pending[count++].edge = before;
        }
        if (projection_inversion(left,left->NextInSEL)) {
            if (count == limit) return false;
            pending[count++].edge = left;
        }
    }
    return true;
}

__device__ inline cInt paired_projection_x(const TEdge& edge) {
    if (projection_inversion(edge.PrevInAEL,&edge)) return edge.PrevInAEL->Curr.X;
    if (projection_inversion(&edge,edge.NextInAEL)) return edge.NextInAEL->Curr.X;
    return edge.Curr.X;
}

__device__ inline bool isolated_projection_interval(const TEdge& left, const TEdge& right, cInt upper, cInt lower) {
    if (upper > left.Bot.Y || upper > right.Bot.Y || lower < left.Top.Y || lower < right.Top.Y ||
        upper <= lower || left.Bot.Y == left.Top.Y || right.Bot.Y == right.Top.Y) return false;
    if (left.Bot == right.Bot && left.Top == right.Top) return true;
    if (!left.Dx && !right.Dx) return left.Bot.X <= right.Bot.X;
    const auto fits = [](IntPoint point) {
        constexpr cInt bound = 1ll<<30;
        return point.X >= -bound && point.X <= bound && point.Y >= -bound && point.Y <= bound;
    };
    if (!fits(left.Bot) || !fits(left.Top) || !fits(right.Bot) || !fits(right.Top)) return false;
    const auto x = [](const TEdge& edge,cInt y) { return double(edge.Bot.X)+edge.Dx*double(y-edge.Bot.Y); };
    // The unrounded gap is affine in Y. A two-DBU gap at both ends
    // dominates both bounds' rounding and double error in this frame.
    return x(right,upper)-x(left,upper) >= 2 && x(right,lower)-x(left,lower) >= 2;
}

struct IntersectNode {
    TEdge* Edge1;
    TEdge* Edge2;
    IntPoint Pt;
    unsigned Pass, Order;
};

template <typename Label>
__device__ void RestoreBubbleOrder(IntersectNode* first, IntersectNode* last, Label label) {
    if (first == last || last-first == 1) return;
    // In the original left-to-right bubble sweep a right operand moves
    // at most once per pass, past its largest remaining predecessor.
    sort(first,last,[&](const auto& a,const auto& b) {
        if (a.Edge2 != b.Edge2) return label(a.Edge2) < label(b.Edge2);
        if (a.Edge1->Curr.X != b.Edge1->Curr.X) return a.Edge1->Curr.X > b.Edge1->Curr.X;
        return label(a.Edge1) > label(b.Edge1);
    });
    unsigned pass = 0;
    for (auto* i = first; i != last; ++i) {
        if (i == first || i[-1].Edge2 != i->Edge2) pass = 0;
        i->Pass = pass++;
    }
    sort(first,last,[&](const auto& a,const auto& b) {
        return a.Pass != b.Pass ? a.Pass < b.Pass : label(a.Edge2) < label(b.Edge2);
    });
    for (auto* i = first; i != last; ++i) i->Order = unsigned(i-first);
}

struct LocalMinimum {
    cInt Y;
    TEdge* LeftBound;
    TEdge* RightBound;
    unsigned ReplayRank = 0;
};

struct OutPt;

// OutRec: contains a path in the clipping solution. Edges in the AEL will
// carry a pointer to an OutRec when they are part of the clipping solution.
struct OutRec {
    int Idx;
    unsigned Ordinal;  // permanent slot; Idx can redirect a joined contour
    bool IsHole;
    bool IsOpen;
    OutRec* FirstLeft;  // see comments in clipper.pas
    PolyNode* PolyNd;
    OutPt* Pts;
    OutPt* BottomPt;
#ifdef __CUDACC__
    TEdge* LiveA;
    TEdge* LiveB;
#endif
};

struct OutPt {
    int Idx;
    unsigned ReplayNode = 0;
    IntPoint Pt;
    OutPt* Next;
    OutPt* Prev;
};

template <unsigned Count>
struct AxisBuckets {
    cInt low;
    unsigned shift;

    __device__ void init(cInt a, cInt b) {
        low = a;
        shift = 0;
        auto span = std::uint64_t(b) - std::uint64_t(a);
        while (span >= Count) { span >>= 1; ++shift; }
    }

    __device__ unsigned operator()(cInt value) const {
        if (value <= low) return 0;
        const auto bucket = (std::uint64_t(value) - std::uint64_t(low)) >> shift;
        return unsigned(min(bucket, std::uint64_t(Count - 1)));
    }
};

struct Join {
    OutPt* OutPt1;
    OutPt* OutPt2;
    IntPoint OffPt;
};

struct JoinRepair {
    OutRec *inner, *outer, *orient;
    unsigned kind;
};

struct JoinSplit {
    OutRec *original, *added;
};

struct ContourBounds {
    cInt x0, y0, x1, y1;
    __device__ bool covers(IntPoint p) const { return x0 <= p.X && p.X <= x1 && y0 <= p.Y && p.Y <= y1; }
};

#include "cuda_contour_index.cuh"

struct RepairIndexNode {
    unsigned bucket = UINT_MAX, prev = 0, next = 0;
    unsigned parent = 0, previous_child = 0, next_child = 0, children = 0;
};

// Keep the original join order while pruning nonoverlapping intervals.
class HorizontalRanges {
    struct Interval { cInt low, high; unsigned ordinal; };
    struct Bound { cInt high; unsigned newest; };
    struct Search { unsigned node, first, stop; };
    Workspace& memory_;
    Vector<Interval> intervals_;
    Vector<Bound> bounds_;
    Vector<unsigned> hits_;
    unsigned leaves_ = 0, count_ = 0;

public:
    __device__ explicit HorizontalRanges(Workspace& memory)
        : memory_(memory), intervals_(memory), bounds_(memory), hits_(memory) {}
    static constexpr unsigned threshold = 96, limit = 16384;

    __device__ bool reset(unsigned size) {
        count_ = 0;
        if (!memory_.ok() || size < threshold || size > limit) return false;
        leaves_ = 1;
        while (leaves_ < size) leaves_ *= 2;
        const auto bytes = (intervals_.capacity() < leaves_ ? leaves_ * sizeof(Interval) : 0)
            + (bounds_.capacity() < 2 * leaves_ ? 2 * leaves_ * sizeof(Bound) : 0)
            + (hits_.capacity() < leaves_ ? leaves_ * sizeof(unsigned) : 0);
        if (bytes > memory_.spare()) return false;
        if (!intervals_.reserve(leaves_) || !bounds_.reserve(2 * leaves_) || !hits_.reserve(leaves_)) {
            if (memory_.status == Status::workspace_exhausted) memory_.status = Status::ok;
            return false;
        }
        intervals_.clear();
        bounds_.clear();
        return true;
    }

    __device__ unsigned capacity() const { return leaves_; }

    __device__ void add(cInt a, cInt b) {
        intervals_.push_back({min(a,b), max(a,b), unsigned(intervals_.size())});
    }

    __device__ __noinline__ void finish() {
        count_ = unsigned(intervals_.size());
        sort(intervals_.begin(), intervals_.end(), [] __device__ (Interval a, Interval b) {
            return a.low < b.low;
        });
        for (unsigned i = 0; i < 2 * leaves_; ++i) bounds_.push_back({LLONG_MIN,0});
        for (unsigned i = 0; i < count_; ++i)
            bounds_[leaves_ + i] = {intervals_[i].high, intervals_[i].ordinal};
        for (unsigned i = leaves_ - 1; i; --i) bounds_[i] = {
            max(bounds_[2 * i].high, bounds_[2 * i + 1].high),
            max(bounds_[2 * i].newest, bounds_[2 * i + 1].newest)};
    }

    __device__ __noinline__ const Vector<unsigned>& find(cInt a, cInt b, unsigned ordinal) {
        hits_.clear();
        const auto low = min(a,b), high = max(a,b);
        Search pending[16];  // At most log2(limit) + 1 entries.
        unsigned n = 0;
        pending[n++] = {1,0,leaves_};
        while (n) {
            const auto p = pending[--n];
            if (p.first >= count_ || intervals_[p.first].low >= high ||
                    bounds_[p.node].high <= low || bounds_[p.node].newest < ordinal) continue;
            if (p.node >= leaves_) hits_.push_back(intervals_[p.first].ordinal);
            else {
                const auto mid = (p.first + p.stop) / 2;
                pending[n++] = {2 * p.node + 1,mid,p.stop};
                pending[n++] = {2 * p.node,p.first,mid};
            }
        }
        sort(hits_.begin(), hits_.end(), [] __device__ (unsigned a, unsigned b) { return a < b; });
        return hits_;
    }
};

// ClipperBase is the ancestor to the Clipper class. It should not be
// instantiated directly. This class simply abstracts the conversion of sets of
// polygon coordinates into edge objects that are stored in a LocalMinima list.
class ClipperBase {
   public:
    __device__ explicit ClipperBase(Workspace& workspace);
    __device__ bool AddPath(const Path& pg, PolyType PolyTyp);
    __device__ size_t minima_count() const { return m_MinimaList.size(); }
    __device__ cInt minima_y(size_t i) const { return m_MinimaList[i].Y; }
    __device__ LocalMinimum minimum(size_t i) const { return m_MinimaList[i]; }
    __device__ void rank_minima(size_t first, const unsigned* ranks, size_t count) {
        if (count != m_MinimaList.size() - first) { workspace_.fail(Status::invalid_sweep); return; }
        for (size_t i = 0; i < count; ++i) m_MinimaList[first + i].ReplayRank = ranks[i];
    }

   protected:
    __device__ void Reset();
    __device__ TEdge* ProcessBound(TEdge* E, bool IsClockwise);
    __device__ void InsertScanbeam(const cInt Y);
    __device__ bool PopScanbeam(cInt& Y);
    __device__ bool LocalMinimaPending();
    __device__ bool PopLocalMinima(cInt Y, const LocalMinimum*& locMin);
    __device__ OutRec* CreateOutRec();
    __device__ void SwapPositionsInAEL(TEdge* edge1, TEdge* edge2);
    __device__ void DeleteFromAEL(TEdge* e);
    __device__ void UpdateEdgeIntoAEL(TEdge*& e);

    typedef Vector<LocalMinimum> MinimaList;
    MinimaList::iterator m_CurrentLM;
    MinimaList m_MinimaList;
    const LocalMinimum* external_ = nullptr;
    const LocalMinimum* external_end_ = nullptr;

    Workspace& workspace_;
    bool m_UseFullRange;
    unsigned m_SlopedEdges = 0;
#ifdef __CUDACC__
    TEdge** m_LiveEdges = nullptr;
    std::uint64_t* m_LiveOrder = nullptr;
    unsigned m_LiveCount = 0;
    unsigned m_LiveCapacity = 0;
    __device__ void TrackOutput(TEdge* edge, int id, bool add);
    __device__ void LabelInsertion(TEdge* edge);
    __device__ bool IsLiveEdge(const TEdge* edge) const {
        return m_LiveEdges && edge->LiveIndex < m_LiveCount && m_LiveEdges[edge->LiveIndex] == edge;
    }
#endif
    __device__ void SetOutputIndex(TEdge* edge, int index);
    PolyOutList m_PolyOuts;
    TEdge* m_ActiveEdges;

    using ScanbeamList = Scanbeam;
    ScanbeamList m_Scanbeam;
};
//------------------------------------------------------------------------------

class Clipper : public ClipperBase {
   public:
    __device__ explicit Clipper(Workspace& workspace);
    __device__ bool Execute(ClipType clipType, PolyTree& polytree, PolyFillType subjFillType,
                 PolyFillType clipFillType);
    __device__ void Start(ClipType clipType, PolyFillType subjFillType, PolyFillType clipFillType);
    __device__ bool Advance(unsigned scanbeams);
    __device__ bool Finish(PolyTree& polytree);
    __device__ void OrientClosed(unsigned first, unsigned stride, unsigned long long* points = nullptr);
    __device__ void CleanClosed(unsigned first, unsigned stride);
    __device__ size_t join_count() const { return m_Joins.size(); }
#ifdef __CUDACC__
    __device__ void CooperativeJoins(unsigned first, unsigned stop, unsigned char* repair, size_t repair_bytes,
                                    unsigned char* rings, size_t ring_bytes);
    __device__ size_t RepairBytes() const;
    __device__ size_t ClosedRecordCount() const { return m_PolyOuts.size(); }
    __device__ const OutRec* ClosedRecord(unsigned i) const { return m_PolyOuts[i]; }
    __device__ const Join* ClosedJoin(unsigned i) const { return m_Joins[i]; }
    __device__ void JoinClosedScope(OutRec* records, const std::uint64_t* members, unsigned count,
                                   Join* joins, const std::uint64_t* order, unsigned join_count);
#endif
    __device__ void SealTree(PolyTree& tree);
    __device__ void StartShared(ClipType clipType);
    __device__ void StartStream(ClipType ct, const LocalMinimum* first, const LocalMinimum* end) {
        StartShared(ct);
        external_ = first;
        external_end_ = end;
        m_UseFullRange = true;
    }
    __device__ bool next_y(cInt& y) const;
    __device__ bool NeedsSharedBeam(cInt local, cInt beam) const {
        return local == beam || m_SlopedEdges || m_SortedEdges;
    }
#ifndef __CUDACC__
    void AdvanceStream(cInt floor, bool& started);
#endif
    __device__ void SeedShared(cInt y);
    __device__ void CollectShared(cInt y);
    __device__ void FinishSharedBeam(cInt y);
#ifdef __CUDACC__
    __device__ bool FinishIndependentBeam(cInt y);
    __device__ bool FinishLocalProjectedBeam(cInt y);
    __device__ bool ProjectedSweepComplete() {
        return !m_ActiveEdges && !m_SortedEdges && !LocalMinimaPending();
    }
    __device__ void IndexProjectedEdges() {
        unsigned rank = 0;
        for (auto* edge = m_ActiveEdges; edge; edge = edge->NextInAEL) edge->LiveIndex = rank++;
    }
    __device__ void EnableWarpProjection(TEdge** edges, std::uint64_t* order, unsigned capacity,
                                         BeamEndpoint* endpoints) {
        m_LiveEdges = edges;
        m_LiveOrder = order;
        m_LiveCapacity = capacity;
        m_BeamEndpoints = endpoints;
    }
    __device__ void EnableHorizontalIndex(unsigned char* bytes, size_t capacity) {
        m_HorizontalMemory.bytes = bytes;
        m_HorizontalMemory.capacity = capacity;
    }
    __device__ bool HasWarpProjection() const { return m_LiveEdges != nullptr; }
    __device__ void CollectSharedWarp(cInt y, unsigned lane, unsigned width, unsigned mask);
    __device__ bool CollectPairedCrossings(cInt y, unsigned lane, unsigned width, unsigned mask);
    __device__ bool CollectFrontierCrossings(cInt y, unsigned lane, unsigned width, unsigned mask);
    __device__ bool IgnoreForeignProjection(cInt local);
    __device__ bool IgnoreForeignProjection(cInt local, unsigned lane, unsigned width, unsigned mask);
    __device__ void FinishSharedWarp(cInt y, unsigned lane, unsigned width, unsigned mask);
    __device__ unsigned indexed_joins() const { return m_IndexedJoins; }
    __device__ unsigned paired_beams() const { return m_PairedBeams; }
    __device__ unsigned frontier_beams() const { return m_FrontierBeams; }
    __device__ unsigned quiet_beams() const { return m_QuietBeams; }
#endif
    __device__ size_t intersections() const { return m_IntersectList.size(); }
    __device__ const IntersectNode& intersection(size_t i) const { return m_IntersectList[i]; }
    __device__ void SharedOrderStart() { CopyAELToSEL(); }
    __device__ bool SharedAdjacent(const IntersectNode& node) const;
    __device__ void SharedOrderSwap(const IntersectNode& node) { SwapPositionsInSEL(node.Edge1, node.Edge2); }
    __device__ void ApplyShared(IntersectNode& node) {
        IntersectEdges(node.Edge1, node.Edge2, node.Pt);
        SwapPositionsInAEL(node.Edge1, node.Edge2);
    }

   private:
    JoinList m_Joins;
    Vector<Join> m_GhostJoins;
    IntersectList m_IntersectList;
    Vector<TEdge*> m_MinimumAnchors;
    Workspace m_HorizontalMemory{nullptr,0};
    HorizontalRanges m_HorizontalRanges;
    Vector<TEdge*> m_HorizontalQueue;
    unsigned m_HorizontalCursor = 0;
    ClipType m_ClipType;
    TEdge* m_SortedEdges;
#ifdef __CUDACC__
    BeamEndpoint* m_BeamEndpoints = nullptr;
    unsigned m_IndexedJoins = 0;
    unsigned m_PairedBeams = 0;
    unsigned m_FrontierBeams = 0;
    unsigned m_QuietBeams = 0;
    cInt m_SharedY = LLONG_MAX;
    cInt m_QuietFor = LLONG_MAX;
    bool m_QuietInterval = false;
    __device__ void ProcessSharedEndpoints(cInt y, unsigned count);
#endif
    cInt m_TopY = 0;
    bool m_Sweeping = false;
    PolyFillType m_ClipFillType;
    PolyFillType m_SubjFillType;
    static constexpr unsigned kRepairGrid = 64;
    RepairIndexNode* m_RepairNodes = nullptr;
    unsigned* m_RepairHeads = nullptr;
    AxisBuckets<kRepairGrid> m_RepairX{}, m_RepairY{};
    ContourIndex m_ContourIndex;
    __device__ void SetWindingCount(TEdge& edge);
    __device__ bool IsEvenOddFillType(const TEdge& edge) const;
    __device__ bool IsEvenOddAltFillType(const TEdge& edge) const;
    __device__ void InsertLocalMinimaIntoAEL(const cInt botY);
    __device__ void BuildMinimumAnchors();
    __device__ TEdge* MinimumAnchor(cInt x) const;
    __device__ void InsertEdgeIntoAEL(TEdge* edge, TEdge* startEdge);
    __device__ void AddEdgeToSEL(TEdge* edge);
    __device__ bool PopEdgeFromSEL(TEdge*& edge);
    __device__ void CopyAELToSEL();
    __device__ void DeleteFromSEL(TEdge* e);
    __device__ void SwapPositionsInSEL(TEdge* edge1, TEdge* edge2);
    __device__ bool IsContributing(const TEdge& edge) const;
    __device__ void DoMaxima(TEdge* e);
    __device__ void ProcessHorizontals();
    __device__ void ProcessHorizontal(TEdge* horzEdge);
    __device__ void AddHorizontalMatches(const TEdge& edge, OutPt* point);
    __device__ void AddGhostMatches(const TEdge& edge, OutPt* point, bool indexed);
    __device__ void AddLocalMaxPoly(TEdge* e1, TEdge* e2, const IntPoint& pt);
    __device__ OutPt* AddLocalMinPoly(TEdge* e1, TEdge* e2, const IntPoint& pt);
    __device__ OutRec* GetOutRec(int idx);
    __device__ void AppendPolygon(TEdge* e1, TEdge* e2);
    __device__ void IntersectEdges(TEdge* e1, TEdge* e2, IntPoint& pt);
    __device__ void SwapOutputs(TEdge* first, TEdge* second);
    __device__ OutPt* AddOutPt(TEdge* e, const IntPoint& pt);
    __device__ OutPt* GetLastOutPt(TEdge* e);
    __device__ bool ProcessIntersections(const cInt topY);
    __device__ void BuildIntersectList(const cInt topY, bool projected = false);
    __device__ void PrepareSharedBeam(cInt y);
    __device__ void ProcessIntersectList();
    __device__ void ProcessEdgesAtTopOfScanbeam(const cInt topY);
    __device__ bool IsTopMaxima(TEdge* edge, cInt y);
    __device__ void PromoteHorizontal(TEdge*& edge);
    __device__ void PromoteIntermediate(TEdge*& edge);
    __device__ void BuildResult2(PolyTree& polytree);
    __device__ void SetHoleState(TEdge* e, OutRec* outrec);
    __device__ bool FixupIntersectionOrder();
    __device__ void FixupOutPolygon(OutRec& outrec);
    __device__ void FixupOutPolyline(OutRec& outrec);
    __device__ void FixHoleLinkage(OutRec& outrec);
    __device__ void AddJoin(OutPt* op1, OutPt* op2, const IntPoint offPt);
    __device__ void ClearJoins();
    __device__ void ClearGhostJoins();
    __device__ void AddGhostJoin(OutPt* op, const IntPoint offPt);
    __device__ bool JoinPoints(Join* j, OutRec* outRec1, OutRec* outRec2, OutRec*& inherited);
    __device__ void JoinCommonEdges();
    __device__ JoinSplit JoinContours(Join* join);
    __device__ OutRec* JoinOwner(const OutPt* point);
    __device__ void RestoreJoinOwners();
    __device__ JoinRepair FinishSplit(JoinSplit split, bool inside, bool contains);
    __device__ JoinRepair JoinOne(Join* join);
    __device__ void RepairJoin(JoinRepair fix, unsigned first, unsigned stride, const ContourBounds* bounds);
    __device__ void InitRepairIndex(unsigned char* repair = nullptr, size_t repair_bytes = 0);
    __device__ void ReindexContour(OutRec& rec);
    __device__ void ReindexParent(OutRec& rec);
    __device__ JoinRepair BeginIndexedJoin(Join* join);
    __device__ void ReindexJoined(OutRec* a, OutRec* b, size_t previous);
    __device__ bool RepairCandidate(OutRec& rec, JoinRepair fix, const ContourBounds& inner, const ContourBounds& outer);
    __device__ void DetachIndexedChildren(JoinRepair fix, const ContourBounds& inner, const ContourBounds& outer);
    __device__ void IndexedJoin(Join* join);
};
//------------------------------------------------------------------------------

enum Direction { dRightToLeft, dLeftToRight };

static int const Unassigned = -1;  // edge not currently 'owning' a solution
static int const Skip = -2;        // edge that would otherwise close a path

#define HORIZONTAL (-1.0E+40)
#define TOLERANCE (1.0e-20)
#define NEAR_ZERO(val) (((val) > -TOLERANCE) && ((val) < TOLERANCE))

struct LocMinSorter {
    __device__ inline bool operator()(const LocalMinimum& locMin1, const LocalMinimum& locMin2) {
        return locMin1.Y == locMin2.Y ? locMin1.ReplayRank < locMin2.ReplayRank : locMin2.Y < locMin1.Y;
    }
};

//------------------------------------------------------------------------------
//------------------------------------------------------------------------------

__device__ inline cInt Round(double val) {
    if ((val < 0))
        return static_cast<cInt>(val - 0.5);
    else
        return static_cast<cInt>(val + 0.5);
}
//------------------------------------------------------------------------------

__device__ inline cInt Abs(cInt val) { return val < 0 ? -val : val; }

//------------------------------------------------------------------------------
// PolyTree methods ...
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ PolyNode* PolyTree::GetFirst() const {
    if (!Childs.empty())
        return Childs[0];
    else
        return 0;
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// PolyNode methods ...
//------------------------------------------------------------------------------

__device__ PolyNode::PolyNode(Workspace& workspace)
    : Contour(workspace), Childs(workspace), Parent(nullptr), Index(0), m_IsOpen(false) {}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ void PolyNode::AddChild(PolyNode& child) {
    unsigned cnt = (unsigned)Childs.size();
    if (!Childs.push_back(&child)) return;
    child.Parent = this;
    child.Index = cnt;
}
//------------------------------------------------------------------------------

__device__ PolyNode* PolyNode::GetNext() const {
    if (!Childs.empty())
        return Childs[0];
    else
        return GetNextSiblingUp();
}
//------------------------------------------------------------------------------

__device__ PolyNode* PolyNode::GetNextSiblingUp() const {
    const PolyNode* node = this;
    while (node->Parent) {
        if (node->Index + 1 < node->Parent->Childs.size())
            return node->Parent->Childs[node->Index + 1];
        node = node->Parent;
    }
    return nullptr;
}
//------------------------------------------------------------------------------

__device__ bool PolyNode::IsHole() const {
    bool result = true;
    PolyNode* node = Parent;
    while (node) {
        result = !result;
        node = node->Parent;
    }
    return result;
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// Int128 class (enables safe math on signed 64bit integers)
// eg Int128 val1((long64)9223372036854775807); //ie 2^63 -1
//    Int128 val2((long64)9223372036854775807);
//    Int128 val3 = val1 * val2;
//    val3.AsString => "85070591730234615847396907784232501249" (8.5e+37)
//------------------------------------------------------------------------------

class Int128 {
   public:
    ulong64 lo;
    long64 hi;

    __device__ Int128(long64 _lo = 0) {
        lo = (ulong64)_lo;
        if (_lo < 0)
            hi = -1;
        else
            hi = 0;
    }

    __device__ Int128(const Int128& val) : lo(val.lo), hi(val.hi) {}

    __device__ Int128(const long64& _hi, const ulong64& _lo) : lo(_lo), hi(_hi) {}

    __device__ Int128& operator=(const Int128& val) {
        lo = val.lo;
        hi = val.hi;
        return *this;
    }

    __device__ Int128& operator=(const long64& val) {
        lo = (ulong64)val;
        if (val < 0)
            hi = -1;
        else
            hi = 0;
        return *this;
    }

    __device__ bool operator==(const Int128& val) const { return (hi == val.hi && lo == val.lo); }

    __device__ bool operator!=(const Int128& val) const { return !(*this == val); }

    __device__ bool operator>(const Int128& val) const {
        if (hi != val.hi)
            return hi > val.hi;
        else
            return lo > val.lo;
    }

    __device__ bool operator<(const Int128& val) const {
        if (hi != val.hi)
            return hi < val.hi;
        else
            return lo < val.lo;
    }

    __device__ bool operator>=(const Int128& val) const { return !(*this < val); }

    __device__ bool operator<=(const Int128& val) const { return !(*this > val); }

    __device__ Int128& operator+=(const Int128& rhs) {
        hi += rhs.hi;
        lo += rhs.lo;
        if (lo < rhs.lo) hi++;
        return *this;
    }

    __device__ Int128 operator+(const Int128& rhs) const {
        Int128 result(*this);
        result += rhs;
        return result;
    }

    __device__ Int128& operator-=(const Int128& rhs) {
        *this += -rhs;
        return *this;
    }

    __device__ Int128 operator-(const Int128& rhs) const {
        Int128 result(*this);
        result -= rhs;
        return result;
    }

    __device__ Int128 operator-() const  // unary negation
    {
        if (lo == 0)
            return Int128(-hi, 0);
        else
            return Int128(~hi, ~lo + 1);
    }

    __device__ operator double() const {
        const double shift64 = 18446744073709551616.0;  // 2^64
        if (hi < 0) {
            if (lo == 0)
                return (double)hi * shift64;
            else
                return -(double)(~lo + ~hi * shift64);
        } else
            return (double)(lo + hi * shift64);
    }
};
//------------------------------------------------------------------------------

__device__ Int128 Int128Mul(long64 lhs, long64 rhs) {
    bool negate = (lhs < 0) != (rhs < 0);

    if (lhs < 0) lhs = -lhs;
    ulong64 int1Hi = ulong64(lhs) >> 32;
    ulong64 int1Lo = ulong64(lhs & 0xFFFFFFFF);

    if (rhs < 0) rhs = -rhs;
    ulong64 int2Hi = ulong64(rhs) >> 32;
    ulong64 int2Lo = ulong64(rhs & 0xFFFFFFFF);

    // nb: see comments in clipper.pas
    ulong64 a = int1Hi * int2Hi;
    ulong64 b = int1Lo * int2Lo;
    ulong64 c = int1Hi * int2Lo + int1Lo * int2Hi;

    Int128 tmp;
    tmp.hi = long64(a + (c >> 32));
    tmp.lo = long64(c << 32);
    tmp.lo += long64(b);
    if (tmp.lo < b) tmp.hi++;
    if (negate) tmp = -tmp;
    return tmp;
};

//------------------------------------------------------------------------------
// Miscellaneous global functions
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ double Area(const OutPt* op, unsigned long long* points = nullptr) {
    const OutPt* startOp = op;
    if (!op) return 0;
    double a = 0;
    unsigned long long n = 0;
    do {
        a += (double)(op->Prev->Pt.X + op->Pt.X) * (double)(op->Prev->Pt.Y - op->Pt.Y);
        ++n;
        op = op->Next;
    } while (op != startOp);
    if (points) *points += n;
    return a * 0.5;
}
//------------------------------------------------------------------------------

__device__ double Area(const OutRec& outRec) { return Area(outRec.Pts); }
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

// See "The Point in Polygon Problem for Arbitrary Polygons" by Hormann & Agathos
// http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.88.5498&rep=rep1&type=pdf
//------------------------------------------------------------------------------

__device__ inline int RayEdge(const IntPoint& pt, const IntPoint& a, const IntPoint& b) {
    if (b.Y == pt.Y && (b.X == pt.X || (a.Y == pt.Y && ((b.X > pt.X) == (a.X < pt.X))))) return -1;
    if ((a.Y < pt.Y) == (b.Y < pt.Y)) return 0;
    if (a.X >= pt.X && b.X > pt.X) return 1;
    if (a.X < pt.X && b.X <= pt.X) return 0;
    const double d = double(a.X - pt.X) * (b.Y - pt.Y) - double(b.X - pt.X) * (a.Y - pt.Y);
    if (!d) return -1;
    return (d > 0) == (b.Y > a.Y);
}

__device__ int PointInPolygon(const IntPoint& pt, OutPt* op) {
    int result = 0;
    const auto* start = op;
    do {
        const auto edge = RayEdge(pt, op->Pt, op->Next->Pt);
        if (edge < 0) return -1;
        result ^= edge;
        op = op->Next;
    } while (op != start);
    return result;
}
//------------------------------------------------------------------------------

__device__ bool Poly2ContainsPoly1(OutPt* OutPt1, OutPt* OutPt2, const ContourIndex* topology = nullptr) {
    OutPt* op = OutPt1;
    do {
        // nb: PointInPolygon returns 0 if false, +1 if true, -1 if pt on polygon
        int res = topology ? topology->locate(op->Pt, OutPt2) : PointInPolygon(op->Pt, OutPt2);
        if (res >= 0) return res > 0;
        op = op->Next;
    } while (op != OutPt1);
    return true;
}
//----------------------------------------------------------------------

__device__ bool SlopesEqual(const TEdge& e1, const TEdge& e2, bool UseFullInt64Range) {
    if (UseFullInt64Range)
        return Int128Mul(e1.Top.Y - e1.Bot.Y, e2.Top.X - e2.Bot.X) ==
               Int128Mul(e1.Top.X - e1.Bot.X, e2.Top.Y - e2.Bot.Y);
    else
        return (e1.Top.Y - e1.Bot.Y) * (e2.Top.X - e2.Bot.X) ==
               (e1.Top.X - e1.Bot.X) * (e2.Top.Y - e2.Bot.Y);
}
//------------------------------------------------------------------------------

__device__ bool SlopesEqual(const IntPoint pt1, const IntPoint pt2, const IntPoint pt3,
                 bool UseFullInt64Range) {
    if (UseFullInt64Range)
        return Int128Mul(pt1.Y - pt2.Y, pt2.X - pt3.X) == Int128Mul(pt1.X - pt2.X, pt2.Y - pt3.Y);
    else
        return (pt1.Y - pt2.Y) * (pt2.X - pt3.X) == (pt1.X - pt2.X) * (pt2.Y - pt3.Y);
}
//------------------------------------------------------------------------------

__device__ bool SlopesEqual(const IntPoint pt1, const IntPoint pt2, const IntPoint pt3, const IntPoint pt4,
                 bool UseFullInt64Range) {
    if (UseFullInt64Range)
        return Int128Mul(pt1.Y - pt2.Y, pt3.X - pt4.X) == Int128Mul(pt1.X - pt2.X, pt3.Y - pt4.Y);
    else
        return (pt1.Y - pt2.Y) * (pt3.X - pt4.X) == (pt1.X - pt2.X) * (pt3.Y - pt4.Y);
}
//------------------------------------------------------------------------------

__device__ inline bool IsHorizontal(TEdge& e) { return e.Dx == HORIZONTAL; }
//------------------------------------------------------------------------------

__device__ inline double GetDx(const IntPoint pt1, const IntPoint pt2) {
    return (pt1.Y == pt2.Y) ? HORIZONTAL : (double)(pt2.X - pt1.X) / (pt2.Y - pt1.Y);
}
//---------------------------------------------------------------------------

__device__ inline void SetDx(TEdge& e) {
    cInt dy = (e.Top.Y - e.Bot.Y);
    if (dy == 0)
        e.Dx = HORIZONTAL;
    else
        e.Dx = (double)(e.Top.X - e.Bot.X) / dy;
}
//---------------------------------------------------------------------------

__device__ inline void SwapSides(TEdge& Edge1, TEdge& Edge2) {
    EdgeSide Side = Edge1.Side;
    Edge1.Side = Edge2.Side;
    Edge2.Side = Side;
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ inline cInt TopX(TEdge& edge, const cInt currentY) {
    return (currentY == edge.Top.Y || edge.Dx == 0) ? edge.Top.X
                                    : edge.Bot.X + Round(edge.Dx * (currentY - edge.Bot.Y));
}
//------------------------------------------------------------------------------

__device__ void IntersectPoint(TEdge& Edge1, TEdge& Edge2, IntPoint& ip) {

    double b1, b2;
    if (Edge1.Dx == Edge2.Dx) {
        ip.Y = Edge1.Curr.Y;
        ip.X = TopX(Edge1, ip.Y);
        return;
    } else if (Edge1.Dx == 0) {
        ip.X = Edge1.Bot.X;
        if (IsHorizontal(Edge2))
            ip.Y = Edge2.Bot.Y;
        else {
            b2 = Edge2.Bot.Y - (Edge2.Bot.X / Edge2.Dx);
            ip.Y = Round(ip.X / Edge2.Dx + b2);
        }
    } else if (Edge2.Dx == 0) {
        ip.X = Edge2.Bot.X;
        if (IsHorizontal(Edge1))
            ip.Y = Edge1.Bot.Y;
        else {
            b1 = Edge1.Bot.Y - (Edge1.Bot.X / Edge1.Dx);
            ip.Y = Round(ip.X / Edge1.Dx + b1);
        }
    } else {
        b1 = Edge1.Bot.X - Edge1.Bot.Y * Edge1.Dx;
        b2 = Edge2.Bot.X - Edge2.Bot.Y * Edge2.Dx;
        double q = (b2 - b1) / (Edge1.Dx - Edge2.Dx);
        ip.Y = Round(q);
        if (::fabs(Edge1.Dx) < ::fabs(Edge2.Dx))
            ip.X = Round(Edge1.Dx * q + b1);
        else
            ip.X = Round(Edge2.Dx * q + b2);
    }

    if (ip.Y < Edge1.Top.Y || ip.Y < Edge2.Top.Y) {
        if (Edge1.Top.Y > Edge2.Top.Y)
            ip.Y = Edge1.Top.Y;
        else
            ip.Y = Edge2.Top.Y;
        if (::fabs(Edge1.Dx) < ::fabs(Edge2.Dx))
            ip.X = TopX(Edge1, ip.Y);
        else
            ip.X = TopX(Edge2, ip.Y);
    }
    // finally, don't allow 'ip' to be BELOW curr.Y (ie bottom of scanbeam) ...
    if (ip.Y > Edge1.Curr.Y) {
        ip.Y = Edge1.Curr.Y;
        // use the more vertical edge to derive X ...
        if (::fabs(Edge1.Dx) > ::fabs(Edge2.Dx))
            ip.X = TopX(Edge2, ip.Y);
        else
            ip.X = TopX(Edge1, ip.Y);
    }
}
//------------------------------------------------------------------------------

__device__ void ReversePolyPtLinks(OutPt* pp, ContourIndex* topology = nullptr) {
    if (!pp) return;
    OutPt *pp1, *pp2;
    pp1 = pp;
    do {
        pp2 = pp1->Next;
        pp1->Next = pp1->Prev;
        pp1->Prev = pp2;
        if (topology) topology->reverse_node(pp1);
        pp1 = pp2;
    } while (pp1 != pp);
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ inline void InitEdge(TEdge* e, TEdge* eNext, TEdge* ePrev, const IntPoint& Pt) {
    ::memset((void*)e, 0, sizeof(TEdge));
    e->Next = eNext;
    e->Prev = ePrev;
    e->Curr = Pt;
    e->OutIdx = Unassigned;
}
//------------------------------------------------------------------------------

__device__ void InitEdge2(TEdge& e, PolyType Pt) {
    if (e.Curr.Y >= e.Next->Curr.Y) {
        e.Bot = e.Curr;
        e.Top = e.Next->Curr;
    } else {
        e.Top = e.Curr;
        e.Bot = e.Next->Curr;
    }
    SetDx(e);
    e.PolyTyp = Pt;
}
//------------------------------------------------------------------------------

__device__ TEdge* RemoveEdge(TEdge* e) {
    // removes e from double_linked_list (but without removing from memory)
    e->Prev->Next = e->Next;
    e->Next->Prev = e->Prev;
    TEdge* result = e->Next;
    e->Prev = 0;  // flag as removed (see ClipperBase.Clear)
    return result;
}
//------------------------------------------------------------------------------

__device__ inline void ReverseHorizontal(TEdge& e) {
    // swap horizontal edges' Top and Bottom x's so they follow the natural
    // progression of the bounds - ie so their xbots will align with the
    // adjoining lower edge. [Helpful in the ProcessHorizontal() method.]
    swap(e.Top.X, e.Bot.X);
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ bool FirstIsBottomPt(const OutPt* btmPt1, const OutPt* btmPt2) {
    OutPt* p = btmPt1->Prev;
    while ((p->Pt == btmPt1->Pt) && (p != btmPt1)) p = p->Prev;
    double dx1p = ::fabs(GetDx(btmPt1->Pt, p->Pt));
    p = btmPt1->Next;
    while ((p->Pt == btmPt1->Pt) && (p != btmPt1)) p = p->Next;
    double dx1n = ::fabs(GetDx(btmPt1->Pt, p->Pt));

    p = btmPt2->Prev;
    while ((p->Pt == btmPt2->Pt) && (p != btmPt2)) p = p->Prev;
    double dx2p = ::fabs(GetDx(btmPt2->Pt, p->Pt));
    p = btmPt2->Next;
    while ((p->Pt == btmPt2->Pt) && (p != btmPt2)) p = p->Next;
    double dx2n = ::fabs(GetDx(btmPt2->Pt, p->Pt));

    if (max(dx1p, dx1n) == max(dx2p, dx2n) &&
        min(dx1p, dx1n) == min(dx2p, dx2n))
        return Area(btmPt1) > 0;  // if otherwise identical use orientation
    else
        return (dx1p >= dx2p && dx1p >= dx2n) || (dx1n >= dx2p && dx1n >= dx2n);
}
//------------------------------------------------------------------------------

__device__ OutPt* GetBottomPt(OutPt* pp) {
    OutPt* dups = 0;
    OutPt* p = pp->Next;
    while (p != pp) {
        if (p->Pt.Y > pp->Pt.Y) {
            pp = p;
            dups = 0;
        } else if (p->Pt.Y == pp->Pt.Y && p->Pt.X <= pp->Pt.X) {
            if (p->Pt.X < pp->Pt.X) {
                dups = 0;
                pp = p;
            } else {
                if (p->Next != pp && p->Prev != pp) dups = p;
            }
        }
        p = p->Next;
    }
    if (dups) {
        // there appears to be at least 2 vertices at BottomPt so ...
        while (dups != p) {
            if (!FirstIsBottomPt(p, dups)) pp = dups;
            dups = dups->Next;
            while (dups->Pt != pp->Pt) dups = dups->Next;
        }
    }
    return pp;
}
//------------------------------------------------------------------------------

__device__ bool Pt2IsBetweenPt1AndPt3(const IntPoint pt1, const IntPoint pt2, const IntPoint pt3) {
    if ((pt1 == pt3) || (pt1 == pt2) || (pt3 == pt2))
        return false;
    else if (pt1.X != pt3.X)
        return (pt2.X > pt1.X) == (pt2.X < pt3.X);
    else
        return (pt2.Y > pt1.Y) == (pt2.Y < pt3.Y);
}
//------------------------------------------------------------------------------

__device__ bool HorzSegmentsOverlap(cInt seg1a, cInt seg1b, cInt seg2a, cInt seg2b) {
    if (seg1a > seg1b) swap(seg1a, seg1b);
    if (seg2a > seg2b) swap(seg2a, seg2b);
    return (seg1a < seg2b) && (seg2a < seg1b);
}

//------------------------------------------------------------------------------
// ClipperBase class methods ...
//------------------------------------------------------------------------------

__device__ ClipperBase::ClipperBase(Workspace& workspace)
    : m_MinimaList(workspace), workspace_(workspace), m_UseFullRange(false),
      m_PolyOuts(workspace), m_ActiveEdges(nullptr), m_Scanbeam(workspace)
{
    m_CurrentLM = m_MinimaList.begin();  // begin() == end() here
    m_UseFullRange = false;
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ TEdge* FindNextLocMin(TEdge* E) {
    for (;;) {
        while (E->Bot != E->Prev->Bot || E->Curr == E->Top) E = E->Next;
        if (!IsHorizontal(*E) && !IsHorizontal(*E->Prev)) break;
        while (IsHorizontal(*E->Prev)) E = E->Prev;
        TEdge* E2 = E;
        while (IsHorizontal(*E)) E = E->Next;
        if (E->Top.Y == E->Prev->Bot.Y) continue;  // ie just an intermediate horz.
        if (E2->Prev->Bot.X < E->Bot.X) E = E2;
        break;
    }
    return E;
}
//------------------------------------------------------------------------------

__device__ TEdge* ClipperBase::ProcessBound(TEdge* E, bool NextIsForward) {
    TEdge* Result = E;
    TEdge* Horz = 0;

    TEdge* EStart;

    if (IsHorizontal(*E)) {
        // We need to be careful with open paths because this may not be a
        // true local minima (ie E may be following a skip edge).
        // Also, consecutive horz. edges may start heading left before going right.
        if (NextIsForward)
            EStart = E->Prev;
        else
            EStart = E->Next;
        if (IsHorizontal(*EStart))  // ie an adjoining horizontal skip edge
        {
            if (EStart->Bot.X != E->Bot.X && EStart->Top.X != E->Bot.X) ReverseHorizontal(*E);
        } else if (EStart->Bot.X != E->Bot.X)
            ReverseHorizontal(*E);
    }

    EStart = E;
    if (NextIsForward) {
        while (Result->Top.Y == Result->Next->Bot.Y && Result->Next->OutIdx != Skip)
            Result = Result->Next;
        if (IsHorizontal(*Result) && Result->Next->OutIdx != Skip) {
            // nb: at the top of a bound, horizontals are added to the bound
            // only when the preceding edge attaches to the horizontal's left vertex
            // unless a Skip edge is encountered when that becomes the top divide
            Horz = Result;
            while (IsHorizontal(*Horz->Prev)) Horz = Horz->Prev;
            if (Horz->Prev->Top.X > Result->Next->Top.X) Result = Horz->Prev;
        }
        while (E != Result) {
            E->NextInLML = E->Next;
            if (IsHorizontal(*E) && E != EStart && E->Bot.X != E->Prev->Top.X)
                ReverseHorizontal(*E);
            E = E->Next;
        }
        if (IsHorizontal(*E) && E != EStart && E->Bot.X != E->Prev->Top.X) ReverseHorizontal(*E);
        Result = Result->Next;  // move to the edge just beyond current bound
    } else {
        while (Result->Top.Y == Result->Prev->Bot.Y && Result->Prev->OutIdx != Skip)
            Result = Result->Prev;
        if (IsHorizontal(*Result) && Result->Prev->OutIdx != Skip) {
            Horz = Result;
            while (IsHorizontal(*Horz->Next)) Horz = Horz->Next;
            if (Horz->Next->Top.X == Result->Prev->Top.X || Horz->Next->Top.X > Result->Prev->Top.X)
                Result = Horz->Next;
        }

        while (E != Result) {
            E->NextInLML = E->Prev;
            if (IsHorizontal(*E) && E != EStart && E->Bot.X != E->Next->Top.X)
                ReverseHorizontal(*E);
            E = E->Prev;
        }
        if (IsHorizontal(*E) && E != EStart && E->Bot.X != E->Next->Top.X) ReverseHorizontal(*E);
        Result = Result->Prev;  // move to the edge just beyond current bound
    }

    return Result;
}
//------------------------------------------------------------------------------

__device__ bool ClipperBase::AddPath(const Path& pg, PolyType PolyTyp) {
    if (!workspace_.ok() || pg.size() < 3) return false;
    int highI = int(pg.size()) - 1;
    while (highI > 0 && pg[highI] == pg[0]) --highI;
    while (highI > 0 && pg[highI] == pg[highI - 1]) --highI;
    if (highI < 2) return false;

    // Local DBU coordinates were checked by the task before adding paths.
    for (const auto& point : pg) {
        if (point.X > loRange || point.Y > loRange || point.X < -loRange || point.Y < -loRange)
            m_UseFullRange = true;
    }
    const size_t mark = workspace_.used;
    TEdge* edges = workspace_.allocate<TEdge>(highI + 1);
    if (!edges) return false;
    for (int i = 0; i <= highI; ++i) ::new (edges + i) TEdge;

    bool IsFlat = true;
    edges[1].Curr = pg[1];
    InitEdge(&edges[0], &edges[1], &edges[highI], pg[0]);
    InitEdge(&edges[highI], &edges[0], &edges[highI - 1], pg[highI]);
    for (int i = highI - 1; i >= 1; --i)
        InitEdge(&edges[i], &edges[i + 1], &edges[i - 1], pg[i]);
    TEdge* eStart = &edges[0];

    // 2. Remove duplicate vertices, and (when closed) collinear edges ...
    TEdge *E = eStart, *eLoopStop = eStart;
    for (;;) {
        // nb: allows matching start and end points when not Closed ...
        if (E->Curr == E->Next->Curr) {
            if (E == E->Next) break;
            if (E == eStart) eStart = E->Next;
            E = RemoveEdge(E);
            eLoopStop = E;
            continue;
        }
        if (E->Prev == E->Next)
            break;  // only two vertices
        else if (SlopesEqual(E->Prev->Curr, E->Curr, E->Next->Curr, m_UseFullRange)) {
            // Collinear edges are allowed for open paths but in closed paths
            // the default is to merge adjacent collinear edges into a single edge.
            // However, if the PreserveCollinear property is enabled, only overlapping
            // collinear edges (ie spikes) will be removed from closed paths.
            if (E == eStart) eStart = E->Next;
            E = RemoveEdge(E);
            E = E->Prev;
            eLoopStop = E;
            continue;
        }
        E = E->Next;
        if (E == eLoopStop) break;
    }

    if (E->Prev == E->Next) {
        workspace_.used = mark;
        return false;
    }

    // 3. Do second stage of edge initialization ...
    E = eStart;
    do {
        InitEdge2(*E, PolyTyp);
        E = E->Next;
        if (IsFlat && E->Curr.Y != eStart->Curr.Y) IsFlat = false;
    } while (E != eStart);

    // 4. Finally, add edge bounds to LocalMinima list ...

    if (IsFlat) {
        workspace_.used = mark;
        return false;
    }

    bool leftBoundIsForward;
    TEdge* EMin = 0;

    // workaround to avoid an endless loop in the while loop below when
    // open paths have matching start and end points ...
    if (E->Prev->Bot == E->Prev->Top) E = E->Next;

    for (;;) {
        E = FindNextLocMin(E);
        if (E == EMin)
            break;
        else if (!EMin)
            EMin = E;

        // E and E.Prev now share a local minima (left aligned if horizontal).
        // Compare their slopes to find which starts which bound ...
        MinimaList::value_type locMin;
        locMin.Y = E->Bot.Y;
        if (E->Dx < E->Prev->Dx) {
            locMin.LeftBound = E->Prev;
            locMin.RightBound = E;
            leftBoundIsForward = false;  // Q.nextInLML = Q.prev
        } else {
            locMin.LeftBound = E;
            locMin.RightBound = E->Prev;
            leftBoundIsForward = true;  // Q.nextInLML = Q.next
        }

        if (locMin.LeftBound->Next == locMin.RightBound)
            locMin.LeftBound->WindDelta = -1;
        else
            locMin.LeftBound->WindDelta = 1;
        locMin.RightBound->WindDelta = -locMin.LeftBound->WindDelta;

        E = ProcessBound(locMin.LeftBound, leftBoundIsForward);
        if (E->OutIdx == Skip) E = ProcessBound(E, leftBoundIsForward);

        TEdge* E2 = ProcessBound(locMin.RightBound, !leftBoundIsForward);
        if (E2->OutIdx == Skip) E2 = ProcessBound(E2, !leftBoundIsForward);

        if (locMin.LeftBound->OutIdx == Skip)
            locMin.LeftBound = 0;
        else if (locMin.RightBound->OutIdx == Skip)
            locMin.RightBound = 0;
        if (!m_MinimaList.push_back(locMin)) return false;
        if (!leftBoundIsForward) E = E2;
    }
    return true;
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ void ClipperBase::Reset() {
    m_SlopedEdges = 0;
    m_CurrentLM = m_MinimaList.begin();
    if (m_CurrentLM == m_MinimaList.end()) return;  // ie nothing to process
    sort(m_MinimaList.begin(), m_MinimaList.end(), LocMinSorter());

    m_Scanbeam.clear();
    // reset all edges ...
    for (MinimaList::iterator lm = m_MinimaList.begin(); lm != m_MinimaList.end(); ++lm) {
        if (lm == m_MinimaList.begin() || lm->Y != lm[-1].Y) InsertScanbeam(lm->Y);
        TEdge* e = lm->LeftBound;
        if (e) {
            e->Curr = e->Bot;
            e->Side = esLeft;
            e->OutIdx = Unassigned;
        }

        e = lm->RightBound;
        if (e) {
            e->Curr = e->Bot;
            e->Side = esRight;
            e->OutIdx = Unassigned;
        }
    }
    m_ActiveEdges = 0;
    m_CurrentLM = m_MinimaList.begin();
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ bool ClipperBase::PopLocalMinima(cInt Y, const LocalMinimum*& locMin) {
    if (external_) {
        if (external_ == external_end_ || external_->Y != Y) return false;
        locMin = external_++;
        return true;
    }
    if (m_CurrentLM == m_MinimaList.end() || (*m_CurrentLM).Y != Y) return false;
    locMin = &(*m_CurrentLM);
    ++m_CurrentLM;
    return true;
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ void ClipperBase::InsertScanbeam(const cInt Y) { m_Scanbeam.push(Y); }
//------------------------------------------------------------------------------

__device__ bool ClipperBase::PopScanbeam(cInt& Y) {
    if (m_Scanbeam.empty()) return false;
    Y = m_Scanbeam.top();
    m_Scanbeam.pop();
    while (!m_Scanbeam.empty() && Y == m_Scanbeam.top()) {
        m_Scanbeam.pop();
    }  // Pop duplicates.
    return true;
}
//------------------------------------------------------------------------------

#ifdef __CUDACC__
__device__ __noinline__ void ClipperBase::TrackOutput(TEdge* edge, int id, bool add) {
    if (id < 0) return;
    auto* out = m_PolyOuts[id];
    if (out->LiveA && out->LiveA == out->LiveB) return;
    if (add) {
        if (!out->LiveA) out->LiveA = edge;
        else if (!out->LiveB) out->LiveB = edge;
        else out->LiveA = out->LiveB = edge;  // unexpected valence: keep the scalar lookup
    } else if (out->LiveA == edge) {
        out->LiveA = out->LiveB;
        out->LiveB = nullptr;
    } else if (out->LiveB == edge) {
        out->LiveB = nullptr;
    } else {
        out->LiveA = out->LiveB = edge;
    }
}

__device__ __noinline__ void ClipperBase::LabelInsertion(TEdge* edge) {
    const auto* left = edge->PrevInAEL;
    const auto* right = edge->NextInAEL;
    const auto lo = left ? m_LiveOrder[left->LiveIndex] : std::uint64_t(0);
    const auto hi = right ? m_LiveOrder[right->LiveIndex] : UINT64_MAX;
    if (hi > lo && hi - lo > 1) m_LiveOrder[edge->LiveIndex] = lo + (hi - lo) / 2;
    else {
        // Re-space labels after repeated insertions at the same position.
        const auto stride = UINT64_MAX / (m_LiveCount + 1ull);
        std::uint64_t label = stride;
        for (auto* e = m_ActiveEdges; e; e = e->NextInAEL, label += stride)
            m_LiveOrder[e->LiveIndex] = label;
    }
}
#endif

__device__ void ClipperBase::SetOutputIndex(TEdge* edge, int index) {
#ifdef __CUDACC__
    if (edge->OutIdx != index && IsLiveEdge(edge)) {
        TrackOutput(edge, edge->OutIdx, false);
        TrackOutput(edge, index, true);
    }
#endif
    edge->OutIdx = index;
}

//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ void ClipperBase::DeleteFromAEL(TEdge* e) {
    TEdge* AelPrev = e->PrevInAEL;
    TEdge* AelNext = e->NextInAEL;
    if (!AelPrev && !AelNext && (e != m_ActiveEdges)) return;  // already deleted
#ifdef __CUDACC__
    if (m_LiveEdges) {
        TrackOutput(e, e->OutIdx, false);
        const auto i = e->LiveIndex;
        auto* last = m_LiveEdges[--m_LiveCount];
        m_LiveEdges[i] = last;
        m_LiveOrder[i] = m_LiveOrder[m_LiveCount];
        last->LiveIndex = i;
    }
#endif
    m_SlopedEdges -= unsigned(e->Dx != 0);
    if (AelPrev)
        AelPrev->NextInAEL = AelNext;
    else
        m_ActiveEdges = AelNext;
    if (AelNext) AelNext->PrevInAEL = AelPrev;
    e->NextInAEL = 0;
    e->PrevInAEL = 0;
}
//------------------------------------------------------------------------------

__device__ OutRec* ClipperBase::CreateOutRec() {
    OutRec* result = workspace_.make<OutRec>();
    if (!result) return nullptr;
    result->IsHole = false;
    result->IsOpen = false;
    result->FirstLeft = 0;
    result->Pts = 0;
    result->BottomPt = 0;
    result->PolyNd = 0;
#ifdef __CUDACC__
    result->LiveA = result->LiveB = nullptr;
#endif
    if (!m_PolyOuts.push_back(result)) return nullptr;
    result->Idx = (int)m_PolyOuts.size() - 1;
    result->Ordinal = unsigned(m_PolyOuts.size());
    return result;
}
//------------------------------------------------------------------------------

__device__ void ClipperBase::SwapPositionsInAEL(TEdge* Edge1, TEdge* Edge2) {
    // check that one or other edge hasn't already been removed from AEL ...
    if (Edge1->NextInAEL == Edge1->PrevInAEL || Edge2->NextInAEL == Edge2->PrevInAEL) return;
#ifdef __CUDACC__
    if (m_LiveEdges) swap(m_LiveOrder[Edge1->LiveIndex], m_LiveOrder[Edge2->LiveIndex]);
#endif

    if (Edge1->NextInAEL == Edge2) {
        TEdge* Next = Edge2->NextInAEL;
        if (Next) Next->PrevInAEL = Edge1;
        TEdge* Prev = Edge1->PrevInAEL;
        if (Prev) Prev->NextInAEL = Edge2;
        Edge2->PrevInAEL = Prev;
        Edge2->NextInAEL = Edge1;
        Edge1->PrevInAEL = Edge2;
        Edge1->NextInAEL = Next;
    } else if (Edge2->NextInAEL == Edge1) {
        TEdge* Next = Edge1->NextInAEL;
        if (Next) Next->PrevInAEL = Edge2;
        TEdge* Prev = Edge2->PrevInAEL;
        if (Prev) Prev->NextInAEL = Edge1;
        Edge1->PrevInAEL = Prev;
        Edge1->NextInAEL = Edge2;
        Edge2->PrevInAEL = Edge1;
        Edge2->NextInAEL = Next;
    } else {
        TEdge* Next = Edge1->NextInAEL;
        TEdge* Prev = Edge1->PrevInAEL;
        Edge1->NextInAEL = Edge2->NextInAEL;
        if (Edge1->NextInAEL) Edge1->NextInAEL->PrevInAEL = Edge1;
        Edge1->PrevInAEL = Edge2->PrevInAEL;
        if (Edge1->PrevInAEL) Edge1->PrevInAEL->NextInAEL = Edge1;
        Edge2->NextInAEL = Next;
        if (Edge2->NextInAEL) Edge2->NextInAEL->PrevInAEL = Edge2;
        Edge2->PrevInAEL = Prev;
        if (Edge2->PrevInAEL) Edge2->PrevInAEL->NextInAEL = Edge2;
    }

    if (!Edge1->PrevInAEL)
        m_ActiveEdges = Edge1;
    else if (!Edge2->PrevInAEL)
        m_ActiveEdges = Edge2;
}
//------------------------------------------------------------------------------

__device__ void ClipperBase::UpdateEdgeIntoAEL(TEdge*& e) {
    if (!e->NextInLML) { workspace_.fail(Status::invalid_sweep); return; }
#ifdef __CUDACC__
    if (m_LiveEdges) {
        TrackOutput(e, e->OutIdx, false);
        TrackOutput(e->NextInLML, e->OutIdx, true);
        const auto i = e->LiveIndex;
        m_LiveEdges[i] = e->NextInLML;
        e->NextInLML->LiveIndex = i;
    }
#endif
    m_SlopedEdges -= unsigned(e->Dx != 0);
    m_SlopedEdges += unsigned(e->NextInLML->Dx != 0);

    e->NextInLML->OutIdx = e->OutIdx;
    TEdge* AelPrev = e->PrevInAEL;
    TEdge* AelNext = e->NextInAEL;
    if (AelPrev)
        AelPrev->NextInAEL = e->NextInLML;
    else
        m_ActiveEdges = e->NextInLML;
    if (AelNext) AelNext->PrevInAEL = e->NextInLML;
    e->NextInLML->Side = e->Side;
    e->NextInLML->WindDelta = e->WindDelta;
    e->NextInLML->WindCnt = e->WindCnt;
    e->NextInLML->WindCnt2 = e->WindCnt2;
    e = e->NextInLML;
    e->Curr = e->Bot;
    e->PrevInAEL = AelPrev;
    e->NextInAEL = AelNext;
    if (!IsHorizontal(*e)) InsertScanbeam(e->Top.Y);
}
//------------------------------------------------------------------------------

__device__ bool ClipperBase::LocalMinimaPending() { return (m_CurrentLM != m_MinimaList.end()); }

//------------------------------------------------------------------------------
// TClipper methods ...
//------------------------------------------------------------------------------

__device__ Clipper::Clipper(Workspace& workspace)
    : ClipperBase(workspace), m_Joins(workspace), m_GhostJoins(workspace),
      m_IntersectList(workspace), m_MinimumAnchors(workspace),
      m_HorizontalRanges(m_HorizontalMemory), m_HorizontalQueue(m_HorizontalMemory), m_SortedEdges(nullptr) {}

__device__ __noinline__ bool Clipper::Execute(ClipType clipType, PolyTree& polytree, PolyFillType subjFillType,
                      PolyFillType clipFillType) {
    Start(clipType, subjFillType, clipFillType);
    while (!Advance(4096)) {}
    return Finish(polytree);
}
//------------------------------------------------------------------------------

__device__ void Clipper::FixHoleLinkage(OutRec& outrec) {
    // skip OutRecs that (a) contain outermost polygons or
    //(b) already have the correct owner/child linkage ...
    if (!outrec.FirstLeft || (outrec.IsHole != outrec.FirstLeft->IsHole && outrec.FirstLeft->Pts))
        return;

    OutRec* orfl = outrec.FirstLeft;
    while (orfl && ((orfl->IsHole == outrec.IsHole) || !orfl->Pts)) orfl = orfl->FirstLeft;
    outrec.FirstLeft = orfl;
}
//------------------------------------------------------------------------------

__device__ void Clipper::Start(ClipType clipType, PolyFillType subjFillType, PolyFillType clipFillType) {
    m_SubjFillType = subjFillType;
    m_ClipFillType = clipFillType;
    m_ClipType = clipType;
    Reset();
    m_SortedEdges = nullptr;
    m_Sweeping = workspace_.ok() && PopScanbeam(m_TopY);
    if (m_Sweeping) InsertLocalMinimaIntoAEL(m_TopY);
}

__device__ __noinline__ bool Clipper::Advance(unsigned scanbeams) {
    while (scanbeams-- && m_Sweeping && workspace_.ok()) {
        if (!PopScanbeam(m_TopY)) {
            if (LocalMinimaPending()) workspace_.fail(Status::invalid_sweep);
            m_Sweeping = false;
            break;
        }
        ProcessHorizontals();
        ClearGhostJoins();
        if (!workspace_.ok() || !ProcessIntersections(m_TopY)) {
            workspace_.fail(Status::invalid_sweep);
            break;
        }
        ProcessEdgesAtTopOfScanbeam(m_TopY);
        InsertLocalMinimaIntoAEL(m_TopY);
    }
    return !workspace_.ok() || !m_Sweeping;
}

__device__ void Clipper::StartShared(ClipType clipType) {
    m_SubjFillType = m_ClipFillType = pftNonZero;
    m_ClipType = clipType;
    Reset();
    m_SortedEdges = nullptr;
    m_Sweeping = false;
}

__device__ bool Clipper::next_y(cInt& y) const {
    if (external_ != external_end_ && (m_Scanbeam.empty() || external_->Y >= m_Scanbeam.top())) {
        y = external_->Y;
        return true;
    }
    if (m_Scanbeam.empty()) return false;
    y = m_Scanbeam.top();
    return true;
}

#ifndef __CUDACC__
// A strict Y band projects the full layer's ordered minima. Keep the
// original unsplit intersection list and scan all active bounds together.
void Clipper::AdvanceStream(cInt floor, bool& started) {
    cInt y;
    while (workspace_.ok() && next_y(y) && y > floor) {
        if (!started) {
            SeedShared(y);
            started = true;
        } else {
            if (!m_Scanbeam.empty() && m_Scanbeam.top() == y) PopScanbeam(y);
            ProcessHorizontals();
            ClearGhostJoins();
            if (!workspace_.ok() || !ProcessIntersections(y)) {
                workspace_.fail(Status::invalid_sweep);
                return;
            }
            ProcessEdgesAtTopOfScanbeam(y);
            InsertLocalMinimaIntoAEL(y);
        }
    }
}
#endif

__device__ void Clipper::SeedShared(cInt y) {
#ifdef __CUDACC__
    m_SharedY = y;
#endif
    cInt local;
    if (!m_Scanbeam.empty() && m_Scanbeam.top() == y) PopScanbeam(local);
    InsertLocalMinimaIntoAEL(y);
}

__device__ __noinline__ void Clipper::PrepareSharedBeam(cInt y) {
    cInt local;
    if (!m_Scanbeam.empty() && m_Scanbeam.top() == y) {
        PopScanbeam(local);
#ifdef __CUDACC__
        m_QuietFor = LLONG_MAX;
#endif
    }
    ProcessHorizontals();
    ClearGhostJoins();
}

__device__ __noinline__ void Clipper::CollectShared(cInt y) {
    PrepareSharedBeam(y);
    if (workspace_.ok()) BuildIntersectList(y);
}

__device__ __noinline__ void Clipper::FinishSharedBeam(cInt y) {
#ifdef __CUDACC__
    m_SharedY = y;
#endif
    m_IntersectList.clear();
    m_SortedEdges = nullptr;
    ProcessEdgesAtTopOfScanbeam(y);
    InsertLocalMinimaIntoAEL(y);
}

#ifdef __CUDACC__
__device__ __noinline__ bool Clipper::IgnoreForeignProjection(cInt local) {
    if (m_SortedEdges || local == LLONG_MIN || m_SharedY <= local) return false;
    if (m_QuietFor != local) {
        m_QuietFor = local;
        m_QuietInterval = true;
        for (const auto* e = m_ActiveEdges; e; e = e->NextInAEL) {
            if (e->Bot.Y == e->Top.Y || m_SharedY > e->Bot.Y || local < e->Top.Y ||
                (e->PrevInAEL && !isolated_projection_interval(*e->PrevInAEL,*e,m_SharedY,local))) {
                m_QuietInterval = false;
                break;
            }
        }
    }
    return m_QuietInterval;
}

__device__ __noinline__ bool Clipper::IgnoreForeignProjection(cInt local, unsigned lane, unsigned width, unsigned mask) {
    if (!m_LiveEdges || m_SortedEdges || local == LLONG_MIN || m_SharedY <= local) return false;
    if (m_QuietFor == local) {
        if (!lane && m_QuietInterval) ++m_QuietBeams;
        return m_QuietInterval;
    }
    bool unsafe = false;
    for (unsigned i = lane; i < m_LiveCount; i += width) {
        const auto* e = m_LiveEdges[i];
        if (e->Bot.Y == e->Top.Y || m_SharedY > e->Bot.Y || local < e->Top.Y) unsafe = true;
        if (e->PrevInAEL && !isolated_projection_interval(*e->PrevInAEL,*e,m_SharedY,local)) unsafe = true;
    }
    const bool proved = !__any_sync(mask,unsafe);
    if (!lane) {
        m_QuietFor = local;
        m_QuietInterval = proved;
        if (proved) ++m_QuietBeams;
    }
    return proved;
}

__device__ bool quiet_difference_crossing(const IntersectNode& event) {
    const auto& a = *event.Edge1;
    const auto& b = *event.Edge2;
    if (a.OutIdx >= 0 || b.OutIdx >= 0) return false;
    const auto state = [](const TEdge& edge) {
        return DifferenceBound{edge.WindCnt,edge.WindCnt2,edge.WindDelta,edge.PolyTyp == ptSubject,false};
    };
    return nonzero_difference_crossing(state(a),state(b)).vertex == DifferenceVertex::none;
}

__device__ __noinline__ bool Clipper::FinishIndependentBeam(cInt y) {
    // The unsplit sort can permute equal-Y events. An isolated job may
    // remove other groups' events only when its own order is unique or
    // its ties commute, without relying on adjacency repair.
    if (!m_IntersectList.empty()) {
        sort(m_IntersectList.begin(), m_IntersectList.end(), [] __device__ (const auto& a, const auto& b) {
            return a.Pt.Y > b.Pt.Y;
        });
        SharedOrderStart();
        for (size_t first = 0, stop = 0; first < m_IntersectList.size(); first = stop) {
            stop = first+1;
            while (stop < m_IntersectList.size() && m_IntersectList[stop].Pt.Y == m_IntersectList[first].Pt.Y) ++stop;
            if (stop-first > 1) {
                if (stop-first > 32) return false;
                for (auto j = first; j < stop; ++j) {
                    const auto& a = m_IntersectList[j];
                    if (!SharedAdjacent(a) || !quiet_difference_crossing(a)) return false;
                    for (auto i = first; i < j; ++i) {
                        const auto& b = m_IntersectList[i];
                        if (a.Edge1 == b.Edge1 || a.Edge1 == b.Edge2 || a.Edge2 == b.Edge1 || a.Edge2 == b.Edge2)
                            return false;
                    }
                }
            }
            for (auto i = first; i < stop; ++i) {
                auto& event = m_IntersectList[i];
                if (!SharedAdjacent(event)) return false;
                SharedOrderSwap(event);
                ApplyShared(event);
            }
        }
    }
    FinishSharedBeam(y);
    return workspace_.ok();
}

__device__ __noinline__ bool Clipper::FinishLocalProjectedBeam(cInt y) {
    const auto count = m_IntersectList.size();
    if (!workspace_.ok() || (count > 1 && !FixupIntersectionOrder())) return false;
    if (count) ProcessIntersectList();
    FinishSharedBeam(y);
    return workspace_.ok();
}

__device__ __noinline__ void Clipper::CollectSharedWarp(cInt y, unsigned lane, unsigned width, unsigned mask) {
    if (!lane) PrepareSharedBeam(y);
    __syncwarp(mask);
    if (!workspace_.ok()) return;
    if (!m_LiveEdges) {
        if (!lane) BuildIntersectList(y);
        return;
    }
    for (auto i = lane; i < m_LiveCount; i += width) {
        auto* e = m_LiveEdges[i];
        e->Curr.X = TopX(*e, y);
    }
    __syncwarp(mask);
    bool inverted = false;
    for (auto i = lane; i < m_LiveCount; i += width) {
        auto* e = m_LiveEdges[i];
        inverted |= projection_inversion(e->PrevInAEL,e);
    }
    if (!__any_sync(mask,inverted)) return;
    if (m_LiveCount >= 128 && CollectPairedCrossings(y,lane,width,mask)) return;
    if (m_LiveCount >= 32 && CollectFrontierCrossings(y,lane,width,mask)) return;
    if (!lane) BuildIntersectList(y,true);
}

__device__ __noinline__ bool Clipper::CollectPairedCrossings(cInt y, unsigned lane, unsigned width, unsigned mask) {
    const auto shift = (threadIdx.x & 31)-lane;
    unsigned count = 0;
    bool unresolved = false;
    for (unsigned first = 0; first < m_LiveCount; first += width) {
        const auto i = first+lane;
        auto* e = i < m_LiveCount ? m_LiveEdges[i] : nullptr;
        const bool right = e && projection_inversion(e,e->NextInAEL);
        if (e && e->PrevInAEL) {
            unresolved |= right && projection_inversion(e->PrevInAEL,e);
            unresolved |= paired_projection_x(*e->PrevInAEL) > paired_projection_x(*e);
        }
        const auto bits = (__ballot_sync(mask,right)&mask)>>shift;
        if (right) {
            const auto slot = count+__popc(bits&((1u<<lane)-1));
            if (slot < kBeamEndpoints) m_BeamEndpoints[slot] = {e,m_LiveOrder[i]};
        }
        count += __popc(bits);
    }
    if (__any_sync(mask,unresolved) || count > kBeamEndpoints) return false;
    __syncwarp(mask);
    if (!lane) {
        // Every old inversion was a disjoint adjacent pair, and their
        // simultaneous swaps sort the complete projection. The original
        // bubble list contains exactly these pass-zero events in AEL order.
        sort(m_BeamEndpoints,m_BeamEndpoints+count,[] __device__ (auto a,auto b) { return a.order < b.order; });
        for (unsigned i = 0; i < count; ++i) {
            auto* e = m_BeamEndpoints[i].edge;
            auto* next = e->NextInAEL;
            IntPoint point;
            IntersectPoint(*e,*next,point);
            if (point.Y < y) point = {TopX(*e,y),y};
            if (!m_IntersectList.push_back({e,next,point,0,i})) break;
        }
        ++m_PairedBeams;
        m_SortedEdges = nullptr;
    }
    return true;
}

__device__ __noinline__ bool Clipper::CollectFrontierCrossings(cInt y, unsigned lane, unsigned width, unsigned mask) {
    const auto shift = (threadIdx.x & 31)-lane;
    unsigned count = 0;
    bool inconsistent = false;
    for (unsigned first = 0; first < m_LiveCount; first += width) {
        const auto i = first+lane;
        auto* edge = i < m_LiveCount ? m_LiveEdges[i] : nullptr;
        auto* next = edge ? edge->NextInAEL : nullptr;
        if (edge) {
            edge->PrevInSEL = edge->PrevInAEL;
            edge->NextInSEL = next;
            inconsistent |= next && (next->PrevInAEL != edge || !IsLiveEdge(next) ||
                                     m_LiveOrder[i] >= m_LiveOrder[next->LiveIndex]);
        }
        const auto bits = (__ballot_sync(mask,projection_inversion(edge,next))&mask)>>shift;
        if (bits & (1u<<lane)) {
            const auto slot = count+__popc(bits&((1u<<lane)-1));
            if (slot < kBeamEndpoints) m_BeamEndpoints[slot].edge = edge;
        }
        count += __popc(bits);
        if (count > kBeamEndpoints) break;
    }
    __syncwarp(mask);
    if (count > kBeamEndpoints || __any_sync(mask,inconsistent)) return false;
    bool accepted = false;
    if (!lane) {
        // Discovery mutates only the temporary sorted-edge links. The
        // original active list and winding state are not touched.
        m_SortedEdges = m_ActiveEdges;
        accepted = DrainProjectionFrontier(m_BeamEndpoints,count,kBeamEndpoints,
            [&](TEdge* left,TEdge* right) { SwapPositionsInSEL(left,right); },
            [&](TEdge* left,TEdge* right) {
                if (m_IntersectList.size() == 2*kBeamEndpoints) return false;
                IntPoint point;
                IntersectPoint(*left,*right,point);
                if (point.Y < y) point = {TopX(*left,y),y};
                return m_IntersectList.push_back({left,right,point,0,0});
            });
        m_SortedEdges = nullptr;
        if (accepted) {
            RestoreBubbleOrder(m_IntersectList.begin(),m_IntersectList.end(),
                               [&](const TEdge* edge) { return m_LiveOrder[edge->LiveIndex]; });
            ++m_FrontierBeams;
        } else {
            m_IntersectList.clear();
            if (workspace_.status == Status::workspace_exhausted) workspace_.status = Status::ok;
        }
    }
    return __shfl_sync(mask,unsigned(accepted),0,width) != 0;
}

__device__ __noinline__ void Clipper::FinishSharedWarp(cInt y, unsigned lane, unsigned width, unsigned mask) {
    if (!lane) m_SharedY = y;
    const auto offset = (threadIdx.x & 31) - lane;
    unsigned count = 0;
    for (unsigned first = 0; first < m_LiveCount; first += width) {
        const auto i = first + lane;
        auto* e = i < m_LiveCount ? m_LiveEdges[i] : nullptr;
        const auto bits = (__ballot_sync(mask, e && e->Top.Y == y) & mask) >> offset;
        if (bits & (1u << lane)) {
            const auto slot = count + __popc(bits & ((1u << lane) - 1));
            if (slot < kBeamEndpoints) m_BeamEndpoints[slot] = {e, m_LiveOrder[i]};
        }
        count += __popc(bits);
        if (count > kBeamEndpoints) break;
    }
    if (count > kBeamEndpoints) {
        if (!lane) FinishSharedBeam(y);
        return;
    }
    for (auto i = lane; i < m_LiveCount; i += width) m_LiveEdges[i]->Curr.Y = y;
    __syncwarp(mask);
    if (!lane) {
        m_IntersectList.clear();
        m_SortedEdges = nullptr;
        if (count) ProcessSharedEndpoints(y, count);
        InsertLocalMinimaIntoAEL(y);
    }
}

__device__ __noinline__ void Clipper::ProcessSharedEndpoints(cInt y, unsigned count) {
    // Use AEL order, not coordinate order, including equal-X bounds.
    sort(m_BeamEndpoints, m_BeamEndpoints + count, [] __device__ (const BeamEndpoint& a, const BeamEndpoint& b) {
        return a.order < b.order;
    });
    for (unsigned i = 0; i < count && workspace_.ok(); ++i) {
        auto* e = m_BeamEndpoints[i].edge;
        if (!IsLiveEdge(e)) continue;
        if (IsTopMaxima(e, y)) DoMaxima(e);
        else if (e->NextInLML && IsHorizontal(*e->NextInLML)) PromoteHorizontal(e);
    }
    ProcessHorizontals();
    // Maxima and horizontals remove or replace edges, but keep the relative
    // order of all surviving nonhorizontal edges. Their continuations end
    // below this beam, so they are not new intermediate events here.
    for (unsigned i = 0; i < count && workspace_.ok(); ++i) {
        auto* e = m_BeamEndpoints[i].edge;
        if (IsLiveEdge(e) && e->NextInLML) PromoteIntermediate(e);
    }
}
#endif

__device__ void Clipper::OrientClosed(unsigned first, unsigned stride, unsigned long long* points) {
    for (size_t i = first; i < m_PolyOuts.size(); i += stride) {
        OutRec* r = m_PolyOuts[i];
        if (r->Pts && !r->IsOpen && r->IsHole == (Area(r->Pts, points) > 0)) ReversePolyPtLinks(r->Pts);
    }
}

__device__ void Clipper::CleanClosed(unsigned first, unsigned stride) {
    for (size_t i = first; i < m_PolyOuts.size(); i += stride) {
        OutRec* r = m_PolyOuts[i];
        if (!r->Pts) continue;
        if (r->IsOpen) FixupOutPolyline(*r);
        else FixupOutPolygon(*r);
    }
}

__device__ __noinline__ void Clipper::SealTree(PolyTree& tree) {
    ClearJoins();
    ClearGhostJoins();
    if (workspace_.ok()) BuildResult2(tree);
}

__device__ __noinline__ bool Clipper::Finish(PolyTree& polytree) {
    if (m_Sweeping) workspace_.fail(Status::invalid_sweep);
    if (workspace_.ok()) {
        OrientClosed(0, 1);
        if (!m_Joins.empty()) JoinCommonEdges();
        if (!workspace_.ok()) return false;
        CleanClosed(0, 1);
    }
    SealTree(polytree);
    return workspace_.ok();
}

#ifdef __CUDACC__
__device__ __noinline__ void Clipper::JoinClosedScope(OutRec* records, const std::uint64_t* members,
        unsigned count, Join* joins, const std::uint64_t* order, unsigned join_count) {
    m_UseFullRange = true;
    if (!m_PolyOuts.reserve(size_t(count)+join_count) || !m_Joins.reserve(join_count)) return;
    for (unsigned i = 0; i < count; ++i) m_PolyOuts.push_back(records+unsigned(members[i]));
    for (unsigned i = 0; i < join_count; ++i) m_Joins.push_back(joins+unsigned(order[i]));
    if (join_count) JoinCommonEdges();
}
#endif
//------------------------------------------------------------------------------

__device__ void Clipper::SetWindingCount(TEdge& edge) {
#if defined(__CUDACC__) || defined(GDSDIFF_CHECK_CLOSED_PREFIX)
    const auto* previous = edge.PrevInAEL;
    const bool known_prefix = m_ClipType == ctDifference && m_SubjFillType == pftNonZero && m_ClipFillType == pftNonZero &&
        (edge.WindDelta == 1 || edge.WindDelta == -1) &&
        (!previous || (previous->WindCnt && (previous->WindDelta == 1 || previous->WindDelta == -1)));
    const auto depth = previous && known_prefix ? nonzero_depth_after(
        {previous->WindCnt,previous->WindCnt2,previous->WindDelta,previous->PolyTyp == ptSubject,false}) : DifferenceDepth{};
    const auto expected_prefix = nonzero_difference_bound(depth,edge.PolyTyp == ptSubject,edge.WindDelta);
#ifdef __CUDACC__
    if (known_prefix) {
        // The adjacent closed bound carries both signed prefixes. Neither
        // the opposite-type run nor the prefix before it needs a walk.
        edge.WindCnt = expected_prefix.winding;
        edge.WindCnt2 = expected_prefix.other;
        return;
    }
#endif
#endif
    TEdge* e = edge.PrevInAEL;
    // find the edge of the same polytype that immediately preceeds 'edge' in AEL
    while (e && ((e->PolyTyp != edge.PolyTyp) || (e->WindDelta == 0))) e = e->PrevInAEL;
    if (!e) {
        if (edge.WindDelta == 0) {
            PolyFillType pft = (edge.PolyTyp == ptSubject ? m_SubjFillType : m_ClipFillType);
            edge.WindCnt = (pft == pftNegative ? -1 : 1);
        } else
            edge.WindCnt = edge.WindDelta;
        edge.WindCnt2 = 0;
        e = m_ActiveEdges;  // ie get ready to calc WindCnt2
    } else if (edge.WindDelta == 0 && m_ClipType != ctUnion) {
        edge.WindCnt = 1;
        edge.WindCnt2 = e->WindCnt2;
        e = e->NextInAEL;  // ie get ready to calc WindCnt2
    } else if (IsEvenOddFillType(edge)) {
        // EvenOdd filling ...
        if (edge.WindDelta == 0) {
            // are we inside a subj polygon ...
            bool Inside = true;
            TEdge* e2 = e->PrevInAEL;
            while (e2) {
                if (e2->PolyTyp == e->PolyTyp && e2->WindDelta != 0) Inside = !Inside;
                e2 = e2->PrevInAEL;
            }
            edge.WindCnt = (Inside ? 0 : 1);
        } else {
            edge.WindCnt = edge.WindDelta;
        }
        edge.WindCnt2 = e->WindCnt2;
        e = e->NextInAEL;  // ie get ready to calc WindCnt2
    } else {
        // nonZero, Positive or Negative filling ...
        if (e->WindCnt * e->WindDelta < 0) {
            // prev edge is 'decreasing' WindCount (WC) toward zero
            // so we're outside the previous polygon ...
            if (Abs(e->WindCnt) > 1) {
                // outside prev poly but still inside another.
                // when reversing direction of prev poly use the same WC
                if (e->WindDelta * edge.WindDelta < 0) edge.WindCnt = e->WindCnt;
                // otherwise continue to 'decrease' WC ...
                else
                    edge.WindCnt = e->WindCnt + edge.WindDelta;
            } else
                // now outside all polys of same polytype so set own WC ...
                edge.WindCnt = (edge.WindDelta == 0 ? 1 : edge.WindDelta);
        } else {
            // prev edge is 'increasing' WindCount (WC) away from zero
            // so we're inside the previous polygon ...
            if (edge.WindDelta == 0)
                edge.WindCnt = (e->WindCnt < 0 ? e->WindCnt - 1 : e->WindCnt + 1);
            // if wind direction is reversing prev then use same WC
            else if (e->WindDelta * edge.WindDelta < 0)
                edge.WindCnt = e->WindCnt;
            // otherwise add to WC ...
            else
                edge.WindCnt = e->WindCnt + edge.WindDelta;
        }
        edge.WindCnt2 = e->WindCnt2;
        e = e->NextInAEL;  // ie get ready to calc WindCnt2
    }

    // update WindCnt2 ...
    if (IsEvenOddAltFillType(edge)) {
        // EvenOdd filling ...
        while (e != &edge) {
            if (e->WindDelta != 0) edge.WindCnt2 = (edge.WindCnt2 == 0 ? 1 : 0);
            e = e->NextInAEL;
        }
    } else {
        // nonZero, Positive or Negative filling ...
        while (e != &edge) {
            edge.WindCnt2 += e->WindDelta;
            e = e->NextInAEL;
        }
    }
#ifdef GDSDIFF_CHECK_CLOSED_PREFIX
    assert(!known_prefix || (expected_prefix.winding == edge.WindCnt && expected_prefix.other == edge.WindCnt2));
#endif
}
//------------------------------------------------------------------------------

__device__ bool Clipper::IsEvenOddFillType(const TEdge& edge) const {
    if (edge.PolyTyp == ptSubject)
        return m_SubjFillType == pftEvenOdd;
    else
        return m_ClipFillType == pftEvenOdd;
}
//------------------------------------------------------------------------------

__device__ bool Clipper::IsEvenOddAltFillType(const TEdge& edge) const {
    if (edge.PolyTyp == ptSubject)
        return m_ClipFillType == pftEvenOdd;
    else
        return m_SubjFillType == pftEvenOdd;
}
//------------------------------------------------------------------------------

__device__ bool Clipper::IsContributing(const TEdge& edge) const {
    PolyFillType pft, pft2;
    if (edge.PolyTyp == ptSubject) {
        pft = m_SubjFillType;
        pft2 = m_ClipFillType;
    } else {
        pft = m_ClipFillType;
        pft2 = m_SubjFillType;
    }

    switch (pft) {
        case pftEvenOdd:
            // return false if a subj line has been flagged as inside a subj polygon
            if (edge.WindDelta == 0 && edge.WindCnt != 1) return false;
            break;
        case pftNonZero:
            if (Abs(edge.WindCnt) != 1) return false;
            break;
        case pftPositive:
            if (edge.WindCnt != 1) return false;
            break;
        default:  // pftNegative
            if (edge.WindCnt != -1) return false;
    }

    switch (m_ClipType) {
        case ctIntersection:
            switch (pft2) {
                case pftEvenOdd:
                case pftNonZero:
                    return (edge.WindCnt2 != 0);
                case pftPositive:
                    return (edge.WindCnt2 > 0);
                default:
                    return (edge.WindCnt2 < 0);
            }
            break;
        case ctUnion:
            switch (pft2) {
                case pftEvenOdd:
                case pftNonZero:
                    return (edge.WindCnt2 == 0);
                case pftPositive:
                    return (edge.WindCnt2 <= 0);
                default:
                    return (edge.WindCnt2 >= 0);
            }
            break;
        case ctDifference:
            if (edge.PolyTyp == ptSubject) switch (pft2) {
                    case pftEvenOdd:
                    case pftNonZero:
                        return (edge.WindCnt2 == 0);
                    case pftPositive:
                        return (edge.WindCnt2 <= 0);
                    default:
                        return (edge.WindCnt2 >= 0);
                }
            else
                switch (pft2) {
                    case pftEvenOdd:
                    case pftNonZero:
                        return (edge.WindCnt2 != 0);
                    case pftPositive:
                        return (edge.WindCnt2 > 0);
                    default:
                        return (edge.WindCnt2 < 0);
                }
            break;
        case ctXor:
            if (edge.WindDelta == 0)  // XOr always contributing unless open
                switch (pft2) {
                    case pftEvenOdd:
                    case pftNonZero:
                        return (edge.WindCnt2 == 0);
                    case pftPositive:
                        return (edge.WindCnt2 <= 0);
                    default:
                        return (edge.WindCnt2 >= 0);
                }
            else
                return true;
            break;
        default:
            return true;
    }
}
//------------------------------------------------------------------------------

__device__ OutPt* Clipper::AddLocalMinPoly(TEdge* e1, TEdge* e2, const IntPoint& Pt) {
    OutPt* result;
    TEdge *e, *prevE;
    if (IsHorizontal(*e2) || (e1->Dx > e2->Dx)) {
        result = AddOutPt(e1, Pt);
        SetOutputIndex(e2, e1->OutIdx);
        e1->Side = esLeft;
        e2->Side = esRight;
        e = e1;
        if (e->PrevInAEL == e2)
            prevE = e2->PrevInAEL;
        else
            prevE = e->PrevInAEL;
    } else {
        result = AddOutPt(e2, Pt);
        SetOutputIndex(e1, e2->OutIdx);
        e1->Side = esRight;
        e2->Side = esLeft;
        e = e2;
        if (e->PrevInAEL == e1)
            prevE = e1->PrevInAEL;
        else
            prevE = e->PrevInAEL;
    }

    if (prevE && prevE->OutIdx >= 0 && prevE->Top.Y < Pt.Y && e->Top.Y < Pt.Y) {
        cInt xPrev = TopX(*prevE, Pt.Y);
        cInt xE = TopX(*e, Pt.Y);
        if (xPrev == xE && (e->WindDelta != 0) && (prevE->WindDelta != 0) &&
            SlopesEqual(IntPoint(xPrev, Pt.Y), prevE->Top, IntPoint(xE, Pt.Y), e->Top,
                        m_UseFullRange)) {
            OutPt* outPt = AddOutPt(prevE, Pt);
            AddJoin(result, outPt, e->Top);
        }
    }
    return result;
}
//------------------------------------------------------------------------------

__device__ void Clipper::AddLocalMaxPoly(TEdge* e1, TEdge* e2, const IntPoint& Pt) {
    AddOutPt(e1, Pt);
    if (e2->WindDelta == 0) AddOutPt(e2, Pt);
    if (!workspace_.ok()) return;
    if (e1->OutIdx == e2->OutIdx) {
        SetOutputIndex(e1, Unassigned);
        SetOutputIndex(e2, Unassigned);
    } else if (e1->OutIdx < e2->OutIdx)
        AppendPolygon(e1, e2);
    else
        AppendPolygon(e2, e1);
}
//------------------------------------------------------------------------------

__device__ void Clipper::AddEdgeToSEL(TEdge* edge) {
    // SEL pointers in PEdge are reused to build a list of horizontal edges.
    // However, we don't need to worry about order with horizontal edge processing.
    if (!m_SortedEdges) {
        m_SortedEdges = edge;
        edge->PrevInSEL = 0;
        edge->NextInSEL = 0;
    } else {
        edge->NextInSEL = m_SortedEdges;
        edge->PrevInSEL = 0;
        m_SortedEdges->PrevInSEL = edge;
        m_SortedEdges = edge;
    }
}
//------------------------------------------------------------------------------

__device__ bool Clipper::PopEdgeFromSEL(TEdge*& edge) {
    if (!m_SortedEdges) return false;
    edge = m_SortedEdges;
    DeleteFromSEL(m_SortedEdges);
    return true;
}
//------------------------------------------------------------------------------

__device__ void Clipper::CopyAELToSEL() {
    TEdge* e = m_ActiveEdges;
    m_SortedEdges = e;
    while (e) {
        e->PrevInSEL = e->PrevInAEL;
        e->NextInSEL = e->NextInAEL;
        e = e->NextInAEL;
    }
}
//------------------------------------------------------------------------------

__device__ void Clipper::AddJoin(OutPt* op1, OutPt* op2, const IntPoint OffPt) {
    if (!op1 || !op2) { workspace_.fail(Status::invalid_sweep); return; }
    Join* j = workspace_.make<Join>();
    if (!j) return;
    j->OutPt1 = op1;
    j->OutPt2 = op2;
    j->OffPt = OffPt;
    m_Joins.push_back(j);
}
//------------------------------------------------------------------------------

__device__ void Clipper::ClearJoins() {
    m_Joins.clear();
}
//------------------------------------------------------------------------------

__device__ void Clipper::ClearGhostJoins() {
    m_GhostJoins.clear();
}
//------------------------------------------------------------------------------

__device__ void Clipper::AddGhostJoin(OutPt* op, const IntPoint OffPt) {
    if (!op) { workspace_.fail(Status::invalid_sweep); return; }
    m_GhostJoins.push_back({op, nullptr, OffPt});
}
//------------------------------------------------------------------------------

__device__ __noinline__ void Clipper::BuildMinimumAnchors() {
    constexpr unsigned limit = 1024;
    constexpr size_t bytes = (limit + 1) * sizeof(TEdge*);
    m_MinimumAnchors.clear();
    if (!m_ActiveEdges || (m_MinimumAnchors.capacity() < limit && workspace_.spare() < 4 * bytes)) return;
    const TEdge* previous = nullptr;
    unsigned i = 0;
    for (auto* p = m_ActiveEdges; p; p = p->NextInAEL, ++i) {
        if (previous && previous->Curr.X > p->Curr.X) {
            m_MinimumAnchors.clear();
            return;
        }
        previous = p;
        if ((i & 31) == 0 && m_MinimumAnchors.size() < limit) {
            if ((i == 32 && !m_MinimumAnchors.reserve(limit)) || !m_MinimumAnchors.push_back(p)) {
                // This index only shortens the AEL search. A page too
                // large to lend is not an error in the underlying sweep.
                if (workspace_.status == Status::workspace_exhausted) workspace_.status = Status::ok;
                m_MinimumAnchors.clear();
                return;
            }
        }
    }
}

__device__ TEdge* Clipper::MinimumAnchor(cInt x) const {
    size_t first = 0, end = m_MinimumAnchors.size();
    // The original sweep still decides every equal-X insertion. No old
    // bound moves while minima are inserted at one beam.
    while (first < end) {
        const size_t mid = first + (end - first) / 2;
        if (m_MinimumAnchors[mid]->Curr.X < x) first = mid + 1;
        else end = mid;
    }
    return first ? m_MinimumAnchors[first - 1] : nullptr;
}

__device__ __noinline__ void Clipper::InsertLocalMinimaIntoAEL(const cInt botY) {
    bool build_ghost_index = false, ghost_index = false;
    if (external_) {
        m_MinimumAnchors.clear();
        if (external_end_ - external_ >= 4 && external_[3].Y == botY) {
            BuildMinimumAnchors();
            build_ghost_index = m_HorizontalMemory.capacity && m_GhostJoins.size() >= HorizontalRanges::threshold &&
                m_GhostJoins.size() <= HorizontalRanges::limit;
        }
    }
    const LocalMinimum* lm;
    while (workspace_.ok() && PopLocalMinima(botY, lm)) {
        TEdge* lb = lm->LeftBound;
        TEdge* rb = lm->RightBound;

        OutPt* Op1 = 0;
        if (!lb) {
            // nb: don't insert LB into either AEL or SEL
            InsertEdgeIntoAEL(rb, external_ ? MinimumAnchor(rb->Curr.X) : nullptr);
            SetWindingCount(*rb);
            if (IsContributing(*rb)) Op1 = AddOutPt(rb, rb->Bot);
        } else if (!rb) {
            InsertEdgeIntoAEL(lb, external_ ? MinimumAnchor(lb->Curr.X) : nullptr);
            SetWindingCount(*lb);
            if (IsContributing(*lb)) Op1 = AddOutPt(lb, lb->Bot);
            InsertScanbeam(lb->Top.Y);
        } else {
            InsertEdgeIntoAEL(lb, external_ ? MinimumAnchor(lb->Curr.X) : nullptr);
            InsertEdgeIntoAEL(rb, lb);
            SetWindingCount(*lb);
            rb->WindCnt = lb->WindCnt;
            rb->WindCnt2 = lb->WindCnt2;
            if (IsContributing(*lb)) Op1 = AddLocalMinPoly(lb, rb, lb->Bot);
            InsertScanbeam(lb->Top.Y);
        }

        if (rb) {
            if (IsHorizontal(*rb)) {
                AddEdgeToSEL(rb);
                if (rb->NextInLML) InsertScanbeam(rb->NextInLML->Top.Y);
            } else
                InsertScanbeam(rb->Top.Y);
        }

        if (!lb || !rb) continue;

        // if any output polygons share an edge, they'll need joining later ...
        if (Op1 && IsHorizontal(*rb) && m_GhostJoins.size() > 0 && (rb->WindDelta != 0)) {
            if (build_ghost_index) {
                build_ghost_index = false;
                ghost_index = m_HorizontalRanges.reset(unsigned(m_GhostJoins.size()));
                if (ghost_index) {
                    for (const auto& join : m_GhostJoins) m_HorizontalRanges.add(join.OutPt1->Pt.X, join.OffPt.X);
                    m_HorizontalRanges.finish();
                }
            }
            AddGhostMatches(*rb, Op1, ghost_index);
        }

        if (lb->OutIdx >= 0 && lb->PrevInAEL && lb->PrevInAEL->Curr.X == lb->Bot.X &&
            lb->PrevInAEL->OutIdx >= 0 &&
            SlopesEqual(lb->PrevInAEL->Bot, lb->PrevInAEL->Top, lb->Curr, lb->Top,
                        m_UseFullRange) &&
            (lb->WindDelta != 0) && (lb->PrevInAEL->WindDelta != 0)) {
            OutPt* Op2 = AddOutPt(lb->PrevInAEL, lb->Bot);
            AddJoin(Op1, Op2, lb->Top);
        }

        if (lb->NextInAEL != rb) {
            if (rb->OutIdx >= 0 && rb->PrevInAEL->OutIdx >= 0 &&
                SlopesEqual(rb->PrevInAEL->Curr, rb->PrevInAEL->Top, rb->Curr, rb->Top,
                            m_UseFullRange) &&
                (rb->WindDelta != 0) && (rb->PrevInAEL->WindDelta != 0)) {
                OutPt* Op2 = AddOutPt(rb->PrevInAEL, rb->Bot);
                AddJoin(Op1, Op2, rb->Top);
            }

            TEdge* e = lb->NextInAEL;
            if (e) {
                while (e != rb) {
                    // nb: For calculating winding counts etc, IntersectEdges() assumes
                    // that param1 will be to the Right of param2 ABOVE the intersection ...
                    IntersectEdges(rb, e, lb->Curr);  // order important here
                    e = e->NextInAEL;
                }
            }
        }
    }
}
//------------------------------------------------------------------------------

__device__ void Clipper::DeleteFromSEL(TEdge* e) {
    TEdge* SelPrev = e->PrevInSEL;
    TEdge* SelNext = e->NextInSEL;
    if (!SelPrev && !SelNext && (e != m_SortedEdges)) return;  // already deleted
    if (SelPrev)
        SelPrev->NextInSEL = SelNext;
    else
        m_SortedEdges = SelNext;
    if (SelNext) SelNext->PrevInSEL = SelPrev;
    e->NextInSEL = 0;
    e->PrevInSEL = 0;
}
//------------------------------------------------------------------------------

__device__ void Clipper::SwapOutputs(TEdge* first, TEdge* second) {
    const auto a = first->OutIdx, b = second->OutIdx;
    if (a == b) return;
#ifdef __CUDACC__
    if (m_LiveEdges) {
        const bool left = IsLiveEdge(first), right = IsLiveEdge(second);
        if (left) TrackOutput(first, a, false);
        if (right) TrackOutput(second, b, false);
        if (left) TrackOutput(first, b, true);
        if (right) TrackOutput(second, a, true);
    }
#endif
    first->OutIdx = b;
    second->OutIdx = a;
}

__device__ __noinline__ void Clipper::IntersectEdges(TEdge* e1, TEdge* e2, IntPoint& Pt) {
    if (!workspace_.ok()) return;
    bool e1Contributing = (e1->OutIdx >= 0);
    bool e2Contributing = (e2->OutIdx >= 0);
#ifdef __CUDACC__
    if (m_ClipType == ctDifference && m_SubjFillType == pftNonZero && m_ClipFillType == pftNonZero &&
        e1->WindDelta && e2->WindDelta) {
        const auto crossing = nonzero_difference_crossing(
            {e1->WindCnt,e1->WindCnt2,e1->WindDelta,e1->PolyTyp == ptSubject,e1Contributing},
            {e2->WindCnt,e2->WindCnt2,e2->WindDelta,e2->PolyTyp == ptSubject,e2Contributing});
        e1->WindCnt = crossing.left.winding;
        e2->WindCnt = crossing.right.winding;
        e1->WindCnt2 = crossing.left.other;
        e2->WindCnt2 = crossing.right.other;
        switch (crossing.vertex) {
            case DifferenceVertex::open: AddLocalMinPoly(e1,e2,Pt); return;
            case DifferenceVertex::close: AddLocalMaxPoly(e1,e2,Pt); return;
            case DifferenceVertex::transfer_left: AddOutPt(e1,Pt); break;
            case DifferenceVertex::transfer_right: AddOutPt(e2,Pt); break;
            case DifferenceVertex::transfer_both: AddOutPt(e1,Pt); AddOutPt(e2,Pt); break;
            case DifferenceVertex::none:
                if (!e1Contributing && !e2Contributing && e1->PolyTyp == e2->PolyTyp &&
                    (!e1->WindCnt || !e2->WindCnt) && Abs(e1->WindCnt) <= 1 && Abs(e2->WindCnt) <= 1)
                    SwapSides(*e1,*e2);
                return;
        }
        SwapSides(*e1,*e2);
        SwapOutputs(e1,e2);
        return;
    }
#endif

    // update winding counts...
    // assumes that e1 will be to the Right of e2 ABOVE the intersection
    if (e1->PolyTyp == e2->PolyTyp) {
        if (IsEvenOddFillType(*e1)) {
            int oldE1WindCnt = e1->WindCnt;
            e1->WindCnt = e2->WindCnt;
            e2->WindCnt = oldE1WindCnt;
        } else {
            if (e1->WindCnt + e2->WindDelta == 0)
                e1->WindCnt = -e1->WindCnt;
            else
                e1->WindCnt += e2->WindDelta;
            if (e2->WindCnt - e1->WindDelta == 0)
                e2->WindCnt = -e2->WindCnt;
            else
                e2->WindCnt -= e1->WindDelta;
        }
    } else {
        if (!IsEvenOddFillType(*e2))
            e1->WindCnt2 += e2->WindDelta;
        else
            e1->WindCnt2 = (e1->WindCnt2 == 0) ? 1 : 0;
        if (!IsEvenOddFillType(*e1))
            e2->WindCnt2 -= e1->WindDelta;
        else
            e2->WindCnt2 = (e2->WindCnt2 == 0) ? 1 : 0;
    }

    PolyFillType e1FillType, e2FillType, e1FillType2, e2FillType2;
    if (e1->PolyTyp == ptSubject) {
        e1FillType = m_SubjFillType;
        e1FillType2 = m_ClipFillType;
    } else {
        e1FillType = m_ClipFillType;
        e1FillType2 = m_SubjFillType;
    }
    if (e2->PolyTyp == ptSubject) {
        e2FillType = m_SubjFillType;
        e2FillType2 = m_ClipFillType;
    } else {
        e2FillType = m_ClipFillType;
        e2FillType2 = m_SubjFillType;
    }

    cInt e1Wc, e2Wc;
    switch (e1FillType) {
        case pftPositive:
            e1Wc = e1->WindCnt;
            break;
        case pftNegative:
            e1Wc = -e1->WindCnt;
            break;
        default:
            e1Wc = Abs(e1->WindCnt);
    }
    switch (e2FillType) {
        case pftPositive:
            e2Wc = e2->WindCnt;
            break;
        case pftNegative:
            e2Wc = -e2->WindCnt;
            break;
        default:
            e2Wc = Abs(e2->WindCnt);
    }

    if (e1Contributing && e2Contributing) {
        if ((e1Wc != 0 && e1Wc != 1) || (e2Wc != 0 && e2Wc != 1) ||
            (e1->PolyTyp != e2->PolyTyp && m_ClipType != ctXor)) {
            AddLocalMaxPoly(e1, e2, Pt);
        } else {
            AddOutPt(e1, Pt);
            AddOutPt(e2, Pt);
            SwapSides(*e1, *e2);
            SwapOutputs(e1, e2);
        }
    } else if (e1Contributing) {
        if (e2Wc == 0 || e2Wc == 1) {
            AddOutPt(e1, Pt);
            SwapSides(*e1, *e2);
            SwapOutputs(e1, e2);
        }
    } else if (e2Contributing) {
        if (e1Wc == 0 || e1Wc == 1) {
            AddOutPt(e2, Pt);
            SwapSides(*e1, *e2);
            SwapOutputs(e1, e2);
        }
    } else if ((e1Wc == 0 || e1Wc == 1) && (e2Wc == 0 || e2Wc == 1)) {
        // neither edge is currently contributing ...

        cInt e1Wc2, e2Wc2;
        switch (e1FillType2) {
            case pftPositive:
                e1Wc2 = e1->WindCnt2;
                break;
            case pftNegative:
                e1Wc2 = -e1->WindCnt2;
                break;
            default:
                e1Wc2 = Abs(e1->WindCnt2);
        }
        switch (e2FillType2) {
            case pftPositive:
                e2Wc2 = e2->WindCnt2;
                break;
            case pftNegative:
                e2Wc2 = -e2->WindCnt2;
                break;
            default:
                e2Wc2 = Abs(e2->WindCnt2);
        }

        if (e1->PolyTyp != e2->PolyTyp) {
            AddLocalMinPoly(e1, e2, Pt);
        } else if (e1Wc == 1 && e2Wc == 1)
            switch (m_ClipType) {
                case ctIntersection:
                    if (e1Wc2 > 0 && e2Wc2 > 0) AddLocalMinPoly(e1, e2, Pt);
                    break;
                case ctUnion:
                    if (e1Wc2 <= 0 && e2Wc2 <= 0) AddLocalMinPoly(e1, e2, Pt);
                    break;
                case ctDifference:
                    if (((e1->PolyTyp == ptClip) && (e1Wc2 > 0) && (e2Wc2 > 0)) ||
                        ((e1->PolyTyp == ptSubject) && (e1Wc2 <= 0) && (e2Wc2 <= 0)))
                        AddLocalMinPoly(e1, e2, Pt);
                    break;
                case ctXor:
                    AddLocalMinPoly(e1, e2, Pt);
            }
        else
            SwapSides(*e1, *e2);
    }
}
//------------------------------------------------------------------------------

__device__ void Clipper::SetHoleState(TEdge* e, OutRec* outrec) {
    TEdge* e2 = e->PrevInAEL;
    TEdge* eTmp = 0;
    while (e2) {
        if (e2->OutIdx >= 0 && e2->WindDelta != 0) {
#ifdef __CUDACC__
            if (m_LiveEdges && !eTmp) {
                const auto* rec = m_PolyOuts[e2->OutIdx];
                if ((rec->LiveA == e2 || rec->LiveB == e2) && rec->LiveA != rec->LiveB) {
                    auto* mate = rec->LiveA == e2 ? rec->LiveB : rec->LiveA;
                    if (!mate || (mate->OutIdx == e2->OutIdx && IsLiveEdge(mate))) {
                        if (mate && mate->WindDelta && m_LiveOrder[mate->LiveIndex] < m_LiveOrder[e2->LiveIndex]) {
                            // The scalar scan ignores every different id
                            // until it finds this pair, then starts again.
                            e2 = mate->PrevInAEL;
                            continue;
                        }
                        eTmp = e2;
                        break;
                    }
                }
            }
#endif
            if (!eTmp)
                eTmp = e2;
            else if (eTmp->OutIdx == e2->OutIdx)
                eTmp = 0;
        }
        e2 = e2->PrevInAEL;
    }
    if (!eTmp) {
        outrec->FirstLeft = 0;
        outrec->IsHole = false;
    } else {
        outrec->FirstLeft = m_PolyOuts[eTmp->OutIdx];
        outrec->IsHole = !outrec->FirstLeft->IsHole;
    }
}
//------------------------------------------------------------------------------

__device__ OutRec* GetLowermostRec(OutRec* outRec1, OutRec* outRec2) {
    // work out which polygon fragment has the correct hole state ...
    if (!outRec1->BottomPt) outRec1->BottomPt = GetBottomPt(outRec1->Pts);
    if (!outRec2->BottomPt) outRec2->BottomPt = GetBottomPt(outRec2->Pts);
    OutPt* OutPt1 = outRec1->BottomPt;
    OutPt* OutPt2 = outRec2->BottomPt;
    if (OutPt1->Pt.Y > OutPt2->Pt.Y)
        return outRec1;
    else if (OutPt1->Pt.Y < OutPt2->Pt.Y)
        return outRec2;
    else if (OutPt1->Pt.X < OutPt2->Pt.X)
        return outRec1;
    else if (OutPt1->Pt.X > OutPt2->Pt.X)
        return outRec2;
    else if (OutPt1->Next == OutPt1)
        return outRec2;
    else if (OutPt2->Next == OutPt2)
        return outRec1;
    else if (FirstIsBottomPt(OutPt1, OutPt2))
        return outRec1;
    else
        return outRec2;
}
//------------------------------------------------------------------------------

__device__ bool OutRec1RightOfOutRec2(OutRec* outRec1, OutRec* outRec2) {
    do {
        outRec1 = outRec1->FirstLeft;
        if (outRec1 == outRec2) return true;
    } while (outRec1);
    return false;
}
//------------------------------------------------------------------------------

__device__ OutRec* Clipper::GetOutRec(int Idx) {
    OutRec* outrec = m_PolyOuts[Idx];
    while (outrec != m_PolyOuts[outrec->Idx]) outrec = m_PolyOuts[outrec->Idx];
    return outrec;
}
//------------------------------------------------------------------------------

__device__ void Clipper::AppendPolygon(TEdge* e1, TEdge* e2) {
    // get the start and ends of both output polygons ...
    OutRec* outRec1 = m_PolyOuts[e1->OutIdx];
    OutRec* outRec2 = m_PolyOuts[e2->OutIdx];

    OutRec* holeStateRec;
    if (OutRec1RightOfOutRec2(outRec1, outRec2))
        holeStateRec = outRec2;
    else if (OutRec1RightOfOutRec2(outRec2, outRec1))
        holeStateRec = outRec1;
    else
        holeStateRec = GetLowermostRec(outRec1, outRec2);

    // get the start and ends of both output polygons and
    // join e2 poly onto e1 poly and delete pointers to e2 ...

    OutPt* p1_lft = outRec1->Pts;
    OutPt* p1_rt = p1_lft->Prev;
    OutPt* p2_lft = outRec2->Pts;
    OutPt* p2_rt = p2_lft->Prev;

    // join e2 poly onto e1 poly and delete pointers to e2 ...
    if (e1->Side == esLeft) {
        if (e2->Side == esLeft) {
            // z y x a b c
            ReversePolyPtLinks(p2_lft);
            p2_lft->Next = p1_lft;
            p1_lft->Prev = p2_lft;
            p1_rt->Next = p2_rt;
            p2_rt->Prev = p1_rt;
            outRec1->Pts = p2_rt;
        } else {
            // x y z a b c
            p2_rt->Next = p1_lft;
            p1_lft->Prev = p2_rt;
            p2_lft->Prev = p1_rt;
            p1_rt->Next = p2_lft;
            outRec1->Pts = p2_lft;
        }
    } else {
        if (e2->Side == esRight) {
            // a b c z y x
            ReversePolyPtLinks(p2_lft);
            p1_rt->Next = p2_rt;
            p2_rt->Prev = p1_rt;
            p2_lft->Next = p1_lft;
            p1_lft->Prev = p2_lft;
        } else {
            // a b c x y z
            p1_rt->Next = p2_lft;
            p2_lft->Prev = p1_rt;
            p1_lft->Prev = p2_rt;
            p2_rt->Next = p1_lft;
        }
    }

    outRec1->BottomPt = 0;
    if (holeStateRec == outRec2) {
        if (outRec2->FirstLeft != outRec1) outRec1->FirstLeft = outRec2->FirstLeft;
        outRec1->IsHole = outRec2->IsHole;
    }
    outRec2->Pts = 0;
    outRec2->BottomPt = 0;
    outRec2->FirstLeft = outRec1;

    int OKIdx = e1->OutIdx;
    int ObsoleteIdx = e2->OutIdx;

    SetOutputIndex(e1, Unassigned);  // only called by AddLocalMaxPoly
    SetOutputIndex(e2, Unassigned);

    TEdge* e = m_ActiveEdges;
#ifdef __CUDACC__
    if (m_LiveEdges && (!outRec2->LiveA || outRec2->LiveA != outRec2->LiveB)) {
        auto* first = outRec2->LiveA;
        auto* second = outRec2->LiveB;
        if ((!first || (first->OutIdx == ObsoleteIdx && IsLiveEdge(first))) &&
            (!second || (second->OutIdx == ObsoleteIdx && IsLiveEdge(second)))) {
            if (first && second && m_LiveOrder[second->LiveIndex] < m_LiveOrder[first->LiveIndex]) first = second;
            e = first;
        }
    }
#endif
    while (e) {
        if (e->OutIdx == ObsoleteIdx) {
            SetOutputIndex(e, OKIdx);
            e->Side = e1->Side;
            break;
        }
        e = e->NextInAEL;
    }

    outRec2->Idx = outRec1->Idx;
}
//------------------------------------------------------------------------------

__device__ OutPt* Clipper::AddOutPt(TEdge* e, const IntPoint& pt) {
    if (e->OutIdx < 0) {
        OutRec* outRec = CreateOutRec();
        if (!outRec) return nullptr;
        outRec->IsOpen = (e->WindDelta == 0);
        OutPt* newOp = workspace_.make<OutPt>();
        if (!newOp) return nullptr;
        outRec->Pts = newOp;
        newOp->Idx = outRec->Idx;
        newOp->Pt = pt;
        newOp->Next = newOp;
        newOp->Prev = newOp;
        if (!outRec->IsOpen) SetHoleState(e, outRec);
        SetOutputIndex(e, outRec->Idx);
        return newOp;
    } else {
        OutRec* outRec = m_PolyOuts[e->OutIdx];
        // OutRec.Pts is the 'Left-most' point & OutRec.Pts.Prev is the 'Right-most'
        OutPt* op = outRec->Pts;

        bool ToFront = (e->Side == esLeft);
        if (ToFront && (pt == op->Pt))
            return op;
        else if (!ToFront && (pt == op->Prev->Pt))
            return op->Prev;

        OutPt* newOp = workspace_.make<OutPt>();
        if (!newOp) return nullptr;
        newOp->Idx = outRec->Idx;
        newOp->Pt = pt;
        newOp->Next = op;
        newOp->Prev = op->Prev;
        newOp->Prev->Next = newOp;
        op->Prev = newOp;
        if (ToFront) outRec->Pts = newOp;
        return newOp;
    }
}
//------------------------------------------------------------------------------

__device__ OutPt* Clipper::GetLastOutPt(TEdge* e) {
    OutRec* outRec = m_PolyOuts[e->OutIdx];
    if (e->Side == esLeft)
        return outRec->Pts;
    else
        return outRec->Pts->Prev;
}
//------------------------------------------------------------------------------

__device__ __noinline__ void Clipper::ProcessHorizontals() {
    if (m_HorizontalMemory.capacity && m_SortedEdges) {
        unsigned n = 0;
        for (auto* e = m_SortedEdges; e && n <= HorizontalRanges::limit; e = e->NextInSEL) ++n;
        if (m_HorizontalRanges.reset(n)) {
            const auto slots = m_HorizontalRanges.capacity();
            const bool enough = slots <= m_HorizontalQueue.capacity() ||
                m_HorizontalMemory.spare() >= slots * sizeof(TEdge*);
            if (enough && m_HorizontalQueue.reserve(slots)) {
                for (auto* e = m_SortedEdges; e; e = e->NextInSEL) {
                    m_HorizontalQueue.push_back(e);
                    m_HorizontalRanges.add(e->Bot.X, e->Top.X);
                }
                m_HorizontalRanges.finish();
            } else if (m_HorizontalMemory.status == Status::workspace_exhausted) m_HorizontalMemory.status = Status::ok;
        }
    }
    m_HorizontalCursor = 0;
    TEdge* horzEdge;
    // ProcessHorizontal can change output refs, but only this loop consumes
    // the queue. The remaining edges' endpoints and list order do not move.
    while (workspace_.ok() && PopEdgeFromSEL(horzEdge)) {
        ++m_HorizontalCursor;
        ProcessHorizontal(horzEdge);
    }
    m_HorizontalQueue.clear();
}

__device__ __noinline__ void Clipper::AddHorizontalMatches(const TEdge& edge, OutPt* point) {
    if (!m_HorizontalQueue.empty()) {
        for (const auto i : m_HorizontalRanges.find(edge.Bot.X, edge.Top.X, m_HorizontalCursor)) {
            auto* other = m_HorizontalQueue[i];
            if (other->OutIdx >= 0) AddJoin(GetLastOutPt(other), point, other->Top);
        }
    } else {
        for (auto* other = m_SortedEdges; other; other = other->NextInSEL) {
            if (other->OutIdx >= 0 && HorzSegmentsOverlap(edge.Bot.X, edge.Top.X, other->Bot.X, other->Top.X))
                AddJoin(GetLastOutPt(other), point, other->Top);
        }
    }
}

__device__ __noinline__ void Clipper::AddGhostMatches(const TEdge& edge, OutPt* point, bool indexed) {
    if (indexed) {
        for (const auto i : m_HorizontalRanges.find(edge.Bot.X, edge.Top.X, 0)) {
            const auto& join = m_GhostJoins[i];
            AddJoin(join.OutPt1, point, join.OffPt);
        }
    } else {
        for (const auto& join : m_GhostJoins) {
            if (HorzSegmentsOverlap(join.OutPt1->Pt.X, join.OffPt.X, edge.Bot.X, edge.Top.X))
                AddJoin(join.OutPt1, point, join.OffPt);
        }
    }
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ inline bool IsMaxima(TEdge* e, const cInt Y) { return e && e->Top.Y == Y && !e->NextInLML; }
//------------------------------------------------------------------------------

__device__ inline bool IsIntermediate(TEdge* e, const cInt Y) { return e->Top.Y == Y && e->NextInLML; }
//------------------------------------------------------------------------------

__device__ TEdge* GetMaximaPair(TEdge* e) {
    if ((e->Next->Top == e->Top) && !e->Next->NextInLML)
        return e->Next;
    else if ((e->Prev->Top == e->Top) && !e->Prev->NextInLML)
        return e->Prev;
    else
        return 0;
}
//------------------------------------------------------------------------------

__device__ TEdge* GetMaximaPairEx(TEdge* e) {
    // as GetMaximaPair() but returns 0 if MaxPair isn't in AEL (unless it's horizontal)
    TEdge* result = GetMaximaPair(e);
    if (result && (result->OutIdx == Skip ||
                   (result->NextInAEL == result->PrevInAEL && !IsHorizontal(*result))))
        return 0;
    return result;
}
//------------------------------------------------------------------------------

__device__ void Clipper::SwapPositionsInSEL(TEdge* Edge1, TEdge* Edge2) {
    if (!(Edge1->NextInSEL) && !(Edge1->PrevInSEL)) return;
    if (!(Edge2->NextInSEL) && !(Edge2->PrevInSEL)) return;

    if (Edge1->NextInSEL == Edge2) {
        TEdge* Next = Edge2->NextInSEL;
        if (Next) Next->PrevInSEL = Edge1;
        TEdge* Prev = Edge1->PrevInSEL;
        if (Prev) Prev->NextInSEL = Edge2;
        Edge2->PrevInSEL = Prev;
        Edge2->NextInSEL = Edge1;
        Edge1->PrevInSEL = Edge2;
        Edge1->NextInSEL = Next;
    } else if (Edge2->NextInSEL == Edge1) {
        TEdge* Next = Edge1->NextInSEL;
        if (Next) Next->PrevInSEL = Edge2;
        TEdge* Prev = Edge2->PrevInSEL;
        if (Prev) Prev->NextInSEL = Edge1;
        Edge1->PrevInSEL = Prev;
        Edge1->NextInSEL = Edge2;
        Edge2->PrevInSEL = Edge1;
        Edge2->NextInSEL = Next;
    } else {
        TEdge* Next = Edge1->NextInSEL;
        TEdge* Prev = Edge1->PrevInSEL;
        Edge1->NextInSEL = Edge2->NextInSEL;
        if (Edge1->NextInSEL) Edge1->NextInSEL->PrevInSEL = Edge1;
        Edge1->PrevInSEL = Edge2->PrevInSEL;
        if (Edge1->PrevInSEL) Edge1->PrevInSEL->NextInSEL = Edge1;
        Edge2->NextInSEL = Next;
        if (Edge2->NextInSEL) Edge2->NextInSEL->PrevInSEL = Edge2;
        Edge2->PrevInSEL = Prev;
        if (Edge2->PrevInSEL) Edge2->PrevInSEL->NextInSEL = Edge2;
    }

    if (!Edge1->PrevInSEL)
        m_SortedEdges = Edge1;
    else if (!Edge2->PrevInSEL)
        m_SortedEdges = Edge2;
}
//------------------------------------------------------------------------------

__device__ TEdge* GetNextInAEL(TEdge* e, Direction dir) {
    return dir == dLeftToRight ? e->NextInAEL : e->PrevInAEL;
}
//------------------------------------------------------------------------------

__device__ void GetHorzDirection(TEdge& HorzEdge, Direction& Dir, cInt& Left, cInt& Right) {
    if (HorzEdge.Bot.X < HorzEdge.Top.X) {
        Left = HorzEdge.Bot.X;
        Right = HorzEdge.Top.X;
        Dir = dLeftToRight;
    } else {
        Left = HorzEdge.Top.X;
        Right = HorzEdge.Bot.X;
        Dir = dRightToLeft;
    }
}
//------------------------------------------------------------------------

/*******************************************************************************
 * Notes: Horizontal edges (HEs) at scanline intersections (ie at the Top or    *
 * Bottom of a scanbeam) are processed as if layered. The order in which HEs    *
 * are processed doesn't matter. HEs intersect with other HE Bot.Xs only [#]    *
 * (or they could intersect with Top.Xs only, ie EITHER Bot.Xs OR Top.Xs),      *
 * and with other non-horizontal edges [*]. Once these intersections are        *
 * processed, intermediate HEs then 'promote' the Edge above (NextInLML) into   *
 * the AEL. These 'promoted' edges may in turn intersect [%] with other HEs.    *
 *******************************************************************************/

__device__ void Clipper::ProcessHorizontal(TEdge* horzEdge) {
    if (!workspace_.ok()) return;
    Direction dir;
    cInt horzLeft, horzRight;
    bool IsOpen = (horzEdge->WindDelta == 0);

    GetHorzDirection(*horzEdge, dir, horzLeft, horzRight);

    TEdge *eLastHorz = horzEdge, *eMaxPair = 0;
    while (eLastHorz->NextInLML && IsHorizontal(*eLastHorz->NextInLML))
        eLastHorz = eLastHorz->NextInLML;
    if (!eLastHorz->NextInLML) eMaxPair = GetMaximaPair(eLastHorz);

    OutPt* op1 = 0;

    for (;;)  // loop through consec. horizontal edges
    {
        bool IsLastHorz = (horzEdge == eLastHorz);
        TEdge* e = GetNextInAEL(horzEdge, dir);
        while (e) {
            if ((dir == dLeftToRight && e->Curr.X > horzRight) ||
                (dir == dRightToLeft && e->Curr.X < horzLeft))
                break;

            // Also break if we've got to the end of an intermediate horizontal edge ...
            // nb: Smaller Dx's are to the right of larger Dx's ABOVE the horizontal.
            if (e->Curr.X == horzEdge->Top.X && horzEdge->NextInLML &&
                e->Dx < horzEdge->NextInLML->Dx)
                break;

            if (horzEdge->OutIdx >= 0 && !IsOpen)  // note: may be done multiple times
            {
                op1 = AddOutPt(horzEdge, e->Curr);
                AddHorizontalMatches(*horzEdge, op1);
                AddGhostJoin(op1, horzEdge->Bot);
            }

            // OK, so far we're still in range of the horizontal Edge  but make sure
            // we're at the last of consec. horizontals when matching with eMaxPair
            if (e == eMaxPair && IsLastHorz) {
                if (horzEdge->OutIdx >= 0) AddLocalMaxPoly(horzEdge, eMaxPair, horzEdge->Top);
                DeleteFromAEL(horzEdge);
                DeleteFromAEL(eMaxPair);
                return;
            }

            if (dir == dLeftToRight) {
                IntPoint Pt = IntPoint(e->Curr.X, horzEdge->Curr.Y);
                IntersectEdges(horzEdge, e, Pt);
            } else {
                IntPoint Pt = IntPoint(e->Curr.X, horzEdge->Curr.Y);
                IntersectEdges(e, horzEdge, Pt);
            }
            TEdge* eNext = GetNextInAEL(e, dir);
            SwapPositionsInAEL(horzEdge, e);
            e = eNext;
        }  // end while(e)

        // Break out of loop if HorzEdge.NextInLML is not also horizontal ...
        if (!horzEdge->NextInLML || !IsHorizontal(*horzEdge->NextInLML)) break;

        UpdateEdgeIntoAEL(horzEdge);
        if (!workspace_.ok()) return;
        if (horzEdge->OutIdx >= 0) AddOutPt(horzEdge, horzEdge->Bot);
        GetHorzDirection(*horzEdge, dir, horzLeft, horzRight);

    }  // end for (;;)

    if (horzEdge->OutIdx >= 0 && !op1) {
        op1 = GetLastOutPt(horzEdge);
        AddHorizontalMatches(*horzEdge, op1);
        AddGhostJoin(op1, horzEdge->Top);
    }

    if (horzEdge->NextInLML) {
        if (horzEdge->OutIdx >= 0) {
            op1 = AddOutPt(horzEdge, horzEdge->Top);
            UpdateEdgeIntoAEL(horzEdge);
            if (!workspace_.ok() || horzEdge->WindDelta == 0) return;
            // nb: HorzEdge is no longer horizontal here
            TEdge* ePrev = horzEdge->PrevInAEL;
            TEdge* eNext = horzEdge->NextInAEL;
            if (ePrev && ePrev->Curr.X == horzEdge->Bot.X && ePrev->Curr.Y == horzEdge->Bot.Y &&
                ePrev->WindDelta != 0 &&
                (ePrev->OutIdx >= 0 && ePrev->Curr.Y > ePrev->Top.Y &&
                 SlopesEqual(*horzEdge, *ePrev, m_UseFullRange))) {
                OutPt* op2 = AddOutPt(ePrev, horzEdge->Bot);
                AddJoin(op1, op2, horzEdge->Top);
            } else if (eNext && eNext->Curr.X == horzEdge->Bot.X &&
                       eNext->Curr.Y == horzEdge->Bot.Y && eNext->WindDelta != 0 &&
                       eNext->OutIdx >= 0 && eNext->Curr.Y > eNext->Top.Y &&
                       SlopesEqual(*horzEdge, *eNext, m_UseFullRange)) {
                OutPt* op2 = AddOutPt(eNext, horzEdge->Bot);
                AddJoin(op1, op2, horzEdge->Top);
            }
        } else
            UpdateEdgeIntoAEL(horzEdge);
    } else {
        if (horzEdge->OutIdx >= 0) AddOutPt(horzEdge, horzEdge->Top);
        DeleteFromAEL(horzEdge);
    }
}
//------------------------------------------------------------------------------

__device__ bool Clipper::ProcessIntersections(const cInt topY) {
    if (!m_ActiveEdges) return true;
    BuildIntersectList(topY);
    if (!workspace_.ok()) return false;
    const auto count = m_IntersectList.size();
    if (count > 1 && !FixupIntersectionOrder()) {
        workspace_.fail(Status::invalid_sweep);
        return false;
    }
    if (count) ProcessIntersectList();
    m_SortedEdges = nullptr;
    return workspace_.ok();
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ __noinline__ void Clipper::BuildIntersectList(const cInt topY, bool projected) {
    if (!m_ActiveEdges) return;

    // prepare for sorting ...
    TEdge* e = m_ActiveEdges;
    m_SortedEdges = e;
    if (projected) CopyAELToSEL();
    else {
        bool inversion = false;
        while (e) {
            e->PrevInSEL = e->PrevInAEL;
            e->NextInSEL = e->NextInAEL;
            e->Curr.X = TopX(*e, topY);
            if (e->PrevInAEL && e->PrevInAEL->Curr.X > e->Curr.X) inversion = true;
            e = e->NextInAEL;
        }
        // The first bubble pass can do no work on an already ordered beam.
        if (!inversion) { m_SortedEdges = nullptr; return; }
    }

    // bubblesort ...
    bool isModified;
    unsigned pass = 0;
    do {
        isModified = false;
        e = m_SortedEdges;
        while (e->NextInSEL) {
            TEdge* eNext = e->NextInSEL;
            IntPoint Pt;
            if (e->Curr.X > eNext->Curr.X) {
                IntersectPoint(*e, *eNext, Pt);
                if (Pt.Y < topY) Pt = IntPoint(TopX(*e, topY), topY);
                if (!m_IntersectList.push_back({e, eNext, Pt, pass, unsigned(m_IntersectList.size())})) return;

                SwapPositionsInSEL(e, eNext);
                isModified = true;
            } else
                e = eNext;
        }
        if (e->PrevInSEL)
            e->PrevInSEL->NextInSEL = 0;
        else
            break;
        ++pass;
    } while (isModified);
    m_SortedEdges = 0;  // important
}
//------------------------------------------------------------------------------

__device__ void Clipper::ProcessIntersectList() {
    for (size_t i = 0; i < m_IntersectList.size(); ++i) {
        IntersectNode* iNode = &m_IntersectList[i];
        {
            IntersectEdges(iNode->Edge1, iNode->Edge2, iNode->Pt);
            SwapPositionsInAEL(iNode->Edge1, iNode->Edge2);
        }

    }
    m_IntersectList.clear();
}
//------------------------------------------------------------------------------

__device__ bool IntersectListSort(const IntersectNode& node1, const IntersectNode& node2) {
    return node2.Pt.Y < node1.Pt.Y;
}
//------------------------------------------------------------------------------

__device__ inline bool EdgesAdjacent(const IntersectNode& inode) {
    return (inode.Edge1->NextInSEL == inode.Edge2) || (inode.Edge1->PrevInSEL == inode.Edge2);
}
//------------------------------------------------------------------------------

__device__ bool Clipper::FixupIntersectionOrder() {
    // pre-condition: intersections are sorted Bottom-most first.
    // Now it's crucial that intersections are made only between adjacent edges,
    // so to ensure this the order of intersections may need adjusting ...
    CopyAELToSEL();
    sort(m_IntersectList.begin(), m_IntersectList.end(),
         [] __device__ (const IntersectNode& a, const IntersectNode& b) { return IntersectListSort(a, b); });
    size_t cnt = m_IntersectList.size();
    for (size_t i = 0; i < cnt; ++i) {
        if (!EdgesAdjacent(m_IntersectList[i])) {
            size_t j = i + 1;
            while (j < cnt && !EdgesAdjacent(m_IntersectList[j])) j++;
            if (j == cnt) return false;
            swap(m_IntersectList[i], m_IntersectList[j]);
        }
        SwapPositionsInSEL(m_IntersectList[i].Edge1, m_IntersectList[i].Edge2);
    }
    return true;
}
//------------------------------------------------------------------------------

__device__ __noinline__ void Clipper::DoMaxima(TEdge* e) {
    TEdge* eMaxPair = GetMaximaPairEx(e);
    if (!eMaxPair) {
        if (e->OutIdx >= 0) AddOutPt(e, e->Top);
        DeleteFromAEL(e);
        return;
    }

    TEdge* eNext = e->NextInAEL;
    while (eNext && eNext != eMaxPair) {
        IntersectEdges(e, eNext, e->Top);
        SwapPositionsInAEL(e, eNext);
        eNext = e->NextInAEL;
    }

    if (e->OutIdx == Unassigned && eMaxPair->OutIdx == Unassigned) {
        DeleteFromAEL(e);
        DeleteFromAEL(eMaxPair);
    } else if (e->OutIdx >= 0 && eMaxPair->OutIdx >= 0) {
        if (e->OutIdx >= 0) AddLocalMaxPoly(e, eMaxPair, e->Top);
        DeleteFromAEL(e);
        DeleteFromAEL(eMaxPair);
    }
    else
        workspace_.fail(Status::invalid_sweep);
}
//------------------------------------------------------------------------------

__device__ bool Clipper::IsTopMaxima(TEdge* edge, cInt y) {
    if (!IsMaxima(edge, y)) return false;
    auto* pair = GetMaximaPairEx(edge);
    return !pair || !IsHorizontal(*pair);
}

__device__ void Clipper::PromoteHorizontal(TEdge*& edge) {
    UpdateEdgeIntoAEL(edge);
    if (edge->OutIdx >= 0) AddOutPt(edge, edge->Bot);
    AddEdgeToSEL(edge);
}

__device__ __noinline__ void Clipper::PromoteIntermediate(TEdge*& e) {
    OutPt* op = e->OutIdx >= 0 ? AddOutPt(e, e->Top) : nullptr;
    UpdateEdgeIntoAEL(e);

    // If output polygons share an edge, they'll need joining later.
    TEdge* ePrev = e->PrevInAEL;
    TEdge* eNext = e->NextInAEL;
    if (ePrev && ePrev->Curr.X == e->Bot.X && ePrev->Curr.Y == e->Bot.Y && op &&
        ePrev->OutIdx >= 0 && ePrev->Curr.Y > ePrev->Top.Y &&
        SlopesEqual(e->Curr, e->Top, ePrev->Curr, ePrev->Top, m_UseFullRange) &&
        (e->WindDelta != 0) && (ePrev->WindDelta != 0)) {
        OutPt* op2 = AddOutPt(ePrev, e->Bot);
        AddJoin(op, op2, e->Top);
    } else if (eNext && eNext->Curr.X == e->Bot.X && eNext->Curr.Y == e->Bot.Y && op &&
               eNext->OutIdx >= 0 && eNext->Curr.Y > eNext->Top.Y &&
               SlopesEqual(e->Curr, e->Top, eNext->Curr, eNext->Top, m_UseFullRange) &&
               (e->WindDelta != 0) && (eNext->WindDelta != 0)) {
        OutPt* op2 = AddOutPt(eNext, e->Bot);
        AddJoin(op, op2, e->Top);
    }
}

__device__ void Clipper::ProcessEdgesAtTopOfScanbeam(const cInt topY) {
    TEdge* e = m_ActiveEdges;
    while (e && workspace_.ok()) {
        // 1. process maxima, treating them as if they're 'bent' horizontal edges,
        //    but exclude maxima with horizontal edges. nb: e can't be a horizontal.
        if (IsTopMaxima(e, topY)) {
            TEdge* ePrev = e->PrevInAEL;
            DoMaxima(e);
            if (!ePrev)
                e = m_ActiveEdges;
            else
                e = ePrev->NextInAEL;
        } else {
            // 2. promote horizontal edges, otherwise advance Curr.Y. The
            // intersection pass already evaluated Curr.X at this beam.
            if (IsIntermediate(e, topY) && IsHorizontal(*e->NextInLML)) PromoteHorizontal(e);
            else e->Curr.Y = topY;

            e = e->NextInAEL;
        }
    }

    // 3. Process horizontals at the Top of the scanbeam ...
    ProcessHorizontals();

    // 4. Promote intermediate vertices ...
    e = m_ActiveEdges;
    while (e && workspace_.ok()) {
        if (IsIntermediate(e, topY)) PromoteIntermediate(e);
        e = e->NextInAEL;
    }
}
//------------------------------------------------------------------------------

__device__ void Clipper::FixupOutPolyline(OutRec& outrec) {
    OutPt* pp = outrec.Pts;
    OutPt* lastPP = pp->Prev;
    while (pp != lastPP) {
        pp = pp->Next;
        if (pp->Pt == pp->Prev->Pt) {
            if (pp == lastPP) lastPP = pp->Prev;
            OutPt* tmpPP = pp->Prev;
            tmpPP->Next = pp->Next;
            pp->Next->Prev = tmpPP;

            pp = tmpPP;
        }
    }

    if (pp == pp->Prev) {
        outrec.Pts = 0;
        return;
    }
}
//------------------------------------------------------------------------------

__device__ void Clipper::FixupOutPolygon(OutRec& outrec) {
    // FixupOutPolygon() - removes duplicate points and simplifies consecutive
    // parallel edges by removing the middle vertex.
    OutPt* lastOK = 0;
    outrec.BottomPt = 0;
    OutPt* pp = outrec.Pts;
    constexpr bool preserveCol = false;

    for (;;) {
        if (pp->Prev == pp || pp->Prev == pp->Next) {
            outrec.Pts = 0;
            return;
        }

        // test for duplicate points and collinear edges ...
        if ((pp->Pt == pp->Next->Pt) || (pp->Pt == pp->Prev->Pt) ||
            (SlopesEqual(pp->Prev->Pt, pp->Pt, pp->Next->Pt, m_UseFullRange) &&
             (!preserveCol || !Pt2IsBetweenPt1AndPt3(pp->Prev->Pt, pp->Pt, pp->Next->Pt)))) {
            lastOK = 0;
            pp->Prev->Next = pp->Next;
            pp->Next->Prev = pp->Prev;
            pp = pp->Prev;
        } else if (pp == lastOK)
            break;
        else {
            if (!lastOK) lastOK = pp;
            pp = pp->Next;
        }
    }
    outrec.Pts = pp;
}
//------------------------------------------------------------------------------

__device__ int PointCount(OutPt* Pts) {
    if (!Pts) return 0;
    int result = 0;
    OutPt* p = Pts;
    do {
        result++;
        p = p->Next;
    } while (p != Pts);
    return result;
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ void Clipper::BuildResult2(PolyTree& polytree) {
    // add each output polygon/contour to polytree ...
    for (PolyOutList::size_type i = 0; i < m_PolyOuts.size(); i++) {
        OutRec* outRec = m_PolyOuts[i];
        int cnt = PointCount(outRec->Pts);
        if ((outRec->IsOpen && cnt < 2) || (!outRec->IsOpen && cnt < 3)) continue;
        FixHoleLinkage(*outRec);
        PolyNode* pn = workspace_.make<PolyNode>(workspace_);
        if (!pn) return;
        outRec->PolyNd = pn;
        pn->Parent = 0;
        pn->Index = 0;
        if (!pn->Contour.reserve(cnt)) return;
        OutPt* op = outRec->Pts->Prev;
        for (int j = 0; j < cnt; j++) {
            pn->Contour.push_back(op->Pt);
            op = op->Prev;
        }
    }

    // fixup PolyNode links etc ...
    for (PolyOutList::size_type i = 0; i < m_PolyOuts.size(); i++) {
        OutRec* outRec = m_PolyOuts[i];
        if (!outRec->PolyNd) continue;
        if (outRec->IsOpen) {
            outRec->PolyNd->m_IsOpen = true;
            polytree.AddChild(*outRec->PolyNd);
        } else if (outRec->FirstLeft && outRec->FirstLeft->PolyNd)
            outRec->FirstLeft->PolyNd->AddChild(*outRec->PolyNd);
        else
            polytree.AddChild(*outRec->PolyNd);
    }
}
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ inline bool E2InsertsBeforeE1(TEdge& e1, TEdge& e2) {
    if (e2.Curr.X == e1.Curr.X) {
        if (e2.Top.Y > e1.Top.Y)
            return e2.Top.X < TopX(e1, e2.Top.Y);
        else
            return e1.Top.X > TopX(e2, e1.Top.Y);
    } else
        return e2.Curr.X < e1.Curr.X;
}
//------------------------------------------------------------------------------

__device__ bool GetOverlap(const cInt a1, const cInt a2, const cInt b1, const cInt b2, cInt& Left,
                cInt& Right) {
    if (a1 < a2) {
        if (b1 < b2) {
            Left = max(a1, b1);
            Right = min(a2, b2);
        } else {
            Left = max(a1, b2);
            Right = min(a2, b1);
        }
    } else {
        if (b1 < b2) {
            Left = max(a2, b1);
            Right = min(a1, b2);
        } else {
            Left = max(a2, b2);
            Right = min(a1, b1);
        }
    }
    return Left < Right;
}
//------------------------------------------------------------------------------

__device__ inline void UpdateOutPtIdxs(OutRec& outrec) {
    OutPt* op = outrec.Pts;
    do {
        op->Idx = outrec.Idx;
        op = op->Prev;
    } while (op != outrec.Pts);
}
//------------------------------------------------------------------------------

__device__ void Clipper::InsertEdgeIntoAEL(TEdge* edge, TEdge* startEdge) {
#ifdef __CUDACC__
    if (m_LiveEdges) {
        if (m_LiveCount == m_LiveCapacity) m_LiveEdges = nullptr;
        else {
            edge->LiveIndex = m_LiveCount;
            m_LiveEdges[m_LiveCount++] = edge;
        }
    }
#endif
    m_SlopedEdges += unsigned(edge->Dx != 0);
    if (!m_ActiveEdges) {
        edge->PrevInAEL = 0;
        edge->NextInAEL = 0;
        m_ActiveEdges = edge;
    } else if (!startEdge && E2InsertsBeforeE1(*m_ActiveEdges, *edge)) {
        edge->PrevInAEL = 0;
        edge->NextInAEL = m_ActiveEdges;
        m_ActiveEdges->PrevInAEL = edge;
        m_ActiveEdges = edge;
    } else {
        if (!startEdge) startEdge = m_ActiveEdges;
        while (startEdge->NextInAEL && !E2InsertsBeforeE1(*startEdge->NextInAEL, *edge))
            startEdge = startEdge->NextInAEL;
        edge->NextInAEL = startEdge->NextInAEL;
        if (startEdge->NextInAEL) startEdge->NextInAEL->PrevInAEL = edge;
        edge->PrevInAEL = startEdge;
        startEdge->NextInAEL = edge;
    }
#ifdef __CUDACC__
    if (m_LiveEdges) {
        LabelInsertion(edge);
        TrackOutput(edge, edge->OutIdx, true);
    }
#endif
}
//----------------------------------------------------------------------

__device__ OutPt* DupOutPt(Workspace& workspace, OutPt* outPt, bool InsertAfter, ContourIndex* index) {
    OutPt* result = workspace.make<OutPt>();
    if (!result) return nullptr;
    result->Pt = outPt->Pt;
    result->Idx = outPt->Idx;
    if (index) index->insert_after(InsertAfter ? outPt : outPt->Prev,result);
    if (InsertAfter) {
        result->Next = outPt->Next;
        result->Prev = outPt;
        outPt->Next->Prev = result;
        outPt->Next = result;
    } else {
        result->Prev = outPt->Prev;
        result->Next = outPt;
        outPt->Prev->Next = result;
        outPt->Prev = result;
    }
    return result;
}
//------------------------------------------------------------------------------

__device__ bool JoinHorz(Workspace& workspace, OutPt* op1, OutPt* op1b, OutPt* op2, OutPt* op2b, const IntPoint Pt,
              bool DiscardLeft, ContourIndex* index) {
    Direction Dir1 = (op1->Pt.X > op1b->Pt.X ? dRightToLeft : dLeftToRight);
    Direction Dir2 = (op2->Pt.X > op2b->Pt.X ? dRightToLeft : dLeftToRight);
    if (Dir1 == Dir2) return false;

    // When DiscardLeft, we want Op1b to be on the Left of Op1, otherwise we
    // want Op1b to be on the Right. (And likewise with Op2 and Op2b.)
    // So, to facilitate this while inserting Op1b and Op2b ...
    // when DiscardLeft, make sure we're AT or RIGHT of Pt before adding Op1b,
    // otherwise make sure we're AT or LEFT of Pt. (Likewise with Op2b.)
    if (Dir1 == dLeftToRight) {
        while (op1->Next->Pt.X <= Pt.X && op1->Next->Pt.X >= op1->Pt.X && op1->Next->Pt.Y == Pt.Y)
            op1 = op1->Next;
        if (DiscardLeft && (op1->Pt.X != Pt.X)) op1 = op1->Next;
        op1b = DupOutPt(workspace, op1, !DiscardLeft, index);
        if (!op1b) return false;
        if (op1b->Pt != Pt) {
            op1 = op1b;
            op1->Pt = Pt;
            if (index) index->point_changed(op1);
            op1b = DupOutPt(workspace, op1, !DiscardLeft, index);
            if (!op1b) return false;
        }
    } else {
        while (op1->Next->Pt.X >= Pt.X && op1->Next->Pt.X <= op1->Pt.X && op1->Next->Pt.Y == Pt.Y)
            op1 = op1->Next;
        if (!DiscardLeft && (op1->Pt.X != Pt.X)) op1 = op1->Next;
        op1b = DupOutPt(workspace, op1, DiscardLeft, index);
        if (!op1b) return false;
        if (op1b->Pt != Pt) {
            op1 = op1b;
            op1->Pt = Pt;
            if (index) index->point_changed(op1);
            op1b = DupOutPt(workspace, op1, DiscardLeft, index);
            if (!op1b) return false;
        }
    }

    if (Dir2 == dLeftToRight) {
        while (op2->Next->Pt.X <= Pt.X && op2->Next->Pt.X >= op2->Pt.X && op2->Next->Pt.Y == Pt.Y)
            op2 = op2->Next;
        if (DiscardLeft && (op2->Pt.X != Pt.X)) op2 = op2->Next;
        op2b = DupOutPt(workspace, op2, !DiscardLeft, index);
        if (!op2b) return false;
        if (op2b->Pt != Pt) {
            op2 = op2b;
            op2->Pt = Pt;
            if (index) index->point_changed(op2);
            op2b = DupOutPt(workspace, op2, !DiscardLeft, index);
            if (!op2b) return false;
        };
    } else {
        while (op2->Next->Pt.X >= Pt.X && op2->Next->Pt.X <= op2->Pt.X && op2->Next->Pt.Y == Pt.Y)
            op2 = op2->Next;
        if (!DiscardLeft && (op2->Pt.X != Pt.X)) op2 = op2->Next;
        op2b = DupOutPt(workspace, op2, DiscardLeft, index);
        if (!op2b) return false;
        if (op2b->Pt != Pt) {
            op2 = op2b;
            op2->Pt = Pt;
            if (index) index->point_changed(op2);
            op2b = DupOutPt(workspace, op2, DiscardLeft, index);
            if (!op2b) return false;
        };
    };

    if ((Dir1 == dLeftToRight) == DiscardLeft) {
        if (index) index->swap_next(op2,op1,op1b,op2b);
        op1->Prev = op2;
        op2->Next = op1;
        op1b->Next = op2b;
        op2b->Prev = op1b;
    } else {
        if (index) index->swap_next(op1,op2,op2b,op1b);
        op1->Next = op2;
        op2->Prev = op1;
        op1b->Prev = op2b;
        op2b->Next = op1b;
    }
    return true;
}
//------------------------------------------------------------------------------

__device__ bool Clipper::JoinPoints(Join* j, OutRec* outRec1, OutRec* outRec2, OutRec*& inherited) {
    OutPt *op1 = j->OutPt1, *op1b;
    OutPt *op2 = j->OutPt2, *op2b;
    auto* index = m_ContourIndex.active() ? &m_ContourIndex : nullptr;
    const auto capture_hole_state = [&] {
        if (outRec1 == outRec2) return;
        // Only a real merge needs the original rings' ancestry or low
        // point. Capture it before rewiring either contour.
        if (OutRec1RightOfOutRec2(outRec1,outRec2)) inherited = outRec2;
        else if (OutRec1RightOfOutRec2(outRec2,outRec1)) inherited = outRec1;
        else inherited = GetLowermostRec(outRec1,outRec2);
    };

    // There are 3 kinds of joins for output polygons ...
    // 1. Horizontal joins where Join.OutPt1 & Join.OutPt2 are vertices anywhere
    // along (horizontal) collinear edges (& Join.OffPt is on the same horizontal).
    // 2. Non-horizontal joins where Join.OutPt1 & Join.OutPt2 are at the same
    // location at the Bottom of the overlapping segment (& Join.OffPt is above).
    // 3. StrictSimple joins where edges touch but are not collinear and where
    // Join.OutPt1, Join.OutPt2 & Join.OffPt all share the same point.
    bool isHorizontal = (j->OutPt1->Pt.Y == j->OffPt.Y);

    if (isHorizontal && (j->OffPt == j->OutPt1->Pt) && (j->OffPt == j->OutPt2->Pt)) {
        // Strictly Simple join ...
        if (outRec1 != outRec2) return false;
        op1b = j->OutPt1->Next;
        while (op1b != op1 && (op1b->Pt == j->OffPt)) op1b = op1b->Next;
        bool reverse1 = (op1b->Pt.Y > j->OffPt.Y);
        op2b = j->OutPt2->Next;
        while (op2b != op2 && (op2b->Pt == j->OffPt)) op2b = op2b->Next;
        bool reverse2 = (op2b->Pt.Y > j->OffPt.Y);
        if (reverse1 == reverse2) return false;
        if (reverse1) {
            op1b = DupOutPt(workspace_, op1, false, index);
            if (!op1b) return false;
            op2b = DupOutPt(workspace_, op2, true, index);
            if (!op2b) return false;
            if (index) index->swap_next(op2,op1,op1b,op2b);
            op1->Prev = op2;
            op2->Next = op1;
            op1b->Next = op2b;
            op2b->Prev = op1b;
            j->OutPt1 = op1;
            j->OutPt2 = op1b;
            return true;
        } else {
            op1b = DupOutPt(workspace_, op1, true, index);
            if (!op1b) return false;
            op2b = DupOutPt(workspace_, op2, false, index);
            if (!op2b) return false;
            if (index) index->swap_next(op1,op2,op2b,op1b);
            op1->Next = op2;
            op2->Prev = op1;
            op1b->Prev = op2b;
            op2b->Next = op1b;
            j->OutPt1 = op1;
            j->OutPt2 = op1b;
            return true;
        }
    } else if (isHorizontal) {
        // treat horizontal joins differently to non-horizontal joins since with
        // them we're not yet sure where the overlapping is. OutPt1.Pt & OutPt2.Pt
        // may be anywhere along the horizontal edge.
        op1b = op1;
        while (op1->Prev->Pt.Y == op1->Pt.Y && op1->Prev != op1b && op1->Prev != op2)
            op1 = op1->Prev;
        while (op1b->Next->Pt.Y == op1b->Pt.Y && op1b->Next != op1 && op1b->Next != op2)
            op1b = op1b->Next;
        if (op1b->Next == op1 || op1b->Next == op2) return false;  // a flat 'polygon'

        op2b = op2;
        while (op2->Prev->Pt.Y == op2->Pt.Y && op2->Prev != op2b && op2->Prev != op1b)
            op2 = op2->Prev;
        while (op2b->Next->Pt.Y == op2b->Pt.Y && op2b->Next != op2 && op2b->Next != op1)
            op2b = op2b->Next;
        if (op2b->Next == op2 || op2b->Next == op1) return false;  // a flat 'polygon'

        cInt Left, Right;
        // Op1 --> Op1b & Op2 --> Op2b are the extremites of the horizontal edges
        if (!GetOverlap(op1->Pt.X, op1b->Pt.X, op2->Pt.X, op2b->Pt.X, Left, Right)) return false;

        // DiscardLeftSide: when overlapping edges are joined, a spike will created
        // which needs to be cleaned up. However, we don't want Op1 or Op2 caught up
        // on the discard Side as either may still be needed for other joins ...
        IntPoint Pt;
        bool DiscardLeftSide;
        if (op1->Pt.X >= Left && op1->Pt.X <= Right) {
            Pt = op1->Pt;
            DiscardLeftSide = (op1->Pt.X > op1b->Pt.X);
        } else if (op2->Pt.X >= Left && op2->Pt.X <= Right) {
            Pt = op2->Pt;
            DiscardLeftSide = (op2->Pt.X > op2b->Pt.X);
        } else if (op1b->Pt.X >= Left && op1b->Pt.X <= Right) {
            Pt = op1b->Pt;
            DiscardLeftSide = op1b->Pt.X > op1->Pt.X;
        } else {
            Pt = op2b->Pt;
            DiscardLeftSide = (op2b->Pt.X > op2->Pt.X);
        }
        j->OutPt1 = op1;
        j->OutPt2 = op2;
        if ((op1->Pt.X > op1b->Pt.X) != (op2->Pt.X > op2b->Pt.X)) capture_hole_state();
        return JoinHorz(workspace_, op1, op1b, op2, op2b, Pt, DiscardLeftSide, index);
    } else {
        // nb: For non-horizontal joins ...
        //     1. Jr.OutPt1.Pt.Y == Jr.OutPt2.Pt.Y
        //     2. Jr.OutPt1.Pt > Jr.OffPt.Y

        // make sure the polygons are correctly oriented ...
        op1b = op1->Next;
        while ((op1b->Pt == op1->Pt) && (op1b != op1)) op1b = op1b->Next;
        bool Reverse1 =
            ((op1b->Pt.Y > op1->Pt.Y) || !SlopesEqual(op1->Pt, op1b->Pt, j->OffPt, m_UseFullRange));
        if (Reverse1) {
            op1b = op1->Prev;
            while ((op1b->Pt == op1->Pt) && (op1b != op1)) op1b = op1b->Prev;
            if ((op1b->Pt.Y > op1->Pt.Y) ||
                !SlopesEqual(op1->Pt, op1b->Pt, j->OffPt, m_UseFullRange))
                return false;
        };
        op2b = op2->Next;
        while ((op2b->Pt == op2->Pt) && (op2b != op2)) op2b = op2b->Next;
        bool Reverse2 =
            ((op2b->Pt.Y > op2->Pt.Y) || !SlopesEqual(op2->Pt, op2b->Pt, j->OffPt, m_UseFullRange));
        if (Reverse2) {
            op2b = op2->Prev;
            while ((op2b->Pt == op2->Pt) && (op2b != op2)) op2b = op2b->Prev;
            if ((op2b->Pt.Y > op2->Pt.Y) ||
                !SlopesEqual(op2->Pt, op2b->Pt, j->OffPt, m_UseFullRange))
                return false;
        }

        if ((op1b == op1) || (op2b == op2) || (op1b == op2b) ||
            ((outRec1 == outRec2) && (Reverse1 == Reverse2)))
            return false;

        capture_hole_state();
        if (Reverse1) {
            op1b = DupOutPt(workspace_, op1, false, index);
            if (!op1b) return false;
            op2b = DupOutPt(workspace_, op2, true, index);
            if (!op2b) return false;
            if (index) index->swap_next(op2,op1,op1b,op2b);
            op1->Prev = op2;
            op2->Next = op1;
            op1b->Next = op2b;
            op2b->Prev = op1b;
            j->OutPt1 = op1;
            j->OutPt2 = op1b;
            return true;
        } else {
            op1b = DupOutPt(workspace_, op1, true, index);
            if (!op1b) return false;
            op2b = DupOutPt(workspace_, op2, false, index);
            if (!op2b) return false;
            if (index) index->swap_next(op1,op2,op2b,op1b);
            op1->Next = op2;
            op2->Prev = op1;
            op1b->Prev = op2b;
            op2b->Next = op1b;
            j->OutPt1 = op1;
            j->OutPt2 = op1b;
            return true;
        }
    }
}
//----------------------------------------------------------------------

__device__ static OutRec* ParseFirstLeft(OutRec* FirstLeft) {
    while (FirstLeft && !FirstLeft->Pts) FirstLeft = FirstLeft->FirstLeft;
    return FirstLeft;
}
//------------------------------------------------------------------------------

__device__ ContourBounds contour_bounds(const OutRec& record, bool assign_owner = false) {
    auto* start = record.Pts;
    const auto a = start->Pt;
    ContourBounds b{a.X, a.Y, a.X, a.Y};
    if (assign_owner) start->Idx = record.Idx;
    for (auto* p = start->Next; p != start; p = p->Next) {
        b.x0 = min(b.x0, p->Pt.X); b.y0 = min(b.y0, p->Pt.Y);
        b.x1 = max(b.x1, p->Pt.X); b.y1 = max(b.y1, p->Pt.Y);
        if (assign_owner) p->Idx = record.Idx;
    }
    return b;
}

__device__ void Clipper::ReindexParent(OutRec& rec) {
    auto& row = m_RepairNodes[rec.Ordinal];
    // Dead records can still be the intermediate links in ParseFirstLeft.
    const unsigned parent = rec.FirstLeft ? rec.FirstLeft->Ordinal : 0;
    if (parent == row.parent) return;
    if (row.parent) {
        if (row.previous_child) m_RepairNodes[row.previous_child].next_child = row.next_child;
        else m_RepairNodes[row.parent].children = row.next_child;
        if (row.next_child) m_RepairNodes[row.next_child].previous_child = row.previous_child;
    }
    row.parent = parent;
    row.previous_child = row.next_child = 0;
    if (parent) {
        row.next_child = m_RepairNodes[parent].children;
        if (row.next_child) m_RepairNodes[row.next_child].previous_child = rec.Ordinal;
        m_RepairNodes[parent].children = rec.Ordinal;
    }
}

__device__ void Clipper::ReindexContour(OutRec& rec) {
    auto& row = m_RepairNodes[rec.Ordinal];
    unsigned bucket = UINT_MAX;
    if (rec.Pts) {
        const auto p = rec.Pts->Pt;
        bucket = m_RepairY(p.Y) * kRepairGrid + m_RepairX(p.X);
    }
    if (bucket != row.bucket) {
        if (row.bucket != UINT_MAX) {
            if (row.prev) m_RepairNodes[row.prev].next = row.next;
            else m_RepairHeads[row.bucket] = row.next;
            if (row.next) m_RepairNodes[row.next].prev = row.prev;
        }
        row.bucket = bucket;
        row.prev = row.next = 0;
        if (bucket != UINT_MAX) {
            row.next = m_RepairHeads[bucket];
            if (row.next) m_RepairNodes[row.next].prev = rec.Ordinal;
            m_RepairHeads[bucket] = rec.Ordinal;
        }
    }
    ReindexParent(rec);
}

__device__ __noinline__ void Clipper::InitRepairIndex(unsigned char* repair, size_t repair_bytes) {
    if (!external_ || !workspace_.ok() || m_PolyOuts.size() < 2048 || m_Joins.size() < 512) return;
    constexpr auto bins = kRepairGrid * kRepairGrid;
    constexpr auto overhead = (bins * sizeof(unsigned) + sizeof(RepairIndexNode) - 1) / sizeof(RepairIndexNode);
    const auto n = m_PolyOuts.size() + m_Joins.size() + 1;
    // Borrowing an optional index must leave most remaining workspace for
    // output nodes, new contour splits, and hole linking.
    RepairIndexNode* nodes;
    if (repair && (n + overhead) * sizeof(RepairIndexNode) <= repair_bytes) {
        nodes = reinterpret_cast<RepairIndexNode*>(repair);
    } else {
        if (n + overhead > workspace_.spare() / (3 * sizeof(RepairIndexNode))) return;
        nodes = workspace_.allocate<RepairIndexNode>(n + overhead);
    }
    if (!nodes) {
        // Optional index: failure leaves the same sweep usable with the
        // original full scans, without admitting any extra storage.
        if (workspace_.status == Status::workspace_exhausted) workspace_.status = Status::ok;
        return;
    }
    m_RepairNodes = nodes;
    m_RepairHeads = reinterpret_cast<unsigned*>(nodes + n);
    for (unsigned i = 0; i < bins; ++i) m_RepairHeads[i] = 0;
    ContourBounds b{LLONG_MAX, LLONG_MAX, LLONG_MIN, LLONG_MIN};
    for (size_t i = 0; i <= m_PolyOuts.size(); ++i) nodes[i] = {};
    for (auto* rec : m_PolyOuts) if (rec->Pts) {
        const auto p = rec->Pts->Pt;
        b.x0 = min(b.x0, p.X); b.y0 = min(b.y0, p.Y);
        b.x1 = max(b.x1, p.X); b.y1 = max(b.y1, p.Y);
    }
    m_RepairX.init(b.x0, b.x1);
    m_RepairY.init(b.y0, b.y1);
    for (auto* rec : m_PolyOuts) ReindexContour(*rec);
}

__device__ __noinline__ JoinRepair Clipper::BeginIndexedJoin(Join* join) {
    auto* a = GetOutRec(join->OutPt1->Idx);
    auto* b = GetOutRec(join->OutPt2->Idx);
    const auto previous = m_PolyOuts.size();
    const auto fix = JoinOne(join);
    if (!workspace_.ok()) return {};
    ReindexJoined(a, b, previous);
    return fix;
}

__device__ void Clipper::ReindexJoined(OutRec* a, OutRec* b, size_t previous) {
    for (auto i = previous; i < m_PolyOuts.size(); ++i) m_RepairNodes[i + 1] = {};
    ReindexContour(*a);
    if (b != a) ReindexContour(*b);
    for (auto i = previous; i < m_PolyOuts.size(); ++i) ReindexContour(*m_PolyOuts[i]);
}

__device__ __noinline__ bool Clipper::RepairCandidate(OutRec& rec, JoinRepair fix, const ContourBounds& inner,
                                                      const ContourBounds& outer) {
    const auto p = rec.Pts->Pt;
    if (!inner.covers(p) && !outer.covers(p)) return false;
    auto* previous = rec.FirstLeft;
    auto* parent = ParseFirstLeft(previous);
    const auto* index = m_ContourIndex.active() ? &m_ContourIndex : nullptr;
    if (fix.kind == 1) {
        if (parent == fix.inner && Poly2ContainsPoly1(rec.Pts, fix.outer->Pts, index)) rec.FirstLeft = fix.outer;
    } else {
        auto* original_parent = fix.outer->FirstLeft;
        if (&rec == fix.inner || &rec == fix.outer ||
            (parent != original_parent && parent != fix.inner && parent != fix.outer)) return false;
        if (inner.covers(p) && Poly2ContainsPoly1(rec.Pts, fix.inner->Pts, index)) rec.FirstLeft = fix.inner;
        else if (outer.covers(p) && Poly2ContainsPoly1(rec.Pts, fix.outer->Pts, index)) rec.FirstLeft = fix.outer;
        else if (previous == fix.inner || previous == fix.outer) rec.FirstLeft = original_parent;
    }
    return rec.FirstLeft != previous;
}

__device__ __noinline__ void Clipper::DetachIndexedChildren(JoinRepair fix, const ContourBounds& inner,
                                                            const ContourBounds& outer) {
    if (fix.kind != 2) return;
    // Outside both boxes the reference can only detach a direct child.
    const auto detach = [&](OutRec* owner) {
        for (auto id = m_RepairNodes[owner->Ordinal].children; id;) {
            const auto next = m_RepairNodes[id].next_child;
            auto* rec = m_PolyOuts[id - 1];
            if (rec->Pts && rec != fix.inner && rec != fix.outer &&
                !inner.covers(rec->Pts->Pt) && !outer.covers(rec->Pts->Pt)) {
                rec->FirstLeft = fix.outer->FirstLeft;
                ReindexParent(*rec);
            }
            id = next;
        }
    };
    detach(fix.inner);
    detach(fix.outer);
}

__device__ __noinline__ void Clipper::IndexedJoin(Join* join) {
    const auto fix = BeginIndexedJoin(join);
    if (!fix.kind) return;
    if (fix.kind == 1 && !m_RepairNodes[fix.inner->Ordinal].children) return;
    const auto outer = contour_bounds(*fix.outer);
    const auto inner = fix.kind == 2 ? contour_bounds(*fix.inner) : outer;
    const auto x0 = m_RepairX(min(inner.x0, outer.x0)), x1 = m_RepairX(max(inner.x1, outer.x1));
    const auto y0 = m_RepairY(min(inner.y0, outer.y0)), y1 = m_RepairY(max(inner.y1, outer.y1));
    for (unsigned y = y0; y <= y1; ++y) for (unsigned x = x0; x <= x1; ++x)
        for (auto id = m_RepairHeads[y * kRepairGrid + x]; id; id = m_RepairNodes[id].next) {
            auto* rec = m_PolyOuts[id - 1];
            if (RepairCandidate(*rec, fix, inner, outer)) ReindexParent(*rec);
        }
    DetachIndexedChildren(fix, inner, outer);
    if (fix.orient && fix.orient->IsHole == (Area(*fix.orient) > 0)) ReversePolyPtLinks(fix.orient->Pts);
}

__device__ __noinline__ void Clipper::RepairJoin(JoinRepair fix, unsigned first, unsigned stride, const ContourBounds* box) {
    if (!fix.kind) return;
    const auto* index = m_ContourIndex.active() ? &m_ContourIndex : nullptr;
    OutRec* orfl = fix.kind == 2 ? fix.outer->FirstLeft : nullptr;
    for (size_t i = first; i < m_PolyOuts.size(); i += stride) {
        OutRec* outRec = m_PolyOuts[i];
        if (!outRec->Pts) continue;
        if (fix.kind == 1) {
            if ((!box || box[1].covers(outRec->Pts->Pt)) && ParseFirstLeft(outRec->FirstLeft) == fix.inner &&
                Poly2ContainsPoly1(outRec->Pts, fix.outer->Pts, index)) outRec->FirstLeft = fix.outer;
            continue;
        }
        if (outRec == fix.outer || outRec == fix.inner) continue;
        OutRec* firstLeft = ParseFirstLeft(outRec->FirstLeft);
        if (firstLeft != orfl && firstLeft != fix.inner && firstLeft != fix.outer) continue;
        if ((!box || box[0].covers(outRec->Pts->Pt)) && Poly2ContainsPoly1(outRec->Pts, fix.inner->Pts, index))
            outRec->FirstLeft = fix.inner;
        else if ((!box || box[1].covers(outRec->Pts->Pt)) && Poly2ContainsPoly1(outRec->Pts, fix.outer->Pts, index))
            outRec->FirstLeft = fix.outer;
        else if (outRec->FirstLeft == fix.inner || outRec->FirstLeft == fix.outer)
            outRec->FirstLeft = orfl;
    }
}

__device__ __noinline__ void Clipper::RestoreJoinOwners() {
    if (!m_ContourIndex.stale()) return;
    for (auto* rec : m_PolyOuts) if (rec->Pts) UpdateOutPtIdxs(*rec);
    m_ContourIndex.disable();
}

__device__ OutRec* Clipper::JoinOwner(const OutPt* point) {
    if (m_ContourIndex.active()) {
        if (auto* owner = m_ContourIndex.owner(point)) return owner;
        m_ContourIndex.invalidate();
        RestoreJoinOwners();
    }
    return GetOutRec(point->Idx);
}

__device__ __noinline__ JoinSplit Clipper::JoinContours(Join* join) {
        OutRec* outRec1 = JoinOwner(join->OutPt1);
        OutRec* outRec2 = JoinOwner(join->OutPt2);

        if (!outRec1->Pts || !outRec2->Pts || outRec1->IsOpen || outRec2->IsOpen) return {};

        OutRec* holeStateRec = nullptr;
        bool joined = JoinPoints(join, outRec1, outRec2, holeStateRec);
        if (!workspace_.ok() || !joined) return {};

        if (outRec1 == outRec2) {
            // instead of joining two polygons, we've just created a new one by
            // splitting one polygon into two.
            outRec1->Pts = join->OutPt1;
            outRec1->BottomPt = 0;
            outRec2 = CreateOutRec();
            if (!outRec2) return {};
            outRec2->Pts = join->OutPt2;
            if (m_ContourIndex.active() && m_ContourIndex.bind(outRec1)) m_ContourIndex.bind(outRec2);
            RestoreJoinOwners();
            return {outRec1, outRec2};
        } else {
            // joined 2 polygons together ...
            if (!holeStateRec) { workspace_.fail(Status::invalid_sweep); return {}; }

            outRec2->Pts = 0;
            outRec2->BottomPt = 0;
            outRec2->Idx = outRec1->Idx;

            outRec1->IsHole = holeStateRec->IsHole;
            if (holeStateRec == outRec2) outRec1->FirstLeft = outRec2->FirstLeft;
            outRec2->FirstLeft = outRec1;
            if (m_ContourIndex.active()) m_ContourIndex.bind(outRec1);
            RestoreJoinOwners();

            // ParseFirstLeft only returns a live contour or null; no result
            // can resolve to outRec2 after its Pts have been cleared.
            return {};
        }
}

__device__ JoinRepair Clipper::FinishSplit(JoinSplit split, bool inside, bool contains) {
    auto* a = split.original;
    auto* b = split.added;
    if (inside) {
        b->IsHole = !a->IsHole;
        b->FirstLeft = a;
        return {b, a, b, 2};
    }
    b->IsHole = a->IsHole;
    b->FirstLeft = a->FirstLeft;
    if (contains) {
        a->IsHole = !b->IsHole;
        a->FirstLeft = b;
        return {a, b, a, 2};
    }
    return {a, b, nullptr, 1};
}

__device__ __noinline__ JoinRepair Clipper::JoinOne(Join* join) {
    const auto split = JoinContours(join);
    if (!split.added) return {};
    UpdateOutPtIdxs(*split.added);
    const bool inside = Poly2ContainsPoly1(split.added->Pts, split.original->Pts);
    return FinishSplit(split, inside, !inside && Poly2ContainsPoly1(split.original->Pts, split.added->Pts));
}

__device__ void Clipper::JoinCommonEdges() {
    InitRepairIndex();
    for (auto* join : m_Joins) {
        if (m_RepairNodes) {
            IndexedJoin(join);
            if (!workspace_.ok()) return;
            continue;
        }
        const auto fix = JoinOne(join);
        if (!workspace_.ok()) return;
        RepairJoin(fix, 0, 1, nullptr);
        if (fix.orient && fix.orient->IsHole == (Area(*fix.orient) > 0)) ReversePolyPtLinks(fix.orient->Pts);
    }
}

#ifdef __CUDACC__
__device__ size_t Clipper::RepairBytes() const {
    if (!external_ || !workspace_.ok() || m_PolyOuts.size() < 2048 || m_Joins.size() < 512) return 0;
    constexpr auto bins = kRepairGrid * kRepairGrid;
    constexpr auto overhead = (bins * sizeof(unsigned) + sizeof(RepairIndexNode) - 1) / sizeof(RepairIndexNode);
    return (m_PolyOuts.size() + m_Joins.size() + 1 + overhead) * sizeof(RepairIndexNode);
}

__device__ void Clipper::CooperativeJoins(unsigned first, unsigned stop, unsigned char* repair, size_t repair_bytes,
                                         unsigned char* rings, size_t ring_bytes) {
    __shared__ JoinRepair fix;
    __shared__ JoinSplit split;
    __shared__ OutRec* touched[2];
    __shared__ size_t previous;
    __shared__ ContourBounds box[2];
    __shared__ bool contains[2];
    constexpr unsigned kChanged = 1024;
    __shared__ unsigned changed_count, changed[kChanged];
    stop = min(stop, unsigned(m_Joins.size()));
    if (first == 0 && !threadIdx.x) {
        InitRepairIndex(repair, repair_bytes);
        m_ContourIndex.prepare(rings,ring_bytes,m_PolyOuts,m_Joins.size());
    }
    __syncthreads();
    const bool indexed = m_RepairNodes != nullptr;
    for (unsigned i = first; i < stop; ++i) {
        if (!threadIdx.x) {
            m_IndexedJoins += m_ContourIndex.active();
            auto* join = m_Joins[i];
            if (indexed) {
                previous = m_PolyOuts.size();
                touched[0] = JoinOwner(join->OutPt1);
                touched[1] = JoinOwner(join->OutPt2);
                changed_count = 0;
            }
            split = JoinContours(join);
            fix = {};
        }
        __syncthreads();
        if (!workspace_.ok()) return;
        if (split.added) {
            const auto* index = m_ContourIndex.active() ? &m_ContourIndex : nullptr;
            if (!threadIdx.x) box[0] = index ? index->bounds(split.original->Pts) :
                contour_bounds(*split.original);
            if (threadIdx.x == 1) box[1] = index ? index->bounds(split.added->Pts) :
                contour_bounds(*split.added, true);
            __syncthreads();
            if (!threadIdx.x)
                contains[0] = box[0].covers(split.added->Pts->Pt) &&
                    Poly2ContainsPoly1(split.added->Pts, split.original->Pts, index);
            if (threadIdx.x == 1)
                contains[1] = box[1].covers(split.original->Pts->Pt) &&
                    Poly2ContainsPoly1(split.original->Pts, split.added->Pts, index);
            __syncthreads();
            if (!threadIdx.x) {
                fix = FinishSplit(split, contains[0], contains[1]);
                if (fix.inner == split.added) swap(box[0], box[1]);
            }
        }
        if (!threadIdx.x && indexed) ReindexJoined(touched[0], touched[1], previous);
        __syncthreads();
        if (fix.kind && (!indexed || fix.kind != 1 || m_RepairNodes[fix.inner->Ordinal].children)) {
            if (indexed) {
                const auto outer = box[1];
                const auto inner = fix.kind == 2 ? box[0] : outer;
                const auto x0 = m_RepairX(min(inner.x0, outer.x0)), x1 = m_RepairX(max(inner.x1, outer.x1));
                const auto y0 = m_RepairY(min(inner.y0, outer.y0)), y1 = m_RepairY(max(inner.y1, outer.y1));
                const auto width = x1 - x0 + 1, count = width * (y1 - y0 + 1);
                for (unsigned j = threadIdx.x; j < count; j += blockDim.x) {
                    const auto bucket = (y0 + j / width) * kRepairGrid + x0 + j % width;
                    for (auto id = m_RepairHeads[bucket]; id; id = m_RepairNodes[id].next) {
                        if (!RepairCandidate(*m_PolyOuts[id - 1], fix, inner, outer)) continue;
                        const auto slot = atomicAdd(&changed_count, 1u);
                        if (slot < kChanged) changed[slot] = id;
                    }
                }
                __syncthreads();
                if (!threadIdx.x) {
                    // Containment decisions touch independent records. Only
                    // the links of changed direct owners need serial repair.
                    if (changed_count <= kChanged) {
                        for (unsigned j = 0; j < changed_count; ++j) ReindexParent(*m_PolyOuts[changed[j] - 1]);
                    } else {
                        for (auto* rec : m_PolyOuts) ReindexParent(*rec);
                    }
                    DetachIndexedChildren(fix, inner, outer);
                }
            } else {
                // ParseFirstLeft only follows dead contours, so rewriting
                // the parent of a live contour is record-independent.
                RepairJoin(fix, threadIdx.x, blockDim.x, box);
                __syncthreads();
            }
            if (!threadIdx.x && fix.orient && fix.orient->IsHole == (Area(*fix.orient) > 0))
                ReversePolyPtLinks(fix.orient->Pts, m_ContourIndex.active() ? &m_ContourIndex : nullptr);
        }
        __syncthreads();
    }
}
#endif

__device__ bool Clipper::SharedAdjacent(const IntersectNode& node) const {
    return EdgesAdjacent(node);
}

//------------------------------------------------------------------------------

}  // namespace gdsdiff::cuda_clipper
