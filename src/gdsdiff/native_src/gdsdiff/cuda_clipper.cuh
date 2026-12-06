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
// Device arenas and checked status replace host allocation and exceptions.

#pragma once

#include "cuda_clipper_workspace.cuh"

namespace gdsdiff::cuda_clipper {

enum ClipType { ctIntersection, ctUnion, ctDifference, ctXor };
enum PolyType { ptSubject, ptClip };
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
enum EdgeSide { esLeft = 1, esRight = 2 };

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

struct IntersectNode {
    TEdge* Edge1;
    TEdge* Edge2;
    IntPoint Pt;
    unsigned Pass;
};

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
    bool IsHole;
    bool IsOpen;
    OutRec* FirstLeft;  // see comments in clipper.pas
    PolyNode* PolyNd;
    OutPt* Pts;
    OutPt* BottomPt;
};

struct OutPt {
    int Idx;
    IntPoint Pt;
    OutPt* Next;
    OutPt* Prev;
};

struct Join {
    OutPt* OutPt1;
    OutPt* OutPt2;
    IntPoint OffPt;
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

    Workspace& workspace_;
    bool m_UseFullRange;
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
    __device__ void StartShared(ClipType clipType);
    __device__ bool next_y(cInt& y) const;
    __device__ void SeedShared(cInt y);
    __device__ void CollectShared(cInt y);
    __device__ void FinishSharedBeam(cInt y);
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
    ClipType m_ClipType;
    TEdge* m_SortedEdges;
    cInt m_TopY = 0;
    bool m_Sweeping = false;
    PolyFillType m_ClipFillType;
    PolyFillType m_SubjFillType;
    __device__ void SetWindingCount(TEdge& edge);
    __device__ bool IsEvenOddFillType(const TEdge& edge) const;
    __device__ bool IsEvenOddAltFillType(const TEdge& edge) const;
    __device__ void InsertLocalMinimaIntoAEL(const cInt botY);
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
    __device__ void AddLocalMaxPoly(TEdge* e1, TEdge* e2, const IntPoint& pt);
    __device__ OutPt* AddLocalMinPoly(TEdge* e1, TEdge* e2, const IntPoint& pt);
    __device__ OutRec* GetOutRec(int idx);
    __device__ void AppendPolygon(TEdge* e1, TEdge* e2);
    __device__ void IntersectEdges(TEdge* e1, TEdge* e2, IntPoint& pt);
    __device__ OutPt* AddOutPt(TEdge* e, const IntPoint& pt);
    __device__ OutPt* GetLastOutPt(TEdge* e);
    __device__ bool ProcessIntersections(const cInt topY);
    __device__ void BuildIntersectList(const cInt topY);
    __device__ void ProcessIntersectList();
    __device__ void ProcessEdgesAtTopOfScanbeam(const cInt topY);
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
    __device__ bool JoinPoints(Join* j, OutRec* outRec1, OutRec* outRec2);
    __device__ void JoinCommonEdges();
    __device__ void FixupFirstLefts1(OutRec* OldOutRec, OutRec* NewOutRec);
    __device__ void FixupFirstLefts2(OutRec* InnerOutRec, OutRec* OuterOutRec);
    __device__ void FixupFirstLefts3(OutRec* OldOutRec, OutRec* NewOutRec);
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

__device__ double Area(const OutPt* op) {
    const OutPt* startOp = op;
    if (!op) return 0;
    double a = 0;
    do {
        a += (double)(op->Prev->Pt.X + op->Pt.X) * (double)(op->Prev->Pt.Y - op->Pt.Y);
        op = op->Next;
    } while (op != startOp);
    return a * 0.5;
}
//------------------------------------------------------------------------------

__device__ double Area(const OutRec& outRec) { return Area(outRec.Pts); }
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

// See "The Point in Polygon Problem for Arbitrary Polygons" by Hormann & Agathos
// http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.88.5498&rep=rep1&type=pdf
//------------------------------------------------------------------------------

__device__ int PointInPolygon(const IntPoint& pt, OutPt* op) {
    // returns 0 if false, +1 if true, -1 if pt ON polygon boundary
    int result = 0;
    OutPt* startOp = op;
    for (;;) {
        if (op->Next->Pt.Y == pt.Y) {
            if ((op->Next->Pt.X == pt.X) ||
                (op->Pt.Y == pt.Y && ((op->Next->Pt.X > pt.X) == (op->Pt.X < pt.X))))
                return -1;
        }
        if ((op->Pt.Y < pt.Y) != (op->Next->Pt.Y < pt.Y)) {
            if (op->Pt.X >= pt.X) {
                if (op->Next->Pt.X > pt.X)
                    result = 1 - result;
                else {
                    double d = (double)(op->Pt.X - pt.X) * (op->Next->Pt.Y - pt.Y) -
                               (double)(op->Next->Pt.X - pt.X) * (op->Pt.Y - pt.Y);
                    if (!d) return -1;
                    if ((d > 0) == (op->Next->Pt.Y > op->Pt.Y)) result = 1 - result;
                }
            } else {
                if (op->Next->Pt.X > pt.X) {
                    double d = (double)(op->Pt.X - pt.X) * (op->Next->Pt.Y - pt.Y) -
                               (double)(op->Next->Pt.X - pt.X) * (op->Pt.Y - pt.Y);
                    if (!d) return -1;
                    if ((d > 0) == (op->Next->Pt.Y > op->Pt.Y)) result = 1 - result;
                }
            }
        }
        op = op->Next;
        if (startOp == op) break;
    }
    return result;
}
//------------------------------------------------------------------------------

__device__ bool Poly2ContainsPoly1(OutPt* OutPt1, OutPt* OutPt2) {
    OutPt* op = OutPt1;
    do {
        // nb: PointInPolygon returns 0 if false, +1 if true, -1 if pt on polygon
        int res = PointInPolygon(op->Pt, OutPt2);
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

__device__ inline void SwapPolyIndexes(TEdge& Edge1, TEdge& Edge2) {
    int OutIdx = Edge1.OutIdx;
    Edge1.OutIdx = Edge2.OutIdx;
    Edge2.OutIdx = OutIdx;
}
//------------------------------------------------------------------------------

__device__ inline cInt TopX(TEdge& edge, const cInt currentY) {
    return (currentY == edge.Top.Y) ? edge.Top.X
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

__device__ void ReversePolyPtLinks(OutPt* pp) {
    if (!pp) return;
    OutPt *pp1, *pp2;
    pp1 = pp;
    do {
        pp2 = pp1->Next;
        pp1->Next = pp1->Prev;
        pp1->Prev = pp2;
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

//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

__device__ void ClipperBase::DeleteFromAEL(TEdge* e) {
    TEdge* AelPrev = e->PrevInAEL;
    TEdge* AelNext = e->NextInAEL;
    if (!AelPrev && !AelNext && (e != m_ActiveEdges)) return;  // already deleted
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
    if (!m_PolyOuts.push_back(result)) return nullptr;
    result->Idx = (int)m_PolyOuts.size() - 1;
    return result;
}
//------------------------------------------------------------------------------

__device__ void ClipperBase::SwapPositionsInAEL(TEdge* Edge1, TEdge* Edge2) {
    // check that one or other edge hasn't already been removed from AEL ...
    if (Edge1->NextInAEL == Edge1->PrevInAEL || Edge2->NextInAEL == Edge2->PrevInAEL) return;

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
      m_IntersectList(workspace), m_SortedEdges(nullptr) {}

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
    if (m_Scanbeam.empty()) return false;
    y = m_Scanbeam.top();
    return true;
}

__device__ void Clipper::SeedShared(cInt y) {
    cInt local;
    if (next_y(local) && local == y) PopScanbeam(local);
    InsertLocalMinimaIntoAEL(y);
}

__device__ __noinline__ void Clipper::CollectShared(cInt y) {
    cInt local;
    if (next_y(local) && local == y) PopScanbeam(local);
    ProcessHorizontals();
    ClearGhostJoins();
    if (workspace_.ok()) BuildIntersectList(y);
}

__device__ __noinline__ void Clipper::FinishSharedBeam(cInt y) {
    m_IntersectList.clear();
    m_SortedEdges = nullptr;
    ProcessEdgesAtTopOfScanbeam(y);
    InsertLocalMinimaIntoAEL(y);
}

__device__ bool Clipper::Finish(PolyTree& polytree) {
    if (m_Sweeping) workspace_.fail(Status::invalid_sweep);

    if (workspace_.ok()) {
        // fix orientations ...
        for (PolyOutList::size_type i = 0; i < m_PolyOuts.size(); ++i) {
            OutRec* outRec = m_PolyOuts[i];
            if (!outRec->Pts || outRec->IsOpen) continue;
            if (outRec->IsHole == (Area(*outRec) > 0))
                ReversePolyPtLinks(outRec->Pts);
        }

        if (!m_Joins.empty()) JoinCommonEdges();
        if (!workspace_.ok()) return false;

        // unfortunately FixupOutPolygon() must be done after JoinCommonEdges()
        for (PolyOutList::size_type i = 0; i < m_PolyOuts.size(); ++i) {
            OutRec* outRec = m_PolyOuts[i];
            if (!outRec->Pts) continue;
            if (outRec->IsOpen)
                FixupOutPolyline(*outRec);
            else
                FixupOutPolygon(*outRec);
        }

    }

    ClearJoins();
    ClearGhostJoins();
    if (workspace_.ok()) BuildResult2(polytree);
    return workspace_.ok();
}
//------------------------------------------------------------------------------

__device__ void Clipper::SetWindingCount(TEdge& edge) {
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
        e2->OutIdx = e1->OutIdx;
        e1->Side = esLeft;
        e2->Side = esRight;
        e = e1;
        if (e->PrevInAEL == e2)
            prevE = e2->PrevInAEL;
        else
            prevE = e->PrevInAEL;
    } else {
        result = AddOutPt(e2, Pt);
        e1->OutIdx = e2->OutIdx;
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
        e1->OutIdx = Unassigned;
        e2->OutIdx = Unassigned;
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

__device__ void Clipper::InsertLocalMinimaIntoAEL(const cInt botY) {
    const LocalMinimum* lm;
    while (workspace_.ok() && PopLocalMinima(botY, lm)) {
        TEdge* lb = lm->LeftBound;
        TEdge* rb = lm->RightBound;

        OutPt* Op1 = 0;
        if (!lb) {
            // nb: don't insert LB into either AEL or SEL
            InsertEdgeIntoAEL(rb, 0);
            SetWindingCount(*rb);
            if (IsContributing(*rb)) Op1 = AddOutPt(rb, rb->Bot);
        } else if (!rb) {
            InsertEdgeIntoAEL(lb, 0);
            SetWindingCount(*lb);
            if (IsContributing(*lb)) Op1 = AddOutPt(lb, lb->Bot);
            InsertScanbeam(lb->Top.Y);
        } else {
            InsertEdgeIntoAEL(lb, 0);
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
            for (JoinList::size_type i = 0; i < m_GhostJoins.size(); ++i) {
                const auto* jr = &m_GhostJoins[i];
                // if the horizontal Rb and a 'ghost' horizontal overlap, then convert
                // the 'ghost' join to a real join ready for later ...
                if (HorzSegmentsOverlap(jr->OutPt1->Pt.X, jr->OffPt.X, rb->Bot.X, rb->Top.X))
                    AddJoin(jr->OutPt1, Op1, jr->OffPt);
            }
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

__device__ void Clipper::IntersectEdges(TEdge* e1, TEdge* e2, IntPoint& Pt) {
    if (!workspace_.ok()) return;
    bool e1Contributing = (e1->OutIdx >= 0);
    bool e2Contributing = (e2->OutIdx >= 0);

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
            SwapPolyIndexes(*e1, *e2);
        }
    } else if (e1Contributing) {
        if (e2Wc == 0 || e2Wc == 1) {
            AddOutPt(e1, Pt);
            SwapSides(*e1, *e2);
            SwapPolyIndexes(*e1, *e2);
        }
    } else if (e2Contributing) {
        if (e1Wc == 0 || e1Wc == 1) {
            AddOutPt(e2, Pt);
            SwapSides(*e1, *e2);
            SwapPolyIndexes(*e1, *e2);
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

    e1->OutIdx = Unassigned;  // nb: safe because we only get here via AddLocalMaxPoly
    e2->OutIdx = Unassigned;

    TEdge* e = m_ActiveEdges;
    while (e) {
        if (e->OutIdx == ObsoleteIdx) {
            e->OutIdx = OKIdx;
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
        e->OutIdx = outRec->Idx;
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

__device__ void Clipper::ProcessHorizontals() {
    TEdge* horzEdge;
    while (workspace_.ok() && PopEdgeFromSEL(horzEdge)) ProcessHorizontal(horzEdge);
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
                TEdge* eNextHorz = m_SortedEdges;
                while (eNextHorz) {
                    if (eNextHorz->OutIdx >= 0 &&
                        HorzSegmentsOverlap(horzEdge->Bot.X, horzEdge->Top.X, eNextHorz->Bot.X,
                                            eNextHorz->Top.X)) {
                        OutPt* op2 = GetLastOutPt(eNextHorz);
                        AddJoin(op2, op1, eNextHorz->Top);
                    }
                    eNextHorz = eNextHorz->NextInSEL;
                }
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
        TEdge* eNextHorz = m_SortedEdges;
        while (eNextHorz) {
            if (eNextHorz->OutIdx >= 0 && HorzSegmentsOverlap(horzEdge->Bot.X, horzEdge->Top.X,
                                                              eNextHorz->Bot.X, eNextHorz->Top.X)) {
                OutPt* op2 = GetLastOutPt(eNextHorz);
                AddJoin(op2, op1, eNextHorz->Top);
            }
            eNextHorz = eNextHorz->NextInSEL;
        }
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

__device__ void Clipper::BuildIntersectList(const cInt topY) {
    if (!m_ActiveEdges) return;

    // prepare for sorting ...
    TEdge* e = m_ActiveEdges;
    m_SortedEdges = e;
    while (e) {
        e->PrevInSEL = e->PrevInAEL;
        e->NextInSEL = e->NextInAEL;
        e->Curr.X = TopX(*e, topY);
        e = e->NextInAEL;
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
                if (!m_IntersectList.push_back({e, eNext, Pt, pass})) return;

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

__device__ void Clipper::DoMaxima(TEdge* e) {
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

__device__ void Clipper::ProcessEdgesAtTopOfScanbeam(const cInt topY) {
    TEdge* e = m_ActiveEdges;
    while (e && workspace_.ok()) {
        // 1. process maxima, treating them as if they're 'bent' horizontal edges,
        //    but exclude maxima with horizontal edges. nb: e can't be a horizontal.
        bool IsMaximaEdge = IsMaxima(e, topY);

        if (IsMaximaEdge) {
            TEdge* eMaxPair = GetMaximaPairEx(e);
            IsMaximaEdge = (!eMaxPair || !IsHorizontal(*eMaxPair));
        }

        if (IsMaximaEdge) {
            TEdge* ePrev = e->PrevInAEL;
            DoMaxima(e);
            if (!ePrev)
                e = m_ActiveEdges;
            else
                e = ePrev->NextInAEL;
        } else {
            // 2. promote horizontal edges, otherwise update Curr.X and Curr.Y ...
            if (IsIntermediate(e, topY) && IsHorizontal(*e->NextInLML)) {
                UpdateEdgeIntoAEL(e);
                if (e->OutIdx >= 0) AddOutPt(e, e->Bot);
                AddEdgeToSEL(e);
            } else {
                e->Curr.X = TopX(*e, topY);
                e->Curr.Y = topY;
            }

            e = e->NextInAEL;
        }
    }

    // 3. Process horizontals at the Top of the scanbeam ...
    ProcessHorizontals();

    // 4. Promote intermediate vertices ...
    e = m_ActiveEdges;
    while (e && workspace_.ok()) {
        if (IsIntermediate(e, topY)) {
            OutPt* op = 0;
            if (e->OutIdx >= 0) op = AddOutPt(e, e->Top);
            UpdateEdgeIntoAEL(e);

            // if output polygons share an edge, they'll need joining later ...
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
}
//----------------------------------------------------------------------

__device__ OutPt* DupOutPt(Workspace& workspace, OutPt* outPt, bool InsertAfter) {
    OutPt* result = workspace.make<OutPt>();
    if (!result) return nullptr;
    result->Pt = outPt->Pt;
    result->Idx = outPt->Idx;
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
              bool DiscardLeft) {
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
        op1b = DupOutPt(workspace, op1, !DiscardLeft);
        if (!op1b) return false;
        if (op1b->Pt != Pt) {
            op1 = op1b;
            op1->Pt = Pt;
            op1b = DupOutPt(workspace, op1, !DiscardLeft);
            if (!op1b) return false;
        }
    } else {
        while (op1->Next->Pt.X >= Pt.X && op1->Next->Pt.X <= op1->Pt.X && op1->Next->Pt.Y == Pt.Y)
            op1 = op1->Next;
        if (!DiscardLeft && (op1->Pt.X != Pt.X)) op1 = op1->Next;
        op1b = DupOutPt(workspace, op1, DiscardLeft);
        if (!op1b) return false;
        if (op1b->Pt != Pt) {
            op1 = op1b;
            op1->Pt = Pt;
            op1b = DupOutPt(workspace, op1, DiscardLeft);
            if (!op1b) return false;
        }
    }

    if (Dir2 == dLeftToRight) {
        while (op2->Next->Pt.X <= Pt.X && op2->Next->Pt.X >= op2->Pt.X && op2->Next->Pt.Y == Pt.Y)
            op2 = op2->Next;
        if (DiscardLeft && (op2->Pt.X != Pt.X)) op2 = op2->Next;
        op2b = DupOutPt(workspace, op2, !DiscardLeft);
        if (!op2b) return false;
        if (op2b->Pt != Pt) {
            op2 = op2b;
            op2->Pt = Pt;
            op2b = DupOutPt(workspace, op2, !DiscardLeft);
            if (!op2b) return false;
        };
    } else {
        while (op2->Next->Pt.X >= Pt.X && op2->Next->Pt.X <= op2->Pt.X && op2->Next->Pt.Y == Pt.Y)
            op2 = op2->Next;
        if (!DiscardLeft && (op2->Pt.X != Pt.X)) op2 = op2->Next;
        op2b = DupOutPt(workspace, op2, DiscardLeft);
        if (!op2b) return false;
        if (op2b->Pt != Pt) {
            op2 = op2b;
            op2->Pt = Pt;
            op2b = DupOutPt(workspace, op2, DiscardLeft);
            if (!op2b) return false;
        };
    };

    if ((Dir1 == dLeftToRight) == DiscardLeft) {
        op1->Prev = op2;
        op2->Next = op1;
        op1b->Next = op2b;
        op2b->Prev = op1b;
    } else {
        op1->Next = op2;
        op2->Prev = op1;
        op1b->Prev = op2b;
        op2b->Next = op1b;
    }
    return true;
}
//------------------------------------------------------------------------------

__device__ bool Clipper::JoinPoints(Join* j, OutRec* outRec1, OutRec* outRec2) {
    OutPt *op1 = j->OutPt1, *op1b;
    OutPt *op2 = j->OutPt2, *op2b;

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
            op1b = DupOutPt(workspace_, op1, false);
            if (!op1b) return false;
            op2b = DupOutPt(workspace_, op2, true);
            if (!op2b) return false;
            op1->Prev = op2;
            op2->Next = op1;
            op1b->Next = op2b;
            op2b->Prev = op1b;
            j->OutPt1 = op1;
            j->OutPt2 = op1b;
            return true;
        } else {
            op1b = DupOutPt(workspace_, op1, true);
            if (!op1b) return false;
            op2b = DupOutPt(workspace_, op2, false);
            if (!op2b) return false;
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
        return JoinHorz(workspace_, op1, op1b, op2, op2b, Pt, DiscardLeftSide);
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

        if (Reverse1) {
            op1b = DupOutPt(workspace_, op1, false);
            if (!op1b) return false;
            op2b = DupOutPt(workspace_, op2, true);
            if (!op2b) return false;
            op1->Prev = op2;
            op2->Next = op1;
            op1b->Next = op2b;
            op2b->Prev = op1b;
            j->OutPt1 = op1;
            j->OutPt2 = op1b;
            return true;
        } else {
            op1b = DupOutPt(workspace_, op1, true);
            if (!op1b) return false;
            op2b = DupOutPt(workspace_, op2, false);
            if (!op2b) return false;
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

__device__ void Clipper::FixupFirstLefts1(OutRec* OldOutRec, OutRec* NewOutRec) {
    // tests if NewOutRec contains the polygon before reassigning FirstLeft
    for (PolyOutList::size_type i = 0; i < m_PolyOuts.size(); ++i) {
        OutRec* outRec = m_PolyOuts[i];
        OutRec* firstLeft = ParseFirstLeft(outRec->FirstLeft);
        if (outRec->Pts && firstLeft == OldOutRec) {
            if (Poly2ContainsPoly1(outRec->Pts, NewOutRec->Pts)) outRec->FirstLeft = NewOutRec;
        }
    }
}
//----------------------------------------------------------------------

__device__ void Clipper::FixupFirstLefts2(OutRec* InnerOutRec, OutRec* OuterOutRec) {
    // A polygon has split into two such that one is now the inner of the other.
    // It's possible that these polygons now wrap around other polygons, so check
    // every polygon that's also contained by OuterOutRec's FirstLeft container
    //(including 0) to see if they've become inner to the new inner polygon ...
    OutRec* orfl = OuterOutRec->FirstLeft;
    for (PolyOutList::size_type i = 0; i < m_PolyOuts.size(); ++i) {
        OutRec* outRec = m_PolyOuts[i];

        if (!outRec->Pts || outRec == OuterOutRec || outRec == InnerOutRec) continue;
        OutRec* firstLeft = ParseFirstLeft(outRec->FirstLeft);
        if (firstLeft != orfl && firstLeft != InnerOutRec && firstLeft != OuterOutRec) continue;
        if (Poly2ContainsPoly1(outRec->Pts, InnerOutRec->Pts))
            outRec->FirstLeft = InnerOutRec;
        else if (Poly2ContainsPoly1(outRec->Pts, OuterOutRec->Pts))
            outRec->FirstLeft = OuterOutRec;
        else if (outRec->FirstLeft == InnerOutRec || outRec->FirstLeft == OuterOutRec)
            outRec->FirstLeft = orfl;
    }
}
//----------------------------------------------------------------------
__device__ void Clipper::FixupFirstLefts3(OutRec* OldOutRec, OutRec* NewOutRec) {
    // reassigns FirstLeft WITHOUT testing if NewOutRec contains the polygon
    for (PolyOutList::size_type i = 0; i < m_PolyOuts.size(); ++i) {
        OutRec* outRec = m_PolyOuts[i];
        OutRec* firstLeft = ParseFirstLeft(outRec->FirstLeft);
        if (outRec->Pts && firstLeft == OldOutRec) outRec->FirstLeft = NewOutRec;
    }
}
//----------------------------------------------------------------------

__device__ void Clipper::JoinCommonEdges() {
    for (JoinList::size_type i = 0; i < m_Joins.size(); i++) {
        Join* join = m_Joins[i];

        OutRec* outRec1 = GetOutRec(join->OutPt1->Idx);
        OutRec* outRec2 = GetOutRec(join->OutPt2->Idx);

        if (!outRec1->Pts || !outRec2->Pts) continue;
        if (outRec1->IsOpen || outRec2->IsOpen) continue;

        // get the polygon fragment with the correct hole state (FirstLeft)
        // before calling JoinPoints() ...
        OutRec* holeStateRec;
        if (outRec1 == outRec2)
            holeStateRec = outRec1;
        else if (OutRec1RightOfOutRec2(outRec1, outRec2))
            holeStateRec = outRec2;
        else if (OutRec1RightOfOutRec2(outRec2, outRec1))
            holeStateRec = outRec1;
        else
            holeStateRec = GetLowermostRec(outRec1, outRec2);

        bool joined = JoinPoints(join, outRec1, outRec2);
        if (!workspace_.ok()) return;
        if (!joined) continue;

        if (outRec1 == outRec2) {
            // instead of joining two polygons, we've just created a new one by
            // splitting one polygon into two.
            outRec1->Pts = join->OutPt1;
            outRec1->BottomPt = 0;
            outRec2 = CreateOutRec();
            if (!outRec2) return;
            outRec2->Pts = join->OutPt2;

            // update all OutRec2.Pts Idx's ...
            UpdateOutPtIdxs(*outRec2);

            if (Poly2ContainsPoly1(outRec2->Pts, outRec1->Pts)) {
                // outRec1 contains outRec2 ...
                outRec2->IsHole = !outRec1->IsHole;
                outRec2->FirstLeft = outRec1;

                FixupFirstLefts2(outRec2, outRec1);

                if (outRec2->IsHole == (Area(*outRec2) > 0))
                    ReversePolyPtLinks(outRec2->Pts);

            } else if (Poly2ContainsPoly1(outRec1->Pts, outRec2->Pts)) {
                // outRec2 contains outRec1 ...
                outRec2->IsHole = outRec1->IsHole;
                outRec1->IsHole = !outRec2->IsHole;
                outRec2->FirstLeft = outRec1->FirstLeft;
                outRec1->FirstLeft = outRec2;

                FixupFirstLefts2(outRec1, outRec2);

                if (outRec1->IsHole == (Area(*outRec1) > 0))
                    ReversePolyPtLinks(outRec1->Pts);
            } else {
                // the 2 polygons are completely separate ...
                outRec2->IsHole = outRec1->IsHole;
                outRec2->FirstLeft = outRec1->FirstLeft;

                // fixup FirstLeft pointers that may need reassigning to OutRec2
                FixupFirstLefts1(outRec1, outRec2);
            }

        } else {
            // joined 2 polygons together ...

            outRec2->Pts = 0;
            outRec2->BottomPt = 0;
            outRec2->Idx = outRec1->Idx;

            outRec1->IsHole = holeStateRec->IsHole;
            if (holeStateRec == outRec2) outRec1->FirstLeft = outRec2->FirstLeft;
            outRec2->FirstLeft = outRec1;

            FixupFirstLefts3(outRec2, outRec1);
        }
    }
}

__device__ bool Clipper::SharedAdjacent(const IntersectNode& node) const {
    return EdgesAdjacent(node);
}

//------------------------------------------------------------------------------

}  // namespace gdsdiff::cuda_clipper
