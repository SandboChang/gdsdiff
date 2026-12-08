#pragma once

namespace gdsdiff::cuda_clipper {

// A closed-edge, NonZero difference crossing. This updates only winding
// and describes the output event; no contour ID or active-list node is
// needed to decide which vertices the crossing contributes.
struct DifferenceBound {
    int winding, other, delta;
    bool subject, contributing;
};

enum class DifferenceVertex : unsigned char { none, open, close, transfer_left, transfer_right, transfer_both };

struct DifferenceEvent {
    DifferenceBound left, right;
    DifferenceVertex vertex;
};

struct DifferenceDepth {
    int subject, clip;
};

__host__ __device__ constexpr DifferenceBound
nonzero_difference_bound(DifferenceDepth depth, bool subject, int delta) {
    const int own = subject ? depth.subject : depth.clip;
    const int other = subject ? depth.clip : depth.subject;
    // WindCnt uses the deeper adjacent span, including on an exit edge.
    const int winding = !own || (own < 0) == (delta < 0) ? own+delta : own;
    return {winding,other,delta,subject,(winding == 1 || winding == -1) && (subject == !other)};
}

__host__ __device__ constexpr DifferenceDepth nonzero_depth_after(DifferenceBound edge) {
    const int own = (edge.winding < 0) == (edge.delta < 0) ? edge.winding : edge.winding+edge.delta;
    return edge.subject ? DifferenceDepth{own,edge.other} : DifferenceDepth{edge.other,own};
}

__host__ __device__ constexpr DifferenceEvent
nonzero_difference_crossing(DifferenceBound left, DifferenceBound right) {
    const bool same = left.subject == right.subject;
    if (same) {
        const int wl = left.winding + right.delta, wr = right.winding - left.delta;
        left.winding = wl ? wl : -left.winding;
        right.winding = wr ? wr : -right.winding;
    } else {
        left.other += right.delta;
        right.other -= left.delta;
    }

    const bool simple_left = left.winding >= -1 && left.winding <= 1;
    const bool simple_right = right.winding >= -1 && right.winding <= 1;
    DifferenceVertex vertex = DifferenceVertex::none;
    if (left.contributing && right.contributing) {
        vertex = !same || !simple_left || !simple_right ? DifferenceVertex::close : DifferenceVertex::transfer_both;
    } else if (left.contributing) {
        if (simple_right) vertex = DifferenceVertex::transfer_left;
    } else if (right.contributing) {
        if (simple_left) vertex = DifferenceVertex::transfer_right;
    } else if (simple_left && simple_right) {
        const bool visible = left.subject ? !left.other && !right.other : left.other && right.other;
        if (!same || (left.winding && right.winding && visible)) vertex = DifferenceVertex::open;
    }
    return {left,right,vertex};
}

}  // namespace gdsdiff::cuda_clipper
