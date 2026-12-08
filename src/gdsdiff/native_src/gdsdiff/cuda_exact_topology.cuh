#pragma once

namespace gdsdiff::cuda_exact {

struct SweepEdge {
    Point bottom, top;
    unsigned minimum, bound, ordinal;
    int winding_delta;
    bool first, last;
};

struct RequeuedBeam {
    long long bottom, top;
};

// A right minimum can queue a horizontal and its successor's top. If
// that top is the next distinct beam, promoting the successor requeues a
// Y already popped by the sweep. A repeat at the preceding level consumes
// its horizontal queue early and prevents this repeat.
__device__ inline unsigned expand_requeued_beams(const long long* levels, const unsigned* hints,
                                                  unsigned count, long long* schedule) {
    unsigned written = 0;
    bool repeated = false;
    for (unsigned i = 0; i < count; ++i) {
        schedule[written++] = levels[i];
        repeated = !repeated && hints[i];
        if (repeated) schedule[written++] = levels[i];
    }
    return written;
}

// Enumerate the cleaned bounds, not the source vertices. Adjacent collinear
// and duplicate vertices removed by AddPath must not introduce new beams.
template<class Minimum, class Edge>
__device__ bool visit_sweep_topology(const cuda_clipper::ClipperBase& clipper, unsigned cap,
                                    Minimum minimum, Edge emit) {
    unsigned ordinal = 0;
    for (unsigned m = 0; m < clipper.minima_count(); ++m) {
        const auto lm = clipper.minimum(m);
        if (!minimum(m,lm.Y)) return false;
        for (unsigned side = 0; side < 2; ++side) {
            const auto* bound = side ? lm.RightBound : lm.LeftBound;
            for (auto* edge = bound; edge; edge = edge->NextInLML) {
                const SweepEdge value{{edge->Bot.X,edge->Bot.Y}, {edge->Top.X,edge->Top.Y},
                    m,side,ordinal,bound->WindDelta,edge == bound,!edge->NextInLML};
                if (ordinal++ >= cap || !emit(value)) return false;
            }
        }
    }
    return true;
}

}  // namespace gdsdiff::cuda_exact
