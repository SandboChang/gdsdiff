#pragma once

#include "cuda_clipper.cuh"

namespace gdsdiff::cuda_exact {

struct ProjectedEvent {
    long long x, y, group_x;
    unsigned beam, task, raw, pass, order;
    unsigned first_edge, second_edge, first_rank, second_rank;
    unsigned first_slot, second_slot, sequence;
};

struct ProjectedBubbleOrder {
    __host__ __device__ bool operator()(const ProjectedEvent& a, const ProjectedEvent& b) const {
        if (a.beam != b.beam) return a.beam < b.beam;
        if (a.pass != b.pass) return a.pass < b.pass;
        if (a.group_x != b.group_x) return a.group_x < b.group_x;
        return a.order < b.order;
    }
};

struct ProjectedReplayOrder {
    __host__ __device__ bool operator()(const ProjectedEvent& a, const ProjectedEvent& b) const {
        if (a.task != b.task) return a.task < b.task;
        if (a.beam != b.beam) return a.beam < b.beam;
        return a.sequence < b.sequence;
    }
};

// This is the original unstable rounded-Y sort and adjacency repair, but
// the list for each beam owns only the positions of its participating edges.
__device__ bool order_projected_events(ProjectedEvent* events, unsigned count, unsigned* positions,
                                       unsigned trials) {
    if (count > 1)
        cuda_clipper::sort(events, events+count, [] __device__ (const auto& a, const auto& b) { return a.y > b.y; });
    const auto adjacent = [&](const ProjectedEvent& event) {
        const auto a = positions[event.first_slot], b = positions[event.second_slot];
        return a < b ? b-a == 1 : a-b == 1;
    };
    for (unsigned i = 0; i < count; ++i) {
        unsigned j = i;
        while (!adjacent(events[j])) {
            if (!trials || ++j == count) return false;
            --trials;
        }
        if (i != j) cuda_clipper::swap(events[i],events[j]);
        auto& event = events[i];
        cuda_clipper::swap(positions[event.first_slot],positions[event.second_slot]);
        event.sequence = i;
    }
    return true;
}

}  // namespace gdsdiff::cuda_exact
