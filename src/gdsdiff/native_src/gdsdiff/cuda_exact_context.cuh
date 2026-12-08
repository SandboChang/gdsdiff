#pragma once

#include "cuda_exact_records.cuh"

namespace gdsdiff::cuda_exact {

struct SpatialRef {
    Box box;
    unsigned layer;
    unsigned id;
};

struct SpatialNode {
    Box box;
    unsigned layer_min;
    unsigned layer_max;
};

struct BoxTree {
    const SpatialNode* nodes;
    const SpatialRef* refs;
    unsigned leaves;
    unsigned count;

    __device__ static unsigned next(unsigned node) {
        while (node & 1) node >>= 1;
        return node ? node + 1 : 0;
    }

    template <class Visitor>
    __device__ bool query(Box box, unsigned layer, Visitor visit, unsigned limit = UINT_MAX) const {
        for (unsigned n = 1; n;) {
            const auto node = nodes[n];
            if (layer < node.layer_min || layer > node.layer_max || !contact(node.box, box)) {
                n = next(n);
            } else if (n < leaves) {
                n *= 2;
            } else {
                const unsigned leaf = n - leaves;
                if (leaf < count) {
                    if (!limit--) return false;
                    visit(refs[leaf]);
                }
                n = next(n);
            }
        }
        return true;
    }
};

__device__ std::uint64_t spread_morton(unsigned i) {
    std::uint64_t n = i & 0xffffff;
    n = (n | n << 16) & 0x0000ffff0000ffffULL;
    n = (n | n << 8) & 0x00ff00ff00ff00ffULL;
    n = (n | n << 4) & 0x0f0f0f0f0f0f0f0fULL;
    n = (n | n << 2) & 0x3333333333333333ULL;
    return (n | n << 1) & 0x5555555555555555ULL;
}

__device__ unsigned midpoint_key(std::int64_t lo, std::int64_t hi, std::int64_t a, std::int64_t b) {
    const double width = double(std::uint64_t(b) - std::uint64_t(a));
    if (!width) return 0;
    const double mid = double(std::uint64_t(lo) - std::uint64_t(a)) +
                       0.5 * double(std::uint64_t(hi) - std::uint64_t(lo));
    return unsigned(mid / width * 16777215.0);
}

__device__ std::uint64_t spatial_key(SpatialRef ref, const LayerInfo* layers) {
    const auto frame = layers[ref.layer].box;
    const unsigned x = midpoint_key(ref.box.x0, ref.box.x1, frame.x0, frame.x1);
    const unsigned y = midpoint_key(ref.box.y0, ref.box.y1, frame.y0, frame.y1);
    return (std::uint64_t(ref.layer) << 48) | (spread_morton(y) << 1) | spread_morton(x);
}

__global__ void record_spatial_refs(const Record* records, unsigned count, const LayerInfo* layers,
                                    const unsigned* ids, std::uint64_t* keys, SpatialRef* refs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned source = ids ? ids[i] : i;
    const auto& record = records[source];
    if (record.path.count < 3 || !layers[record.layer].changes) {
        keys[i] = UINT64_MAX;
        refs[i] = {empty_box(), UINT_MAX, source};
        return;
    }
    const SpatialRef ref{record.box, record.layer, source};
    keys[i] = spatial_key(ref, layers);
    refs[i] = ref;
}

__global__ void group_spatial_keys(SpatialRef* refs, unsigned count, const LayerInfo* layers, std::uint64_t* keys) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) keys[i] = spatial_key(refs[i], layers);
}

__global__ void tree_leaves(BoxTree tree, SpatialNode* nodes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.leaves) return;
    const auto ref = i < tree.count ? tree.refs[i] : SpatialRef{empty_box(), UINT_MAX, UINT_MAX};
    nodes[tree.leaves + i] = {ref.box, ref.layer, ref.layer == UINT_MAX ? 0 : ref.layer};
}

__global__ void tree_level(SpatialNode* nodes, unsigned width) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const auto a = nodes[(width + i) * 2], b = nodes[(width + i) * 2 + 1];
    nodes[width + i] = {box_union(a.box, b.box), min(a.layer_min, b.layer_min), max(a.layer_max, b.layer_max)};
}

__device__ unsigned root_of(unsigned* parents, unsigned index) {
    for (;;) {
        const unsigned next = atomicAdd(parents + index, 0u);
        if (next == index) return index;
        const unsigned ancestor = atomicAdd(parents + next, 0u);
        if (ancestor != next) atomicMin(parents + index, ancestor);
        index = next;
    }
}

__device__ void link_boxes(unsigned* parents, unsigned a, unsigned b) {
    for (;;) {
        a = root_of(parents, a);
        b = root_of(parents, b);
        if (a == b) return;
        const unsigned high = max(a, b), low = min(a, b);
        if (atomicCAS(parents + high, high, low) == high) return;
    }
}

__global__ void init_parents(unsigned* parents, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) parents[i] = i;
}

__global__ void connect_boxes(BoxTree tree, unsigned* parents, unsigned* too_dense) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tree.count) return;
    const auto ref = tree.refs[i];
    if (ref.layer == UINT_MAX) return;
    const bool complete = tree.query(ref.box, ref.layer, [=] __device__ (SpatialRef hit) {
        if (hit.id < ref.id) link_boxes(parents, ref.id, hit.id);
    }, 2048);
    if (!complete) atomicExch(too_dense, 1u);
}

__global__ void seed_refs(const Record* records, const unsigned* seeds, unsigned count, SpatialRef* refs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) refs[i] = {records[seeds[i]].box, records[seeds[i]].layer, i};
}

struct GroupRoot {
    unsigned* parents;
    __device__ unsigned operator()(unsigned i) const { return root_of(parents, i); }
};

struct RefUnion {
    __device__ SpatialRef operator()(SpatialRef a, SpatialRef b) const {
        return {box_union(a.box, b.box), a.layer, a.id};
    }
};

__global__ void record_box_union_inputs(const Record* records, const unsigned* delta, unsigned count, unsigned* parents,
                                         unsigned* roots, SpatialRef* boxes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const unsigned root = root_of(parents, i);
        const auto& record = records[delta[i]];
        roots[i] = root;
        boxes[i] = {record.box, record.layer, root};
    }
}

__global__ void expand_context(BoxTree index, SpatialRef* groups, unsigned count, SpatialRef* bounds) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto group = groups[i];
    auto box = group.box;
    index.query(group.box, group.layer, [&] __device__ (SpatialRef hit) {
        box = box_union(box, hit.box);
    });
    groups[i].id = i;
    bounds[i] = {box, group.layer, i};
}

__global__ void pack_context(BoxTree seeds, const Record* records, unsigned count, unsigned* parents,
                             std::uint64_t* members, unsigned* invalid) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto& record = records[i];
    unsigned group = UINT_MAX;
    if (record.path.count >= 3) {
        seeds.query(record.box, record.layer, [&] __device__ (SpatialRef hit) {
            const auto root = root_of(parents, hit.id);
            // Touching the same record makes the expanded boxes touch.
            if (group != UINT_MAX && group != root) atomicExch(invalid, 1u);
            group = root;
        });
    }
    members[i] = group == UINT_MAX ? UINT64_MAX : (std::uint64_t(group) << 32) | i;
}

}  // namespace gdsdiff::cuda_exact
