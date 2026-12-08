#pragma once

#include "../gds_hierarchical_input.hpp"
#include "rational_boundary.hpp"
#include "rational_inventory_snapshot.hpp"

namespace gdsdiff::cuda_exact {

using RationalBox = hierarchical_input::Box;

struct RationalMask {
    RationalBox box;
    unsigned directions, whole_layer;
    std::uint64_t halo;
};

struct RationalRawDeviceInput {
    const unsigned char* data[2];
    std::uint64_t size[2];
};

struct RationalBand {
    std::int64_t origin_x, origin_y;
    unsigned layer, rings, vertices, holes, fractions, sparse;
    std::uint64_t back_reference;
};

struct RationalMetrics {
    double input_s, index_s, contacts_s, stitch_s, download_s, inventory_total_s, coverage_total_s, raw_device_upload_s;
    std::uint64_t bands, edges, deferred_edges, elementary_arcs, rings, vertices, holes, uniform_policy_bands,
        reused_bands, referenced_bands, inventory_reference_rows, gpu_prepared_bands, pooled_device_peak_bytes;
};

struct RationalEvidence {
    int fd_plus_one;
    std::uint64_t bytes;
    RationalMetrics metrics;
    RationalInventorySnapshot snapshots[2];
};

using RationalQuery = bool (*)(const void*, RationalBox);
using RationalWrite = void (*)(void*, const void*, std::size_t);

void compare_rational_layer(hierarchical_input::Source& before, unsigned old_top,
        hierarchical_input::Source& after, unsigned new_top, unsigned input_layer, unsigned report_layer,
        const RationalMask* masks, unsigned mask_count, const void* context, RationalQuery keep,
        std::uint64_t changed_shapes, const RationalRawDeviceInput*, void* output, RationalWrite write, RationalMetrics& stats);

}  // namespace gdsdiff::cuda_exact
