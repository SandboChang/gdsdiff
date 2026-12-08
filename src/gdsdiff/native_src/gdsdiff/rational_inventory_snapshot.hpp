#pragma once

#include <cstdint>

namespace gdsdiff::cuda_exact {

struct RationalInventorySnapshot {
    unsigned char* data;
    std::uint64_t size;
};

struct RationalInventoryReference {
    std::uint64_t offset;
    std::int64_t x, y;
    unsigned raw, orientation;
};

}  // namespace gdsdiff::cuda_exact
