#include "cuda_rational_arrangement.hpp"

#include <cstring>
#include <memory_resource>
#include <vector>

namespace gpu = gdsdiff::cuda_exact;
namespace rational = gpu::rational_gpu;

using Result = void (*)(const rational::Ring*,unsigned,const rational::Vertex*,unsigned);

extern "C" int rational_probe_device_count() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

extern "C" int rational_probe_arc_order(int oversized) {
    gpu::MemoryStats host{},device{};
    gpu::MemoryBudget h(host,64u<<20),d(device,64u<<20);
    gpu::HostBudgetScope host_scope(h);
    gpu::DeviceBudgetScope device_scope(d);
    try {
        constexpr unsigned count = 32768;
        auto* mem = gpu::host_allocator();
        std::pmr::vector<rational::Arc> source(count,mem), output(count,mem);
        for (unsigned i = 0; i < count; ++i) {
            const auto j = (i*3571u)%count;
            int x = int(j/8)*17, y = int(j%7), dy = int(j%3);
            const auto den = 3ull*(j%3+1), rx = j%4 ? den/3 : 0;
            if (oversized && i < 128) x = 1<<29;
            const rational::Vertex p{x,y,oversized && i < 128 ? 1 : rx,den/3,den};
            const rational::Vertex q{x+1,y+dy,p.rx,p.ry,p.den};
            source[i] = {p,q,{1,dy},x,y,oversized && i < 128 ? 2u : 2u+(j/4)%4,i};
        }
        auto resident = std::make_unique<gpu::DeviceBuffer<rational::Arc>>(count);
        resident->upload(source.data(),count);
        const bool used = rational::radix_order_arcs(resident,count);
        if (used == bool(oversized)) return 1;
        resident->download(output.data(),count);
        std::pmr::vector<unsigned char> seen(count,mem);
        for (unsigned i = 0; i < count; ++i) {
            const auto& row = output[i];
            if (row.edge >= count || seen[row.edge]++ || !row.same_boundary(source[row.edge])) return 2;
            if (used ? (i && row < output[i-1]) : row.edge != i) return 3;
        }
        return 0;
    } catch (const std::exception&) {
        return 4;
    }
}

extern "C" int rational_arrangement_probe(const rational::XY* xy,const unsigned* offsets,
        const unsigned char* channels,unsigned vertices,unsigned polygons,unsigned x_max,unsigned y_max,
        std::uint64_t budget,unsigned contact_limit,Result result,double* timings,std::uint64_t* counts,char* error,
        unsigned error_bytes) {
    gpu::MemoryStats host{},device{};
    gpu::MemoryBudget h(host,budget),d(device,budget);
    gpu::HostBudgetScope host_scope(h);
    gpu::DeviceBudgetScope device_scope(d);
    try {
        auto bounds = rational::arrange(xy,offsets,channels,vertices,polygons,x_max,y_max,contact_limit);
        std::pmr::vector<rational::Ring> rings(bounds.ring_count,gpu::host_allocator());
        std::pmr::vector<rational::Vertex> points(bounds.vertex_count,gpu::host_allocator());
        if (bounds.rings) bounds.rings->download(rings.data(),rings.size());
        if (bounds.vertices) bounds.vertices->download(points.data(),points.size());
        if (timings) { timings[0]=bounds.indexing_s; timings[1]=bounds.contacts_s; timings[2]=bounds.stitch_s; }
        if (counts) { counts[0]=bounds.elementary_arcs; counts[1]=host.peak_live; counts[2]=device.peak_live; }
        result(rings.data(),bounds.ring_count,points.data(),bounds.vertex_count);
        return 0;
    } catch (const std::exception& exc) {
        if (error_bytes) {
            std::strncpy(error,exc.what(),error_bytes-1);
            error[error_bytes-1]=0;
        }
    }
    return 2;
}
