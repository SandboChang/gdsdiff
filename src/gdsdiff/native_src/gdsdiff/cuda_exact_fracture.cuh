#pragma once

#include "cuda_exact_geometry.cuh"

namespace gdsdiff::cuda_exact {

// Match the established diff-GDS writer: geometry is expressed in user
// units, with 1000 GDS database units per user unit and up to 199 vertices.
constexpr std::int64_t kArtifactScale = 1000;
constexpr unsigned kGdsVertexLimit = 199;

__device__ bool gds_encodable(const GeometryRow& row) {
    return row.box.x0 >= INT32_MIN / kArtifactScale && row.box.y0 >= INT32_MIN / kArtifactScale &&
           row.box.x1 <= INT32_MAX / kArtifactScale && row.box.y1 <= INT32_MAX / kArtifactScale;
}

__global__ void plan_fracture(const GeometryRow* rows, unsigned count, size_t* sizes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto row = rows[i];
        sizes[i + 1] = row.vertex_count > kGdsVertexLimit ? 16384 + 2048ull * row.vertex_count : 0;
    }
}

__device__ void write_gds_polygon(Workspace& workspace, GeometrySink sink, GeometryRow row, PathRef polygon,
                                  std::int64_t scale) {
    const unsigned slot = atomicAdd(&sink.counts->rows, 1);
    const unsigned first = atomicAdd(&sink.counts->vertices, polygon.count);
    if (slot >= sink.row_capacity || first > sink.point_capacity || polygon.count > sink.point_capacity - first) {
        workspace.fail(Status::output_exhausted);
        return;
    }
    row.vertex_offset = first;
    row.vertex_count = polygon.count;
    for (unsigned i = 0; i < polygon.count; ++i) {
        const auto p = polygon.points[i];
        sink.points[first + i] = {p.x * scale, p.y * scale};
    }
    sink.rows[slot] = row;
}

struct FractureJob {
    PathRef path;
    unsigned depth;
};

struct CoordinateLess {
    __device__ bool operator()(std::int64_t a, std::int64_t b) const { return a < b; }
};

__device__ void fracture_polygon(Workspace& memory, GeometrySink sink, GeometryRow row, PathRef input) {
    auto* scaled = memory.allocate<Point>(input.count);
    if (!scaled) return;
    for (unsigned i = 0; i < input.count; ++i)
        scaled[i] = {input.points[i].x * kArtifactScale, input.points[i].y * kArtifactScale};
    Vector<FractureJob> stack(memory);
    if (!stack.push_back({{scaled, input.count}, 0})) return;
    auto* coords = memory.allocate<std::int64_t>(input.count);
    if (!coords) return;

    // Sub-slices outlive the individual sweeps, whereas a sweep's edge and
    // join arenas can be reused for every cut of this source fragment.
    Workspace scratch{memory.bytes + memory.capacity / 4, memory.capacity - memory.capacity / 4};
    memory.capacity /= 4;
    while (!stack.empty() && memory.ok()) {
        const auto job = stack[stack.size() - 1];
        stack.pop_back();
        const auto path = job.path;
        if (path.count <= kGdsVertexLimit) {
            write_gds_polygon(memory, sink, row, path, 1);
            continue;
        }
        if (job.depth >= 32 || path.count > input.count) {
            memory.fail(Status::workspace_exhausted);
            return;
        }
        Box box{INT64_MAX, INT64_MAX, INT64_MIN, INT64_MIN};
        for (unsigned i = 0; i < path.count; ++i) {
            const auto p = path.points[i];
            box = {min(box.x0, p.x), min(box.y0, p.y), max(box.x1, p.x), max(box.y1, p.y)};
        }
        const bool x_axis = box.x1 - box.x0 > box.y1 - box.y0;
        for (unsigned i = 0; i < path.count; ++i) coords[i] = x_axis ? path.points[i].x : path.points[i].y;
        cuda_clipper::sort(coords, coords + path.count, CoordinateLess{});
        unsigned first = 0, end = path.count;
        while (first < end && coords[first] == coords[0]) ++first;
        while (first < end && coords[end - 1] == coords[path.count - 1]) --end;
        const unsigned interior = end - first;
        const unsigned cuts = interior ? min(interior, path.count / kGdsVertexLimit) : 1u;
        const double fraction = interior / (cuts + 1.0);
        auto low = coords[0];
        for (unsigned cut = 0; cut <= cuts && memory.ok(); ++cut) {
            const auto high = cut == cuts ? coords[path.count - 1] :
                !interior ? static_cast<std::int64_t>(llround((low + coords[path.count - 1]) * 0.5)) :
                interior == cuts ? coords[first + cut] : coords[first + unsigned((cut + 1) * fraction)];
            if (low == high) continue;
            const auto b = x_axis ? Box{low, box.y0, high, box.y1} : Box{box.x0, low, box.x1, high};
            low = high;
            const Point mask[] = {{b.x0, b.y0}, {b.x1, b.y0}, {b.x1, b.y1}, {b.x0, b.y1}};
            scratch.used = 0;
            Clipper clipper(scratch);
            Path converted(scratch);
            PolyTree solution(scratch);
            add_polygon(scratch, clipper, converted, path, {0, 0}, cuda_clipper::ptSubject);
            add_polygon(scratch, clipper, converted, {mask, 4}, {0, 0}, cuda_clipper::ptClip);
            if (scratch.ok() && !clipper.Execute(cuda_clipper::ctIntersection, solution,
                                                 cuda_clipper::pftNonZero, cuda_clipper::pftNonZero))
                scratch.fail(Status::invalid_sweep);
            for (auto* node = solution.GetFirst(); scratch.ok() && node; node = node->GetNext()) {
                if (node->IsHole()) continue;
                if (!link_holes(scratch, *node)) break;
                const auto& out = node->Contour;
                auto* points = memory.allocate<Point>(out.size());
                if (!points) return;
                for (unsigned i = 0; i < out.size(); ++i) points[i] = {out[i].X, out[i].Y};
                if (!stack.push_back({{points, unsigned(out.size())}, job.depth + 1})) return;
            }
            if (!scratch.ok()) {
                memory.fail(scratch.status);
                return;
            }
        }
    }
}

__global__ void fracture_gds(const GeometryRow* rows, const Point* points, unsigned count, const size_t* offsets,
                             unsigned char* bytes, GeometrySink sink, Status* statuses) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto row = rows[i];
    const auto start = offsets[i], end = offsets[i + 1];
    Workspace workspace{end > start ? bytes + start : nullptr, end - start};
    const PathRef polygon{points + row.vertex_offset, row.vertex_count};
    if (!gds_encodable(row)) {
        workspace.fail(Status::coordinate_range);
    } else if (row.vertex_count <= kGdsVertexLimit) {
        write_gds_polygon(workspace, sink, row, polygon, kArtifactScale);
    } else {
        fracture_polygon(workspace, sink, row, polygon);
    }
    statuses[i] = workspace.status;
}

}  // namespace gdsdiff::cuda_exact
