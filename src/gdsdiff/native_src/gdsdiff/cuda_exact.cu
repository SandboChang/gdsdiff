#include "cuda_exact_context.cuh"
#include "cuda_exact_fracture.cuh"
#include "cuda_orthogonal.cuh"
#include "cuda_exact_edge_index.cuh"
#include "cuda_exact_boundary_graph.cuh"
#include "cuda_exact_topology.cuh"
#include "cuda_projected_event_order.cuh"
#include "private_spill_file.hpp"

#include <cooperative_groups.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/unique.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <memory>
#include <map>
#include <memory_resource>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_exact_artifacts.hpp"
#include "cuda_exact_workspace.hpp"

namespace gdsdiff::cuda_exact {

struct SweepTask {
    Point origin;
    unsigned first;
    unsigned mid;
    unsigned end;
    unsigned kind;
    ClipType operation;
};

__global__ void make_sweep_refs(const Point* points, const unsigned* offsets,
                                unsigned count, PathRef* refs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) refs[i] = {points + offsets[i], offsets[i + 1] - offsets[i]};
}

__device__ __noinline__ void prepare_sweep(const PathRef* paths, SweepTask task, Workspace& workspace,
                      Clipper& clipper, bool reverse, const unsigned* minima_offsets = nullptr,
                      const unsigned* minima_ranks = nullptr) {
    Path scratch(workspace);
    const unsigned subject_start = reverse ? task.mid : task.first;
    const unsigned subject_end = reverse ? task.end : task.mid;
    const unsigned clip_start = reverse ? task.first : task.mid;
    const unsigned clip_end = reverse ? task.mid : task.end;
    // The GDSTK Python binding appends sequence operands in reverse order.
    // Equal-Y Clipper events can otherwise round differently.
    const auto add = [&](unsigned i, PolyType type) {
        const auto first = clipper.minima_count();
        add_polygon(workspace, clipper, scratch, paths[i], task.origin, type);
        if (minima_offsets && workspace.ok())
            clipper.rank_minima(first, minima_ranks + minima_offsets[i], minima_offsets[i + 1] - minima_offsets[i]);
    };
    for (unsigned i = subject_end; i > subject_start && workspace.ok();) add(--i, cuda_clipper::ptSubject);
    for (unsigned i = clip_end; i > clip_start && workspace.ok();) add(--i, cuda_clipper::ptClip);
}

__device__ __noinline__ void sweep(const PathRef* paths, SweepTask task, Workspace& workspace,
                      unsigned id, GeometrySink sink, bool reverse = false) {
    Clipper clipper(workspace);
    PolyTree result(workspace);
    prepare_sweep(paths, task, workspace, clipper, reverse);
    if (workspace.ok() && clipper.Execute(task.operation, result, cuda_clipper::pftNonZero, cuda_clipper::pftNonZero))
        emit_tree(workspace, result, task.origin, id, task.kind, sink);
    else
        workspace.fail(Status::invalid_sweep);
}

__global__ void sweep_groups(const PathRef* paths, const SweepTask* tasks,
                             const size_t* workspace_offsets, unsigned char* workspace_bytes,
                             unsigned count, GeometrySink sink, Status* statuses) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto begin = workspace_offsets[i], end = workspace_offsets[i + 1];
    Workspace workspace{workspace_bytes + begin, end - begin};
    sweep(paths, tasks[i], workspace, i, sink);
    statuses[i] = workspace.status;
}

bool valid_task(SweepTask task, unsigned num_polygons) {
    return task.first <= task.mid && task.mid <= task.end && task.end <= num_polygons &&
           (task.operation == cuda_clipper::ctDifference || task.operation == cuda_clipper::ctIntersection);
}

struct SweepResult {
    GeometryCounts counts;
    GeometryRow* rows;
    Point* points;
};

template<class T>
auto host_array(size_t size) {
    if (size > SIZE_MAX / sizeof(T)) throw std::range_error("host evidence size overflow");
    const auto bytes = size * sizeof(T);
    if (host_budget) host_budget->reserve(bytes);
    auto* data = size ? static_cast<T*>(std::malloc(bytes)) : nullptr;
    if (size && !data) {
        if (host_budget) host_budget->cancel(bytes);
        throw std::bad_alloc();
    }
    if (host_budget) host_budget->allocated(bytes);
    auto free = [bytes](T* pointer) {
        std::free(pointer);
        if (host_budget) host_budget->released(bytes);
    };
    std::unique_ptr<T, decltype(free)> result(data, free);
    return result;
}

class ResidentInput {
    DeviceBuffer<Point> points_;
    DeviceBuffer<std::uint64_t> offsets_;
    DeviceBuffer<unsigned> layers_;
    DeviceBuffer<Box> boxes_;
    DeviceBuffer<unsigned> layer_map_;
    PolygonInput view_;

public:
    struct Destination {
        Point* points;
        std::uint64_t* offsets;
        unsigned* layers;
        Box* boxes;
    };
    ResidentInput(unsigned polygons, std::uint64_t points, const unsigned* layer_map, unsigned layer_count)
        : points_(points), offsets_(std::uint64_t(polygons) + 1), layers_(polygons), boxes_(polygons), layer_map_(layer_count) {
        layer_map_.upload(layer_map, layer_count);
        view_ = {points_.get(), offsets_.get(), layers_.get(), boxes_.get(), layer_map_.get(),
                 polygons, layer_count, points};
    }

    explicit ResidentInput(PolygonInput host)
        : ResidentInput(host.polygon_count, host.point_count, host.layer_map, host.local_layer_count) {
        upload(host, 0, 0);
    }

    void upload(PolygonInput batch, unsigned first_polygon, std::uint64_t first_point) {
        points_.upload(batch.points, batch.point_count, first_point);
        offsets_.upload(batch.offsets, std::uint64_t(batch.polygon_count) + 1, first_polygon);
        layers_.upload(batch.layers, batch.polygon_count, first_polygon);
        boxes_.upload(batch.boxes, batch.polygon_count, first_polygon);
    }

    const PolygonInput& view() const { return view_; }
    Destination destination() const { return {points_.get(), offsets_.get(), layers_.get(), boxes_.get()}; }
};

struct Allowance {
    Box box;
    unsigned layer;
    unsigned directions;  // before=1, after=2
    unsigned whole_layer;
    std::uint64_t halo;
};

struct RecoveryScope {
    Box box;
    std::uint64_t vertices, workspace;
    unsigned records, layer, direction, reason;
};

struct ResidentStats {
    double input_s;
    double inventory_s;
    double context_s;
    double coverage_s;
    double policy_s;
    double gds_s;
    double download_s;
    double cleanup_s;
    std::uint64_t input_bytes;
    unsigned changed_records;
    unsigned hash_collisions;
    unsigned swept_layers;
    unsigned coverage_tasks;
    unsigned coverage_batches;
    unsigned context_groups;
    unsigned context_records;
    unsigned sparse_decline;
    unsigned policy_tasks;
    unsigned holes;
    unsigned invalid_task;
    Status status;
    unsigned orthogonal_groups;
    unsigned diagonal_groups;
    unsigned mixed_diagonal_groups;
    unsigned policy_contained;
    unsigned cleanup_status;
    unsigned sensitive_layers;
    std::uint64_t paired_cells, paired_shapes, proof_batches;
    std::uint64_t replay_bands, replay_identical_bands, replay_largest_vertices, replay_largest_workspace;
    std::uint64_t sparse_declined_groups, sparse_fractional_groups;
    RecoveryScope sparse_witness, replay_failure;
    MemoryStats device_memory;
    MemoryStats host_memory;
    std::uint64_t streamed_directions, replay_largest_edge_pool, replay_largest_topology_reservation;
    std::uint64_t replay_largest_topology_used;
    std::uint64_t dense_parallel_bands;
    double dense_band_wall_s;
    std::uint64_t indexed_contact_vertices;
    std::uint64_t boundary_graph_arcs;
    std::uint64_t routed_inventory_records;
    std::uint64_t projected_groups, projected_declines;
};

struct ResidentResult {
    SweepResult coverage;
    SweepResult policy;
    SweepResult inventory;
    SweepResult gds;
    ResidentStats stats;
};

__global__ void verify_empty_inputs(PolygonInput old, PolygonInput latest, unsigned* invalid) {
    if (!threadIdx.x && !blockIdx.x)
        *invalid = old.polygon_count || latest.polygon_count || old.point_count || latest.point_count ||
                   old.offsets[0] || latest.offsets[0];
}

struct DeviceGeometry {
    DeviceBuffer<GeometryCounts> counts{1};
    DeviceBuffer<GeometryRow> rows;
    DeviceBuffer<Point> points;
    unsigned row_capacity;
    unsigned point_capacity;

    DeviceGeometry(unsigned row_cap, unsigned point_cap) :
        rows(row_cap), points(point_cap), row_capacity(row_cap), point_capacity(point_cap) { counts.clear(1); }

    GeometrySink sink() const { return {counts.get(), rows.get(), points.get(), row_capacity, point_capacity}; }

    GeometryCounts size() const {
        GeometryCounts out{};
        counts.download(&out, 1);
        if (out.rows > row_capacity || out.vertices > point_capacity) throw std::runtime_error("invalid CUDA evidence counts");
        return out;
    }
};

struct GeometryDelete {
    void operator()(SweepResult* result) const {
        const auto bytes = (result->rows ? std::uint64_t(result->counts.rows) * sizeof(GeometryRow) : 0) +
                           (result->points ? std::uint64_t(result->counts.vertices) * sizeof(Point) : 0);
        std::free(result->rows);
        std::free(result->points);
        if (host_budget) host_budget->released(bytes);
    }
};

struct DownloadedGeometry {
    SweepResult result{};
    ~DownloadedGeometry() { GeometryDelete{}(&result); }
    DownloadedGeometry() = default;
    DownloadedGeometry(const DownloadedGeometry&) = delete;
    DownloadedGeometry& operator=(const DownloadedGeometry&) = delete;
    void clear() {
        GeometryDelete{}(&result);
        result = {};
    }
    SweepResult release() {
        const auto value = result;
        result = {};
        return value;
    }

    void download(GeometryCounts counts, const DeviceBuffer<GeometryRow>& rows, const DeviceBuffer<Point>& points) {
        auto out_rows = host_array<GeometryRow>(counts.rows);
        auto out_points = host_array<Point>(counts.vertices);
        rows.download(out_rows.get(), counts.rows);
        points.download(out_points.get(), counts.vertices);
        result = {counts, out_rows.release(), out_points.release()};
    }
};

struct DeferredScope {
    Box box;
    unsigned layer;
};

struct GlobalMinima {
    std::pmr::vector<unsigned> offsets{host_allocator()};
    std::pmr::vector<unsigned> rank[2]{std::pmr::vector<unsigned>(host_allocator()),std::pmr::vector<unsigned>(host_allocator())};
    std::pmr::vector<std::int64_t> ys{host_allocator()};
};

struct DeferredCoverage {
    std::pmr::vector<DeferredScope> pending{host_allocator()};
    DownloadedGeometry settled;
    const GlobalMinima* projection = nullptr;
    const std::pmr::vector<unsigned>* path_ids = nullptr;
    bool prove_closed_band = false;
    bool projected_only = false;
};

struct ActiveForSweep {
    const Record* records;
    const LayerInfo* layers;
    __device__ bool operator()(unsigned index) const {
        const Record& record = records[index];
        const LayerInfo& layer = layers[record.layer];
        return record.path.count >= 3 && (layer.changes || layer.unsplit_sensitive);
    }
};

struct LayerKey {
    const Record* records;
    __device__ std::uint64_t operator()(unsigned index) const {
        return (std::uint64_t(records[index].layer) << 32) | index;
    }
};

__global__ void gather_paths(const Record* records, const std::uint64_t* keys, unsigned count,
                             PathRef* paths, std::uint64_t* lengths) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto path = records[unsigned(keys[i])].path;
        paths[i] = path;
        lengths[i + 1] = path.count;
    }
}

__device__ unsigned lower_key(const std::uint64_t* keys, unsigned count, std::uint64_t key) {
    unsigned lo = 0, hi = count;
    while (lo < hi) {
        const unsigned m = lo + (hi - lo) / 2;
        if (keys[m] < key) lo = m + 1; else hi = m;
    }
    return lo;
}

__global__ void plan_layers(const LayerInfo* layers, unsigned layer_count, const std::uint64_t* keys,
                            unsigned path_count, unsigned before_count, const std::uint64_t* prefixes,
                            SweepTask* tasks, size_t* scratch, unsigned* layer_stat, unsigned* task_stat) {
    const unsigned layer = blockIdx.x * blockDim.x + threadIdx.x;
    if (layer >= layer_count) return;
    const auto rank = std::uint64_t(layer) << 32;
    const unsigned first = lower_key(keys, path_count, rank);
    const unsigned mid = lower_key(keys, path_count, rank | before_count);
    const unsigned end = lower_key(keys, path_count, rank + (1ULL << 32));
    const auto box = layers[layer].box;
    const auto vertices = prefixes[end] - prefixes[first];
    for (unsigned kind = 0; kind < 2; ++kind) {
        tasks[2 * layer + kind] = {{box.x0, box.y0}, first, mid, end, kind, cuda_clipper::ctDifference};
        const bool subject_empty = kind ? mid == end : first == mid;
        scratch[2 * layer + kind + 1] = subject_empty ? 0 : 4096 + 768 * vertices;
        if (!subject_empty) atomicAdd(task_stat, 1u);
    }
    if (first != end) atomicAdd(layer_stat, 1u);
}

__global__ void sweep_layers(const PathRef* paths, const SweepTask* tasks, const size_t* scratch_offsets,
                             unsigned char* bytes, unsigned first, unsigned stop, size_t scratch_base,
                             GeometrySink sink, Status* statuses) {
    const unsigned i = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stop) return;
    const auto task = tasks[i];
    if (task.kind ? task.mid == task.end : task.first == task.mid) {
        statuses[i] = Status::ok;
        return;
    }
    const auto begin = scratch_offsets[i], end = scratch_offsets[i + 1];
    Workspace workspace{bytes + (begin - scratch_base), end - begin};
    sweep(paths, task, workspace, i / 2, sink, task.kind == 1);
    statuses[i] = workspace.status;
}

struct PolicyJob {
    unsigned mask_count;
    bool whole;
    bool orthogonal;
};

__global__ void expand_allowances(Allowance* allowances, unsigned count, unsigned* invalid) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto& allowance = allowances[i];
    if (allowance.whole_layer) return;
    auto& box = allowance.box;
    const auto halo = allowance.halo;
    if (box.x0 >= box.x1 || box.y0 >= box.y1 ||
        halo > std::uint64_t(box.x0) - std::uint64_t(INT64_MIN) ||
        halo > std::uint64_t(box.y0) - std::uint64_t(INT64_MIN) ||
        halo > std::uint64_t(INT64_MAX) - std::uint64_t(box.x1) ||
        halo > std::uint64_t(INT64_MAX) - std::uint64_t(box.y1)) {
        atomicExch(invalid, 1u);
        return;
    }
    box = {std::int64_t(std::uint64_t(box.x0) - halo), std::int64_t(std::uint64_t(box.y0) - halo),
           std::int64_t(std::uint64_t(box.x1) + halo), std::int64_t(std::uint64_t(box.y1) + halo)};
}

__device__ bool mask_applies(const Allowance& allowance, const GeometryRow& row) {
    return allowance.layer == row.task && (allowance.directions & (1u << row.kind));
}

__device__ bool mask_used(const Allowance& allowance, const GeometryRow& row, bool orthogonal) {
    return mask_applies(allowance, row) && (!orthogonal || contact(allowance.box, row.box));
}

__device__ bool contains_box(Box outside, Box inside) {
    return outside.x0 <= inside.x0 && outside.y0 <= inside.y0 && outside.x1 >= inside.x1 && outside.y1 >= inside.y1;
}

__global__ void plan_policy(const GeometryRow* rows, const Point* points, unsigned row_count,
                            const Allowance* allowances, unsigned allowance_count, PolicyJob* jobs,
                            size_t* scratch_sizes, unsigned* policy_stat) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= row_count) return;
    const auto row = rows[i];
    const auto* path = points + row.vertex_offset;
    bool orthogonal = true;
    for (unsigned a = 0, b = row.vertex_count - 1; a < row.vertex_count; b = a++)
        orthogonal &= path[a].x == path[b].x || path[a].y == path[b].y;
    PolicyJob job{0, false, orthogonal};
    for (unsigned j = 0; j < allowance_count; ++j) {
        const auto allowance = allowances[j];
        if (!mask_applies(allowance, row)) continue;
        if (allowance.whole_layer || contains_box(allowance.box, row.box)) {
            if (!allowance.whole_layer) atomicAdd(policy_stat + 1, 1u);
            job.whole = true;
            job.mask_count = 0;
            break;
        }
        if (mask_used(allowance, row, orthogonal)) ++job.mask_count;
    }
    if (job.mask_count) atomicAdd(policy_stat, 1u);
    scratch_sizes[i + 1] = job.mask_count ? 4096 + 768 * (row.vertex_count + 4ull * job.mask_count) : 0;
    jobs[i] = job;
}

__device__ void copy_classification(GeometryRow row, const Point* points, bool expected, GeometrySink sink,
                                    Status& status) {
    unsigned first, slot;
    if (!reserve_geometry(sink, row.vertex_count, slot, first)) {
        status = Status::output_exhausted;
        return;
    }
    if (!sink.rows) return;
    for (unsigned p = 0; p < row.vertex_count; ++p) sink.points[first + p] = points[row.vertex_offset + p];
    row.vertex_offset = first;
    row.kind += expected ? 4 : 2;
    sink.rows[slot] = row;
}

__global__ void classify_rows(const GeometryRow* rows, const Point* points, unsigned first, unsigned stop,
                              const Allowance* allowances, unsigned allowance_count, const PolicyJob* jobs,
                              const size_t* scratch_offsets, size_t base, unsigned char* bytes, GeometrySink sink,
                              Status* statuses) {
    const unsigned id = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= stop) return;
    const auto row = rows[id];
    const auto job = jobs ? jobs[id] : PolicyJob{};
    statuses[id] = Status::ok;
    if (!job.mask_count) {
        if (!job.whole || row.twice_area_low || row.twice_area_high)
            copy_classification(row, points, job.whole, sink, statuses[id]);
        return;
    }
    const auto begin = scratch_offsets[id], end = scratch_offsets[id + 1];
    const Point origin{row.box.x0, row.box.y0};
    for (unsigned expected = 0; expected < 2; ++expected) {
        Workspace workspace{bytes + (begin - base), end - begin};
        Clipper clipper(workspace);
        PolyTree tree(workspace);
        Path path(workspace);
        add_polygon(workspace, clipper, path, {points + row.vertex_offset, row.vertex_count},
                    origin, cuda_clipper::ptSubject);
        for (unsigned j = allowance_count; j && workspace.ok();) {
            const auto mask = allowances[--j];
            if (!mask_used(mask, row, job.orthogonal)) continue;
            const auto box = mask.box;
            const Point vertex[] = {{box.x0, box.y0}, {box.x1, box.y0}, {box.x1, box.y1}, {box.x0, box.y1}};
            add_polygon(workspace, clipper, path, {vertex, 4}, origin, cuda_clipper::ptClip);
        }
        if (workspace.ok() && clipper.Execute(expected ? cuda_clipper::ctIntersection : cuda_clipper::ctDifference,
                                              tree, cuda_clipper::pftNonZero, cuda_clipper::pftNonZero))
            emit_tree(workspace, tree, origin, row.task, row.kind + (expected ? 4 : 2), sink);
        else
            workspace.fail(Status::invalid_sweep);
        if (!workspace.ok()) {
            statuses[id] = workspace.status;
            return;
        }
    }
}

__global__ void normalized_fragments(const GeometryRow* rows, const Point* points, unsigned count,
                                      Point* cleaned, Record* records, unsigned* indices) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto row = rows[i];
    unsigned n = 0;
    const auto first = row.vertex_offset;
    for (unsigned j = 0; j < row.vertex_count; ++j) {
        const auto p = points[first + j];
        if (!n || !same_point(p, cleaned[first + n - 1])) cleaned[first + n++] = p;
    }
    if (n > 1 && same_point(cleaned[first], cleaned[first + n - 1])) --n;
    const PathRef path{cleaned + first, n};
    records[i] = {path, row.box, row.task, canonical_cycle(path), 0};
    indices[i] = i;
}

struct CancelLess {
    const GeometryRow* rows;
    const Record* records;

    __device__ int compare_key(unsigned i, unsigned j) const {
        const auto a = rows[i], b = rows[j];
        if (a.task != b.task) return a.task < b.task ? -1 : 1;
        if (a.twice_area_high != b.twice_area_high) return a.twice_area_high < b.twice_area_high ? -1 : 1;
        if (a.twice_area_low != b.twice_area_low) return a.twice_area_low < b.twice_area_low ? -1 : 1;
        if (const auto order = compare_box(a.box, b.box)) return order;
        return compare_cycles(records[i], records[j]);
    }

    __device__ bool operator()(unsigned i, unsigned j) const {
        if (const auto cmp = compare_key(i, j)) return cmp < 0;
        const auto a = rows[i], b = rows[j];
        return a.kind == b.kind ? i < j : a.kind < b.kind;
    }
};

__global__ void mark_symmetric_rows(CancelLess less, const unsigned* indices, unsigned count, unsigned char* remove) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const unsigned i = indices[id];
    if (id && !less.compare_key(i, indices[id - 1])) return;
    unsigned mid = id, end;
    while (mid < count && !less.rows[indices[mid]].kind && !less.compare_key(i, indices[mid])) ++mid;
    end = mid;
    while (end < count && !less.compare_key(i, indices[end])) ++end;
    const unsigned pairs = min(mid - id, end - mid);
    for (unsigned j = 0; j < pairs; ++j) {
        remove[indices[id + j]] = 1;
        remove[indices[mid + j]] = 1;
    }
}

struct KeepCoverage {
    const unsigned char* remove;
    __device__ bool operator()(unsigned i) const { return !remove[i]; }
};

struct GeometryLess {
    const Point* points;
    bool classified;

    __host__ __device__ bool operator()(const GeometryRow& a, const GeometryRow& b) const {
        return before(a, points + a.vertex_offset, b, points + b.vertex_offset, classified);
    }

    __host__ __device__ static bool before(const GeometryRow& a, const Point* ap,
                                           const GeometryRow& b, const Point* bp, bool classified) {
        if (a.task != b.task) return a.task < b.task;
        if (classified && a.kind != b.kind) return a.kind > b.kind;  // expected, then addition
        if (!classified && a.kind != b.kind) return a.kind < b.kind;
        if (const auto cmp = compare_box(a.box, b.box)) return cmp < 0;
        if (!classified) {
            if (a.twice_area_high != b.twice_area_high) return a.twice_area_high < b.twice_area_high;
            if (a.twice_area_low != b.twice_area_low) return a.twice_area_low < b.twice_area_low;
        }
        for (unsigned i = 0, n = min(a.vertex_count, b.vertex_count); i < n; ++i) {
            const auto x = ap[i], y = bp[i];
            if (!same_point(x, y)) return less_point(x, y);
        }
        return a.vertex_count < b.vertex_count;
    }
};

__global__ void row_lengths(const GeometryRow* rows, unsigned count, unsigned* lengths) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) lengths[i + 1] = rows[i].vertex_count;
}

__global__ void pack_rows(const GeometryRow* rows, const Point* points, const unsigned* offsets,
                           unsigned count, GeometryRow* packed, Point* vertices) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto row = rows[i];
    const unsigned first = offsets[i];
    for (unsigned p = 0; p < row.vertex_count; ++p) vertices[first + p] = points[row.vertex_offset + p];
    row.vertex_offset = first;
    packed[i] = row;
}

std::unique_ptr<DeviceGeometry> pack_geometry(const DeviceGeometry& raw, bool classified, bool cancel) {
    auto count = raw.size();
    if (!count.rows) return std::make_unique<DeviceGeometry>(0, 0);
    DeviceBuffer<GeometryRow> sorted(count.rows);
    if (cancel) {
        DeviceBuffer<Point> cleaned(count.vertices);
        DeviceBuffer<Record> keys(count.rows);
        DeviceBuffer<unsigned> indices(count.rows);
        DeviceBuffer<unsigned char> remove(count.rows);
        remove.clear(count.rows);
        normalized_fragments<<<(count.rows + 255) / 256, 256>>>(raw.rows.get(), raw.points.get(), count.rows,
                                                               cleaned.get(), keys.get(), indices.get());
        const CancelLess order{raw.rows.get(), keys.get()};
        thrust::sort(policy_device(), indices.begin(), indices.begin() + count.rows, order);
        mark_symmetric_rows<<<(count.rows + 255) / 256, 256>>>(order, indices.get(), count.rows, remove.get());
        const auto end = thrust::copy_if(policy_device(), raw.rows.begin(), raw.rows.begin() + count.rows,
                                        thrust::make_counting_iterator(0u), sorted.begin(), KeepCoverage{remove.get()});
        count.rows = unsigned(end - sorted.begin());
    } else {
        thrust::copy(policy_device(), raw.rows.begin(), raw.rows.begin() + count.rows, sorted.begin());
    }
    if (!count.rows) return std::make_unique<DeviceGeometry>(0, 0);
    thrust::sort(policy_device(), sorted.begin(), sorted.begin() + count.rows, GeometryLess{raw.points.get(), classified});
    DeviceBuffer<unsigned> offsets(count.rows + 1);
    offsets.clear(1);
    row_lengths<<<(count.rows + 255) / 256, 256>>>(sorted.get(), count.rows, offsets.get());
    thrust::inclusive_scan(policy_device(), offsets.begin() + 1, offsets.begin() + count.rows + 1, offsets.begin() + 1);
    check(cudaMemcpy(&count.vertices, offsets.get() + count.rows, sizeof(count.vertices), cudaMemcpyDeviceToHost),
          "size final geometry vertices");
    auto packed = std::make_unique<DeviceGeometry>(count.rows, count.vertices);
    pack_rows<<<(count.rows + 255) / 256, 256>>>(sorted.get(), raw.points.get(), offsets.get(), count.rows,
                                               packed->rows.get(), packed->points.get());
    packed->counts.upload(&count, 1);
    return packed;
}

struct FailedStatus {
    __host__ __device__ bool operator()(Status status) const { return status != Status::ok; }
};

void check_sweeps(const DeviceBuffer<Status>& statuses, unsigned count, ResidentStats& stats, const char* stage) {
    const auto first = statuses.begin();
    const auto failed = thrust::find_if(policy_device(), first, first + count, FailedStatus{});
    if (failed == first + count) return;
    stats.invalid_task = unsigned(failed - first);
    check(cudaMemcpy(&stats.status, statuses.get() + stats.invalid_task, sizeof(Status), cudaMemcpyDeviceToHost),
          "read checked sweep diagnostic");
    const char* diagnostic = "invalid sweep";
    switch (stats.status) {
        case Status::workspace_exhausted: diagnostic = "workspace exhausted"; break;
        case Status::coordinate_range: diagnostic = "coordinate range exceeded"; break;
        case Status::hole_link: diagnostic = "unable to link hole"; break;
        case Status::output_exhausted: diagnostic = "output capacity exhausted"; break;
        default: break;
    }
    throw std::runtime_error(std::string(stage) + ", job " + std::to_string(stats.invalid_task) + ": " + diagnostic);
}

unsigned blocks(unsigned count) { return (count + 255) / 256; }

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

size_t available_workspace(std::uint64_t budget) {
    if (device_budget) return size_t(std::min(device_budget->remaining(), budget ? budget : UINT64_MAX));
    size_t free, total;
    check(cudaMemGetInfo(&free, &total), "measure available CUDA workspace");
    return budget ? size_t(std::min<std::uint64_t>(free, budget)) : free;
}

std::uint64_t device_limit(std::uint64_t requested) {
    size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "measure available CUDA memory");
    free -= free / 8;
    return requested ? std::min<std::uint64_t>(free, requested) : free;
}

bool validate_input(PolygonInput input) {
    return input.offsets && (!input.point_count || input.points) &&
           (!input.polygon_count || (input.layers && input.boxes && input.local_layer_count)) &&
           (!input.local_layer_count || input.layer_map) && input.point_count <= INT_MAX &&
           !input.offsets[0] && input.offsets[input.polygon_count] == input.point_count;
}

std::uint64_t input_bytes(const PolygonInput& input) {
    return input.point_count * sizeof(Point) + std::uint64_t(input.polygon_count) *
        (sizeof(std::uint64_t) + sizeof(unsigned) + sizeof(Box)) + sizeof(std::uint64_t) +
        std::uint64_t(input.local_layer_count) * sizeof(unsigned);
}

class ContextTree {
    unsigned count_;
    unsigned leaves_ = 1;
    std::unique_ptr<DeviceBuffer<SpatialNode>> nodes_;
    DeviceBuffer<SpatialRef> refs_;

public:
    explicit ContextTree(unsigned count) : count_(count), refs_(count) {
        while (leaves_ < count_) leaves_ *= 2;
        nodes_ = std::make_unique<DeviceBuffer<SpatialNode>>(2ull * leaves_);
    }

    SpatialRef* refs() const { return refs_.get(); }

    BoxTree view() const { return {nodes_->get(), refs(), leaves_, count_}; }

    void build(const LayerInfo* layers, const Record* records = nullptr) {
        DeviceBuffer<std::uint64_t> keys(count_);
        if (records)
            record_spatial_refs<<<blocks(count_), 256>>>(records, count_, layers, nullptr, keys.get(), refs());
        else
            group_spatial_keys<<<blocks(count_), 256>>>(refs(), count_, layers, keys.get());
        thrust::sort_by_key(policy_device(), keys.begin(), keys.begin() + count_, refs_.begin());
        tree_leaves<<<blocks(leaves_), 256>>>(view(), nodes_->get());
        for (unsigned width = leaves_ / 2; width; width /= 2)
            tree_level<<<blocks(width), 256>>>(nodes_->get(), width);
        check(cudaGetLastError(), "build closed-contact index");
    }
};

struct NeedUnsplit {
    __device__ bool operator()(const LayerInfo& layer) const {
        if (layer.unsplit_sensitive) return true;
        const auto box = layer.box;
        // Reduction requires an exact coordinate and orientation bound;
        // the arrangement itself checks contacts and all retained crossings.
        return layer.changes &&
               (std::uint64_t(box.x1) - std::uint64_t(box.x0) >= (1ull << 30) ||
                std::uint64_t(box.y1) - std::uint64_t(box.y0) >= (1ull << 30));
    }
};

struct SensitiveLayer {
    __device__ bool operator()(const LayerInfo& info) const { return info.unsplit_sensitive != 0; }
};

struct StartsGroup {
    const std::uint64_t* members;
    __device__ bool operator()(unsigned i) const { return !i || (members[i - 1] >> 32) != (members[i] >> 32); }
};

struct GroupSize {
    const Record* records;
    __device__ std::uint64_t operator()(std::uint64_t key) const { return records[unsigned(key)].path.count; }
};

struct OrthogonalJob {
    Box box;
    unsigned layer;
};

__global__ void orthogonal_jobs(const Record* records, const std::uint64_t* members, const unsigned* groups,
                                const std::uint64_t* offsets, unsigned count, OrthogonalJob* jobs,
                                unsigned* polygon_groups, unsigned* offsets32, unsigned* declined) {
    const unsigned g = blockIdx.x;
    const unsigned first = groups[g], end = groups[g + 1];
    const unsigned layer = records[unsigned(members[first])].layer;
    auto box = empty_box();
    for (unsigned i = first + threadIdx.x; i < end; i+=blockDim.x) box = box_union(box, records[unsigned(members[i])].box);
    __shared__ Box spans[64];
    spans[threadIdx.x]=box;
    for(unsigned n=32;n;n/=2) {
        __syncthreads();
        if(threadIdx.x<n) spans[threadIdx.x]=box_union(spans[threadIdx.x],spans[threadIdx.x+n]);
    }
    __syncthreads();
    box=spans[0];
    if (!threadIdx.x) jobs[g] = {box, layer};
    if (!polygon_groups) return;
    if (offsets[end] - offsets[first] > orthogonal_coverage::kGroupVertexLimit ||
        std::uint64_t(box.x1) - std::uint64_t(box.x0) >= orthogonal_coverage::kCoordinateLimit ||
        std::uint64_t(box.y1) - std::uint64_t(box.y0) >= orthogonal_coverage::kCoordinateLimit) {
        if (!threadIdx.x) atomicMax(declined, 1u);
        return;
    }
    for (unsigned i = first + threadIdx.x; i < end; i += blockDim.x) {
        polygon_groups[i] = g;
        offsets32[i] = unsigned(offsets[i]);
    }
    if (g + 1 == count && !threadIdx.x) offsets32[end] = unsigned(offsets[end]);
}

__global__ void pack_orthogonal_points(const Record* records, const std::uint64_t* members, unsigned member_count,
                                       const unsigned* polygon_groups, const unsigned* offsets, const OrthogonalJob* jobs,
                                       unsigned old_count, orthogonal_coverage::Point* points, unsigned char* sides) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= member_count) return;
    const auto source = unsigned(members[i]);
    const auto path = records[source].path;
    const auto bounds = jobs[polygon_groups[i]].box;
    for (unsigned j = 0; j < path.count; ++j)
        points[offsets[i] + j] = {int(path.points[j].x - bounds.x0), int(path.points[j].y - bounds.y0)};
    sides[i] = source >= old_count;
}

struct SweepBatch {
    unsigned first;
    unsigned stop;
    size_t base;
    size_t bytes;
};

std::pmr::vector<SweepBatch> workspace_batches(const DeviceBuffer<size_t>& offsets, unsigned tasks, size_t total,
                                         size_t limit, ResidentStats& stats, const char* stage, size_t target);

template <class Launch>
std::unique_ptr<DeviceGeometry> counted_batches(const DeviceBuffer<size_t>& offsets, unsigned tasks, size_t total,
        std::uint64_t budget, ResidentStats& stats, const char* stage, size_t target, bool coverage, Launch launch,
        GeometryCounts initial_output = {}, const BlockingStreamWait* completion = nullptr,
        const unsigned* count_declined = nullptr) {
    if (!tasks) return std::make_unique<DeviceGeometry>(0, 0);
    DeviceBuffer<Status> statuses(tasks);
    const auto run = [&](GeometrySink sink, bool emit) {
        const auto batches = workspace_batches(offsets, tasks, total, available_workspace(budget), stats, stage, target);
        const auto biggest = std::max_element(batches.begin(), batches.end(),
            [](SweepBatch a, SweepBatch b) { return a.bytes < b.bytes; });
        DeviceBuffer<unsigned char> scratch(biggest->bytes);
        for (auto batch : batches) {
            launch(batch, scratch.get(), sink, statuses.get());
            check(cudaGetLastError(), stage);
            if (emit && coverage) ++stats.coverage_batches;
        }
        if (completion) completion->wait(stage);
        check_sweeps(statuses, tasks, stats, stage);
    };
    if (initial_output.rows && initial_output.vertices) {
        auto first = std::make_unique<DeviceGeometry>(initial_output.rows, initial_output.vertices);
        const unsigned previous_batches = stats.coverage_batches;
        try {
            run(first->sink(), true);
            return first;
        } catch (const std::runtime_error&) {
            // Only a too-small evidence packet can retry the same admitted
            // tasks. The failed output is private and must not be reused.
            if (stats.status != Status::output_exhausted) throw;
            stats.status = Status::ok;
            stats.invalid_task = 0;
            stats.coverage_batches = previous_batches;
        }
    }
    GeometryCounts size{};
    {
        DeviceBuffer<GeometryCounts> counts(1);
        counts.clear(1);
        run({counts.get(), nullptr, nullptr, INT_MAX, INT_MAX}, false);
        if (count_declined) {
            unsigned declined = 0;
            check(cudaMemcpy(&declined,count_declined,sizeof(declined),cudaMemcpyDeviceToHost),"verify count pass");
            if (declined) return {};
        }
        counts.download(&size, 1);
    }
    auto result = std::make_unique<DeviceGeometry>(size.rows, size.vertices);
    run(result->sink(), true);
    const auto actual = result->size();
    if (actual.rows != size.rows || actual.vertices != size.vertices || actual.holes != size.holes)
        throw std::runtime_error(std::string(stage) + ": changed geometry counts during emission");
    return result;
}

__device__ int turn(orthogonal_coverage::Point a, orthogonal_coverage::Point b, orthogonal_coverage::Point c) {
    const auto product = orthogonal_coverage::cross(b.x - a.x, b.y - a.y, c.x - a.x, c.y - a.y);
    return (product > 0) - (product < 0);
}

constexpr unsigned kLocalDiagonalVertices = 8192;
__host__ __device__ constexpr size_t local_diagonal_bytes(unsigned vertices) {
    return 4096 + 768ull * vertices;
}

__global__ void plan_local_diagonals(const Record* records, const std::uint64_t* members, const unsigned* starts,
        const unsigned* offsets, const orthogonal_coverage::Point* points, const unsigned* group_ids,
        const OrthogonalJob* metadata, const LayerInfo* layers, unsigned old_count,
        unsigned group_count, PathRef* paths, SweepTask* tasks, size_t* sizes, unsigned* declined, unsigned* mixed) {
    const unsigned slot = blockIdx.x;
    if (slot >= group_count) return;
    const unsigned group = group_ids[slot], first = starts[group], end = starts[group + 1];
    if (offsets[end] - offsets[first] > kLocalDiagonalVertices) {
        if (!threadIdx.x) atomicExch(declined, 1u);
        return;
    }
    const auto origin = layers[metadata[group].layer].box;
    if (!threadIdx.x) {
        unsigned mid = first;
        while (mid < end && unsigned(members[mid]) < old_count) ++mid;
        const auto bytes = local_diagonal_bytes(offsets[end] - offsets[first]);
        for (unsigned side = 0; side < 2; ++side) {
            tasks[2 * slot + side] = {{origin.x0, origin.y0}, first, mid, end, side, cuda_clipper::ctDifference};
            sizes[2 * slot + side + 1] = (side ? mid < end : first < mid) ? bytes : 0;
        }
        if (first < mid && mid < end) atomicAdd(mixed, 1u);
    }
    // Run a separate pass: the orthogonal arrangement may have exited at
    // the first diagonal before checking the rest of the edge contacts.
    for (unsigned i = first; i < end; ++i) {
        const auto source = unsigned(members[i]);
        const auto record = records[source];
        if (record.orientation_sensitive || record.path.count < 3) {
            if (!threadIdx.x) atomicExch(declined, 1u);
            return;
        }
        if (!threadIdx.x) paths[i] = record.path;
        for (unsigned x = offsets[i] + threadIdx.x; x < offsets[i + 1]; x += blockDim.x) {
            const auto a = points[x], b = points[x + 1 == offsets[i + 1] ? offsets[i] : x + 1];
            for (unsigned j = i; j < end; ++j) {
                for (unsigned y = j == i ? x + 1 : offsets[j]; y < offsets[j + 1]; ++y) {
                    const auto c = points[y], d = points[y + 1 == offsets[j + 1] ? offsets[j] : y + 1];
                    if (turn(a, b, c) * turn(a, b, d) == -1 && turn(c, d, a) * turn(c, d, b) == -1) {
                        atomicExch(declined, 1u);
                        return;
                    }
                }
            }
        }
    }
}

__global__ void sweep_local_diagonals(const PathRef* paths, const SweepTask* tasks, const unsigned* group_ids,
        const size_t* offsets, unsigned char* scratch, unsigned first, unsigned stop, size_t base,
        GeometrySink sink, Status* statuses) {
    const unsigned i = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stop) return;
    statuses[i] = Status::ok;
    if (offsets[i] != offsets[i + 1]) {
        Workspace workspace{scratch + (offsets[i] - base), offsets[i + 1] - offsets[i]};
        sweep(paths, tasks[i], workspace, group_ids[i / 2], sink, tasks[i].kind != 0);
        statuses[i] = workspace.status;
    }
}

struct LineEvent {
    std::int64_t line;
    int dx, dy, position, delta;
    unsigned group;
    bool actual;

    __host__ __device__ bool line_before(const LineEvent& b) const {
        if (group != b.group) return group < b.group;
        if (dx != b.dx) return dx < b.dx;
        if (dy != b.dy) return dy < b.dy;
        return line < b.line;
    }
    __host__ __device__ bool operator<(const LineEvent& b) const {
        if (line_before(b)) return true;
        if (b.line_before(*this)) return false;
        return position < b.position;
    }
};

__device__ void line_events(Point a, Point b, int sign, unsigned group, bool actual, LineEvent* out) {
    int dx = int(b.x - a.x), dy = int(b.y - a.y);
    if (!dx && !dy) {
        out[0] = out[1] = {};
        return;
    }
    const bool reverse = dx < 0 || (!dx && dy < 0);
    if (reverse) {
        cuda_clipper::swap(a, b);
        dx = -dx;
        dy = -dy;
        sign = -sign;
    }
    auto u = dx, v = abs(dy);
    while (v) { const auto r = u % v; u = v; v = r; }
    dx /= u;
    dy /= u;
    const auto line = a.x * dy - a.y * dx;
    out[0] = {line, dx, dy, int(dx ? a.x : a.y), sign, group, actual};
    out[1] = {line, dx, dy, int(dx ? b.x : b.y), -sign, group, actual};
}

__device__ void path_events(PathRef path, Box box, unsigned group, LineEvent* events, unsigned* failed) {
    if (path.count < 3) {
        atomicExch(failed, 1u);
        return;
    }
    orthogonal_coverage::Wide area = 0;
    const auto relative = [&](Point point) {
        return Point{std::int64_t(std::uint64_t(point.x) - std::uint64_t(box.x0)),
                     std::int64_t(std::uint64_t(point.y) - std::uint64_t(box.y0))};
    };
    auto a = relative(path.points[path.count - 1]);
    for (unsigned i = 0; i < path.count; ++i) {
        const auto b = relative(path.points[i]);
        if (b.x < 0 || b.y < 0 || b.x >= orthogonal_coverage::kCoordinateLimit ||
            b.y >= orthogonal_coverage::kCoordinateLimit) {
            atomicExch(failed, 1u);
            return;
        }
        area += orthogonal_coverage::Wide(a.x) * b.y - orthogonal_coverage::Wide(a.y) * b.x;
        a = b;
    }
    if (!area) {
        atomicExch(failed, 1u);
        return;
    }
    const int sign = area > 0 ? 1 : -1;
    for (unsigned i = 0; i < path.count; ++i) {
        const auto b = relative(path.points[i]);
        line_events(a, b, sign, group, true, events + 2ull * i);
        a = b;
    }
}

__global__ void local_source_events(const orthogonal_coverage::Point* points, const unsigned* offsets,
        const unsigned* groups, const unsigned* group_ids, const unsigned char* sides,
        const orthogonal_coverage::Poly* polygons, const orthogonal_coverage::PolyRef* refs,
        const orthogonal_coverage::Box* trees, LineEvent* events, unsigned capacity, unsigned* used,
        unsigned* failed) {
    namespace ortho = orthogonal_coverage;
    const unsigned group = group_ids[blockIdx.x], first = groups[group], last = groups[group + 1];
    const ortho::Index index{refs + first, trees + 4 * first, ortho::leaf_count(last - first)};
    for (unsigned p = first; p < last; ++p) {
        for (unsigned i = offsets[p] + threadIdx.x; i < offsets[p + 1]; i += blockDim.x) {
            const auto a = points[i], b = points[i + 1 == offsets[p + 1] ? offsets[p] : i + 1];
            const auto status = ortho::arrange_edge(a, b, points, offsets, polygons, sides, index, false, true,
                [&](ortho::Point a, ortho::Point b, ortho::Param p, ortho::Param q, int direction, int sense) {
                    int ax, ay, bx, by;
                    const int dx = b.x - a.x, dy = b.y - a.y;
                    if (!ortho::grid_projection(a.x, dx, p, ax) || !ortho::grid_projection(a.y, dy, p, ay) ||
                        !ortho::grid_projection(a.x, dx, q, bx) || !ortho::grid_projection(a.y, dy, q, by))
                        return ortho::kOffGrid;
                    unsigned place = atomicAdd(used, 0);
                    while (place <= capacity && capacity - place >= 2) {
                        const auto prev = atomicCAS(used, place, place + 2);
                        if (prev == place) {
                            if (events) line_events({ax, ay}, {bx, by}, sense, group * 2 + direction, false, events + place);
                            return ortho::kOk;
                        }
                        place = prev;
                    }
                    return ortho::kArcBudget;
                });
            if (status) {
                atomicExch(failed, 1u);
                return;
            }
        }
    }
}

__global__ void local_result_events(GeometryRow* rows, const Point* points, unsigned count,
        const OrthogonalJob* metadata, LineEvent* events, unsigned* failed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto row = rows[i];
    path_events({points + row.vertex_offset, row.vertex_count}, metadata[row.task].box, row.task * 2 + row.kind,
                events + 2ull * row.vertex_offset, failed);
}

__global__ void check_line_events(const LineEvent* events, unsigned count, unsigned* failed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || !events[i].delta || (i && !events[i - 1].line_before(events[i]))) return;
    int expected = 0, actual = 0;
    for (unsigned j = i; j < count && !events[i].line_before(events[j]);) {
        const auto at = events[j].position;
        do {
            (events[j].actual ? actual : expected) += events[j].delta;
            ++j;
        } while (j < count && !events[i].line_before(events[j]) && events[j].position == at);
        if (actual < -1 || actual > 1 || (expected > 0) != (actual > 0) || (expected < 0) != (actual < 0)) {
            atomicExch(failed, 1u);
            return;
        }
    }
    if (expected || actual) atomicExch(failed, 1u);
}

__global__ void append_geometry(GeometrySink destination, const GeometryRow* rows, const Point* points,
        GeometryCounts source, unsigned row_offset, unsigned point_offset, const OrthogonalJob* groups) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < source.rows) {
        auto row = rows[i];
        if (groups) row.task = groups[row.task].layer;
        row.vertex_offset += point_offset;
        destination.rows[row_offset + i] = row;
    }
    if (i < source.vertices) destination.points[point_offset + i] = points[i];
}

__global__ void emit_orthogonal(const unsigned* offsets, const unsigned* groups, unsigned group_count,
                                 const OrthogonalJob* jobs, const orthogonal_coverage::Point* points,
                                 const orthogonal_coverage::Fragment* fragments, const orthogonal_coverage::Group* stats,
                                 GeometrySink sink, Status* statuses) {
    const unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= group_count) return;
    const auto group = stats[g];
    statuses[g] = Status::ok;
    if (group.error) return;
    const auto job = jobs[g];
    const auto start = offsets[groups[g]];
    const unsigned output_row = atomicAdd(&sink.counts->rows, group.fragment_count);
    const unsigned output_point = atomicAdd(&sink.counts->vertices, group.vertex_count);
    if (output_row > sink.row_capacity || group.fragment_count > sink.row_capacity - output_row ||
        output_point > sink.point_capacity || group.vertex_count > sink.point_capacity - output_point) {
        statuses[g] = Status::output_exhausted;
        return;
    }
    unsigned cursor = 0;
    for (unsigned i = 0; i < group.fragment_count; ++i) {
        const auto fragment = fragments[start + i];
        const Box box{fragment.box.x0 + job.box.x0, fragment.box.y0 + job.box.y0,
                      fragment.box.x1 + job.box.x0, fragment.box.y1 + job.box.y0};
        sink.rows[output_row + i] = {box, std::uint64_t(fragment.twice_area), 0, output_point + cursor,
                                     fragment.count, job.layer, unsigned(fragment.direction)};
        cursor += fragment.count;
    }
    for (unsigned i = 0; i < group.vertex_count; ++i) {
        const auto point = points[orthogonal_coverage::kOutputFactor * start + i];
        sink.points[output_point + i] = {point.x + job.box.x0, point.y + job.box.y0};
    }
    if (group.hole_count) atomicAdd(&sink.counts->holes, group.hole_count);
    statuses[g] = Status::ok;
}

bool stitch_boundaries(const unsigned* offsets, const unsigned* groups, unsigned jobs, const orthogonal_coverage::Arc* arcs,
        orthogonal_coverage::Group* states, orthogonal_coverage::Point* loops, orthogonal_coverage::Contour* contours,
        std::uint64_t budget, ResidentStats& stats) {
    using namespace orthogonal_coverage;
    DeviceBuffer<unsigned> starts(jobs+1);
    starts.clear(1);
    count_arc_groups<<<blocks(jobs),256>>>(states,jobs,starts.get());
    thrust::inclusive_scan(policy_device(),starts.begin()+1,starts.begin()+jobs+1,starts.begin()+1);
    unsigned n = 0;
    check(cudaMemcpy(&n,starts.get()+jobs,sizeof(n),cudaMemcpyDeviceToHost),"size boundary graph");
    if (!n) return true;
    // Include spare space for sorting and compaction before mutating any
    // contour state. The elementary arcs can also use the checked tracer.
    if (112ull * n > available_workspace(budget)) return false;
    DeviceBuffer<DirectedArc> edges(n);
    DeviceBuffer<unsigned> next(n), parents(n), incoming(n);
    gather_arcs<<<blocks(n),256>>>(offsets,groups,starts.get(),arcs,n,jobs,edges.get());
    thrust::sort(policy_device(),edges.begin(),edges.begin()+n);
    const auto end = thrust::unique(policy_device(),edges.begin(),edges.begin()+n);
    n = unsigned(end-edges.begin());
    incoming.clear(n);
    graph_successors<<<blocks(n),256>>>(edges.get(),n,next.get(),parents.get(),incoming.get(),states);
    label_arc_cycles<<<blocks(n),256>>>(edges.get(),n,next.get(),parents.get(),states);
    trace_arc_cycles<<<blocks(n),256>>>(edges.get(),next.get(),parents.get(),n,offsets,groups,loops,contours,states);
    check(cudaGetLastError(),"stitch exact boundary graph");
    stats.boundary_graph_arcs += n;
    return true;
}

std::unique_ptr<DeviceGeometry> resolve_sparse_groups(const Record* records, const std::uint64_t* members,
        const unsigned* groups, const std::uint64_t* offsets, unsigned member_count, unsigned jobs, unsigned vertices,
        const LayerInfo* layers, unsigned old_count, std::uint64_t budget, ResidentStats& stats,
        std::pmr::vector<DeferredScope>& pending) {
    using namespace orthogonal_coverage;
    const auto start = Clock::now();
    set_stage(Stage::coverage);
    DeviceBuffer<OrthogonalJob> metadata(jobs);
    DeviceBuffer<unsigned> offsets32(member_count + 1), polygon_groups(member_count), declined(1);
    declined.clear(1);
    orthogonal_jobs<<<jobs, 64>>>(records, members, groups, offsets, jobs, metadata.get(),
                                 polygon_groups.get(), offsets32.get(), declined.get());
    declined.download(&stats.sparse_decline, 1);
    if (stats.sparse_decline) return nullptr;
    std::unique_ptr<DeviceGeometry> orthogonal;
    std::unique_ptr<DeviceBuffer<unsigned>> diagonal_ids;
    std::unique_ptr<DeviceBuffer<PathRef>> paths;
    std::unique_ptr<DeviceBuffer<SweepTask>> tasks;
    std::unique_ptr<DeviceBuffer<size_t>> sizes;
    std::unique_ptr<DeviceBuffer<LineEvent>> expected;
    unsigned diagonal_count = 0, expected_count = 0, mixed_count = 0, orthogonal_count = 0;
    const auto defer_diagonals = [&] {
        std::pmr::vector<unsigned> ids(diagonal_count, host_allocator());
        std::pmr::vector<OrthogonalJob> scopes(jobs, host_allocator());
        diagonal_ids->download(ids.data(), ids.size());
        metadata.download(scopes.data(), jobs);
        for (auto g : ids) pending.push_back({scopes[g].box, scopes[g].layer});
        stats.sparse_decline = 10 + kDiagonal;
        stats.sparse_declined_groups += diagonal_count;
        diagonal_count = expected_count = mixed_count = 0;
    };
    {
        DeviceBuffer<orthogonal_coverage::Point> points(vertices), loops(kArcFactor * vertices), output(kOutputFactor * vertices);
        DeviceBuffer<unsigned char> sides(member_count);
        DeviceBuffer<Poly> polygons(member_count);
        DeviceBuffer<PolyRef> poly_refs(member_count);
        DeviceBuffer<orthogonal_coverage::Box> trees(4ull * member_count);
        DeviceBuffer<Arc> arcs(kArcFactor * vertices);
        DeviceBuffer<int> next(kArcFactor * vertices);
        DeviceBuffer<Contour> contours(vertices);
        DeviceBuffer<Fragment> fragments(vertices);
        DeviceBuffer<Group> statuses(jobs);
        statuses.clear(jobs);
        pack_orthogonal_points<<<blocks(member_count), 256>>>(records, members, member_count, polygon_groups.get(),
                offsets32.get(), metadata.get(), old_count, points.get(), sides.get());
        prepare<<<jobs, 64>>>(points.get(), offsets32.get(), groups, sides.get(), polygons.get(), poly_refs.get(), statuses.get());
        thrust::sort(policy_device(), poly_refs.begin(), poly_refs.begin() + member_count);
        build_index<<<jobs, 64>>>(polygons.get(), poly_refs.get(), groups, statuses.get(), trees.get());
        bool indexed = false, traced = false;
        const bool elementary = available_workspace(budget) >= 320ull * vertices;
        if (vertices >= 65536 && vertices > 24ull * jobs && 144ull * vertices <= available_workspace(budget)) {
            try {
                DeviceBuffer<EdgeLocation> locations(vertices);
                DeviceBuffer<unsigned> order(vertices);
                DeviceBuffer<orthogonal_coverage::Box> edge_trees(4ull * vertices);
                {
                    DeviceBuffer<std::uint64_t> keys(vertices);
                    locate_edges<<<(vertices + 127) / 128, 128>>>(points.get(), offsets32.get(), groups,
                        polygons.get(), trees.get(), statuses.get(), member_count, vertices,
                        locations.get(), keys.get(), order.get());
                    thrust::sort_by_key(policy_device(), keys.begin(), keys.begin() + vertices, order.begin());
                }
                build_edge_index<<<jobs, 128>>>(points.get(), locations.get(), order.get(), offsets32.get(),
                    groups, statuses.get(), edge_trees.get());
                arrange_indexed<<<(vertices + 127) / 128, 128>>>(points.get(), offsets32.get(), groups, sides.get(),
                    polygons.get(), poly_refs.get(), trees.get(), locations.get(), order.get(), edge_trees.get(),
                    vertices, elementary, arcs.get(), statuses.get());
                check(cudaGetLastError(), "launch indexed edge contacts");
                stats.indexed_contact_vertices += vertices;
                indexed = true;
            } catch (const WorkspaceLimit&) {
                // The optional index has not written any coverage before
                // all of its storage and sort scratch have been admitted.
            }
        }
        if (!indexed) arrange<<<(vertices + 127) / 128, 128>>>(points.get(), offsets32.get(), groups, sides.get(),
            polygons.get(), poly_refs.get(), trees.get(), member_count, vertices, false, arcs.get(), statuses.get(), true);
        if (indexed && elementary) {
            try {
                traced = stitch_boundaries(offsets32.get(),groups,jobs,arcs.get(),statuses.get(),
                    loops.get(),contours.get(),budget,stats);
            } catch (const WorkspaceLimit&) {
                // Sort scratch could not be admitted. Use the same arcs.
            }
        }
        if (!traced) trace<<<(jobs + 31) / 32, 32>>>(offsets32.get(), groups, jobs, arcs.get(), next.get(), loops.get(),
                                                    contours.get(), statuses.get());
        resolve<<<(jobs + 31) / 32, 32>>>(offsets32.get(), groups, jobs, loops.get(), contours.get(), output.get(),
                                         fragments.get(), statuses.get());
        check(cudaGetLastError(), "launch exact-on-grid sparse coverage");

        std::pmr::vector<Group> finished(jobs, host_allocator());
        statuses.download(finished.data(), jobs);
        std::pmr::vector<unsigned> diagonals(host_allocator());
        unsigned rows = 0, point_count = 0;
        unsigned declined_group = UINT_MAX;
        for (unsigned g = 0; g < jobs; ++g) {
            const auto result = finished[g];
            if (result.error == kDiagonal) diagonals.push_back(g);
            else if (result.error) {
                if (declined_group == UINT_MAX) declined_group = g;
                ++stats.sparse_declined_groups;
                stats.sparse_fractional_groups += result.error == kFractionalCrossing;
            } else {
                ++orthogonal_count;
                rows += result.fragment_count;
                point_count += result.vertex_count;
            }
        }
        if (declined_group != UINT_MAX) {
            const auto reason = finished[declined_group].error;
            OrthogonalJob job{};
            unsigned range[2]{};
            std::uint64_t point_first = 0, point_end = 0;
            check(cudaMemcpy(&job, metadata.get() + declined_group, sizeof(job), cudaMemcpyDeviceToHost),
                  "read declined group bounds");
            check(cudaMemcpy(range, groups + declined_group, sizeof(range), cudaMemcpyDeviceToHost),
                  "read declined group records");
            check(cudaMemcpy(&point_first, offsets + range[0], sizeof(point_first), cudaMemcpyDeviceToHost),
                  "read declined group start");
            check(cudaMemcpy(&point_end, offsets + range[1], sizeof(point_end), cudaMemcpyDeviceToHost),
                  "read declined group end");
            stats.sparse_witness = {job.box, point_end - point_first, 0, range[1] - range[0], job.layer, UINT_MAX, reason};
            stats.sparse_decline = 10 + reason;
            std::pmr::vector<OrthogonalJob> scopes(jobs, host_allocator());
            metadata.download(scopes.data(), jobs);
            for (unsigned g = 0; g < jobs; ++g)
                if (finished[g].error) pending.push_back({scopes[g].box, scopes[g].layer});
            // The checked diagonal proof below is all-or-nothing. Leave
            // those groups to replay as well, but retain certified orthogonal
            // groups outside the replayed bands.
            diagonals.clear();
        }
        diagonal_count = unsigned(diagonals.size());
        if (diagonal_count) {
            diagonal_ids = std::make_unique<DeviceBuffer<unsigned>>(diagonal_count);
            paths = std::make_unique<DeviceBuffer<PathRef>>(member_count);
            tasks = std::make_unique<DeviceBuffer<SweepTask>>(2u * diagonal_count);
            sizes = std::make_unique<DeviceBuffer<size_t>>(2u * diagonal_count + 1);
            sizes->clear(1);
            diagonal_ids->upload(diagonals.data(), diagonal_count);
            DeviceBuffer<unsigned> counters(2);
            counters.clear(2);
            plan_local_diagonals<<<diagonal_count, 64>>>(records, members, groups, offsets32.get(),
                points.get(), diagonal_ids->get(), metadata.get(), layers, old_count, diagonal_count,
                paths->get(), tasks->get(), sizes->get(), declined.get(), counters.get() + 1);
            unsigned unsafe = 0;
            declined.download(&unsafe, 1);
            if (!unsafe) {
                const auto line_proof = [&](LineEvent* out, unsigned cap) {
                    local_source_events<<<diagonal_count, 64>>>(points.get(), offsets32.get(), groups,
                        diagonal_ids->get(), sides.get(), polygons.get(), poly_refs.get(), trees.get(),
                        out, cap, counters.get(), declined.get());
                    declined.download(&unsafe, 1);
                };
                line_proof(nullptr, INT_MAX);
                unsigned info[2];
                counters.download(info, 2);
                expected_count = info[0];
                mixed_count = info[1];
                if (!unsafe && expected_count) {
                    expected = std::make_unique<DeviceBuffer<LineEvent>>(expected_count);
                    counters.clear(1);
                    line_proof(expected->get(), expected_count);
                }
            }
            if (unsafe) {
                defer_diagonals();
            }
        }
        orthogonal = std::make_unique<DeviceGeometry>(rows, point_count);
        DeviceBuffer<Status> emit_status(jobs);
        emit_orthogonal<<<blocks(jobs), 256>>>(offsets32.get(), groups, jobs, metadata.get(), output.get(),
            fragments.get(), statuses.get(), orthogonal->sink(), emit_status.get());
        check_sweeps(emit_status, jobs, stats, "CUDA coverage emission");
    }
    stats.coverage_batches = 1;
    if (diagonal_count) {
        const auto task_count = 2u * diagonal_count;
        thrust::inclusive_scan(policy_device(), sizes->begin() + 1, sizes->begin() + task_count + 1, sizes->begin() + 1);
        size_t scratch = 0;
        check(cudaMemcpy(&scratch, sizes->get() + task_count, sizeof(scratch), cudaMemcpyDeviceToHost),
              "size local diagonal sweeps");
        // The source proof already counted boundary endpoints. Allow room
        // for bridges and emit directly when the estimate is affordable.
        // Only the usual checked sizing pass handles a too-small estimate.
        const auto room = available_workspace(budget);
        const auto rows_hint = expected_count / 6;
        const auto bytes_hint = std::uint64_t(expected_count) * sizeof(Point) +
            std::uint64_t(rows_hint) * sizeof(GeometryRow) + sizeof(GeometryCounts);
        constexpr auto max_one_batch = local_diagonal_bytes(kLocalDiagonalVertices);
        const auto initial = (bytes_hint <= std::min<std::uint64_t>(4u << 20, room / 16) &&
            std::min(scratch,max_one_batch) <= room - bytes_hint)
                ? GeometryCounts{expected_count, rows_hint, 0} : GeometryCounts{};
        // Wait once for the queued local sweeps instead of spinning on their
        // synchronous status download. Tiny batches do not need an event.
        std::optional<BlockingStreamWait> completion;
        if (scratch >= (1u << 20)) completion.emplace();
        auto diagonal = counted_batches(*sizes, task_count, scratch, budget, stats, "CUDA local diagonal coverage",
            4u << 20, true, [&](SweepBatch batch, unsigned char* work, GeometrySink sink, Status* statuses) {
                sweep_local_diagonals<<<(batch.stop - batch.first + 31) / 32, 32>>>(paths->get(), tasks->get(),
                    diagonal_ids->get(), sizes->get(), work, batch.first, batch.stop, batch.base, sink, statuses);
            }, initial, completion ? &*completion : nullptr);
        const auto a = orthogonal->size(), b = diagonal->size();
        if (std::uint64_t(expected_count) + 2ull * b.vertices > INT_MAX ||
            std::uint64_t(a.vertices) + b.vertices > INT_MAX || std::uint64_t(a.rows) + b.rows > INT_MAX)
            throw std::range_error("CUDA local coverage exceeds packed result range");
        // Compare exact oriented boundaries by segment, not by the chosen
        // fracture/bridge representation or twice-area.
        if (const unsigned events_count = expected_count + 2u * b.vertices; events_count) {
            DeviceBuffer<LineEvent> events(events_count);
            if (expected_count) check(cudaMemcpy(events.get(), expected->get(),
                sizeof(LineEvent) * expected_count, cudaMemcpyDeviceToDevice), "pack proven directional boundaries");
            expected.reset();
            if (b.rows) local_result_events<<<blocks(b.rows), 256>>>(diagonal->rows.get(), diagonal->points.get(),
                 b.rows, metadata.get(), events.get() + expected_count, declined.get());
            unsigned unsafe = 0;
            declined.download(&unsafe, 1);
            if (!unsafe) {
                thrust::sort(policy_device(), events.begin(), events.begin() + events_count);
                check_line_events<<<blocks(events_count), 256>>>(events.get(), events_count, declined.get());
                declined.download(&unsafe, 1);
            }
            if (unsafe) {
                defer_diagonals();
                stats.orthogonal_groups = stats.coverage_tasks = orthogonal_count;
                stats.coverage_s = elapsed(start);
                return orthogonal;
            }
        }
        const GeometryCounts combined{a.vertices + b.vertices, a.rows + b.rows, a.holes + b.holes};
        auto result = std::make_unique<DeviceGeometry>(combined.rows, combined.vertices);
        if (a.vertices) append_geometry<<<blocks(std::max(a.rows, a.vertices)), 256>>>(result->sink(),
            orthogonal->rows.get(), orthogonal->points.get(), a, 0, 0, nullptr);
        if (b.vertices) append_geometry<<<blocks(std::max(b.rows, b.vertices)), 256>>>(result->sink(),
            diagonal->rows.get(), diagonal->points.get(), b, a.rows, a.vertices, metadata.get());
        result->counts.upload(&combined, 1);
        orthogonal = std::move(result);
    }
    stats.orthogonal_groups = orthogonal_count;
    stats.diagonal_groups = diagonal_count;
    stats.mixed_diagonal_groups = mixed_count;
    stats.coverage_tasks = orthogonal_count + diagonal_count;
    stats.coverage_s = elapsed(start);
    return orthogonal;
}

__global__ void group_positions(const unsigned* groups, const std::uint64_t* offsets, unsigned size,
                                std::uint64_t* positions) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) positions[i] = offsets[groups[i]];
}

__global__ void rebase_context(const unsigned* source_groups, const std::uint64_t* source_offsets,
                               unsigned groups, unsigned members, unsigned first_member, std::uint64_t vertex_base,
                               unsigned* starts, std::uint64_t* offsets) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= groups) starts[i] = source_groups[i] - first_member;
    if (i <= members) offsets[i] = source_offsets[i] - vertex_base;
}

std::unique_ptr<DeviceGeometry> resolve_closed_members(const Record* records,
        const DeviceBuffer<std::uint64_t>& members, unsigned member_count, unsigned group_count,
        const DeviceBuffer<LayerInfo>& layers, unsigned old_count, std::uint64_t budget,
        ResidentStats& stats, std::pmr::vector<DeferredScope>& pending, Clock::time_point start, bool entire_band);

std::unique_ptr<DeviceGeometry> compare_sparse(const Record* records, unsigned count, const unsigned* delta,
        unsigned changes, const DeviceBuffer<LayerInfo>& layers, unsigned layer_count, unsigned old_count,
        std::uint64_t budget, ResidentStats& stats, std::pmr::vector<DeferredScope>& pending) {
    using namespace orthogonal_coverage;
    auto start = Clock::now();
    if (layer_count >= 65535 || count >= (1u << 30) ||
        thrust::find_if(policy_device(), layers.begin(), layers.begin() + layer_count, NeedUnsplit{}) != layers.begin() + layer_count) {
        stats.sparse_decline = 3;
        return nullptr;
    }

    ContextTree seed_tree(changes);
    DeviceBuffer<unsigned> parents(changes), roots(changes), reduced_roots(changes);
    seed_refs<<<blocks(changes), 256>>>(records, delta, changes, seed_tree.refs());
    seed_tree.build(layers.get());
    init_parents<<<blocks(changes), 256>>>(parents.get(), changes);
    DeviceBuffer<unsigned> too_dense(1);
    too_dense.clear(1);
    const auto connect = [&](BoxTree tree) {
        connect_boxes<<<blocks(tree.count), 256>>>(tree, parents.get(), too_dense.get());
        unsigned declined = 0;
        if (tree.count > 2048) too_dense.download(&declined,1);
        if (declined) stats.sparse_decline = 1;
        return !declined;
    };
    if (!connect(seed_tree.view())) return nullptr;
    DeviceBuffer<SpatialRef> refs(changes), seed_groups(changes);
    record_box_union_inputs<<<blocks(changes), 256>>>(records, delta, changes, parents.get(), roots.get(), refs.get());
    thrust::sort_by_key(policy_device(), roots.begin(), roots.begin() + changes, refs.begin());
    auto ends = thrust::reduce_by_key(policy_device(), roots.begin(), roots.begin() + changes, refs.begin(),
            reduced_roots.begin(), seed_groups.begin(), thrust::equal_to<unsigned>{}, RefUnion{});
    const unsigned group_count = unsigned(ends.first - reduced_roots.begin());

    std::unique_ptr<DeviceBuffer<std::uint64_t>> members;
    unsigned member_count = 0;
    {
        // Every box touching a surplus group is retained, even point contact.
        // Matched records have identical boxes and thus are kept or omitted in
        // balanced pairs. Expanded groups sharing any box are joined.
        ContextTree expanded(group_count);
        {
            ContextTree full_index(count);
            full_index.build(layers.get(), records);
            expand_context<<<blocks(group_count), 256>>>(full_index.view(), seed_groups.get(), group_count, expanded.refs());
            check(cudaGetLastError(), "expand sparse context bounds");
        }
        expanded.build(layers.get());
        init_parents<<<blocks(group_count), 256>>>(parents.get(), group_count);
        if (!connect(expanded.view())) return nullptr;
        ContextTree lookup(group_count);
        thrust::copy(policy_device(), seed_groups.begin(), seed_groups.begin() + group_count,
                     thrust::device_pointer_cast(lookup.refs()));
        lookup.build(layers.get());
        members = std::make_unique<DeviceBuffer<std::uint64_t>>(count);
        DeviceBuffer<unsigned> invalid(1);
        invalid.clear(1);
        // Assign a record once, no matter how many seed groups it touches.
        pack_context<<<blocks(count), 256>>>(lookup.view(), records, count, parents.get(), members->get(), invalid.get());
        unsigned inconsistent = 0;
        invalid.download(&inconsistent, 1);
        if (inconsistent) throw std::runtime_error("sparse contact membership is inconsistent");
        auto end = thrust::remove(policy_device(), members->begin(), members->begin() + count, UINT64_MAX);
        member_count = unsigned(end - members->begin());
        if (!member_count) {
            stats.sparse_decline = 1;
            return nullptr;
        }
        thrust::sort(policy_device(), members->begin(), end);
    }
    return resolve_closed_members(records, *members, member_count, group_count, layers, old_count, budget,
                                  stats, pending, start, false);
}

std::unique_ptr<DeviceGeometry> resolve_closed_members(const Record* records,
        const DeviceBuffer<std::uint64_t>& members, unsigned member_count, unsigned group_count,
        const DeviceBuffer<LayerInfo>& layers, unsigned old_count, std::uint64_t budget, ResidentStats& stats,
        std::pmr::vector<DeferredScope>& pending, Clock::time_point start, bool entire_band) {
    using namespace orthogonal_coverage;
    const auto ordinals = thrust::make_counting_iterator(0u);
    DeviceBuffer<unsigned> groups(group_count + 1);
    const unsigned jobs = unsigned(thrust::copy_if(policy_device(), ordinals, ordinals + member_count, groups.begin(),
                                                   StartsGroup{members.get()}) - groups.begin());
    check(cudaMemcpy(groups.get() + jobs, &member_count, sizeof(member_count), cudaMemcpyHostToDevice), "finish context manifest");
    DeviceBuffer<std::uint64_t> offsets(member_count + 1);
    offsets.clear(1);
    const auto lengths = thrust::make_transform_iterator(members.begin(), GroupSize{records});
    thrust::inclusive_scan(policy_device(), lengths, lengths + member_count, offsets.begin() + 1);
    std::uint64_t total_vertices = 0;
    check(cudaMemcpy(&total_vertices, offsets.get() + member_count, sizeof(total_vertices), cudaMemcpyDeviceToHost),
          "size orthogonal packing workspace");
    stats.context_groups = jobs;
    stats.context_records = member_count;
    stats.context_s = elapsed(start);
    constexpr std::uint64_t bytes_per_vertex = 420;
    const auto capacity = [&]() {
        return std::min<std::uint64_t>(unsigned(INT_MAX) / kOutputFactor, available_workspace(budget) / bytes_per_vertex);
    };
    if (!total_vertices) {
        stats.sparse_decline = 2;
        return nullptr;
    }
    if (total_vertices <= std::min<std::uint64_t>(capacity(),kGroupVertexLimit))
        return resolve_sparse_groups(records, members.get(), groups.get(), offsets.get(), member_count,
                                     jobs, unsigned(total_vertices), layers.get(), old_count, budget, stats, pending);

    // The already-closed groups are the units of admission. Do not divide
    // a group's contact context or replace it with a spatial crop.
    std::pmr::vector<unsigned> starts(jobs + 1, host_allocator());
    std::pmr::vector<std::uint64_t> positions(jobs + 1, host_allocator());
    std::pmr::vector<OrthogonalJob> extents(jobs,host_allocator());
    groups.download(starts.data(), starts.size());
    {
        DeviceBuffer<std::uint64_t> positions_device(jobs + 1);
        group_positions<<<blocks(jobs + 1), 256>>>(groups.get(), offsets.get(), jobs + 1, positions_device.get());
        positions_device.download(positions.data(), positions.size());
        DeviceBuffer<OrthogonalJob> boxes(jobs);
        orthogonal_jobs<<<jobs,64>>>(records,members.get(),groups.get(),offsets.get(),jobs,boxes.get(),nullptr,nullptr,nullptr);
        boxes.download(extents.data(),jobs);
    }
    std::unique_ptr<DeviceGeometry> complete;
    unsigned orthogonal = 0, diagonal = 0, mixed = 0, batches = 0;
    double coverage_s = 0;
    const auto fits=[&](unsigned g) {
        const auto box=extents[g].box;
        return positions[g+1]-positions[g]<=kGroupVertexLimit &&
            std::uint64_t(box.x1)-std::uint64_t(box.x0)<kCoordinateLimit &&
            std::uint64_t(box.y1)-std::uint64_t(box.y0)<kCoordinateLimit;
    };
    if (entire_band) {
        // A partial proof cannot omit the group's scanbeams from the
        // rounded replay of another group. Decline before packing if any
        // component is known to require whole-band replay.
        const auto limit = capacity();
        for (unsigned g = 0; g < jobs; ++g) if (!fits(g) || positions[g+1] - positions[g] > limit) {
            stats.sparse_decline = 2;
            return nullptr;
        }
    }
    for (unsigned first = 0; first < jobs;) {
        const auto limit = capacity();
        unsigned stop = first;
        while (stop < jobs && fits(stop) && positions[stop + 1] - positions[first] <= limit) ++stop;
        if (stop == first) {
            stats.sparse_decline = 2;
            if (entire_band) return nullptr;
            pending.push_back({extents[first].box,extents[first].layer});
            ++stats.sparse_declined_groups;
            ++first;
            continue;
        }
        const auto member_start = starts[first], count = starts[stop] - member_start;
        std::unique_ptr<DeviceGeometry> chunk;
        ResidentStats stage{};
        {
            DeviceBuffer<unsigned> subgroups(stop - first + 1);
            DeviceBuffer<std::uint64_t> suboffsets(count + 1);
            rebase_context<<<blocks(std::max(stop - first, count) + 1), 256>>>(groups.get() + first,
                offsets.get() + member_start, stop - first, count, member_start, positions[first],
                subgroups.get(), suboffsets.get());
            chunk = resolve_sparse_groups(records, members.get() + member_start, subgroups.get(),
                suboffsets.get(), count, stop - first, unsigned(positions[stop] - positions[first]),
                layers.get(), old_count, budget, stage, pending);
        }
        stats.sparse_declined_groups += stage.sparse_declined_groups;
        stats.sparse_fractional_groups += stage.sparse_fractional_groups;
        stats.indexed_contact_vertices += stage.indexed_contact_vertices;
        stats.boundary_graph_arcs += stage.boundary_graph_arcs;
        if (stage.sparse_witness.reason) stats.sparse_witness = stage.sparse_witness;
        if (stage.sparse_decline) stats.sparse_decline = stage.sparse_decline;
        if (!chunk || (entire_band && !pending.empty())) {
            stats.coverage_s += coverage_s + stage.coverage_s;
            return nullptr;
        }
        orthogonal += stage.orthogonal_groups;
        diagonal += stage.diagonal_groups;
        mixed += stage.mixed_diagonal_groups;
        batches += stage.coverage_batches;
        coverage_s += stage.coverage_s;
        if (!complete) {
            complete = std::move(chunk);
        } else {
            const auto a = complete->size(), b = chunk->size();
            if (std::uint64_t(a.rows) + b.rows > INT_MAX || std::uint64_t(a.vertices) + b.vertices > INT_MAX)
                throw std::range_error("CUDA context output exceeds packed result range");
            const GeometryCounts sum{a.vertices + b.vertices, a.rows + b.rows, a.holes + b.holes};
            auto merged = std::make_unique<DeviceGeometry>(sum.rows, sum.vertices);
            if (a.vertices) append_geometry<<<blocks(std::max(a.rows, a.vertices)), 256>>>(merged->sink(),
                complete->rows.get(), complete->points.get(), a, 0, 0, nullptr);
            if (b.vertices) append_geometry<<<blocks(std::max(b.rows, b.vertices)), 256>>>(merged->sink(),
                chunk->rows.get(), chunk->points.get(), b, a.rows, a.vertices, nullptr);
            merged->counts.upload(&sum, 1);
            complete = std::move(merged);
        }
        first = stop;
    }
    stats.orthogonal_groups = orthogonal;
    stats.diagonal_groups = diagonal;
    stats.mixed_diagonal_groups = mixed;
    stats.coverage_tasks = orthogonal + diagonal;
    stats.coverage_batches = batches;
    stats.coverage_s += coverage_s;
    return complete ? std::move(complete) : std::make_unique<DeviceGeometry>(0,0);
}

__global__ void pack_closed_members(unsigned* parents, unsigned count, std::uint64_t* members) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) members[i] = (std::uint64_t(root_of(parents, i)) << 32) | i;
}

std::unique_ptr<DeviceGeometry> try_projected_groups(const Record* records, const DeviceBuffer<std::uint64_t>& members,
        unsigned count, const DeviceBuffer<LayerInfo>& layers, unsigned old_count, std::uint64_t vertices,
        std::uint64_t budget, ResidentStats& stats, const DeferredCoverage& deferred);

std::unique_ptr<DeviceGeometry> compare_closed_band(const Record* records, unsigned count,
        const DeviceBuffer<LayerInfo>& layers, unsigned old_count, std::uint64_t vertices,
        std::uint64_t budget, ResidentStats& stats, const DeferredCoverage& deferred) {
    const auto available = available_workspace(budget);
    // This is speculative acceleration. Leave room for both completed
    // evidence and the full context, and use replay at tighter budgets.
    if (count < 512 || 512ull * count > available / 2 || 64ull * vertices > available / 2) return {};
    set_stage(Stage::context);
    const auto start = Clock::now();
    DeviceBuffer<std::uint64_t> members(count);
    {
        ContextTree tree(count);
        tree.build(layers.get(), records);
        DeviceBuffer<unsigned> parents(count), declined(1);
        declined.clear(1);
        init_parents<<<blocks(count), 256>>>(parents.get(), count);
        connect_boxes<<<blocks(count), 256>>>(tree.view(), parents.get(), declined.get());
        unsigned dense = 0;
        declined.download(&dense, 1);
        if (dense) {
            stats.sparse_decline = 1;
            stats.context_s += elapsed(start);
            return {};
        }
        pack_closed_members<<<blocks(count), 256>>>(parents.get(), count, members.get());
        thrust::sort(policy_device(), members.begin(), members.begin() + count);
    }
    ResidentStats projection{};
    std::unique_ptr<DeviceGeometry> projected;
    try {
        projected = try_projected_groups(records, members, count, layers, old_count, vertices, budget, projection, deferred);
    } catch (const WorkspaceLimit&) {
        // Workspace is speculative; the checked whole-band route remains.
    } catch (const std::runtime_error&) {
        if (projection.status != Status::workspace_exhausted) throw;
    }
    stats.projected_declines += projection.projected_declines;
    if (projected) {
        stats.projected_groups += projection.projected_groups;
        stats.context_groups += projection.context_groups;
        stats.context_records += projection.context_records;
        stats.context_s += elapsed(start)-projection.context_s;
        stats.coverage_s += projection.context_s;
        stats.coverage_tasks += projection.coverage_tasks;
        stats.coverage_batches += projection.coverage_batches;
        return projected;
    }
    if (deferred.projected_only) return {};
    std::pmr::vector<DeferredScope> pending(host_allocator());
    auto geometry = resolve_closed_members(records, members, count, count, layers, old_count, budget,
                                           stats, pending, start, true);
    if (!pending.empty()) return {};
    return geometry;
}

std::pmr::vector<SweepBatch> workspace_batches(const DeviceBuffer<size_t>& offsets, unsigned tasks, size_t total,
                                         size_t limit, ResidentStats& stats, const char* stage, size_t target) {
    if (total <= std::min(limit, target)) return {{{0, tasks, 0, total}}, host_allocator()};
    // Only allocator sizes cross the host boundary; the paths, sweep order,
    // and completed geometry are unchanged even when launches share an arena.
    std::pmr::vector<size_t> sizes(tasks + 1, host_allocator());
    offsets.download(sizes.data(), sizes.size());
    size_t largest = 0;
    for (unsigned i = 0; i < tasks; ++i) {
        if (sizes[i] > sizes[i + 1]) throw std::range_error("CUDA scratch prefix overflow");
        largest = std::max(largest, sizes[i + 1] - sizes[i]);
    }
    limit = std::min(limit, std::max(largest, target));
    std::pmr::vector<SweepBatch> batches(host_allocator());
    for (unsigned first = 0, stop = 0; first < tasks; first = stop) {
        stop = first;
        while (stop < tasks && sizes[stop + 1] - sizes[first] <= limit) ++stop;
        if (stop == first) {
            stats.status = Status::workspace_exhausted;
            stats.invalid_task = first;
            if (device_budget) device_budget->reject(sizes[first + 1] - sizes[first]);
            throw std::runtime_error(std::string(stage) + ": sweep workspace exceeds device budget (" +
                                     std::to_string(sizes[first + 1] - sizes[first]) + " bytes requested)");
        }
        batches.push_back({first, stop, sizes[first], sizes[stop] - sizes[first]});
    }
    return batches;
}

#include "cuda_exact_replay.hpp"
#include "cuda_exact_projected_groups.hpp"

std::unique_ptr<DeviceGeometry> compare_unsplit(const Record* records, unsigned count, const LayerInfo* layers,
        unsigned layer_count, unsigned before_count, std::uint64_t memory_budget, ResidentStats& stats,
        DeferredCoverage& deferred, const DeviceGeometry* settled) {
    auto start = Clock::now();
    if (!count) return nullptr;
    const auto ordinals = thrust::make_counting_iterator(0u);
    const auto layer_keys = thrust::make_transform_iterator(ordinals, LayerKey{records});
    DeviceBuffer<std::uint64_t> keys(count);
    const auto keys_end = thrust::copy_if(policy_device(), layer_keys, layer_keys + count, ordinals, keys.begin(),
                                           ActiveForSweep{records, layers});
    const unsigned active = unsigned(keys_end - keys.begin());
    if (!active) {
        stats.context_s += elapsed(start);
        return nullptr;
    }
    thrust::sort(policy_device(), keys.begin(), keys.begin() + active);
    DeviceBuffer<PathRef> paths(active);
    DeviceBuffer<std::uint64_t> positions(active + 1);
    positions.clear(1);
    gather_paths<<<blocks(active), 256>>>(records, keys.get(), active, paths.get(), positions.get());
    thrust::inclusive_scan(policy_device(), positions.begin() + 1, positions.begin() + active + 1, positions.begin() + 1);
    const unsigned task_count = 2 * layer_count;
    DeviceBuffer<SweepTask> tasks(task_count);
    DeviceBuffer<size_t> offsets(task_count + 1);
    DeviceBuffer<unsigned> swept_layers(1), swept_tasks(1);
    swept_layers.clear(1);
    swept_tasks.clear(1);
    offsets.clear(1);
    plan_layers<<<blocks(layer_count), 256>>>(layers, layer_count, keys.get(), active, before_count,
        positions.get(), tasks.get(), offsets.get(), swept_layers.get(), swept_tasks.get());
    thrust::inclusive_scan(policy_device(), offsets.begin() + 1, offsets.begin() + task_count + 1, offsets.begin() + 1);
    size_t scratch_bytes = 0;
    check(cudaMemcpy(&scratch_bytes, offsets.get() + task_count, sizeof(scratch_bytes), cudaMemcpyDeviceToHost),
          "size unsplit sweep workspace");
    const auto previous_tasks = stats.coverage_tasks;
    swept_layers.download(&stats.swept_layers, 1);
    swept_tasks.download(&stats.coverage_tasks, 1);
    stats.context_s += elapsed(start);

    if (deferred.projection || !deferred.pending.empty() || scratch_bytes > (4ull << 20) ||
        (active > 1 && scratch_bytes > available_workspace(memory_budget))) {
        stats.coverage_tasks = previous_tasks;
        return compare_replay_bands(records, keys, paths, active, layers, layer_count, before_count,
                                    memory_budget, stats, deferred, settled);
    }

    start = Clock::now();
    auto result = counted_batches(offsets, task_count, scratch_bytes, memory_budget, stats, "CUDA unsplit coverage",
        SIZE_MAX, true, [&](SweepBatch batch, unsigned char* scratch, GeometrySink sink, Status* statuses) {
            sweep_layers<<<(batch.stop - batch.first + 31) / 32, 32>>>(paths.get(), tasks.get(), offsets.get(),
                scratch, batch.first, batch.stop, batch.base, sink, statuses);
        });
    stats.coverage_s += elapsed(start);
    return result;
}

enum class ResidentMode { automatic, inventory, closed_context, unsplit, coverage_only };

__global__ void set_layer_frame(LayerInfo* layers, Box frame) { layers[0].box = frame; }
__global__ void set_proved_layer(LayerInfo* layers, Box frame) { layers[0] = {frame,1,0}; }

bool compare_resident(PolygonInput before, PolygonInput after, unsigned layer_count, const Allowance* allowances,
                      unsigned allowance_count, std::uint64_t memory_budget, bool want_gds, ResidentStats& stats,
                      DownloadedGeometry& coverage, DownloadedGeometry& policy, DownloadedGeometry& inventory,
                      DownloadedGeometry& gds, Clock::time_point& release,
                      ResidentMode mode = ResidentMode::automatic, const Box* frame = nullptr,
                      std::unique_ptr<ResidentInput> old_owner = {}, std::unique_ptr<ResidentInput> latest_owner = {},
                      DeferredCoverage* shared_deferred = nullptr, unsigned* context_surplus = nullptr,
                      bool inventory_references = false) {
    set_stage(Stage::input);
    auto start = Clock::now();
    if (!old_owner) old_owner = std::make_unique<ResidentInput>(before);
    if (!latest_owner) latest_owner = std::make_unique<ResidentInput>(after);
    const auto& old = *old_owner;
    const auto& latest = *latest_owner;
    before = old.view();
    after = latest.view();
    if (std::uint64_t(before.polygon_count) + after.polygon_count > INT_MAX)
        throw std::range_error("CUDA layer polygon count exceeds resident index range");
    stats.input_s = elapsed(start);
    stats.input_bytes = input_bytes(before) + input_bytes(after) + std::uint64_t(allowance_count) * sizeof(Allowance);
    const unsigned count = before.polygon_count + after.polygon_count;
    start = Clock::now();
    set_stage(Stage::inventory);
    DeviceBuffer<Record> records(count);
    DeviceBuffer<LayerInfo> layers(layer_count);
    const bool proved = mode == ResidentMode::coverage_only;
    DeviceBuffer<unsigned> delta(proved ? 0 : count);
    DeviceBuffer<unsigned> delta_count(1), diagnostic(1);
    delta_count.clear(1);
    diagnostic.clear(1);
    // Even an empty or identical comparison dispatches the proof on CUDA.
    init_layers<<<max(1u, blocks(layer_count)), 256>>>(layers.get(), layer_count);
    unsigned changes = 0;
    if (proved) {
        if (!frame || layer_count != 1) throw std::logic_error("missing complete-layer coverage frame");
        set_proved_layer<<<1,1>>>(layers.get(), *frame);
        if (count) prepare_records<<<blocks(count),256>>>(old.view(),latest.view(),records.get(),nullptr,nullptr,
                                                           layers.get(),layer_count,diagnostic.get());
        unsigned bad = 0;
        diagnostic.download(&bad,1);
        if (bad) throw std::runtime_error("invalid normalized coverage buffer");
    } else if (count) {
        DeviceBuffer<std::uint64_t> hashes(count);
        DeviceBuffer<unsigned> indices(count);
        prepare_records<<<blocks(count), 256>>>(old.view(), latest.view(), records.get(), hashes.get(),
                                               indices.get(), layers.get(), layer_count, diagnostic.get());
        unsigned bad = 0;
        diagnostic.download(&bad, 1);
        if (bad) throw std::runtime_error("invalid normalized polygon buffer");
        thrust::stable_sort_by_key(policy_device(), hashes.begin(), hashes.begin() + count, indices.begin());
        detect_hash_collisions<<<blocks(count), 256>>>(records.get(), indices.get(), hashes.get(), count, diagnostic.get());
        diagnostic.download(&stats.hash_collisions, 1);
        if (stats.hash_collisions)
            thrust::sort(policy_device(), indices.begin(), indices.begin() + count, FullKeyLess{records.get()});
        find_surplus<<<blocks(count), 256>>>(records.get(), indices.get(), hashes.get(), count, before.polygon_count,
                                               !stats.hash_collisions, layers.get(), delta.get(), delta_count.get());
        delta_count.download(&changes, 1);
    } else {
        verify_empty_inputs<<<1, 1>>>(old.view(), latest.view(), diagnostic.get());
        unsigned invalid = 0;
        diagnostic.download(&invalid, 1);
        if (invalid) throw std::runtime_error("invalid empty normalized polygon buffers");
    }
    stats.changed_records = changes;
    if (mode == ResidentMode::inventory && layer_count)
        stats.sensitive_layers = unsigned(thrust::count_if(policy_device(), layers.begin(), layers.begin() + layer_count, SensitiveLayer{}));
    if (frame) set_layer_frame<<<1, 1>>>(layers.get(), *frame);

    if (context_surplus) {
        *context_surplus = changes ? unsigned(thrust::count_if(policy_device(), delta.begin(), delta.begin() + changes,
            [rows = records.get()] __device__ (unsigned id) { return rows[id].path.count >= 3; })) : 0;
    }
    // Inventory still references the uploaded records. Only final sorted
    // rows and their full, original vertex sequences are packed for delivery.
    // A closed context checks its surplus count without expanding the proof
    // that was already produced across the complete layer.
    // Keep the same spatial/source order for context groups and their
    // scratch batches; atomic surplus insertion order is not a work order.
    if (changes)
        thrust::sort(policy_device(), delta.begin(), delta.begin() + changes, InventoryLess{records.get(), before.polygon_count});
    const auto deliver = mode == ResidentMode::closed_context ? 0u : changes;
    DeviceBuffer<std::uint64_t> inventory_offsets(deliver && !inventory_references ? deliver + 1 : 0);
    DeviceBuffer<GeometryRow> inventory_rows(deliver);
    GeometryCounts inventory_counts{0, deliver, 0};
    auto inventory_sizes = thrust::make_transform_iterator(delta.begin(), InventorySize{records.get()});
    if (deliver && !inventory_references) {
        inventory_offsets.clear(1);
        thrust::inclusive_scan(policy_device(), inventory_sizes, inventory_sizes + deliver, inventory_offsets.begin() + 1);
        std::uint64_t vertices = 0;
        check(cudaMemcpy(&vertices, inventory_offsets.get() + deliver, sizeof(vertices), cudaMemcpyDeviceToHost),
              "size inventory output");
        if (vertices > INT_MAX) throw std::range_error("CUDA inventory output exceeds packed buffer range");
        inventory_counts.vertices = unsigned(vertices);
    }
    DeviceBuffer<Point> inventory_points(inventory_counts.vertices);
    if (deliver) {
        diagnostic.clear(1);
        emit_inventory<<<blocks(deliver), 256>>>(records.get(), delta.get(), inventory_offsets.get(), deliver,
                                                before.polygon_count, inventory_rows.get(), inventory_points.get(), diagnostic.get());
        unsigned bad = 0;
        diagnostic.download(&bad, 1);
        if (bad) throw std::runtime_error("CUDA inventory area range exceeded");
    }
    stats.inventory_s = elapsed(start);

    std::unique_ptr<DeviceGeometry> first_owner;
    DeferredCoverage local_deferred;
    auto& deferred = shared_deferred ? *shared_deferred : local_deferred;
    set_stage(Stage::context);
    if (proved && deferred.prove_closed_band) {
        ResidentStats attempt{};
        try {
            first_owner = compare_closed_band(records.get(), count, layers, before.polygon_count,
                                              before.point_count + after.point_count, memory_budget, attempt, deferred);
        } catch (const WorkspaceLimit&) {
            attempt.sparse_decline = 2;
        } catch (const std::runtime_error&) {
            if (attempt.status != Status::workspace_exhausted) throw;
            attempt.sparse_decline = 2;
        }
        stats.context_groups += attempt.context_groups;
        stats.context_records += attempt.context_records;
        stats.context_s += attempt.context_s;
        stats.coverage_s += attempt.coverage_s;
        stats.sparse_decline = attempt.sparse_decline;
        stats.sparse_declined_groups += attempt.sparse_declined_groups;
        stats.sparse_fractional_groups += attempt.sparse_fractional_groups;
        stats.indexed_contact_vertices += attempt.indexed_contact_vertices;
        stats.boundary_graph_arcs += attempt.boundary_graph_arcs;
        stats.projected_declines += attempt.projected_declines;
        stats.sparse_witness = attempt.sparse_witness;
        if (first_owner) {
            stats.coverage_tasks += attempt.coverage_tasks;
            stats.coverage_batches += attempt.coverage_batches;
            stats.orthogonal_groups += attempt.orthogonal_groups;
            stats.diagonal_groups += attempt.diagonal_groups;
            stats.mixed_diagonal_groups += attempt.mixed_diagonal_groups;
            stats.projected_groups += attempt.projected_groups;
        }
    } else if (changes && (mode == ResidentMode::closed_context || (mode == ResidentMode::automatic && count >= 32768))) {
        first_owner = compare_sparse(records.get(), count, delta.get(), changes, layers, layer_count,
                                     before.polygon_count, memory_budget, stats, deferred.pending);
        if (!first_owner) deferred.pending.clear();
    }

    if (deferred.projected_only && !first_owner) {
        release = Clock::now();
        return false;
    }
    if (mode == ResidentMode::closed_context && (!first_owner || !deferred.pending.empty())) {
        if (first_owner) {
            set_stage(Stage::download);
            deferred.settled.download(first_owner->size(), first_owner->rows, first_owner->points);
        }
        release = Clock::now();
        return !changes;
    }
    if (mode != ResidentMode::inventory && (!first_owner || !deferred.pending.empty())) {
        set_stage(Stage::coverage);
        if (!first_owner && deferred.settled.result.counts.rows) {
            const auto& s = deferred.settled.result;
            first_owner = std::make_unique<DeviceGeometry>(s.counts.rows, s.counts.vertices);
            first_owner->counts.upload(&s.counts, 1);
            first_owner->rows.upload(s.rows, s.counts.rows);
            first_owner->points.upload(s.points, s.counts.vertices);
        }
        first_owner = compare_unsplit(records.get(), count, layers.get(), layer_count, before.polygon_count,
                                      memory_budget, stats, deferred, first_owner.get());
    }
    set_stage(Stage::download);
    start = Clock::now();
    inventory.download(inventory_counts, inventory_rows, inventory_points);
    stats.download_s = elapsed(start);
    old_owner.reset();
    latest_owner.reset();
    if (!first_owner) {
        release = Clock::now();
        return true;
    }
    set_stage(Stage::coverage);
    const auto coverage_pack_start = Clock::now();
    first_owner = pack_geometry(*first_owner, false, stats.swept_layers != 0);
    stats.coverage_s += elapsed(coverage_pack_start);
    const auto& first = *first_owner;
    const auto raw = first.size();
    stats.holes = raw.holes;

    start = Clock::now();
    set_stage(Stage::policy);
    DeviceBuffer<Allowance> masks(allowance_count);
    masks.upload(allowances, allowance_count);
    if (allowance_count) {
        diagnostic.clear(1);
        expand_allowances<<<blocks(allowance_count), 256>>>(masks.get(), allowance_count, diagnostic.get());
        unsigned bad = 0;
        diagnostic.download(&bad, 1);
        if (bad) throw std::runtime_error("CUDA allowance halo exceeds signed DBU range");
    }
    std::unique_ptr<DeviceGeometry> final_policy;
    if (raw.rows && !allowance_count) {
        DeviceGeometry classified(raw.rows, raw.vertices);
        DeviceBuffer<Status> statuses(raw.rows);
        classify_rows<<<blocks(raw.rows), 256>>>(first.rows.get(), first.points.get(), 0, raw.rows,
            nullptr, 0, nullptr, nullptr, 0, nullptr, classified.sink(), statuses.get());
        check_sweeps(statuses, raw.rows, stats, "CUDA allowances");
        final_policy = pack_geometry(classified, true, false);
    } else if (raw.rows) {
        DeviceBuffer<PolicyJob> jobs(raw.rows);
        DeviceBuffer<size_t> policy_offsets(raw.rows + 1);
        DeviceBuffer<unsigned> policy_tasks(2);
        policy_offsets.clear(1);
        policy_tasks.clear(2);
        plan_policy<<<blocks(raw.rows), 256>>>(first.rows.get(), first.points.get(), raw.rows, masks.get(),
            allowance_count, jobs.get(), policy_offsets.get(), policy_tasks.get());
        thrust::inclusive_scan(policy_device(), policy_offsets.begin() + 1, policy_offsets.begin() + raw.rows + 1,
                               policy_offsets.begin() + 1);
        size_t scratch_bytes = 0;
        check(cudaMemcpy(&scratch_bytes, policy_offsets.get() + raw.rows, sizeof(scratch_bytes), cudaMemcpyDeviceToHost),
              "size policy sweep workspace");
        unsigned policy_counts[2];
        policy_tasks.download(policy_counts, 2);
        stats.policy_tasks = policy_counts[0];
        stats.policy_contained = policy_counts[1];
        auto second = counted_batches(policy_offsets, raw.rows, scratch_bytes, memory_budget, stats,
            "CUDA allowances", 4u << 20, false,
            [&](SweepBatch batch, unsigned char* scratch, GeometrySink sink, Status* statuses) {
                classify_rows<<<(batch.stop - batch.first + 31) / 32, 32>>>(first.rows.get(), first.points.get(),
                    batch.first, batch.stop, masks.get(), allowance_count, jobs.get(), policy_offsets.get(),
                    batch.base, scratch, sink, statuses);
            });
        final_policy = pack_geometry(*second, true, false);
    } else {
        final_policy = std::make_unique<DeviceGeometry>(0, 0);
    }
    const auto classified = final_policy->size();
    stats.policy_s = elapsed(start);

    std::unique_ptr<DeviceGeometry> gds_geometry;
    start = Clock::now();
    set_stage(Stage::fracture);
    if (want_gds && classified.rows) {
        DeviceBuffer<size_t> offsets(classified.rows + 1);
        offsets.clear(1);
        plan_fracture<<<blocks(classified.rows), 256>>>(final_policy->rows.get(), classified.rows, offsets.get());
        thrust::inclusive_scan(policy_device(), offsets.begin() + 1, offsets.begin() + classified.rows + 1, offsets.begin() + 1);
        size_t scratch_bytes = 0;
        check(cudaMemcpy(&scratch_bytes, offsets.get() + classified.rows, sizeof(scratch_bytes), cudaMemcpyDeviceToHost),
              "size diff GDS fracture workspace");
        auto output = counted_batches(offsets, classified.rows, scratch_bytes, memory_budget, stats,
            "CUDA diff GDS", 4u << 20, false,
            [&](SweepBatch batch, unsigned char* scratch, GeometrySink sink, Status* statuses) {
                fracture_gds<<<(batch.stop - batch.first + 31) / 32, 32>>>(final_policy->rows.get(), final_policy->points.get(),
                    batch.first, batch.stop, offsets.get(), batch.base, scratch, sink, statuses);
            });
        gds_geometry = pack_geometry(*output, true, false);
        stats.gds_s = elapsed(start);
    }

    start = Clock::now();
    set_stage(Stage::download);
    coverage.download(raw, first.rows, first.points);
    policy.download(classified, final_policy->rows, final_policy->points);
    if (gds_geometry) gds.download(gds_geometry->size(), gds_geometry->rows, gds_geometry->points);
    stats.download_s += elapsed(start);
    release = Clock::now();
    return true;
}

}  // namespace gdsdiff::cuda_exact

#include "cuda_exact_hierarchy.hpp"
#include "render_inventory_spill.hpp"

using namespace gdsdiff::cuda_exact;

extern "C" {

const char* gds_cuda_exact_last_error() { return last_error.c_str(); }

int gds_cuda_exact_available() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void gds_cuda_exact_release_result(ResidentResult* result) {
    if (!result) return;
    GeometryDelete{}(&result->coverage);
    GeometryDelete{}(&result->policy);
    GeometryDelete{}(&result->inventory);
    GeometryDelete{}(&result->gds);
    *result = {};
}

void gds_cuda_exact_release_files(FileResult* result) {
    if (!result) return;
    if (result->spill_fd_plus_one) close(result->spill_fd_plus_one - 1);
    for (auto fd : result->geometry_fd_plus_one) if (fd) close(fd - 1);
    gds_cuda_exact_release_result(&result->geometry);
    std::free(result->layers);
    std::free(result->old_top);
    std::free(result->new_top);
    *result = {};
}

static int compare_cuda_files(const char* before, const char* after, const char* old_top, const char* new_top,
        const unsigned* layers, unsigned layer_count, const Allowance* masks, unsigned mask_count,
        std::uint64_t memory_budget, std::uint64_t host_limit, unsigned allow_empty, unsigned same_top,
        unsigned want_gds, unsigned standalone, FileResult* result, RationalEvidence* rational) {
    if (!result) return 1;
    *result = {};
    release_error = cudaSuccess;
    auto& stats = result->geometry.stats;
    const auto fail = [&](const std::exception& error, int code) {
        const auto start = Clock::now();
        const auto sync = cudaDeviceSynchronize();
        stats.cleanup_status = unsigned(release_error == cudaSuccess ? sync : release_error);
        stats.cleanup_s = elapsed(start);
        if (stats.device_memory.rejected_bytes || stats.host_memory.rejected_bytes)
            stats.status = Status::workspace_exhausted;
        last_error = error.what();
        return code;
    };
    try {
        if (!before || !after || (layer_count && !layers) || (mask_count && !masks))
            throw std::invalid_argument("invalid bounded CUDA comparison inputs");
        auto planned = std::uint64_t(0);
        std::future<std::uint64_t> device_admission;
        if (rational && standalone && host_limit >= (1536ull<<20)) {
            int current = 0;
            check(cudaGetDevice(&current),"identify CUDA comparison device");
            device_admission = std::async(std::launch::async,[current,memory_budget] {
                check(cudaSetDevice(current),"prepare CUDA comparison device");
                return device_limit(memory_budget);
            });
        } else planned = device_limit(memory_budget);
        MemoryBudget device(stats.device_memory, planned);
        MemoryBudget host(stats.host_memory, host_limit);
        DeviceBudgetScope device_scope(device);
        HostBudgetScope host_scope(host);
        Clock::time_point release;
        compare_files(before, after, old_top, new_top, layers, layer_count, masks, mask_count,
                      allow_empty != 0, same_top != 0, want_gds != 0, standalone != 0, *result, release,rational,device_admission);
        check(release_error, "release CUDA buffers");
        check(cudaDeviceSynchronize(), "check CUDA cleanup");
        stats.cleanup_s = elapsed(release);
        last_error.clear();
        return 0;
    } catch (const hierarchy::Unsupported& error) {
        return fail(error, 2);
    } catch (const std::exception& error) {
        return fail(error, 1);
    }
}

int gds_cuda_exact_files(const char* before, const char* after, const char* old_top, const char* new_top,
        const unsigned* layers, unsigned layer_count, const Allowance* masks, unsigned mask_count,
        std::uint64_t memory_budget, std::uint64_t host_limit, unsigned allow_empty, unsigned same_top,
        unsigned want_gds, unsigned standalone, FileResult* result) {
    return compare_cuda_files(before,after,old_top,new_top,layers,layer_count,masks,mask_count,memory_budget,host_limit,
                              allow_empty,same_top,want_gds,standalone,result,nullptr);
}

int gds_cuda_rational_files(const char* before, const char* after, const char* old_top, const char* new_top,
        const unsigned* layers, unsigned layer_count, const Allowance* masks, unsigned mask_count,
        std::uint64_t memory_budget, std::uint64_t host_limit, unsigned allow_empty, unsigned same_top,
        unsigned standalone, FileResult* result, RationalEvidence* evidence) {
    if (!evidence) return 1;
    *evidence = {};
    return compare_cuda_files(before,after,old_top,new_top,layers,layer_count,masks,mask_count,memory_budget,host_limit,
                              allow_empty,same_top,0,standalone,result,evidence);
}

void gds_cuda_rational_release(RationalEvidence* evidence) {
    if (!evidence) return;
    if (evidence->fd_plus_one) close(evidence->fd_plus_one-1);
    for (const auto& input : evidence->snapshots) if (input.data)
        std::pmr::new_delete_resource()->deallocate(input.data,input.size,alignof(unsigned char));
    *evidence = {};
}

int gds_cuda_exact_write_inventory(const SweepResult* inventory, const unsigned* layer_pairs, unsigned preview,
                                   const char* markdown, const char* sidecar) {
    try {
        if (!inventory || !layer_pairs || !markdown || !sidecar)
            throw std::invalid_argument("invalid packed inventory artifact buffers");
        artifacts::append_inventory(inventory->rows, inventory->points, inventory->counts.rows,
                                    layer_pairs, preview, markdown, sidecar);
        last_error.clear();
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

int gds_cuda_exact_write_spill(int fd, const unsigned* layer_pairs, unsigned preview,
                               const char* markdown, const char* sidecar, unsigned concurrency) {
    try {
        render_spill(fd, layer_pairs, preview, markdown, sidecar, false, concurrency);
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

int gds_cuda_exact_write_coverage_spill(int fd, const unsigned* layer_pairs, const char* sidecar,
                                        unsigned concurrency, unsigned rows) {
    try {
        render_spill(fd, layer_pairs, 0, nullptr, sidecar, true, concurrency, rows);
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

int gds_cuda_rational_write_inventory(int fd, const unsigned* layer_pairs, unsigned preview,
        const char* markdown, const char* sidecar, unsigned concurrency, const RationalInventorySnapshot* snapshots) {
    try {
        render_spill(fd,layer_pairs,preview,markdown,sidecar,false,concurrency,0,true,snapshots);
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

int gds_cuda_exact_index_spill(int fd, unsigned rows, unsigned vertices, unsigned largest, unsigned layers,
                              unsigned classified, EvidenceSpan* spans, EvidencePreview* preview, unsigned preview_count) {
    try {
        return index_geometry_spill(fd, rows, vertices, largest, layers, classified != 0,
                                    spans, preview, preview_count) ? 0 : 2;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

int gds_cuda_exact_diff(const PolygonInput* old, const PolygonInput* latest, unsigned layer_count,
                        const Allowance* allowances, unsigned allowance_count, std::uint64_t memory_budget,
                        unsigned want_gds, unsigned total_budget, std::uint64_t host_limit, ResidentResult* result) {
    if (!result) return 1;
    *result = {};
    release_error = cudaSuccess;
    try {
        if (!old || !latest || !validate_input(*old) || !validate_input(*latest) ||
            std::uint64_t(old->polygon_count) + latest->polygon_count > INT_MAX ||
            layer_count > INT_MAX / 2 || (!allowances && allowance_count)) {
            throw std::invalid_argument("invalid resident CUDA comparison inputs");
        }
        MemoryBudget device(result->stats.device_memory, device_limit(total_budget ? memory_budget : 0));
        MemoryBudget host(result->stats.host_memory, host_limit);
        DeviceBudgetScope device_scope(device);
        HostBudgetScope host_scope(host);
        DownloadedGeometry coverage, policy, inventory, gds;
        Clock::time_point release;
        compare_resident(*old, *latest, layer_count, allowances, allowance_count, memory_budget, want_gds != 0,
                         result->stats, coverage, policy, inventory, gds, release);
        check(release_error, "release CUDA buffers");
        check(cudaDeviceSynchronize(), "check CUDA cleanup");
        result->stats.cleanup_s = elapsed(release);
        result->coverage = coverage.release();
        result->policy = policy.release();
        result->inventory = inventory.release();
        result->gds = gds.release();
        last_error.clear();
        return 0;
    } catch (const std::exception& error) {
        const auto cleanup = Clock::now();
        const auto sync = cudaDeviceSynchronize();
        result->stats.cleanup_status = unsigned(release_error == cudaSuccess ? sync : release_error);
        if (result->stats.device_memory.rejected_bytes || result->stats.host_memory.rejected_bytes)
            result->stats.status = Status::workspace_exhausted;
        result->stats.cleanup_s = elapsed(cleanup);
        last_error = error.what();
        return 1;
    }
}

void gds_cuda_exact_free_sweep(SweepResult* result) {
    if (!result) return;
    std::free(result->rows);
    std::free(result->points);
    *result = {};
}

// Low-level entry point for qualifying the sweep against unsplit CPU tasks.
// The resident comparison uses the same device sweep without this host packing.
int gds_cuda_exact_sweep(const Point* points, unsigned point_count, const unsigned* offsets,
                         unsigned polygon_count, const SweepTask* tasks, unsigned task_count,
                         unsigned workspace_bytes_per_vertex, unsigned point_capacity, unsigned row_capacity,
                         Status* statuses, SweepResult* result) {
    try {
        if (!offsets || !tasks || !task_count || !result || !statuses || (!points && point_count) ||
            offsets[0] || offsets[polygon_count] != point_count || task_count > INT_MAX ||
            row_capacity > INT_MAX || point_capacity > INT_MAX) {
            throw std::invalid_argument("invalid CUDA sweep buffers");
        }
        *result = {};
        std::vector<size_t> workspace_offsets(task_count + 1);
        for (unsigned p = 0; p < polygon_count; ++p) {
            if (offsets[p] > offsets[p + 1] || offsets[p + 1] > point_count)
                throw std::invalid_argument("invalid CUDA sweep polygon offsets");
        }
        for (unsigned i = 0; i < task_count; ++i) {
            if (!valid_task(tasks[i], polygon_count)) throw std::invalid_argument("invalid CUDA sweep task");
            constexpr size_t overhead = 4096;
            const size_t count = offsets[tasks[i].end] - offsets[tasks[i].first];
            const auto budget = (size_t(workspace_bytes_per_vertex) + 15) & ~size_t(15);
            if (workspace_offsets[i] > SIZE_MAX - overhead ||
                (budget && count > (SIZE_MAX - overhead - workspace_offsets[i]) / budget))
                throw std::range_error("CUDA sweep workspace size overflow");
            workspace_offsets[i + 1] = workspace_offsets[i] + overhead + count * budget;
        }

        DeviceBuffer<Point> d_points(point_count), d_output_points(point_capacity);
        DeviceBuffer<GeometryRow> d_rows(row_capacity);
        DeviceBuffer<unsigned> d_offsets(polygon_count + 1);
        DeviceBuffer<SweepTask> d_tasks(task_count);
        DeviceBuffer<PathRef> d_paths(polygon_count);
        DeviceBuffer<size_t> d_workspace_offsets(task_count + 1);
        DeviceBuffer<unsigned char> d_workspace(workspace_offsets.back());
        DeviceBuffer<GeometryCounts> d_counts(1);
        DeviceBuffer<Status> d_statuses(task_count);
        d_points.upload(points, point_count);
        d_offsets.upload(offsets, polygon_count + 1);
        d_tasks.upload(tasks, task_count);
        d_workspace_offsets.upload(workspace_offsets.data(), task_count + 1);
        d_counts.clear(1);

        if (polygon_count)
            make_sweep_refs<<<(polygon_count + 255) / 256, 256>>>(
                d_points.get(), d_offsets.get(), polygon_count, d_paths.get());
        sweep_groups<<<(task_count + 31) / 32, 32>>>(
            d_paths.get(), d_tasks.get(), d_workspace_offsets.get(), d_workspace.get(),
            task_count, {d_counts.get(), d_rows.get(), d_output_points.get(), row_capacity, point_capacity},
            d_statuses.get());
        check(cudaGetLastError(), "launch exact sweep");
        d_statuses.download(statuses, task_count);
        if (std::any_of(statuses, statuses + task_count, [](Status status) { return status != Status::ok; })) {
            last_error.clear();
            return 0;  // No partial geometry escapes a failed batch.
        }
        GeometryCounts counts{};
        d_counts.download(&counts, 1);
        auto rows = host_array<GeometryRow>(counts.rows);
        auto vertices = host_array<Point>(counts.vertices);
        d_rows.download(rows.get(), counts.rows);
        d_output_points.download(vertices.get(), counts.vertices);
        *result = {counts, rows.release(), vertices.release()};
        last_error.clear();
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

}  // extern "C"
