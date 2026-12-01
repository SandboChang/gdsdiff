#include "cuda_exact_context.cuh"
#include "cuda_exact_fracture.cuh"
#include "cuda_orthogonal.cuh"

#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_exact_artifacts.hpp"

namespace gdsdiff::cuda_exact {
static thread_local std::string last_error;
static thread_local cudaError_t release_error = cudaSuccess;

void check(cudaError_t code, const char* action) {
    if (code != cudaSuccess) throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(code));
}

template <class T>
class DeviceBuffer {
    T* data_ = nullptr;

public:
    explicit DeviceBuffer(size_t size) {
        if (size > SIZE_MAX / sizeof(T)) throw std::range_error("CUDA allocation size overflow");
        if (size) check(cudaMalloc(reinterpret_cast<void**>(&data_), sizeof(T) * size), "allocate device buffer");
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        if (data_) {
            const auto status = cudaFree(data_);
            if (release_error == cudaSuccess) release_error = status;
        }
    }
    T* get() const { return data_; }
    auto begin() const { return thrust::device_pointer_cast(data_); }
    void upload(const T* source, size_t count) const {
        if (count) check(cudaMemcpy(data_, source, count * sizeof(T), cudaMemcpyHostToDevice), "upload device buffer");
    }
    void download(T* destination, size_t count) const {
        if (count) check(cudaMemcpy(destination, data_, count * sizeof(T), cudaMemcpyDeviceToHost), "download device buffer");
    }
    void clear(size_t count) const {
        if (count) check(cudaMemset(data_, 0, count * sizeof(T)), "clear device buffer");
    }
};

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

__device__ __noinline__ void sweep(const PathRef* paths, SweepTask task, Workspace& workspace,
                      unsigned id, GeometrySink sink, bool reverse = false) {
    Clipper clipper(workspace);
    Path scratch(workspace);
    PolyTree result(workspace);
    const unsigned subject_start = reverse ? task.mid : task.first;
    const unsigned subject_end = reverse ? task.end : task.mid;
    const unsigned clip_start = reverse ? task.first : task.mid;
    const unsigned clip_end = reverse ? task.mid : task.end;
    // The GDSTK Python binding appends sequence operands in reverse order.
    // Equal-Y Clipper events can otherwise round differently.
    for (unsigned i = subject_end; i > subject_start && workspace.ok();)
        add_polygon(workspace, clipper, scratch, paths[--i], task.origin, cuda_clipper::ptSubject);
    for (unsigned i = clip_end; i > clip_start && workspace.ok();)
        add_polygon(workspace, clipper, scratch, paths[--i], task.origin, cuda_clipper::ptClip);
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
    std::unique_ptr<T, decltype(&std::free)> result(static_cast<T*>(std::malloc(size * sizeof(T))), &std::free);
    if (size && !result) throw std::bad_alloc();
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
    explicit ResidentInput(PolygonInput host)
        : points_(host.point_count), offsets_(host.polygon_count + 1), layers_(host.polygon_count),
          boxes_(host.polygon_count), layer_map_(host.local_layer_count) {
        points_.upload(host.points, host.point_count);
        offsets_.upload(host.offsets, host.polygon_count + 1);
        layers_.upload(host.layers, host.polygon_count);
        boxes_.upload(host.boxes, host.polygon_count);
        layer_map_.upload(host.layer_map, host.local_layer_count);
        view_ = {points_.get(), offsets_.get(), layers_.get(), boxes_.get(), layer_map_.get(),
                 host.polygon_count, host.local_layer_count, host.point_count};
    }

    const PolygonInput& view() const { return view_; }
};

struct Allowance {
    Box box;
    unsigned layer;
    unsigned directions;  // before=1, after=2
    unsigned whole_layer;
    std::uint64_t halo;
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
        std::free(result->rows);
        std::free(result->points);
    }
};

struct DownloadedGeometry {
    SweepResult result{};
    ~DownloadedGeometry() { GeometryDelete{}(&result); }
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
        if (allowance.whole_layer) {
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
    const unsigned first = atomicAdd(&sink.counts->vertices, row.vertex_count);
    const unsigned slot = atomicAdd(&sink.counts->rows, 1);
    if (first > sink.point_capacity || row.vertex_count > sink.point_capacity - first || slot >= sink.row_capacity) {
        status = Status::output_exhausted;
        return;
    }
    for (unsigned p = 0; p < row.vertex_count; ++p) sink.points[first + p] = points[row.vertex_offset + p];
    row.vertex_offset = first;
    row.kind += expected ? 4 : 2;
    sink.rows[slot] = row;
}

__global__ void classify_rows(const GeometryRow* rows, const Point* points, unsigned row_count,
                              const Allowance* allowances, unsigned allowance_count, const PolicyJob* jobs,
                              const size_t* scratch_offsets, unsigned char* bytes, GeometrySink sink, Status* statuses) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= row_count) return;
    const auto row = rows[id];
    const auto job = jobs[id];
    statuses[id] = Status::ok;
    if (!job.mask_count) {
        if (!job.whole || row.twice_area_low || row.twice_area_high)
            copy_classification(row, points, job.whole, sink, statuses[id]);
        return;
    }
    const auto begin = scratch_offsets[id], end = scratch_offsets[id + 1];
    const Point origin{row.box.x0, row.box.y0};
    for (unsigned expected = 0; expected < 2; ++expected) {
        Workspace workspace{bytes + begin, end - begin};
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

    __device__ bool operator()(const GeometryRow& a, const GeometryRow& b) const {
        if (a.task != b.task) return a.task < b.task;
        if (classified && a.kind != b.kind) return a.kind > b.kind;  // expected, then addition
        if (!classified && a.kind != b.kind) return a.kind < b.kind;
        if (const auto cmp = compare_box(a.box, b.box)) return cmp < 0;
        if (!classified) {
            if (a.twice_area_high != b.twice_area_high) return a.twice_area_high < b.twice_area_high;
            if (a.twice_area_low != b.twice_area_low) return a.twice_area_low < b.twice_area_low;
        }
        for (unsigned i = 0, n = min(a.vertex_count, b.vertex_count); i < n; ++i) {
            const auto x = points[a.vertex_offset + i], y = points[b.vertex_offset + i];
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
        thrust::sort(thrust::device, indices.begin(), indices.begin() + count.rows, order);
        mark_symmetric_rows<<<(count.rows + 255) / 256, 256>>>(order, indices.get(), count.rows, remove.get());
        const auto end = thrust::copy_if(thrust::device, raw.rows.begin(), raw.rows.begin() + count.rows,
                                        thrust::make_counting_iterator(0u), sorted.begin(), KeepCoverage{remove.get()});
        count.rows = unsigned(end - sorted.begin());
    } else {
        thrust::copy(thrust::device, raw.rows.begin(), raw.rows.begin() + count.rows, sorted.begin());
    }
    if (!count.rows) return std::make_unique<DeviceGeometry>(0, 0);
    thrust::sort(thrust::device, sorted.begin(), sorted.begin() + count.rows, GeometryLess{raw.points.get(), classified});
    DeviceBuffer<unsigned> offsets(count.rows + 1);
    offsets.clear(1);
    row_lengths<<<(count.rows + 255) / 256, 256>>>(sorted.get(), count.rows, offsets.get());
    thrust::inclusive_scan(thrust::device, offsets.begin() + 1, offsets.begin() + count.rows + 1, offsets.begin() + 1);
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
    const auto failed = thrust::find_if(thrust::device, first, first + count, FailedStatus{});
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
    size_t free, total;
    check(cudaMemGetInfo(&free, &total), "measure available CUDA workspace");
    return budget ? size_t(std::min<std::uint64_t>(free, budget)) : free;
}

void check_workspace(size_t bytes, std::uint64_t budget, ResidentStats& stats, const char* stage) {
    if (bytes > available_workspace(budget)) {
        stats.status = Status::workspace_exhausted;
        throw std::runtime_error(std::string(stage) + ": device workspace budget exceeded (" +
                                 std::to_string(bytes) + " bytes requested)");
    }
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
        thrust::sort_by_key(thrust::device, keys.begin(), keys.begin() + count_, refs_.begin());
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
    for (unsigned i = first; i < end; ++i) box = box_union(box, records[unsigned(members[i])].box);
    if (offsets[end] - offsets[first] > orthogonal_coverage::kGroupVertexLimit ||
        std::uint64_t(box.x1) - std::uint64_t(box.x0) >= orthogonal_coverage::kCoordinateLimit ||
        std::uint64_t(box.y1) - std::uint64_t(box.y0) >= orthogonal_coverage::kCoordinateLimit) {
        if (!threadIdx.x) atomicMax(declined, 1u);
        return;
    }
    if (!threadIdx.x) jobs[g] = {box, layer};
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

struct OrthogonalFailure {
    __device__ bool operator()(const orthogonal_coverage::Group& group) const { return group.error != 0; }
};

__global__ void emit_orthogonal(const unsigned* offsets, const unsigned* groups, unsigned group_count,
                                 const OrthogonalJob* jobs, const orthogonal_coverage::Point* points,
                                 const orthogonal_coverage::Fragment* fragments, const orthogonal_coverage::Group* stats,
                                 GeometrySink sink, Status* statuses) {
    const unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= group_count) return;
    const auto group = stats[g];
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

std::unique_ptr<DeviceGeometry> compare_sparse(const Record* records, unsigned count, const unsigned* delta,
        unsigned changes, const DeviceBuffer<LayerInfo>& layers, unsigned layer_count, unsigned old_count,
        std::uint64_t budget, ResidentStats& stats) {
    using namespace orthogonal_coverage;
    auto start = Clock::now();
    if (layer_count >= 65535 || count >= (1u << 30) ||
        thrust::find_if(thrust::device, layers.begin(), layers.begin() + layer_count, NeedUnsplit{}) != layers.begin() + layer_count) {
        stats.sparse_decline = 3;
        return nullptr;
    }

    ContextTree seed_tree(changes);
    DeviceBuffer<unsigned> parents(changes), roots(changes), reduced_roots(changes);
    seed_refs<<<blocks(changes), 256>>>(records, delta, changes, seed_tree.refs());
    seed_tree.build(layers.get());
    init_parents<<<blocks(changes), 256>>>(parents.get(), changes);
    connect_boxes<<<blocks(changes), 256>>>(seed_tree.view(), parents.get());
    DeviceBuffer<SpatialRef> refs(changes), seed_groups(changes);
    record_box_union_inputs<<<blocks(changes), 256>>>(records, delta, changes, parents.get(), roots.get(), refs.get());
    thrust::sort_by_key(thrust::device, roots.begin(), roots.begin() + changes, refs.begin());
    auto ends = thrust::reduce_by_key(thrust::device, roots.begin(), roots.begin() + changes, refs.begin(),
            reduced_roots.begin(), seed_groups.begin(), thrust::equal_to<unsigned>{}, RefUnion{});
    const unsigned group_count = unsigned(ends.first - reduced_roots.begin());

    std::unique_ptr<DeviceBuffer<std::uint64_t>> members;
    unsigned member_count = 0;
    {
        // Every box touching a surplus group is retained, even point contact.
        // Matched records have identical boxes and thus are kept or omitted in
        // balanced pairs. Expanded groups sharing any box are joined.
        ContextTree full_index(count), expanded(group_count);
        full_index.build(layers.get(), records);
        DeviceBuffer<std::uint64_t> context_offsets(group_count + 1);
        context_offsets.clear(1);
        count_context<<<blocks(group_count), 256>>>(full_index.view(), seed_groups.get(), group_count, expanded.refs(),
                                                   context_offsets.get());
        thrust::inclusive_scan(thrust::device, context_offsets.begin() + 1, context_offsets.begin() + group_count + 1,
                               context_offsets.begin() + 1);
        std::uint64_t pairs = 0;
        check(cudaMemcpy(&pairs, context_offsets.get() + group_count, sizeof(pairs), cudaMemcpyDeviceToHost), "size contact pairs");
        if (!pairs || pairs > unsigned(INT_MAX) || (budget && pairs > budget / 64)) {
            stats.sparse_decline = 1;
            return nullptr;
        }
        expanded.build(layers.get());
        init_parents<<<blocks(group_count), 256>>>(parents.get(), group_count);
        connect_boxes<<<blocks(group_count), 256>>>(expanded.view(), parents.get());
        members = std::make_unique<DeviceBuffer<std::uint64_t>>(pairs);
        pack_context<<<blocks(group_count), 256>>>(full_index.view(), seed_groups.get(), group_count, parents.get(),
                                                  context_offsets.get(), members->get());
        thrust::sort(thrust::device, members->begin(), members->begin() + pairs);
        auto end = thrust::unique(thrust::device, members->begin(), members->begin() + pairs);
        member_count = unsigned(end - members->begin());
    }
    const auto ordinals = thrust::make_counting_iterator(0u);
    DeviceBuffer<unsigned> groups(group_count + 1);
    const unsigned jobs = unsigned(thrust::copy_if(thrust::device, ordinals, ordinals + member_count, groups.begin(),
                                                   StartsGroup{members->get()}) - groups.begin());
    check(cudaMemcpy(groups.get() + jobs, &member_count, sizeof(member_count), cudaMemcpyHostToDevice), "finish context manifest");
    DeviceBuffer<std::uint64_t> offsets(member_count + 1);
    offsets.clear(1);
    const auto lengths = thrust::make_transform_iterator(members->begin(), GroupSize{records});
    thrust::inclusive_scan(thrust::device, lengths, lengths + member_count, offsets.begin() + 1);
    std::uint64_t total_vertices = 0;
    check(cudaMemcpy(&total_vertices, offsets.get() + member_count, sizeof(total_vertices), cudaMemcpyDeviceToHost),
          "size orthogonal packing workspace");
    stats.context_groups = jobs;
    stats.context_records = member_count;
    stats.context_s = elapsed(start);
    size_t available, device_total;
    check(cudaMemGetInfo(&available, &device_total), "size arrangement arena");
    constexpr std::uint64_t bytes_per_vertex = 420;
    if (!total_vertices || total_vertices > unsigned(INT_MAX) / kOutputFactor ||
        total_vertices > std::min<std::uint64_t>(available, budget ? budget : available) / bytes_per_vertex) {
        stats.sparse_decline = 2;
        return nullptr;
    }
    const unsigned vertices = unsigned(total_vertices);
    start = Clock::now();
    DeviceBuffer<OrthogonalJob> metadata(jobs);
    DeviceBuffer<unsigned> offsets32(member_count + 1), polygon_groups(member_count), declined(1);
    declined.clear(1);
    orthogonal_jobs<<<jobs, 64>>>(records, members->get(), groups.get(), offsets.get(), jobs, metadata.get(),
                                 polygon_groups.get(), offsets32.get(), declined.get());
    declined.download(&stats.sparse_decline, 1);
    if (stats.sparse_decline) return nullptr;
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
    pack_orthogonal_points<<<blocks(member_count), 256>>>(records, members->get(), member_count, polygon_groups.get(),
            offsets32.get(), metadata.get(), old_count, points.get(), sides.get());
    prepare<<<jobs, 64>>>(points.get(), offsets32.get(), groups.get(), sides.get(), polygons.get(), poly_refs.get(), statuses.get());
    thrust::sort(thrust::device, poly_refs.begin(), poly_refs.begin() + member_count);
    build_index<<<jobs, 64>>>(polygons.get(), poly_refs.get(), groups.get(), statuses.get(), trees.get());
    arrange<<<(vertices + 127) / 128, 128>>>(points.get(), offsets32.get(), groups.get(), sides.get(), polygons.get(),
        poly_refs.get(), trees.get(), member_count, vertices, false, arcs.get(), statuses.get(), true);
    trace<<<(jobs + 31) / 32, 32>>>(offsets32.get(), groups.get(), jobs, arcs.get(), next.get(), loops.get(),
                                   contours.get(), statuses.get());
    resolve<<<(jobs + 31) / 32, 32>>>(offsets32.get(), groups.get(), jobs, loops.get(), contours.get(), output.get(),
                                     fragments.get(), statuses.get());
    check(cudaGetLastError(), "launch exact-on-grid sparse coverage");
    const auto failed = thrust::find_if(thrust::device, statuses.begin(), statuses.begin() + jobs, OrthogonalFailure{});
    if (failed != statuses.begin() + jobs) {
        Group row{};
        check(cudaMemcpy(&row, statuses.get() + (failed - statuses.begin()), sizeof(row), cudaMemcpyDeviceToHost),
              "read exact-on-grid proof failure");
        stats.sparse_decline = 10 + row.error;
        stats.coverage_s = elapsed(start);
        return nullptr;
    }
    // Compact the final fragments so they, not the contexts, cross the ABI.
    auto result = std::make_unique<DeviceGeometry>(vertices, kOutputFactor * vertices);
    DeviceBuffer<Status> emit_status(jobs);
    emit_orthogonal<<<blocks(jobs), 256>>>(offsets32.get(), groups.get(), jobs, metadata.get(), output.get(),
        fragments.get(), statuses.get(), result->sink(), emit_status.get());
    check_sweeps(emit_status, jobs, stats, "CUDA coverage emission");
    stats.coverage_tasks = jobs;
    stats.coverage_batches = 1;
    stats.coverage_s = elapsed(start);
    return result;
}

struct SweepBatch {
    unsigned first;
    unsigned stop;
    size_t base;
    size_t bytes;
};

std::vector<SweepBatch> workspace_batches(const DeviceBuffer<size_t>& offsets, unsigned tasks, size_t total,
                                           size_t limit, ResidentStats& stats) {
    if (total <= limit) return {{0, tasks, 0, total}};
    // Only allocator sizes cross the host boundary; the paths, sweep order,
    // and completed geometry are unchanged even when launches share an arena.
    std::vector<size_t> sizes(tasks + 1);
    offsets.download(sizes.data(), sizes.size());
    std::vector<SweepBatch> batches;
    for (unsigned first = 0, stop = 0; first < tasks; first = stop) {
        stop = first;
        while (stop < tasks && sizes[stop + 1] - sizes[first] <= limit) ++stop;
        if (stop == first) {
            stats.status = Status::workspace_exhausted;
            stats.invalid_task = first;
            throw std::runtime_error("CUDA coverage: unsplit sweep workspace exceeds device budget (" +
                                     std::to_string(sizes[first + 1] - sizes[first]) + " bytes requested)");
        }
        batches.push_back({first, stop, sizes[first], sizes[stop] - sizes[first]});
    }
    return batches;
}

std::unique_ptr<DeviceGeometry> compare_unsplit(const Record* records, unsigned count, const LayerInfo* layers,
        unsigned layer_count, unsigned before_count, std::uint64_t memory_budget, ResidentStats& stats) {
    auto start = Clock::now();
    if (!count) return nullptr;
    const auto ordinals = thrust::make_counting_iterator(0u);
    const auto layer_keys = thrust::make_transform_iterator(ordinals, LayerKey{records});
    DeviceBuffer<std::uint64_t> keys(count);
    const auto keys_end = thrust::copy_if(thrust::device, layer_keys, layer_keys + count, ordinals, keys.begin(),
                                           ActiveForSweep{records, layers});
    const unsigned active = unsigned(keys_end - keys.begin());
    if (!active) {
        stats.context_s += elapsed(start);
        return nullptr;
    }
    thrust::sort(thrust::device, keys.begin(), keys.begin() + active);
    DeviceBuffer<PathRef> paths(active);
    DeviceBuffer<std::uint64_t> positions(active + 1);
    positions.clear(1);
    gather_paths<<<blocks(active), 256>>>(records, keys.get(), active, paths.get(), positions.get());
    thrust::inclusive_scan(thrust::device, positions.begin() + 1, positions.begin() + active + 1, positions.begin() + 1);
    const unsigned task_count = 2 * layer_count;
    DeviceBuffer<SweepTask> tasks(task_count);
    DeviceBuffer<size_t> offsets(task_count + 1);
    DeviceBuffer<unsigned> swept_layers(1), swept_tasks(1);
    swept_layers.clear(1);
    swept_tasks.clear(1);
    offsets.clear(1);
    plan_layers<<<blocks(layer_count), 256>>>(layers, layer_count, keys.get(), active, before_count,
        positions.get(), tasks.get(), offsets.get(), swept_layers.get(), swept_tasks.get());
    thrust::inclusive_scan(thrust::device, offsets.begin() + 1, offsets.begin() + task_count + 1, offsets.begin() + 1);
    size_t scratch_bytes = 0;
    check(cudaMemcpy(&scratch_bytes, offsets.get() + task_count, sizeof(scratch_bytes), cudaMemcpyDeviceToHost),
          "size unsplit sweep workspace");
    swept_layers.download(&stats.swept_layers, 1);
    swept_tasks.download(&stats.coverage_tasks, 1);
    stats.context_s += elapsed(start);

    start = Clock::now();
    std::uint64_t vertices = 0;
    check(cudaMemcpy(&vertices, positions.get() + active, sizeof(vertices), cudaMemcpyDeviceToHost),
          "size coverage output");
    auto result = std::make_unique<DeviceGeometry>(unsigned(std::min<std::uint64_t>(INT_MAX, 1024 + vertices)),
        unsigned(std::min<std::uint64_t>(INT_MAX, 1024 + 4 * vertices)));
    const auto batches = workspace_batches(offsets, task_count, scratch_bytes, available_workspace(memory_budget), stats);
    const auto biggest = std::max_element(batches.begin(), batches.end(), [](SweepBatch a, SweepBatch b) { return a.bytes < b.bytes; });
    DeviceBuffer<unsigned char> scratch(biggest->bytes);
    DeviceBuffer<Status> statuses(task_count);
    for (auto batch : batches) {
        sweep_layers<<<(batch.stop - batch.first + 31) / 32, 32>>>(paths.get(), tasks.get(), offsets.get(),
            scratch.get(), batch.first, batch.stop, batch.base, result->sink(), statuses.get());
        check(cudaGetLastError(), "launch unsplit layer sweeps");
        ++stats.coverage_batches;
    }
    check_sweeps(statuses, task_count, stats, "CUDA coverage");
    stats.coverage_s += elapsed(start);
    return result;
}

void compare_resident(PolygonInput before, PolygonInput after, unsigned layer_count, const Allowance* allowances,
                      unsigned allowance_count, std::uint64_t memory_budget, bool want_gds, ResidentStats& stats,
                      DownloadedGeometry& coverage, DownloadedGeometry& policy, DownloadedGeometry& inventory,
                      DownloadedGeometry& gds, Clock::time_point& release) {
    auto start = Clock::now();
    ResidentInput old(before), latest(after);
    DeviceBuffer<Allowance> masks(allowance_count);
    masks.upload(allowances, allowance_count);
    stats.input_s = elapsed(start);
    stats.input_bytes = input_bytes(before) + input_bytes(after) + std::uint64_t(allowance_count) * sizeof(Allowance);
    const unsigned count = before.polygon_count + after.polygon_count;
    start = Clock::now();
    DeviceBuffer<Record> records(count);
    DeviceBuffer<LayerInfo> layers(layer_count);
    DeviceBuffer<unsigned char> seed(count);
    DeviceBuffer<unsigned> delta(count);
    DeviceBuffer<unsigned> delta_count(1), diagnostic(1);
    delta_count.clear(1);
    diagnostic.clear(1);
    seed.clear(count);
    // Even an empty or identical comparison dispatches the proof on CUDA.
    init_layers<<<max(1u, blocks(layer_count)), 256>>>(layers.get(), layer_count);
    unsigned changes = 0;
    if (count) {
        DeviceBuffer<std::uint64_t> hashes(count);
        DeviceBuffer<unsigned> indices(count);
        prepare_records<<<blocks(count), 256>>>(old.view(), latest.view(), records.get(), hashes.get(),
                                               indices.get(), layers.get(), layer_count, diagnostic.get());
        unsigned bad = 0;
        diagnostic.download(&bad, 1);
        if (bad) throw std::runtime_error("invalid normalized polygon buffer");
        thrust::stable_sort_by_key(thrust::device, hashes.begin(), hashes.begin() + count, indices.begin());
        detect_hash_collisions<<<blocks(count), 256>>>(records.get(), indices.get(), hashes.get(), count, diagnostic.get());
        diagnostic.download(&stats.hash_collisions, 1);
        if (stats.hash_collisions)
            thrust::sort(thrust::device, indices.begin(), indices.begin() + count, FullKeyLess{records.get()});
        find_surplus<<<blocks(count), 256>>>(records.get(), indices.get(), hashes.get(), count, before.polygon_count,
                                               !stats.hash_collisions, layers.get(), seed.get(), delta.get(), delta_count.get());
        delta_count.download(&changes, 1);
    } else {
        verify_empty_inputs<<<1, 1>>>(old.view(), latest.view(), diagnostic.get());
        unsigned invalid = 0;
        diagnostic.download(&invalid, 1);
        if (invalid) throw std::runtime_error("invalid empty normalized polygon buffers");
    }
    stats.changed_records = changes;

    // Inventory still references the uploaded records. Only final sorted
    // rows and their full, original vertex sequences are packed for delivery.
    DeviceBuffer<std::uint64_t> inventory_offsets(changes + 1);
    DeviceBuffer<GeometryRow> inventory_rows(changes);
    GeometryCounts inventory_counts{0, changes, 0};
    auto inventory_sizes = thrust::make_transform_iterator(delta.begin(), InventorySize{records.get()});
    if (changes) {
        thrust::sort(thrust::device, delta.begin(), delta.begin() + changes, InventoryLess{records.get(), before.polygon_count});
        inventory_offsets.clear(1);
        thrust::inclusive_scan(thrust::device, inventory_sizes, inventory_sizes + changes, inventory_offsets.begin() + 1);
        std::uint64_t vertices = 0;
        check(cudaMemcpy(&vertices, inventory_offsets.get() + changes, sizeof(vertices), cudaMemcpyDeviceToHost),
              "size inventory output");
        if (vertices > INT_MAX) throw std::range_error("CUDA inventory output exceeds packed buffer range");
        inventory_counts.vertices = unsigned(vertices);
    }
    DeviceBuffer<Point> inventory_points(inventory_counts.vertices);
    if (changes) {
        diagnostic.clear(1);
        emit_inventory<<<blocks(changes), 256>>>(records.get(), delta.get(), inventory_offsets.get(), changes,
                                                before.polygon_count, inventory_rows.get(), inventory_points.get(), diagnostic.get());
        unsigned bad = 0;
        diagnostic.download(&bad, 1);
        if (bad) throw std::runtime_error("CUDA inventory area range exceeded");
    }
    stats.inventory_s = elapsed(start);

    std::unique_ptr<DeviceGeometry> first_owner;
    if (changes && count >= 32768)
        first_owner = compare_sparse(records.get(), count, delta.get(), changes, layers, layer_count,
                                     before.polygon_count, memory_budget, stats);

    if (!first_owner)
        first_owner = compare_unsplit(records.get(), count, layers.get(), layer_count, before.polygon_count, memory_budget, stats);
    if (!first_owner) {
        start = Clock::now();
        inventory.download(inventory_counts, inventory_rows, inventory_points);
        stats.download_s = elapsed(start);
        release = Clock::now();
        return;
    }
    const auto coverage_pack_start = Clock::now();
    first_owner = pack_geometry(*first_owner, false, stats.swept_layers != 0);
    stats.coverage_s += elapsed(coverage_pack_start);
    const auto& first = *first_owner;
    const auto raw = first.size();
    stats.holes = raw.holes;

    start = Clock::now();
    size_t scratch_bytes = 0;
    const unsigned policy_vertex_limit = unsigned(std::min<std::uint64_t>(INT_MAX, 1024ull + 8ull * raw.vertices));
    const unsigned policy_row_limit = unsigned(std::min<std::uint64_t>(INT_MAX, 1024ull + raw.vertices));
    DeviceGeometry second(policy_row_limit, policy_vertex_limit);
    if (allowance_count) {
        diagnostic.clear(1);
        expand_allowances<<<blocks(allowance_count), 256>>>(masks.get(), allowance_count, diagnostic.get());
        unsigned bad = 0;
        diagnostic.download(&bad, 1);
        if (bad) throw std::runtime_error("CUDA allowance halo exceeds signed DBU range");
    }
    if (raw.rows) {
        DeviceBuffer<PolicyJob> jobs(raw.rows);
        DeviceBuffer<size_t> policy_offsets(raw.rows + 1);
        DeviceBuffer<Status> statuses(raw.rows);
        DeviceBuffer<unsigned> policy_tasks(1);
        policy_offsets.clear(1);
        policy_tasks.clear(1);
        plan_policy<<<blocks(raw.rows), 256>>>(first.rows.get(), first.points.get(), raw.rows, masks.get(),
            allowance_count, jobs.get(), policy_offsets.get(), policy_tasks.get());
        thrust::inclusive_scan(thrust::device, policy_offsets.begin() + 1, policy_offsets.begin() + raw.rows + 1,
                               policy_offsets.begin() + 1);
        check(cudaMemcpy(&scratch_bytes, policy_offsets.get() + raw.rows, sizeof(scratch_bytes), cudaMemcpyDeviceToHost),
              "size policy sweep workspace");
        check_workspace(scratch_bytes, memory_budget, stats, "CUDA allowances");
        policy_tasks.download(&stats.policy_tasks, 1);
        DeviceBuffer<unsigned char> scratch(scratch_bytes);
        classify_rows<<<(raw.rows + 31) / 32, 32>>>(first.rows.get(), first.points.get(), raw.rows, masks.get(),
            allowance_count, jobs.get(), policy_offsets.get(), scratch.get(), second.sink(), statuses.get());
        check(cudaGetLastError(), "launch allowance sweeps");
        check_sweeps(statuses, raw.rows, stats, "CUDA allowances");
    }
    auto final_policy = pack_geometry(second, true, false);
    const auto classified = final_policy->size();
    stats.policy_s = elapsed(start);

    std::unique_ptr<DeviceGeometry> gds_geometry;
    start = Clock::now();
    if (want_gds && classified.rows) {
        DeviceBuffer<size_t> offsets(classified.rows + 1);
        offsets.clear(1);
        plan_fracture<<<blocks(classified.rows), 256>>>(final_policy->rows.get(), classified.rows, offsets.get());
        thrust::inclusive_scan(thrust::device, offsets.begin() + 1, offsets.begin() + classified.rows + 1, offsets.begin() + 1);
        check(cudaMemcpy(&scratch_bytes, offsets.get() + classified.rows, sizeof(scratch_bytes), cudaMemcpyDeviceToHost),
              "size diff GDS fracture workspace");
        check_workspace(scratch_bytes, memory_budget, stats, "CUDA diff GDS");
        DeviceBuffer<unsigned char> scratch(scratch_bytes);
        DeviceBuffer<Status> statuses(classified.rows);
        const auto cap = unsigned(std::min<std::uint64_t>(INT_MAX, 1024ull + 8ull * classified.vertices));
        DeviceGeometry output(cap / 3, cap);
        fracture_gds<<<(classified.rows + 31) / 32, 32>>>(final_policy->rows.get(), final_policy->points.get(), classified.rows,
            offsets.get(), scratch.get(), output.sink(), statuses.get());
        check(cudaGetLastError(), "launch diff GDS fracture");
        check_sweeps(statuses, classified.rows, stats, "CUDA diff GDS");
        gds_geometry = pack_geometry(output, true, false);
        stats.gds_s = elapsed(start);
    }

    start = Clock::now();
    coverage.download(raw, first.rows, first.points);
    policy.download(classified, final_policy->rows, final_policy->points);
    inventory.download(inventory_counts, inventory_rows, inventory_points);
    if (gds_geometry) gds.download(gds_geometry->size(), gds_geometry->rows, gds_geometry->points);
    stats.download_s = elapsed(start);
    release = Clock::now();
}

}  // namespace gdsdiff::cuda_exact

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

int gds_cuda_exact_diff(const PolygonInput* old, const PolygonInput* latest, unsigned layer_count,
                        const Allowance* allowances, unsigned allowance_count, std::uint64_t memory_budget,
                        unsigned want_gds, ResidentResult* result) {
    if (!result) return 1;
    *result = {};
    release_error = cudaSuccess;
    try {
        if (!old || !latest || !validate_input(*old) || !validate_input(*latest) ||
            std::uint64_t(old->polygon_count) + latest->polygon_count > INT_MAX ||
            layer_count > INT_MAX / 2 || (!allowances && allowance_count)) {
            throw std::invalid_argument("invalid resident CUDA comparison inputs");
        }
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
        cudaDeviceSynchronize();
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
