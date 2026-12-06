#pragma once

// Included inside the native CUDA exact implementation, after the sweep and
// allocation primitives. A band has a strict Y gap from every other band
// in its layer. No paths are clipped or split to create bands.
struct ReplayRecord {
    Box box;
    unsigned vertices;
};

struct ReplayBand {
    SweepTask task;
    Box box;
    unsigned layer;
    std::uint64_t vertices;
    unsigned first_part, part_count;
    bool replay = true;
};

struct ReplayPart {
    SweepTask task;
    std::uint64_t before_vertices, through_vertices;
};

constexpr unsigned kReplayParts = 16;

__global__ void replay_records(const Record* records, const std::uint64_t* keys, unsigned count,
                               ReplayRecord* output) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto& record = records[unsigned(keys[i])];
        output[i] = {record.box, record.path.count};
    }
}

__global__ void replay_paths(const PathRef* input, const unsigned* order, PathRef* paths, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) paths[i] = input[order[i]];
}

__global__ void replay_identity(const PathRef* paths, const ReplayBand* bands, const ReplayPart* parts, const unsigned* offsets,
                                const unsigned* ranks, unsigned path_count, unsigned char* changed) {
    const auto band = bands[blockIdx.x];
    int distinct = 0;
    int diagonal = 0;
    int different_order = 0;
    for (unsigned k = 0; k < band.part_count && !distinct; ++k) {
        const auto task = parts[band.first_part + k].task;
        const unsigned count = task.mid - task.first;
        if (count != task.end - task.mid) { distinct = 1; break; }
        for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
            const auto a = paths[task.first + i], b = paths[task.mid + i];
            if (a.count != b.count) { distinct = 1; break; }
            for (unsigned j = 0; j < a.count && !distinct; ++j) {
                const auto p = a.points[j], q = a.points[j + 1 == a.count ? 0 : j + 1];
                distinct = !same_point(p, b.points[j]);
                diagonal |= p.x != q.x && p.y != q.y;
            }
            const unsigned p = offsets[task.first + i], q = offsets[task.mid + i];
            const unsigned n = offsets[task.first + i + 1] - p;
            const unsigned reverse = offsets[path_count];
            if (n != offsets[task.mid + i + 1] - q) different_order = 1;
            for (unsigned m = 0; m < n && !different_order; ++m)
                different_order = ranks[p + m] != ranks[reverse + q + m] || ranks[q + m] != ranks[reverse + p + m];
            if (distinct) break;
        }
    }
    const bool same = !__syncthreads_or(distinct);
    const bool orthogonal = !__syncthreads_or(diagonal);
    const bool same_order = !__syncthreads_or(different_order);
    if (same && (orthogonal || same_order) && !threadIdx.x) changed[blockIdx.x] = 0;
}

struct MinimaJob {
    Point origin;
    unsigned point_offset;
    size_t scratch;
    size_t bytes;
};

__global__ void inspect_minima(const PathRef* paths, const MinimaJob* jobs, unsigned count,
        unsigned char* scratch, std::int64_t* events, unsigned* lengths, Status* statuses) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto job = jobs[i];
    Workspace workspace{scratch + job.scratch, job.bytes};
    cuda_clipper::ClipperBase clipper(workspace);
    Path path(workspace);
    add_polygon(workspace, clipper, path, paths[i], job.origin, cuda_clipper::ptSubject);
    if (clipper.minima_count() > paths[i].count) workspace.fail(Status::invalid_sweep);
    if (workspace.ok()) {
        lengths[i] = unsigned(clipper.minima_count());
        for (unsigned m = 0; m < lengths[i]; ++m) events[job.point_offset + m] = clipper.minima_y(m);
    }
    statuses[i] = workspace.status;
}

struct RankedMinimum {
    std::int64_t y;
    unsigned ordinal;
};

void build_replay_ranks(const DeviceBuffer<PathRef>& paths, const std::pmr::vector<unsigned>& order,
        const std::pmr::vector<ReplayRecord>& records, const std::pmr::vector<ReplayBand>& bands,
        const std::pmr::vector<std::uint64_t>& keys, const std::pmr::vector<unsigned>& band_for_path,
        unsigned old_count, std::uint64_t budget, ResidentStats& stats,
        DeviceBuffer<unsigned>& device_offsets, std::unique_ptr<DeviceBuffer<unsigned>>& device_ranks) {
    auto* memory = host_allocator();
    const unsigned count = unsigned(order.size());
    std::pmr::vector<unsigned> offsets(count + 1, memory);
    std::pmr::vector<std::int64_t> event_y(memory);
    const size_t batch_bytes = 16u << 20;
    const auto scratch_limit = std::min<std::uint64_t>({batch_bytes, available_workspace(budget) / 2,
                                                       host_budget->remaining() / 2});
    std::pmr::vector<MinimaJob> jobs(memory);
    for (unsigned first = 0; first < count;) {
        jobs.clear();
        size_t bytes = 0;
        unsigned vertices = 0, stop = first;
        while (stop < count) {
            const auto n = records[order[stop]].vertices;
            const auto needed = 512 + 320ull * n;
            if (needed > scratch_limit - bytes) break;
            jobs.push_back({bands[band_for_path[stop]].task.origin, vertices, bytes, size_t(needed)});
            bytes += needed;
            vertices += n;
            ++stop;
        }
        if (stop == first) {
            const auto needed = 512 + 320ull * records[order[first]].vertices;
            device_budget->reject(needed);
            throw std::runtime_error("CUDA replay: one path exceeds the minima preparation budget");
        }
        DeviceBuffer<MinimaJob> input(jobs.size());
        DeviceBuffer<unsigned char> scratch(bytes);
        DeviceBuffer<std::int64_t> events(vertices);
        DeviceBuffer<unsigned> lengths(jobs.size());
        DeviceBuffer<Status> statuses(jobs.size());
        input.upload(jobs.data(), jobs.size());
        inspect_minima<<<blocks(stop - first), 256>>>(paths.get() + first, input.get(), stop - first,
            scratch.get(), events.get(), lengths.get(), statuses.get());
        check(cudaGetLastError(), "prepare CUDA replay minima");
        check_sweeps(statuses, stop - first, stats, "CUDA replay minima");
        std::pmr::vector<unsigned> sizes(jobs.size(), memory);
        std::pmr::vector<std::int64_t> ys(vertices, memory);
        events.download(ys.data(), vertices);
        lengths.download(sizes.data(), sizes.size());
        for (unsigned i = 0; i < sizes.size(); ++i) {
            if (sizes[i] > records[order[first + i]].vertices ||
                event_y.size() + sizes[i] > unsigned(INT_MAX) / 2)
                throw std::range_error("CUDA replay minima exceed index range");
            const auto begin = ys.begin() + jobs[i].point_offset;
            event_y.insert(event_y.end(), begin, begin + sizes[i]);
            offsets[first + i + 1] = unsigned(event_y.size());
        }
        first = stop;
    }
    device_offsets.upload(offsets.data(), offsets.size());
    std::pmr::vector<unsigned> inverse(order.size(), memory), ranks(2 * event_y.size() + 1, memory);
    for (unsigned i = 0; i < order.size(); ++i) inverse[order[i]] = i;
    std::pmr::vector<RankedMinimum> work(memory);
    for (unsigned first = 0; first < count;) {
        unsigned end = first + 1, mid = first;
        while (end < count && keys[end] >> 32 == keys[first] >> 32) ++end;
        while (mid < end && unsigned(keys[mid]) < old_count) ++mid;
        for (unsigned direction = 0; direction < 2; ++direction) {
            work.clear();
            const auto add = [&](unsigned lo, unsigned hi) {
                while (hi > lo) {
                    const unsigned path = inverse[--hi];
                    for (auto i = offsets[path]; i < offsets[path + 1]; ++i) work.push_back({event_y[i], i});
                }
            };
            if (!direction) { add(first, mid); add(mid, end); }
            else { add(mid, end); add(first, mid); }
            // Sorting a band by Y alone could permute equal-Y events. Project
            // the original unstable full-layer order, including matched paths.
            if (!work.empty())
                cuda_clipper::sort(work.data(), work.data() + work.size(),
                    [] __host__ __device__ (const RankedMinimum& a, const RankedMinimum& b) { return a.y > b.y; });
            for (unsigned i = 0; i < work.size(); ++i)
                ranks[direction * event_y.size() + work[i].ordinal] = i;
        }
        first = end;
    }
    device_ranks = std::make_unique<DeviceBuffer<unsigned>>(ranks.size());
    device_ranks->upload(ranks.data(), ranks.size());
}

struct ReplaySweep {
    Workspace workspace;
    Clipper clipper;

    __device__ ReplaySweep(unsigned char* bytes, size_t size)
        : workspace{bytes, size}, clipper(workspace) {}
};

struct SweepEvent {
    cuda_clipper::IntersectNode node;
    unsigned part, ordinal;
};

struct ReplayControl {
    Workspace workspace;
    Vector<SweepEvent> events;
    bool started = false;
    bool complete;

    __device__ ReplayControl(unsigned char* data, size_t capacity, bool empty)
        : workspace{data, capacity}, events(workspace), complete(empty) {}
};

__global__ void begin_replay_bands(const PathRef* paths, const ReplayBand* bands, const ReplayPart* parts,
        const unsigned* minima_offsets, const unsigned* ranks, unsigned path_count,
        const size_t* offsets, unsigned char* scratch, unsigned first, unsigned stop, size_t base,
        ReplayControl* control, ReplaySweep* states, unsigned stride, Status* statuses) {
    const unsigned id = first + blockIdx.x;
    if (id >= stop) return;
    const auto band = bands[id / 2];
    const auto begin = offsets[id], end = offsets[id + 1];
    const size_t tape = band.part_count == 1 ? 0 : min((end - begin) / 8, size_t(8u << 20)) & ~size_t(15);
    auto* bytes = end == begin ? nullptr : scratch + (begin - base);
    if (!threadIdx.x) {
        statuses[id] = Status::ok;
        ::new (control + blockIdx.x) ReplayControl(bytes, tape, end == begin);
    }
    if (end == begin || threadIdx.x >= band.part_count) return;
    const auto part = parts[band.first_part + threadIdx.x];
    const size_t available = end - begin - tape;
    const auto start = (available * part.before_vertices / band.vertices) & ~size_t(15);
    const auto stop_at = (available * part.through_vertices / band.vertices) & ~size_t(15);
    auto& state = *::new (states + blockIdx.x * stride + threadIdx.x) ReplaySweep(
        bytes + tape + start, stop_at - start);
    auto task = part.task;
    task.kind = id % 2;
    const auto* order = ranks + (task.kind ? minima_offsets[path_count] : 0);
    prepare_sweep(paths, task, state.workspace, state.clipper, task.kind != 0, minima_offsets, order);
    if (band.part_count == 1) state.clipper.Start(task.operation, cuda_clipper::pftNonZero, cuda_clipper::pftNonZero);
    else state.clipper.StartShared(task.operation);
}

__device__ void shared_intersections(ReplayControl& control, ReplaySweep* states, unsigned parts) {
    auto& events = control.events;
    events.clear();
    for (unsigned p = 0; p < parts; ++p) {
        auto& clipper = states[p].clipper;
        for (unsigned i = 0; i < clipper.intersections(); ++i)
            if (!events.push_back({clipper.intersection(i), p, i})) return;
    }
    if (events.size() > 1) {
        // Across strict X gaps, bubble passes make the same local swaps. The
        // unsplit list interleaves those swaps by pass and then left to right.
        cuda_clipper::sort(events.begin(), events.end(), [] __device__ (const SweepEvent& a, const SweepEvent& b) {
            if (a.node.Pass != b.node.Pass) return a.node.Pass < b.node.Pass;
            return a.part == b.part ? a.ordinal < b.ordinal : a.part < b.part;
        });
        cuda_clipper::sort(events.begin(), events.end(), [] __device__ (const SweepEvent& a, const SweepEvent& b) {
            return a.node.Pt.Y > b.node.Pt.Y;
        });
        for (unsigned p = 0; p < parts; ++p) states[p].clipper.SharedOrderStart();
        const auto adjacent = [&](const SweepEvent& e) { return states[e.part].clipper.SharedAdjacent(e.node); };
        for (size_t i = 0; i < events.size(); ++i) {
            if (!adjacent(events[i])) {
                auto j = i + 1;
                while (j < events.size() && !adjacent(events[j])) ++j;
                if (j == events.size()) { control.workspace.fail(Status::invalid_sweep); return; }
                cuda_clipper::swap(events[i], events[j]);
            }
            const auto& event = events[i];
            states[event.part].clipper.SharedOrderSwap(event.node);
        }
    }
    for (auto& e : events) states[e.part].clipper.ApplyShared(e.node);
}

__global__ void advance_replay_bands(ReplayControl* controls, ReplaySweep* states, unsigned stride,
        const ReplayBand* bands, unsigned first, unsigned stop, GeometrySink sink, Status* statuses, unsigned* pending) {
    const unsigned id = first + blockIdx.x;
    if (id >= stop) return;
    const auto band = bands[id / 2];
    auto& control = controls[blockIdx.x];
    if (control.complete) return;
    auto* group = states + blockIdx.x * stride;
    const unsigned part = threadIdx.x;
    if (band.part_count == 1) {
        if (part) return;
        auto& state = group[0];
        if (!state.clipper.Advance(512)) {
            atomicAdd(pending, 1);
            return;
        }
        PolyTree tree(state.workspace);
        if (state.clipper.Finish(tree)) emit_tree(state.workspace, tree, band.task.origin, band.layer, id % 2, sink);
        statuses[id] = state.workspace.status;
        control.complete = true;
        return;
    }
    using Y = cuda_clipper::cInt;
    constexpr Y none = LLONG_MIN;
    __shared__ Y local_y[kReplayParts];
    __shared__ Y top;
    const bool active = part < band.part_count;
    for (unsigned beam = 0; beam < 512; ++beam) {
        if (active) {
            Y y;
            local_y[part] = group[part].clipper.next_y(y) ? y : none;
        }
        __syncthreads();
        if (!part) {
            top = none;
            for (unsigned p = 0; p < band.part_count; ++p) {
                top = max(top, local_y[p]);
                control.workspace.fail(group[p].workspace.status);
            }
        }
        __syncthreads();
        if (top == none || !control.workspace.ok()) {
            if (active && control.workspace.ok()) {
                auto& state = group[part];
                PolyTree tree(state.workspace);
                if (state.clipper.Finish(tree)) emit_tree(state.workspace, tree, band.task.origin, band.layer, id % 2, sink);
            }
            __syncthreads();
            if (!part) {
                for (unsigned p = 0; p < band.part_count; ++p) control.workspace.fail(group[p].workspace.status);
                statuses[id] = control.workspace.status;
                control.complete = true;
            }
            return;
        }
        if (!control.started) {
            if (active) group[part].clipper.SeedShared(top);
            __syncthreads();
            if (!part) control.started = true;
        } else {
            if (active) group[part].clipper.CollectShared(top);
            __syncthreads();
            if (!part) {
                for (unsigned p = 0; p < band.part_count; ++p) control.workspace.fail(group[p].workspace.status);
                if (control.workspace.ok()) shared_intersections(control, group, band.part_count);
            }
            __syncthreads();
            if (active && control.workspace.ok()) group[part].clipper.FinishSharedBeam(top);
        }
        __syncthreads();
    }
    if (!part) atomicAdd(pending, 1);
}

__global__ void retain_settled(const GeometryRow* rows, const Point* points, unsigned count,
        const ReplayBand* bands, unsigned band_count, GeometrySink sink, Status* status) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto row = rows[i];
    unsigned first = 0, end = band_count;
    while (first < end) {
        const auto mid = first + (end - first) / 2;
        const auto& band = bands[mid];
        if (band.layer < row.task || (band.layer == row.task && band.box.y1 < row.box.y0)) first = mid + 1;
        else end = mid;
    }
    status[i] = Status::ok;
    if (first < band_count) {
        const auto& band = bands[first];
        if (band.layer == row.task && band.box.y0 <= row.box.y1) {
            if (row.box.y0 < band.box.y0 || row.box.y1 > band.box.y1) {
                status[i] = Status::invalid_sweep;
                return;
            }
            if (band.replay) return;
        }
    }
    unsigned at, vertex;
    if (!reserve_geometry(sink, row.vertex_count, at, vertex)) {
        status[i] = Status::output_exhausted;
        return;
    }
    for (unsigned j = 0; j < row.vertex_count; ++j) sink.points[vertex + j] = points[row.vertex_offset + j];
    row.vertex_offset = vertex;
    sink.rows[at] = row;
}

std::unique_ptr<DeviceGeometry> compare_replay_bands(const Record* records, const DeviceBuffer<std::uint64_t>& device_keys,
        const DeviceBuffer<PathRef>& original, unsigned count, const LayerInfo* layers, unsigned layer_count,
        unsigned old_count, std::uint64_t budget, ResidentStats& stats, DeferredCoverage& deferred,
        const DeviceGeometry* settled) {
    auto* memory = host_allocator();
    const auto start = Clock::now();
    std::pmr::vector<std::uint64_t> keys(count, memory);
    std::pmr::vector<ReplayRecord> packed(count, memory);
    std::pmr::vector<LayerInfo> frames(layer_count, memory);
    device_keys.download(keys.data(), count);
    check(cudaMemcpy(frames.data(), layers, frames.size() * sizeof(LayerInfo), cudaMemcpyDeviceToHost), "read replay frames");
    {
        const unsigned window = unsigned(std::min<std::uint64_t>(16384, device_budget->remaining() / sizeof(ReplayRecord)));
        if (!window) throw std::runtime_error("CUDA replay record window exceeds device budget");
        DeviceBuffer<ReplayRecord> rows(window);
        for (unsigned first = 0; first < count;) {
            const unsigned size = std::min(window, count - first);
            replay_records<<<blocks(size), 256>>>(records, device_keys.get() + first, size, rows.get());
            rows.download(packed.data() + first, size);
            first += size;
        }
    }
    std::pmr::vector<unsigned> order(count, memory), band_for_path(count, memory);
    std::pmr::vector<ReplayBand> bands(memory);
    std::pmr::vector<ReplayPart> parts(memory);
    auto& pending = deferred.pending;
    std::sort(pending.begin(), pending.end(), [](const DeferredScope& a, const DeferredScope& b) {
        return a.layer != b.layer ? a.layer < b.layer : a.box.y0 < b.box.y0;
    });
    size_t next_pending = 0;
    for (unsigned i = 0; i < count; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
        const auto x = keys[a] >> 32, y = keys[b] >> 32;
        if (x != y) return x < y;
        if (packed[a].box.y0 != packed[b].box.y0) return packed[a].box.y0 < packed[b].box.y0;
        return a < b;
    });
    for (unsigned first = 0; first < count;) {
        const unsigned layer = unsigned(keys[order[first]] >> 32);
        auto bounds = packed[order[first]].box;
        std::uint64_t vertices = packed[order[first]].vertices;
        unsigned end = first + 1;
        for (; end < count; ++end) {
            const auto id = order[end];
            if (keys[id] >> 32 != layer || packed[id].box.y0 > bounds.y1) break;
            bounds = box_union(bounds, packed[id].box);
            vertices += packed[id].vertices;
        }
        const auto frame = frames[layer].box;
        const Point origin{frame.x0, frame.y0};
        const bool split_x = vertices >= 4096 &&
            std::uint64_t(frame.x1) - std::uint64_t(frame.x0) < (1ull << 27) &&
            std::uint64_t(frame.y1) - std::uint64_t(frame.y0) < (1ull << 27);
        if (split_x) std::sort(order.begin() + first, order.begin() + end, [&](unsigned a, unsigned b) {
            return packed[a].box.x0 != packed[b].box.x0 ? packed[a].box.x0 < packed[b].box.x0 : a < b;
        });
        const unsigned first_part = unsigned(parts.size());
        unsigned subjects = 0;
        std::uint64_t prefix = 0;
        for (unsigned p = first; p < end;) {
            unsigned q = end;
            if (split_x && parts.size() - first_part + 1 < kReplayParts) {
                auto right = packed[order[p]].box.x1;
                for (q = p + 1; q < end && packed[order[q]].box.x0 <= right; ++q)
                    right = std::max(right, packed[order[q]].box.x1);
            }
            auto finish = prefix;
            for (unsigned i = p; i < q; ++i) finish += packed[order[i]].vertices;
            std::sort(order.begin() + p, order.begin() + q);
            unsigned mid = p;
            while (mid < q && unsigned(keys[order[mid]]) < old_count) ++mid;
            subjects += mid - p;
            parts.push_back({{origin, p, mid, q, 0, cuda_clipper::ctDifference}, prefix, finish});
            prefix = finish;
            p = q;
        }
        std::fill(band_for_path.begin() + first, band_for_path.begin() + end, unsigned(bands.size()));
        while (next_pending < pending.size() &&
               (pending[next_pending].layer < layer ||
                (pending[next_pending].layer == layer && pending[next_pending].box.y1 < bounds.y0)))
            ++next_pending;
        const bool replay = pending.empty() || (next_pending < pending.size() &&
            pending[next_pending].layer == layer && pending[next_pending].box.y0 <= bounds.y1);
        bands.push_back({{origin, first, first + subjects, end, 0, cuda_clipper::ctDifference},
                         bounds, layer, vertices, first_part, unsigned(parts.size()) - first_part, replay});
        first = end;
    }
    if (bands.size() > unsigned(INT_MAX) / 2) throw std::range_error("CUDA replay band count exceeds index range");
    DeviceBuffer<PathRef> paths(count);
    {
        DeviceBuffer<unsigned> permutation(count);
        permutation.upload(order.data(), count);
        replay_paths<<<blocks(count), 256>>>(original.get(), permutation.get(), paths.get(), count);
    }
    DeviceBuffer<ReplayBand> jobs(bands.size());
    DeviceBuffer<ReplayPart> subdivisions(parts.size());
    jobs.upload(bands.data(), bands.size());
    subdivisions.upload(parts.data(), parts.size());
    DeviceBuffer<unsigned> minima_offsets(count + 1);
    std::unique_ptr<DeviceBuffer<unsigned>> ranks;
    build_replay_ranks(paths, order, packed, bands, keys, band_for_path, old_count, budget, stats, minima_offsets, ranks);
    std::pmr::vector<unsigned char> changed(bands.size(), 1, memory);
    {
        DeviceBuffer<unsigned char> flags(bands.size());
        flags.upload(changed.data(), changed.size());
        replay_identity<<<bands.size(), 64>>>(paths.get(), jobs.get(), subdivisions.get(),
            minima_offsets.get(), ranks->get(), count, flags.get());
        flags.download(changed.data(), changed.size());
    }
    stats.replay_bands += std::count_if(bands.begin(), bands.end(), [](const ReplayBand& band) { return band.replay; });
    const unsigned task_count = 2u * unsigned(bands.size());
    std::pmr::vector<size_t> sizes(task_count + 1, memory);
    // An estimate only sets the arena size; the allocator also bounds every
    // object actually created by the sweep, including dense intersections.
    const size_t available = available_workspace(budget);
    const size_t batch_target = std::min<size_t>(3ull << 30, available - available / 4);
    const size_t arena_cap = std::min<size_t>(1ull << 30, batch_target) & ~size_t(15);
    unsigned tasks = 0;
    for (unsigned i = 0; i < bands.size(); ++i) {
        const auto& band = bands[i];
        const auto& t = band.task;
        if (band.replay && !changed[i]) ++stats.replay_identical_bands;
        for (unsigned dir = 0; dir < 2; ++dir) {
            const bool empty = dir ? t.mid == t.end : t.first == t.mid;
            const bool sweep_band = band.replay && changed[i] && !empty;
            if (sweep_band && arena_cap < 4096) {
                device_budget->reject(4096);
                throw std::runtime_error("CUDA banded coverage: no minimum sweep workspace is available");
            }
            const auto planned = 4096ull * band.part_count + 320ull * band.vertices +
                (band.part_count > 1 ? std::min<std::uint64_t>(8u << 20, 64ull * band.vertices) : 0);
            const size_t bytes = sweep_band ? std::min<std::uint64_t>(planned, arena_cap) : 0;
            const unsigned id = i * 2 + dir;
            if (bytes) {
                ++tasks;
                stats.replay_largest_vertices = std::max(stats.replay_largest_vertices, band.vertices);
                stats.replay_largest_workspace = std::max<std::uint64_t>(stats.replay_largest_workspace, bytes);
            }
            if (bytes > SIZE_MAX - sizes[id]) throw std::range_error("CUDA replay scratch prefix overflow");
            sizes[id + 1] = sizes[id] + bytes;
        }
    }
    stats.coverage_tasks += tasks;
    DeviceBuffer<size_t> offsets(sizes.size());
    offsets.upload(sizes.data(), sizes.size());
    stats.context_s += elapsed(start);
    const auto compute = Clock::now();
    const size_t quick = std::min<std::uint64_t>(32ull << 20, available_workspace(budget) / 16);
    const GeometryCounts estimate{unsigned(quick / (2 * sizeof(Point))), unsigned(quick / (2 * sizeof(GeometryRow))), 0};
    std::unique_ptr<DeviceGeometry> result;
    try {
        if (tasks) result = counted_batches(offsets, task_count, sizes.back(), budget, stats, "CUDA banded coverage",
        batch_target, true, [&](SweepBatch batch, unsigned char* work, GeometrySink sink, Status* status) {
            const auto n = batch.stop - batch.first;
            unsigned stride = 1;
            for (unsigned t = batch.first; t < batch.stop; ++t)
                if (sizes[t] != sizes[t + 1]) stride = std::max(stride, bands[t / 2].part_count);
            DeviceBuffer<ReplaySweep> states(std::uint64_t(n) * stride);
            DeviceBuffer<ReplayControl> controls(n);
            DeviceBuffer<unsigned> pending(1);
            begin_replay_bands<<<n, 32>>>(paths.get(), jobs.get(), subdivisions.get(),
                minima_offsets.get(), ranks->get(), count, offsets.get(), work, batch.first, batch.stop,
                batch.base, controls.get(), states.get(), stride, status);
            check(cudaGetLastError(), "start CUDA band replay");
            unsigned unfinished;
            do {
                pending.clear(1);
                advance_replay_bands<<<n, 32>>>(controls.get(), states.get(), stride, jobs.get(),
                    batch.first, batch.stop, sink, status, pending.get());
                pending.download(&unfinished, 1);
            } while (unfinished);
        }, estimate);
        else result = std::make_unique<DeviceGeometry>(0, 0);
    } catch (...) {
        stats.coverage_s += elapsed(compute);
        if (stats.status != Status::ok && stats.invalid_task < task_count) {
            const unsigned id = stats.invalid_task;
            const auto& band = bands[id / 2];
            stats.replay_failure = {band.box, band.vertices, sizes[id + 1] - sizes[id],
                band.task.end - band.task.first, band.layer, id % 2, unsigned(stats.status)};
        }
        throw;
    }
    if (settled && !pending.empty()) {
        const auto a = settled->size(), b = result->size();
        if (std::uint64_t(a.rows) + b.rows > INT_MAX || std::uint64_t(a.vertices) + b.vertices > INT_MAX)
            throw std::range_error("CUDA replay result exceeds packed evidence range");
        if (a.rows) {
            auto combined = std::make_unique<DeviceGeometry>(a.rows + b.rows, a.vertices + b.vertices);
            combined->counts.upload(&b, 1);
            if (b.rows) append_geometry<<<blocks(std::max(b.rows, b.vertices)), 256>>>(combined->sink(),
                result->rows.get(), result->points.get(), b, 0, 0, nullptr);
            DeviceBuffer<Status> statuses(a.rows);
            retain_settled<<<blocks(a.rows), 256>>>(settled->rows.get(), settled->points.get(), a.rows, jobs.get(),
                                                     unsigned(bands.size()), combined->sink(), statuses.get());
            check_sweeps(statuses, a.rows, stats, "retain certified CUDA groups");
            result = std::move(combined);
        }
    }
    stats.coverage_s += elapsed(compute);
    return result;
}
