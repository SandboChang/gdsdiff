#pragma once

// Dense proof: stream the FULL layer's minima before releasing its input
// batches. Rank equal-Y events exactly as one unsplit GDSTK sweep would.
// Only whole paths separated by a strict Y gap can then be uploaded apart.
struct BandPath {
    std::int64_t low, high;
    unsigned id, vertices;
};

struct DenseBandPlan {
    hierarchy::Bounds size[2]{};
    std::int64_t low, high;
    unsigned first, stop;

    std::uint64_t vertices() const { return size[0].vertices + size[1].vertices; }
};

struct DenseBandResult {
    ResidentStats stats{};
    DownloadedGeometry raw, classified, fractured;
    std::exception_ptr error;
    bool declined = false;
};

class DenseCommandWait {
    unsigned previous_ = 0;
    bool changed_ = false;

public:
    explicit DenseCommandWait(bool standalone) {
        if (!standalone) return;
        if (cudaGetDeviceFlags(&previous_) == cudaSuccess) {
            previous_ &= ~cudaDeviceMapHost;  // Implicit in the runtime context.
            const auto requested = (previous_ & ~cudaDeviceScheduleMask) | cudaDeviceScheduleBlockingSync;
            if (requested == previous_) return;
            changed_ = cudaSetDeviceFlags(requested) == cudaSuccess;
            if (changed_) return;
        }
        // The long replay launches also use blocking events, including on
        // runtimes which cannot change an active context's scheduling flags.
        (void)cudaGetLastError();
    }
    ~DenseCommandWait() {
        if (changed_ && cudaSetDeviceFlags(previous_) != cudaSuccess) (void)cudaGetLastError();
    }
};

__global__ void batch_path_refs(PolygonInput src, PathRef* paths) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < src.polygon_count)
        paths[i] = {src.points+src.offsets[i],unsigned(src.offsets[i+1]-src.offsets[i])};
}

void dense_layer(const ProofLayer& input, const Allowance* masks, unsigned mask_count, bool want_gds, bool prove_groups,
                 bool standalone,
                 GeometryOutput& coverage, GeometryOutput& policy, GeometryOutput& gds, unsigned layer_id,
                 ResidentStats& stats, Clock::time_point& release) {
    DenseCommandWait wait(standalone);
    auto* mem = host_allocator();
    const auto begin = Clock::now();
    GlobalMinima global;
    std::pmr::vector<BandPath> manifest(mem);
    unsigned old_paths = 0;
    const Point origin{input.frame.x0,input.frame.y0};
    {
        global.offsets.push_back(0);
        auto& ys=global.ys;
        PackedLayer batch;
        const auto capacity = std::min<std::uint64_t>(16u<<20,device_budget->remaining()/3);
        const auto vmax = std::max<std::uint64_t>(1,capacity/320);
        batch.reserve(std::min<std::uint64_t>(vmax,8192),vmax);
        std::pmr::vector<MinimaJob> jobs(mem);
        size_t bytes = 0;
        const auto flush = [&] {
            const unsigned n = unsigned(jobs.size());
            if (!n) return;
            ResidentInput resident(batch.input());
            DeviceBuffer<PathRef> refs(n);
            batch_path_refs<<<blocks(n),256>>>(resident.view(),refs.get());
            DeviceBuffer<MinimaJob> plan(n);
            DeviceBuffer<unsigned char> scratch(bytes);
            DeviceBuffer<Status> states(n);
            DeviceBuffer<std::int64_t> events(batch.points.size());
            DeviceBuffer<unsigned> lengths(n);
            plan.upload(jobs.data(),n);
            inspect_minima<<<blocks(n),256>>>(refs.get(),plan.get(),n,scratch.get(),events.get(),lengths.get(),states.get());
            check_sweeps(states,n,stats,"CUDA full-layer minima");
            std::pmr::vector<std::int64_t> output(batch.points.size(),mem);
            std::pmr::vector<unsigned> sizes(n,mem);
            events.download(output.data(),output.size());
            lengths.download(sizes.data(),n);
            for (unsigned i=0;i<n;++i) {
                if (sizes[i] > batch.offsets[i+1] - batch.offsets[i] || ys.size() + sizes[i] > unsigned(INT_MAX)/2)
                    throw std::range_error("CUDA full-layer minima exceed packed index range");
                ys.insert(ys.end(),output.begin()+jobs[i].point_offset,output.begin()+jobs[i].point_offset+sizes[i]);
                global.offsets.push_back(unsigned(ys.size()));
            }
            batch.clear();
            jobs.clear();
            bytes=0;
        };
        for (unsigned side=0;side<2;++side) {
            auto& s=side?input.latest:input.old;
            s.visit(side?input.b:input.a,{},input.layer,false,AllBoxes{},[&](const auto& shape,auto place,auto box) {
                if (shape.points<3) return;
                const auto need=512+320ull*shape.points;
                if (need>capacity) throw std::runtime_error("one path exceeds the dense minima workspace");
                if (need>capacity-bytes || jobs.size()==8192) flush();
                if (manifest.size()>=INT_MAX) throw std::range_error("too many dense source paths");
                manifest.push_back({box.y0,box.y1,unsigned(manifest.size()),shape.points});
                jobs.push_back({origin,unsigned(batch.points.size()),bytes, size_t(need)});
                bytes+=need;
                batch.append(s,shape,place,box);
            });
            flush();
            if (!side) old_paths=unsigned(manifest.size());
        }
        std::pmr::vector<RankedMinimum> work(mem);
        work.reserve(ys.size());
        for (unsigned dir=0;dir<2;++dir) {
            work.clear();
            const auto add=[&](unsigned lo,unsigned hi) {
                while(hi>lo) {
                    const auto p=--hi;
                    for(unsigned j=global.offsets[p];j<global.offsets[p+1];++j) work.push_back({ys[j],j});
                }
            };
            if (!dir) { add(0,old_paths); add(old_paths,manifest.size()); }
            else { add(old_paths,manifest.size()); add(0,old_paths); }
            if (!work.empty()) cuda_clipper::sort(work.data(),work.data()+work.size(),
                [] __host__ __device__ (const RankedMinimum& a,const RankedMinimum& b){ return a.y>b.y; });
            global.rank[dir].resize(work.size());
            for(unsigned j=0;j<work.size();++j) global.rank[dir][work[j].ordinal]=j;
        }
    }
    std::sort(manifest.begin(),manifest.end(),[](auto a,auto b){return a.low!=b.low?a.low<b.low:a.id<b.id;});
    stats.context_s+=elapsed(begin);
    const auto band_start = Clock::now();
    int cuda_device = 0;
    check(cudaGetDevice(&cuda_device), "locate dense CUDA device");
    std::mutex source_io;
    auto* host = host_budget;
    auto* device = device_budget;
    const auto run = [&](DenseBandPlan plan, bool projected_only = false) {
        auto out = std::make_unique<DenseBandResult>();
        DeviceBudgetScope device_scope(*device);
        HostBudgetScope host_scope(*host);
        auto& stage = out->stats;
        try {
            check(cudaSetDevice(cuda_device), "select dense CUDA device");
            const auto query = [&](hierarchy::Box box) { return box.y0 <= plan.high && box.y1 >= plan.low; };
            const auto accept = [](const auto& shape, auto) { return shape.points >= 3; };
            set_stage(Stage::input);
            std::pmr::vector<unsigned> ids(host_allocator());
            ids.reserve(plan.stop - plan.first);
            for (auto i = plan.first; i < plan.stop; ++i) ids.push_back(manifest[i].id);
            std::sort(ids.begin(), ids.end());
            const auto upload_start = Clock::now();
            std::unique_ptr<ResidentInput> p, q;
            {
                // The two hierarchy readers reuse bounded file windows.
                // Only complete independent inputs leave this section.
                const std::lock_guard lock(source_io);
                p = upload_layer(input.old, input.a, input.layer, false, query, accept, plan.size[0]);
                q = upload_layer(input.latest, input.b, input.layer, false, query, accept, plan.size[1]);
            }
            const auto upload_s = elapsed(upload_start);
            DeferredCoverage d;
            d.projection = &global;
            d.path_ids = &ids;
            d.prove_closed_band = prove_groups;
            d.projected_only = projected_only;
            DownloadedGeometry unused;
            auto end = Clock::now();
            out->declined = !compare_resident({}, {}, 1, masks, mask_count, 0, want_gds, stage, out->raw,
                                             out->classified, unused, out->fractured, end, ResidentMode::coverage_only,
                                             &input.frame, std::move(p), std::move(q), &d);
            stage.input_s += upload_s;
            check(release_error, "release dense CUDA buffers");
        } catch (const WorkspaceLimit&) {
            if (projected_only) out->declined = true;
            else {
                stage.replay_failure.layer = input.layer;
                out->error = std::current_exception();
            }
        } catch (...) {
            stage.replay_failure.layer = input.layer;
            out->error = std::current_exception();
        }
        return out;
    };
    const auto parallel = [&, progress_enabled = dense_progress](DenseBandPlan plan) {
        release_error = cudaSuccess;
        dense_progress = progress_enabled;
        progress_layer = input.layer;
        return run(plan);
    };
    bool swept = false;
    const auto consume = [&](std::unique_ptr<DenseBandResult> out) {
        swept |= out->stats.swept_layers != 0;
        out->stats.swept_layers = 0;
        accumulate(stats, out->stats);
        if (out->error) std::rethrow_exception(out->error);
        set_stage(Stage::download);
        coverage.append(out->raw.result, layer_id);
        policy.append(out->classified.result, layer_id);
        gds.append(out->fractured.result, layer_id);
    };
    struct Job {
        DenseBandPlan plan;
        std::future<std::unique_ptr<DenseBandResult>> result;
    };
    std::pmr::vector<Job> wave(mem);
    wave.reserve(4);
    std::uint64_t wave_host = 0, wave_device = 0;
    const auto host_room = host->remaining(), device_room = device->remaining();
    unsigned completed = 0;
    const auto done = [&](DenseBandPlan plan) {
        completed += plan.stop - plan.first;
        progress("dense-band-paths", completed, manifest.size(), true);
        progress("private-spill-bytes", coverage.session.live, SpillSession::limit, true);
    };
    const auto drain = [&] {
        std::array<std::unique_ptr<DenseBandResult>, 4> ready;
        for (size_t i = 0; i < wave.size(); ++i) ready[i] = wave[i].result.get();
        // Drain first so a pressure retry never overlaps the failed wave.
        // Keep successes before reloading a band; final packets are sorted
        // independently of completion order.
        stats.dense_parallel_bands = std::max<std::uint64_t>(stats.dense_parallel_bands, wave.size());
        for (size_t i = 0; i < wave.size(); ++i) {
            if (!ready[i]->error) {
                consume(std::move(ready[i]));
                done(wave[i].plan);
            }
        }
        for (size_t i = 0; i < wave.size(); ++i) {
            if (ready[i]) {
                ready[i].reset();
                progress("dense-band-serial-retry", wave[i].plan.first, manifest.size(), true);
                consume(run(wave[i].plan));
                done(wave[i].plan);
            }
        }
        wave.clear();
        wave_host = wave_device = 0;
    };
    const auto target = std::min<std::uint64_t>(65536, device_room / 1024);
    std::pmr::vector<DenseBandPlan> plans(mem);
    for (unsigned first = 0; first < manifest.size();) {
        DenseBandPlan plan{{}, manifest[first].low, manifest[first].high, first, first};
        for (; plan.stop < manifest.size() && (manifest[plan.stop].low <= plan.high ||
                plan.vertices() < target); ++plan.stop) {
            const auto& entry = manifest[plan.stop];
            plan.high = std::max(plan.high, entry.high);
            auto& size = plan.size[entry.id >= old_paths];
            ++size.polygons;
            size.vertices += entry.vertices;
        }
        plans.push_back(plan);
        first = plan.stop;
    }
    const bool parallel_room = host_room >= (384u << 20) && device_room >= (896u << 20);
    progress("dense-band-paths", 0, manifest.size(), true);
    if (prove_groups && parallel_room) {
        std::pmr::vector<DenseBandPlan> remaining(mem);
        remaining.reserve(plans.size());
        const auto cap = std::min<std::uint64_t>(524288,device_room/768);
        for (unsigned first = 0; first < plans.size();) {
            auto joined = plans[first];
            auto stop = first+1;
            for (; stop < plans.size() && stop-first < 12; ++stop) {
                const auto& extra = plans[stop];
                if (joined.vertices()+extra.vertices() > cap) break;
                joined.high = extra.high;
                joined.stop = extra.stop;
                for (unsigned side = 0; side < 2; ++side) {
                    joined.size[side].polygons += extra.size[side].polygons;
                    joined.size[side].vertices += extra.size[side].vertices;
                }
            }
            // Batch small, already closed Y ranges for the projected GPU
            // solver. A decline keeps the original per-band replay costs.
            if (stop > first+1) {
                auto out = run(joined,true);
                if (out->error || !out->declined) {
                    consume(std::move(out));
                    progress("coalesced-projected-bands",stop-first,joined.stop-joined.first,true);
                    done(joined);
                    first = stop;
                    continue;
                }
                accumulate(stats,out->stats);
            }
            remaining.insert(remaining.end(),plans.begin()+first,plans.begin()+stop);
            first = stop;
        }
        plans.swap(remaining);
    }
    if (parallel_room) {
        // Equal-cost large bands should run together; pairing each one with
        // a few tiny neighbors would leave the GPU idle until the next wave.
        std::sort(plans.begin(), plans.end(), [](auto a, auto b) {
            return a.vertices() != b.vertices() ? a.vertices() > b.vertices() : a.first < b.first;
        });
    }
    for (const auto& plan : plans) {
        const auto vertices = plan.vertices();
        const auto n = plan.stop - plan.first;
        const auto need_h = 20 * vertices + 128ull * n + (16u << 20);
        const auto need_d = 140 * vertices + 128ull * n + (32u << 20);
        // Use the existing serial route at tight budgets. These estimates
        // schedule independent bands; the shared actual ledgers remain hard.
        const bool can_parallel = parallel_room && need_h <= host_room / 2 && need_d <= device_room / 2;
        if (!can_parallel || wave.size() == 4 || need_h + wave_host > host_room || need_d + wave_device > device_room)
            drain();
        if (can_parallel) {
            wave.push_back({plan, std::async(std::launch::async, parallel, plan)});
            wave_host += need_h;
            wave_device += need_d;
        } else {
            consume(run(plan));
            done(plan);
        }
    }
    drain();
    stats.swept_layers += swept;
    stats.dense_band_wall_s += elapsed(band_start);
    release = Clock::now();
}
