#pragma once

// A source polygon is live only from its highest to its lowest ordinate.
// The extra epoch keeps horizontals queued at its last beam alive. Neither
// contours nor joins point into retired TEdge storage.
struct EdgeLoad {
    size_t slot, capacity;
    unsigned path, first, count, clip;
};
struct BeamEpoch { std::int64_t y; unsigned first; };
struct PartArena { unsigned event, end, live_first, live_count; };
struct StreamProgress { unsigned epoch, complete, invalid; };
struct JoinWorkspace { size_t offset, bytes, rings, ring_bytes; };
struct JoinRequest { size_t repair_bytes, joins; unsigned long long points; size_t records; };
struct ReplayUse { size_t topology; std::uint64_t indexed_joins, paired_beams, frontier_beams, quiet_beams; };

__device__ __noinline__ void load_stream_edge(EdgeLoad job, const PathRef* paths, Point origin,
        unsigned direction, const unsigned* event_ids, unsigned char* pool, cuda_clipper::LocalMinimum* events,
        unsigned* invalid) {
    Workspace work{pool+job.slot, job.capacity};
    cuda_clipper::ClipperBase source(work);
    Path path(work);
    add_polygon(work,source,path,paths[job.path],origin,
                (job.clip ^ direction) ? cuda_clipper::ptClip : cuda_clipper::ptSubject);
    if (!work.ok() || source.minima_count()!=job.count) {
        atomicExch(invalid,1u);
        return;
    }
    for(unsigned m=0;m<job.count;++m) {
        auto minimum=source.minimum(m);
        const auto id=event_ids[job.first+m];
        if (minimum.Y!=events[id].Y) { atomicExch(invalid,1u); return; }
        if (auto* edge=minimum.LeftBound) {
            edge->Curr=edge->Bot; edge->Side=cuda_clipper::esLeft; edge->OutIdx=cuda_clipper::Unassigned;
        }
        if (auto* edge=minimum.RightBound) {
            edge->Curr=edge->Bot; edge->Side=cuda_clipper::esRight; edge->OutIdx=cuda_clipper::Unassigned;
        }
        events[id]=minimum;
    }
}

__global__ void start_stream_parts(const PartArena* arena, unsigned parts, unsigned char* work, size_t tape,
        size_t topology, cuda_clipper::WorkspacePages* pages, const cuda_clipper::LocalMinimum* events,
        cuda_clipper::TEdge** live, std::uint64_t* order, cuda_clipper::BeamEndpoint* endpoints,
        unsigned char* horizontals, size_t horizontal_bytes,
        ReplayControl* control, ReplaySweep* states, Status* status) {
    if (!threadIdx.x) {
        *status=Status::ok;
        ::new (control) ReplayControl(work,tape,false);
        *pages = {work + tape, topology - tape, 0};
    }
    const auto p=threadIdx.x;
    if (p>=parts) return;
    const auto a=arena[p];
    auto& state=*::new(states+p) ReplaySweep(nullptr,0);
    state.workspace.pages = pages;
    state.clipper.StartStream(cuda_clipper::ctDifference,events+a.event,events+a.end);
    if (live && a.live_count) state.clipper.EnableWarpProjection(live + a.live_first, order + a.live_first, a.live_count,
                                                               endpoints + p * cuda_clipper::kBeamEndpoints);
    if (horizontal_bytes) state.clipper.EnableHorizontalIndex(horizontals + p * horizontal_bytes,horizontal_bytes);
}

template <bool Distributed>
__global__ void advance_stream_epochs(const EdgeLoad* jobs, unsigned job_count, const BeamEpoch* epochs,
        unsigned epoch_count, const PathRef* paths, const ReplayBand* band, unsigned direction,
        const unsigned* indices, unsigned char* pool, cuda_clipper::LocalMinimum* minima,
        ReplayControl* control, ReplaySweep* states, Status* status, StreamProgress* result,
        unsigned passes, unsigned lanes, SharedBeams* grid_beams, unsigned* grid_invalid) {
    __shared__ SharedBeams block_beams;
    __shared__ unsigned block_invalid;
    auto& beam_state = Distributed ? *grid_beams : block_beams;
    auto& invalid = Distributed ? *grid_invalid : block_invalid;
    const bool lead = threadIdx.x == 0 && (!Distributed || blockIdx.x == 0);
    if (lead) invalid = 0;
    sync_replay<Distributed>();
    for (unsigned i = 0; i < passes && !control->complete; ++i) {
        const auto epoch = control->epoch;
        if (epoch >= epoch_count) {
            if (lead) {
                *status = Status::invalid_sweep;
                control->complete = true;
            }
            break;
        }
        const auto next = epoch + 1;
        const auto floor = next < epoch_count ? epochs[next].y : LLONG_MIN;
        if (!control->loaded) {
            const auto stop = next < epoch_count ? epochs[next].first : job_count;
            const auto worker = (Distributed ? blockIdx.x * blockDim.x : 0) + threadIdx.x;
            const auto workers = Distributed ? gridDim.x * blockDim.x : blockDim.x;
            for (auto k = epochs[epoch].first + worker; k < stop; k += workers)
                load_stream_edge(jobs[k], paths, band->task.origin, direction, indices, pool, minima, &invalid);
            sync_replay<Distributed>();
            if (invalid) {
                if (lead) {
                    *status = Status::invalid_sweep;
                    control->complete = true;
                }
                break;
            }
        }
        const bool more = advance_shared_beams<Distributed>(*control, states, *band, direction, {}, status, beam_state,
                                                            floor, true, lanes);
        if (lead) {
            control->epoch = more ? epoch : next;
            control->loaded = more;
        }
        sync_replay<Distributed>();
    }
    if (lead) *result = {control->epoch, unsigned(control->complete), invalid};
}

__global__ void orient_stream_parts(ReplaySweep* states, unsigned* joins, JoinRequest* requested) {
    auto& state = states[blockIdx.x];
    if (!threadIdx.x) {
        const auto count = state.clipper.join_count();
        requested[blockIdx.x] = {state.clipper.RepairBytes(), count, 0, state.clipper.ClosedRecordCount()};
        atomicMax(joins, unsigned(count));
    }
    __syncthreads();
    unsigned long long points = 0;
    state.clipper.OrientClosed(threadIdx.x, blockDim.x, &points);
    if (points) atomicAdd(&requested[blockIdx.x].points,points);
}

__global__ void join_stream_parts(ReplaySweep* states, unsigned first, unsigned stop, unsigned char* scratch,
                                  const JoinWorkspace* work) {
    auto& state = states[blockIdx.x];
    const auto layout = work[blockIdx.x];
    if (state.workspace.ok()) state.clipper.CooperativeJoins(
        first, stop, layout.bytes ? scratch + layout.offset : nullptr, layout.bytes,
        layout.ring_bytes ? scratch + layout.rings : nullptr, layout.ring_bytes);
}

__global__ void seal_stream_parts(ReplaySweep* states, PolyTree* trees, GeometrySink sizing, unsigned* failure) {
    auto& state = states[blockIdx.x];
    if (state.workspace.ok()) state.clipper.CleanClosed(threadIdx.x, blockDim.x);
    __syncthreads();
    if (!threadIdx.x) {
        auto& tree = *::new(trees + blockIdx.x) PolyTree(state.workspace);
        state.clipper.SealTree(tree);
        for (auto* p = tree.GetFirst(); state.workspace.ok() && p; p = p->GetNext()) {
            if (p->IsHole()) continue;
            if (!link_holes(state.workspace, *p)) break;
            unsigned row, point;
            if (!reserve_geometry(sizing, unsigned(p->Contour.size()), row, point))
                state.workspace.fail(Status::output_exhausted);
            if (p->Childs.size()) atomicAdd(&sizing.counts->holes, unsigned(p->Childs.size()));
        }
        if (!state.workspace.ok()) atomicCAS(failure, 0u, unsigned(state.workspace.status));
    }
}

__global__ void emit_sealed_parts(ReplaySweep* states, PolyTree* trees, Point origin, unsigned layer,
                                  unsigned direction, GeometrySink sink, unsigned* failure) {
    auto& state = states[blockIdx.x];
    for (auto* p = trees[blockIdx.x].GetFirst(); state.workspace.ok() && p; p = p->GetNext()) {
        if (p->IsHole()) continue;
        emit_path(state.workspace, p->Contour, origin, layer, direction, sink);
        if (p->Childs.size()) atomicAdd(&sink.counts->holes, unsigned(p->Childs.size()));
    }
    if (!state.workspace.ok()) atomicCAS(failure, 0u, unsigned(state.workspace.status));
}

__global__ void measure_replay(const ReplaySweep* states, unsigned parts, ReplayUse* used) {
    ReplayUse totals{};
    for (unsigned p = 0; p < parts; ++p) {
        totals.topology += states[p].workspace.total_used();
        totals.indexed_joins += states[p].clipper.indexed_joins();
        totals.paired_beams += states[p].clipper.paired_beams();
        totals.frontier_beams += states[p].clipper.frontier_beams();
        totals.quiet_beams += states[p].clipper.quiet_beams();
    }
    *used = totals;
}

#include "cuda_exact_contour_batches.hpp"

struct StreamSchedule {
    std::pmr::vector<EdgeLoad> jobs{host_allocator()};
    std::pmr::vector<BeamEpoch> epochs{host_allocator()};
    std::pmr::vector<PartArena> arenas{host_allocator()};
    std::pmr::vector<unsigned> source_ids{host_allocator()};
    size_t pool_bytes=0, arena_bytes=0, tape=0, initial_arena=0;
    unsigned live_slots=0;
    const GlobalMinima& global;
    unsigned first_path;
    struct Interval { std::int64_t lo,hi; unsigned index,vertices,first,count,clip; };

    StreamSchedule(const GlobalMinima& g,const std::pmr::vector<unsigned>& path_ids,
            const ReplayBand& band,const std::pmr::vector<ReplayPart>& parts,
            const std::pmr::vector<unsigned>& order,const std::pmr::vector<ReplayRecord>& packed,
            const std::pmr::vector<std::uint64_t>& keys) : global(g), first_path(band.task.first) {
        auto* mem=host_allocator();
        std::pmr::vector<Interval> paths(mem);
        tape=std::min<size_t>(8u<<20,64*band.vertices);
        arena_bytes=tape + 96 * band.vertices + 65536 * band.part_count;
        // Leave headroom for pages consumed by growing contour vectors and
        // the optional repair index. Tight user limits can take a smaller
        // pool; we never reserve a full replay arena just to try it.
        initial_arena=tape + 68 * band.vertices + 65536 * band.part_count;
        unsigned minima=0;
        for(unsigned k=0;k<band.part_count;++k) {
            const auto part=parts[band.first_part+k];
            const unsigned first=minima;
            for(unsigned i=part.task.first;i<part.task.end;++i) {
                const auto ord=order[i];
                const auto id=path_ids.at(unsigned(keys[ord]));
                source_ids.push_back(id);
                const auto box=packed[ord].box;
                const auto n=global.offsets[id+1]-global.offsets[id];
                if (n) paths.push_back({box.y0-band.task.origin.y,box.y1-band.task.origin.y,
                                        i,packed[ord].vertices,minima,n,unsigned(i>=part.task.mid)});
                minima+=n;
            }
            // A minimum introduces at most two live edges. The optional
            // index can retire itself instead of growing beyond this cap.
            const auto live_count = 2 * std::min(minima - first, 16384u);
            arenas.push_back({first,minima,live_slots,live_count});
            live_slots += live_count;
        }
        std::sort(paths.begin(),paths.end(),[](auto a,auto b){return a.hi!=b.hi?a.hi>b.hi:a.index<b.index;});
        for(unsigned i=0;i<paths.size();++i) {
            if (epochs.empty() || (i-epochs.back().first>=256 && paths[i].hi!=paths[i-1].hi))
                epochs.push_back({paths[i].hi,i});
        }
        if (epochs.empty()) epochs.push_back({0,0});
        std::pmr::vector<std::pair<unsigned,unsigned>> retired(mem);
        for(unsigned i=0;i<paths.size();++i) {
            const auto it=std::lower_bound(epochs.begin(),epochs.end(),paths[i].lo,
                                           [](auto e,auto y){return e.y>y;});
            // First epoch strictly below the lowest ordinate, plus one for
            // queued horizontals. A boundary exactly on the minimum cannot retire it.
            const auto end=unsigned(it-epochs.begin())+2;
            retired.emplace_back(end,i);
        }
        std::sort(retired.begin(),retired.end());
        std::pmr::multimap<size_t,size_t> free(mem);
        unsigned next=0,epoch=0;
        for(unsigned i=0;i<paths.size();++i) {
            if (epoch+1<epochs.size() && i==epochs[epoch+1].first) ++epoch;
            while(next<retired.size() && retired[next].first<=epoch) {
                const auto& j=jobs[retired[next++].second];
                free.emplace(j.capacity,j.slot);
            }
            const auto path=paths[i];
            // add_polygon reserves its input Path once. AddPath allocates at
            // most one TEdge per input point and a doubling minima vector
            // starting at four. The first pass proved its exact length.
            size_t events = 4;
            while (events < path.count) events *= 2;
            const size_t need = size_t(path.vertices) * (sizeof(cuda_clipper::IntPoint) + sizeof(cuda_clipper::TEdge)) +
                                (2 * events - 4) * sizeof(cuda_clipper::LocalMinimum);
            size_t quantum = 64;
            while (quantum < need / 16) quantum *= 2;
            const size_t capacity = (need + quantum - 1) & ~(quantum - 1);
            auto it=free.find(capacity);
            size_t slot;
            if (it==free.end()) { slot=pool_bytes; pool_bytes+=capacity; }
            else { slot=it->second; free.erase(it); }
            jobs.push_back({slot,capacity,path.index,path.first,path.count,path.clip});
        }
    }

    std::unique_ptr<DeviceGeometry> run(unsigned dir, unsigned id, const ReplayBand& band,
            const DeviceBuffer<ReplayBand>& bands, const DeviceBuffer<PathRef>& paths, Status* statuses,
            ResidentStats& stats) {
        size_t reserved = 0;
        auto result = run_once(dir,id,band,bands,paths,statuses,stats,initial_arena,reserved);
        if (result || reserved >= arena_bytes || reserved < (initial_arena & ~size_t(15))) return result;
        Status status;
        check(cudaMemcpy(&status, statuses + id, sizeof(status), cudaMemcpyDeviceToHost), "check streamed retry");
        if (status != Status::workspace_exhausted) return result;
        progress("replay-topology-retry", reserved, arena_bytes, true);
        return run_once(dir,id,band,bands,paths,statuses,stats,arena_bytes,reserved);
    }

    std::unique_ptr<DeviceGeometry> run_once(unsigned dir, unsigned id, const ReplayBand& band,
            const DeviceBuffer<ReplayBand>& bands, const DeviceBuffer<PathRef>& paths, Status* statuses,
            ResidentStats& stats, size_t target, size_t& reserved) {
        auto* mem=host_allocator();
        const auto n=arenas.back().end;
        std::pmr::vector<std::pair<unsigned,unsigned>> order(mem);
        order.reserve(n);
        std::pmr::vector<std::int64_t> ys(n,mem);
        std::pmr::vector<unsigned> slots(n,mem);
        unsigned at=0;
        for(auto p:source_ids) for(unsigned j=global.offsets[p];j<global.offsets[p+1];++j) {
            ys[at]=global.ys[j];
            order.emplace_back(global.rank[dir][j],at++);
        }
        for(const auto& a:arenas) {
            std::sort(order.begin()+a.event,order.begin()+a.end);
            for(unsigned j=a.event;j<a.end;++j) slots[order[j].second]=j;
        }
        std::pmr::vector<cuda_clipper::LocalMinimum> sorted(n+1,mem);
        for(unsigned j=0;j<n;++j) sorted[j].Y=ys[order[j].second];
        DeviceBuffer<cuda_clipper::LocalMinimum> minima(n+1);
        DeviceBuffer<unsigned> indices(n),invalid(1),pending(1);
        DeviceBuffer<EdgeLoad> loads(jobs.size());
        DeviceBuffer<BeamEpoch> script(epochs.size());
        DeviceBuffer<PartArena> layout(arenas.size());
        DeviceBuffer<ReplaySweep> states(arenas.size());
        DeviceBuffer<ReplayControl> control(1);
        DeviceBuffer<cuda_clipper::WorkspacePages> pages(1);
        DeviceBuffer<StreamProgress> monitor(1);
        auto pool = std::make_unique<DeviceBuffer<unsigned char>>(pool_bytes);
        const auto free = device_budget->remaining();
        reserved = std::min<std::uint64_t>(target, free - free / 16) & ~size_t(15);
        if (reserved <= tape || reserved - tape < 65536) {
            device_budget->reject(tape + 65536);
            throw std::runtime_error("CUDA streamed coverage: one topology page cannot be admitted");
        }
        const auto live_bytes = (live_slots * sizeof(cuda_clipper::TEdge*) + 15) & ~size_t(15);
        const auto order_bytes = (live_slots * sizeof(std::uint64_t) + 15) & ~size_t(15);
        const auto extra = live_bytes + order_bytes +
            arenas.size() * cuda_clipper::kBeamEndpoints * sizeof(cuda_clipper::BeamEndpoint);
        const bool parallel_projection = live_slots && extra <= free - free / 16 - reserved;
        const auto projection_bytes = parallel_projection ? extra : 0;
        const auto spare = free - free / 16 - reserved - projection_bytes;
        // Optional scratch never takes pages from the exact contour sweep.
        const auto horizontal_bytes = std::min<size_t>(1u << 20, spare / arenas.size()) & ~size_t(15);
        const auto horizontal_index = horizontal_bytes >= (64u << 10) ? horizontal_bytes : 0;
        DeviceBuffer<unsigned char> topology(reserved + projection_bytes + horizontal_index * arenas.size());
        auto** live = parallel_projection && live_slots ?
            reinterpret_cast<cuda_clipper::TEdge**>(topology.get() + reserved) : nullptr;
        auto* order_labels = parallel_projection ?
            reinterpret_cast<std::uint64_t*>(topology.get() + reserved + live_bytes) : nullptr;
        auto* endpoints = parallel_projection ?
            reinterpret_cast<cuda_clipper::BeamEndpoint*>(topology.get() + reserved + live_bytes + order_bytes) : nullptr;
        stats.replay_largest_topology_reservation = std::max<std::uint64_t>(stats.replay_largest_topology_reservation, reserved);
        minima.upload(sorted.data(),n+1);
        indices.upload(slots.data(),n);
        layout.upload(arenas.data(),arenas.size());
        loads.upload(jobs.data(),jobs.size());
        script.upload(epochs.data(),epochs.size());
        invalid.clear(1);
        start_stream_parts<<<1,32>>>(layout.get(),arenas.size(),topology.get(),tape,reserved,pages.get(),minima.get(),
                                     live,order_labels,endpoints,
                                     horizontal_index ? topology.get() + reserved + projection_bytes : nullptr,
                                     horizontal_index,control.get(),states.get(),statuses+id);
        // An aligned subwarp per part cooperates on edge projection. The
        // scalar topology leader is still distinct for each part.
        const auto lanes = arenas.size() <= 8 ? 32u : 16u;
        const auto threads = unsigned((arenas.size() * lanes + 31) / 32 * 32);
        int gpu = 0, watchdog = 0;
        check(cudaGetDevice(&gpu), "locate CUDA sweep device");
        check(cudaDeviceGetAttribute(&watchdog, cudaDevAttrKernelExecTimeout, gpu), "check CUDA sweep watchdog");
        const unsigned passes = watchdog ? 1 : 8;
        bool distributed = false;
        if (parallel_projection && arenas.size() >= 4 && band.vertices >= (256u << 10)) {
            int cooperative = 0;
            check(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, gpu), "check cooperative scan support");
            if (cooperative) {
                int per_sm = 0, multiprocessors = 0;
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, advance_stream_epochs<true>, 32, 0),
                      "plan cooperative scan occupancy");
                check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, gpu), "count CUDA multiprocessors");
                distributed = arenas.size() <= size_t(per_sm) * multiprocessors;
            }
        }
        DeviceBuffer<SharedBeams> grid_beams(distributed ? 1 : 0);
        BlockingStreamWait completion;
        StreamProgress position{};
        do {
            if (distributed) {
                const auto launch_grid = [&](auto... args) {
                    void* arguments[]{static_cast<void*>(&args)...};
                    return cudaLaunchCooperativeKernel(
                        reinterpret_cast<const void*>(advance_stream_epochs<true>),dim3(arenas.size()),dim3(32),
                        arguments,0,cudaStreamPerThread);
                };
                const auto status = launch_grid(loads.get(),unsigned(jobs.size()),script.get(),unsigned(epochs.size()),
                    paths.get(),bands.get()+id/2,dir,indices.get(),pool->get(),minima.get(),control.get(),states.get(),
                    statuses+id,monitor.get(),passes,32u,grid_beams.get(),invalid.get());
                if (status == cudaErrorNotSupported || status == cudaErrorCooperativeLaunchTooLarge) {
                    // These refusals do not launch any work or move the cursor.
                    (void)cudaGetLastError();
                    distributed = false;
                } else check(status,"launch distributed CUDA scan");
            }
            if (!distributed) advance_stream_epochs<false><<<1,threads>>>(loads.get(),jobs.size(),script.get(),epochs.size(),
                paths.get(),bands.get()+id/2,dir,indices.get(),pool->get(),minima.get(),control.get(),states.get(),
                statuses+id,monitor.get(),passes,lanes,nullptr,nullptr);
            completion.wait("advance CUDA streamed contours");
            monitor.download(&position,1);
            if (position.invalid) throw std::runtime_error("streamed source minima did not match the full-layer proof");
            const auto done = position.epoch < epochs.size() ? epochs[position.epoch].first : jobs.size();
            progress("replay-source-paths",done,jobs.size());
        } while (!position.complete);
        Status swept;
        check(cudaMemcpy(&swept, statuses + id, sizeof(swept), cudaMemcpyDeviceToHost), "finish streamed scanbeams");
        if (swept != Status::ok) return {};
        pending.clear(1);
        DeviceBuffer<JoinRequest> requested(arenas.size());
        orient_stream_parts<<<arenas.size(),128>>>(states.get(),pending.get(),requested.get());
        unsigned joins = 0;
        std::uint64_t join_total = 0;
        pending.download(&joins,1);
        if (joins) {
            // The sweep no longer uses the source edges. Recycle their
            // admitted storage for contour repair instead of reserving an
            // extra large arena or scanning every historical contour.
            std::pmr::vector<JoinRequest> sizes(arenas.size(), mem);
            requested.download(sizes.data(), sizes.size());
            if (joins >= 512) {
                try {
                    if (auto projected = try_closed_contour_scopes(states,sizes,band,dir,completion)) {
                        DeviceBuffer<ReplayUse> measured(1);
                        measure_replay<<<1,1>>>(states.get(),arenas.size(),measured.get());
                        ReplayUse used{};
                        measured.download(&used,1);
                        stats.replay_largest_topology_used = std::max<std::uint64_t>(stats.replay_largest_topology_used,used.topology);
                        return projected;
                    }
                } catch (const WorkspaceLimit&) {
                    // The original contour state is still available.
                }
            }
            std::pmr::vector<JoinWorkspace> work(arenas.size(), mem);
            size_t used = 0;
            for (size_t i = 0; i < sizes.size(); ++i) {
                join_total += sizes[i].joins;
                const auto bytes = (sizes[i].repair_bytes + 15) & ~size_t(15);
                if (bytes <= pool_bytes - used) {
                    work[i] = {used, bytes, 0, 0};
                    used += bytes;
                }
            }
            auto free_rings = pool_bytes - used;
            unsigned active_rings = 0;
            using Index = cuda_clipper::ContourIndex;
            for (size_t i = 0; i < sizes.size(); ++i) {
                const auto& need = sizes[i];
                if (need.points < Index::min_points || need.points > INT_MAX || need.joins < Index::min_joins) continue;
                const auto bytes = Index::bytes(need.points + 64);
                if (bytes > free_rings) continue;
                work[i].ring_bytes = bytes;
                free_rings -= bytes;
                ++active_rings;
            }
            for (size_t i = 0; i < work.size(); ++i) {
                auto& part = work[i];
                if (!part.ring_bytes) continue;
                const auto& need = sizes[i];
                const auto target_bytes = Index::bytes(need.points + 4ull * need.joins);
                const auto extra = std::min(target_bytes - part.ring_bytes, (free_rings / active_rings) & ~size_t(15));
                part.rings = used;
                part.ring_bytes += extra;
                used += part.ring_bytes;
                free_rings -= extra;
                --active_rings;
            }
            DeviceBuffer<JoinWorkspace> repair(work.size());
            repair.upload(work.data(),work.size());
            for (unsigned first = 0; first < joins; first += 256) {
                join_stream_parts<<<arenas.size(),128>>>(states.get(),first,first+256,pool->get(),repair.get());
                completion.wait("join streamed contours");
                progress("replay-contour-joins",first,joins);
            }
        }
        pool.reset();
        invalid.clear(1);
        progress("replay-emit",dir,2,true);
        // Keep the completed linked contours. A large sidecar must not force
        // two additional full sweeps just to size and then fill its packet.
        DeviceBuffer<PolyTree> trees(arenas.size());
        DeviceBuffer<GeometryCounts> counts(1);
        counts.clear(1);
        seal_stream_parts<<<arenas.size(),128>>>(states.get(),trees.get(),{counts.get(),nullptr,nullptr,INT_MAX,INT_MAX},
                                                invalid.get());
        unsigned bad = 0;
        invalid.download(&bad,1);
        static_assert(sizeof(Status) == sizeof(unsigned));
        if (bad) {
            check(cudaMemcpy(statuses+id, invalid.get(), sizeof(Status), cudaMemcpyDeviceToDevice), "check streamed contour links");
            return {};
        }
        GeometryCounts size{};
        counts.download(&size,1);
        auto result = std::make_unique<DeviceGeometry>(size.rows,size.vertices);
        emit_sealed_parts<<<arenas.size(),1>>>(states.get(),trees.get(),band.task.origin,band.layer,dir,result->sink(),invalid.get());
        check(cudaMemcpy(statuses+id, invalid.get(), sizeof(Status), cudaMemcpyDeviceToDevice), "finish streamed contours");
        invalid.download(&bad,1);
        if (bad) return {};
        const auto actual = result->size();
        if (actual.rows != size.rows || actual.vertices != size.vertices || actual.holes != size.holes)
            throw std::runtime_error("sealed replay contours changed during emission");
        DeviceBuffer<ReplayUse> measured(1);
        measure_replay<<<1,1>>>(states.get(), arenas.size(), measured.get());
        ReplayUse used{};
        measured.download(&used, 1);
        stats.replay_largest_topology_used = std::max<std::uint64_t>(stats.replay_largest_topology_used, used.topology);
        progress("replay-topology-bytes", used.topology, reserved, true);
        if (distributed) progress("replay-distributed-parts", arenas.size(), arenas.size(), true);
        if (used.indexed_joins) progress("replay-indexed-joins", used.indexed_joins, join_total, true);
        if (used.paired_beams) progress("replay-paired-crossing-beams",used.paired_beams,used.paired_beams,true);
        if (used.frontier_beams) progress("replay-frontier-crossing-beams",used.frontier_beams,used.frontier_beams,true);
        if (used.quiet_beams) progress("replay-quiet-foreign-beams",used.quiet_beams,used.quiet_beams,true);
        return result;
    }
};
