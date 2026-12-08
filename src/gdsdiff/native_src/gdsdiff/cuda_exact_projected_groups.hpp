#pragma once

// These jobs share the full band's beam levels and minima ranks. They do
// not share an active edge list: disjoint group extents certify that no
// edge, winding count, join or contour owner can cross between jobs.
constexpr unsigned kProjectedGroupVertices = 2048;

__global__ void projected_group_jobs(const Record* records, const std::uint64_t* members,
        const unsigned* starts, const std::uint64_t* vertices, const OrthogonalJob* bounds, unsigned groups,
        unsigned old_count, Point origin, SpatialRef* boxes, PathRef* paths, SweepTask* tasks,
        size_t* scratch, size_t* path_scratch, long long* group_x, unsigned* flags) {
    const unsigned g = blockIdx.x;
    const unsigned first = starts[g], last = starts[g+1];
    const auto n = vertices[last]-vertices[first];
    if (n > kProjectedGroupVertices) {
        if (!threadIdx.x) atomicExch(flags, 1u);
        return;
    }
    if (!threadIdx.x) {
        boxes[g] = {bounds[g].box,bounds[g].layer,g};
        group_x[g] = bounds[g].box.x0;
        unsigned mid = first;
        while (mid < last && unsigned(members[mid]) < old_count) ++mid;
        for (unsigned side = 0; side < 2; ++side) {
            tasks[2*g+side] = {origin,first,mid,last,side,cuda_clipper::ctDifference};
            scratch[2*g+side+1] = local_diagonal_bytes(unsigned(n));
        }
    }
    bool diagonal = false;
    for (unsigned i = first+threadIdx.x; i < last; i += blockDim.x) {
        const auto path = records[unsigned(members[i])].path;
        paths[i] = path;
        path_scratch[i+1] = 512 + 320ull * path.count;
        for (unsigned j = 0,k = path.count-1; !diagonal && j < path.count; k=j++) {
            const auto a = path.points[k], b = path.points[j];
            diagonal = a.x != b.x && a.y != b.y;
        }
    }
    if (__syncthreads_or(diagonal) && !threadIdx.x) atomicExch(flags+1, 1u);
}

__global__ void prove_disjoint_projected_extents(BoxTree groups, unsigned* invalid) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups.count) return;
    const auto ref = groups.refs[i];
    unsigned hits = 0;
    if (!groups.query(ref.box, ref.layer, [&] __device__ (SpatialRef) { ++hits; }, 1) || hits != 1)
        atomicExch(invalid, 1u);
}

__global__ void projected_beam_levels(const PathRef* paths, const std::uint64_t* vertices, Point origin,
        const size_t* offsets, unsigned char* scratch, unsigned first, unsigned stop, size_t base,
        long long* levels, RequeuedBeam* candidates, unsigned* invalid) {
    const unsigned i = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stop) return;
    const auto src = paths[i];
    Workspace workspace{scratch+offsets[i]-base,offsets[i+1]-offsets[i]};
    cuda_clipper::ClipperBase clipper(workspace);
    Path path(workspace);
    add_polygon(workspace,clipper,path,src,origin,cuda_clipper::ptSubject);
    unsigned count = 0, hints = 0;
    auto* out = levels+2*vertices[i];
    auto* repeat = candidates+vertices[i];
    const auto add = [&](long long y) {
        if (count >= 2ull * src.count) return false;
        out[count++] = y;
        return true;
    };
    auto queued = LLONG_MIN;
    if (!workspace.ok() || !visit_sweep_topology(clipper, src.count,
            [&](unsigned minimum, long long y) {
                const auto lm = clipper.minimum(minimum);
                return queued == LLONG_MIN && lm.LeftBound && lm.RightBound && add(y);
            },
            [&](const SweepEdge& edge) {
                const bool horizontal = edge.bottom.y == edge.top.y;
                if (queued != LLONG_MIN) {
                    if (edge.first || horizontal || queued != edge.bottom.y || hints == src.count) return false;
                    repeat[hints++] = {queued,edge.top.y};
                    queued = LLONG_MIN;
                }
                if (edge.first && horizontal) {
                    if (!edge.bound) return false;
                    if (!edge.last) queued = edge.bottom.y;
                }
                return horizontal || add(edge.top.y);
            }) || queued != LLONG_MIN)
        atomicExch(invalid, 1u);
}

__device__ unsigned find_projected_beam(const long long* beams, unsigned first, unsigned end, long long y) {
    while (first < end) {
        const auto mid = first+(end-first)/2;
        if (beams[mid] > y) first = mid+1; else end = mid;
    }
    return first;
}

__global__ void mark_requeued_beams(const RequeuedBeam* candidates, unsigned count, const long long* distinct,
                                    unsigned levels, unsigned* hints) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count || candidates[i].bottom == LLONG_MIN) return;
    const auto hint = candidates[i];
    const auto at = find_projected_beam(distinct,0,levels,hint.bottom);
    if (at+1 < levels && distinct[at] == hint.bottom && distinct[at+1] == hint.top)
        atomicExch(hints+at+1,1u);
}

__global__ void expand_projected_schedule(const long long* distinct, const unsigned* hints, unsigned count,
                                          long long* schedule, unsigned* written) {
    *written = expand_requeued_beams(distinct,hints,count,schedule);
}

constexpr unsigned kProjectedJobEvents = 32768;

enum class ProjectedPass { independent, count, record, replay };

struct ProjectedTrace {
    ProjectedPass pass = ProjectedPass::independent;
    std::uint64_t* offsets = nullptr;
    const long long* group_x = nullptr;
    ProjectedEvent* events = nullptr;
    const unsigned* raw_order = nullptr;
};

__device__ unsigned projected_edge_id(const unsigned char* base, const cuda_clipper::TEdge* edge) {
    return unsigned(reinterpret_cast<const unsigned char*>(edge)-base);
}

__device__ __noinline__ bool finish_projected_trace(Clipper& clipper, ProjectedTrace trace, const unsigned char* base,
        unsigned task, unsigned beam, long long y, unsigned& used, unsigned limit) {
    const auto n = clipper.intersections();
    if (n > limit-used) return false;
    const auto start = trace.pass == ProjectedPass::count ? 0 : trace.offsets[task]+used;
    if (trace.pass == ProjectedPass::record && n) {
        clipper.IndexProjectedEdges();
        for (unsigned j = 0; j < n; ++j) {
            const auto& e = clipper.intersection(j);
            trace.events[start+j] = {e.Pt.X,e.Pt.Y,trace.group_x[task/2],beam,task,unsigned(start+j),e.Pass,e.Order,
                                     projected_edge_id(base,e.Edge1),projected_edge_id(base,e.Edge2),
                                     e.Edge1->LiveIndex,e.Edge2->LiveIndex,0,0,0};
        }
    }
    used += n;
    if (trace.pass != ProjectedPass::replay) return clipper.FinishLocalProjectedBeam(y);
    if (n) {
        // Confirm the discovered tape before any part of the shared order
        // is applied. A local speculative contour is never used as evidence.
        clipper.IndexProjectedEdges();
        for (unsigned j = 0; j < n; ++j) {
            const auto& e = clipper.intersection(j);
            const auto& expected = trace.events[trace.raw_order[start+j]];
            if (expected.beam != beam || expected.task != task || expected.x != e.Pt.X || expected.y != e.Pt.Y ||
                expected.pass != e.Pass || expected.order != e.Order || expected.first_rank != e.Edge1->LiveIndex ||
                expected.second_rank != e.Edge2->LiveIndex || expected.first_edge != projected_edge_id(base,e.Edge1) ||
                expected.second_edge != projected_edge_id(base,e.Edge2)) return false;
        }
        for (unsigned j = 0; j < n; ++j) {
            const auto raw = trace.events[start+j].raw-start;
            if (raw >= n) return false;
            auto e = clipper.intersection(raw);
            if (e.Edge1->NextInAEL != e.Edge2 && e.Edge2->NextInAEL != e.Edge1) return false;
            clipper.ApplyShared(e);
        }
    }
    clipper.FinishSharedBeam(y);
    return true;
}

__global__ void sweep_projected_groups(const PathRef* paths, const SweepTask* tasks,
        const unsigned* rank_offsets, const unsigned* ranks, unsigned ranks_stride,
        const long long* beams, unsigned beam_count, const size_t* offsets, unsigned char* scratch,
        unsigned first, unsigned stop, size_t base, GeometrySink sink, Status* statuses, unsigned* declined,
        ProjectedTrace trace) {
    const unsigned i = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stop) return;
    auto* arena = scratch+offsets[i]-base;
    Workspace workspace{arena,offsets[i+1]-offsets[i]};
    Clipper clipper(workspace);
    PolyTree result(workspace);
    const auto task = tasks[i];
    prepare_sweep(paths,task,workspace,clipper,task.kind!=0,rank_offsets,ranks+task.kind*ranks_stride);
    clipper.StartShared(task.operation);
    long long y = 0;
    bool proved = workspace.ok();
    unsigned used = 0;
    const bool discovering = trace.pass == ProjectedPass::count || trace.pass == ProjectedPass::record;
    const unsigned limit = trace.pass == ProjectedPass::independent || trace.pass == ProjectedPass::count
        ? kProjectedJobEvents : unsigned(trace.offsets[i+1]-trace.offsets[i]);
    if (workspace.ok() && clipper.next_y(y)) {
        unsigned beam = find_projected_beam(beams,0,beam_count,y);
        proved = beam < beam_count && beams[beam] == y;
        if (proved) clipper.SeedShared(y);
        unsigned work = 32768;
        while (proved && workspace.ok() && clipper.next_y(y)) {
            // A local level missing from the full schedule declines. Skip
            // foreign levels only when this active list cannot change.
            if (!work || ++beam == beam_count || y > beams[beam]) { proved=false; break; }
            if (y != beams[beam] && (!clipper.NeedsSharedBeam(y,beams[beam]) || clipper.IgnoreForeignProjection(y))) {
                beam = find_projected_beam(beams,beam+1,beam_count,y);
                if (beam == beam_count || beams[beam] != y) { proved=false; break; }
            }
            --work;
            clipper.CollectShared(beams[beam]);
            proved = workspace.ok() && (trace.pass == ProjectedPass::independent
                ? clipper.FinishIndependentBeam(beams[beam])
                : finish_projected_trace(clipper,trace,arena,i,2*beam+task.kind,beams[beam],used,limit));
        }
        proved = proved && clipper.ProjectedSweepComplete();
        if (proved && workspace.ok() && !discovering && clipper.Finish(result)) {
            emit_tree(workspace,result,task.origin,0,task.kind,sink);
        }
    }
    if ((trace.pass == ProjectedPass::record || trace.pass == ProjectedPass::replay) && used != limit) proved = false;
    if (trace.pass == ProjectedPass::count) trace.offsets[i+1] = used;
    if (!proved || (!workspace.ok() && workspace.status != Status::output_exhausted)) {
        atomicAdd(declined,1u);
        if (statuses) statuses[i] = Status::ok;
    } else if (statuses) statuses[i] = workspace.status;
}

struct ProjectedEndpointOrder {
    const ProjectedEvent* events;
    __host__ __device__ static unsigned rank(const ProjectedEvent& event, unsigned endpoint) {
        return endpoint & 1 ? event.second_rank : event.first_rank;
    }
    __host__ __device__ bool operator()(unsigned a, unsigned b) const {
        const auto& u = events[a/2];
        const auto& v = events[b/2];
        if (u.beam != v.beam) return u.beam < v.beam;
        if (u.task != v.task) return u.task < v.task;
        return rank(u,a) < rank(v,b);
    }
};

__global__ void index_projected_endpoints(ProjectedEvent* events, const unsigned* endpoints,
                                           unsigned count, unsigned* positions) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const unsigned id = endpoints[i];
    auto& event = events[id/2];
    unsigned lo = 0, hi = i;
    const ProjectedEndpointOrder less{events};
    if (!i || less(endpoints[i-1],id)) {
        lo = i;
        positions[i] = less.rank(event,id);
    } else {
        while (lo < hi) {
            const auto mid = lo+(hi-lo)/2;
            if (less(endpoints[mid],id)) lo = mid+1; else hi = mid;
        }
    }
    if (id & 1) event.second_slot = lo; else event.first_slot = lo;
}

struct StartsProjectedBeam {
    const ProjectedEvent* events;
    __host__ __device__ bool operator()(unsigned i) const { return !i || events[i-1].beam != events[i].beam; }
};

__global__ void repair_projected_order(ProjectedEvent* events, const unsigned* starts,
        unsigned active_beams, unsigned* positions, unsigned* declined) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= active_beams) return;
    const auto start = starts[i], count = starts[i+1]-start;
    // Bound speculative work. Large or adversarial contact runs keep the
    // admitted full-band sweep rather than consuming unlimited repair time.
    if (count > 65536 || !order_projected_events(events+start,count,positions,1024+64*count))
        atomicAdd(declined,1u);
}

__global__ void invert_projected_order(const ProjectedEvent* events, unsigned rows, unsigned* raw_index) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < rows) raw_index[events[i].raw] = i;
}

bool order_projected_tape(DeviceBuffer<ProjectedEvent>& events, unsigned count, DeviceBuffer<unsigned>& index,
                          const DeviceBuffer<unsigned>& flags) {
    thrust::sort(policy_device(),events.begin(),events.begin()+count,ProjectedBubbleOrder{});
    {
        DeviceBuffer<unsigned> endpoints(2*count), positions(2*count), starts(count+1);
        thrust::sequence(policy_device(),endpoints.begin(),endpoints.begin()+2*count);
        thrust::sort(policy_device(),endpoints.begin(),endpoints.begin()+2*count,ProjectedEndpointOrder{events.get()});
        index_projected_endpoints<<<blocks(2*count),256>>>(events.get(),endpoints.get(),2*count,positions.get());
        const auto ord = thrust::make_counting_iterator(0u);
        const auto end = thrust::copy_if(policy_device(),ord,ord+count,starts.begin(),StartsProjectedBeam{events.get()});
        const auto active = unsigned(end-starts.begin());
        starts.upload(&count,1,active);
        repair_projected_order<<<blocks(active),256>>>(events.get(),starts.get(),active,positions.get(),flags.get());
        unsigned bad = 0;
        flags.download(&bad,1);
        if (bad) return false;
    }
    thrust::sort(policy_device(),events.begin(),events.begin()+count,ProjectedReplayOrder{});
    invert_projected_order<<<blocks(count),256>>>(events.get(),count,index.get());
    return true;
}

std::unique_ptr<DeviceGeometry> try_projected_groups(const Record* records, const DeviceBuffer<std::uint64_t>& members,
        unsigned count, const DeviceBuffer<LayerInfo>& layers, unsigned old_count, std::uint64_t vertices,
        std::uint64_t budget, ResidentStats& stats, const DeferredCoverage& deferred) {
    if (!deferred.projection || !deferred.path_ids || deferred.path_ids->size() != count ||
        vertices > INT_MAX/2 || 2*vertices*sizeof(long long) > available_workspace(budget)/8) return {};
    const auto start = Clock::now();
    LayerInfo layer{};
    layers.download(&layer,1);
    if (std::uint64_t(layer.box.x1)-std::uint64_t(layer.box.x0) >= orthogonal_coverage::kCoordinateLimit ||
        std::uint64_t(layer.box.y1)-std::uint64_t(layer.box.y0) >= orthogonal_coverage::kCoordinateLimit) return {};
    const Point origin{layer.box.x0,layer.box.y0};
    DeviceBuffer<unsigned> starts(count+1);
    const auto ordinals = thrust::make_counting_iterator(0u);
    const auto ends = thrust::copy_if(policy_device(),ordinals,ordinals+count,starts.begin(),StartsGroup{members.get()});
    const unsigned groups = unsigned(ends-starts.begin());
    if (groups < 64 || groups < vertices / kProjectedGroupVertices) return {};
    check(cudaMemcpy(starts.get()+groups,&count,sizeof(count),cudaMemcpyHostToDevice),"finish projected groups");
    DeviceBuffer<std::uint64_t> positions(count+1);
    positions.clear(1);
    const auto lengths = thrust::make_transform_iterator(members.begin(),GroupSize{records});
    thrust::inclusive_scan(policy_device(),lengths,lengths+count,positions.begin()+1);
    DeviceBuffer<PathRef> paths(count);
    DeviceBuffer<SweepTask> tasks(2u*groups);
    DeviceBuffer<long long> group_x(groups);
    DeviceBuffer<size_t> sweep_sizes(2u*groups+1), path_sizes(count+1);
    sweep_sizes.clear(1);
    path_sizes.clear(1);
    DeviceBuffer<unsigned> flags(2);
    flags.clear(2);
    {
        DeviceBuffer<OrthogonalJob> metadata(groups);
        orthogonal_jobs<<<groups,64>>>(records,members.get(),starts.get(),positions.get(),groups,
                                      metadata.get(),nullptr,nullptr,nullptr);
        ContextTree tree(groups);
        projected_group_jobs<<<groups,32>>>(records,members.get(),starts.get(),positions.get(),metadata.get(),groups,
            old_count,origin,tree.refs(),paths.get(),tasks.get(),sweep_sizes.get(),path_sizes.get(),group_x.get(),flags.get());
        unsigned ready[2]{};
        flags.download(ready,2);
        if (ready[0] || !ready[1]) return {};
        tree.build(layers.get());
        prove_disjoint_projected_extents<<<blocks(groups),256>>>(tree.view(),flags.get());
        flags.download(ready,1);
        if (ready[0]) return {};
    }
    // A probe's workspace or ambiguous event order may decline without
    // altering the exact rounded replay used for the full band.
    std::unique_ptr<DeviceBuffer<long long>> beams;
    unsigned beam_count = 0;
    size_t total_bytes = 0;
    {
        DeviceBuffer<long long> distinct(2*vertices);
        DeviceBuffer<RequeuedBeam> candidates(vertices);
        thrust::fill(policy_device(),distinct.begin(),distinct.begin()+2*vertices,LLONG_MIN);
        thrust::fill(policy_device(),candidates.begin(),candidates.begin()+vertices,RequeuedBeam{LLONG_MIN,LLONG_MIN});
        thrust::inclusive_scan(policy_device(),path_sizes.begin()+1,path_sizes.begin()+count+1,path_sizes.begin()+1);
        check(cudaMemcpy(&total_bytes,path_sizes.get()+count,sizeof(total_bytes),cudaMemcpyDeviceToHost),"size beam extraction");
        {
            const auto batches = workspace_batches(path_sizes,count,total_bytes,available_workspace(budget),stats,
                                                  "CUDA projected beam levels",16u << 20);
            const auto largest = std::max_element(batches.begin(),batches.end(),[](auto a,auto b){return a.bytes<b.bytes;});
            DeviceBuffer<unsigned char> scratch(largest->bytes);
            for (auto batch : batches)
                projected_beam_levels<<<blocks(batch.stop-batch.first),256>>>(paths.get(),positions.get(),origin,path_sizes.get(),
                    scratch.get(),batch.first,batch.stop,batch.base,distinct.get(),candidates.get(),flags.get());
            unsigned bad = 0;
            flags.download(&bad,1);
            if (bad) return {};
        }
        thrust::sort(policy_device(),distinct.begin(),distinct.begin()+2*vertices,thrust::greater<long long>{});
        const auto end = thrust::unique(policy_device(),distinct.begin(),distinct.begin()+2*vertices);
        const unsigned levels = unsigned(end-distinct.begin())-1;  // Drop the unused-slot sentinel.
        if (!levels || levels > UINT_MAX/4) return {};
        DeviceBuffer<unsigned> hints(levels), written(1);
        hints.clear(levels);
        mark_requeued_beams<<<blocks(unsigned(vertices)),256>>>(candidates.get(),unsigned(vertices),distinct.get(),levels,hints.get());
        beams = std::make_unique<DeviceBuffer<long long>>(2ull*levels);
        expand_projected_schedule<<<1,1>>>(distinct.get(),hints.get(),levels,beams->get(),written.get());
        written.download(&beam_count,1);
    }
    DeviceBuffer<unsigned> rank_offsets(count+1);
    std::unique_ptr<DeviceBuffer<unsigned>> ranks;
    unsigned stride = 0;
    {
        auto* mem = host_allocator();
        std::pmr::vector<std::uint64_t> ord(count,mem);
        std::pmr::vector<unsigned> offsets(count+1,mem), data(mem);
        members.download(ord.data(),count);
        const auto& source = *deferred.projection;
        const auto& ids = *deferred.path_ids;
        for (unsigned i = 0; i < count; ++i) {
            const auto id = ids[unsigned(ord[i])];
            offsets[i+1] = offsets[i]+source.offsets[id+1]-source.offsets[id];
        }
        stride = offsets.back();
        data.reserve(2ull*stride+1);
        for (const auto& order : source.rank) for (const auto slot : ord) {
            const auto id = ids[unsigned(slot)];
            data.insert(data.end(),order.begin()+source.offsets[id],order.begin()+source.offsets[id+1]);
        }
        data.push_back(0);
        rank_offsets.upload(offsets.data(),offsets.size());
        ranks = std::make_unique<DeviceBuffer<unsigned>>(data.size());
        ranks->upload(data.data(),data.size());
    }
    flags.clear(1);
    thrust::inclusive_scan(policy_device(),sweep_sizes.begin()+1,sweep_sizes.begin()+2*groups+1,sweep_sizes.begin()+1);
    check(cudaMemcpy(&total_bytes,sweep_sizes.get()+2*groups,sizeof(total_bytes),cudaMemcpyDeviceToHost),"size projected sweeps");
    const BlockingStreamWait completion;
    const size_t target = std::clamp(available_workspace(budget)/8,size_t(32u<<20),size_t(128u<<20));
    GeometryCounts packet{};
    const auto room = std::min<std::uint64_t>(128u<<20,available_workspace(budget)/8);
    const auto trial_rows = 4ull*groups;
    if (trial_rows < INT_MAX && trial_rows*sizeof(GeometryRow) < room) {
        packet.rows = unsigned(trial_rows);
        packet.vertices = unsigned(std::min<std::uint64_t>(vertices+vertices/2,
                                      (room-trial_rows*sizeof(GeometryRow))/sizeof(Point)));
    }
    const auto launch = [&](SweepBatch batch, unsigned char* scratch, GeometrySink sink, Status* statuses,
                            ProjectedTrace trace) {
        constexpr unsigned lanes = 4;
        sweep_projected_groups<<<(batch.stop-batch.first+lanes-1)/lanes,lanes>>>(paths.get(),tasks.get(),
            rank_offsets.get(),ranks->get(),stride,beams->get(),beam_count,sweep_sizes.get(),scratch,
            batch.first,batch.stop,batch.base,sink,statuses,flags.get(),trace);
    };
    const auto collect = [&](ProjectedTrace trace) {
        return counted_batches(sweep_sizes,2*groups,total_bytes,budget,stats,"CUDA projected sweeps",target,true,
            [&](SweepBatch batch, unsigned char* scratch, GeometrySink sink, Status* statuses) {
                launch(batch,scratch,sink,statuses,trace);
            }, packet, &completion,flags.get());
    };
    const auto batches_before = stats.coverage_batches;
    auto geometry = collect({});
    unsigned declined = 0;
    flags.download(&declined,1);
    if (declined || !geometry) {
        stats.projected_declines += declined;
        stats.coverage_batches = batches_before;
        geometry.reset();
        const auto discover = [&](ProjectedTrace trace) {
            flags.clear(1);
            const auto batches = workspace_batches(sweep_sizes,2*groups,total_bytes,available_workspace(budget),stats,
                                                  "CUDA projected crossing tape",target);
            const auto largest = std::max_element(batches.begin(),batches.end(),[](auto a,auto b){return a.bytes<b.bytes;});
            DeviceBuffer<unsigned char> scratch(largest->bytes);
            for (auto batch : batches) {
                launch(batch,scratch.get(),{},nullptr,trace);
                check(cudaGetLastError(),"CUDA projected crossing tape");
            }
            completion.wait("CUDA projected crossing discovery");
            unsigned rejected = 0;
            flags.download(&rejected,1);
            return !rejected;
        };
        DeviceBuffer<std::uint64_t> offsets(2*groups+1);
        offsets.clear(1);
        if (!discover({ProjectedPass::count,offsets.get()})) return {};
        thrust::inclusive_scan(policy_device(),offsets.begin()+1,offsets.begin()+2*groups+1,offsets.begin()+1);
        std::uint64_t needed = 0;
        check(cudaMemcpy(&needed,offsets.get()+2*groups,sizeof(needed),cudaMemcpyDeviceToHost),"size projected crossing tape");
        if (!needed || needed > (1u << 19) ||
            needed * (sizeof(ProjectedEvent)+6*sizeof(unsigned)) > available_workspace(budget)/4) return {};
        DeviceBuffer<ProjectedEvent> events(needed);
        if (!discover({ProjectedPass::record,offsets.get(),group_x.get(),events.get()})) return {};
        DeviceBuffer<unsigned> index(needed);
        if (!order_projected_tape(events,unsigned(needed),index,flags)) return {};
        geometry = collect({ProjectedPass::replay,offsets.get(),nullptr,events.get(),index.get()});
        flags.download(&declined,1);
        if (declined || !geometry) {
            stats.projected_declines += declined;
            return {};
        }
    }
    stats.context_s += elapsed(start);
    stats.projected_groups += groups;
    stats.coverage_tasks += 2*groups;
    stats.context_groups = groups;
    stats.context_records = count;
    return geometry;
}
