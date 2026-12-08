#pragma once

// Project pre-join contours, not source polygons. Closed box contact,
// aliases, ancestry and every pending join are dependencies. The old
// sweep remains private and unchanged until all copied scopes finish.
struct ClosedPartSpan { unsigned first, stop, join_first, join_stop; };
struct ClosedRef {
    const cuda_clipper::OutRec* source;
    unsigned base, parent, alias;
};
struct ClosedJoinRef { const cuda_clipper::Join* source; unsigned first, second; };

__global__ void inspect_closed_scopes(const ReplaySweep* states, const ClosedPartSpan* spans,
        ClosedRef* records, ClosedJoinRef* joins, SpatialRef* bounds, unsigned* lengths,
        unsigned max_points, unsigned* refused) {
    const auto part = blockIdx.x;
    const auto extent = spans[part];
    const auto& source = states[part].clipper;
    const auto count = extent.stop-extent.first;
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        const auto* row = source.ClosedRecord(i);
        const auto parent = row->FirstLeft ? row->FirstLeft->Ordinal-1 : UINT_MAX;
        if (unsigned(row->Idx) >= count || (row->FirstLeft && parent >= count)) {
            atomicExch(refused,1u);
            continue;
        }
        const auto id = extent.first+i;
        records[id] = {row,extent.first,row->FirstLeft ? extent.first+parent : UINT_MAX,extent.first+unsigned(row->Idx)};
        Box box = empty_box();
        unsigned n = 0;
        if (auto* p = row->Pts) {
            do {
                box = box_union(box,{p->Pt.X,p->Pt.Y,p->Pt.X,p->Pt.Y});
                if (unsigned(p->Idx) >= count || ++n > max_points) { atomicExch(refused,1u); break; }
                p = p->Next;
            } while (p != row->Pts);
        }
        bounds[id] = {box,part,id};
        lengths[id+1] = n;
    }
    for (unsigned i = extent.join_first+threadIdx.x; i < extent.join_stop; i += blockDim.x) {
        const auto* join = source.ClosedJoin(i-extent.join_first);
        const auto a = unsigned(join->OutPt1->Idx), b = unsigned(join->OutPt2->Idx);
        if (a >= count || b >= count) { atomicExch(refused,1u); continue; }
        joins[i] = {join,extent.first+a,extent.first+b};
    }
}

struct LiveClosedRef {
    const ClosedRef* records;
    __host__ __device__ bool operator()(unsigned i) const { return records[i].source->Pts != nullptr; }
};

struct ClosedBoxRef {
    const SpatialRef* items;
    __host__ __device__ SpatialRef operator()(unsigned i) const { return items[i]; }
};

__global__ void connect_closed_dependencies(unsigned* parent, const ClosedRef* rows, unsigned count,
                                             const ClosedJoinRef* joins, unsigned join_count) {
    const auto i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < count) {
        const auto r = rows[i];
        if (i != r.alias) link_boxes(parent,i,r.alias);
        if (r.parent != UINT_MAX) link_boxes(parent,i,r.parent);
        if (auto* p = r.source->Pts) do {
            const auto owner = r.base+unsigned(p->Idx);
            if (owner != i) link_boxes(parent,i,owner);
            p = p->Next;
        } while (p != r.source->Pts);
    }
    if (i < join_count) link_boxes(parent,joins[i].first,joins[i].second);
}

struct ClosedLayout { unsigned scope, index; };

__global__ void layout_closed_scopes(const std::uint64_t* members, const unsigned* starts, const unsigned* positions,
        ClosedLayout* layout, unsigned* point_sizes) {
    const unsigned g = blockIdx.x;
    unsigned n = 0;
    for (unsigned i = starts[g]+threadIdx.x; i < starts[g+1]; i += blockDim.x) {
        const unsigned row = unsigned(members[i]);
        layout[row] = {g,i-starts[g]};
        n += positions[row+1]-positions[row];
    }
    if (n) atomicAdd(point_sizes+g,n);
}

__global__ void route_closed_joins(const ClosedJoinRef* joins, unsigned count, const ClosedLayout* layout,
                                  std::uint64_t* keys, unsigned* sizes) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const unsigned group = layout[joins[i].first].scope;
    keys[i] = (std::uint64_t(group)<<32)|i;
    atomicAdd(sizes+group+1,1u);
}

__global__ void closed_scope_sizes(const unsigned* rows, const unsigned* joins, const unsigned* points, unsigned groups,
                                   size_t* scratch, unsigned* refused) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= groups) return;
    const auto count = rows[i+1]-rows[i], merges = joins[i+1]-joins[i];
    if (count > 4096 || merges > 8192 || points[i] > (1u<<18)) atomicExch(refused,1u);
    scratch[i+1] = 4096 + 512ull*(count+merges) + 96ull*points[i];
}

using ClosedPoint = cuda_clipper::OutPt;
using ClosedRecord = cuda_clipper::OutRec;
using ClosedJoin = cuda_clipper::Join;

__global__ void clone_closed_rings(const ClosedRef* records, unsigned count, const unsigned* positions,
        const ClosedLayout* layout, ClosedRecord* output, ClosedPoint* points, std::uint64_t* addresses, unsigned* seq,
        unsigned* refused) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const auto r = records[i];
    auto copy = *r.source;
    copy.FirstLeft = r.parent == UINT_MAX ? nullptr : output+r.parent;
    copy.Idx = layout[r.alias].index;
    copy.Ordinal = layout[i].index+1;
    copy.PolyNd = nullptr;
    copy.LiveA = copy.LiveB = nullptr;
    const auto begin = positions[i], stop = positions[i+1];
    auto* p = r.source->Pts;
    copy.Pts = p ? points+begin : nullptr;
    copy.BottomPt = nullptr;
    for (unsigned j = begin; j < stop; ++j, p = p->Next) {
        auto* q = points+j;
        *q = {int(layout[r.base+unsigned(p->Idx)].index),0,p->Pt,
              points+(j+1 == stop ? begin : j+1),points+(j == begin ? stop-1 : j-1)};
        addresses[j] = reinterpret_cast<std::uint64_t>(p);
        seq[j] = j;
        if (p == r.source->BottomPt) copy.BottomPt = q;
    }
    if (r.source->Pts && r.source->BottomPt && !copy.BottomPt) atomicExch(refused,1u);
    output[i] = copy;
}

__device__ ClosedPoint* cloned_closed_point(const ClosedPoint* source, const std::uint64_t* addresses,
        const unsigned* seq, unsigned count, ClosedPoint* points) {
    const auto key = reinterpret_cast<std::uint64_t>(source);
    unsigned first = 0, last = count;
    while (first < last) {
        const auto mid = first+(last-first)/2;
        if (addresses[mid] < key) first = mid+1; else last = mid;
    }
    return first < count && addresses[first] == key ? points+seq[first] : nullptr;
}

__global__ void clone_closed_joins(const ClosedJoinRef* joined, unsigned count, const std::uint64_t* addresses,
        const unsigned* seq, unsigned vertices, ClosedPoint* points, ClosedJoin* output, unsigned* refused) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const auto& join = *joined[i].source;
    auto* a = cloned_closed_point(join.OutPt1,addresses,seq,vertices,points);
    auto* b = cloned_closed_point(join.OutPt2,addresses,seq,vertices,points);
    if (!a || !b) atomicExch(refused,1u);
    else output[i] = {a,b,join.OffPt};
}

__global__ void repair_closed_scopes(ReplaySweep* scopes, const size_t* offsets, unsigned char* workspace,
        ClosedRecord* records, const std::uint64_t* members, const unsigned* record_starts,
        ClosedJoin* joins, const std::uint64_t* order, const unsigned* join_starts, unsigned groups) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= groups) return;
    auto& state = *::new (scopes+i) ReplaySweep(workspace+offsets[i],offsets[i+1]-offsets[i]);
    state.clipper.JoinClosedScope(records,members+record_starts[i],record_starts[i+1]-record_starts[i],
                                  joins,order+join_starts[i],join_starts[i+1]-join_starts[i]);
}

std::unique_ptr<DeviceGeometry> try_closed_contour_scopes(const DeviceBuffer<ReplaySweep>& source,
        const std::pmr::vector<JoinRequest>& requests, const ReplayBand& band, unsigned dir,
        const BlockingStreamWait& completion) {
    std::pmr::vector<ClosedPartSpan> spans(host_allocator());
    std::uint64_t record_count = 0, join_count = 0, point_count = 0;
    for (const auto& request : requests) {
        const auto first = record_count, join_first = join_count;
        record_count += request.records;
        join_count += request.joins;
        point_count += request.points;
        if (record_count > 262144 || join_count > 262144 || point_count > (1u<<21)) return {};
        spans.push_back({unsigned(first),unsigned(record_count),unsigned(join_first),unsigned(join_count)});
    }
    if (join_count < 512 || record_count < 64 || !point_count) return {};
    const auto room = device_budget->remaining();
    if (room < (192u<<20) || 128*record_count+72*point_count+64*join_count > room/2) return {};
    const unsigned n = unsigned(record_count), joins = unsigned(join_count);
    DeviceBuffer<ClosedRef> refs(n);
    DeviceBuffer<ClosedJoinRef> join_refs(joins);
    DeviceBuffer<unsigned> positions(n+1), parent(n), flags(1);
    positions.clear(1);
    flags.clear(1);
    const auto positions_end = positions.begin()+n+1;
    {
        DeviceBuffer<ClosedPartSpan> parts(spans.size());
        parts.upload(spans.data(),spans.size());
        DeviceBuffer<SpatialRef> raw_bounds(n);
        inspect_closed_scopes<<<spans.size(),128>>>(source.get(),parts.get(),refs.get(),join_refs.get(),raw_bounds.get(),
                                                 positions.get(),unsigned(point_count),flags.get());
        unsigned bad = 0;
        flags.download(&bad,1);
        if (bad) { progress("replay-contour-snapshot-declined",n,joins,true); return {}; }
        const auto ord = thrust::make_counting_iterator(0u);
        const auto live = unsigned(thrust::count_if(policy_device(),ord,ord+n,LiveClosedRef{refs.get()}));
        if (live < 64) return {};
        ContextTree tree(live);
        const auto boxes = thrust::make_transform_iterator(ord,ClosedBoxRef{raw_bounds.get()});
        thrust::copy_if(policy_device(),boxes,boxes+n,ord,thrust::device_pointer_cast(tree.refs()),LiveClosedRef{refs.get()});
        const auto origin = band.task.origin;
        const auto h = Box{band.box.x0-origin.x,band.box.y0-origin.y,band.box.x1-origin.x,band.box.y1-origin.y};
        std::pmr::vector<LayerInfo> frames(spans.size(),LayerInfo{h,1,0},host_allocator());
        DeviceBuffer<LayerInfo> layers(frames.size());
        layers.upload(frames.data(),frames.size());
        tree.build(layers.get());
        init_parents<<<blocks(n),256>>>(parent.get(),n);
        connect_boxes<<<blocks(live),256>>>(tree.view(),parent.get(),flags.get());
        connect_closed_dependencies<<<blocks(std::max(n,joins)),256>>>(parent.get(),refs.get(),n,join_refs.get(),joins);
        flags.download(&bad,1);
        if (bad) { progress("replay-contour-contact-declined",live,joins,true); return {}; }
    }
    thrust::inclusive_scan(policy_device(),positions.begin()+1,positions_end,positions.begin()+1);
    unsigned vertices = 0;
    check(cudaMemcpy(&vertices,positions.get()+n,sizeof(vertices),cudaMemcpyDeviceToHost),"size copied contour points");
    if (!vertices || vertices != point_count) {
        progress("replay-contour-count-declined",vertices,point_count,true);
        return {};
    }
    DeviceBuffer<std::uint64_t> members(n), ordered_joins(joins);
    pack_closed_members<<<blocks(n),256>>>(parent.get(),n,members.get());
    thrust::sort(policy_device(),members.begin(),members.begin()+n);
    DeviceBuffer<unsigned> rstarts(n+1);
    const auto ids = thrust::make_counting_iterator(0u);
    const auto end = thrust::copy_if(policy_device(),ids,ids+n,rstarts.begin(),StartsGroup{members.get()});
    const auto groups = unsigned(end-rstarts.begin());
    if (groups < 32 || groups > 32768) {
        progress("replay-contour-scopes-declined",groups,joins,true);
        return {};
    }
    rstarts.upload(&n,1,groups);
    DeviceBuffer<unsigned> points_per_scope(groups), jstarts(groups+1);
    points_per_scope.clear(groups);
    jstarts.clear(groups+1);
    DeviceBuffer<ClosedLayout> layout(n);
    layout_closed_scopes<<<groups,32>>>(members.get(),rstarts.get(),positions.get(),layout.get(),points_per_scope.get());
    route_closed_joins<<<blocks(joins),256>>>(join_refs.get(),joins,layout.get(),ordered_joins.get(),jstarts.get());
    thrust::sort(policy_device(),ordered_joins.begin(),ordered_joins.begin()+joins);
    thrust::inclusive_scan(policy_device(),jstarts.begin()+1,jstarts.begin()+groups+1,jstarts.begin()+1);
    DeviceBuffer<size_t> scratch_sizes(groups+1);
    scratch_sizes.clear(1);
    closed_scope_sizes<<<blocks(groups),256>>>(rstarts.get(),jstarts.get(),points_per_scope.get(),groups,scratch_sizes.get(),flags.get());
    unsigned bad = 0;
    flags.download(&bad,1);
    if (bad) { progress("replay-contour-scope-size-declined",groups,joins,true); return {}; }
    thrust::inclusive_scan(policy_device(),scratch_sizes.begin()+1,scratch_sizes.begin()+groups+1,scratch_sizes.begin()+1);
    size_t scratch_bytes = 0;
    check(cudaMemcpy(&scratch_bytes,scratch_sizes.get()+groups,sizeof(scratch_bytes),cudaMemcpyDeviceToHost),"size copied joins");
    if (scratch_bytes > std::min<std::uint64_t>(192u<<20,device_budget->remaining()/3)) return {};
    DeviceBuffer<ClosedRecord> copied_records(n);
    DeviceBuffer<ClosedPoint> copied_points(vertices);
    DeviceBuffer<ClosedJoin> copied_joins(joins);
    {
        DeviceBuffer<std::uint64_t> original_addresses(vertices);
        DeviceBuffer<unsigned> copied_index(vertices);
        clone_closed_rings<<<blocks(n),256>>>(refs.get(),n,positions.get(),layout.get(),copied_records.get(),copied_points.get(),
                                            original_addresses.get(),copied_index.get(),flags.get());
        thrust::sort_by_key(policy_device(),original_addresses.begin(),original_addresses.begin()+vertices,copied_index.begin());
        clone_closed_joins<<<blocks(joins),256>>>(join_refs.get(),joins,original_addresses.get(),copied_index.get(),vertices,
                                               copied_points.get(),copied_joins.get(),flags.get());
        flags.download(&bad,1);
        if (bad) { progress("replay-contour-copy-declined",groups,joins,true); return {}; }
    }
    DeviceBuffer<unsigned char> workspace(scratch_bytes);
    DeviceBuffer<ReplaySweep> scopes(groups);
    repair_closed_scopes<<<blocks(groups),256>>>(scopes.get(),scratch_sizes.get(),workspace.get(),copied_records.get(),
        members.get(),rstarts.get(),copied_joins.get(),ordered_joins.get(),jstarts.get(),groups);
    DeviceBuffer<PolyTree> trees(groups);
    DeviceBuffer<GeometryCounts> counts(1);
    counts.clear(1);
    seal_stream_parts<<<groups,128>>>(scopes.get(),trees.get(),{counts.get(),nullptr,nullptr,INT_MAX,INT_MAX},flags.get());
    completion.wait("finish projected contour scopes");
    flags.download(&bad,1);
    if (bad) { progress("replay-contour-scope-sweep-declined",bad,joins,true); return {}; }
    GeometryCounts size{};
    counts.download(&size,1);
    auto geometry = std::make_unique<DeviceGeometry>(size.rows,size.vertices);
    emit_sealed_parts<<<groups,1>>>(scopes.get(),trees.get(),band.task.origin,band.layer,dir,geometry->sink(),flags.get());
    flags.download(&bad,1);
    if (bad) return {};
    const auto actual = geometry->size();
    if (actual.rows != size.rows || actual.vertices != size.vertices || actual.holes != size.holes) return {};
    progress("replay-projected-contour-scopes",groups,joins,true);
    return geometry;
}
