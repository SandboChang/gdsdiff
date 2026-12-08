#include "cuda_rational_layer.hpp"
#include "cuda_rational_arrangement.hpp"

#include <future>
#include <new>
#include <thrust/sequence.h>

namespace gdsdiff::cuda_exact {
namespace {

namespace h = hierarchical_input;
namespace r = rational_gpu;
using RationalClock = std::chrono::steady_clock;

double seconds(RationalClock::time_point start) {
    return std::chrono::duration<double>(RationalClock::now()-start).count();
}

struct Placed {
    h::Box box;
    h::Placement transform;
    std::uint64_t offset;
    unsigned ordinal;
    std::uint16_t raw, vertices;
    unsigned char side;
};

struct DecodeJob {
    std::uint64_t offset;
    std::int64_t x, y;
    unsigned first, count, raw, orientation;
};

__device__ int raw_dbu(const unsigned char* p) {
    return int((unsigned(p[0])<<24)|(unsigned(p[1])<<16)|(unsigned(p[2])<<8)|p[3]);
}

__global__ void decode_rational_input(RationalRawDeviceInput input, const DecodeJob* jobs, unsigned count,
        unsigned width, unsigned height, r::XY* out, unsigned* invalid) {
    const auto index = blockIdx.x*blockDim.x+threadIdx.x, i = index/32, lane = index%32;
    if (i >= count) return;
    const auto job = jobs[i];
    const auto side = job.orientation>>3;
    if (job.offset > input.size[side] || 8ull*job.raw > input.size[side]-job.offset) {
        if (!lane) atomicExch(invalid,1u);
        return;
    }
    const auto* data = input.data[side]+job.offset;
    unsigned at = 0;
    for (unsigned start = 0; start+1 < job.raw; start += 32) {
        const auto j = start+lane;
        int x = 0, y = 0;
        bool keep = false;
        if (j+1 < job.raw) {
            const auto* p = data+8ull*j;
            x=raw_dbu(p); y=raw_dbu(p+4);
            keep = x!=raw_dbu(p+8) || y!=raw_dbu(p+12);
        }
        const auto active = __ballot_sync(0xffffffffu,keep);
        if (keep) {
            const auto dst = at+__popc(active&((1u<<lane)-1));
            if (job.orientation&1) { const auto temp = x; x=y; y=temp; }
            const auto px = job.x+((job.orientation&2) ? -std::int64_t(x) : x);
            const auto py = job.y+((job.orientation&4) ? -std::int64_t(y) : y);
            if (dst >= job.count || px < 0 || py < 0 || std::uint64_t(px)>width || std::uint64_t(py)>height)
                atomicExch(invalid,1u);
            else out[job.first+dst] = {int(px),int(py)};
        }
        at += __popc(active);
    }
    if (!lane && at != job.count) atomicExch(invalid,1u);
}

__global__ void compare_prepared_points(const r::XY* a, const r::XY* b, unsigned n, unsigned* changed) {
    const auto i = blockIdx.x*blockDim.x+threadIdx.x;
    if (__syncthreads_or(i < n && !(a[i] == b[i])) && !threadIdx.x) atomicExch(changed,1u);
}

class EvidenceTransfer {
    static constexpr size_t window = 4u<<20;
    void* pinned_ = nullptr;
    bool attempted_ = false;

    void prepare() {
        if (attempted_ || host_budget->remaining() < (64u<<20)) return;
        attempted_ = true;
        host_budget->reserve(2*window);
        const auto status = cudaHostAlloc(&pinned_,2*window,cudaHostAllocDefault);
        if (status == cudaSuccess) host_budget->allocated(2*window);
        else {
            host_budget->abandon(2*window);
            (void)cudaGetLastError();
            pinned_ = nullptr;
        }
    }

public:
    ~EvidenceTransfer() {
        if (!pinned_) return;
        const auto status = cudaFreeHost(pinned_);
        if (status == cudaSuccess) host_budget->released(2*window);
        else if (release_error == cudaSuccess) release_error = status;
    }

    template <class T>
    void emit(const DeviceBuffer<T>& input, unsigned count, void* output, RationalWrite write) {
        if (!count) return;
        if (count*sizeof(T) >= (512u<<10)) prepare();
        if (pinned_ && count*sizeof(T) >= (512u<<10)) {
            // Use the DMA window for one chunk while the host writes the
            // preceding sealed chunk from the other window.
            BlockingStreamWait complete;
            auto* bytes = static_cast<char*>(pinned_);
            size_t previous = 0;
            unsigned current = 0;
            try {
                for (unsigned start = 0; start < count; current ^= 1) {
                    const auto n = std::min(unsigned(window/sizeof(T)),count-start);
                    check(cudaMemcpyAsync(bytes+current*window,input.get()+start,n*sizeof(T),cudaMemcpyDeviceToHost,
                                          cudaStreamPerThread),"transfer rational geometry from CUDA");
                    if (previous) write(output,bytes+(current^1)*window,previous);
                    complete.wait("complete rational geometry transfer");
                    previous = n*sizeof(T);
                    start += n;
                }
                write(output,bytes+(current^1)*window,previous);
            } catch (...) {
                (void)cudaStreamSynchronize(cudaStreamPerThread);
                throw;
            }
            return;
        }
        const auto n_window = std::min<std::uint64_t>(count,std::min<std::uint64_t>(1u<<20,host_budget->remaining()/4)/sizeof(T));
        if (!n_window) throw WorkspaceLimit("no room for a rational evidence output window");
        std::pmr::vector<T> batch(n_window,host_allocator());
        for (unsigned start = 0; start < count;) {
            const auto n = std::min<unsigned>(unsigned(n_window),count-start);
            input.download(batch.data(),n,start);
            write(output,batch.data(),n*sizeof(T));
            start += n;
        }
    }
};

class PacketWriter {
    void* output_;
    RationalWrite write_;
    std::pmr::memory_resource* memory_ = host_allocator();
    std::pmr::vector<char> block_{memory_};
    std::future<void> pending_;
    std::uint64_t expected_ = 0;
    bool queued_ = false;

public:
    PacketWriter(void* output,RationalWrite write) : output_(output),write_(write) {}
    ~PacketWriter() { if (pending_.valid()) pending_.wait(); }

    void begin(std::uint64_t expected,bool asynchronous) {
        expected_ = expected;
        queued_ = asynchronous && expected >= (256u<<10) && expected <= (32u<<20) &&
                  2*expected+(16u<<20) < host_budget->remaining();
        if (queued_) block_.reserve(expected);
        else drain();
    }

    static void append(void* target,const void* bytes,size_t n) {
        auto& self = *static_cast<PacketWriter*>(target);
        if (!self.queued_) self.write_(self.output_,bytes,n);
        else {
            if (n > self.expected_-self.block_.size()) throw std::runtime_error("oversized staged rational band");
            const auto* first = static_cast<const char*>(bytes);
            self.block_.insert(self.block_.end(),first,first+n);
        }
    }

    void seal() {
        if (!queued_) return;
        if (block_.size() != expected_) throw std::runtime_error("incomplete staged rational band");
        drain();
        // The next device band can run while this sealed packet is written.
        pending_ = std::async(std::launch::async,[block = std::move(block_),out = output_,write = write_] {
            write(out,block.data(),block.size());
        });
        block_.clear();
    }

    void drain() { if (pending_.valid()) pending_.get(); }
};

h::Box clipped_mask(RationalMask m, h::Box box) {
    if (m.whole_layer) return box;
    using W = __int128;
    const auto clamp = [](W x, std::int64_t low, std::int64_t high) {
        return std::int64_t(std::max<W>(low,std::min<W>(x,high)));
    };
    return {clamp(W(m.box.x0)-m.halo,box.x0,box.x1),clamp(W(m.box.y0)-m.halo,box.y0,box.y1),
            clamp(W(m.box.x1)+m.halo,box.x0,box.x1),clamp(W(m.box.y1)+m.halo,box.y0,box.y1)};
}

struct LocalMask { r::Box box; unsigned directions; };

__device__ bool covered_by_masks(r::Box box,const LocalMask* masks,unsigned n,unsigned direction) {
    unsigned work = 8192;
    for (int x = box.x0; x < box.x1;) {
        if (n > work) return false;
        work -= n;
        auto next = box.x1;
        for (unsigned i = 0; i < n; ++i) if (masks[i].directions&direction) {
            const auto b = masks[i].box;
            if (b.x0 > x) next = min(next,b.x0);
            if (b.x1 > x) next = min(next,b.x1);
        }
        for (int y = box.y0; y < box.y1;) {
            if (n > work) return false;
            work -= n;
            auto end = y;
            for (unsigned i = 0; i < n; ++i) if (masks[i].directions&direction) {
                const auto b = masks[i].box;
                if (b.x0 <= x && b.x1 >= next && b.y0 <= y) end=max(end,b.y1);
            }
            if (end == y) return false;
            y = end;
        }
        x = next;
    }
    return true;
}

__global__ void certify_policy(const r::Ring* rings, unsigned count, const LocalMask* masks, unsigned n,
                               unsigned* labels, unsigned* flags) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count || rings[i].orientation < 0) return;
    const auto row = rings[i];
    const r::Box box{row.x0,row.y0,row.x1,row.y1};
    const unsigned direction = 1u<<(row.tag&1);
    bool overlap = false;
    for (unsigned j = 0; j < n; ++j) if (masks[j].directions&direction) {
        const auto b = masks[j].box;
        if (b.x0 <= box.x0 && b.x1 >= box.x1 && b.y0 <= box.y0 && b.y1 >= box.y1) {
            labels[i] = (row.tag&1)|4u;
            atomicOr(flags,2u);
            return;
        }
        overlap |= !(b.x0 >= box.x1 || b.x1 <= box.x0 || b.y0 >= box.y1 || b.y1 <= box.y0);
    }
    if (!overlap) { labels[i] = row.tag; atomicOr(flags,1u); }
    else if (covered_by_masks(box,masks,n,direction)) { labels[i] = (row.tag&1)|4u; atomicOr(flags,2u); }
    else atomicOr(flags,4u);
}

__global__ void apply_policy(const r::Ring* rings, unsigned count, const unsigned* labels, r::Ring* out) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < count) {
        auto ring = rings[i];
        ring.tag = labels[ring.orientation < 0 ? ring.parent : i];
        out[i] = ring;
    }
}

unsigned try_uniform_policy(const r::Boundaries& result,const std::pmr::vector<LocalMask>& masks,
                           std::unique_ptr<DeviceBuffer<r::Ring>>& output) {
    if (!result.ring_count || masks.empty()) return 1;
    DeviceBuffer<LocalMask> rects(masks.size());
    DeviceBuffer<unsigned> labels(result.ring_count), failed(1);
    failed.clear(1);
    rects.upload(masks.data(),masks.size());
    certify_policy<<<r::blocks(result.ring_count),256>>>(result.rings->get(),result.ring_count,rects.get(),
                                                       unsigned(masks.size()),labels.get(),failed.get());
    unsigned styles = 0;
    failed.download(&styles,1);
    if (styles&4) return 0;
    if (styles&2) {
        output = std::make_unique<DeviceBuffer<r::Ring>>(result.ring_count);
        apply_policy<<<r::blocks(result.ring_count),256>>>(result.rings->get(),result.ring_count,labels.get(),output->get());
    }
    return styles;
}

struct RawTemplate {
    std::uint64_t hash;
    std::pmr::vector<r::XY> xy;
    std::pmr::vector<unsigned> offsets;
    std::pmr::vector<unsigned char> channels;
    r::Boundaries geometry;
    std::unique_ptr<DeviceBuffer<r::XY>> device_xy;
    unsigned point_count;
    struct Layout { std::uint64_t offset=UINT64_MAX; unsigned fractions=0, sparse=0; } emitted[2];

    std::uint64_t host_bytes() const { return xy.capacity()*sizeof(r::XY)+offsets.capacity()*sizeof(unsigned)+channels.capacity(); }
    std::uint64_t device_bytes() const {
        return std::uint64_t(geometry.ring_count)*sizeof(r::Ring)+std::uint64_t(geometry.vertex_count)*sizeof(r::Vertex)+
               (device_xy ? std::uint64_t(point_count)*sizeof(r::XY) : 0);
    }
};

struct HasFraction {
    __device__ bool operator()(r::Vertex vertex) const { return vertex.rx || vertex.ry; }
};

__global__ void integer_vertices(const r::Vertex* points,unsigned n,r::IntegerVertex* packed,unsigned* prefix) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) {
        const auto p = points[i];
        packed[i] = {p.x,p.y};
        if (prefix) prefix[i+1] = unsigned(p.rx || p.ry);
    }
}

__global__ void fractional_vertices(const r::Vertex* points,unsigned n,const unsigned* prefix,r::FractionVertex* out) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const auto p = points[i];
    if (p.rx || p.ry) out[prefix[i]] = {i,0,p.rx,p.ry,p.den};
}

template <class T>
bool same_packet(const std::pmr::vector<T>& a,const std::pmr::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(T)));
}

struct RationalLayer {
    h::Source* sources[2];
    unsigned layer;
    const RationalMask* masks;
    unsigned mask_count;
    const RationalRawDeviceInput* raw_device;
    RationalMetrics& metrics;
    PacketWriter writer;
    std::pmr::vector<RawTemplate> cache{host_allocator()};
    std::uint64_t output_position = 0;
    EvidenceTransfer transfer;

    void evict_for(std::uint64_t host, std::uint64_t device) {
        for (;;) {
            auto h = host, d = device;
            for (const auto& row : cache) { h += row.host_bytes(); d += row.device_bytes(); }
            if (cache.empty() || (h <= (64u<<20) && d <= (128u<<20) && cache.size() < 8)) return;
            cache.erase(cache.begin());
        }
    }

    void solve(Placed* first, Placed* stop, h::Box frame, std::uint64_t vertex_count) {
        ++metrics.bands;
        const auto prepare = RationalClock::now();
        const auto w = std::uint64_t(frame.x1)-std::uint64_t(frame.x0), height = std::uint64_t(frame.y1)-std::uint64_t(frame.y0);
        if (!w || !height) return;
        if (w >= r::coordinate_limit || height >= r::coordinate_limit)
            throw std::range_error("continuous rational context needs a wide coordinate frame");
        if (vertex_count+4ull*mask_count >= (1u<<29)) throw WorkspaceLimit("rational band exceeds compact vertex indexing");
        auto* memory = host_allocator();
        const bool gpu_prepare = raw_device && vertex_count >= 16384 && stop-first <= (1u<<24) &&
                                 96ull*vertex_count < device_budget->remaining();
        std::pmr::vector<r::XY> xy(memory);
        std::pmr::vector<DecodeJob> jobs(memory);
        std::unique_ptr<DeviceBuffer<r::XY>> device_xy;
        std::pmr::vector<unsigned> offsets(1,0,memory);
        std::pmr::vector<unsigned char> sides(memory);
        if (gpu_prepare) jobs.reserve(stop-first);
        else xy.reserve(vertex_count+4ull*mask_count);
        offsets.reserve(stop-first+1ull+mask_count);
        sides.reserve(stop-first+mask_count);
        if (!sources[0]->file.resident() || !sources[1]->file.resident()) {
            std::sort(first,stop,[](const Placed& a,const Placed& b) { return a.ordinal<b.ordinal; });
        }
        const auto point = [&](h::Point p) {
            if (p.x < frame.x0 || p.x > frame.x1 || p.y < frame.y0 || p.y > frame.y1)
                throw std::runtime_error("placed rational point lies outside its admitted source bounds");
            return r::XY{int(p.x-frame.x0),int(p.y-frame.y0)};
        };
        const auto close = [&](unsigned size,unsigned char side) {
            offsets.push_back(size);
            sides.push_back(side);
        };
        for (auto* row = first; row != stop; ++row) {
            const auto t = row->transform;
            // The placed bbox was checked using wide arithmetic. In this
            // frame the shift differs from a local vertex by at most 2^30.
            const auto dx = h::checked_coord(r::Wide(t.shift.x)-frame.x0);
            const auto dy = h::checked_coord(r::Wide(t.shift.y)-frame.y0);
            const auto channel = row->side ? rational_boundary::new_shape : rational_boundary::old_shape;
            if (gpu_prepare) {
                const unsigned orientation = unsigned(!t.a) | (unsigned(t.a < 0 || t.b < 0)<<1) |
                    (unsigned(t.c < 0 || t.d < 0)<<2) | (unsigned(row->side)<<3);
                jobs.push_back({row->offset,dx,dy,offsets.back(),row->vertices,row->raw,orientation});
                close(offsets.back()+row->vertices,channel);
                continue;
            }
            auto* source = sources[row->side];
            const auto* data = source->file.read(row->offset,8ull*row->raw);
            const auto append = [&](auto exchange,auto reflect_x,auto reflect_y) {
                constexpr bool Exchange = decltype(exchange)::value;
                constexpr bool ReflectX = decltype(reflect_x)::value, ReflectY = decltype(reflect_y)::value;
                auto previous = h::xy(data);
                for (unsigned j = 1; j < row->raw; ++j) {
                    const auto q = h::xy(data+8ull*j);
                    if (q == previous) continue;
                    const auto x = Exchange ? previous.y : previous.x, y = Exchange ? previous.x : previous.y;
                    const auto px = dx+(ReflectX ? -x : x), py = dy+(ReflectY ? -y : y);
                    if (px < 0 || std::uint64_t(px) > w || py < 0 || std::uint64_t(py) > height)
                        throw std::runtime_error("placed rational vertex lies outside the original GDS bounds");
                    xy.push_back({int(px),int(py)});
                    previous = q;
                }
            };
            const auto orient = [&](auto exchange) {
                constexpr bool Exchange = decltype(exchange)::value;
                const int sign_x = Exchange ? t.b : t.a, sign_y = Exchange ? t.c : t.d;
                if (sign_x > 0) {
                    if (sign_y > 0) append(exchange,std::false_type{},std::false_type{});
                    else append(exchange,std::false_type{},std::true_type{});
                } else {
                    if (sign_y > 0) append(exchange,std::true_type{},std::false_type{});
                    else append(exchange,std::true_type{},std::true_type{});
                }
            };
            if (t.b) orient(std::true_type{}); else orient(std::false_type{});
            if (xy.size()-offsets.back() != row->vertices)
                throw std::runtime_error("rational source decode count changed after input admission");
            close(unsigned(xy.size()),channel);
        }
        if (gpu_prepare) {
            ++metrics.gpu_prepared_bands;
            device_xy = std::make_unique<DeviceBuffer<r::XY>>(vertex_count+4ull*mask_count);
            DeviceBuffer<DecodeJob> placement(jobs.size());
            DeviceBuffer<unsigned> invalid(1);
            invalid.clear(1);
            placement.upload(jobs.data(),jobs.size());
            decode_rational_input<<<r::blocks(unsigned(jobs.size())*32),256>>>(*raw_device,placement.get(),unsigned(jobs.size()),
                unsigned(w),unsigned(height),device_xy->get(),invalid.get());
            unsigned bad = 0;
            invalid.download(&bad,1);
            if (bad) throw std::runtime_error("CUDA rational decode disagrees with the admitted GDS batch");
        }
        std::pmr::vector<LocalMask> local_masks(memory);
        for (unsigned i = 0; i < mask_count; ++i) {
            const auto mask = masks[i];
            const auto box = clipped_mask(mask,frame);
            if (box.x1 <= box.x0 || box.y1 <= box.y0) continue;
            const auto a = point({box.x0,box.y0}), b = point({box.x1,box.y1});
            local_masks.push_back({{a.x,a.y,b.x,b.y},mask.directions});
        }
        metrics.input_s += seconds(prepare);
        set_stage(Stage::coverage);
        const auto arrange = [&]() {
            metrics.edges += offsets.back();
            auto result = r::arrange_input(xy.data(),device_xy.get(),offsets.data(),sides.data(),offsets.back(),unsigned(sides.size()),
                                          unsigned(w),unsigned(height),4096);
            metrics.index_s += result.indexing_s;
            metrics.contacts_s += result.contacts_s;
            metrics.stitch_s += result.stitch_s;
            metrics.deferred_edges += result.deferred_edges;
            metrics.elementary_arcs += result.elementary_arcs;
            return result;
        };
        // The digest only selects a candidate. Reuse requires every input
        // coordinate, path boundary and side to agree in a translated,
        // closed source extent. Allowances are proved again at each site.
        RawTemplate* entry = nullptr;
        std::uint64_t hash = 0;
        const auto same = [&](const RawTemplate& candidate) {
            if (bool(candidate.device_xy) != gpu_prepare || candidate.point_count != offsets.back() ||
                !same_packet(candidate.offsets,offsets) || !same_packet(candidate.channels,sides)) return false;
            if (!gpu_prepare) return same_packet(candidate.xy,xy);
            DeviceBuffer<unsigned> changed(1);
            changed.clear(1);
            compare_prepared_points<<<r::blocks(offsets.back()),256>>>(candidate.device_xy->get(),device_xy->get(),offsets.back(),changed.get());
            unsigned flag = 0;
            changed.download(&flag,1);
            return !flag;
        };
        if (offsets.back() >= 8192) {
            hash = 0xcbf29ce484222325ull;
            const auto mix = [&](std::uint64_t data) { hash=(hash^data)*0x100000001b3ull; };
            mix(offsets.back()); mix(sides.size());
            for (unsigned i = 0; i < 32; ++i) {
                const auto j = i*sides.size()/32;
                if (gpu_prepare) {
                    const auto& job = jobs[j];
                    auto p = h::xy(sources[job.orientation>>3]->file.resident_data()+job.offset);
                    if (job.orientation&1) std::swap(p.x,p.y);
                    const auto x = job.x+((job.orientation&2) ? -p.x : p.x);
                    const auto y = job.y+((job.orientation&4) ? -p.y : p.y);
                    mix((std::uint64_t(unsigned(x))<<32)|unsigned(y));
                } else {
                    const auto p = xy[i*xy.size()/32];
                    mix((std::uint64_t(unsigned(p.x))<<32)|unsigned(p.y));
                }
                mix((std::uint64_t(offsets[j+1])<<8)|sides[j]);
            }
            for (auto& candidate : cache) if (candidate.hash == hash && same(candidate)) {
                entry = &candidate;
                ++metrics.reused_bands;
                break;
            }
        }
        r::Boundaries storage;
        if (!entry) {
            if (!cache.empty() && device_budget->remaining() < 208ull*offsets.back()) cache.clear();
            storage = arrange();
        }
        const auto* result = entry ? &entry->geometry : &storage;
        std::unique_ptr<DeviceBuffer<r::Ring>> labelled;
        const auto uniform = try_uniform_policy(*result,local_masks,labelled);
        if (uniform) {
            ++metrics.uniform_policy_bands;
            const auto retained = std::uint64_t(storage.ring_count)*sizeof(r::Ring)+std::uint64_t(storage.vertex_count)*sizeof(r::Vertex);
            if (!entry && hash && storage.ring_count && retained <= (128u<<20) &&
                std::uint64_t(offsets.back())*sizeof(r::XY) <= (48u<<20) && host_budget->remaining() > (32u<<20)) {
                const auto count = offsets.back();
                RawTemplate reusable{hash,std::move(xy),std::move(offsets),std::move(sides),std::move(storage),
                                     std::move(device_xy),count};
                evict_for(reusable.host_bytes(),reusable.device_bytes());
                cache.push_back(std::move(reusable));
                entry = &cache.back();
                result = &entry->geometry;
            }
        } else {
            storage = {};
            if (!cache.empty() && device_budget->remaining() < 208ull*offsets.back()) cache.clear();
            for (const auto& mask : local_masks) {
                const auto b = mask.box;
                xy.insert(xy.end(),{{b.x0,b.y0},{b.x1,b.y0},{b.x1,b.y1},{b.x0,b.y1}});
                close(offsets.back()+4,static_cast<unsigned char>(mask.directions<<2));
            }
            if (gpu_prepare) device_xy->upload(xy.data(),xy.size(),vertex_count);
            storage = arrange();
            result = &storage;
            entry = nullptr;
        }
        metrics.rings += result->ring_count;
        metrics.vertices += result->vertex_count;
        metrics.holes += result->hole_count;
        if (!result->ring_count) return;
        const auto download = RationalClock::now();
        set_stage(Stage::download);
        auto* earlier = entry && (uniform == 1 || uniform == 2) ? entry->emitted+(uniform-1) : nullptr;
        const auto origin = earlier ? earlier->offset : UINT64_MAX;
        const auto reference = origin != UINT64_MAX ? output_position-origin : 0;
        unsigned sparse = reference ? earlier->sparse : 0, fraction_count = reference ? earlier->fractions : 0;
        std::unique_ptr<DeviceBuffer<r::IntegerVertex>> integral;
        std::unique_ptr<DeviceBuffer<r::FractionVertex>> fractions;
        if (!reference && result->vertex_count >= 4096) {
            const auto n = result->vertex_count;
            const auto* points = result->vertices->get();
            const auto count = unsigned(thrust::count_if(policy_device(),result->vertices->begin(),result->vertices->begin()+n,
                                                        HasFraction{}));
            const auto packed = std::uint64_t(n)*sizeof(r::IntegerVertex)+std::uint64_t(count)*sizeof(r::FractionVertex);
            if (packed <= std::uint64_t(n)*sizeof(r::Vertex)/2 && packed <= device_budget->remaining()/3) {
                integral = std::make_unique<DeviceBuffer<r::IntegerVertex>>(n);
                fractions = std::make_unique<DeviceBuffer<r::FractionVertex>>(count);
                DeviceBuffer<unsigned> prefix(count ? std::uint64_t(n)+1 : 0);
                integer_vertices<<<r::blocks(n),256>>>(points,n,integral->get(),prefix.get());
                if (count) {
                    prefix.clear(1);
                    thrust::inclusive_scan(policy_device(),prefix.begin()+1,prefix.begin()+n+1,prefix.begin()+1);
                    unsigned found = 0;
                    prefix.download(&found,1,n);
                    if (found != count) throw std::runtime_error("incomplete sparse exact rational packet");
                    fractional_vertices<<<r::blocks(n),256>>>(points,n,prefix.get(),fractions->get());
                }
                sparse = 1;
                fraction_count = count;
            }
        }
        const RationalBand band{frame.x0,frame.y0,layer,result->ring_count,result->vertex_count,result->hole_count,
                                fraction_count,sparse,reference};
        const auto payload = reference ? 0 : std::uint64_t(result->ring_count)*sizeof(r::Ring)+
            (sparse ? std::uint64_t(result->vertex_count)*sizeof(r::IntegerVertex)+
            std::uint64_t(fraction_count)*sizeof(r::FractionVertex) : std::uint64_t(result->vertex_count)*sizeof(r::Vertex));
        writer.begin(sizeof(band)+payload,raw_device && host_budget->remaining() >= (128u<<20));
        PacketWriter::append(&writer,&band,sizeof(band));
        if (reference) ++metrics.referenced_bands;
        else {
            if (earlier) *earlier = {output_position,fraction_count,sparse};
            transfer.emit(labelled ? *labelled : *result->rings,result->ring_count,&writer,PacketWriter::append);
            if (sparse) {
                transfer.emit(*integral,result->vertex_count,&writer,PacketWriter::append);
                transfer.emit(*fractions,fraction_count,&writer,PacketWriter::append);
            } else {
                transfer.emit(*result->vertices,result->vertex_count,&writer,PacketWriter::append);
            }
        }
        output_position += sizeof(band)+payload;
        writer.seal();
        metrics.download_s += seconds(download);
    }

};

struct Extent { h::Box box; std::uint64_t vertices; };

template <bool X>
void order_placements(Placed* first,Placed* stop,bool accelerated) {
    const auto n = unsigned(stop-first);
    const auto key = [](const Placed& row) { return X ? row.box.x0 : row.box.y0; };
    const auto cpu = [&] {
        std::sort(first,stop,[&](const Placed& a,const Placed& b) {
            return key(a) == key(b) ? a.ordinal < b.ordinal : key(a) < key(b);
        });
    };
    if (!accelerated || n < 32768 || 32ull*n > device_budget->remaining()/2 || 12ull*n > host_budget->remaining()/4)
        return cpu();
    auto* mem = host_allocator();
    std::pmr::vector<unsigned> order(n,mem);
    DeviceBuffer<std::uint64_t> positions(n);
    DeviceBuffer<unsigned> device_order(n);
    {
        std::int64_t lo = INT64_MAX, hi = INT64_MIN;
        unsigned ordinal = 0;
        for (auto* row = first; row != stop; ++row) {
            lo = std::min(lo,key(*row)); hi = std::max(hi,key(*row)); ordinal = std::max(ordinal,row->ordinal);
        }
        unsigned bits = 0;
        while (ordinal>>bits && bits < 31) ++bits;
        if (ordinal>>bits) ++bits;
        if (std::uint64_t(hi)-std::uint64_t(lo) > (UINT64_MAX>>bits)) return cpu();
        std::pmr::vector<std::uint64_t> anchors(mem);
        anchors.reserve(n);
        for (auto* row = first; row != stop; ++row)
            anchors.push_back(((std::uint64_t(key(*row))-std::uint64_t(lo))<<bits)|row->ordinal);
        positions.upload(anchors.data(),n);
    }
    thrust::sequence(policy_device(),device_order.begin(),device_order.begin()+n,0u);
    thrust::sort_by_key(policy_device(),positions.begin(),positions.begin()+n,device_order.begin());
    device_order.download(order.data(),n);
    // Apply the permutation without allocating another placed-record table.
    for (unsigned i = 0; i < n; ++i) {
        if (order[i] == i || order[i] == UINT_MAX) continue;
        const auto value = first[i];
        auto j = i;
        while (order[j] != i) {
            const auto next = order[j];
            if (next >= n) throw std::runtime_error("invalid CUDA placement order");
            first[j] = first[next];
            order[j] = UINT_MAX;
            j = next;
        }
        first[j] = value;
        order[j] = UINT_MAX;
    }
}

template <bool X>
Placed* closed_batch(Placed* first, Placed* stop, Extent& result, std::uint64_t coalesce_below) {
    result = {first->box,first->vertices};
    auto* end = first+1;
    while (end != stop) {
        const auto b = end->box;
        if ((X ? b.x0 > result.box.x1 : b.y0 > result.box.y1) && result.vertices >= coalesce_below) break;
        if ((X ? b.x0 > result.box.x1 : b.y0 > result.box.y1) &&
            ((X ? std::uint64_t(b.x1)-std::uint64_t(result.box.x0) : std::uint64_t(b.y1)-std::uint64_t(result.box.y0)) >=
             r::coordinate_limit)) break;
        result.box = h::unite(result.box,b);
        result.vertices += end->vertices;
        ++end;
    }
    return end;
}

}  // namespace

void compare_rational_layer(h::Source& before, unsigned old_top, h::Source& after, unsigned new_top,
        unsigned input_layer, unsigned report_layer, const RationalMask* masks, unsigned mask_count,
        const void* context, RationalQuery keep, std::uint64_t changed_shapes, const RationalRawDeviceInput* raw_device,
        void* output, RationalWrite write, RationalMetrics& stats) {
    set_stage(Stage::input);
    const auto start = RationalClock::now();
    RationalLayer solve{{&before,&after},report_layer,masks,mask_count,raw_device,stats,PacketWriter(output,write)};
    std::pmr::polymorphic_allocator<Placed> allocator(host_allocator());
    std::pmr::vector<Placed> placements(allocator);
    const auto layer_count = [&](const h::Source& source,unsigned top) {
        const auto& layers = source.cells[top].layers;
        const auto found = layers.find(input_layer);
        return found == layers.end() ? 0ull : found->second.polygons;
    };
    const std::uint64_t extent[2] = {layer_count(before,old_top),layer_count(after,new_top)};
    const auto known = h::plus(extent[0],extent[1]);
    const bool dense = changed_shapes >= 32768 && changed_shapes >= known/4 && known < UINT_MAX &&
                       known <= host_budget->remaining()/(2*sizeof(Placed));
    const auto visit = [&](unsigned side,auto emit) {
        auto& source = *solve.sources[side];
        source.visit(side ? new_top : old_top,{},input_layer,false,[&](h::Box box) { return keep(context,box); },
            [&](const h::Shape& shape, h::Placement transform, h::Box box) {
                if (shape.points < 3) return;
                emit(Placed{box,transform,shape.offset,0,shape.raw_count,shape.points,static_cast<unsigned char>(side)});
            });
    };
    const auto release = [&](Placed* rows) { allocator.deallocate(rows,known); };
    std::unique_ptr<Placed[],decltype(release)> resident(nullptr,release);
    Placed* root = nullptr;
    std::size_t size = 0;
    if (dense && raw_device) {
        // Each scan constructs its own part of the admitted table directly.
        // Zero-filling it first costs a separate pass across both inputs.
        static_assert(std::is_trivially_copyable_v<Placed> && std::is_trivially_destructible_v<Placed>);
        resident.reset(allocator.allocate(known));
        root = resident.get();
        const auto fill = [&](unsigned side,std::uint64_t first) {
            std::uint64_t used = 0;
            visit(side,[&](Placed row) {
                if (used == extent[side]) throw std::runtime_error("rational placement exceeds the admitted layer count");
                row.ordinal = unsigned(first+used);
                ::new (static_cast<void*>(root+first+used++)) Placed(row);
            });
            return used;
        };
        auto latest = std::async(std::launch::async,[&] { return fill(1,extent[0]); });
        const auto a = fill(0,0), b = latest.get();
        if (a != extent[0] && b) std::memmove(root+a,root+extent[0],b*sizeof(Placed));
        size = a+b;
    } else {
        if (dense) placements.reserve(known);
        for (unsigned side = 0; side < 2; ++side) visit(side,[&](Placed row) {
            if (placements.size() >= UINT_MAX) throw WorkspaceLimit("too many admitted rational source placements");
            row.ordinal = unsigned(placements.size());
            placements.push_back(row);
        });
        root = placements.data();
        size = placements.size();
    }
    if (!size) return;
    const auto end = root+size;
    order_placements<false>(root,end,raw_device != nullptr);
    stats.input_s += seconds(start);
    const auto work_limit = device_budget->remaining()/272;
    const auto packet_target = std::clamp<std::uint64_t>(work_limit/8,4096,262144);
    for (auto* first = root; first < end;) {
        Extent band{};
        auto* stop = closed_batch<false>(first,end,band,packet_target);
        if (band.vertices <= std::min<std::uint64_t>(work_limit,262144) &&
            std::uint64_t(band.box.x1)-std::uint64_t(band.box.x0) < r::coordinate_limit) {
            solve.solve(first,stop,band.box,band.vertices);
        } else {
            const auto begin_sort = RationalClock::now();
            order_placements<true>(first,stop,raw_device != nullptr);
            stats.input_s += seconds(begin_sort);
            for (auto* x = first; x < stop;) {
                Extent part{};
                auto* until = closed_batch<true>(x,stop,part,packet_target);
                solve.solve(x,until,part.box,part.vertices);
                x = until;
            }
        }
        first = stop;
        progress("rational-source-paths",first-root,size);
    }
    solve.writer.drain();
}

}  // namespace gdsdiff::cuda_exact
