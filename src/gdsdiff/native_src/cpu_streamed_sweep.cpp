#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// Build the same checked integer Clipper core with the host compiler. No
// CUDA symbols or toolchain are needed by this translation unit.
#define __device__
#define __host__
#define __noinline__ __attribute__((noinline))
#define GDSDIFF_HOST_SWEEP_PAGES
static unsigned atomicAdd(unsigned* p, unsigned delta) { const auto old = *p; *p += delta; return old; }
static unsigned atomicCAS(unsigned* p, unsigned expected, unsigned value) {
    const auto old = *p;
    if (old == expected) *p = value;
    return old;
}
#include "gdsdiff/geometry_cycle.hpp"
#include "gdsdiff/render_inventory_spill.hpp"
#undef __device__
#undef __host__
#undef __noinline__
#undef GDSDIFF_HOST_SWEEP_PAGES

namespace gdsdiff::cpu_streamed {
using namespace cuda_exact;
using namespace cuda_clipper;

struct Input {
    const Point* points;
    const std::uint64_t* offsets;
    const Box* boxes;
    unsigned count;
};

struct Stats {
    std::uint64_t peak, largest, bands, rows, vertices, bytes;
    unsigned largest_row;
};

class Memory : public std::pmr::memory_resource {
    std::uint64_t limit_, live_ = 0;
    Stats& stats_;
public:
    Memory(std::uint64_t limit, Stats& stats) : limit_(limit), stats_(stats) {}
    std::uint64_t remaining() const { return limit_ - live_; }

private:
    void* do_allocate(std::size_t n, std::size_t align) override {
        if (n > remaining()) throw std::runtime_error("CPU stream exceeds its shared scratch allowance (" +
            std::to_string(n) + " bytes requested, " + std::to_string(remaining()) + " available)");
        auto* p = std::pmr::new_delete_resource()->allocate(n, align);
        live_ += n;
        stats_.peak = std::max(stats_.peak, live_);
        stats_.largest = std::max<std::uint64_t>(stats_.largest, n);
        return p;
    }
    void do_deallocate(void* p, std::size_t n, std::size_t align) override {
        std::pmr::new_delete_resource()->deallocate(p, n, align);
        live_ -= n;
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
};

class Arena {
    Memory& memory_;
public:
    Workspace workspace;
    Arena(Memory& mem, std::size_t n)
        : memory_(mem), workspace{static_cast<unsigned char*>(mem.allocate(n)), n} {}
    ~Arena() { memory_.deallocate(workspace.bytes, workspace.capacity); }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
};

// A band's parts grow output topology on demand under the same ledger as
// the active edge slots. One part need not reserve space for another's joins.
class PagePool {
    struct alignas(256) Page { Page* previous; std::size_t bytes; };
    Memory& memory_;
    Page* last_ = nullptr;

    unsigned char* allocate(std::size_t bytes) {
        if (bytes > memory_.remaining() || sizeof(Page) > memory_.remaining() - bytes) return nullptr;
        const auto total = bytes + sizeof(Page);
        try {
            last_ = ::new (memory_.allocate(total, alignof(Page))) Page{last_, total};
            return reinterpret_cast<unsigned char*>(last_ + 1);
        } catch (const std::bad_alloc&) {
            return nullptr;
        }
    }

public:
    WorkspacePages pages;
    explicit PagePool(Memory& mem) : memory_(mem), pages{
        this,
        [](void* p) -> std::size_t { return static_cast<PagePool*>(p)->memory_.remaining(); },
        [](void* p, std::size_t n) { return static_cast<PagePool*>(p)->allocate(n); },
    } {}
    ~PagePool() {
        while (last_) {
            auto* p = last_;
            last_ = p->previous;
            memory_.deallocate(p, p->bytes, alignof(Page));
        }
    }
    PagePool(const PagePool&) = delete;
    PagePool& operator=(const PagePool&) = delete;
};

class Output {
    std::unique_ptr<std::FILE, int(*)(std::FILE*)> out_;
    std::uint64_t limit_;
    Stats& stats_;
public:
    Output(const char* filename, std::uint64_t limit, Stats& stats)
        : out_(std::fopen(filename, "wb"), std::fclose), limit_(limit), stats_(stats) {
        if (!out_) throw std::runtime_error("cannot open CPU geometry spill");
    }

    void append(GeometryRow row, const Point* points) {
        const auto bytes = sizeof(row) + std::uint64_t(row.vertex_count) * sizeof(Point);
        if (bytes > limit_ - stats_.bytes) throw std::runtime_error("CPU evidence exceeds its private disk allowance");
        if (std::fwrite(&row, sizeof(row), 1, out_.get()) != 1 ||
            std::fwrite(points, sizeof(Point), row.vertex_count, out_.get()) != row.vertex_count)
            throw std::runtime_error("could not write complete CPU geometry spill");
        ++stats_.rows;
        stats_.vertices += row.vertex_count;
        stats_.bytes += bytes;
        stats_.largest_row = std::max(stats_.largest_row, row.vertex_count);
    }

    void finish() {
        if (std::fclose(out_.release())) throw std::runtime_error("could not flush CPU geometry spill");
    }
};

struct Bucket { unsigned first, stop; std::uint64_t vertices; };
struct Event { cInt y; unsigned id; };
struct Epoch { std::int64_t y; unsigned at; };
struct Slot { std::size_t size; unsigned char* edges; };
struct PlacedJob { unsigned source, part; };

struct State {
    Workspace arena;
    Clipper clipper;
    cInt next{};
    bool affected{};

    explicit State(WorkspacePages& pages) : arena{nullptr, 0, 0, Status::ok, &pages}, clipper(arena) {}
};

struct Crossing {
    IntersectNode node;
    unsigned part, ordinal;
};

static void apply_crossings(const std::pmr::vector<std::unique_ptr<State>>& states,
                            std::pmr::vector<Crossing>& crossings) {
    crossings.clear();
    for (unsigned p = 0; p < states.size(); ++p) {
        auto& clipper = states[p]->clipper;
        for (unsigned i = 0; i < clipper.intersections(); ++i) crossings.push_back({clipper.intersection(i), p, i});
    }
    if (crossings.size() > 1) {
        const auto adjacent = [&](const Crossing& c) { return states[c.part]->clipper.SharedAdjacent(c.node); };
        // Project the full bubble-pass order across strict X gaps before
        // the reference's unstable Y sort and its adjacency repair.
        std::sort(crossings.begin(), crossings.end(), [](const Crossing& a, const Crossing& b) {
            return std::tie(a.node.Pass, a.part, a.ordinal) < std::tie(b.node.Pass, b.part, b.ordinal);
        });
        cuda_clipper::sort(crossings.data(), crossings.data() + crossings.size(),
                           [](const Crossing& a, const Crossing& b) { return a.node.Pt.Y > b.node.Pt.Y; });
        for (auto& s : states) if (s->clipper.intersections()) s->clipper.SharedOrderStart();
        for (size_t i = 0; i < crossings.size(); ++i) {
            if (!adjacent(crossings[i])) {
                auto j = i + 1;
                while (j < crossings.size() && !adjacent(crossings[j])) ++j;
                if (j == crossings.size()) throw std::runtime_error("invalid CPU shared intersection order");
                std::swap(crossings[i], crossings[j]);
            }
            const auto& event = crossings[i];
            states[event.part]->clipper.SharedOrderSwap(event.node);
        }
    }
    for (auto& event : crossings) states[event.part]->clipper.ApplyShared(event.node);
}

static std::size_t path_bytes(unsigned vertices, unsigned events) {
    std::size_t n = 4;
    while (n < events) n *= 2;
    return std::size_t(vertices) * (sizeof(IntPoint) + sizeof(TEdge)) + (2 * n - 4) * sizeof(LocalMinimum);
}

class BandSweep {
    const Input a_, b_;
    const unsigned size_;
    const Point origin_;
    Memory& memory_;
    Stats& stats_;
    std::pmr::vector<unsigned> offsets_, order_;
    std::pmr::vector<cInt> minima_;
    std::pmr::vector<Bucket> bands_;

    PathRef path(unsigned id) const {
        const auto& src = id < a_.count ? a_ : b_;
        if (id >= a_.count) id -= a_.count;
        const auto off = src.offsets[id], end = src.offsets[id + 1];
        if (end < off || end - off > 8191) throw std::runtime_error("unsupported CPU stream source path length");
        return {src.points + off, unsigned(end - off)};
    }
    Box bbox(unsigned id) const { return id < a_.count ? a_.boxes[id] : b_.boxes[id - a_.count]; }

    void profile() {
        Arena scratch(memory_, path_bytes(8191, 8191));
        offsets_.resize(std::size_t(size_) + 1);
        for (unsigned id = 0; id < size_; ++id) {
            auto& work = scratch.workspace;
            work.used = 0;
            ClipperBase proof(work);
            Path local(work);
            add_polygon(work, proof, local, path(id), origin_, ptSubject);
            if (!work.ok() || proof.minima_count() > INT_MAX - minima_.size())
                throw std::runtime_error("CPU stream could not prove the full-layer minima");
            for (unsigned i = 0; i < proof.minima_count(); ++i) minima_.push_back(proof.minima_y(i));
            offsets_[id + 1] = unsigned(minima_.size());
        }
        order_.resize(size_);
        std::iota(order_.begin(), order_.end(), 0u);
        std::sort(order_.begin(), order_.end(), [&](auto x, auto y) {
            const auto a = bbox(x), b = bbox(y);
            return a.y0 == b.y0 ? x < y : a.y0 < b.y0;
        });
        for (unsigned start = 0, stop = 0; start < size_; start = stop) {
            std::int64_t high = bbox(order_[start]).y1;
            std::uint64_t vertices = 0;
            for (stop = start; stop < size_ && (bbox(order_[stop]).y0 <= high || vertices < 8192); ++stop) {
                const auto id = order_[stop];
                high = std::max(high, bbox(id).y1);
                vertices += path(id).count;
            }
            bands_.push_back({start, stop, vertices});
        }
    }

    auto rank(unsigned dir) {
        std::pmr::vector<unsigned> ranks(minima_.size(), &memory_);
        if (minima_.empty()) return ranks;
        std::pmr::vector<Event> work(&memory_);
        work.reserve(minima_.size());
        const auto side = [&](unsigned first, unsigned last) {
            while (first < last) {
                const auto id = --last;
                for (auto i = offsets_[id]; i < offsets_[id + 1]; ++i) work.push_back({minima_[i], i});
            }
        };
        if (!dir) { side(0, a_.count); side(a_.count, size_); }
        else { side(a_.count, size_); side(0, a_.count); }
        cuda_clipper::sort(work.data(), work.data() + work.size(), [](auto& l, auto& r) { return l.y > r.y; });
        for (unsigned i = 0; i < work.size(); ++i) ranks[work[i].id] = i;
        return ranks;
    }

    template <class Emit>
    void sweep(Bucket band, const std::pmr::vector<unsigned>& ranks, unsigned dir, Emit emit) {
        if (!band.vertices) return;
        std::pmr::vector<unsigned> sorted(order_.begin() + band.first, order_.begin() + band.stop, &memory_);
        std::pmr::vector<PlacedJob> jobs(&memory_);
        std::pmr::vector<Event> events(&memory_);
        std::pmr::vector<std::pair<unsigned,unsigned>> slices(&memory_);
        std::pmr::vector<std::uint64_t> widths(&memory_);
        std::pmr::vector<std::pair<unsigned, unsigned>> retires(&memory_);
        std::pmr::vector<Epoch> epochs(&memory_);
        std::pmr::vector<Slot> slots(&memory_);
        std::pmr::multimap<std::size_t, unsigned char*> free(&memory_);
        const auto rewind = [&](auto*) {
            for (const auto [size, p] : slots) if (p) memory_.deallocate(p, size);
        };
        std::unique_ptr<Memory, decltype(rewind)> release(&memory_, rewind);
        // A strict X gap separates edges spatially but doesn't remove its
        // scanbeams or ties from other parts. Keep the shared event clock.
        const auto small = [&](unsigned index) {
            const auto box = bbox(index);
            return std::uint64_t(box.x1) - std::uint64_t(origin_.x) < (1u << 27) &&
                   std::uint64_t(box.y1) - std::uint64_t(origin_.y) < (1u << 27);
        };
        const bool split = band.vertices >= 4096 && std::all_of(sorted.begin(), sorted.end(), small);
        std::pmr::vector<Bucket> pieces(&memory_);
        if (split) {
            std::sort(sorted.begin(), sorted.end(), [&](auto x, auto y) {
                const auto a = bbox(x), b = bbox(y);
                return a.x0 == b.x0 ? x < y : a.x0 < b.x0;
            });
            for (unsigned first = 0, end = 0; first < sorted.size(); first = end) {
                auto high = bbox(sorted[first]).x1;
                std::uint64_t size = 0;
                for (end = first; end < sorted.size() && bbox(sorted[end]).x0 <= high; ++end) {
                    high = std::max(high, bbox(sorted[end]).x1);
                    size += path(sorted[end]).count;
                }
                pieces.push_back({first, end, size});
            }
        } else pieces.push_back({0, unsigned(sorted.size()), band.vertices});
        std::uint64_t used = 0;
        bool subject = false;
        for (unsigned i = 0; i < pieces.size();) {
            const auto first = pieces[i].first;
            auto size = pieces[i].vertices;
            auto stop = pieces[i++].stop;
            const auto remaining = 16 - widths.size();
            while (pieces.size() - i >= remaining && (remaining == 1 || size < (band.vertices - used) / remaining)) {
                size += pieces[i].vertices;
                stop = pieces[i++].stop;
            }
            const unsigned part = widths.size(), from = events.size();
            widths.push_back(size);
            used += size;
            for (auto j = first; j < stop; ++j) {
                const auto p = sorted[j];
                if (offsets_[p] == offsets_[p + 1]) continue;
                jobs.push_back({p, part});
                subject |= unsigned(p >= a_.count) == dir;
                for (auto m = offsets_[p]; m < offsets_[p + 1]; ++m) events.push_back({minima_[m], m});
            }
            if (events.size() > from + 1)
                std::sort(events.begin() + from, events.end(), [&](auto a, auto b) { return ranks[a.id] < ranks[b.id]; });
            slices.emplace_back(from, events.size());
        }
        if (!subject) return;
        std::pmr::vector<LocalMinimum> queue(events.size() + 1, &memory_);
        std::pmr::vector<unsigned> slots_by_rank(events.size(), UINT_MAX, &memory_);
        auto base = UINT_MAX;
        for (const auto e : events) base = std::min(base, ranks[e.id]);
        for (unsigned i = 0; i < events.size(); ++i) {
            const auto rank = ranks[events[i].id] - base;
            if (rank >= events.size() || slots_by_rank[rank] != UINT_MAX)
                throw std::runtime_error("CPU projected rank is not a complete band");
            slots_by_rank[rank] = i;
            queue[i].Y = events[i].y;
        }
        std::sort(jobs.begin(), jobs.end(), [&](auto x, auto y) {
            const auto a = bbox(x.source), b = bbox(y.source);
            return a.y1 == b.y1 ? x.source < y.source : a.y1 > b.y1;
        });
        for (unsigned i = 0; i < jobs.size(); ++i) {
            const auto box = bbox(jobs[i].source);
            if (epochs.empty() || (i - epochs.back().at >= 256 && box.y1 != bbox(jobs[i - 1].source).y1))
                epochs.push_back({box.y1, i});
        }
        for (unsigned i = 0; i < jobs.size(); ++i) {
            const auto it = std::lower_bound(epochs.begin(), epochs.end(), bbox(jobs[i].source).y0,
                                             [](auto e, auto y) { return e.y > y; });
            retires.emplace_back(unsigned(it - epochs.begin()) + 2, i);
        }
        std::sort(retires.begin(), retires.end());
        std::pmr::vector<Slot> placements(jobs.size(), &memory_);
        PagePool topology(memory_);
        std::pmr::vector<std::unique_ptr<State>> states(&memory_);
        std::pmr::vector<Crossing> crossings(&memory_);
        for (const auto& [start, stop] : slices) {
            auto state = std::make_unique<State>(topology.pages);
            state->clipper.StartStream(ctDifference, queue.data() + start, queue.data() + stop);
            states.push_back(std::move(state));
        }
        bool started = false;
        for (unsigned e = 0, retired = 0; e < epochs.size(); ++e) {
            while (retired < retires.size() && retires[retired].first <= e) {
                const auto j = placements[retires[retired++].second];
                free.emplace(j.size, j.edges);
            }
            const auto last = e + 1 < epochs.size() ? epochs[e + 1].at : unsigned(jobs.size());
            for (auto i = epochs[e].at; i < last; ++i) {
                const auto p = jobs[i].source;
                const auto polygon = path(p);
                const auto events = offsets_[p + 1] - offsets_[p];
                const auto size = (path_bytes(polygon.count, events) + 63) & ~std::size_t(63);
                auto it = free.find(size);
                Slot place{size, nullptr};
                if (it == free.end()) {
                    slots.push_back({size, nullptr});
                    place.edges = static_cast<unsigned char*>(memory_.allocate(size));
                    slots.back().edges = place.edges;
                } else {
                    place.edges = it->second;
                    free.erase(it);
                }
                placements[i] = place;
                Workspace scratch{place.edges, place.size};
                ClipperBase local(scratch);
                Path points(scratch);
                add_polygon(scratch, local, points, polygon, origin_, (unsigned(p >= a_.count) ^ dir) ? ptClip : ptSubject);
                if (!scratch.ok() || local.minima_count() != events)
                    throw std::runtime_error("CPU stream source minima changed during replay");
                for (unsigned j = 0; j < events; ++j) {
                    auto m = local.minimum(j);
                    auto& dest = queue[slots_by_rank[ranks[offsets_[p] + j] - base]];
                    if (m.Y != dest.Y) throw std::runtime_error("CPU projected minima have different ordinates");
                    if (auto* edge = m.LeftBound) { edge->Curr = edge->Bot; edge->Side = esLeft; edge->OutIdx = Unassigned; }
                    if (auto* edge = m.RightBound) { edge->Curr = edge->Bot; edge->Side = esRight; edge->OutIdx = Unassigned; }
                    dest = m;
                }
            }
            const auto y = e + 1 < epochs.size() ? epochs[e + 1].y - origin_.y : LLONG_MIN;
            if (states.size() == 1) {
                states[0]->clipper.AdvanceStream(y, started);
            } else for (;;) {
                cInt top = LLONG_MIN;
                for (auto& s : states) {
                    if (!s->clipper.next_y(s->next)) s->next = LLONG_MIN;
                    top = std::max(top, s->next);
                    if (!s->arena.ok()) throw std::runtime_error("CPU shared scanbeam exhausted its topology workspace");
                }
                if (top <= y) break;
                if (!started) {
                    for (auto& s : states) s->clipper.SeedShared(top);
                    started = true;
                } else {
                    for (auto& s : states) {
                        s->affected = s->clipper.NeedsSharedBeam(s->next, top);
                        if (s->affected) s->clipper.CollectShared(top);
                        if (!s->arena.ok()) throw std::runtime_error("CPU shared intersections exhausted their topology workspace");
                    }
                    apply_crossings(states, crossings);
                    for (auto& s : states) if (s->affected) s->clipper.FinishSharedBeam(top);
                }
            }
        }
        // Every remaining join and contour owns its output nodes, not its
        // original edges. Release the input frontier before assembling it.
        release.reset();
        for (auto& s : states) {
            auto& work = s->arena;
            PolyTree tree(work);
            if (!s->clipper.Finish(tree))
                throw std::runtime_error("CPU streamed contour assembly did not complete (status " +
                                         std::to_string(unsigned(work.status)) + ", band " + std::to_string(band.first) +
                                         ", topology bytes used " + std::to_string(work.total_used()) + ")");
            for (auto* p = tree.GetFirst(); work.ok() && p; p = p->GetNext()) {
                if (p->IsHole()) continue;
                if (!link_holes(work, *p)) break;
                emit(work, p->Contour, origin_, dir);
            }
            if (!work.ok()) throw std::runtime_error("CPU streamed contour linking or output did not complete");
        }
    }

public:
    BandSweep(Input a, Input b, Point origin, Memory& mem, Stats& stats)
        : a_(a), b_(b), size_(a_.count + b_.count), origin_(origin), memory_(mem), stats_(stats),
          offsets_(&mem), order_(&mem), minima_(&mem), bands_(&mem) {
        if (std::uint64_t(a.count) + b.count > INT_MAX) throw std::runtime_error("CPU source row index range exceeded");
    }

    void run(const char* filename, unsigned layer, std::uint64_t disk_limit) {
        if (!size_) return;
        profile();
        stats_.bands = bands_.size();
        Output out(filename, disk_limit, stats_);
        std::pmr::vector<Point> row_points(&memory_);
        using Clock = std::chrono::steady_clock;
        auto last = Clock::now();
        for (unsigned dir = 0; dir < 2; ++dir) {
            const auto directional_rank = rank(dir);
            for (const auto band : bands_) {
                const auto now = Clock::now();
                if (size_ >= 32768 && now - last >= std::chrono::seconds(5)) {
                    std::fprintf(stderr, "gdsdiff: CPU replay direction=%u paths=%u/%u scratch_peak=%llu\n", dir,
                                 band.first, size_, static_cast<unsigned long long>(stats_.peak));
                    std::fflush(stderr);
                    last = now;
                }
                sweep(band, directional_rank, dir, [&](Workspace& w, const Path& path, Point origin, unsigned kind) {
                    row_points.resize(path.size());
                    GeometryRow row{};
                    GeometryCounts counts{};
                    emit_path(w, path, origin, layer, kind, {&counts, &row, row_points.data(), 1, unsigned(path.size())});
                    if (w.ok()) out.append(row, row_points.data());
                });
            }
        }
        out.finish();
    }
};

static void inventory(const Input& a, const Input& b, unsigned layer, Memory& memory, Output& out) {
    struct Row { unsigned source, cycle; };
    if (std::uint64_t(a.count) + b.count > INT_MAX) throw std::runtime_error("CPU source row index range exceeded");
    std::pmr::vector<Row> order(&memory);
    order.reserve(std::size_t(a.count) + b.count);
    const auto path = [&](unsigned index) {
        const auto& src = index < a.count ? a : b;
        if (index >= a.count) index -= a.count;
        const auto first = src.offsets[index], end = src.offsets[index + 1];
        if (end <= first || end - first > 8191) throw std::runtime_error("unsupported CPU inventory path length");
        return PathRef{src.points + first, unsigned(end - first)};
    };
    const auto bbox = [&](unsigned index) { return index < a.count ? a.boxes[index] : b.boxes[index - a.count]; };
    for (unsigned i = 0; i < a.count + b.count; ++i) order.push_back({i, canonical_cycle(path(i))});
    const auto compare = [&](const Row x, const Row y) {
        const auto cmp = compare_box(bbox(x.source), bbox(y.source));
        return cmp ? cmp : compare_cycles(path(x.source), x.cycle, path(y.source), y.cycle);
    };
    std::sort(order.begin(), order.end(), [&](Row x, Row y) {
        const auto cmp = compare(x, y);
        return cmp ? cmp < 0 : x.source < y.source;
    });
    std::pmr::vector<std::tuple<unsigned,unsigned,unsigned>> surplus(&memory);
    for (unsigned first = 0, stop = 0; first < order.size(); first = stop) {
        for (stop = first + 1; stop < order.size() && !compare(order[first], order[stop]); ++stop) {}
        const auto middle = unsigned(std::lower_bound(order.begin() + first, order.begin() + stop, a.count,
                                                      [](Row row, unsigned p) { return row.source < p; }) - order.begin());
        const auto before = middle - first, after = stop - middle;
        if (after > before) surplus.emplace_back(1, middle, after - before);
        if (before > after) surplus.emplace_back(0, first, before - after);
    }
    for (auto dir : {1u, 0u}) for (const auto [kind, start, n] : surplus) if (kind == dir) {
        const auto rec = path(order[start].source);
        Int128 area(0);
        const auto relative = [&](Point p) {
            IntPoint v;
            if (!local_coordinate(p.x, rec.points[0].x, v.X) || !local_coordinate(p.y, rec.points[0].y, v.Y))
                throw std::runtime_error("CPU inventory exceeds integer area coordinate range");
            return v;
        };
        auto p = relative(rec.points[rec.count - 1]);
        for (unsigned i = 0; i < rec.count; ++i) {
            const auto q = relative(rec.points[i]);
            if (!area_add(area, Int128Mul(p.X, q.Y) - Int128Mul(q.X, p.Y)))
                throw std::runtime_error("CPU inventory area overflow");
            p = q;
        }
        if (area.hi < 0) area = -area;
        for (unsigned i = start; i < start + n; ++i) {
            const auto index = order[i].source;
            const auto polygon = path(index);
            out.append({bbox(index), area.lo, area.hi, 0, polygon.count, layer, dir}, polygon.points);
        }
    }
}
}  // namespace gdsdiff::cpu_streamed

extern "C" int gds_cpu_streamed_sweep(
        const gdsdiff::cpu_streamed::Input* a, const gdsdiff::cpu_streamed::Input* b,
        std::int64_t x, std::int64_t y, unsigned layer, std::uint64_t memory, std::uint64_t disk,
        const char* output, gdsdiff::cpu_streamed::Stats* stats, char* error, std::size_t length) {
    using namespace gdsdiff::cpu_streamed;
    try {
        *stats = {};
        Memory work(memory, *stats);
        BandSweep(*a, *b, {x,y}, work, *stats).run(output, layer, disk);
        return 0;
    } catch (const std::exception& exc) {
        std::snprintf(error, length, "%s", exc.what());
        return 1;
    }
}

extern "C" int gds_cpu_streamed_inventory(
        const gdsdiff::cpu_streamed::Input* a, const gdsdiff::cpu_streamed::Input* b, unsigned layer,
        std::uint64_t memory, std::uint64_t disk, const char* output, gdsdiff::cpu_streamed::Stats* stats,
        char* error, std::size_t length) {
    using namespace gdsdiff::cpu_streamed;
    try {
        *stats = {};
        Memory work(memory, *stats);
        Output out(output, disk, *stats);
        inventory(*a, *b, layer, work, out);
        out.finish();
        return 0;
    } catch (const std::exception& exc) {
        std::snprintf(error, length, "%s", exc.what());
        return 1;
    }
}

extern "C" int gds_cpu_render_inventory(int fd, const unsigned* layers, unsigned preview, const char* markdown,
                                         const char* sidecar, unsigned concurrency, char* error, std::size_t length) {
    try {
        gdsdiff::cuda_exact::render_spill(fd, layers, preview, markdown, sidecar, false, concurrency);
        return 0;
    } catch (const std::exception& exc) {
        std::snprintf(error, length, "%s", exc.what());
        return 1;
    }
}
