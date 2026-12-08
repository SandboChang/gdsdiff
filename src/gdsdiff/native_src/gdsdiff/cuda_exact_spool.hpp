#pragma once

// Included inside cuda_exact after GeometryBuilder. Runs contain a row
// followed by its original DBU points. Only two polygons need to be resident
// to merge any two runs, including an arbitrarily large duplicate bucket.
struct SpillSession {
    static constexpr std::uint64_t limit = 16ull << 30;
    std::uint64_t live = 0, peak = 0;
    std::uint64_t inventory_live = 0, inventory_peak = 0;
    std::uint64_t& reported, &reported_inventory;
    SpillSession(std::uint64_t& total, std::uint64_t& inventory) : reported(total), reported_inventory(inventory) {}
    ~SpillSession() {
        reported = std::max(reported, peak);
        reported_inventory = std::max(reported_inventory, inventory_peak);
    }
};

struct SpillClose {
    SpillSession* session;
    std::uint64_t bytes = 0;
    bool inventory = true;
    void operator()(FILE* f) const {
        std::fclose(f);
        if (session) {
            session->live -= bytes;
            if (inventory) session->inventory_live -= bytes;
        }
    }
};
using SpillFile = std::unique_ptr<FILE, SpillClose>;

inline SpillFile spill_file(SpillSession& session, bool inventory = true) {
    SpillFile f(private_spill_file(), SpillClose{&session, 0, inventory});
    if (!f) throw std::runtime_error("no disk-backed private geometry spill; set TMPDIR to writable disk storage");
    return f;
}

inline void position_spill(FILE* f, off_t pos) {
    if (pos < 0 || fseeko(f, pos, SEEK_SET)) throw std::runtime_error("unable to seek geometry spill");
}

inline void charge_spill(SpillFile& file, std::uint64_t bytes) {
    auto& tracker = file.get_deleter();
    auto& session = *tracker.session;
    if (bytes > session.limit - session.live) throw std::runtime_error("private geometry spill exceeds disk allowance");
    session.live += bytes;
    session.peak = std::max(session.peak, session.live);
    if (tracker.inventory) {
        session.inventory_live += bytes;
        session.inventory_peak = std::max(session.inventory_peak, session.inventory_live);
    }
    tracker.bytes += bytes;
}

inline void write_spill(SpillFile& file, GeometryRow row, const Point* points) {
    charge_spill(file,sizeof(row)+sizeof(Point)*std::uint64_t(row.vertex_count));
    auto* f = file.get();
    row.vertex_offset = 0;
    if (std::fwrite(&row, sizeof(row), 1, f) != 1 ||
        std::fwrite(points, sizeof(Point), row.vertex_count, f) != row.vertex_count)
        throw std::runtime_error("unable to write complete geometry spill");
}

inline void finish_spill(FILE* file) {
    if (std::fflush(file)) throw std::runtime_error("unable to flush complete geometry spill");
    position_spill(file, 0);
}

struct SpillRow {
    GeometryRow row{};
    std::pmr::vector<Point> points{host_allocator()};
    bool read(FILE* f, unsigned maximum = 8191) {
        const auto n = std::fread(&row, 1, sizeof(row), f);
        if (!n && std::feof(f) && !std::ferror(f)) return false;
        if (n != sizeof(row) || !row.vertex_count || row.vertex_count > maximum)
            throw std::runtime_error("invalid geometry spill row");
        points.resize(row.vertex_count);
        if (std::fread(points.data(), sizeof(Point), points.size(), f) != points.size())
            throw std::runtime_error("truncated geometry spill");
        return true;
    }
};

inline void sort_inventory(GeometryBuilder& parts) {
    std::sort(parts.rows.begin(), parts.rows.end(), [&](const auto& x, const auto& y) {
        const auto order = inventory_order(x, parts.points.data() + x.vertex_offset,
                                           y, parts.points.data() + y.vertex_offset);
        return order ? order < 0 : x.vertex_offset < y.vertex_offset;
    });
}

template <class Before>
SpillFile merge_geometry_runs(SpillFile left, SpillFile right, unsigned maximum, Before before) {
    auto output = spill_file(*left.get_deleter().session, left.get_deleter().inventory);
    SpillRow a, b;
    bool l = a.read(left.get(), maximum), r = b.read(right.get(), maximum);
    while (l || r) {
        if (!r || (l && !before(b, a))) {
            write_spill(output, a.row, a.points.data());
            l = a.read(left.get(), maximum);
        } else {
            write_spill(output, b.row, b.points.data());
            r = b.read(right.get(), maximum);
        }
    }
    finish_spill(output.get());
    return output;
}

inline SpillFile merge_runs(SpillFile left, SpillFile right) {
    return merge_geometry_runs(std::move(left), std::move(right), 8191, [](const SpillRow& a, const SpillRow& b) {
        return inventory_order(a.row, a.points.data(), b.row, b.points.data()) < 0;
    });
}

struct InventoryStore {
    SpillSession& session;
    std::vector<SpillFile> runs;
    const bool append_only;
    SpillFile linear;
    GeometryCounts counts{};
    unsigned largest = 0;
    std::uint64_t bytes = 0;
    std::uint64_t referenced_rows = 0;
    explicit InventoryStore(SpillSession& session, bool append_only = false)
        : session(session), append_only(append_only), linear(nullptr,SpillClose{&session}) {}

    void summarize(GeometryRow& row, unsigned layer, LayerInventory& summary) {
        row.task = layer;
        largest = std::max(largest,row.vertex_count);
        ++summary.changed[row.kind];
        const auto lo = summary.area_low[row.kind];
        summary.area_low[row.kind] += row.twice_area_low;
        summary.area_high[row.kind] += row.twice_area_high+(summary.area_low[row.kind] < lo);
    }

    void append(const GeometryRow* rows, unsigned n, const Point* points, unsigned vertices, unsigned layer,
                LayerInventory& summary) {
        if (!n) return;
        if (n > INT_MAX - counts.rows || vertices > INT_MAX - counts.vertices)
            throw std::range_error("inventory exceeds packed result range");
        bytes += std::uint64_t(n) * sizeof(GeometryRow) + std::uint64_t(vertices) * sizeof(Point);
        if (bytes > session.limit / 2) throw std::runtime_error("private inventory spill exceeds disk allowance");
        counts.rows += n;
        counts.vertices += vertices;
        if (append_only && !linear) linear = spill_file(session);
        SpillFile run(nullptr,SpillClose{&session});
        if (!append_only) run = spill_file(session);
        for (unsigned i = 0; i < n; ++i) {
            auto row = rows[i];
            summarize(row,layer,summary);
            write_spill(append_only ? linear : run, row, points + row.vertex_offset);
        }
        if (append_only) return;
        finish_spill(run.get());
        for (auto& older : runs) {
            if (!older) { older = std::move(run); return; }
            run = merge_runs(std::move(older), std::move(run));
        }
        runs.push_back(std::move(run));
    }

    template <class Reference>
    void append_references(const GeometryRow* rows, unsigned n, unsigned layer, LayerInventory& summary, Reference reference) {
        if (!n) return;
        if (!append_only || n > INT_MAX-counts.rows) throw std::range_error("invalid CUDA inventory reference count");
        struct Staged { GeometryRow row; RationalInventoryReference ref; };
        static_assert(sizeof(Staged) == sizeof(GeometryRow)+sizeof(RationalInventoryReference));
        const auto extra = std::uint64_t(n)*sizeof(Staged);
        if (extra > session.limit/2-bytes) throw WorkspaceLimit("rational inventory exceeds private spill allowance");
        if (!linear) linear = spill_file(session);
        bytes += extra;
        referenced_rows += n;
        counts.rows += n;
        std::array<Staged,512> batch;
        for (unsigned first = 0; first < n;) {
            const auto take = std::min<unsigned>(unsigned(batch.size()),n-first);
            for (unsigned j = 0; j < take; ++j) {
                auto row = rows[first+j];
                if (row.kind > 1 || !row.vertex_count || row.vertex_count > INT_MAX-counts.vertices)
                    throw std::range_error("invalid CUDA inventory source reference");
                counts.vertices += row.vertex_count;
                const auto ref = reference(row);
                summarize(row,layer,summary);
                row.vertex_offset = UINT_MAX;
                batch[j] = {row,ref};
            }
            charge_spill(linear,take*sizeof(Staged));
            if (std::fwrite(batch.data(),sizeof(Staged),take,linear.get()) != take)
                throw std::runtime_error("unable to write complete rational inventory references");
            first += take;
        }
    }

    SpillFile finish_run() {
        if (linear) { finish_spill(linear.get()); return std::move(linear); }
        SpillFile output(nullptr, SpillClose{&session});
        for (auto& run : runs) if (run) {
            if (output) {
                output = merge_runs(std::move(run), std::move(output));
            } else output = std::move(run);
        }
        return output;
    }

    int finish() {
        auto output = finish_run();
        const auto fd = dup(fileno(output.get()));
        if (fd < 0) throw std::runtime_error("unable to retain private inventory spill");
        return fd;
    }
};

// Keep the ordinary single-packet route. Once retained band results exceed a
// small host window, sorted runs replace ever-growing (and then copied) arrays.
struct GeometryOutput {
    SpillSession& session;
    const bool classified;
    GeometryBuilder memory;
    std::pmr::vector<SpillFile> runs{host_allocator()};
    GeometryCounts counts{};
    unsigned largest = 0;
    bool spilled = false;

    GeometryOutput(SpillSession& session, bool classified) : session(session), classified(classified) {}

    SpillFile merge(SpillFile left, SpillFile right) const {
        return merge_geometry_runs(std::move(left), std::move(right), largest, [&](const SpillRow& a, const SpillRow& b) {
            return GeometryLess::before(a.row, a.points.data(), b.row, b.points.data(), classified);
        });
    }

    void push(const GeometryRow* rows, unsigned size, const Point* points, unsigned layer, bool retag) {
        if (!size) return;
        auto run = spill_file(session, false);
        for (unsigned i = 0; i < size; ++i) {
            auto row = rows[i];
            if (retag) row.task = layer;
            largest = std::max(largest, row.vertex_count);
            write_spill(run, row, points + row.vertex_offset);
        }
        finish_spill(run.get());
        for (auto& older : runs) {
            if (!older) { older = std::move(run); return; }
            run = merge(std::move(older), std::move(run));
        }
        runs.push_back(std::move(run));
    }

    void append(const SweepResult& packet, unsigned layer) {
        const auto n = packet.counts;
        if (!n.rows) return;
        if (n.rows > INT_MAX - counts.rows || n.vertices > INT_MAX - counts.vertices ||
            n.holes > INT_MAX - counts.holes)
            throw std::range_error("CUDA geometry exceeds packed result range");
        counts.rows += n.rows;
        counts.vertices += n.vertices;
        counts.holes += n.holes;
        if (!spilled) {
            const auto size = std::uint64_t(counts.rows) * sizeof(GeometryRow) +
                              std::uint64_t(counts.vertices) * sizeof(Point);
            if (size <= std::min<std::uint64_t>(8u << 20, host_budget->remaining() / 4)) {
                memory.append(packet, layer);
                return;
            }
            std::sort(memory.rows.begin(), memory.rows.end(), GeometryLess{memory.points.data(), classified});
            push(memory.rows.data(), unsigned(memory.rows.size()), memory.points.data(), 0, false);
            GeometryBuilder retired;
            retired.rows.swap(memory.rows);
            retired.points.swap(memory.points);
            spilled = true;
        }
        push(packet.rows, n.rows, packet.points, layer, true);
    }

    void finish(DownloadedGeometry& geometry, int& fd_plus_one, unsigned& largest_row, bool reorder) {
        if (!spilled) {
            if (reorder)
                std::sort(memory.rows.begin(), memory.rows.end(), GeometryLess{memory.points.data(), classified});
            memory.finish(geometry);
            return;
        }
        SpillFile output(nullptr, SpillClose{&session});
        for (auto& run : runs) if (run) output = output ? merge(std::move(run), std::move(output)) : std::move(run);
        const int fd = dup(fileno(output.get()));
        if (fd < 0) throw std::runtime_error("unable to retain private geometry spill");
        // Keep the retained descriptors charged until compare_files exits.
        output.get_deleter().session = nullptr;
        fd_plus_one = fd + 1;
        largest_row = largest;
        geometry.result.counts = counts;
    }
};
