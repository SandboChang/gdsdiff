#include "cuda_exact_workspace.hpp"
#include "cuda_rational_layer.hpp"
#include "evidence_sha256.hpp"
#include "rational_area.hpp"

#include <cerrno>
#include <charconv>
#include <deque>
#include <future>
#include <thread>
#include <unistd.h>
#include <vector>

namespace gdsdiff::cuda_exact {
namespace {

namespace r = rational_boundary;

class Output {
    std::unique_ptr<FILE, decltype(&std::fclose)> file_{nullptr,std::fclose};
    std::string buffer_;
    std::pmr::string* staged_ = nullptr;

    void flush() {
        if (file_ && std::fwrite(buffer_.data(),1,buffer_.size(),file_.get()) != buffer_.size())
            throw std::runtime_error("could not write rational evidence artifact");
        buffer_.clear();
    }

public:
    explicit Output(const char* path, const char* mode = "ab") {
        if (path) {
            file_.reset(std::fopen(path,mode));
            if (!file_) throw std::runtime_error("could not open rational evidence artifact");
            buffer_.reserve((64u<<10)+256);
        }
    }
    explicit Output(std::pmr::string* staged) : staged_(staged) {}
    explicit operator bool() const { return bool(file_) || staged_; }
    void put(std::string_view text) {
        if (staged_) { staged_->append(text); return; }
        if (!file_) return;
        if (text.size() >= (64u<<10)) {
            flush();
            if (std::fwrite(text.data(),1,text.size(),file_.get()) != text.size())
                throw std::runtime_error("could not write rational evidence artifact");
            return;
        }
        if (buffer_.size()+text.size() > (64u<<10)) flush();
        buffer_.append(text);
    }
    template <class T>
    void number(T n) {
        char buf[32];
        const auto result = std::to_chars(buf,buf+sizeof(buf),n);
        put({buf,size_t(result.ptr-buf)});
    }
    void finish() {
        flush();
        if (file_ && std::fclose(file_.release())) throw std::runtime_error("could not finish rational evidence artifact");
    }
};

void wide(std::string& out, r::Wide x) {
    if (x >= INT64_MIN && x <= INT64_MAX) {
        char buf[32];
        const auto end = std::to_chars(buf,buf+sizeof(buf),std::int64_t(x)).ptr;
        out.append(buf,end);
        return;
    }
    auto n = x < 0 ? r::Unsigned(0)-r::Unsigned(x) : r::Unsigned(x);
    char buf[41];
    auto* it = buf+sizeof(buf);
    while (n) { *--it = char('0'+unsigned(n%10)); n/=10; }
    if (x < 0) *--it='-';
    out.append(it,buf+sizeof(buf));
}

void coordinate(std::string& out, std::int64_t world, std::uint64_t rem, std::uint64_t den) {
    if (!rem) { wide(out,world); return; }
    const auto divisor = r::gcd(rem,den);
    den /= divisor;
    out += '"'; wide(out,r::Wide(world)*den+rem/divisor); out += '/'; wide(out,den); out += '"';
}

void vertex(std::string& out, const RationalBand& band, r::Vertex p) {
    out += '[';
    coordinate(out,hierarchical_input::checked_coord(r::Wide(band.origin_x)+p.x),p.rx,p.den);
    out += ',';
    coordinate(out,hierarchical_input::checked_coord(r::Wide(band.origin_y)+p.y),p.ry,p.den);
    out += ']';
}

void area(Output& out, const r::AreaTerms& terms) {
    if (!out) return;
    out.put("{\"twice_dbu2_terms\":[");
    std::string term;
    const auto append = [&](r::Wide n, r::Wide d) {
        term.clear(); term += "[\""; wide(term,n); term += "\",\""; wide(term,d); term += "\"]";
        out.put(term);
    };
    append(terms.whole(),1);
    for (const auto& [den,num] : terms.residuals()) { out.put(","); append(num,den); }
    out.put("]}");
}

struct Reader {
    int fd;
    std::uint64_t cursor=0, size;

    void read(void* out, std::size_t count) {
        if (count > size-cursor) throw std::runtime_error("truncated rational staging packet");
        auto* dst = static_cast<char*>(out);
        while (count) {
            const auto bytes = pread(fd,dst,std::min<std::size_t>(count,1u<<24),off_t(cursor));
            if (bytes < 0 && errno == EINTR) continue;
            if (bytes <= 0) throw std::runtime_error("could not read rational staging packet");
            dst += bytes;
            cursor += bytes;
            count -= bytes;
        }
    }
};

struct Summary {
    std::uint64_t counts[4]{};
    r::AreaTerms areas[4];
    explicit Summary(std::pmr::memory_resource* memory)
        : areas{r::AreaTerms(memory),r::AreaTerms(memory),r::AreaTerms(memory),r::AreaTerms(memory)} {}
};

struct BandWork {
    RationalBand band;
    Reader payload;
    std::uint64_t first_id, reservation;
};

BandWork next_band(Reader& reader, unsigned layer_count, std::uint64_t id) {
    const auto position = reader.cursor;
    RationalBand band{};
    reader.read(&band,sizeof(band));
    const auto whole = std::uint64_t(band.rings)*sizeof(r::Ring)+std::uint64_t(band.vertices)*sizeof(r::Vertex);
    if (band.layer >= layer_count || !band.rings || band.rings > band.vertices/3 ||
        band.holes >= band.rings || band.sparse > 1 || band.fractions > band.vertices || (!band.sparse && band.fractions))
        throw std::runtime_error("invalid rational evidence band");
    const auto needed = band.sparse ? std::uint64_t(band.rings)*sizeof(r::Ring)+
        std::uint64_t(band.vertices)*sizeof(r::IntegerVertex)+std::uint64_t(band.fractions)*sizeof(r::FractionVertex) : whole;
    auto payload = reader;
    if (band.back_reference) {
        if (band.back_reference > position) throw std::runtime_error("invalid rational evidence reference");
        payload.cursor = position-band.back_reference;
        payload.size = position;
        RationalBand original{};
        payload.read(&original,sizeof(original));
        if (original.layer != band.layer || original.rings != band.rings || original.vertices != band.vertices ||
            original.holes != band.holes || original.fractions != band.fractions || original.sparse != band.sparse ||
            original.back_reference)
            throw std::runtime_error("rational evidence reference differs from its admitted template");
    }
    if (needed > payload.size-payload.cursor) throw std::runtime_error("truncated rational evidence payload");
    if (!band.back_reference) reader.cursor += needed;
    // Admission estimates queued text, but the shared allocator applies
    // the hard cap even for unusually long fractional coordinates.
    return {band,payload,id,whole+126ull*band.vertices+512ull*band.rings+(4u<<20)};
}

void read_vertices(Reader& payload, const RationalBand& band, r::Vertex* xy) {
    if (!band.sparse) { payload.read(xy,std::uint64_t(band.vertices)*sizeof(r::Vertex)); return; }
    std::array<r::IntegerVertex,2048> base;
    std::array<r::FractionVertex,512> rest;
    for (unsigned i = 0; i < band.vertices;) {
        const auto n = std::min(unsigned(base.size()),band.vertices-i);
        payload.read(base.data(),n*sizeof(base[0]));
        for (unsigned j = 0; j < n; ++j) xy[i+j] = {base[j].x,base[j].y,0,0,1};
        i += n;
    }
    unsigned next = 0;
    for (unsigned i = 0; i < band.fractions;) {
        const auto n = std::min(unsigned(rest.size()),band.fractions-i);
        payload.read(rest.data(),n*sizeof(rest[0]));
        for (unsigned j = 0; j < n; ++j) {
            const auto& f = rest[j];
            if (f.index < next || f.index >= band.vertices || f.reserved || (!f.rx && !f.ry))
                throw std::runtime_error("invalid fractional coordinates in a sparse rational packet");
            next = f.index+1;
            auto& p = xy[f.index]; p.rx=f.rx; p.ry=f.ry; p.den=f.den;
        }
        i += n;
    }
}

void render_band(const BandWork& work, const unsigned* layers, Summary& stats, Output& json, Output& md) {
    const auto band = work.band;
    auto payload = work.payload;
    auto id = work.first_id;
    auto* mem = host_allocator();
    const auto layer = layers[band.layer*2], datatype = layers[band.layer*2+1];
    std::pmr::vector<r::Ring> rings(band.rings,mem);
    std::pmr::vector<r::Vertex> xy(band.vertices,mem);
    payload.read(rings.data(),rings.size()*sizeof(r::Ring));
    read_vertices(payload,band,xy.data());
    std::pmr::vector<unsigned> head(band.rings,UINT_MAX,mem), siblings(band.rings,UINT_MAX,mem);
    unsigned holes = 0;
    for (auto i = band.rings; i;) {
        const auto j = --i;
        const auto& row = rings[j];
        if (row.tag < 2 || row.tag > 5 || row.count < 3 || row.first > band.vertices || row.count > band.vertices-row.first)
            throw std::runtime_error("invalid rational evidence ring");
        if (row.orientation < 0) {
            if (row.parent >= band.rings || rings[row.parent].orientation != 1 || rings[row.parent].tag != row.tag)
                throw std::runtime_error("unowned hole in rational evidence");
            siblings[j] = head[row.parent];
            head[row.parent] = j;
            ++holes;
        } else if (row.orientation != 1) throw std::runtime_error("invalid rational evidence orientation");
    }
    if (holes != band.holes) throw std::runtime_error("inconsistent rational hole count");
    std::string text;
    text.reserve(128);
    for (unsigned i = 0; i < band.rings; ++i) {
        const auto& row = rings[i];
        if (row.orientation < 0) continue;
        ++stats.counts[row.tag-2];
        ++id;
        const char* direction = row.tag&1 ? "coverage_after_only" : "coverage_before_only";
        const auto json_no = [&](auto n) { json.number(n); };
        if (json) {
            json.put("{\"kind\":\"coverage_component\",\"id\":\"coverage-"); json_no(id);
            json.put("\",\"direction\":\""); json.put(direction);
            json.put("\",\"classification\":\""); json.put(row.tag&4 ? "allowed" : "outside-allowance");
            json.put("\",\"layer\":"); json_no(layer); json.put(",\"datatype\":"); json_no(datatype);
            json.put(",\"bbox_dbu\":[");
            json_no(hierarchical_input::checked_coord(r::Wide(band.origin_x)+row.x0)); json.put(",");
            json_no(hierarchical_input::checked_coord(r::Wide(band.origin_y)+row.y0)); json.put(",");
            json_no(hierarchical_input::checked_coord(r::Wide(band.origin_x)+row.x1)); json.put(",");
            json_no(hierarchical_input::checked_coord(r::Wide(band.origin_y)+row.y1)); json.put("]");
            json.put(",\"rings_dbu\":");
        }
        r::AreaTerms component(mem);
        artifacts::StreamingSha256 sha;
        const auto token = [&](std::string_view s) { if (json || md) sha.update(s); json.put(s); };
        const auto emit_ring = [&](const r::Ring& ring) {
            token("[");
            for (unsigned j=ring.first; j < ring.first+ring.count; ++j) {
                const auto p = xy[j], q = xy[j+1 == ring.first+ring.count ? ring.first : j+1];
                if (!p.den || p.den >= (1ull<<61) || p.rx >= p.den || p.ry >= p.den ||
                    p.x < 0 || p.y < 0 || p.x >= r::coordinate_limit || p.y >= r::coordinate_limit)
                    throw std::runtime_error("invalid rational evidence vertex");
                component.edge(p,q);
                if (json || md) {
                    if (j != ring.first) token(",");
                    text.clear(); vertex(text,band,p); token(text);
                }
            }
            token("]");
        };
        unsigned ring_count = 1;
        std::uint64_t vertex_count = row.count;
        token("["); emit_ring(row);
        for (auto hole = head[i]; hole != UINT_MAX; hole = siblings[hole]) {
            token(","); emit_ring(rings[hole]);
            ++ring_count;
            vertex_count += rings[hole].count;
        }
        token("]");
        stats.areas[row.tag-2].append(component);
        if (json || md) {
            const auto digest = sha.finish();
            const std::string_view hex(digest.data(),digest.size());
            json.put(",\"points_sha256\":\""); json.put(hex); json.put("\",\"vertex_count\":"); json_no(vertex_count);
            json.put(",\"area_dbu2\":"); area(json,component); json.put("}\n");
            md.put("| `coverage-"); md.number(id); md.put("` | `"); md.put(direction); md.put("` | ");
            md.number(layer); md.put(" | "); md.number(datatype); md.put(" | "); md.number(ring_count); md.put(" | ");
            md.number(vertex_count); md.put(" | `"); md.put(hex); md.put("` |\n");
        }
    }
}

struct BandText {
    Summary stats;
    std::pmr::string json, md;
    bool retry = false;
    explicit BandText(std::pmr::memory_resource* memory) : stats(memory),json(memory),md(memory) {}
};

void render(int fd, std::uint64_t bytes, const unsigned* layers, unsigned layer_count,
            const char* sidecar, const char* markdown, const char* summary, unsigned concurrency) {
    Output json(sidecar), md(markdown), facts(summary,"wb");
    auto* mem = host_allocator();
    auto* ledger = host_budget;
    Reader reader{fd,0,bytes};
    std::pmr::vector<Summary> totals(mem);
    totals.reserve(layer_count);
    for (unsigned i = 0; i < layer_count; ++i) totals.emplace_back(mem);
    std::uint64_t id = 0, pending_bytes = 0;
    const auto pool_size = std::min(concurrency,std::max(1u,std::thread::hardware_concurrency()));
    const auto allowance = ledger->remaining()*2/3;
    struct Pending { BandWork work; std::future<BandText> result; };
    std::deque<Pending> pending;
    const auto drain = [&] {
        auto& first = pending.front();
        auto text = first.result.get();
        auto& target = totals[first.work.band.layer];
        if (text.retry) {
            // Retire all prefetched text before retrying in file order.
            // A single whole band then has the full renderer workspace.
            for (auto& item : pending) if (item.result.valid()) {
                item.result.wait();
                item.result = {};
            }
            while (!pending.empty()) {
                const auto& work = pending.front().work;
                render_band(work,layers,totals[work.band.layer],json,md);
                pending_bytes -= work.reservation;
                pending.pop_front();
            }
            return;
        } else {
            json.put(text.json);
            md.put(text.md);
            for (unsigned tag = 0; tag < 4; ++tag) {
                target.counts[tag] += text.stats.counts[tag];
                target.areas[tag].append(text.stats.areas[tag]);
            }
        }
        pending_bytes -= first.work.reservation;
        pending.pop_front();
    };
    if (md) md.put("\n## Filled Coverage\n\n| ID | Direction | Layer | Datatype | Rings | Vertices | SHA-256 |\n"
                   "| --- | --- | --- | --- | --- | --- | --- |\n");
    while (reader.cursor < reader.size) {
        const auto work = next_band(reader,layer_count,id);
        id += work.band.rings-work.band.holes;
        while (!pending.empty() && (pending.size() >= pool_size || work.reservation > allowance-pending_bytes)) drain();
        if (pool_size == 1 || work.reservation > allowance) {
            render_band(work,layers,totals[work.band.layer],json,md);
            continue;
        }
        pending.push_back({work,std::async(std::launch::async,
            [=, json_enabled = bool(json), md_enabled = bool(md)] {
                HostBudgetScope scope(*ledger);
                set_stage(Stage::download);
                try {
                    BandText text(mem);
                    if (json_enabled) text.json.reserve(26ull*work.band.vertices+244ull*work.band.rings);
                    if (md_enabled) text.md.reserve(136ull*work.band.rings);
                    Output j(json_enabled ? &text.json : nullptr), m(md_enabled ? &text.md : nullptr);
                    render_band(work,layers,text.stats,j,m);
                    return text;
                } catch (const WorkspaceLimit&) {
                    BandText retry(mem);
                    retry.retry = true;
                    return retry;
                }
            })});
        pending_bytes += work.reservation;
    }
    while (!pending.empty()) drain();
    facts.put("[");
    for (unsigned i = 0; i < layer_count; ++i) {
        if (i) facts.put(",");
        facts.put("{\"counts\":[");
        for (unsigned tag = 0; tag < 4; ++tag) { if (tag) facts.put(","); facts.number(totals[i].counts[tag]); }
        facts.put("],\"areas\":[");
        for (unsigned tag = 0; tag < 4; ++tag) { if (tag) facts.put(","); area(facts,totals[i].areas[tag]); }
        facts.put("]}");
    }
    facts.put("]\n");
    json.finish(); md.finish(); facts.finish();
}

}  // namespace

}  // namespace gdsdiff::cuda_exact

extern "C" int gds_cuda_rational_render(int fd, std::uint64_t bytes, const unsigned* layers, unsigned layer_count,
        const char* sidecar, const char* markdown, const char* summary, std::uint64_t budget, std::uint64_t* peak) {
    using namespace gdsdiff::cuda_exact;
    if (peak) *peak = 0;
    MemoryStats stats{};
    try {
        if (!summary || !budget || (!layers && layer_count) || (fd < 0 && bytes) || bytes > INT64_MAX)
            throw std::invalid_argument("invalid rational renderer arguments");
        MemoryBudget owned(stats,budget);
        HostBudgetScope scope(owned);
        set_stage(Stage::download);
        render(fd,bytes,layers,layer_count,sidecar,markdown,summary,budget <= (512ull<<20) ? 2u : 8u);
        if (peak) *peak=stats.peak_live;
        return 0;
    } catch (const std::exception& exc) {
        if (peak) *peak=stats.peak_live;
        last_error = exc.what();
        return 1;
    }
}
