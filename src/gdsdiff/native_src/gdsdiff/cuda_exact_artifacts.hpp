#pragma once

#include <array>
#include <charconv>
#include <cstring>
#include <fstream>
#include <future>
#include <string_view>
#include <unordered_map>

namespace gdsdiff::cuda_exact {

namespace artifacts {

inline std::uint32_t rotate(std::uint32_t n, unsigned bits) { return (n >> bits) | (n << (32 - bits)); }

inline void sha256_block(std::array<std::uint32_t, 8>& state, const unsigned char* bytes) {
    constexpr std::uint32_t k[] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };
    std::uint32_t w[64];
    for (unsigned i = 0; i < 16; ++i) {
        const auto* b = bytes + 4 * i;
        w[i] = (std::uint32_t(b[0]) << 24) | (std::uint32_t(b[1]) << 16) | (std::uint32_t(b[2]) << 8) | b[3];
    }
    for (unsigned i = 16; i < 64; ++i) {
        const auto x = w[i - 15], y = w[i - 2];
        w[i] = (rotate(y, 17) ^ rotate(y, 19) ^ (y >> 10)) + w[i - 7] +
               (rotate(x, 7) ^ rotate(x, 18) ^ (x >> 3)) + w[i - 16];
    }
    auto [a, b, c, d, e, f, g, h] = state;
    for (unsigned i = 0; i < 64; ++i) {
        const auto t1 = h + (rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25)) + (g ^ (e & (f ^ g))) + k[i] + w[i];
        const auto t2 = (rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22)) + ((a & b) | (c & (a | b)));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

inline std::array<char, 64> sha256_hex(std::string_view text) {
    std::array<std::uint32_t, 8> state = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    const auto bits = std::uint64_t(text.size()) * 8;
    while (text.size() >= 64) {
        sha256_block(state, reinterpret_cast<const unsigned char*>(text.data()));
        text.remove_prefix(64);
    }
    unsigned char tail[128]{};
    std::memcpy(tail, text.data(), text.size());
    tail[text.size()] = 0x80;
    const unsigned total = text.size() < 56 ? 64 : 128;
    for (unsigned i = 0; i < 8; ++i) tail[total - 1 - i] = static_cast<unsigned char>(bits >> (8 * i));
    sha256_block(state, tail);
    if (total == 128) sha256_block(state, tail + 64);
    constexpr char hex[] = "0123456789abcdef";
    std::array<char, 64> out{};
    for (unsigned i = 0; i < 8; ++i)
        for (unsigned j = 0; j < 8; ++j) out[8 * i + j] = hex[(state[i] >> (28 - 4 * j)) & 15];
    return out;
}

template <class T>
void number(std::string& out, T value, unsigned width = 0) {
    char digits[32];
    const auto end = std::to_chars(digits, digits + sizeof(digits), value).ptr;
    const unsigned n = unsigned(end - digits);
    if (n < width) out.append(width - n, '0');
    out.append(digits, n);
}

inline void wide_number(std::string& out, std::uint64_t low, std::uint64_t high) {
    if (!high) { number(out, low); return; }
    // Divide four base-2^32 limbs by ten to format the portable 128-bit area.
    std::uint32_t limbs[] = {std::uint32_t(high >> 32), std::uint32_t(high), std::uint32_t(low >> 32), std::uint32_t(low)};
    char digits[40];
    auto* p = digits + sizeof(digits);
    do {
        std::uint64_t remainder = 0;
        for (auto& limb : limbs) {
            const auto value = (remainder << 32) | limb;
            limb = std::uint32_t(value / 10);
            remainder = value % 10;
        }
        *--p = char('0' + remainder);
    } while (limbs[0] || limbs[1] || limbs[2] || limbs[3]);
    out.append(p, digits + sizeof(digits));
}

inline void area(std::string& out, const GeometryRow& row) {
    const auto high = std::uint64_t(row.twice_area_high), low = row.twice_area_low;
    wide_number(out, (high << 63) | (low >> 1), high >> 1);
    if (low & 1) out += ".5";
}

inline void bbox(std::string& out, Box box) {
    out += '['; number(out, box.x0);
    out += ','; number(out, box.y0);
    out += ','; number(out, box.x1);
    out += ','; number(out, box.y1); out += ']';
}

struct Block {
    std::string markdown;
    std::string jsonl;
};

struct PolygonView {
    const Point* points;
    unsigned count;
    bool operator==(PolygonView other) const {
        return count == other.count && std::memcmp(points, other.points, count * sizeof(Point)) == 0;
    }
};

struct PolygonHash {
    size_t operator()(PolygonView view) const {
        std::uint64_t h = view.count;
        for (unsigned i = 0; i < view.count; ++i) {
            h = (h ^ std::uint64_t(view.points[i].x)) * 0x100000001b3ULL;
            h = (h ^ std::uint64_t(view.points[i].y)) * 0x100000001b3ULL;
        }
        return size_t(h);
    }
};

inline bool same_box(const GeometryRow& a, const GeometryRow& b) {
    return a.kind == b.kind && a.task == b.task &&
           a.box.x0 == b.box.x0 && a.box.y0 == b.box.y0 && a.box.x1 == b.box.x1 && a.box.y1 == b.box.y1;
}

inline std::vector<unsigned> sidecar_refs(const GeometryRow* rows, const Point* points, unsigned count) {
    std::vector<unsigned> ids(count);
    for (unsigned first = 0, end = 0; first < count; first = end) {
        end = first + 1;
        while (end < count && same_box(rows[end], rows[first])) ++end;
        if (end == first + 1) {
            ids[first] = end;
        } else {
            std::unordered_map<PolygonView, unsigned, PolygonHash> refs;
            for (unsigned i = end; i > first; --i) {
                const auto& row = rows[i - 1];
                ids[i - 1] = refs.try_emplace(PolygonView{points + row.vertex_offset, row.vertex_count}, i).first->second;
            }
        }
    }
    return ids;
}

inline Block render(const GeometryRow* rows, const Point* points, const unsigned* layer_pairs, const unsigned* refs,
                    unsigned first, unsigned stop, unsigned preview_limit) {
    Block block;
    block.markdown.reserve((stop - first) * 256);
    block.jsonl.reserve((stop - first) * 480);
    auto& md = block.markdown;
    auto& json = block.jsonl;
    std::string vertices, box_text, area_text;
    for (unsigned i = first; i < stop; ++i) {
        const auto& row = rows[i];
        const char* direction = row.kind ? "inventory_after_only" : "inventory_before_only";
        const auto layer = layer_pairs[2 * row.task], datatype = layer_pairs[2 * row.task + 1];
        const unsigned shown = std::min(preview_limit, row.vertex_count);
        vertices.clear(); vertices += '[';
        size_t preview_end = 1;
        for (unsigned j = 0; j < row.vertex_count; ++j) {
            if (j) vertices += ',';
            const auto point = points[row.vertex_offset + j];
            vertices += '['; number(vertices, point.x);
            vertices += ','; number(vertices, point.y); vertices += ']';
            if (j + 1 == shown) preview_end = vertices.size();
        }
        vertices += ']';
        const auto sha = sha256_hex(vertices);
        box_text.clear(); bbox(box_text, row.box);
        area_text.clear(); area(area_text, row);

        md += "| "; number(md, i + 1);
        md += " | `"; md += direction; md += "` | "; number(md, layer);
        md += " | "; number(md, datatype); md += " | `"; md += box_text;
        md += "` | `"; md += area_text; md += "` | "; number(md, row.vertex_count);
        md += " | `inventory-"; number(md, refs[i], 6);
        md += "` | `"; md.append(sha.data(), sha.size()); md += "` | "; number(md, row.vertex_count - shown);
        md += " | `"; md.append(vertices.data(), preview_end); md += "]` |\n";

        json += "{\"area_dbu2\":\""; json += area_text; json += "\",\"bbox_dbu\":"; json += box_text;
        json += ",\"datatype\":"; number(json, datatype);
        json += ",\"direction\":\""; json += direction; json += "\",\"id\":\"inventory-"; number(json, i + 1, 6);
        json += "\",\"kind\":\"source_polygon_inventory\",\"layer\":"; number(json, layer);
        json += ",\"points_sha256\":\""; json.append(sha.data(), sha.size());
        json += "\",\"twice_area_dbu2\":"; wide_number(json, row.twice_area_low, std::uint64_t(row.twice_area_high));
        json += ",\"vertex_count\":"; number(json, row.vertex_count);
        json += ",\"vertices_dbu\":"; json += vertices; json += "}\n";
    }
    return block;
}

inline void append_inventory(const GeometryRow* rows, const Point* points, unsigned count,
                             const unsigned* layer_pairs, unsigned preview, const char* markdown, const char* sidecar) {
    const auto ids = sidecar_refs(rows, points, count);
    std::ofstream md(markdown, std::ios::binary | std::ios::app), json(sidecar, std::ios::binary | std::ios::app);
    md.exceptions(std::ios::failbit | std::ios::badbit);
    json.exceptions(std::ios::failbit | std::ios::badbit);
    constexpr unsigned chunk = 512;
    constexpr unsigned workers = 8;
    constexpr std::uint64_t vertex_window = 16384;
    for (unsigned first = 0; first < count;) {
        std::vector<std::future<Block>> blocks;
        while (first < count && blocks.size() < workers) {
            unsigned end = first + 1;
            std::uint64_t vertices = rows[first].vertex_count;
            while (end < count && end - first < chunk && vertices + rows[end].vertex_count <= vertex_window)
                vertices += rows[end++].vertex_count;
            blocks.push_back(std::async(std::launch::async, render, rows, points, layer_pairs, ids.data(), first, end, preview));
            first = end;
        }
        for (auto& future : blocks) {
            const auto block = future.get();
            md.write(block.markdown.data(), block.markdown.size());
            json.write(block.jsonl.data(), block.jsonl.size());
        }
    }
    md.close();
    json.close();
}

}  // namespace artifacts
}  // namespace gdsdiff::cuda_exact
