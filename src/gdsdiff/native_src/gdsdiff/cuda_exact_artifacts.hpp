#pragma once

#include <array>
#include <charconv>
#include <cstring>
#include <fstream>
#include <future>
#include <string_view>
#include <unordered_map>
#include "evidence_sha256.hpp"

namespace gdsdiff::cuda_exact {

namespace artifacts {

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

inline const char* direction_label(unsigned kind, bool coverage) {
    const bool addition = kind & 1;
    if (coverage) return addition ? "coverage_after_only" : "coverage_before_only";
    return addition ? "inventory_after_only" : "inventory_before_only";
}

inline void json_row_header(std::string& out, const GeometryRow& row, const unsigned* layers, unsigned id,
                            bool coverage, const std::array<char, 64>& sha, std::string_view box, std::string_view area) {
    const auto layer = layers[2 * row.task], datatype = layers[2 * row.task + 1];
    out += "{\"area_dbu2\":\""; out += area; out += "\",\"bbox_dbu\":"; out += box;
    out += ",\"datatype\":"; number(out, datatype);
    out += ",\"direction\":\""; out += direction_label(row.kind, coverage); out += "\",\"id\":\"";
    out += coverage ? "coverage-" : "inventory-"; number(out, id, 6);
    out += "\",\"kind\":\""; out += coverage ? "coverage_component" : "source_polygon_inventory";
    out += "\",\"layer\":"; number(out, layer);
    out += ",\"points_sha256\":\""; out.append(sha.data(), sha.size());
    out += "\",\"twice_area_dbu2\":"; wide_number(out, row.twice_area_low, std::uint64_t(row.twice_area_high));
    out += ",\"vertex_count\":"; number(out, row.vertex_count);
    out += ",\"vertices_dbu\":";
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
                    unsigned first, unsigned stop, unsigned preview_limit, unsigned ordinal_base = 0,
                    bool coverage = false) {
    Block block;
    if (!coverage) block.markdown.reserve((stop - first) * 256);
    block.jsonl.reserve((stop - first) * 480);
    auto& md = block.markdown;
    auto& json = block.jsonl;
    std::string vertices, box_text, area_text;
    for (unsigned i = first; i < stop; ++i) {
        const auto& row = rows[i];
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

        if (!coverage) {
            const auto layer = layer_pairs[2 * row.task], datatype = layer_pairs[2 * row.task + 1];
            md += "| "; number(md, ordinal_base + i + 1);
            md += " | `"; md += direction_label(row.kind, false); md += "` | "; number(md, layer);
            md += " | "; number(md, datatype); md += " | `"; md += box_text;
            md += "` | `"; md += area_text; md += "` | "; number(md, row.vertex_count);
            md += " | `inventory-"; number(md, refs[i], 6);
            md += "` | `"; md.append(sha.data(), sha.size()); md += "` | "; number(md, row.vertex_count - shown);
            md += " | `"; md.append(vertices.data(), preview_end); md += "]` |\n";
        }

        json_row_header(json, row, layer_pairs, ordinal_base + i + 1, coverage, sha, box_text, area_text);
        json += vertices; json += "}\n";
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
            blocks.push_back(std::async(std::launch::async, render, rows, points, layer_pairs, ids.data(),
                                        first, end, preview, 0u, false));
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
