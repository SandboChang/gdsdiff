#pragma once

#include "rational_boundary.hpp"

#include <map>
#include <memory_resource>

namespace gdsdiff::rational_boundary {

using Unsigned = unsigned __int128;

// Keep residues by denominator, with one integral carry. The compact
// frame bounds all denominators below 2^122; even adding two residues
// fits signed int128. No common denominator grows with the contour.
class AreaTerms {
    Wide whole_ = 0;
    std::pmr::map<Wide,Wide> residuals_;

public:
    explicit AreaTerms(std::pmr::memory_resource* memory) : residuals_(memory) {}

    void add(Wide n, Wide d = 1) {
        if (!n) return;
        if (d == 1) { whole_ += n; return; }
        auto rem = n%d;
        whole_ += n/d;
        if (rem < 0) { rem += d; --whole_; }
        if (!rem) return;
        auto a = rem, b = d;
        while (b) { const auto r=a%b; a=b; b=r; }
        d /= a;
        rem /= a;
        auto it = residuals_.lower_bound(d);
        if (it == residuals_.end() || it->first != d) residuals_.emplace_hint(it,d,rem);
        else {
            rem += it->second;
            if (rem >= d) { ++whole_; rem-=d; }
            if (rem) it->second=rem; else residuals_.erase(it);
        }
    }

    void append(const AreaTerms& other) {
        whole_ += other.whole_;
        for (const auto& [den,num] : other.residuals_) add(num,den);
    }

    void edge(Vertex a, Vertex b) {
        add(Wide(a.x)*b.y-Wide(b.x)*a.y);
        add(Wide(a.x)*b.ry-Wide(a.y)*b.rx,b.den);
        add(Wide(b.y)*a.rx-Wide(b.x)*a.ry,a.den);
        add(Wide(a.rx)*b.ry-Wide(b.rx)*a.ry,Wide(a.den)*b.den);
    }

    auto whole() const { return whole_; }
    const auto& residuals() const { return residuals_; }
};

}  // namespace gdsdiff::rational_boundary
