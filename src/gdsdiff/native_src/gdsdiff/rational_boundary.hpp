#pragma once

#include <cstdint>

namespace gdsdiff::rational_boundary {

#ifdef __CUDACC__
#define GDS_RATIONAL_HD __host__ __device__
#else
#define GDS_RATIONAL_HD
#endif

using Wide = __int128;
// Determinants use at most 61 bits. Mediant winding predicates in this
// frame multiply at most four coordinate differences and fit signed int128.
constexpr int coordinate_limit = 1 << 30;

struct Vertex {
    int x, y;  // Integer floors in the local frame.
    std::uint64_t rx, ry, den;

    GDS_RATIONAL_HD bool operator==(const Vertex& b) const {
        if (x != b.x || y != b.y) return false;
        if (den == b.den) return rx == b.rx && ry == b.ry;
        return Wide(rx)*b.den == Wide(b.rx)*den && Wide(ry)*b.den == Wide(b.ry)*den;
    }

    GDS_RATIONAL_HD bool operator<(const Vertex& b) const {
        if (x != b.x) return x < b.x;
        if (den == b.den || (!rx && !b.rx)) {
            if (rx != b.rx) return rx < b.rx;
        } else {
            const auto lhs = Wide(rx)*b.den, rhs = Wide(b.rx)*den;
            if (lhs != rhs) return lhs < rhs;
        }
        if (y != b.y) return y < b.y;
        if (den == b.den) return ry < b.ry;
        return Wide(ry)*b.den < Wide(b.ry)*den;
    }
};

struct IntegerVertex { int x, y; };
struct FractionVertex {
    unsigned index, reserved;
    std::uint64_t rx, ry, den;
};

GDS_RATIONAL_HD inline std::uint64_t gcd(std::uint64_t a, std::uint64_t b) {
    while (b) { const auto r = a%b; a=b; b=r; }
    return a;
}

GDS_RATIONAL_HD inline Vertex reduce(Vertex p) {
    if (p.den == 1) return p;
    const auto divisor = gcd(gcd(p.rx,p.ry),p.den);
    return {p.x,p.y,p.rx/divisor,p.ry/divisor,p.den/divisor};
}

template <class Point, class Parameter>
GDS_RATIONAL_HD Vertex at(Point a, Point b, Parameter t) {
    if (!t.numerator) return {a.x,a.y,0,0,1};
    if (t.numerator == t.denominator) return {b.x,b.y,0,0,1};
    if (t.denominator < (1ll<<33)) {
        const auto distance = [&](int lo,int hi) { return lo*t.denominator+(hi-lo)*t.numerator; };
        const auto x = distance(a.x,b.x), y = distance(a.y,b.y);
        const auto whole_x = int(x/t.denominator), whole_y = int(y/t.denominator);
        const auto rx = std::uint64_t(x-whole_x*t.denominator), ry = std::uint64_t(y-whole_y*t.denominator);
        return {whole_x,whole_y,rx,ry,rx || ry ? std::uint64_t(t.denominator) : 1u};
    }
    const auto numerator = [&](int lo, int hi) { return Wide(lo)*t.denominator+Wide(hi-lo)*t.numerator; };
    const auto x = numerator(a.x,b.x), y = numerator(a.y,b.y);
    // Inputs and every point between them are nonnegative in this frame.
    const auto whole_x = int(x/t.denominator), whole_y = int(y/t.denominator);
    const auto rx = std::uint64_t(x-Wide(whole_x)*t.denominator), ry = std::uint64_t(y-Wide(whole_y)*t.denominator);
    return {whole_x,whole_y,rx,ry,rx || ry ? std::uint64_t(t.denominator) : 1u};
}

struct Ray {
    int x, y;

    GDS_RATIONAL_HD bool upper() const { return y > 0 || (!y && x >= 0); }
    GDS_RATIONAL_HD Ray reverse() const { return {-x,-y}; }
};

GDS_RATIONAL_HD inline std::int64_t turn(Ray a, Ray b) {
    return std::int64_t(a.x)*b.y-std::int64_t(a.y)*b.x;
}

GDS_RATIONAL_HD inline bool angle_less(Ray a, Ray b) {
    if (a.upper() != b.upper()) return a.upper();
    return turn(a,b) > 0;
}

enum Bits : unsigned char { old_shape = 1, new_shape = 2, allow_old = 4, allow_new = 8 };

// Same four classification codes as the existing coverage packets.
GDS_RATIONAL_HD inline unsigned label(unsigned filled) {
    switch (filled & (old_shape|new_shape)) {
        case old_shape: return filled & allow_old ? 4 : 2;
        case new_shape: return filled & allow_new ? 5 : 3;
        default: return 0;
    }
}

struct Arc {
    Vertex first, last;
    Ray ray;
    int base_x, base_y;
    unsigned tag, edge;

    GDS_RATIONAL_HD bool same_boundary(const Arc& b) const {
        return tag == b.tag && first == b.first && last == b.last;
    }

    GDS_RATIONAL_HD bool operator<(const Arc& b) const {
        if (tag != b.tag) return tag < b.tag;
        if (!(first == b.first)) return first < b.first;
        if (angle_less(ray,b.ray)) return true;
        if (angle_less(b.ray,ray)) return false;
        return last < b.last;
    }
};

struct Ring {
    unsigned first, count, tag;
    int orientation;
    int x0, y0, x1, y1;  // Conservative integer bbox, not used as a verdict.
    unsigned parent;
};

#undef GDS_RATIONAL_HD

}  // namespace gdsdiff::rational_boundary
