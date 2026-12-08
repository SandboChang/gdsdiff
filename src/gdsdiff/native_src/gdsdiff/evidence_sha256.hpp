#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace gdsdiff::cuda_exact::artifacts {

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

inline constexpr std::array<std::uint32_t, 8> kShaInitial = {
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
};

inline std::array<char, 64> finish_sha256(std::array<std::uint32_t, 8> state, std::string_view text, std::uint64_t size) {
    const auto bits = size * 8;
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

inline std::array<char, 64> sha256_hex(std::string_view text) {
    auto state = kShaInitial;
    const auto size = text.size();
    while (text.size() >= 64) {
        sha256_block(state, reinterpret_cast<const unsigned char*>(text.data()));
        text.remove_prefix(64);
    }
    return finish_sha256(state, text, size);
}

class StreamingSha256 {
    std::array<std::uint32_t, 8> state_ = kShaInitial;
    std::array<char, 64> pending_;
    std::uint64_t size_ = 0;
    size_t used_ = 0;

public:
    void update(std::string_view text) {
        size_ += text.size();
        if (used_) {
            const auto n = std::min(text.size(), 64 - used_);
            std::memcpy(pending_.data() + used_, text.data(), n);
            used_ += n;
            text.remove_prefix(n);
            if (used_ != 64) return;
            sha256_block(state_, reinterpret_cast<const unsigned char*>(pending_.data()));
            used_ = 0;
        }
        while (text.size() >= 64) {
            sha256_block(state_, reinterpret_cast<const unsigned char*>(text.data()));
            text.remove_prefix(64);
        }
        if (!text.empty()) {
            std::memcpy(pending_.data(), text.data(), text.size());
            used_ = text.size();
        }
    }

    std::array<char,64> finish() const {
        return finish_sha256(state_, {pending_.data(), used_}, size_);
    }
};

}  // namespace gdsdiff::cuda_exact::artifacts
