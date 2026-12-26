// include/basalt/core/redraw_seed.hpp - Krater: the seed of a row's second draw.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace basalt::core {

/// The seed a refused row is drawn again with. The window drew the row with (seed, position) and the pick was refused, so
/// that number is known to lie in a refused token's share: under the mask it would favour the tokens listed after it. The
/// new seed mixes in what the row may draw now (`mask` [(n + 31) / 32] words and `bias` [n], either may be null): a second
/// refusal changes them and so takes another number, and nothing is remembered between rows, slots or requests.
inline uint64_t redraw_seed(uint64_t seed, const uint32_t* mask, const float* bias, int n) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    const auto mix = [&h](uint64_t w) {
        h = (h ^ w) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
    };
    if (mask != nullptr)
        for (int i = 0; i < (n + 31) / 32; ++i) mix(mask[i]);
    mix(0x4B52ull);   // a mask alone and a bias alone never read the same
    if (bias != nullptr)
        for (int i = 0; i < n; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, bias + i, 4);
            if (w != 0) mix((uint64_t) (uint32_t) i << 32 | w);
        }
    return seed ^ (h | 1ull);   // never the seed itself
}

}  // namespace basalt::core
