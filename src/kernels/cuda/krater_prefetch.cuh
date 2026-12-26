// krater_prefetch.cuh - KRATER: extra blocks behind a compute-bound launch that pull the next launch's weights into the L2 while
// the launch computes (constant data, nothing is written, results cannot change).  A launch of few blocks leaves work groups
// and the memory bus idle; the same loads inside the computing blocks only cost registers and were slower.
#pragma once

#include "../krater_prefetch.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

struct KraterPrefetch {
    const uint8_t* p[2] = {nullptr, nullptr};
    uint32_t bytes[2] = {0, 0};
};

constexpr int kPrefetchLine = 128;            // an L2 line
constexpr uint32_t kPrefetchBlock = 512u << 10;   // bytes one block pulls

inline int krater_prefetch_blocks(const KraterPrefetch& v) {
    int n = 0;
    for (const uint32_t b : v.bytes) n += (int) ((b + kPrefetchBlock - 1) / kPrefetchBlock);
    return n;
}

// block e of the extra blocks, THREADS threads
template <int THREADS>
__device__ __forceinline__ void krater_prefetch_body(const KraterPrefetch& v, int e) {
    constexpr int kPer = (int) (kPrefetchBlock / kPrefetchLine) / THREADS;
    const int n0 = (int) ((v.bytes[0] + kPrefetchBlock - 1) / kPrefetchBlock), r = e < n0 ? 0 : 1;
    if (r == 1) e -= n0;
    const uint8_t* p = v.p[r];
    const uint32_t size = v.bytes[r], base = (uint32_t) e * kPrefetchBlock + (uint32_t) threadIdx.x * kPrefetchLine;
    unsigned x[kPer];
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const uint32_t at = base + (uint32_t) (k * THREADS * kPrefetchLine);
        x[k] = at < size ? *reinterpret_cast<const unsigned*>(p + at) : 0u;
    }
    unsigned s = 0;
#pragma unroll
    for (int k = 0; k < kPer; ++k) s ^= x[k];
    asm volatile("" : : "v"(s));   // keeps the loads
}

}  // namespace basalt::kernels
