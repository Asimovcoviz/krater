// include/basalt/core/device_take_local.hpp - Krater: a device buffer that really lies on the card.
//
// The Windows driver may answer hipMalloc with host memory although the card has room (seen for one 432 MiB block beside
// 2 GiB that went well). Every kernel on it then runs at PCIe speed, 20 to 30 times slower, with right results and no
// error. So a large take is probed: 8 MiB filled at its start, its end and on the way. A slow block is held while the next try
// runs, so that the driver has to look elsewhere, and given back afterwards.
#pragma once

#include "basalt/core/device_take.hpp"
#include "basalt/gpu/runtime.hpp"
#include "basalt/log.hpp"

#include <chrono>

namespace basalt::core {

inline bool lies_on_card(void* p, size_t bytes, cudaStream_t st) {
    constexpr size_t kProbe = 8ull << 20;
    if (bytes < 2 * kProbe) return true;
    const size_t steps = std::max<size_t>(2, bytes >> 28);   // its start, its end and every 256 MiB between
    for (size_t k = 0; k <= steps; ++k) {
        const size_t at = (bytes - kProbe) / steps * k & ~size_t(255);
        double best = 1e9;
        for (int i = 0; i < 4; ++i) {   // the first fill may include the block's first mapping
            cudaStreamSynchronize(st);
            const auto t0 = std::chrono::steady_clock::now();
            cudaMemsetAsync((uint8_t*) p + at, 0, kProbe, st);
            cudaStreamSynchronize(st);
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        if (best > 0.2) return false;   // 0.05 ms on the card, 0.31 ms and more in host memory
    }
    return true;
}

/// device_take, tried up to `tries` times until the block lies on the card. `local` turns false when none did: the
/// last block is still good to use, only slow.
inline void* device_take_local(std::vector<void*>& owned, size_t bytes, bool& ok, bool& local, cudaStream_t st, int tries = 4) {
    std::vector<void*> slow;
    void* p = nullptr;
    for (int i = 0; ok && i < tries; ++i) {
        bool got = true;
        void* q = device_take(owned, bytes, got);
        if (!got) {
            if (p == nullptr) ok = false;
            else (void) cudaGetLastError();
            break;
        }
        if (p != nullptr) slow.push_back(p);
        p = q;
        if (lies_on_card(p, bytes, st)) {
            if (i > 0) basalt::log::info("basalt core", "%llu MiB lay in host memory, on the card at try %d", (unsigned long long) (bytes >> 20), i + 1);
            for (void* s : slow) cudaFree(s), owned.erase(std::find(owned.begin(), owned.end(), s));
            return p;
        }
    }
    for (void* s : slow) cudaFree(s), owned.erase(std::find(owned.begin(), owned.end(), s));
    if (ok) {
        local = false;
        basalt::log::warn("basalt core", "%llu MiB stay in host memory (the driver gives none on the card)", (unsigned long long) (bytes >> 20));
    }
    return p;
}

}  // namespace basalt::core
