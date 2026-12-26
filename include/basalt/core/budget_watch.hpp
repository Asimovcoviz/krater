// include/basalt/core/budget_watch.hpp - Krater: how close the process comes to the card memory Windows lets it keep.
//
// Past DXGI's local budget Windows may move the process's blocks out of the card while kernels run. The watch samples the
// budget and the use every 2 ms and says each new low at once, so that the line stands in the log even when the card is lost.
#pragma once

#include "basalt/core/krater_time.hpp"
#include "basalt/gpu/runtime.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <atomic>
#include <chrono>
#include <thread>

namespace basalt::core {

class BudgetWatch {
public:
    ~BudgetWatch() { stop(); }
    void start() {
        if (t_.joinable()) return;
        hipDeviceProp_t p;
        uint64_t b = 0, u = 0;
        if (hipGetDeviceProperties(&p, 0) != hipSuccess || !basalt::platform::local_vram_budget(b, u, p.luid)) return;
        go_ = true;
        t_ = std::thread([this, p] {
            long long low = 1ll << 40, first = 0;
            uint64_t most = 0;
            int n = 0;
            uint32_t at = 0;
            const auto t0 = std::chrono::steady_clock::now();
            auto since = t0;
            bool told = false;
            for (; go_; std::this_thread::sleep_for(std::chrono::milliseconds(2))) {
                const auto now = std::chrono::steady_clock::now();
                const auto ms = [&](auto t) { return (long long) std::chrono::duration_cast<std::chrono::milliseconds>(now - t).count(); };
                if (const uint32_t k = KraterTime::get().reached(); k != at) {
                    if (told || at == 0) basalt::log::info("basalt budget", "the card reached stage %u after %lld ms", k, ms(t0));
                    at = k, since = now, told = false;
                } else if (!told && KraterTime::get().queued() > at && ms(since) > 200) {
                    told = true, basalt::log::info("basalt budget", "the card stands at stage %u since %lld ms (%lld ms after the start)", at, ms(since), ms(t0));
                }
                uint64_t b = 0, u = 0;
                if (!basalt::platform::local_vram_budget(b, u, p.luid)) continue;
                const long long left = ((long long) b - (long long) u) / (1 << 20);
                if (n++ == 0) first = left;
                if (left < low - 16) low = left, basalt::log::info("basalt budget", "%lld MiB left of the budget of %llu MiB", left, (unsigned long long) (b >> 20));
                if (u + (16u << 20) < most) basalt::log::info("basalt budget", "the use fell from %llu to %llu MiB (budget %llu)", (unsigned long long) (most >> 20), (unsigned long long) (u >> 20), (unsigned long long) (b >> 20)), most = u;
                most = std::max(most, u);
            }
            basalt::log::info("basalt budget", "watched %d times: %lld MiB left at first, %lld at least", n, first, low);
        });
    }
    void stop() {
        go_ = false;
        if (t_.joinable()) t_.join();
    }

private:
    std::atomic<bool> go_{false};
    std::thread t_;
};

}  // namespace basalt::core
