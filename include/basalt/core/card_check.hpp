#pragma once
// include/basalt/core/card_check.hpp - Krater: checksums of what the card holds and of host memory as the card reads it
// (BASALT_KRATER_VERIFY=1). `note` keeps the sums of device blocks, `changed` names the blocks that differ since; `host_view`
// copies registered host blocks to the card as a prompt does and compares the card's sums with the CPU's.
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class CardCheck {
public:
    static constexpr size_t kPage = 65536;
    struct Block {
        std::string name;
        const uint8_t* p = nullptr;
        size_t bytes = 0;
        std::vector<uint64_t> sums;
    };
    static bool on() {
        static const bool v = std::getenv("BASALT_KRATER_VERIFY") != nullptr;
        return v;
    }
    void note(std::vector<Block> blocks) {
        blocks_ = std::move(blocks);
        for (Block& b : blocks_) card(b.p, b.bytes, b.sums);
        basalt::log::info("basalt check", "%zu blocks on the card noted", blocks_.size());
    }
    int changed(const char* when) {
        int n = 0;
        for (const Block& b : blocks_) {
            std::vector<uint64_t> s;
            card(b.p, b.bytes, s);
            size_t bad = 0, first = 0;
            for (size_t i = 0; i < s.size(); ++i)
                if (s[i] != b.sums[i] && bad++ == 0) first = i;
            if (bad && ++n <= 12)
                basalt::log::error("basalt check", "%s: %s at %p changed: %zu of %zu pages, the first %zu", when, b.name.c_str(), (const void*) b.p, bad, s.size(), first);
        }
        basalt::log::info("basalt check", "%s: %d of %zu blocks on the card changed", when, n, blocks_.size());
        return n;
    }
    /// Host blocks of one size at most `most` bytes, copied in on a stream of their own.
    int host_view(const std::vector<Block>& v, size_t most, const char* when) {
        const size_t slot = (most + 4095) / 4096 * 4096, pages = (slot + kPage - 1) / kPage;
        const int kAt = 32;
        uint8_t* d = nullptr;
        uint64_t *o = nullptr, *h = nullptr;
        cudaStream_t st = nullptr;
        int bad = 0;
        std::vector<uint64_t> cpu(v.size() * pages, 0);
        std::atomic<size_t> next{0};
        std::vector<std::thread> t;
        for (int k = 0; k < 8; ++k)
            t.emplace_back([&] {
                for (size_t i; (i = next++) < v.size();)
                    for (size_t p = 0; p * kPage < v[i].bytes; ++p) cpu[i * pages + p] = sum(v[i].p + p * kPage, std::min(kPage, v[i].bytes - p * kPage));
            });
        if (cudaMalloc((void**) &d, slot * kAt) == cudaSuccess && cudaMalloc((void**) &o, pages * kAt * 8) == cudaSuccess &&
            cudaHostAlloc((void**) &h, pages * kAt * 8, cudaHostAllocDefault) == cudaSuccess && cudaStreamCreate(&st) == cudaSuccess) {
            std::vector<uint64_t> gpu(cpu.size(), 0);
            for (size_t a = 0; a < v.size(); a += kAt) {
                const size_t n = std::min<size_t>(kAt, v.size() - a);
                cudaMemsetAsync(o, 0, pages * kAt * 8, st);
                for (size_t i = 0; i < n; ++i) cudaMemcpyAsync(d + i * slot, v[a + i].p, v[a + i].bytes, cudaMemcpyHostToDevice, st);
                for (size_t i = 0; i < n; ++i) basalt::kernels::page_sums(d + i * slot, v[a + i].bytes, o + i * pages, st);
                cudaMemcpyAsync(h, o, pages * kAt * 8, cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                std::copy(h, h + n * pages, gpu.begin() + (std::ptrdiff_t) (a * pages));
            }
            for (std::thread& x : t) x.join();
            for (size_t i = 0; i < v.size(); ++i)
                if (!std::equal(gpu.begin() + (std::ptrdiff_t) (i * pages), gpu.begin() + (std::ptrdiff_t) ((i + 1) * pages), cpu.begin() + (std::ptrdiff_t) (i * pages)) && ++bad <= 12)
                    basalt::log::error("basalt check", "%s: the card reads %s at %p otherwise than the CPU", when, v[i].name.c_str(), (const void*) v[i].p);
            basalt::log::info("basalt check", "%s: %d of %zu host blocks read otherwise by the card", when, bad, v.size());
        } else {
            for (std::thread& x : t) x.join();
            basalt::log::warn("basalt check", "%s: no room for the host check", when);
        }
        if (st) cudaStreamDestroy(st);
        if (h) cudaFreeHost(h);
        if (o) cudaFree(o);
        if (d) cudaFree(d);
        // the CPU's own bytes against their first sums: did host memory itself change?
        if (first_.empty()) first_ = cpu, where_ = addresses(v);
        else if (where_ == addresses(v)) {
            size_t c = 0;
            for (size_t i = 0; i < v.size(); ++i) c += !std::equal(cpu.begin() + (std::ptrdiff_t) (i * pages), cpu.begin() + (std::ptrdiff_t) ((i + 1) * pages), first_.begin() + (std::ptrdiff_t) (i * pages));
            basalt::log::info("basalt check", "%s: %zu host blocks changed since the first look", when, c);
        }
        return bad;
    }

private:
    static uint64_t sum(const uint8_t* p, size_t bytes) {
        const uint32_t* w = (const uint32_t*) p;
        uint32_t a = 0, b = 0;
        for (uint32_t i = 0, n = (uint32_t) (bytes / 4); i < n; ++i) a += w[i], b += w[i] * (2 * i + 1);
        return (uint64_t) b << 32 | a;
    }
    static std::vector<const uint8_t*> addresses(const std::vector<Block>& v) {
        std::vector<const uint8_t*> a;
        for (const Block& b : v) a.push_back(b.p);
        return a;
    }
    static void card(const uint8_t* p, size_t bytes, std::vector<uint64_t>& s) {
        s.assign((bytes + kPage - 1) / kPage, 0);
        uint64_t* o = nullptr;
        if (s.empty() || cudaMalloc((void**) &o, s.size() * 8) != cudaSuccess) return;
        basalt::kernels::page_sums(p, bytes, o, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(s.data(), o, s.size() * 8, cudaMemcpyDeviceToHost);
        cudaFree(o);
    }
    std::vector<Block> blocks_;
    std::vector<uint64_t> first_;
    std::vector<const uint8_t*> where_;
};

}  // namespace basalt::core
