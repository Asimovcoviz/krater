// include/basalt/core/code_unit.hpp - Krater: a kernel file's machine code on the card, loaded early and checked.
//
// HIP copies a file's code object to the card at the first launch of any of its kernels. In a big model that moment is the
// first prompt: the card nearly full, tens of GiB of host memory registered, the copy followed at once by a matrix product.
// BASALT_CODE_UNIT(name) at the end of a .cu file enters it here; load_code_units() then loads the named files while the card
// is still empty, and CodeCheck compares the code the card holds later with what it held then.
#pragma once

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/log.hpp"

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace basalt::core {

struct CodeUnit {
    const char* name;
    void (*range)(uint64_t*, void*);   ///< launches a kernel of the file that writes where its code object lies: [0] from, [1] to
};
inline std::vector<CodeUnit>& code_units() {
    static std::vector<CodeUnit> v;
    return v;
}

class CodeCheck {
public:
    static CodeCheck& get() {
        static CodeCheck c;
        return c;
    }
    /// Loads the named files' code (all entered files when the list is empty) and keeps its checksums. Before the weights.
    bool load(std::initializer_list<const char*> names) {
        if (!buf_ && cudaHostAlloc((void**) &buf_, kPages * 8, cudaHostAllocDefault) != cudaSuccess) return false;
        size_t total = 0;
        std::string list;
        for (const CodeUnit& u : code_units()) {
            bool want = names.size() == 0;
            for (const char* n : names) want = want || !std::strcmp(n, u.name);
            if (!want) continue;
            buf_[0] = buf_[1] = 0;
            u.range(buf_, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess || buf_[1] <= buf_[0]) {
                basalt::log::warn("basalt code", "%s: the card does not tell where its code lies", u.name);
                continue;
            }
            Held h{u.name, (const uint8_t*) buf_[0], (size_t) (buf_[1] - buf_[0]), {}};
            if (!sums(h, h.sums)) return false;
            total += h.bytes;
            list += std::string(list.empty() ? "" : ", ") + u.name + " " + std::to_string(h.bytes >> 10) + " KiB " + hex(h.sums);
            held_.push_back(std::move(h));
        }
        basalt::log::info("basalt code", "%zu kernel files on the card early, %.1f MiB: %s", held_.size(), (double) total / 1048576.0, list.c_str());
        return true;
    }
    /// How many 64 KiB pages of the code read otherwise than at load(); each is logged.
    int changed(const char* when) {
        int bad = 0;
        for (const Held& h : held_) {
            std::vector<uint64_t> now;
            if (!sums(h, now)) return -1;
            for (size_t i = 0; i < now.size(); ++i)
                if (now[i] != h.sums[i] && ++bad <= 8)
                    basalt::log::error("basalt code", "%s: page %zu of %zu of %s changed on the card (%016llx, was %016llx)", when, i, now.size(), h.name,
                                       (unsigned long long) now[i], (unsigned long long) h.sums[i]);
        }
        if (!held_.empty()) basalt::log::info("basalt code", "%s: %d pages of the code changed", when, bad);
        return bad;
    }

    /// A test: loads a code object file `n` times over, runs its range kernel `fn` at once and compares the code with the first load.
    void probe(const char* file, const char* fn, int n) {
#if defined(BASALT_BACKEND_HIP)
        if (!buf_ && cudaHostAlloc((void**) &buf_, kPages * 8, cudaHostAllocDefault) != cudaSuccess) return;
        std::vector<uint64_t> first;
        int bad = 0, i = 0;
        for (; i < n; ++i) {
            hipModule_t m = nullptr;
            hipFunction_t k = nullptr;
            if (hipModuleLoad(&m, file) != hipSuccess || hipModuleGetFunction(&k, m, fn) != hipSuccess) {
                basalt::log::error("basalt code", "probe %d: no %s in %s", i, fn, file);
                return;
            }
            buf_[0] = buf_[1] = 0;
            uint64_t* out = buf_;
            void* args[] = {&out};
            const hipError_t e = hipModuleLaunchKernel(k, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr);
            hipDeviceSynchronize();
            if (e != hipSuccess || buf_[1] <= buf_[0]) {
                basalt::log::error("basalt code", "probe %d: the fresh code wrote %llx..%llx (error %d)", i, (unsigned long long) buf_[0], (unsigned long long) buf_[1], (int) e);
                if (++bad > 5) break;
                continue;
            }
            Held h{"probe", (const uint8_t*) buf_[0], (size_t) (buf_[1] - buf_[0]), {}};
            if (!sums(h, h.sums)) break;
            if (first.empty()) first = h.sums;
            for (size_t p = 0; p < first.size(); ++p)
                if (h.sums[p] != first[p] && ++bad < 20) basalt::log::error("basalt code", "probe %d: page %zu of %zu differs at %p", i, p, first.size(), (const void*) h.at);
            hipModuleUnload(m);
        }
        basalt::log::info("basalt code", "probe: %d loads of %s, %d bad, checksum %s", i, file, bad, hex(first).c_str());
#else
        (void) file, (void) fn, (void) n;
#endif
    }

private:
    static constexpr size_t kPages = 4096;
    struct Held {
        const char* name;
        const uint8_t* at;
        size_t bytes;
        std::vector<uint64_t> sums;
    };
    static std::string hex(const std::vector<uint64_t>& s) {
        uint64_t x = 0;
        for (uint64_t v : s) x = (x ^ v) * 0x9E3779B97F4A7C15ull, x ^= x >> 29;
        char b[20];
        std::snprintf(b, sizeof b, "%08x", (unsigned) (x >> 32));
        return b;
    }
    bool sums(const Held& h, std::vector<uint64_t>& out) {
        const size_t n = std::min((h.bytes + 65535) / 65536, kPages);
        std::memset(buf_, 0, n * 8);
        basalt::kernels::page_sums(h.at, std::min(h.bytes, n * 65536), buf_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        out.assign(buf_, buf_ + n);
        return true;
    }
    uint64_t* buf_ = nullptr;
    std::vector<Held> held_;
};

}  // namespace basalt::core

#if defined(BASALT_BACKEND_HIP) && defined(__HIPCC__)
#if defined(__AMDGCN__)
#define BASALT_CODE_RANGE(from, to)                                                                                          \
    asm volatile(".hidden etext\n\ts_getpc_b64 s[40:41]\n\ts_add_u32 s40, s40, __executable_start@rel32@lo+4\n\t"                            \
                 "s_addc_u32 s41, s41, __executable_start@rel32@hi+12\n\ts_mov_b64 %0, s[40:41]\n\t"                        \
                 "s_getpc_b64 s[40:41]\n\ts_add_u32 s40, s40, etext@rel32@lo+4\n\t"                                          \
                 "s_addc_u32 s41, s41, etext@rel32@hi+12\n\ts_mov_b64 %1, s[40:41]" : "=s"(from), "=s"(to) : : "s40", "s41", "scc")
#else
#define BASALT_CODE_RANGE(from, to) (void) 0
#endif
#define BASALT_CODE_UNIT(name)                                                                                               \
    namespace {                                                                                                              \
    __global__ void code_range_##name(uint64_t* out) {                                                                       \
        uint64_t from = 0, to = 0;                                                                                           \
        BASALT_CODE_RANGE(from, to);                                                                                         \
        out[0] = from, out[1] = to;                                                                                          \
    }                                                                                                                        \
    void code_launch_##name(uint64_t* out, void* st) { code_range_##name<<<1, 1, 0, (cudaStream_t) st>>>(out); }           \
    [[maybe_unused]] const bool code_entered_##name = (basalt::core::code_units().push_back({#name, code_launch_##name}), true); \
    }
#else
#define BASALT_CODE_UNIT(name)
#endif
