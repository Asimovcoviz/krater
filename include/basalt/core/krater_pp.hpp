#pragma once
// Krater: time per section of a prompt read (BASALT_KRATER_PP=1 host time only, =2 the stream is drained at each mark,
// =3 GPU time stamps at each mark, nothing drained).
#include "basalt/log.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
namespace basalt::core::pp {
inline int mode() { static const int v = [] { const char* e = std::getenv("BASALT_KRATER_PP"); return e ? std::atoi(e) : 0; }(); return v; }
struct State { std::vector<cudaEvent_t> ev; std::vector<std::string> nm; size_t used = 0; std::chrono::steady_clock::time_point t; std::vector<std::pair<std::string, std::pair<double, int>>> b; };
inline State& st() { static State s; return s; }
inline void begin() { if (mode()) { st().used = 0; st().nm.clear(); st().b.clear(); st().t = std::chrono::steady_clock::now(); } }
template <class S> inline void mark(const char* n, S stream) {
    if (!mode()) return;
    if (mode() == 3) {
        if (!stream) return;
        State& s = st();
        if (s.used == s.ev.size()) { cudaEvent_t e; if (cudaEventCreate(&e) != cudaSuccess) return; s.ev.push_back(e); }
        cudaEventRecord(s.ev[s.used++], (cudaStream_t) stream);
        s.nm.push_back(n);
        return;
    }
    if (mode() == 2 && stream) cudaStreamSynchronize((cudaStream_t) stream);
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - st().t).count();
    st().t = now;
    for (auto& e : st().b) if (e.first == n) { e.second.first += ms; ++e.second.second; return; }
    st().b.push_back({n, {ms, 1}});
}
inline void mark(const char* n) { mark(n, (void*) nullptr); }
inline void dump(long long tok) {
    if (!mode()) return;
    if (mode() == 3) {
        State& s = st();
        if (s.used) cudaEventSynchronize(s.ev[s.used - 1]);
        for (size_t i = 1; i < s.used; ++i) {
            float ms = 0; cudaEventElapsedTime(&ms, s.ev[i - 1], s.ev[i]);
            bool f = false;
            for (auto& e : s.b) if (e.first == s.nm[i]) { e.second.first += ms; ++e.second.second; f = true; }
            if (!f) s.b.push_back({s.nm[i], {ms, 1}});
        }
        s.used = 0; s.nm.clear();
    }
    std::string s; double sum = 0; char c[96];
    for (auto& e : st().b) { std::snprintf(c, sizeof c, " %s %.2f(%d)", e.first.c_str(), e.second.first, e.second.second); s += c; sum += e.second.first; }
    basalt::log::info("krater pp", "%lld tok, %.1f ms:%s", tok, sum, s.c_str());
}
}  // namespace basalt::core::pp
