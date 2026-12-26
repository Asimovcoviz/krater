#pragma once
// include/basalt/core/card_alive.hpp - Krater: whether the card still computes. HIP on Windows reports success for every call
// after a driver reset took the device from the process: the windows then return at once with whatever the host buffers
// held, and a request streams <unk> as if it were an answer. A fresh number sent to the card and back tells the two apart.
#include "basalt/core/krater_time.hpp"
#include "basalt/gpu/runtime.hpp"
#include "basalt/log.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace basalt::core {

/// Called where windows run (one thread). Checks at most every 100 ms unless `now`; a lost card ends the process, so that the
/// server fails the request with a reason and starts a fresh engine for the next one. BASALT_KRATER_CARD_PROBE=N: the N-th
/// check fails (a test of that path). `where` names the place for the log: the loss lies between it and the last good check.
inline void card_alive(bool now = false, const char* where = "a window") {
#if defined(BASALT_BACKEND_HIP)
    using Clock = std::chrono::steady_clock;
    static Clock::time_point last{}, seen = Clock::now();
    static uint32_t* host = nullptr;     // [0] sent, [1] back
    static uint32_t* card = nullptr;
    static cudaStream_t st = nullptr;
    static uint32_t n = 0;
    static const char* good = "the start";   // the last check that went well
    static const bool ready = cudaStreamCreate(&st) == cudaSuccess && cudaMalloc(&card, 256) == cudaSuccess &&
                              cudaHostAlloc((void**) &host, 256, cudaHostAllocDefault) == cudaSuccess;
    static const uint32_t probe = std::getenv("BASALT_KRATER_CARD_PROBE") ? (uint32_t) std::atoi(std::getenv("BASALT_KRATER_CARD_PROBE")) : 0;
    const Clock::time_point t = Clock::now();
    if (!ready || (!now && t - last < std::chrono::milliseconds(100))) return;
    last = t;
    host[0] = ++n * 2654435761u | 1u, host[1] = 0;
    const cudaError_t before = cudaPeekAtLastError();
    const cudaError_t in = cudaMemcpyAsync(card, host, 4, cudaMemcpyHostToDevice, st);
    const cudaError_t out = cudaMemcpyAsync(host + 1, card, 4, cudaMemcpyDeviceToHost, st);
    const cudaError_t sync = cudaStreamSynchronize(st);
    const Clock::time_point was = seen;
    if (in == cudaSuccess && out == cudaSuccess && sync == cudaSuccess && host[1] == host[0] && n != probe) {
        good = where, seen = Clock::now();
        return;
    }
    const auto ms = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
    basalt::log::error("basalt serve", "card lost between '%s' and '%s' (check %u, last good one %.0f ms ago, this one took %.0f ms; "
                       "errors: before %d, copies %d %d, wait %d; sent %08x, back %08x)", good, where, n, ms(t - was), ms(Clock::now() - t),
                       (int) before, (int) in, (int) out, (int) sync, host[0], host[1]);
    if (const std::string c = KraterTime::get().last_crumb(); !c.empty()) basalt::log::error("basalt serve", "the card's crumbs: %s", c.c_str());
    basalt::log::error("basalt serve", "the graphics card no longer answers (a driver reset): the engine ends, the next request starts a new one");
    std::printf("ERR the graphics card no longer answers (a driver reset); the engine restarts with the next request\n");
    std::fflush(stdout);
#if defined(_WIN32)
    TerminateProcess(GetCurrentProcess(), 70);   // an exit runs the driver's DLL detach, which waits for the lost card for ever
#endif
    std::_Exit(70);
#else
    (void) now, (void) where;
#endif
}

}  // namespace basalt::core
