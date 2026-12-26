// src/models/mistral5/kernels/cold_start.hpp - Krater: a fresh process's first matrix product, for the card loss at a prompt's first
// one. --cold VRAM_GIB PINNED_GIB COPY(0|1) PAUSE_MS EARLY(0|1) FREE(0..2): fills the card, pins host memory, waits, then one 1536-row product as the
// prompt's gdp input port runs it, beside host-to-card copies when COPY.
// FREE, while the products run: 1 frees a block of 32 MiB, 2 hands a new BLAS handle its workspace (which frees the handle's own block). Prints the output's checksum: every process must give the same.
#pragma once

#include "basalt/core/code_unit.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cublas_v2.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {

inline int cold_start(int argc, char** argv) {
    namespace mx = basalt::prefill::mxfp8;
    const auto num = [&](int i, double d) { return argc > i ? std::atof(argv[i]) : d; };
    const double vram = num(2, 0), pin = num(3, 0);
    const bool copy = num(4, 0) != 0, early = num(6, 0) != 0;
    const int pause = (int) num(5, 0), drop = (int) num(7, 0);
    constexpr int64_t K = 3072, R = 12288, rows = 1536;
    constexpr size_t G = 1ull << 30, kPiece = 512ull << 20;
    if (early) core::CodeCheck::get().load({"moe_mxfp8", "elementwise"});
    std::vector<uint8_t> w((size_t) R * (K / 128) * 132);
    std::vector<float> x((size_t) rows * K);
    uint32_t s = 12345;
    const auto next = [&] { return s = s * 1664525u + 1013904223u, s >> 8; };
    for (size_t i = 0; i < w.size(); ++i) {
        const size_t in = i % 132;
        w[i] = in >= 128 ? (uint8_t) (118 + next() % 6) : (uint8_t) (next() & 0xF7);   // four block scales after the codes; no NaN code
    }
    for (float& v : x) v = (float) (int) (next() % 2001) / 1000.0f - 1.0f;
    uint8_t *dw = nullptr, *stage = nullptr;
    float *dx = nullptr, *dy = nullptr;
    void* act = nullptr;
    int32_t *bounds = nullptr, *blk = nullptr;
    uint64_t* sum = nullptr;
    std::vector<void*> hold;
    bool ok = cudaMalloc(&dw, w.size()) == cudaSuccess && cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice) == cudaSuccess;
    for (double g = 0; ok && g < vram; g += 1) {
        void* p = nullptr;
        ok = cudaMalloc(&p, G) == cudaSuccess && cudaMemset(p, 1, G) == cudaSuccess;
        hold.push_back(p);
    }
    std::vector<uint8_t*> host;
    for (double g = 0; ok && g < pin; g += 1) {
        uint8_t* p = nullptr;
        ok = cudaHostAlloc((void**) &p, G, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
        if (ok) std::memset(p, 3, G), host.push_back(p);
    }
    cudaStream_t st = nullptr, cs = nullptr;
    const size_t out = (size_t) rows * R * 4, pages = (out + 65535) / 65536;
    ok = ok && cudaStreamCreate(&st) == cudaSuccess && cudaStreamCreate(&cs) == cudaSuccess && cudaHostAlloc((void**) &sum, pages * 8, cudaHostAllocDefault) == cudaSuccess;
    if (pause) std::this_thread::sleep_for(std::chrono::milliseconds(pause));
    // the prompt's buffers are fresh too
    ok = ok && cudaMalloc(&dx, x.size() * 4) == cudaSuccess && cudaMalloc(&dy, out) == cudaSuccess && cudaMalloc(&act, mx::act_bytes(rows, K)) == cudaSuccess &&
         cudaMalloc(&bounds, 64) == cudaSuccess && cudaMalloc(&blk, 64) == cudaSuccess && cudaMalloc(&stage, kPiece * 4) == cudaSuccess;
    cublasHandle_t blas = nullptr;
    void *block = nullptr, *ws = nullptr;
    cudaEvent_t end = nullptr;
    ok = ok && cudaEventCreate(&end) == cudaSuccess;
    if (drop == 1) ok = ok && cudaMalloc(&block, 32u << 20) == cudaSuccess;
    if (drop == 2) ok = ok && cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS && cudaMalloc(&ws, 32u << 20) == cudaSuccess;
    if (!ok) return std::printf("cold: no memory\n"), 2;
    cudaMemcpyAsync(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice, st);
    if (copy && !host.empty())
        for (int i = 0; i < 16; ++i) cudaMemcpyAsync(stage + (size_t) (i % 4) * kPiece, host[(size_t) i % host.size()] + (size_t) (i & 1) * kPiece, kPiece, cudaMemcpyHostToDevice, cs);
    uint64_t h[2] = {};
    for (int round = 0; round < 2; ++round) {
        const int32_t b[2] = {0, (int32_t) rows};
        cudaMemcpyAsync(bounds, b, 8, cudaMemcpyHostToDevice, st);
        mx::plan_blocks(bounds, 1, blk, st);
        mx::quantize_tokens(dx, rows, K, K, act, st);
        mx::Product p;
        p.base = dw, p.w_rows = R, p.w_cols = K, p.n = 1, p.act = act, p.act_rows = rows, p.bounds = bounds, p.blk_off = blk;
        p.blocks = mx::max_blocks(rows, 1), p.dst = dy, p.ld_dst = R;
        for (int i = 0; i < 8; ++i) mx::run(p, st);
        if (drop && round == 0) {
            cudaEventRecord(end, st);
            const int before = (int) cudaEventQuery(end);
            const auto t0 = std::chrono::steady_clock::now();
            if (drop == 1) cudaFree(block);
            else cublasSetStream(blas, st), cublasSetWorkspace(blas, ws, 32u << 20);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const int after = (int) cudaEventQuery(end);
            std::printf("cold: the free took %.2f ms, the products %s before it and %s after it\n", ms, before ? "ran" : "had ended",
                        after ? "still ran" : "had ended");
            std::fflush(stdout);
        }
        std::memset(sum, 0, pages * 8);
        basalt::kernels::page_sums(dy, out, sum, st);
        const cudaError_t e = cudaStreamSynchronize(st);
        if (e != cudaSuccess) return std::printf("cold: %s\n", cudaGetErrorString(e)), 3;
        for (size_t i = 0; i < pages; ++i) h[round] = (h[round] ^ sum[i]) * 0x9E3779B97F4A7C15ull, h[round] ^= h[round] >> 31;
    }
    const cudaError_t e = cudaStreamSynchronize(cs);
    std::printf("cold %016llx %016llx copies %d\n", (unsigned long long) h[0], (unsigned long long) h[1], (int) e);
    std::fflush(stdout);
    return 0;
}

}  // namespace basalt::models::mistral5
