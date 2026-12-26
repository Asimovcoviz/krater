// src/models/mistral5/kernels/down_col_parity.hpp - Krater: the column form of an expert's down matrix (mxfp4_col.hpp) against
// plain doubles over the row form, and its time.
#pragma once

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mxfp4_col.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {

inline bool test_down_col(bool bench) {
    namespace bk = basalt::kernels;
    const int H = 768, F = 4096, NG = 50;
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, H, F);
    bk::native_expert_gateless(L, 16.f);
    std::mt19937 rng(5);
    std::vector<uint8_t> rows(L.bytes * NG);
    for (size_t o = 0; o < rows.size(); o += 17) {
        rows[o] = (uint8_t) (rng() % 200 == 0 ? rng() % 3 : 119 + rng() % 6);   // the smallest scales too
        for (int j = 1; j < 17; ++j) rows[o + (size_t) j] = (uint8_t) rng();
    }
    std::vector<uint8_t> cols = rows;
    for (int e = 0; e < NG; ++e) bk::mxfp4_rows_to_cols(rows.data() + (size_t) e * L.bytes + L.down_off, H, F, cols.data() + (size_t) e * L.bytes + L.down_off);
    double cpu_worst = 0;
    if (bk::cpu::cpu_avx512_ok()) {   // the CPU's column product against its row product, 1 to 6 tokens
        struct Q8 { uint16_t d; int8_t q[32]; };
        const int T = 6;
        std::vector<Q8> a((size_t) T * (F / 32));
        for (size_t i = 0; i < a.size(); ++i) {
            a[i].d = (uint16_t) (0x2000 + rng() % 0x1000);
            for (int8_t& q : a[i].q) q = (int8_t) (rng() % 100 < (i < F / 32 ? 100u : 17u) ? rng() % 128 : 0);
        }
        for (int nt = 1; nt <= T; ++nt) {
            std::vector<float> x((size_t) nt * H), y((size_t) nt * H);
            const void* act[T];
            float *ox[T], *oy[T];
            for (int t = 0; t < nt; ++t) act[t] = &a[(size_t) t * (F / 32)], ox[t] = &x[(size_t) t * H], oy[t] = &y[(size_t) t * H];
            bk::cpu::mxfp4_512_down_rows(rows.data() + L.down_off, L.d_row, F, act, nt, ox, 0, H);
            for (int r = 0; r < H; r += 256) bk::cpu::mxfp4_512_down_cols(cols.data() + L.down_off, F, act, nt, oy, r, r + 256);
            for (int t = 0; t < nt; ++t) {
                double top = 0, off = 0;
                for (int r = 0; r < H; ++r) top = std::max(top, (double) std::fabs(ox[t][r])), off = std::max(off, (double) std::fabs(ox[t][r] - oy[t][r]));
                cpu_worst = std::max(cpu_worst, std::isfinite(off) && top > 0 ? off / top : 1.0);
            }
        }
    }
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) throw std::runtime_error("down col: no stream");
    std::vector<void*> own;
    auto dev = [&](size_t n, const void* from) {
        void* p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) throw std::runtime_error("down col: no memory");
        own.push_back(p);
        if (from) cudaMemcpy(p, from, n, cudaMemcpyHostToDevice);
        else cudaMemset(p, 0, n);
        return p;
    };
    auto* dw = (uint8_t*) dev(cols.size(), cols.data());
    static const float val[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    double worst = 0;
    bool finite = true;
    const std::vector<int> fills[] = {{1, 2, 3, 1, 5, 2, 1}, std::vector<int>(10, 1), std::vector<int>(20, 1), std::vector<int>(30, 1), std::vector<int>(50, 1)};
    for (const std::vector<int>& fill : fills) {
        const int G = (int) fill.size();
        std::vector<int32_t> start(1, 0);
        std::vector<unsigned long long> ptr;
        for (int g = 0; g < G; ++g) {
            start.push_back(start.back() + fill[(size_t) g]);
            ptr.push_back((unsigned long long) (uintptr_t) (dw + (size_t) g * L.bytes));
        }
        const int P = start.back();
        std::vector<int32_t> dst((size_t) P);
        for (int i = 0; i < P; ++i) dst[(size_t) i] = i;
        std::shuffle(dst.begin(), dst.end(), rng);
        std::vector<float> h((size_t) P * F, 0.f);
        for (size_t i = 0; i < h.size(); ++i)   // a full row, a nearly empty one, then the usual share
            if (rng() % 100 < (i / F == 0 ? 100u : i / F == 1 ? 1u : 17u)) h[i] = (float) (rng() % 1000) * 1e-2f;
        auto* hq = (uint8_t*) dev((size_t) P * (F / 32) * 36, nullptr);
        bk::native_quantize_q8_1((float*) dev(h.size() * 4, h.data()), hq, F, P, st);
        auto* out = (float*) dev((size_t) P * H * 4, nullptr);
        auto* dp = (unsigned long long*) dev(ptr.size() * 8, ptr.data());
        auto *ds = (int32_t*) dev(start.size() * 4, start.data()), *dg = (int32_t*) dev(4, &G), *dd = (int32_t*) dev(dst.size() * 4, dst.data());
        auto run = [&](int n) {
            for (int i = 0; i < n; ++i) bk::mxfp4_down_col(dp, ds, dg, dd, hq, L.down_off, P, out, st);
            if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("down col: launch failed");
        };
        run(bench ? 3000 : 1);   // the clocks come up first
        const auto t0 = std::chrono::steady_clock::now();
        run(bench ? 2000 : 1);
        if (bench)
            std::printf("bench mxfp4_down_col %d experts, %d pairs: %.1f us\n", G, P,
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2000);
        std::vector<float> got((size_t) P * H);
        std::vector<uint8_t> q((size_t) P * (F / 32) * 36);
        cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(q.data(), hq, q.size(), cudaMemcpyDeviceToHost);
        for (int g = 0; g < std::min(G, 8); ++g)
            for (int e = start[(size_t) g]; e < start[(size_t) g + 1]; ++e) {
                double top = 0, off = 0;
                for (int r = 0; r < H; ++r) {
                    double y = 0;
                    const uint8_t* w = rows.data() + (size_t) g * L.bytes + L.down_off + (size_t) r * L.d_row;
                    for (int b = 0; b < F / 32; ++b, w += 17) {
                        const uint8_t* a = q.data() + ((size_t) e * (F / 32) + (size_t) b) * 36;
                        uint16_t half;
                        std::memcpy(&half, a, 2);
                        const int ex = half >> 10 & 31;
                        const double sa = std::ldexp((double) ((half & 1023) | (ex ? 1024 : 0)), std::max(ex, 1) - 25);
                        double sum = 0;
                        for (int c = 0; c < 32; ++c) sum += (double) val[c < 16 ? w[1 + c] & 15 : w[1 + c - 16] >> 4] * (double) (int8_t) a[4 + c];
                        y += sum * sa * std::ldexp(1.0, (int) w[0] - 127);
                    }
                    const float v = got[(size_t) dst[(size_t) e] * H + (size_t) r];
                    finite = finite && std::isfinite(v);
                    top = std::max(top, std::fabs(y)), off = std::max(off, std::fabs(y - (double) v));
                }
                worst = std::max(worst, top > 0 ? off / top : off > 0 ? 1.0 : 0.0);
            }
        while (own.size() > 1) cudaFree(own.back()), own.pop_back();
    }
    std::printf("down col: %.2e of the row's largest, CPU %.2e\n", worst, cpu_worst);
    cudaFree(own[0]);
    cudaStreamDestroy(st);
    return finite && worst < 2e-6 && cpu_worst < 2e-6;
}

}  // namespace basalt::models::mistral5
