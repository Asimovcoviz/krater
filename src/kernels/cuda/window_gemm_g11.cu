// src/kernels/cuda/window_gemm_g11.cu - Krater: the decode window's NVFP4 products for RDNA 3 (gfx11), at most 16 rows of
// activations a launch.  Only dense models use the window product; Qwen4 and Mistral have their own.
//
// A block is kWaves waves: SL slices of K for each of kWaves / SL parts of 16 kTiles matrix rows (SwiGLU: gate parts, then the same rows' up
// parts).  A wave reads the packed weights straight from VRAM into registers, always whole 128-byte lines (256 codes a row):
// with 32 bytes a row and step the lines open at once were twice the L2 and came from VRAM again (570 GB/s).  It turns the
// E2M1 codes to BF16 with byte permutes (no table) and multiplies with the matrix units: A = activations (row = lane & 15),
// B = weights (column = lane & 15), so a lane keeps its own matrix row's sums and applies the group's scale to a 16-value
// dot with one fused step a sum.  The slices' sums meet in shared memory in slice order.  The slices depend on the shapes
// alone: a row's bits are the same at any width.
#include "window_gemm_kernels.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/gpu/hip_mma.cuh"
#include "basalt/gpu/gfx11_wmma.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <type_traits>

namespace basalt::kernels::wgemm::detail {

#if defined(BASALT_BACKEND_HIP)
namespace {

constexpr int kCols = 16;

struct G11Args {
    const uint8_t* w[kMaxMatrices];
    const uint8_t* sp[kMaxMatrices];
    int64_t rows[kMaxMatrices];
    const float* scale[kMaxMatrices];
    float* y[kMaxMatrices];
    uint16_t* y16[kMaxMatrices];
    int64_t ld_y[kMaxMatrices];
    int tile0[kMaxMatrices + 1];
    int n;
    int64_t K;
    int T, epi;
    const uint16_t* act;
    uint16_t* act_out;
};

#if defined(BASALT_HIP_GFX11)
// eight E2M1 codes (nibble j = value j) as BF16 pairs in the order (0,2) (4,6) (1,3) (5,7)
__device__ __forceinline__ void codes8(uint32_t w, uint32_t* o) {
    constexpr uint32_t H1 = 0x40404040u, H0 = 0x3F3F3F00u, L1 = 0xC0804000u, L0 = 0xC0800000u;
    const uint32_t se = w & 0x07070707u, so = (w >> 4) & 0x07070707u;
    const uint32_t he = __builtin_amdgcn_perm(H1, H0, se) | ((w << 4) & 0x80808080u);
    const uint32_t ho = __builtin_amdgcn_perm(H1, H0, so) | (w & 0x80808080u);
    const uint32_t le = __builtin_amdgcn_perm(L1, L0, se), lo = __builtin_amdgcn_perm(L1, L0, so);
    o[0] = __builtin_amdgcn_perm(he, le, 0x05010400u);
    o[1] = __builtin_amdgcn_perm(he, le, 0x07030602u);
    o[2] = __builtin_amdgcn_perm(ho, lo, 0x05010400u);
    o[3] = __builtin_amdgcn_perm(ho, lo, 0x07030602u);
}
// the activations' values in the same order
__device__ __forceinline__ void order8(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t* o) {
    o[0] = __builtin_amdgcn_perm(b, a, 0x05040100u);
    o[1] = __builtin_amdgcn_perm(d, c, 0x05040100u);
    o[2] = __builtin_amdgcn_perm(b, a, 0x07060302u);
    o[3] = __builtin_amdgcn_perm(d, c, 0x07060302u);
}
// two UE4M3 scales (bytes 2 i, 2 i + 1) as FP16 of 2^-8 their value: exact, subnormals too; the epilogue multiplies by 256
__device__ __forceinline__ uint32_t scales2(uint32_t four, int i) {
    return __builtin_amdgcn_perm(0u, four, i ? 0x030C020Cu : 0x010C000Cu) >> 1;
}
__device__ __forceinline__ float half_of(uint32_t two, int i) {
    const __half2 h = *reinterpret_cast<const __half2*>(&two);
    return __half2float(i ? h.y : h.x);
}
#define GLOBAL_PTR(T) const __attribute__((address_space(1))) T*
#endif

template <bool GLU, int SL, int kTiles, int kWaves>
__global__ void __launch_bounds__(kWaves * 32) wgemm_g11_kernel(const G11Args a) {
#if defined(BASALT_HIP_GFX11)
    constexpr int kPartRows = 16 * kTiles, kParts = kWaves / SL, kOut = GLU ? kParts / 2 : kParts;   // parts of a block, parts of its output rows
    __shared__ float sums[kParts][SL][32][kTiles * 8];
    const int w8 = threadIdx.x >> 5, wave = w8 % SL, part = w8 / SL, lane = threadIdx.x & 31, l16 = lane & 15;
    int mi = 0;
    if constexpr (!GLU)
        while (mi + 1 < a.n && (int) blockIdx.x >= a.tile0[mi + 1]) ++mi;
    const int64_t rowb = (int64_t) ((int) blockIdx.x - (GLU ? 0 : a.tile0[mi])) * kPartRows * kOut;
    const int64_t row0 = rowb + (part % kOut) * kPartRows;
    const int mw = GLU ? part / kOut : mi;
    const int nk = (int) (a.K / 64), nl = (nk + 3) / 4;   // 64-value blocks, lines a row
    const int k0 = nl * wave / SL * 4, k1 = min(nl * (wave + 1) / SL * 4, nk);
    // one 32-bit offset a lane for all tiles
    GLOBAL_PTR(char) wb[kTiles];
    GLOBAL_PTR(char) sb[kTiles];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
        const int64_t r = row0 + t * 16;
        wb[t] = (GLOBAL_PTR(char)) (a.w[mw] + r * (a.K / 2));
        sb[t] = (GLOBAL_PTR(char)) (a.sp[mw] + (r >> 7) * nk * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4);
    }
    const auto xb = (GLOBAL_PTR(char)) a.act;
    uint32_t wo = (uint32_t) l16 * (uint32_t) (a.K / 2) + 32u * k0, so = 16u * l16 + 512u * k0;
    uint32_t xo = (uint32_t) min(l16, a.T - 1) * (uint32_t) (2 * a.K) + 128u * k0;
    basalt::gpu::wmma_v8f32 acc[kTiles];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) acc[t] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k = k0; k < k1; k += 4) {
        const int nb = min(4, k1 - k);
        uint4 w[4][kTiles][2];
        uint32_t s[4][kTiles];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t c = b < nb ? b : 0;   // a last line cut short: read again, not used
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                w[b][t][0] = *(GLOBAL_PTR(uint4)) (wb[t] + (wo + 32 * c));
                w[b][t][1] = *(GLOBAL_PTR(uint4)) (wb[t] + (wo + 32 * c + 16));
                s[b][t] = *(GLOBAL_PTR(uint32_t)) (sb[t] + (so + 512 * c));
            }
        }
        asm volatile("" ::: "memory");
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b >= nb) break;
            uint4 x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = *(GLOBAL_PTR(uint4)) (xb + (xo + 128 * b + 16 * i));
            asm volatile("" ::: "memory");
            uint32_t s2[kTiles][2];
#pragma unroll
            for (int t = 0; t < kTiles; ++t) s2[t][0] = scales2(s[b][t], 0), s2[t][1] = scales2(s[b][t], 1);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t ua[8];
                order8(x[2 * g].x, x[2 * g].y, x[2 * g].z, x[2 * g].w, ua);
                order8(x[2 * g + 1].x, x[2 * g + 1].y, x[2 * g + 1].z, x[2 * g + 1].w, ua + 4);
                basalt::gpu::wmma_v16bf16 va;
                __builtin_memcpy(&va, ua, 32);
#pragma unroll
                for (int t = 0; t < kTiles; ++t) {
                    const uint4 q = w[b][t][g >> 1];
                    uint32_t ub[8];
                    codes8(g & 1 ? q.z : q.x, ub);
                    codes8(g & 1 ? q.w : q.y, ub + 4);
                    basalt::gpu::wmma_v16bf16 vb;
                    __builtin_memcpy(&vb, ub, 32);
                    const basalt::gpu::wmma_v8f32 zero = {0, 0, 0, 0, 0, 0, 0, 0};
                    const basalt::gpu::wmma_v8f32 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, zero);
                    const float sc = half_of(s2[t][g >> 1], g & 1);
#pragma unroll
                    for (int m = 0; m < 8; ++m) acc[t][m] = fmaf(d[m], sc, acc[t][m]);
                    asm volatile("" : "+v"(acc[t]));
                }
            }
        }
        wo += 128, so += 2048, xo += 512;
    }
#pragma unroll
    for (int t = 0; t < kTiles; ++t)
#pragma unroll
        for (int m = 0; m < 8; ++m) sums[part][wave][lane][t * 8 + m] = acc[t][m];
    __syncthreads();
    auto total = [&](int p, int l, int r) {
        float v = sums[p][0][l][r];
#pragma unroll
        for (int i = 1; i < SL; ++i) v += sums[p][i][l][r];
        return v * 256.0f;   // scales2
    };
    // the output rows: kOut parts of 32 lanes with 16 sums each
    const float sg = a.scale[mi] ? *a.scale[mi] : 1.0f, su = GLU && a.scale[1] ? *a.scale[1] : 1.0f;
#pragma unroll
    for (int f = threadIdx.x; f < kOut * kTiles * 256; f += kWaves * 32) {
        const int pt = f / (256 * kTiles), l = f / (8 * kTiles) % 32, r = f % (8 * kTiles), col = 2 * (r & 7) + (l >> 4);
        const int64_t row = rowb + pt * kPartRows + (r >> 3) * 16 + (l & 15);
        if (col >= a.T || row >= a.rows[mi]) continue;
        const float gv = __fmul_rn(total(pt, l, r), sg);
        if constexpr (GLU) {
            const float uv = total(pt + kOut, l, r) * su, hv = gv / (1.0f + expf(-gv)) * uv;
            if (a.y[0]) a.y[0][col * a.ld_y[0] + row] = hv;
            if (a.act_out) a.act_out[col * a.rows[0] + row] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
        } else {
            const int64_t at = col * a.ld_y[mi] + row;
            if (a.epi == (int) Epilogue::AddBf16) {
                uint16_t* d = a.y16[mi] + at;
                *d = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d)), gv)));
            } else if (a.epi == (int) Epilogue::Add) a.y[mi][at] = __fadd_rn(a.y[mi][at], gv);
            else a.y[mi][at] = gv;
        }
    }
#endif
}

// ---- strips and FP16 activations (Call::striped)
//
// The matrix lies in strips of 16 rows (window_gemm.hpp), so a tile's codes and scales are one run of memory: a block reads
// one stream a tile.  Its waves take the 64-value blocks of K in turn (wave s: blocks s, s + SL, ...).  An E2M1 code put at bits
// 15 and 11..9 of an FP16 number is its value times 2^-14 (0.5 as a subnormal), exactly: no table.  FP16 activations of value *
// f with a power of two f keep three bits more than bf16.  The sums' order depends on the shapes alone, as above.
// CT column tiles: 16 CT rows of activations against one reading and one decoding of the weights, each with the sums and the
// order of a 16-column launch, so a row has the same bits at either width.
struct StripArgs {
    const uint8_t* w[kMaxMatrices];
    int64_t rows[kMaxMatrices];
    const float* scale[kMaxMatrices];
    float* y[kMaxMatrices];
    uint16_t* y16[kMaxMatrices];
    int64_t ld_y[kMaxMatrices];
    int tile0[kMaxMatrices + 1];
    int n;
    int64_t K;
    int T, epi;
    const uint16_t* act;
    uint16_t* act_out;
    float act_inv, out_f;
    const float* row_inv;
};
constexpr int kStripBlock = 576;   // bytes of 16 rows x 64 values

#if defined(BASALT_HIP_GFX11)
using v16h = _Float16 __attribute__((ext_vector_type(16)));
// eight E2M1 codes (nibble j = value j) as FP16 pairs of 2^-14 their value, in their order
__device__ __forceinline__ void codes8_f16(uint32_t w, uint32_t* o) {
    const uint32_t he = ((w << 1) & 0x0E0E0E0Eu) | ((w << 4) & 0x80808080u), ho = ((w >> 3) & 0x0E0E0E0Eu) | (w & 0x80808080u);
    o[0] = __builtin_amdgcn_perm(ho, he, 0x040C000Cu);
    o[1] = __builtin_amdgcn_perm(ho, he, 0x050C010Cu);
    o[2] = __builtin_amdgcn_perm(ho, he, 0x060C020Cu);
    o[3] = __builtin_amdgcn_perm(ho, he, 0x070C030Cu);
}
#endif

template <bool GLU, int SL, int TI, int CT>
__global__ void __launch_bounds__((GLU ? 2 : 1) * SL * 32) wgemm_g11_strip_kernel(const StripArgs a) {
#if defined(BASALT_HIP_GFX11)
    constexpr int M = GLU ? 2 : 1;
    __shared__ float sums[M][SL][32][TI * CT * 8];
    const int w8 = threadIdx.x >> 5, wave = w8 % SL, part = w8 / SL, lane = threadIdx.x & 31, l16 = lane & 15;
    int mi = 0;
    if constexpr (!GLU)
        while (mi + 1 < a.n && (int) blockIdx.x >= a.tile0[mi + 1]) ++mi;
    const int64_t rowb = (int64_t) ((int) blockIdx.x - (GLU ? 0 : a.tile0[mi])) * 16 * TI;
    const int mw = GLU ? part : mi, nk = (int) (a.K / 64);
    GLOBAL_PTR(char) wb[TI];
#pragma unroll
    for (int t = 0; t < TI; ++t) wb[t] = (GLOBAL_PTR(char)) (a.w[mw] + (rowb / 16 + t) * (int64_t) nk * kStripBlock);
    const auto xb = (GLOBAL_PTR(char)) a.act;
    uint32_t wo = (uint32_t) kStripBlock * wave + 16u * l16, xo[CT];
#pragma unroll
    for (int c = 0; c < CT; ++c) xo[c] = (uint32_t) min(16 * c + l16, a.T - 1) * (uint32_t) (2 * a.K) + 128u * wave;
    basalt::gpu::wmma_v8f32 acc[TI * CT];
#pragma unroll
    for (int t = 0; t < TI * CT; ++t) acc[t] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k = wave; k < nk; k += SL) {
        uint4 q[TI][2], x[CT][8];
        uint32_t s[TI];
#pragma unroll
        for (int t = 0; t < TI; ++t) {
            q[t][0] = *(GLOBAL_PTR(uint4)) (wb[t] + wo);
            q[t][1] = *(GLOBAL_PTR(uint4)) (wb[t] + wo + 256u);
            s[t] = *(GLOBAL_PTR(uint32_t)) (wb[t] + (wo - 12u * l16) + 512u);
        }
#pragma unroll
        for (int c = 0; c < CT; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) x[c][i] = *(GLOBAL_PTR(uint4)) (xb + (xo[c] + 16u * i));
        asm volatile("" ::: "memory");
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            v16h va[CT];
#pragma unroll
            for (int c = 0; c < CT; ++c) __builtin_memcpy(&va[c], x[c] + 2 * g, 32);
#pragma unroll
            for (int t = 0; t < TI; ++t) {
                const uint4 c = q[t][g >> 1];
                uint32_t ub[8];
                codes8_f16(g & 1 ? c.z : c.x, ub);
                codes8_f16(g & 1 ? c.w : c.y, ub + 4);
                v16h vb;
                __builtin_memcpy(&vb, ub, 32);
                if constexpr (CT > 1) asm volatile("" : "+v"(vb));
                const basalt::gpu::wmma_v8f32 zero = {0, 0, 0, 0, 0, 0, 0, 0};
                const float sc = half_of(scales2(s[t], g >> 1), g & 1);
#pragma unroll
                for (int u = 0; u < CT; ++u) {
                    const int at = t * CT + u;
                    const basalt::gpu::wmma_v8f32 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va[u], vb, zero);
#pragma unroll
                    for (int m = 0; m < 8; ++m) acc[at][m] = fmaf(d[m], sc, acc[at][m]);
                    asm volatile("" : "+v"(acc[at]));
                }
            }
        }
        wo += (uint32_t) kStripBlock * SL;
#pragma unroll
        for (int c = 0; c < CT; ++c) xo[c] += 128u * SL;
    }
#pragma unroll
    for (int t = 0; t < TI * CT; ++t)
#pragma unroll
        for (int m = 0; m < 8; ++m) sums[part][wave][lane][t * 8 + m] = acc[t][m];
    __syncthreads();
    auto total = [&](int p, int l, int r) {
        float v = sums[p][0][l][r];
#pragma unroll
        for (int i = 1; i < SL; ++i) v += sums[p][i][l][r];
        return v;
    };
    // 2^14 of the codes, 2^8 of the scales, the activations' factor: powers of two, exact
    const float back = 16384.0f * 256.0f * a.act_inv;
    const float sg = (a.scale[mi] ? *a.scale[mi] : 1.0f) * back, su = (GLU && a.scale[1] ? *a.scale[1] : 1.0f) * back;
#pragma unroll 1
    for (int f = threadIdx.x; f < TI * CT * 256; f += M * SL * 32) {
        const int l = f / (8 * TI * CT), r = f % (8 * TI * CT), col = (r >> 3) % CT * 16 + 2 * (r & 7) + (l >> 4);
        const int64_t row = rowb + (r >> 3) / CT * 16 + (l & 15);
        if (col >= a.T || row >= a.rows[mi]) continue;
        const float ri = a.row_inv ? a.row_inv[col] : 1.0f, gv = __fmul_rn(total(0, l, r), sg * ri);
        if constexpr (GLU) {
            const float uv = total(1, l, r) * (su * ri), hv = gv / (1.0f + expf(-gv)) * uv;
            if (a.y[0]) a.y[0][col * a.ld_y[0] + row] = hv;
            if (a.act_out) {
                uint16_t* o = a.act_out + (col * a.rows[0] + row);
                if (a.out_f > 0.0f) *reinterpret_cast<__half*>(o) = __float2half_rn(fminf(fmaxf(hv * a.out_f, -65504.0f), 65504.0f));
                else *o = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
            }
        } else {
            const int64_t at = col * a.ld_y[mi] + row;
            if (a.epi == (int) Epilogue::AddBf16) {
                uint16_t* d = a.y16[mi] + at;
                *d = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d)), gv)));
            } else if (a.epi == (int) Epilogue::Add) a.y[mi][at] = __fadd_rn(a.y[mi][at], gv);
            else a.y[mi][at] = gv;
        }
    }
#endif
}

// planes to strips: a block a strip, 256 threads = 16 rows x the 16 words of two 64-value blocks
__global__ void __launch_bounds__(256) to_strips_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sp, int64_t K, uint8_t* __restrict__ out) {
    const int nk = (int) (K / 64), l = threadIdx.x & 15, j = threadIdx.x >> 4, wd = j & 7;
    const int64_t r = (int64_t) blockIdx.x * 16 + l;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(w + r * (K / 2));
    const uint8_t* s = sp + (r >> 7) * nk * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4;
    uint8_t* dst = out + (int64_t) blockIdx.x * nk * kStripBlock;
    for (int k = j >> 3; k < nk; k += 2) {
        uint8_t* b = dst + (int64_t) kStripBlock * k;
        *reinterpret_cast<uint32_t*>(b + 256 * (wd >> 2) + 16 * l + 4 * (wd & 3)) = src[8 * k + wd];
        if (wd == 0) *reinterpret_cast<uint32_t*>(b + 512 + 4 * l) = *reinterpret_cast<const uint32_t*>(s + 512 * (int64_t) k);
    }
}

// strips to bf16 rows [rows][K] of code * scale (exact): the same blocks and threads, a word's eight values each
__global__ void __launch_bounds__(256) strips_to_bf16_kernel(const uint8_t* __restrict__ w, int64_t K, uint16_t* __restrict__ out) {
    constexpr float v[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const int nk = (int) (K / 64), l = threadIdx.x & 15, j = threadIdx.x >> 4, wd = j & 7;
    const uint8_t* src = w + (int64_t) blockIdx.x * nk * kStripBlock;
    uint16_t* dst = out + ((int64_t) blockIdx.x * 16 + l) * K;
    for (int k = j >> 3; k < nk; k += 2) {
        const uint8_t* b = src + (int64_t) kStripBlock * k;
        const uint32_t c = *reinterpret_cast<const uint32_t*>(b + 256 * (wd >> 2) + 16 * l + 4 * (wd & 3));
        const int q = b[512 + 4 * l + (wd >> 1)] & 127;   // UE4M3
        const float sc = q < 8 ? (float) q * 0.001953125f : __uint_as_float((uint32_t) ((q >> 3) - 7 + 127) << 23 | (uint32_t) (q & 7) << 20);
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t two = c >> (8 * i);
            const float lo = (two & 8u ? -v[two & 7u] : v[two & 7u]) * sc, hi = (two & 128u ? -v[two >> 4 & 7u] : v[two >> 4 & 7u]) * sc;
            o[i] = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
        }
        *reinterpret_cast<uint4*>(dst + 64 * (int64_t) k + 8 * wd) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

}  // namespace

bool nvfp4_g11_strips(const Call& c, const void* act, int T, void* stream) {
    if (!basalt::gpu::has_gfx11_wmma()) return false;
    if (T <= 0) return true;
    const bool glu = c.epi == Epilogue::SwiGLU;
    if (c.fmt != Format::Nvfp4 || c.K < 64 || c.K % 64 != 0 || c.n < 1 || c.n > kMaxMatrices || (glu && (c.n != 2 || c.m[1].rows != c.m[0].rows)) ||
        (c.act_out && !glu))
        return false;
    static const char* c32 = std::getenv("BASALT_KRATER_COPY32");
    const bool wide = !(c32 && c32[0] == '0');   // more than 16 rows: 32 a launch
    const int out = glu ? 32 : 16;   // rows a block
    for (int i = 0; i < c.n; ++i)
        if (c.m[i].rows % 128 != 0 || ((uintptr_t) c.m[i].w & 15) != 0 || c.m[i].scales || c.m[i].row_scales) return false;
    for (int t0 = 0, cols; t0 < T; t0 += cols) {
        cols = wide && T - t0 > kCols ? 2 * kCols : kCols;
        StripArgs a{};
        for (int i = 0; i < c.n; ++i) {
            a.w[i] = c.m[i].w;
            a.rows[i] = c.m[i].rows;
            a.scale[i] = c.m[i].scale;
            a.y[i] = c.m[i].y ? c.m[i].y + (int64_t) t0 * c.m[i].ld_y : nullptr;
            a.y16[i] = c.m[i].y16 ? c.m[i].y16 + (int64_t) t0 * c.m[i].ld_y : nullptr;
            a.ld_y[i] = c.m[i].ld_y;
            a.tile0[i + 1] = a.tile0[i] + (int) (c.m[i].rows / out);
        }
        a.n = c.n;
        a.K = c.K;
        a.T = std::min(cols, T - t0);
        a.epi = (int) c.epi;
        a.act = (const uint16_t*) act + (int64_t) t0 * c.K;
        a.act_out = c.act_out ? (uint16_t*) c.act_out + (int64_t) t0 * c.m[0].rows : nullptr;
        a.act_inv = c.act_inv;
        a.out_f = c.out_f;
        a.row_inv = c.row_inv ? c.row_inv + t0 : nullptr;
        if (glu) launch_pdl(cols > kCols ? wgemm_g11_strip_kernel<true, 4, 2, 2> : wgemm_g11_strip_kernel<true, 4, 2, 1>, dim3((unsigned) a.tile0[1]), dim3(256), 0,
                            (cudaStream_t) stream, a);
        else launch_pdl(cols > kCols ? wgemm_g11_strip_kernel<false, 8, 1, 2> : wgemm_g11_strip_kernel<false, 8, 1, 1>, dim3((unsigned) a.tile0[c.n]), dim3(256), 0, (cudaStream_t) stream, a);
    }
    return true;
}

bool nvfp4_g11(const Call& c, const void* act, int T, void* stream) {
    const bool glu = c.epi == Epilogue::SwiGLU;
    if (c.fmt != Format::Nvfp4 || c.K % 64 != 0 || c.K < 2048 || !basalt::gpu::has_gfx11_wmma()) return false;
    // slices, tiles a wave, waves a block: few long jobs for large matrices, short ones where the last blocks would run on an
    // empty card (Glimmer's down: 208 blocks on 192 places took two rounds)
    int64_t rows = 0;
    for (int i = 0; i < c.n; ++i) rows += c.m[i].rows;
    const int sl = glu ? 4 : rows >= 24576 ? 2 : rows >= 8192 ? 4 : 8, ti = glu || sl == 2 ? 2 : 1, wv = sl == 4 && !glu ? 4 : 8;
    const int out = wv / sl / (glu ? 2 : 1) * 16 * ti;   // output rows a block
    for (int t0 = 0; t0 < T; t0 += kCols) {
        G11Args a{};
        for (int i = 0; i < c.n; ++i) {
            a.w[i] = c.m[i].w;
            a.sp[i] = c.m[i].scales ? c.m[i].scales : c.m[i].w + c.m[i].rows * (c.K / 2);
            a.rows[i] = c.m[i].rows;
            a.scale[i] = c.m[i].scale;
            a.y[i] = c.m[i].y ? c.m[i].y + (int64_t) t0 * c.m[i].ld_y : nullptr;
            a.y16[i] = c.m[i].y16 ? c.m[i].y16 + (int64_t) t0 * c.m[i].ld_y : nullptr;
            a.ld_y[i] = c.m[i].ld_y;
            a.tile0[i + 1] = a.tile0[i] + (int) ((c.m[i].rows + out - 1) / out);
        }
        a.n = c.n;
        a.K = c.K;
        a.T = std::min(kCols, T - t0);
        a.epi = (int) c.epi;
        a.act = (const uint16_t*) act + (int64_t) t0 * c.K;
        a.act_out = c.act_out ? (uint16_t*) c.act_out + (int64_t) t0 * c.m[0].rows : nullptr;
        const unsigned grid = glu ? (unsigned) a.tile0[1] : (unsigned) a.tile0[c.n];
        const auto go = [&](auto g, auto s, auto t, auto w) {
            constexpr int W = decltype(w)::value;
            launch_pdl(wgemm_g11_kernel<decltype(g)::value, decltype(s)::value, decltype(t)::value, W>, dim3(grid), dim3(W * 32), 0,
                       (cudaStream_t) stream, a);
        };
        const std::integral_constant<int, 1> c1; const std::integral_constant<int, 2> c2; const std::integral_constant<int, 4> c4; const std::integral_constant<int, 8> c8;
        if (glu) go(std::true_type{}, c4, c2, c8);
        else if (sl == 2) go(std::false_type{}, c2, c2, c8);
        else if (sl == 4) go(std::false_type{}, c4, c1, c4);
        else go(std::false_type{}, c8, c1, c8);
    }
    return true;
}
#else
bool nvfp4_g11(const Call&, const void*, int, void*) { return false; }
bool nvfp4_g11_strips(const Call&, const void*, int, void*) { return false; }
#endif

}  // namespace basalt::kernels::wgemm::detail

namespace basalt::kernels::wgemm {

void to_strips(const void* codes, const void* scales, int64_t rows, int64_t K, void* strips, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    detail::to_strips_kernel<<<(unsigned) (rows / 16), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(codes), static_cast<const uint8_t*>(scales), K,
                                                                                         static_cast<uint8_t*>(strips));
#endif
}

void strips_to_bf16(const void* strips, int64_t rows, int64_t K, uint16_t* out, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    detail::strips_to_bf16_kernel<<<(unsigned) (rows / 16), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(strips), K, out);
#endif
}

}  // namespace basalt::kernels::wgemm
