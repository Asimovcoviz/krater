// src/kernels/cuda/mx_sample.cu - see include/basalt/kernels/mx_sample.hpp.
#include "basalt/core/code_unit.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/mx_sample.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kMxBlock = 132;     // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes
constexpr int kSeeds = 16;        // rows scored exactly for the lower bound of the best logit
constexpr float kErr = 3.0721f;   // a group's squared error over its stored scale's square (measured over a whole head)

// One 32-value group of an activation, as the scoring reads it through scalar loads: constant while that kernel runs.
struct alignas(16) XGroup {
    int q[8];
    float d, off;   // the scale, and 1.5 d times the codes' sum
    float var;      // kErr times the group's mean square
    float pad;
};

#if defined(__HIPCC__)
#define KRATER_CONST __attribute__((address_space(4)))
__device__ __forceinline__ int same_on_warp(int v) { return __builtin_amdgcn_readfirstlane(v); }
#else
#define KRATER_CONST
__device__ __forceinline__ int same_on_warp(int v) { return v; }
#endif

// px's packing with the scale's full correction <w, w> / <w, w_hat>: the scores of the rows near the best are unbiased.
template <int N_IN>
__global__ void mx_sample_pack_kernel(const uint8_t* __restrict__ head, int64_t n_rows, uint4* __restrict__ wq,
                                      uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32, kNw4 = px::nw4(N_IN);
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * NB) return;
    const int64_t row = i / NB;
    const int g = (int) (i % NB);
    const uint8_t* blk = head + (size_t) row * (N_IN / 128) * kMxBlock + (size_t) (g / 4) * kMxBlock;
    const float d = mxmma::ue8m0_f32(blk[g % 4]);
    const uint8_t* q = blk + 4 + 32 * (g % 4);
    float w[32], amax = 1e-9f;
    for (int l = 0; l < 32; l += 2) {
        const uint32_t h2 = mxmma::e4m3x2_half2((uint32_t) q[l] | ((uint32_t) q[l + 1] << 8));
        const __half2 v = *reinterpret_cast<const __half2*>(&h2);
        w[l] = d * __low2float(v), w[l + 1] = d * __high2float(v);
        amax = fmaxf(amax, fmaxf(fabsf(w[l]), fabsf(w[l + 1])));
    }
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 12; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.06f * (float) t);
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) px::level(w[l], s) - 1.5f) * s - w[l];
            e += r * r;
        }
        if (e < best_e) best_e = e, best_s = s;
    }
    float ww = 0.0f, wr = 0.0f;
    uint32_t words[2] = {0u, 0u};
    for (int l = 0; l < 32; ++l) {
        const int v = px::level(w[l], best_s);
        ww += w[l] * w[l], wr += w[l] * ((float) v - 1.5f) * best_s;
        words[l / 16] |= (uint32_t) v << (8 * (l % 4) + 2 * (l / 4 % 4));
    }
    const float s = wr > 0.0f ? best_s * ww / wr : best_s;
    const size_t at = ((size_t) (row >> 5) * kNw4 + g / 2) * 32 + (size_t) (row & 31);
    uint32_t* wd = reinterpret_cast<uint32_t*>(wq) + at * 4 + 2 * (g & 1);
    wd[0] = words[0], wd[1] = words[1];
    sc[at * 2 + (g & 1)] = __half_as_ushort(__float2half(s));
}

template <int N_IN>
__global__ void mx_sample_x_kernel(const px::X81* __restrict__ x, XGroup* __restrict__ out) {
    const int g = threadIdx.x;
    if (g >= N_IN / 32) return;
    const px::X81& b = x[(size_t) blockIdx.x * (N_IN / 32) + g];
    XGroup o;
    int sum = 0, sq = 0;
    for (int i = 0; i < 8; ++i) {
        o.q[i] = reinterpret_cast<const int*>(b.qs)[i];
        sum = DP4A(0x01010101, o.q[i], sum);
        sq = DP4A(o.q[i], o.q[i], sq);
    }
    o.d = __low2float(b.ds);
    o.off = 1.5f * o.d * (float) sum;
    o.var = kErr * o.d * o.d * (float) sq / 32.0f;
    o.pad = 0.0f;
    out[(size_t) blockIdx.x * (N_IN / 32) + g] = o;
}

// 32 rows by CT activations: four warps split the row length, lane = row.  Writes each row's upper bound, and the tile's best
// approximate score with its row.
template <int N_IN, int CT>
__global__ void __launch_bounds__(128) mx_sample_score_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                              const XGroup* __restrict__ xg, int64_t n_rows, float sigmas,
                                                              float* __restrict__ bound, float2* __restrict__ best) {
    constexpr int kNw4 = px::nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    __shared__ float red[CT][2][4][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = same_on_warp(tid >> 5), tile = blockIdx.x, y0 = blockIdx.y * CT;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) w[j] = wq[base + (size_t) j * 32], s[j] = sc[base + (size_t) j * 32];
    const KRATER_CONST XGroup* x = (const KRATER_CONST XGroup*) xg + (size_t) y0 * NB + warp * NW * 2;
    float acc[CT], var[CT];
#pragma unroll
    for (int c = 0; c < CT; ++c) acc[c] = var[c] = 0.0f;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int P[CT];
#pragma unroll
            for (int c = 0; c < CT; ++c) P[c] = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int v = (int) ((ww[2 * h + i / 4] >> (2 * (i % 4))) & 0x03030303u);
#pragma unroll
                for (int c = 0; c < CT; ++c) P[c] = DP4A(v, x[c * NB + 2 * j + h].q[i], P[c]);
            }
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? s[j] >> 16 : s[j] & 0xffffu)));
#pragma unroll
            for (int c = 0; c < CT; ++c) {
                const float d = x[c * NB + 2 * j + h].d, off = x[c * NB + 2 * j + h].off, vr = x[c * NB + 2 * j + h].var;
                acc[c] = __fmaf_rn(sg, __fmaf_rn(d, (float) P[c], -off), acc[c]);
                var[c] = __fmaf_rn(sg * sg, vr, var[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < CT; ++c) red[c][0][warp][lane] = acc[c], red[c][1][warp][lane] = var[c];
    __syncthreads();
    if (warp >= CT) return;
    const int64_t row = (int64_t) tile * 32 + lane;
    const float a = red[warp][0][0][lane] + red[warp][0][1][lane] + red[warp][0][2][lane] + red[warp][0][3][lane];
    const float v = red[warp][1][0][lane] + red[warp][1][1][lane] + red[warp][1][2][lane] + red[warp][1][3][lane];
    bound[(size_t) (y0 + warp) * n_rows + row] = a + sigmas * sqrtf(v);
    float bv = a;
    int bi = lane;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (lane == 0) best[(size_t) (y0 + warp) * (n_rows / 32) + tile] = make_float2(bv, __int_as_float(tile * 32 + bi));
}

// Warp s: the best row of the tiles s, s + kSeeds, ..: the best approximate row is among the kSeeds.
__global__ void __launch_bounds__(kSeeds * 32) mx_sample_seed_kernel(const float2* __restrict__ best, int n_tiles,
                                                                     int* __restrict__ list, int* __restrict__ count,
                                                                     int* __restrict__ n_cand) {
    const int c = blockIdx.x, lane = threadIdx.x & 31, s = threadIdx.x >> 5;
    const float2* b = best + (size_t) c * n_tiles;
    float bv = -INFINITY;
    int bi = s * 32;
    for (int t = s + lane * kSeeds; t < n_tiles; t += 32 * kSeeds)
        if (b[t].x > bv) bv = b[t].x, bi = __float_as_int(b[t].y);
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (lane == 0) list[c * kSeeds + s] = bi;
    if (threadIdx.x == 0) count[c] = kSeeds, n_cand[c] = 0;
}

constexpr int kListRows = 4096;
// The rows whose bound reaches the threshold under the seeds' best exact logit, in any order; n_cand counts past the cap.
__global__ void __launch_bounds__(256) mx_sample_list_kernel(const float* __restrict__ bound, const float* __restrict__ seed_z,
                                                             int64_t n_rows, float margin, int* __restrict__ list,
                                                             int* __restrict__ n_cand) {
    const int c = blockIdx.y;
    float m = -INFINITY;
    for (int i = 0; i < kSeeds; ++i) m = fmaxf(m, seed_z[c * kSeeds + i]);
    const float thr = m + margin;
    const float* b = bound + (size_t) c * n_rows;
    const int64_t r0 = (int64_t) blockIdx.x * kListRows;
    for (int64_t r = r0 + threadIdx.x; r < r0 + kListRows && r < n_rows; r += 256)
        if (b[r] >= thr) {
            const int p = atomicAdd(&n_cand[c], 1);
            if (p < kSampleCap) list[(size_t) c * kSampleCap + p] = (int) r;
        }
}

struct Scratch {
    XGroup* xg;
    float2* best;
    int *seeds, *n_seed, *n_cand, *list;
    float *seed_z, *z;
};

size_t lay(void* base, int n_in, int64_t n_rows, int R, Scratch& s) {
    size_t at = 0;
    const auto take = [&](auto*& p, size_t n) {
        p = reinterpret_cast<std::remove_reference_t<decltype(p)>>((char*) base + at);
        at += (n * sizeof(*p) + 255) / 256 * 256;
    };
    take(s.xg, (size_t) R * (n_in / 32));
    take(s.best, (size_t) R * (n_rows / 32));
    take(s.seeds, (size_t) R * kSeeds);
    take(s.n_seed, (size_t) R);
    take(s.n_cand, (size_t) R);
    take(s.seed_z, (size_t) R * kSeeds);
    take(s.list, (size_t) R * kSampleCap);
    take(s.z, (size_t) R * kSampleCap);
    return at;
}

}  // namespace

bool mx_sample_supported(int n_in) noexcept { return n_in == 3072; }

bool mx_sample_serves(const SamplerParams& p, int n_vocab, bool history) noexcept {
    if (p.logit_bias || p.allow_mask || p.top_ids || p.row_offsets || (history && p.penalty_last_n > 0)) return false;
    if (p.greedy || p.temperature <= 0.0f) return true;
    return (p.top_k <= 0 || p.top_k >= n_vocab) && p.top_p >= 1.0f && p.min_p >= 0.001f && p.min_p <= 1.0f && p.think_temperature < 0.0f &&
           (p.tfs_z <= 0.0f || p.tfs_z >= 1.0f) && (p.typical_p <= 0.0f || p.typical_p >= 1.0f) && p.top_a <= 0.0f &&
           p.xtc_prob <= 0.0f && p.dyna_low == p.dyna_high && p.smooth_factor == 0.0f;
}

size_t mx_sample_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

size_t mx_sample_scratch_bytes(int n_in, int64_t n_rows, int ncols) {
    Scratch s;
    return lay(nullptr, n_in, n_rows, ncols, s);
}

void mx_sample_pack(const void* head, int n_in, int64_t n_rows, void* copy, void* stream) {
    const int64_t groups = n_rows * (n_in / 32);
    mx_sample_pack_kernel<3072><<<(unsigned) ((groups + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) head, n_rows, (uint4*) copy, px::scales(copy, n_rows, n_in));
}

bool mx_sample(const void* copy, const void* head, const void* x, int n_in, int64_t n_rows, int R, const SamplerParams& p,
               float* bounds, void* scratch, int* out, int* fell, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    Scratch k;
    lay(scratch, n_in, n_rows, R, k);
    const bool greedy = p.greedy || p.temperature <= 0.0f;
    const int tiles = (int) (n_rows / 32);
    mx_sample_x_kernel<3072><<<(unsigned) R, 96, 0, s>>>((const px::X81*) x, k.xg);
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(copy), n_rows, n_in);
    const auto go = [&](auto kernel, int c0, int n) {
        kernel<<<dim3((unsigned) tiles, 1), 128, 0, s>>>((const uint4*) copy, sc, k.xg + (size_t) c0 * (n_in / 32), n_rows,
                                                         kSampleSigmas, bounds + (size_t) c0 * n_rows, k.best + (size_t) c0 * tiles);
        (void) n;
    };
    for (int c = 0; c < R; c += 4) {
        const int n = R - c < 4 ? R - c : 4;
        if (n == 1) go(mx_sample_score_kernel<3072, 1>, c, n);
        else if (n == 2) go(mx_sample_score_kernel<3072, 2>, c, n);
        else if (n == 3) go(mx_sample_score_kernel<3072, 3>, c, n);
        else go(mx_sample_score_kernel<3072, 4>, c, n);
    }
    mx_sample_seed_kernel<<<(unsigned) R, kSeeds * 32, 0, s>>>(k.best, tiles, k.seeds, k.n_seed, k.n_cand);
    native_mxfp8_mmvq_rows(head, x, n_in, k.seeds, k.n_seed, kSeeds, R, k.seed_z, stream);
    mx_sample_list_kernel<<<dim3((unsigned) ((n_rows + kListRows - 1) / kListRows), (unsigned) R), 256, 0, s>>>(
        bounds, k.seed_z, n_rows, greedy ? 0.0f : logf(p.min_p), k.list, k.n_cand);
    native_mxfp8_mmvq_rows(head, x, n_in, k.list, k.n_cand, kSampleCap, R, k.z, stream);
    return sample_listed(k.list, k.z, k.n_cand, kSampleCap, R, (int) n_rows, p, out, fell, stream);
}

}  // namespace basalt::kernels

BASALT_CODE_UNIT(mx_sample)
