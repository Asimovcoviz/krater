// src/kernels/cuda/elementwise.cu - the glue kernels.  See the header for why each exists.
#include "basalt/core/code_unit.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/doorbell.cuh"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include "basalt/gpu/runtime.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;

__global__ void embedding_gather_kernel(const uint8_t* __restrict__ codes,
                                       const float* __restrict__ scales,
                                       const float* __restrict__ offsets, int64_t n,
                                       int code_bits, int code_bias, int group_elems,
                                       float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (codes[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), scales[group]);
    out[i] = __fadd_rn(product, offsets ? offsets[group] : 0.0f);
}

/// `ggml_compute_softplus_f32`: `log1p(exp(x))`, with the large-x branch that avoids overflow.
///
/// The branch is not cosmetic. `exp(89)` overflows f32 and `exp(20)` is already 4.85e8 where `log1p` loses
/// relative precision; above 20 the function is `x` to within f32 anyway.
__device__ __forceinline__ float softplus_dev(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__global__ void gdn_gate_kernel(const float* __restrict__ alpha, const float* __restrict__ dt,
                                const float* __restrict__ ssm_a, float* __restrict__ gate, int64_t n, int64_t h_v) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t h = i % h_v;
    gate[i] = softplus_dev(alpha[i] + dt[h]) * ssm_a[h];
}

__global__ void scale_kernel(float* __restrict__ x, int64_t n, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// `dst[i] += src[i]`.  See the header: this is what lets R4's GPU half and CPU half run at the same
// time and still add up to one `parts` buffer.
__global__ void add_kernel(float* __restrict__ dst, const float* __restrict__ src, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f16_from_f32(x[i]);
}

__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16_from_f32(x[i]);
}

__global__ void silu_kernel(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // DOUBLE then cast, matching the Python reference's numpy: its arrays are f32 but `np.exp` on an f32 array is
    // computed to f32 precision by a different algorithm than `expf`, and the reference is the oracle.  The
    // difference is in the last bits and this is one line.
    const double v = (double) x[i];
    x[i] = (float) (v / (1.0 + exp(-v)));
}

/// A bounded launch: a zero-length grid is illegal, and `n == 0` is a real call (an empty selection).
inline unsigned grid_for(int64_t n) { return (unsigned) ((n + THREADS - 1) / THREADS); }

/// One WARP per row, reduced through shuffles.  The rows here are short and few - (24, 256), (2, 256),
/// (4, 128) - so a block-per-row tree would spend its time in `__syncthreads` for 8 warps of 32, and the whole
/// call is 30 rows.  A warp reduction with NO shared memory and NO barrier is the shape that fits.
__global__ void rms_norm_weighted_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t rows,
                                         int64_t cols, float eps) {

    const int lane = threadIdx.x & 31;
    const int64_t row = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    // **THE ROW GUARD IS NOT DECORATION, AND ITS ABSENCE WAS THE QSA BUG.**  The launcher rounds the grid up to
    // whole 4-warp blocks, so a call with `rows` = 2 - the QSA k-norm, the only non-multiple-of-4 row count in
    // the engine - runs EIGHT warps: rows 0 and 1 are the data, and rows 2 and 3 write 2*cols floats PAST the
    // end of `b.kcur`, which in the arena is exactly where `b.vcur` begins.  `b.vcur` was therefore silently
    // replaced by two rows of `rms_norm(...) * attn_k_norm`, which the attention then attended to.
    // `rope_neox_kernel` has the same guard.
    if (row >= rows) return;
    float* r = x + row * cols;
    float acc = 0.0f;
    for (int64_t c = lane; c < cols; c += 32) acc += r[c] * r[c];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    // The MEAN, not the sum: the Python reference divides by `np.mean(np.square(x))`.  Broadcasting the
    // reciprocal from lane 0 keeps all 32 lanes on the same value - computing `rsqrt` per lane would be the
    // same number but a needless 32-way divergence in the last bit.
    float inv = 0.0f;
    if (lane == 0) inv = rsqrtf(acc / (float) cols + eps);
    inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
    for (int64_t c = lane; c < cols; c += 32) r[c] = (w ? r[c] * w[c] : r[c]) * inv;
}

void sync_if_needed(void* stream, const char* what) {
    if (stream != nullptr) return;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

bool check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s launch: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace

void embedding_gather(const uint8_t* codes, const float* scales, const float* offsets,
                      int64_t n, int code_bits, int code_bias, int group_elems,
                      float* out, void* stream) {
    if (n <= 0) return;
    embedding_gather_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(
        codes, scales, offsets, n, code_bits, code_bias, group_elems, out);
    check_launch("embedding_gather");
}

void gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t n_tokens,
              int64_t h_v, void* stream) {
    if (n_tokens <= 0 || h_v <= 0) return;
    const int64_t n = n_tokens * h_v;
    gdn_gate_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(alpha, dt, ssm_a, gate, n, h_v);
    check_launch("gdn_gate");
    sync_if_needed(stream, "gdn_gate");
}

void scale_inplace(float* x, int64_t n, float s, void* stream) {
    if (n <= 0) return;
    scale_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n, s);
    check_launch("scale_inplace");
    sync_if_needed(stream, "scale_inplace");
}

void add_inplace(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    add_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(dst, src, n);
    check_launch("add_inplace");
    sync_if_needed(stream, "add_inplace");
}

void f32_to_f16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, y, n);
    check_launch("f32_to_f16_bulk");
    sync_if_needed(stream, "f32_to_f16_bulk");
}

void f32_to_bf16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, y, n);
    check_launch("f32_to_bf16_bulk");
    sync_if_needed(stream, "f32_to_bf16_bulk");
}

void silu_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    silu_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n);
    check_launch("silu_inplace");
    sync_if_needed(stream, "silu_inplace");
}

__global__ void doorbell_wait_kernel(const volatile uint32_t* flag, const volatile uint32_t* seq) {
    const uint32_t want = *seq;
    while (doorbell_load_acquire((const uint32_t*) flag) != want) spin_pause();
    __threadfence_system();
}

void doorbell_wait(const uint32_t* d_flag, const uint32_t* d_seq, void* stream) {
    if (d_flag == nullptr || d_seq == nullptr) return;
    doorbell_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_flag, d_seq);
    check_launch("doorbell_wait");
}

__global__ void doorbell_abort_wait_kernel(const uint32_t* flag, const uint32_t* seq, const uint32_t* abort) {
    doorbell_spin(flag, *seq, abort, 1);
}

void doorbell_wait(const uint32_t* d_flag, const uint32_t* d_seq, const uint32_t* d_abort, void* stream) {
    if (d_flag == nullptr || d_seq == nullptr) return;
    doorbell_abort_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_flag, d_seq, d_abort);
    check_launch("doorbell_wait");
}

__global__ void wait_word_kernel(const volatile uint32_t* word, uint32_t value) {
    while (doorbell_load_acquire((const uint32_t*) word) != value) spin_pause();
    __threadfence_system();
}

__global__ void leave_word_kernel(volatile uint32_t* word, uint32_t value) { *word = value; }

void leave_word(uint32_t* word, uint32_t value, void* stream) {
    leave_word_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(word, value);
}

// Every wave throws its workgroup processor's instruction cache away (gfx10 and later) and stays a while, so that all get one.
__global__ void drop_code_cache_kernel(uint32_t turns, volatile uint32_t* word) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    __asm__ volatile("s_icache_inv\n\ts_nop 7\n\ts_nop 7");
#endif
    uint32_t v = threadIdx.x + 1;
    for (uint32_t i = 0; i < turns; ++i) v = v * 1664525u + 1013904223u;
    if (v == 0 && turns > 1u << 30) *word = v;
}

void drop_code_cache(uint32_t* word, void* stream) {
    drop_code_cache_kernel<<<6144, 64, 0, (cudaStream_t) stream>>>(4000, word);
}

// Steady arithmetic, to bring the card's clock and supply up before the first heavy work.
__global__ void warm_card_kernel(uint32_t turns, volatile uint32_t* word) {
    float a = 1.0f + (float) threadIdx.x * 1e-3f, b = a * 0.5f, c = a * 0.25f, d = a * 0.125f;
    for (uint32_t i = 0; i < turns; ++i) a = fmaf(a, 0.999f, b), b = fmaf(b, 0.998f, c), c = fmaf(c, 0.997f, d), d = fmaf(d, 0.996f, 1e-3f);
    if (a + b + c + d == -1.0f) *word = 1;
}

void warm_card(uint32_t* word, uint32_t groups, uint32_t turns, void* stream) {
    warm_card_kernel<<<groups, 256, 0, (cudaStream_t) stream>>>(turns, word);
}

__global__ void note_outside_kernel(const int32_t* __restrict__ v, int64_t n, int32_t below, volatile uint32_t* word) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (v[i] < -1 || v[i] >= below)) *word = (uint32_t) i + 1;
}

void note_outside(const int32_t* v, int64_t n, int32_t below, uint32_t* word, void* stream) {
    if (n > 0) note_outside_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(v, n, below, word);
}

__global__ void note_nan_kernel(const float* __restrict__ v, int64_t n, volatile uint32_t* word, uint32_t value) {
    bool bad = false;
    for (int64_t i = (int64_t) blockIdx.x * 65536 + threadIdx.x, end = min((int64_t) (blockIdx.x + 1) * 65536, n); i < end; i += 256)
        bad |= (__float_as_uint(v[i]) & 0x7f800000u) == 0x7f800000u;
    if (bad && *word == 0) *word = value;
}

void note_nan(const float* v, int64_t n, uint32_t* word, uint32_t value, void* stream) {
    if (n > 0) note_nan_kernel<<<(unsigned) ((n + 65535) / 65536), 256, 0, (cudaStream_t) stream>>>(v, n, word, value);
}

__global__ void touch_pages_kernel(uint32_t* __restrict__ p, uint32_t pages, uint32_t salt) {
    const uint32_t i = blockIdx.x * 64 + threadIdx.x;
    if (i < pages) p[(size_t) i * 1024] = (i + salt) * 2654435761u;
}

__global__ void check_pages_kernel(const uint32_t* __restrict__ p, uint32_t pages, uint32_t salt, uint32_t* wrong) {
    const uint32_t i = blockIdx.x * 64 + threadIdx.x;
    if (i < pages && p[(size_t) i * 1024] != (i + salt) * 2654435761u) atomicAdd(wrong, 1u);
}

void touch_pages(void* p, size_t bytes, uint32_t salt, uint32_t* wrong, void* stream) {
    const uint32_t pages = (uint32_t) (bytes / 4096);
    if (pages == 0) return;
    touch_pages_kernel<<<(pages + 63) / 64, 64, 0, (cudaStream_t) stream>>>((uint32_t*) p, pages, salt);
    check_pages_kernel<<<(pages + 63) / 64, 64, 0, (cudaStream_t) stream>>>((const uint32_t*) p, pages, salt, wrong);
}

__global__ void page_sums_kernel(const uint32_t* __restrict__ p, size_t words, uint64_t* __restrict__ out) {
    __shared__ uint32_t s[256][2];
    const size_t at = (size_t) blockIdx.x * 16384;
    uint32_t a = 0, b = 0;
    for (uint32_t i = threadIdx.x; i < 16384 && at + i < words; i += 256) {
        const uint32_t w = p[at + i];
        a += w, b += w * (2 * i + 1);
    }
    s[threadIdx.x][0] = a, s[threadIdx.x][1] = b;
    __syncthreads();
    if (threadIdx.x) return;
    a = b = 0;
    for (int i = 0; i < 256; ++i) a += s[i][0], b += s[i][1];
    out[blockIdx.x] = (uint64_t) b << 32 | a;
}

void page_sums(const void* p, size_t bytes, uint64_t* out, void* stream) {
    if (bytes >= 4) page_sums_kernel<<<(unsigned) ((bytes + 65535) / 65536), 256, 0, (cudaStream_t) stream>>>((const uint32_t*) p, bytes / 4, out);
}

void wait_word(const uint32_t* word, uint32_t value, void* stream) {
    wait_word_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(word, value);
    check_launch("wait_word");
}

__global__ void wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t value) {
    while (doorbell_load_acquire((const uint32_t*) flag) < value) spin_pause();
    __threadfence_system();
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    wait_flag_ge_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value);
    check_launch("wait_flag_ge");
}

__global__ void signal_flag_kernel(volatile uint32_t* flag, uint32_t value) {
    __threadfence_system();
    *flag = value;
    __threadfence_system();
}

void signal_flag(uint32_t* flag, uint32_t value, void* stream) {
    signal_flag_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value);
    check_launch("signal_flag");
}

__global__ void copy_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = const_cast<const float4*>(src)[i];
        dst[i] = v;
    }
}

// the CPU rows of a verify window, skipping the rows the GPU plan computes itself (the
// pool writes +0.0 into those, so this writes +0.0 too): block = row, the plan's hit rows `dst[0, *count)`.
__global__ void copy_rows_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t row4,
                                             const int32_t* __restrict__ hit_rows, const int32_t* __restrict__ count) {
    const int row = blockIdx.x;
    __shared__ int hit;
    if (threadIdx.x == 0) {
        int h = 0;
        const int c = *count;
        for (int i = 0; i < c; ++i) h |= hit_rows[i] == row;
        hit = h;
    }
    __syncthreads();
    float4* d = dst + (int64_t) row * row4;
    if (hit) {
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        const volatile float4* sr = src + (int64_t) row * row4;
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = const_cast<const float4*>(sr)[i];
    }
}
namespace {
__global__ void scatter_rows_kernel(const float4* __restrict__ src, float4* dst, const int32_t* __restrict__ rows,
                                    int64_t w4, const int32_t* __restrict__ count) {
    const int64_t r = blockIdx.x;
    if (count && r >= *count) return;
    const float4* s = src + r * w4;
    float4* d = dst + (int64_t) rows[r] * w4;
    for (int64_t i = threadIdx.x; i < w4; i += blockDim.x) d[i] = s[i];
}
template <class E>
__global__ void gather_rows_kernel(const E* __restrict__ src, long long row_e, const int32_t* __restrict__ ids, long long n,
                                   E* __restrict__ dst) {
    const long long total = n * row_e;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / row_e, o = i - r * row_e;
        dst[i] = src[(long long) ids[r] * row_e + o];
    }
}
}  // namespace
void scatter_rows_f32(const float* src, float* dst, const int32_t* rows, int64_t n, int64_t width, void* stream,
                      const int32_t* count) {
    if (n <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        basalt::log::error("basalt", "scatter_rows_f32: width must be a multiple of 4 and both pointers 16-byte aligned");
        std::exit(1);
    }
    scatter_rows_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>((const float4*) src, (float4*) dst, rows, width / 4,
                                                                         count);
}
void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    if (n <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (row_bytes % 16 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);
    else if (row_bytes % 4 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint32_t*) src, row_bytes / 4, ids, n, (uint32_t*) dst);
    else
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>(src, row_bytes, ids, n, dst);
}
void copy_rows_from_mapped(float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows,
                           const int32_t* count, void* stream) {
    if (rows <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        basalt::log::error("basalt", "copy_rows_from_mapped: width must be a multiple of 4 and both pointers 16-byte aligned");
        std::exit(1);
    }
    copy_rows_from_mapped_kernel<<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src,
                                                                                  width / 4, hit_rows, count);
}
void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        basalt::log::error("basalt", "copy_from_mapped: n must be a multiple of 4 and both pointers 16-byte aligned");
        std::exit(1);
    }
    const int64_t n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_from_mapped_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4);
    check_launch("copy_from_mapped");
}

__global__ void doorbell_publish_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                        const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                                        float* w_out, uint32_t* seq) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        ids_out[i] = ids[i];
        if (w_out != nullptr) w_out[i] = w[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
    }
}

__global__ void doorbell_publish_res_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                            const int32_t* __restrict__ d_res, int n_expert, int n, int k,
                                            float* x_out, int32_t* ids_out, uint32_t* seq) {
    int any_miss = 0;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const int32_t id = ids[i];
        ids_out[i] = id;
        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;
    }
    if (__syncthreads_or(any_miss)) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
        __threadfence_system();
    } else if ((int) threadIdx.x < k) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
    }
}

// The same publish, but the ring is STORED (the step's own number, known at
// capture) instead of read-modify-written over PCIe - one store, no read of host memory from the GPU.
__global__ void doorbell_publish_value_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                              const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                                              float* w_out, uint32_t* seq, uint32_t value) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    for (int i = threadIdx.x; i < k; i += blockDim.x) { ids_out[i] = ids[i]; w_out[i] = w[i]; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*) seq = value;
        __threadfence_system();
    }
}

void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream) {
    doorbell_publish_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(x, ids, weights, (int) n, (int) k, x_out, ids_out,
                                                                    weights_out, d_seq);
    check_launch("doorbell_publish");
}

void doorbell_publish_res(const float* x, const int32_t* ids, const int32_t* d_res, int n_expert, int64_t n, int64_t k,
                          float* x_out, int32_t* ids_out, uint32_t* d_seq, void* stream) {
    doorbell_publish_res_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(x, ids, d_res, n_expert, (int) n, (int) k,
                                                                        x_out, ids_out, d_seq);
    check_launch("doorbell_publish_res");
}

__global__ void copy_i32_from_mapped_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    copy_i32_from_mapped_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n);
    check_launch("copy_i32_from_mapped");
}

// a thread per value, so the reads over the link overlap instead of following each other
__global__ void copy_i32x3_from_mapped_kernel(int32_t* __restrict__ d0, const volatile int32_t* s0, int n0,
                                              int32_t* __restrict__ d1, const volatile int32_t* s1, int n1,
                                              int32_t* __restrict__ d2, const volatile int32_t* s2, int n2) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n0) d0[i] = s0[i];
    else if (i < n0 + n1) d1[i - n0] = s1[i - n0];
    else if (i < n0 + n1 + n2) d2[i - n0 - n1] = s2[i - n0 - n1];
}

void copy_i32x3_from_mapped(int32_t* d0, const int32_t* s0, int64_t n0, int32_t* d1, const int32_t* s1, int64_t n1,
                            int32_t* d2, const int32_t* s2, int64_t n2, void* stream) {
    const int64_t n = n0 + n1 + n2;
    if (n <= 0) return;
    copy_i32x3_from_mapped_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        d0, (const volatile int32_t*) s0, (int) n0, d1, (const volatile int32_t*) s1, (int) n1, d2,
        (const volatile int32_t*) s2, (int) n2);
    check_launch("copy_i32x3_from_mapped");
}

__global__ void copy_i32_segs_from_mapped_kernel(MappedSegs s) {
    int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    for (int k = 0; k < s.count; ++k) {
        if (i < s.n[k]) {
            s.dst[k][i] = ((const volatile int32_t*) s.src[k])[i];
            return;
        }
        i -= s.n[k];
    }
}

void copy_i32_segs_from_mapped(const MappedSegs& s, void* stream) {
    if (s.count < 1 || s.count > kMappedSegs) throw std::invalid_argument("copy_i32_segs_from_mapped: 1 to 6 segments");
    int64_t n = 0;
    for (int k = 0; k < s.count; ++k) n += s.n[k];
    if (n <= 0) return;
    copy_i32_segs_from_mapped_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(s);
    check_launch("copy_i32_segs_from_mapped");
}

void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    // 4 warps per block, so a row count that is not a multiple of 4 wastes at most 3 warps rather than
    // launching a block per row for a 2-row call.
    const unsigned warps_per_block = 4;
    const unsigned grid = (unsigned) ((rows + warps_per_block - 1) / warps_per_block);
    rms_norm_weighted_kernel<<<grid, warps_per_block * 32, 0, (cudaStream_t) stream>>>(x, w, rows, cols, eps);
    check_launch("rms_norm_weighted");
    sync_if_needed(stream, "rms_norm_weighted");
}

}  // namespace basalt::kernels

BASALT_CODE_UNIT(elementwise)
