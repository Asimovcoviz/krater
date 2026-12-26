#pragma once
// include/basalt/kernels/bf16_mx.hpp - Krater: a BF16 matrix product on gfx11's matrix units (43 to 65 TFLOPS on an RX 7900 XTX
// where rocBLAS gives 3 to 11 at these shapes).
#include <cstdint>

namespace basalt::kernels {

/// Whether this device has the kernel (and BASALT_KRATER_ROCBLAS does not ask for the library's product).
bool bf16_mx_here();
/// y [rows][ld_y] = (x + x_lo) [rows][K] . w [n_out][K]^T, summed in FP32; `add`: added to y instead. `x_lo`: what BF16 left of x's rows (or null).
/// Dense rows of K in x, x_lo and w. False when this device or shape has no such kernel (K a multiple of 16): nothing launched.
bool bf16_mx_product(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, const uint16_t* x_lo, int64_t rows, float* y,
                     int64_t ld_y, void* stream, bool add = false);

/// Full attention of `n` rows over themselves, every head at once, without a score in memory: q, k, v and out BF16
/// [n][heads * hd]; out = softmax(scale * q . k^T) . v by head. `scratch`: bf16_mx_attention_scratch bytes; out may be q, k or v.
/// False when this device or head size (64 or 128) has no such kernel: nothing launched.
size_t bf16_mx_attention_scratch(int64_t n, int64_t heads, int64_t hd);
bool bf16_mx_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, int n, int heads, int hd, float scale, uint16_t* out,
                       void* scratch, void* stream);

}  // namespace basalt::kernels
