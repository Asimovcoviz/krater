#pragma once
// include/basalt/kernels/bf16_jobs.hpp - Krater: up to three BF16 matrices times a few FP32 rows in one launch, for gfx11.
#include <cstdint>

namespace basalt::kernels {

/// y[r * ld .. + n] = x[r] . w^T: x [rows][K] FP32, w [n][K] BF16.
struct Bf16Job {
    const float* x = nullptr;
    const uint16_t* w = nullptr;
    float* y = nullptr;
    int64_t n = 0, ld = 0;
};
constexpr int kBf16Jobs = 3;

/// The jobs (independent ones, all inputs ready) in one launch: K 2,048 or 3,072, every n a multiple of 4, at most 16 rows. A row's
/// bits depend neither on the rows beside it nor on the other jobs. False (nothing launched) where the shapes or the device do
/// not take it. For a decode window's rows; a prompt's go to bf16_mx_product.
bool bf16_jobs_product(const Bf16Job* jobs, int n_jobs, int64_t K, int rows, void* stream);

}  // namespace basalt::kernels
