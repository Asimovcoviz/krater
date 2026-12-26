// include/basalt/kernels/mxfp4_col.hpp - Krater: an expert's down matrix [rows][cols] in MXFP4 laid out by columns, for an
// activation that is mostly zeros (a squared ReLU leaves one value in six): a column whose activation is zero is never read.
// The same bytes as the row form (17 a block of 32 values), in stripes of 128 rows: a stripe holds, for every 32 columns, the
// 128 rows' UE8M0 scales, then the 32 columns of 64 bytes, byte j with row j in its low and row j + 64 in its high nibble.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

inline constexpr int kColStripe = 128;                    ///< rows a stripe
inline constexpr size_t kColCell = kColStripe * 17;       ///< bytes of a stripe's 32 columns

/// The row form at `src` to the column form at `dst` (rows a multiple of kColStripe; the two do not overlap).
void mxfp4_rows_to_cols(const uint8_t* src, int rows, int cols, uint8_t* dst);

/// Whether the card has the products for a down matrix [rows][cols] in the column form.
bool mxfp4_down_col_fits(int64_t rows, int64_t cols);

/// out[ent_dst[e]][r] = down_r . h[e] for the entries of the groups (native_expert_grouped's plan and its q8_1 activation
/// `hq`, no code of which is negative), the expert's down matrix at grp_ptr[g] + down_off in the column form.
void mxfp4_down_col(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                    const void* hq, size_t down_off, int64_t cap_groups, float* out, void* stream);

}  // namespace basalt::kernels
