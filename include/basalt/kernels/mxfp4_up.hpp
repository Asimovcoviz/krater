#pragma once
// include/basalt/kernels/mxfp4_up.hpp - Krater: the first product of grouped gateless MXFP4 experts with its activation, for gfx11.
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Whether mxfp4_up_relu2 takes this shape on this device: MXFP4 rows of at most 1,024 columns, a whole number of 32 rows.
bool mxfp4_up_relu2_fits(int64_t rows, int64_t cols);

/// The groups' experts (blobs grp_ptr[g] + up_off: `rows` MXFP4 rows of `cols` values, 17 bytes a block) times their entries'
/// q8_1 inputs (`xq`, a token's cols / 32 blocks at ent_tok[e]); relu(cap tanh(y / cap))^2 of the sums as q8_1 blocks,
/// hq[e * rows / 32 ...]. One launch: no float rows between the product and the one after it.
void mxfp4_up_relu2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                    const void* xq, size_t up_off, int64_t rows, int64_t cols, float cap, int64_t cap_groups, void* hq, void* stream);

}  // namespace basalt::kernels
