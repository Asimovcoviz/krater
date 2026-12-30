// include/basalt/kernels/window_gemm.hpp - the weight products of a decode window: up to 16 activation rows against an
// FP8 E4M3 matrix, an NVFP4 matrix in planes (nvfp4_planes.hpp) or a BF16 matrix, the matrix read once at memory speed.
//
// Activations: bf16 rows.  Weights: E4M3 codes, or E2M1 codes times their UE4M3 group scale, converted to bf16 in registers
// (both exact).  Products: mma m16n8k16 (bf16 in, fp32 accumulate) with the window's rows as the columns, 8 per mma.  A
// column's sums never meet another column's, and the order of a row's sums (fixed chunks of K in order within a K slice,
// the slices added in slice order; FP8 slices K across a block's warps, the others across blocks) depends only on the
// shapes of the call's matrices (and its row groups, see gemm): a row's bits do not depend on T up to kRows or on what the
// other rows hold, so a drafted or batched window gives the same rows as plain decoding.
//
// Products start as programmatic dependents inside a PdlScope (pdl.hpp): each stages its first weights before it waits
// for the kernel before it.
#pragma once
#include <cstddef>
#include <cstdint>

namespace basalt::kernels::wgemm {

constexpr int kRows = 64;   // rows (columns of the product) a group takes: a window's 16, or two batched slots' blocks; a call
                            // of more rows runs them as groups of kRows in one launch (not FP8)

enum class Format {
    F8,      // E4M3 codes [rows][K]
    Nvfp4,   // planes (nvfp4_planes.hpp)
    Bf16,    // [rows][K]
    Q8,      // Q8_0 in planes: int8 codes [rows][K], then fp16 scales [rows][K / 32] (q8_planes); a code times its scale
             // rounds to bf16
};

/// Q8_0 blocks (rows x K, ggml's 34-byte blocks) into Q8 planes, the same bytes, `planes` distinct from `blocks`.
void q8_planes(const void* blocks, int64_t rows, int64_t K, void* planes, void* stream);

/// Bytes of a window's activations for K values per row: [16][K] bf16.
std::size_t act_bytes(int64_t K);

/// Rows 0..T-1 of x (row t at x + t * ld_x, K values) as bf16 rows in `act`.
void pack(const float* x, int64_t ld_x, int64_t K, int T, void* act, void* stream);
/// The RMS norm of rows 0..T-1 of x ([T][K], weights w, any offset folded) packed into `act`; with `xn` the normed fp32
/// rows too (bitwise rms_norm_rows; the BF16 overload reads BF16 rows, a BF16 residual, widened).
void norm_pack(const float* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, void* stream);
void norm_pack(const uint16_t* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, void* stream);

// Krater (gfx11): NVFP4 matrices in strips of 16 rows and FP16 activations (Call::striped, Call::act_f16).  A strip holds, for
// every 64 values of K, 2 x [16 rows][16 bytes] of codes, then [16 rows][4 bytes] of scales: the planes' bits, moved; the
// matrix keeps its size.  A window's 16-row tile reads it front to back.
/// The card and the settings (BASALT_KRATER_WG) take striped calls.
bool strips_here();
/// `rows` rows of planes (nvfp4_planes.hpp; a multiple of 128, from a multiple of 128 on) into strips: their first codes and
/// scales, and their first strip's place, apart from both.
void to_strips(const void* codes, const void* scales, int64_t rows, int64_t K, void* strips, void* stream);
/// nvfp4p::to_bf16 of a matrix in strips: the same bits.
void strips_to_bf16(const void* strips, int64_t rows, int64_t K, uint16_t* out, void* stream);
/// norm_pack with FP16 rows of value * f (a power of two; sqrt(K) max|w| f must stay below 65504: nothing is clamped).
void norm_pack_f16(const float* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, float f, void* stream);
/// pack with FP16 rows of value * f_t, f_t the power of two that brings row t's largest value to 2^14 .. 2^15: no row can
/// overflow.  row_inv[t] = 1 / f_t (device, for Call::row_inv).
void pack_f16(const float* x, int64_t ld_x, int64_t K, int T, void* act, float* row_inv, void* stream);
/// The device scratch for split-K sums (not FP8), sized with workspace_need over every call a model makes.
struct Workspace {
    float* partial = nullptr;    // [slices][16][rows] of the product in flight
    int32_t* tickets = nullptr;  // per row tile, back to 0 after each product
    std::size_t partial_floats = 0, tickets_n = 0;
};

/// One matrix of a call: W [rows][K], its output y[t * ld_y + r], `scale` a device fp32 scalar or null; an F8 matrix may
/// instead have a scale per row (`row_scales`, fp32 [rows], `scale` then unused).
struct Matrix {
    const uint8_t* w = nullptr;
    int64_t rows = 0;
    const float* scale = nullptr;
    float* y = nullptr;
    int64_t ld_y = 0;
    const uint8_t* scales = nullptr;   // NVFP4, Q8: the scale plane when `rows` are the first rows of a larger matrix (null: after
                                       // the codes of these rows)
    uint16_t* y16 = nullptr;           // AddBf16: the BF16 rows added into (y unused)
    const float* row_scales = nullptr; // F8: row r's scale row_scales[r] in place of `scale`
};

enum class Epilogue {
    Store,    // y = scale * W x
    Add,      // y += scale * W x
    AddBf16,  // y16 = bf16(float(y16) + scale * W x): a BF16 residual, the add in fp32, rounded once
    SwiGLU,   // two matrices of the same rows (gate, up): m[0].y = silu(s_g gate x) * (s_u up x)
};

constexpr int kMaxMatrices = 3;

/// One call: up to three matrices of the same K and format against the same activations, one launch.
struct Call {
    Format fmt = Format::F8;
    int64_t K = 0;
    Matrix m[kMaxMatrices];
    int n = 1;
    Epilogue epi = Epilogue::Store;
    void* act_out = nullptr;   // SwiGLU: h also as bf16 rows for the next product ([16][rows], act_bytes(rows)); m[0].y may be null
    // Krater (gfx11, NVFP4), only on request and only together: the matrices in strips (to_strips), `act` FP16 rows
    bool striped = false, act_f16 = false;
    float act_inv = 1.0f;             // act holds value / act_inv (a power of two)
    const float* row_inv = nullptr;   // and row t's own factor on top (pack_f16), or null
    float out_f = 0.0f;               // > 0: act_out as FP16 of h * out_f, saturated (0: bf16)
};

/// The device whose SM count plans every call (its K slices, so its rounding); -1 (the default): the current one.  A card
/// that runs some of the main card's layers plans as the main card, so its rows are the main card's.
void plan_device(int device);

/// The workspace a call needs for each group of kRows rows (its shape and the planning device).
void workspace_need(const Call& c, std::size_t& partial_floats, std::size_t& tickets);

/// Runs the call for rows 0..T-1 of `act` (packed for c.K; T up to kRows for F8, any T for the others, each group of kRows
/// rows with its own workspace part, so the workspace holds ceil(T / kRows) of workspace_need's).  A call of several
/// groups takes the slices of one group: a row's bits do not depend on how many rows the call holds.  F8: K a multiple of
/// 128, W 16-byte aligned.  NVFP4: W in planes, rows a multiple of 128.  K a multiple of k_chunk(fmt).
void gemm(const Call& c, const void* act, int T, const Workspace& ws, void* stream);

/// The smallest multiple of K a call in format f can take (its kernels' narrowest chunk).
int k_chunk(Format f);

}  // namespace basalt::kernels::wgemm
