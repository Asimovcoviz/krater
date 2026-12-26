// include/basalt/kernels/mx_sample.hpp - Krater: the sampler's candidates of an MXFP8 head over a few q8_1 activations without
// the head's full product.  A 2-bit copy of every row gives each row an upper bound of its logit (its approximate score plus
// kSampleSigmas deviations of the copy's error, which the stored scales tell); the exact logits of a few best rows give a
// lower bound of the largest one; every row whose bound reaches min_p's threshold under it is scored exactly
// (native_mxfp8_mmvq_rows: the bits of the head's own logits).  The kept rows then go through the sampler's own wide
// kernels, so a pick is the full head's bit for bit unless a kept row lay further out than the bound.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

struct SamplerParams;

constexpr float kSampleSigmas = 7.0f;
constexpr int kSampleRows = 8;      // activations of a call at most (the sampler's wide buffers)
constexpr int kSampleCap = 32768;   // rows scored exactly an activation; more: the row falls back

/// Whether rows of `n_in` values have the copy, and whether a request's filters are the ones it serves: greedy, or min_p over
/// the whole vocabulary with a plain temperature.
bool mx_sample_supported(int n_in) noexcept;
bool mx_sample_serves(const SamplerParams& p, int n_vocab, bool history) noexcept;
/// The copy of `n_rows` rows (a multiple of 32), and the scratch of a call over up to `ncols` activations.
size_t mx_sample_bytes(int n_in, int64_t n_rows);
size_t mx_sample_scratch_bytes(int n_in, int64_t n_rows, int ncols);
void mx_sample_pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* copy, void* stream);
/// out[c] = sample_tokens' pick over the head's logits of activation c; fell[c] = 1: too many rows, out[c] means nothing (the
/// caller takes the full head).  `bounds`: device memory of ncols * n_rows floats (the logits' own will do).  False: the
/// sampler's buffers could not be had, nothing launched.
bool mx_sample(const void* copy, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows, int ncols,
               const SamplerParams& p, float* bounds, void* scratch, int* out, int* fell, void* stream);

/// sampler.cu: sample_tokens' wide path over lists: column c's exact logits z[c * cap + i] of the rows list[c * cap + i],
/// i < count[c], which hold every row min_p keeps (greedy: the best).  fell[c] as above (count past cap, more kept than the
/// sort takes, nothing kept).
bool sample_listed(const int* list, const float* z, const int* count, int cap, int ncols, int n_vocab, const SamplerParams& p,
                   int* out, int* fell, void* stream);

}  // namespace basalt::kernels
