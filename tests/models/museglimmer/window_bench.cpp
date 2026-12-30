// tests/models/museglimmer/window_bench.cpp - Krater: measures execution time and checks bitwise equivalence and numerical accuracy
// of the window products on NVFP4 matrices in strips (synthetic weights), or times a session's decode windows by width on a pack.
//
//     museglimmer_window_bench products          a 32-row launch and two of 16 rows give the same bits, strips and planes
//                                                 widen to the same BF16 values, and the FP16 products agree with a
//                                                 double-precision reference on the CPU, SwiGLU also with saturated FP16 output
//     museglimmer_window_bench PACK [DEPTH]      windows of 1 to 32 rows and a drafter block after DEPTH tokens (64 to 260096)
//
// Needs a GPU. Exits 77 without arguments or, for `products`, on a card that does not support strips.
#include "models/museglimmer/adapter.hpp"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#include <vector>

using namespace basalt;
namespace wg = basalt::kernels::wgemm;
namespace np = basalt::kernels::nvfp4p;

namespace {

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void need(const model::Result& r, const char* what) {
    if (r.ok()) return;
    std::fprintf(stderr, "%s: %s\n", what, r.message.c_str());
    std::exit(1);
}

void check_hip(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

double from_half(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023;
    const double v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return h & 0x8000 ? -v : v;
}

double from_bf16(uint16_t b) {
    const uint32_t bits = (uint32_t) b << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

// Row r of an NVFP4 matrix in planes, each value its E2M1 code times its UE4M3 scale.
void plane_row(const uint8_t* planes, int64_t rows, int64_t K, int64_t r, std::vector<double>& out) {
    constexpr double kCode[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    const uint8_t *codes = planes + r * (K / 2), *scales = planes + np::scale_offset(rows, K);
    for (int64_t k = 0; k < K; ++k) {
        const int c = codes[k / 2] >> (k & 1 ? 4 : 0) & 15, q = scales[np::scale_index(r, k / 16, K)] & 127;
        const double s = q < 8 ? std::ldexp(q, -9) : std::ldexp(8 + (q & 7), (q >> 3) - 10);
        out[(size_t) k] = (c & 8 ? -s : s) * kCode[c & 7];
    }
}

// A reference value and the largest difference allowed from it.
struct Ref {
    double v = 0, tol = 0;
};

// The products of the sampled matrix rows with the FP16 activations as the kernel reads them, in double precision. Only the kernel's
// FP32 sums are left to differ. A sum has fewer than 256 roundings of at most 2^-24 of the sum of |w x|: tolerance 2^-16 of it.
constexpr double kSumTol = 1.0 / 65536;
std::vector<Ref> reference(const uint8_t* planes, int64_t rows, int64_t K, const std::vector<int64_t>& sample, const std::vector<double>& x, int T) {
    std::vector<Ref> out(sample.size() * T);
    std::vector<double> w((size_t) K);
    for (size_t i = 0; i < sample.size(); ++i) {
        plane_row(planes, rows, K, sample[i], w);
        for (int t = 0; t < T; ++t) {
            const double* xt = x.data() + (size_t) t * K;
            double sum = 0, mag = 0;
            for (int64_t k = 0; k < K; ++k) {
                const double p = w[(size_t) k] * xt[k];
                sum += p, mag += std::fabs(p);
            }
            out[i * T + t] = {sum, kSumTol * mag};
        }
    }
    return out;
}

// silu(g) u. The slope of silu stays below 1.1; 2^-20 of the result covers the FP32 exponential, quotient and products.
Ref swiglu(const Ref& g, const Ref& u) {
    const double s = g.v / (1 + std::exp(-g.v)), v = s * u.v;
    return {v, 1.1 * g.tol * (std::fabs(u.v) + u.tol) + std::fabs(s) * u.tol + std::ldexp(std::fabs(v), -20)};
}

template <class T>
T* device(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess || !p) {
        std::fprintf(stderr, "no device memory for %zu bytes\n", bytes);
        std::exit(1);
    }
    return static_cast<T*>(p);
}

int products() {
    if (!wg::strips_here()) return 77;
    struct Shape {
        const char* name;
        int64_t rows, K;
        bool glu;
    };
    const Shape shapes[] = {{"gate+up", 19968, 6656, true}, {"down", 6656, 19968, false}, {"attn_o", 6656, 4096, false}, {"qgkv", 8704, 6656, false}};
    constexpr int kMost = 32;
    static_assert(kMost <= wg::kRows);   // one group: workspace_need is all a call takes
    int bad = 0;
    std::mt19937 rng(5);
    cudaStream_t st = nullptr;
    check_hip(cudaStreamCreate(&st), "stream");
    for (const Shape& h : shapes) {
        const size_t one = np::bytes(h.rows, h.K), codes = np::scale_offset(h.rows, h.K);
        const int n = h.glu ? 2 : 1;
        std::vector<uint32_t> bits(one * n / 4);
        for (uint32_t& x : bits) x = rng();
        for (int i = 0; i < n; ++i) {   // scales of about 1/2
            uint8_t* b = reinterpret_cast<uint8_t*>(bits.data()) + i * one;
            for (size_t q = codes; q < one; ++q) b[q] = (uint8_t) (0x30 | (b[q] & 7));
        }
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<float> x((size_t) kMost * h.K);
        for (float& v : x) v = normal(rng);

        auto* planes = device<uint8_t>(one * n);
        auto* strips = device<uint8_t>(one * n);
        auto* dx = device<float>(x.size() * 4);
        auto* act = device<uint16_t>(x.size() * 2);
        auto* act16 = device<uint16_t>(x.size() * 2);
        auto* row_inv = device<float>(kMost * 4);
        const size_t out_b = (size_t) kMost * h.rows * (h.glu ? 2 : 4);
        auto* out = device<uint8_t>(out_b);
        check_hip(cudaMemcpy(planes, bits.data(), one * n, cudaMemcpyHostToDevice), "copy weights");
        check_hip(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy activations");
        for (int i = 0; i < n; ++i) wg::to_strips(planes + i * one, planes + i * one + codes, h.rows, h.K, strips + i * one, st);
        wg::pack(dx, h.K, h.K, kMost, act, st);
        wg::pack_f16(dx, h.K, h.K, kMost, act16, row_inv, st);
        check_hip(cudaGetLastError(), "prepare weights and activations");
        check_hip(cudaStreamSynchronize(st), "prepare weights and activations");

        const auto call = [&](bool striped, int t0, float out_f = 0.0f) {
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = h.K;
            c.n = n;
            for (int i = 0; i < n; ++i)
                c.m[i] = {(striped ? strips : planes) + i * one, h.rows, nullptr, h.glu ? nullptr : reinterpret_cast<float*>(out) + (int64_t) t0 * h.rows, h.rows};
            if (h.glu) c.epi = wg::Epilogue::SwiGLU, c.act_out = reinterpret_cast<uint16_t*>(out) + (int64_t) t0 * h.rows;
            if (striped) c.striped = c.act_f16 = true, c.row_inv = row_inv + t0, c.out_f = out_f;
            return c;
        };
        size_t partial = 0, tickets = 0;
        wg::workspace_need(call(false, 0), partial, tickets);
        wg::Workspace ws;
        ws.partial = device<float>(partial * 4 + 4), ws.partial_floats = partial;
        ws.tickets = device<int32_t>(tickets * 4 + 4), ws.tickets_n = tickets;
        check_hip(cudaMemset(ws.tickets, 0, tickets * 4 + 4), "clear tickets");
        const auto run = [&](bool striped, int t0, int rows, float out_f = 0.0f) {
            wg::gemm(call(striped, t0, out_f), (striped ? act16 : act) + (int64_t) t0 * h.K, rows, ws, st);
        };

        for (const bool striped : {false, true})
            for (const int rows : {1, 16, 32}) {
                double best = 1e9;
                for (int k = 0; k < 5; ++k) {
                    check_hip(cudaStreamSynchronize(st), "before timing");
                    const double t0 = now_ms();
                    for (int i = 0; i < 20; ++i) run(striped, 0, rows);
                    check_hip(cudaStreamSynchronize(st), "timed products");
                    best = std::min(best, (now_ms() - t0) / 20);
                }
                std::printf("%-8s %s %2d rows %7.1f us\n", h.name, striped ? "strips" : "planes", rows, best * 1e3);
                std::fflush(stdout);
            }

        // the strips' output for all 32 rows, and whether two launches of 16 rows give the same bits
        std::vector<uint8_t> at_once(out_b), in_two(out_b);
        const auto both_widths = [&](float out_f) {
            check_hip(cudaMemset(out, 0, out_b), "clear output");
            run(true, 0, 32, out_f);
            check_hip(cudaStreamSynchronize(st), "32-row product");
            check_hip(cudaMemcpy(at_once.data(), out, out_b, cudaMemcpyDeviceToHost), "read output");
            check_hip(cudaMemset(out, 0, out_b), "clear output");
            run(true, 0, 16, out_f);
            run(true, 16, 16, out_f);
            check_hip(cudaStreamSynchronize(st), "16-row products");
            check_hip(cudaMemcpy(in_two.data(), out, out_b, cudaMemcpyDeviceToHost), "read output");
            return at_once == in_two;
        };
        bool same_rows = both_widths(0.0f);

        // The FP16 activations against their source: rounded to 11 bits, or to a multiple of 2^-24 below 2^-14.
        std::vector<uint16_t> half(x.size());
        std::vector<float> inv(kMost);
        check_hip(cudaMemcpy(half.data(), act16, half.size() * 2, cudaMemcpyDeviceToHost), "read activations");
        check_hip(cudaMemcpy(inv.data(), row_inv, inv.size() * 4, cudaMemcpyDeviceToHost), "read row factors");
        std::vector<double> xd(x.size());
        bool act_ok = true;
        for (size_t i = 0; i < x.size(); ++i) {
            const double f = inv[i / (size_t) h.K];
            xd[i] = from_half(half[i]) * f;
            act_ok = act_ok && std::isfinite(xd[i]) && f > 0 && std::fabs(xd[i] - x[i]) <= std::ldexp(std::fabs((double) x[i]), -11) + std::ldexp(f, -25);
        }

        // The output against the reference, at 64 matrix rows from the first to the last.
        std::vector<int64_t> sample;
        for (int64_t i = 0; i < 64; ++i) sample.push_back(i * (h.rows - 1) / 63);
        const auto* host = reinterpret_cast<const uint8_t*>(bits.data());
        std::vector<Ref> ref = reference(host, h.rows, h.K, sample, xd, kMost);
        if (h.glu) {
            const std::vector<Ref> up = reference(host + one, h.rows, h.K, sample, xd, kMost);
            for (size_t i = 0; i < ref.size(); ++i) ref[i] = swiglu(ref[i], up[i]);
        }
        double worst = 0;   // the largest difference as a share of its tolerance
        int top = 0, bottom = 0, between = 0;
        const auto agrees = [&](float out_f) {   // at_once; out_f > 0: FP16 of value * out_f, saturated at +-65504
            constexpr double kMax = 65504;
            bool good = true;
            for (size_t i = 0; i < sample.size(); ++i)
                for (int t = 0; t < kMost; ++t) {
                    const Ref& r = ref[i * kMost + t];
                    const size_t at = (size_t) t * h.rows + (size_t) sample[i];
                    double got, want = r.v, tol = r.tol;
                    if (h.glu) {
                        uint16_t b;
                        std::memcpy(&b, at_once.data() + at * 2, 2);
                        got = out_f > 0 ? from_half(b) : from_bf16(b);
                        if (out_f > 0) {
                            want *= out_f, tol *= out_f;
                            if (std::fabs(want) - tol >= kMax) {   // certainly beyond the limit: exactly the limit
                                good = good && got == std::copysign(kMax, want);
                                ++(want > 0 ? top : bottom);
                                continue;
                            }
                            if (std::fabs(want) + tol < kMax) ++between;
                            want = std::clamp(want, -kMax, kMax);
                            tol += std::ldexp(std::fabs(want) + tol, -11) + std::ldexp(1.0, -25);
                        } else tol += std::ldexp(std::fabs(want) + tol, -8) + std::ldexp(1.0, -133);
                    } else {
                        float v;
                        std::memcpy(&v, at_once.data() + at * 4, 4);
                        got = v;
                    }
                    const double off = std::fabs(got - want);
                    good = good && std::isfinite(got) && off <= tol;
                    if (tol > 0) worst = std::max(worst, off / tol);
                }
            return good;
        };
        bool accurate = agrees(0.0f);
        if (h.glu) {
            double most = 0;
            for (const Ref& r : ref) most = std::max(most, std::fabs(r.v));
            const float fits = (float) std::exp2(std::floor(std::log2(32752.0 / most)));   // the sampled values stay in range
            same_rows = both_widths(fits) && same_rows;
            accurate = agrees(fits) && accurate;
            accurate = accurate && top == 0 && bottom == 0 && between > 0;
            between = 0;
            same_rows = both_widths(fits * 64) && same_rows;   // the largest leave it on both sides
            accurate = agrees(fits * 64) && accurate;
            accurate = accurate && top > 0 && bottom > 0 && between > 0;
            std::printf("%-8s FP16 output: %d values saturated at the top, %d at the bottom, %d in range\n", h.name, top, bottom, between);
            std::fflush(stdout);
        }

        const size_t wide_b = (size_t) h.rows * h.K * 2;
        auto* wide = device<uint16_t>(wide_b);
        std::vector<uint8_t> from_planes(wide_b), from_strips(wide_b);
        np::to_bf16(planes, h.rows, h.K, wide, st);
        check_hip(cudaStreamSynchronize(st), "widen planes");
        check_hip(cudaMemcpy(from_planes.data(), wide, wide_b, cudaMemcpyDeviceToHost), "read planes");
        check_hip(cudaMemset(wide, 0, wide_b), "clear widened values");
        wg::strips_to_bf16(strips, h.rows, h.K, wide, st);
        check_hip(cudaGetLastError(), "widen strips");
        check_hip(cudaStreamSynchronize(st), "widen strips");
        check_hip(cudaMemcpy(from_strips.data(), wide, wide_b, cudaMemcpyDeviceToHost), "read strips");
        const bool same_values = from_planes == from_strips;

        const auto word = [](bool ok) { return ok ? "ok  " : "FAIL"; };
        std::printf("%-8s %s 32 rows as 2 x 16, %s strips as planes, %s FP16 activations, %s reference (largest difference %.3f of the tolerance)\n",
                    h.name, word(same_rows), word(same_values), word(act_ok), word(accurate), worst);
        std::fflush(stdout);
        bad += !same_rows + !same_values + !act_ok + !accurate;
        for (void* p : {(void*) planes, (void*) strips, (void*) dx, (void*) act, (void*) act16, (void*) row_inv, (void*) out, (void*) ws.partial, (void*) ws.tickets, (void*) wide}) check_hip(cudaFree(p), "free");
    }
    check_hip(cudaGetLastError(), "products");
    check_hip(cudaStreamDestroy(st), "destroy stream");
    std::printf("museglimmer_window_bench: %s\n", bad ? "FAILED" : "ok");
    std::fflush(stdout);
    return bad ? 1 : 0;
}

int windows(const char* pack, int64_t depth) {
    const auto adapter = models::museglimmer::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = depth + 2048;
    req.sessions = 1;
    req.draft = true;
    req.spec = 16;
    model::Started started;
    need(adapter->start(req, started), "start");
    model::ModelSession& s = *started.sessions[0];
    need(s.prepare(), "prepare");
    need(s.kv_back(depth + 1024), "kv_back");
    std::vector<int32_t> text((size_t) depth + 64);
    for (size_t i = 0; i < text.size(); ++i) text[i] = (int32_t) (1000 + (i % 1024) * 7919 % 90000);
    for (int64_t p = 0; p < depth; p += 2048) {
        model::PrefillRequest r;
        r.tokens = text.data() + p, r.n_tokens = (int) std::min<int64_t>(2048, depth - p), r.pos = p;
        need(s.prefill_chunk(r), "prefill_chunk");
    }
    int32_t rows[32], next = 0;
    for (const int n : {1, 2, 4, 8, 16, 32}) {
        std::vector<double> ms;
        for (int k = 0; k < 24; ++k) {
            model::DecodeRequest r;
            r.tokens = text.data() + depth, r.n_tokens = n, r.pos = depth, r.row_tokens = rows, r.next_token = &next;
            const double t0 = now_ms();
            need(s.decode_window(r), "decode_window");
            if (k > 3) ms.push_back(now_ms() - t0);
        }
        std::printf("window of %2d rows: median %6.2f ms\n", n, median(ms));
        std::fflush(stdout);
    }
    std::vector<double> ms;
    int32_t ids[32];
    float conf[32];
    int drafts = 0;
    for (int k = 0; k < 24; ++k) {
        const double t0 = now_ms();
        need(s.draft_begin(text[1], depth + 1, 15), "draft_begin");
        need(s.draft_end(ids, conf, 15, drafts, {}), "draft_end");
        if (k > 3) ms.push_back(now_ms() - t0);
    }
    std::printf("drafter block: median %6.2f ms, %d drafts\n", median(ms), drafts);
    std::fflush(stdout);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 77;
    if (std::string(argv[1]) == "products") return products();
    int64_t depth = 2048;
    if (argc > 2) {
        constexpr int64_t kLeast = 64, kMost = 262144 - 2048;   // with the 2,048 tokens behind it a context of 256K
        const char* end = argv[2] + std::strlen(argv[2]);
        const auto [p, e] = std::from_chars(argv[2], end, depth);
        if (e != std::errc() || p != end || depth < kLeast || depth > kMost) {
            std::fprintf(stderr, "DEPTH must be a whole number from %lld to %lld, not '%s'\n", (long long) kLeast, (long long) kMost, argv[2]);
            return 2;
        }
    }
    return windows(argv[1], depth);
}
