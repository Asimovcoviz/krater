// src/models/mistral5/prompt_mix.cpp - Krater: a short prompt's experts shared out between the card and the CPU (prompt.hpp, Mix).
//
// Per MoE layer the host waits for the choices and the latent rows, counts the rows of every expert off the card and
// splits those that have any by a fixed cost (so a prompt is always split the same way): the ones with the fewest rows go to the CPU
// pool, which reads them where they lie, the others are copied in. The card computes its own experts meanwhile, then the
// copied ones part by part as they land, and takes the CPU's rows last.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace cpu = kernels::cpu;
namespace mx = prefill::mxfp8;

namespace {
constexpr int kMixPairs = 8192;   // the pairs the CPU takes of a layer at most (24 MiB of rows)

/// Microseconds, measured on a Ryzen 9800X3D with DDR5-6400 beside PCIe 4.0 x16: an expert read by the CPU, a row through it, another group of
/// eight rows; an expert copied in; the card's work between two layers' experts, for any chunk and for each of its rows.
/// BASALT_KRATER_SPLIT_COSTS=a,b,c,d,e,f,rows sets others, a single 0 turns the split off.
struct Cost {
    double expert = 35, row = 5.5, group = 10, copy = 128, between = 1000, between_row = 6;
    int rows = 4096;   // the widest pass that is split
    bool on = true;
    Cost() {
        if (const char* e = std::getenv("BASALT_KRATER_SPLIT_COSTS"))
            on = std::sscanf(e, "%lf,%lf,%lf,%lf,%lf,%lf,%d", &expert, &row, &group, &copy, &between, &between_row, &rows) > 1;
    }
};
const Cost& cost() {
    static const Cost c;
    return c;
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace

struct PromptPath::Mix {
    int rows = 0;                       // what the host buffers hold
    float* lat = nullptr;               // pinned [rows][n_latent]
    int32_t* ids = nullptr;             // pinned [3][rows * n_used]: the choices, the card's own (with those copied ahead), the copied ones
    int32_t* to = nullptr;              // pinned [kMixPairs] the CPU rows' pairs
    float* out = nullptr;               // pinned [kMixPairs][n_latent]
    unsigned long long* tab = nullptr;  // pinned [n_moe][2][n_expert] a layer's tables
    int32_t* d_ids = nullptr;           // device [2][rows * n_used], of the open buffers
    cudaEvent_t ready = nullptr;
    uint8_t* acts = nullptr;            // [rows][kNativeActBytes]
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int32_t> count, order, job_of, act_of;
    std::vector<uint8_t> where;         // [n_expert] 0 the card, 1 the CPU, 2 copied in, 3 copied ahead
    std::vector<float> often;           // [n_moe * n_expert] the share of a prompt's rows that chose the expert, lately
    std::vector<int32_t> ahead;         // the experts of layer ahead_l copied in before its choices are known, slot by slot
    int ahead_l = -1;
    int64_t n_ahead = 0, n_hit = 0, n_late = 0;
    cudaEvent_t came[2] = {};
    cudaEvent_t probe[2] = {};          // BASALT_KRATER_TIME=3: after the card's own experts, after the copied ones
    double at_cpu = 0, at_in = 0, at_own = 0, at_all = 0;
    double t_wait = 0, t_plan = 0, t_issue = 0, t_cpu = 0;
    int64_t n_cpu = 0, n_pairs = 0, n_copied = 0, n_layers = 0;

    void close() {
        for (void* p : {(void*) lat, (void*) ids, (void*) to, (void*) out, (void*) tab})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
        lat = nullptr, ids = nullptr, to = nullptr, out = nullptr, tab = nullptr, acts = nullptr, rows = 0;
    }
    ~Mix() {
        close();
        for (cudaEvent_t e : {ready, came[0], came[1]})
            if (e) cudaEventDestroy(e);
    }
};

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    free_all();
    for (cudaEvent_t e : copied_) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : done_) if (e) cudaEventDestroy(e);
    if (staged_) cudaEventDestroy(staged_);
    if (io_h_) cudaFreeHost(io_h_);
    if (seen_) cudaFreeHost(seen_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

// Whether the pass of `rows` rows about to start is split; its buffers opened.
bool PromptPath::mix_open(int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    if (!cost().on || wide_ || rows > cost().rows || staging_.empty() || pass_cap() != 1 || ring_n_ < kParts || !tier || !tier->peers().empty() ||
        !tier->pool() || tier->partial_lend())
        return false;
    const auto refuse = [&] {
        cudaGetLastError();
        if (mix_) mix_->close();
        return false;
    };
    if (!mix_) mix_ = std::make_unique<Mix>();
    Mix& x = *mix_;
    const int R = rows_ < cost().rows ? rows_ : cost().rows;
    for (cudaEvent_t* e : {&x.ready, &x.came[0], &x.came[1]})
        if (!*e && cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) return refuse();
    if (x.rows < R) {
        cudaStreamSynchronize(copy_);
        x.close();
        const auto pin = [&](auto*& p, size_t n) { return cudaHostAlloc((void**) &p, n * sizeof(*p), cudaHostAllocMapped) == cudaSuccess; };
        const size_t P = (size_t) R * g.n_used;
        if (!pin(x.lat, (size_t) R * g.n_latent) || !pin(x.ids, 3 * P + 8) || !pin(x.to, kMixPairs) || !pin(x.out, (size_t) kMixPairs * g.n_latent) ||
            !pin(x.tab, (size_t) g.n_moe * 2 * g.n_expert) || !(x.acts = (uint8_t*) platform::alloc_aligned((size_t) R * cpu::kNativeActBytes, 64)))
            return refuse();
        x.rows = R;
    }
    if (!mix_ids_) {
        bool ok = true;
        mix_ids_ = (int32_t*) bufs_.take(((size_t) 2 * R * g.n_used + 8) * 4, ok);
        if (!ok) {
            mix_ids_ = nullptr;
            return refuse();
        }
    }
    x.d_ids = mix_ids_;
    x.t_wait = x.t_plan = x.t_issue = x.t_cpu = 0, x.n_cpu = x.n_pairs = x.n_copied = x.n_layers = x.n_ahead = x.n_hit = x.n_late = 0;
    x.often.resize((size_t) g.n_moe * g.n_expert, 0.f);
    if (seen_rows_ > 0) {   // the last whole pass's choices
        cudaStreamSynchronize(st);
        for (int l = 0; l < g.n_moe; ++l)
            for (int e = 0; e < g.n_expert; ++e) {
                const int32_t* b = seen_ + (size_t) l * seen_stride();
                mix_learn(l, e, b[e + 1] - b[e], seen_rows_);
            }
        seen_rows_ = 0;
    }
    x.ahead_l = -1;
    cudaEventRecord(done_[0], st);   // the pass before has finished reading the staging
    cudaStreamWaitEvent(copy_, done_[0], 0);
    mix_ahead(0, rows);
    return true;
}

void PromptPath::mix_learn(int l, int e, int n, int rows) {
    float& f = mix_->often[(size_t) l * m_.geo().n_expert + e];
    const float w = 0.5f * std::min(1.f, (float) rows / 1500.f);
    f += w * ((float) n / (float) rows - f);
}

// The experts of layer `l` that prompts chose the most of those off the card, copied in while the card computes the blocks before
// it: as many as that takes. They are chosen by what earlier prompts used, so the same requests in the same order give the same split.
void PromptPath::mix_ahead(int l, int rows) {
    Mix& x = *mix_;
    x.ahead.clear();
    x.ahead_l = l;
    const Geometry& g = m_.geo();
    if (l >= g.n_moe) return;
    const Cost& c = cost();
    const int most = std::min((int) ((c.between + c.between_row * rows) / c.copy), ring_n_ * stage_n_ / 2);
    const float* f = x.often.data() + (size_t) l * g.n_expert;
    core::ExpertTier* tier = m_.tier();
    for (int e = 0; e < g.n_expert; ++e)
        if (f[e] * rows >= 1.f && tier->locate(l, e).dev == nullptr && tier->host_blob(l, e)) x.ahead.push_back(e);
    std::stable_sort(x.ahead.begin(), x.ahead.end(), [&](int a, int b) { return f[a] > f[b]; });
    if ((int) x.ahead.size() > most) x.ahead.resize((size_t) std::max(0, most));
    for (size_t i = 0; i < x.ahead.size(); ++i)
        cudaMemcpyAsync(stage_at(0, (l & 1) * (ring_n_ * stage_n_ / 2) + (int) i), tier->host_blob(l, x.ahead[i]),
                        m_.pack().experts[(size_t) l].blob_bytes, cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(x.came[l & 1], copy_);
    cudaStreamQuery(copy_);
}

void PromptPath::experts_mixed(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, k = g.n_used;
    const int P = rows * k;
    Mix& x = *mix_;
    core::ExpertTier* tier = m_.tier();
    auto t0 = std::chrono::steady_clock::now();
    const auto lap = [&](double& to) { to += ms_since(t0), t0 = std::chrono::steady_clock::now(); };
    carry(x.ids, ids, (size_t) P * 4, st);
    carry(x.lat, lat, (size_t) rows * LT * 4, st);
    cudaEventRecord(x.ready, st);
    eb_.lat_f16 = false;
    mx::quantize_tokens(lat, rows, LT, LT, act_, st);
    cudaStreamQuery(st);
    if (cudaEventSynchronize(x.ready) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the experts' choices did not arrive");
    lap(x.t_wait);

    // the rows of each expert; those off the card with any, the fewest first
    const size_t base = (size_t) l * NE;
    const auto on_card = [&](int e) { return tier->locate(l, e).dev != nullptr; };
    x.count.assign((size_t) NE, 0);
    for (int p = 0; p < P; ++p) {
        const int e = x.ids[p];
        if (e < 0 || e >= NE) throw std::runtime_error("mistral5 prompt: expert " + std::to_string(e) + " chosen (is the card lost?)");
        ++x.count[(size_t) e];
    }
    x.order.clear();
    x.where.assign((size_t) NE, 0);
    unsigned long long *up = x.tab + (size_t) l * 2 * NE, *dn = up + NE;
    for (int e = 0; e < NE; ++e) up[e] = (unsigned long long) up_h_[base + e], dn[e] = (unsigned long long) dn_h_[base + e];
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    const int half = ring_n_ * stage_n_ / 2, first = (l & 1) * half;
    int n_ahead = 0;
    if (x.ahead_l != l) x.ahead.clear();
    for (const int e : x.ahead) {
        uint8_t* to = stage_at(0, first + n_ahead++);
        up[e] = (unsigned long long) to, dn[e] = (unsigned long long) (to + L.down_off);
        x.where[(size_t) e] = 3;
        x.n_hit += x.count[(size_t) e] > 0;
    }
    x.n_ahead += n_ahead;
    // Landed already, as nearly always: one product with the card's own (an expert's rows come out the same either way).
    const bool landed = n_ahead > 0 && cudaEventQuery(x.came[l & 1]) == cudaSuccess;
    x.n_late += n_ahead > 0 && !landed;
    for (int e = 0; e < NE; ++e) mix_learn(l, e, x.count[(size_t) e], rows);
    for (int e = 0; e < NE; ++e)
        if (x.where[(size_t) e] != 3 && x.count[(size_t) e] > 0 && !on_card(e)) {
            if (!tier->host_blob(l, e))
                throw std::runtime_error("mistral5 prompt: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " lies neither on the card nor in RAM (moved during a read?)");
            x.order.push_back(e), x.where[(size_t) e] = 2;
        }
    std::stable_sort(x.order.begin(), x.order.end(), [&](int a, int b) { return x.count[(size_t) a] < x.count[(size_t) b]; });
    const Cost& c = cost();
    const int off = (int) x.order.size(), slots = half - n_ahead;
    double cpu_us = 0;
    int n_cpu = 0, n_rows = 0;
    while (n_cpu < off) {   // one more to the CPU while that ends the later of the two sides sooner
        const int n = x.count[(size_t) x.order[(size_t) n_cpu]];
        const double more = c.expert + c.row * n + c.group * ((n - 1) / cpu::MAXT);
        if (n_rows + n > kMixPairs || (off - n_cpu <= slots && cpu_us + more > (off - n_cpu) * c.copy)) break;
        cpu_us += more, n_rows += n;
        x.where[(size_t) x.order[(size_t) n_cpu++]] = 1;
    }
    if (off - n_cpu > slots) throw std::runtime_error("mistral5 prompt: more experts to copy in than staging");

    // the pairs of each side, the CPU's jobs
    const size_t each = ((size_t) x.rows * k + 3) / 4 * 4;
    int32_t *own = x.ids + each, *in = own + each;
    x.job_of.assign((size_t) NE, -1);
    x.act_of.assign((size_t) rows, -1);
    x.jobs.clear();
    int n_act = 0, n_out = 0;
    for (int p = 0; p < P; ++p) {
        const int e = x.ids[p], r = p / k, w = x.where[(size_t) e];
        own[p] = w == 0 || (landed && w == 3) ? e : -1;
        in[p] = w == 2 || (!landed && w == 3) ? e : -1;
        if (w != 1) continue;
        int& j = x.job_of[(size_t) e];
        if (j < 0 || x.jobs[(size_t) j].nt == cpu::MAXT) {
            j = (int) x.jobs.size();
            x.jobs.emplace_back();
            x.jobs.back().blob = tier->host_blob(l, e);
        }
        if (x.act_of[(size_t) r] < 0) x.act_of[(size_t) r] = n_act++;
        cpu::ExpertJobMulti& job = x.jobs[(size_t) j];
        job.nact[job.nt] = x.acts + (size_t) x.act_of[(size_t) r] * cpu::kNativeActBytes;
        job.out[job.nt++] = x.out + (size_t) n_out * LT;
        x.to[n_out++] = p;
    }
    lap(x.t_plan);

    // the copies in
    const int n_in = off - n_cpu;
    int done = 0;
    for (int e = 0; e < NE && done < n_in; ++e) {
        if (x.where[(size_t) e] != 2) continue;
        uint8_t* to = stage_at(0, first + n_ahead + done);
        cudaMemcpyAsync(to, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes, cudaMemcpyHostToDevice, copy_);
        up[e] = (unsigned long long) to, dn[e] = (unsigned long long) (to + L.down_off);
        ++done;
    }
    cudaEventRecord(copied_[0], copy_);
    cudaStreamQuery(copy_);
    static const bool early = std::getenv("BASALT_KRATER_EARLY") != nullptr;   // measuring
    if (early) mix_ahead(l + 1, rows);
    mix_wrote_ = true;
    static const bool look = std::getenv("BASALT_KRATER_TIME") != nullptr && std::getenv("BASALT_KRATER_TIME")[0] == '3';
    if (look && !x.probe[0]) cudaEventCreate(&x.probe[0]), cudaEventCreate(&x.probe[1]);
    carry((void*) (up_ptrs_ + base), up, (size_t) NE * 8, st);
    carry((void*) (dn_ptrs_ + base), dn, (size_t) NE * 8, st);
    carry(x.d_ids, own, (size_t) P * 4, st);
    const auto* d_up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + base);
    const auto* d_dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + base);
    expert_sort(g, eb_, x.d_ids, rows, st);
    expert_range(g, eb_, d_up, d_dn, act_, rows, P, out, 0, NE, st);
    if (look) cudaEventRecord(x.probe[0], st);
    cudaStreamQuery(st);
    lap(x.t_issue);
    const auto t1 = t0;
    double at[4] = {};
    std::thread eye;   // measuring: when each side is done, from the launches on
    if (look)
        eye = std::thread([&, at = at, last = copied_[0]] {
            for (int left = 2; left > 0;) {
                const cudaEvent_t e[2] = {last, x.probe[0]};
                for (int i = 0; i < 2; ++i)
                    if (at[i] == 0 && cudaEventQuery(e[i]) == cudaSuccess) at[i] = ms_since(t1) + 1e-6, --left;
            }
        });

    if (!x.jobs.empty()) {
        const cpu::NativeFmt& f = tier->fmt(l);
        for (int r = 0; r < rows; ++r)
            if (x.act_of[(size_t) r] >= 0) cpu::native_quant_act(f, x.lat + (size_t) r * LT, x.acts + (size_t) x.act_of[(size_t) r] * cpu::kNativeActBytes);
        tier->pool()->run_split_multi_native(f, x.jobs.data(), (int) x.jobs.size());
    }
    if (look) at[2] = ms_since(t1);
    // The copied experts' product is launched once they are here, not behind a wait on the card: on Windows the driver takes a wait
    // together with the launches before it, and the card's own experts would start only when the copies have landed.
    if (n_in || (n_ahead && !landed)) {
        int32_t* d_in = x.d_ids + (P + 3) / 4 * 4;
        carry(d_in, in, (size_t) P * 4, st);
        expert_sort(g, eb_, d_in, rows, st);
        if (cudaEventSynchronize(copied_[0]) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the experts' copies did not arrive");
        expert_range(g, eb_, d_up, d_dn, act_, rows, P, out, 0, NE, st);
    }
    if (!x.jobs.empty()) {
        scatter_rows(x.out, x.to, n_out, LT, out, st);
        cudaStreamQuery(st);
    }
    // Only now: the copies above count as landed once the ones queued behind them are through as well (seen on Windows).
    if (!early) mix_ahead(l + 1, rows);
    lap(x.t_cpu);
    if (look) {
        cudaEventRecord(x.probe[1], st);
        eye.join();
        cudaEventSynchronize(x.probe[1]);
        x.at_in += at[0], x.at_own += at[1], x.at_cpu += at[2], x.at_all += ms_since(t1);
        if (l + 1 == g.n_moe) {
            const double n = g.n_moe;
            basalt::log::info("basalt mistral5", "LOOK per layer since issue: CPU done %.1f ms, copies in %.1f, own experts %.1f, all %.1f",
                              x.at_cpu / n, x.at_in / n, x.at_own / n, x.at_all / n);
            x.at_cpu = x.at_in = x.at_own = x.at_all = 0;
        }
    }
    x.n_cpu += n_cpu, x.n_pairs += n_out, x.n_copied += n_in;
    static const bool say = std::getenv("BASALT_KRATER_TIME") != nullptr;
    if (++x.n_layers == g.n_moe && say)
        basalt::log::info("basalt mistral5", "SPLIT %d rows: wait %.0f ms, plan %.0f, issue %.0f, CPU %.0f; per layer %.0f experts (%.0f pairs) "
                          "on the CPU, %.0f copied, %.0f ahead (%.0f used, too late in %d layers)", rows, x.t_wait, x.t_plan, x.t_issue, x.t_cpu, (double) x.n_cpu / g.n_moe,
                          (double) x.n_pairs / g.n_moe, (double) x.n_copied / g.n_moe, (double) x.n_ahead / g.n_moe, (double) x.n_hit / g.n_moe, (int) x.n_late);
}

}  // namespace basalt::models::mistral5
