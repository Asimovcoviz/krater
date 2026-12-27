// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/krater_wait.hpp"
#include "basalt/core/krater_time.hpp"
#include "basalt/core/small_copy.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/peer_direct.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};
}  // namespace

struct TierExperts::Impl {
    core::ExpertTier* tier = nullptr;
    int n_layers = 0, n_expert = 0, k = 0, width = 0, learn_layers = 0;
    int rows_cap = 0, pairs = 0;         // a window's rows and (row, slot) pairs at most: the model's batch rows
    bool off = false;
    // placement, written between windows: the device tables and their pinned staging; the host's view of each expert
    unsigned long long* d_tab = nullptr;   // [layer][n_expert] card addresses, then [layer][n_expert] the drafter's ring table
    unsigned long long* h_tab = nullptr;   // (0 for an expert the second card holds: the only ones its doorbell takes)
    std::vector<uint8_t> on_card;        // [layer * n_expert + e]
    std::vector<uint8_t> on_peer;        // [layer * n_expert + e] held by the layer's second card
    std::vector<const uint8_t*> blob;    // [layer * n_expert + e] the host blob of an expert off the card
    bool tables = false;
    core::ExpertTier::Places seen;       // the tier's places as the tables have them
    std::vector<int32_t> moved;
    std::unique_ptr<PeerDirect> pd;      // the second cards' pairs card to card (null: through the host)
    bool direct_on = false;              // the window being built runs card to card
    // the windows' choices: device [layer][pairs] and pinned host; the rows of the window whose log is pending
    int32_t* d_log = nullptr;
    struct Log {
        int32_t* h = nullptr;
        int rows = 0;                    // 0: learned
        std::vector<uint8_t> kept;       // [rows_cap] its rows the sessions kept (0 until they settle)
        core::KraterWait there;
    } logs[2];                           // the last window's and, until issue_copies, the one's before
    int newest = 0;
    cudaStream_t stream = nullptr;       // the last window's
    std::vector<uint64_t> before;        // [pairs] the recency of a layer's distinct choices before their lookup
    int layers_per_event = 1;
    std::vector<cudaEvent_t> done_ev;    // after the last merge in each group
    // mapped: the bell, the experts' inputs [rows_cap][width], the choices [pairs], the host's rows [pairs][width]
    MoeBell* bell = nullptr;
    MoeBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    uint8_t* acts = nullptr;             // [rows_cap][kNativeActBytes]
    std::vector<uint8_t> quant;          // [rows_cap] a row with a pair off the card
    std::vector<int32_t> uniq;           // [pairs] a layer's distinct choices
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    kernels::NativeExpertLayout layout{};   // the card's experts' kernels, which a second card runs too (same bits)
    std::vector<int32_t> kind;              // [pairs] a visit's pairs the second card computes (2)
    // Krater: the doorbell's clock (BASALT_KRATER_TIME), the visits' own time against the card's between them
    const bool clock_on = std::getenv("BASALT_KRATER_TIME") != nullptr;
    double run_ms = 0, gap_ms = 0;
    int64_t n_visits = 0, n_pairs = 0, n_experts = 0;
    // BASALT_KRATER_BELL=1: how long the card waits at each layer's merge for the processor (100 MHz ticks, the longest pair)
    const bool bell_clock = std::getenv("BASALT_KRATER_BELL") != nullptr;
    uint32_t* waited = nullptr;            // device [n_layers]
    struct Seen { int nj = 0; float run_us = 0; };
    std::vector<Seen> last_seen;           // [n_layers], written by the server before it answers
    std::vector<std::array<double, 4>> by_layer, by_nj;   // windows, experts, run, wait
    int64_t bell_windows = 0;
    std::chrono::steady_clock::time_point last_fin{};
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    bool held = false;                  // hold_places: the choices are counted, nothing is promoted
    mutable std::mutex err_mu;
    std::string error;

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(nap_mu);
                nap_cv.notify_all();
            }
            server.join();
        }
        for (cudaEvent_t e : done_ev)
            if (e) cudaEventDestroy(e);
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        if (d_log) cudaFree(d_log);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) logs[0].h})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        basalt::log::error("basalt mistral5", "experts off the card: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // On the doorbell's thread: the pool computes the layer's pairs off the card, each expert's rows in jobs of up to
    // cpu::MAXT, into the mapped rows of their pairs.
    void run(int layer, int rows, bool peer_only) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        // the second card's pairs first: it computes them from the same rows while the pool does the RAM ones
        core::PeerExperts* peer = tier->peer_for(layer);
        bool peer_on = false;
        if (peer) {
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                kind[p] = e >= 0 && e < n_expert && on_peer[base + e] ? 2 : 0;
                peer_on = peer_on || kind[p] == 2;
            }
            std::string err;
            if (peer_on && !peer->launch_layout(layer, layout, x_m, ids_m, rows, k, kind.data(), err, out_m)) {
                fail("the second card: " + err);
                return;
            }
        }
        std::fill(job_of.begin(), job_of.end(), -1);
        std::fill(quant.begin(), quant.end(), 0);
        int nj = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p], r = p / k;
            if (peer_only || e < 0 || e >= n_expert || on_card[base + e] || on_peer[base + e]) continue;
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = blob[base + e];
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[(size_t) r] = 1;
        }
        const cpu::NativeFmt& f = tier->fmt(layer);
        for (int r = 0; r < rows; ++r)
            if (quant[(size_t) r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
        if (clock_on)
            for (int j = 0; j < nj; ++j) n_pairs += jobs[(size_t) j].nt, ++n_experts;
        if (nj > 0) {
            tier->pool()->start_split_multi_native(f, jobs.data(), nj);
            tier->pool()->finish_split_multi_native();
        }
        if (bell_clock && !peer_only) last_seen[(size_t) layer].nj = nj;
        std::string err;
        if (peer_on && !peer->finish(out_m, err)) fail("the second card: " + err);
    }

    void serve() {
        // Stay off the main device: switching away from it can block behind a launch waiting for our merge.
        if (auto* peer = tier->peer()) {
            if (const cudaError_t ce = cudaSetDevice(peer->device()); ce != cudaSuccess) {
                fail(std::string("selecting the peer: ") + cudaGetErrorString(ce));
                return;
            }
        }
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                const auto t0 = clock_on || bell_clock ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                run((int) (w >> 8 & 0xffu), (int) (w >> 16), (w & 2u) != 0);
                if (bell_clock) last_seen[w >> 8 & 0xffu].run_us = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - t0).count();
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                if (clock_on) {
                    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
                    if (const double g = ms(t0 - last_fin); g < 50.) gap_ms += g;   // longer: between requests
                    run_ms += ms(busy - t0), last_fin = busy;
                    if (++n_visits % 1000 == 0) {
                        basalt::log::info("basalt mistral5", "TIME CPU experts: %.3f ms per visit, card between them %.3f ms, %.2f pairs, %.2f experts per visit",
                                          run_ms / 1000, gap_ms / 1000, n_pairs / 1000., n_experts / 1000.);
                        run_ms = gap_ms = 0, n_pairs = n_experts = 0;
                    }
                }
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
                seen = wk;
                busy = now;
            }
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] {
                return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                       ring.load(std::memory_order_acquire) != 0;
            });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(nap_mu);
            nap_cv.notify_one();
        }
    }

    size_t tab_n() const { return (size_t) n_layers * n_expert; }

    // The tier's placement into the tables; false when an expert has no place at all.
    bool place(cudaStream_t stream, std::string& err, bool window = false) {
        static const int how = [] { const char* e = std::getenv("BASALT_KRATER_TABLE"); return e ? std::atoi(e) : 0; }();
        const bool all = how == 1;   // Krater: 1 every expert each time, as before; 2 the short way, checked against that
        const bool some = tier->places_moved(seen, moved) && tables && window && !pd && !all;
        bool changed = !tables;
        tables = false;   // a failed rebuild or upload must force a full write on retry
        const size_t n = some ? moved.size() : tab_n();
        for (size_t i = 0; i < n; ++i) {
            const size_t at = some ? (size_t) moved[i] : i;
            const int l = (int) (at / n_expert), e = (int) (at % n_expert);
            const size_t base = at - e;
            {
                const core::ExpertTier::Source s = tier->locate(l, e);
                unsigned long long t = 0;
                const uint8_t* hb = nullptr;
                if (s.dev) t = (unsigned long long) s.dev;
                else if (!s.peer && !(hb = tier->host_blob(l, e))) {
                    err = "mistral5: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                    return false;
                }
                changed = changed || h_tab[base + e] != t;
                if (pd) pd->set(l, e, s.dev ? nullptr : s.peer);
                h_tab[base + e] = t;
                on_card[base + e] = t != 0;
                on_peer[base + e] = !s.dev && s.peer;
                const unsigned long long r = on_peer[base + e] ? 0 : 1;
                changed = changed || h_tab[tab_n() + base + e] != r;
                h_tab[tab_n() + base + e] = r;
                blob[base + e] = hb;
            }
        }
        if (how == 2) {
            static long long looks = 0, shorts = 0, moves = 0, wrong = 0;
            ++looks, shorts += some, moves += some ? (long long) n : 0;
            for (size_t i = 0; i < tab_n(); ++i) {
                const int l = (int) (i / n_expert), e = (int) (i % n_expert);
                const core::ExpertTier::Source s = tier->locate(l, e);
                if (h_tab[i] != (unsigned long long) s.dev || on_card[i] != (s.dev != nullptr) || (!s.dev && blob[i] != tier->host_blob(l, e))) ++wrong;
            }
            if (looks % 1000 == 0) basalt::log::info("basalt mistral5", "expert tables: %lld looks, %lld short, %lld places moved in them, %lld wrong", looks, shorts, moves, wrong);
        }
        if (pd && !pd->push(stream, stream == nullptr, err)) return false;
        if (changed) {
            const cudaError_t ce = core::small_copy({{d_tab, h_tab, 2 * tab_n() * sizeof(unsigned long long)}}, stream);
            if (ce != cudaSuccess) {
                err = std::string("mistral5: expert tables: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        tables = true;
        return true;
    }

    // The copies the window before carried land and the tables take them.
    bool ready(cudaStream_t stream, std::string& err, bool window = false) {
        tier->settle();
        return place(stream, err, window);
    }

    // A pending window's choices through the tier's lookups and promotions (their copies wait for the next window's merges,
    // issue_copies). `settled`: of a window whose sessions said which rows they kept, those alone
    // (BASALT_KRATER_LEARN=1; before Krater every row, the refused drafts' too).
    bool learn(Log& log, std::string& err) {
        if (log.rows <= 0) return true;
        static const bool kept_only = [] { const char* e = std::getenv("BASALT_KRATER_LEARN"); return e && e[0] == '1'; }();
        const bool some = kept_only && std::find(log.kept.begin(), log.kept.end(), (uint8_t) 1) != log.kept.end();
        // Consecutive prompt windows need not sync between launches. Wait only for the preceding read-back.
        const core::window_sync::HostSpin timed;
        if (const cudaError_t ce = log.there.wait(stream); ce != cudaSuccess) {
            err = std::string("choice log fence: ") + cudaGetErrorString(ce);
            return false;
        }
        const int n = log.rows * k;
        tier->begin_token(log.rows);
        for (int l = 0; l < learn_layers; ++l) {   // the MTP block's experts move with the main layers' only
            const int32_t* ids = log.h + (size_t) l * pairs;
            int nu = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                if (e < 0 || (some && !log.kept[(size_t) (i / k)])) continue;
                bool seen = false;
                for (int j = 0; j < nu && !seen; ++j) seen = uniq[j] == e;
                if (!seen) uniq[nu++] = e;
            }
            if (nu == 0) continue;
            core::ExpertTier::Lookup lk;
            if (!tier->lookup(l, uniq.data(), nu, lk, err)) return false;
            if (!held) tier->promote(l, lk);
        }
        log.rows = 0;
        return true;
    }
};

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;
bool TierExperts::down_by_cols() const { return impl_->layout.down_by_cols; }

std::unique_ptr<TierExperts> TierExperts::make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, std::string& err) {
    const Geometry& g = m.geo();
    const int n_layers = (int) m.pack().experts.size();
    const int rows_cap = m.window_rows();
    if (rows_cap < kRows || rows_cap > kBatchCap || g.n_used > 16 || n_layers > 0xff + 1) {
        err = "mistral5: the experts off the card do not fit this geometry";
        return nullptr;
    }
    std::unique_ptr<TierExperts> out(new TierExperts());
    Impl& p = *out->impl_;
    p.tier = &tier;
    p.n_layers = n_layers;
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_latent;
    p.rows_cap = rows_cap;
    p.pairs = rows_cap * g.n_used;
    p.quant.assign((size_t) rows_cap, 0);
    for (Impl::Log& l : p.logs) l.kept.assign((size_t) rows_cap, 0);
    p.before.assign((size_t) p.pairs, 0);
    p.kind.assign((size_t) p.pairs, 0);
    p.uniq.assign((size_t) p.pairs, 0);
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.on_card.assign(tab_n, 0);
    p.on_peer.assign(tab_n, 0);
    p.layout = kernels::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
    kernels::native_expert_gateless(p.layout, g.clamp);
    p.layout.down_by_cols = tier.down_by_cols();
    p.blob.assign(tab_n, nullptr);
    p.jobs.resize((size_t) p.pairs);
    p.job_of.assign((size_t) g.n_expert, -1);
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) rows_cap * cpu::kNativeActBytes, 64);
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (!p.acts || cudaMalloc(&p.d_tab, 2 * tab_n * sizeof(unsigned long long)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_tab, 2 * tab_n * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&p.d_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.logs[0].h, 2 * (size_t) p.n_layers * p.pairs * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(MoeBell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) rows_cap * p.width * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, (size_t) p.pairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess || !(p.out_m = rows) ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess ||
        cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess || cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "mistral5: cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    p.logs[1].h = p.logs[0].h + (size_t) p.n_layers * p.pairs;
    // RAM promotions can wait for several merges, saving external event nodes in the graph.
    // Keep the peer refill and doorbell order unchanged, with a release at every layer.
    p.learn_layers = g.n_moe;
    if (p.bell_clock) {
        p.last_seen.resize((size_t) p.n_layers), p.by_layer.resize((size_t) p.n_layers), p.by_nj.resize(16);
        if (cudaMalloc(&p.waited, (size_t) p.n_layers * 4) != cudaSuccess) p.waited = nullptr;
        else cudaMemset(p.waited, 0, (size_t) p.n_layers * 4);
    }
    p.layers_per_event = tier.peers().empty() ? 4 : 1;
    if (const char* e = std::getenv("BASALT_KRATER_GROUP"); e && tier.peers().empty()) p.layers_per_event = std::max(1, std::atoi(e));
    p.done_ev.assign((size_t) ((p.learn_layers + p.layers_per_event - 1) / p.layers_per_event), nullptr);
    for (cudaEvent_t& e : p.done_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the experts' events";
            return nullptr;
        }
    std::memset(p.h_tab, 0, 2 * tab_n * sizeof(unsigned long long));
    *p.bell = MoeBell{};
    tier.settle();
    if (!tier.peers().empty()) {
        std::string why;
        p.pd = PeerDirect::make(tier, g, why);
        if (!p.pd) basalt::log::warn("basalt mistral5", "peer exchange through the host: %s", why.c_str());
    }
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = "mistral5: cannot write the expert tables";
        return nullptr;
    }
    // the hand-off stays up even with every expert on the card: SLEEP gives the card's copies back
    p.off = true;
    if (p.off) {
        p.server = std::thread([&p] { p.serve(); });
        basalt::log::info("basalt mistral5", "experts: the card's from its tables, the others through the doorbell (%d pool workers%s)",
                          tier.pool()->workers(), tier.peer() ? ", beside the second card's" : "");
    }
    return out;
}

bool TierExperts::off_card() const { return impl_->off; }
const unsigned long long* TierExperts::tab(int l) const { return impl_->d_tab + (size_t) l * impl_->n_expert; }

int32_t* TierExperts::choices(int l) const { return impl_->d_log + (size_t) l * impl_->pairs; }

bool TierExperts::begin_window(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    p.wake();
    return p.ready(stream, err, true);
}

bool TierExperts::launch_peers(int rows, std::string& err) {
    Impl& p = *impl_;
    if (!p.pd || rows > kPeerRows) return true;
    if (failed(err) || !p.pd->post(rows, err)) return false;   // queued by a thread of its own while this one launches the window
    p.direct_on = true;
    return true;
}

void TierExperts::peer_send(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    if (p.direct_on && l < p.pd->layers()) mistral5::peer_send(p.pd->link(l), ids, x, rows, p.k, p.width, stream);
}

void TierExperts::ring(int l, int rows, const float* x, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(choices(l), rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream, false,
             p.direct_on && l < p.pd->layers() ? p.pd->link(l).has : nullptr);
}

bool TierExperts::peer() const { return impl_->tier->peer() != nullptr; }

void TierExperts::ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev,
             p.seq, stream, /*peer_only=*/true);
}

void TierExperts::bell_window(cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.waited) return;
    std::vector<uint32_t> w((size_t) p.n_layers);
    if (core::device_copy(w.data(), p.waited, w.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    cudaMemsetAsync(p.waited, 0, w.size() * 4, stream);   // in the window's own order: from the null stream it landed inside the next window
    for (int l = 0; l < p.learn_layers; ++l) {
        if (w[(size_t) l] == 0) p.last_seen[(size_t) l] = {};
        const Impl::Seen s = p.last_seen[(size_t) l];
        const double v[4] = {1., (double) s.nj, s.run_us, w[(size_t) l] * 0.01};
        for (int i = 0; i < 4; ++i) p.by_layer[(size_t) l][i] += v[i], p.by_nj[(size_t) std::min(s.nj, 15)][i] += v[i];
    }
    if (++p.bell_windows % 1000) return;
    double sum = 0., run = 0.;
    std::string a, b;
    char t[96];
    for (int l = 0; l < p.learn_layers; ++l) {
        const auto& x = p.by_layer[(size_t) l];
        sum += x[3] / x[0], run += x[2] / x[0];
        std::snprintf(t, sizeof t, " %d:%.1f/%.0f/%.0f", l, x[1] / x[0], x[2] / x[0], x[3] / x[0]), a += t;
    }
    for (int j = 0; j < 16; ++j)
        if (const auto& x = p.by_nj[(size_t) j]; x[0] > 0.)
            std::snprintf(t, sizeof t, " %d: %.1f %% %.0f/%.0f us |", j, 100. * x[0] / (1000. * p.learn_layers), x[2] / x[0], x[3] / x[0]), b += t;
    basalt::log::info("basalt mistral5", "BELL per window: card waits %.3f ms, CPU computes %.3f ms | layer:experts/compute/wait us%s", sum / 1000., run / 1000., a.c_str());
    basalt::log::info("basalt mistral5", "BELL by number of experts (share, compute/wait):%s", b.c_str());
    for (auto& x : p.by_layer) x = {};
    for (auto& x : p.by_nj) x = {};
}

void TierExperts::merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
}

void TierExperts::merge(int l, int rows, float* out, cudaStream_t stream, const void* warm,
                        size_t warm_bytes) {
    Impl& p = *impl_;
    moe_merge(choices(l), rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream, warm, warm_bytes,
              p.direct_on && l < p.pd->layers() ? p.pd->link(l) : PeerLink{}, p.waited ? p.waited + l : nullptr);
    if (auto& z = core::KraterTime::get(); z.fine()) {
        static const bool per_layer = std::getenv("BASALT_KRATER_LAYERS") != nullptr;   // measuring: the merge by layer
        static const std::vector<std::string> names = [] {
            std::vector<std::string> v;
            for (int i = 0; i < 256; ++i) v.push_back("m layer " + std::to_string(i));
            return v;
        }();
        z.event(per_layer ? names[(size_t) l].c_str() : "f merge kernel", stream);
    }
    if ((l + 1) % p.layers_per_event && l + 1 < p.learn_layers) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
    const cudaEvent_t done = p.done_ev[(size_t) (l / p.layers_per_event)];
    if (const cudaError_t ce = cudaEventRecordWithFlags(done, stream,
                                                       cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
        ce != cudaSuccess)
        p.fail(std::string("merge event: ") + cudaGetErrorString(ce));
}

void TierExperts::issue_copies() {
    Impl& p = *impl_;
    if (!p.off) return;
    // the window before's choices, read while this window runs (its own log lands after its kernels, end_window)
    if (std::string err; !p.learn(p.logs[p.newest ^ 1], err)) p.fail(err);
    for (int l = 0; l < p.learn_layers; ++l)
        p.tier->issue_after(l, p.done_ev[(size_t) (l / p.layers_per_event)]);
}

void TierExperts::end_window(int rows, cudaStream_t stream, bool send) {
    Impl& p = *impl_;
    if (!p.off) return;
    if (std::string err; !p.learn(p.logs[p.newest ^ 1], err)) p.fail(err);   // none is left unless a window failed
    p.newest ^= 1;
    Impl::Log& log = p.logs[p.newest];
    log.rows = rows;
    if (p.direct_on) {
        if (std::string e; !p.pd->settle(e)) p.fail(e);
        p.pd->end(stream);
        p.direct_on = false;
    }
    std::fill(log.kept.begin(), log.kept.end(), (uint8_t) 0);
    if (const cudaError_t ce = core::small_copy({{log.h, p.d_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t)}}, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
    p.stream = stream;
    log.there.mark(stream, send);   // the Windows driver holds launches back until it is asked: the doorbell needs them running
}

void TierExperts::settle_rows(int row0, int kept) {
    Impl& p = *impl_;
    Impl::Log& log = p.logs[p.newest];
    if (!p.off || log.rows <= 0) return;
    for (int r = row0; r < row0 + kept && r < log.rows; ++r) log.kept[(size_t) r] = 1;
}

bool TierExperts::prompt_begin(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    p.stream = stream;
    return p.ready(stream, err) && p.learn(p.logs[p.newest ^ 1], err) && p.learn(p.logs[p.newest], err);
}

void TierExperts::hold_places(bool on) { impl_->held = on; }

bool TierExperts::failed(std::string& err) const {
    if (impl_->pd) {
        if (const int word = impl_->pd->lost(); word != 0) {
            const int layer = (word >> 8) - 1;   // the wait's number in the low byte, its layer plus one above it
            err = "mistral5: a wait for the second card gave up (wait " + std::to_string(word & 255) +
                  (layer >= 0 ? ", layer " + std::to_string(layer) : std::string()) + ")";
            return true;
        }
    }
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: experts off the card: " + impl_->error;
    return true;
}

}  // namespace basalt::models::mistral5
