// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry
// reads the next token's embedding and the model's final state there) and its chain of drafts after an anchor.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/krater_time.hpp"
#include "basalt/core/krater_round.hpp"
#include "basalt/core/small_copy.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/gpu/stream_fork.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {
// Krater: the drafts are drawn from the draft head at this part of the reply's temperature and verified against their
// probabilities (0: its argmax, kept where the row's own draw is the same), out of its best `BASALT_KRATER_DRAFT_TOPK` tokens.
float draw_scale() {
    static const float v = [] { const char* e = std::getenv("BASALT_KRATER_DRAFT_TEMP"); return e ? (float) std::atof(e) : 0.6f; }();
    return v;
}
int draw_k() {
    static const int v = [] { const char* e = std::getenv("BASALT_KRATER_DRAFT_TOPK"); return e ? std::clamp(std::atoi(e), 1, bk::kScreenDrawK) : 8; }();
    return v;
}
std::FILE* pq_file() {
    static std::FILE* const f = [] { const char* e = std::getenv("BASALT_KRATER_PQ"); return e ? std::fopen(e, "wb") : nullptr; }();
    return f;
}
}  // namespace

// To measure: each verified row's target probabilities at the draft head's rescored tokens:
// position, step, rows, the row's pick, the draft; the stated chance, the target's largest probability; 64 ids, logits, p.
void Session::record_pq(const model::DecodeRequest& r) {
    std::FILE* const f = pq_file();
    if (f == nullptr || !r.row_tokens || ds_.pos != r.pos || ds_.n_made < 1 || ds_.anchor != r.tokens[0] || !full_head(true)) return;
    const int V = g_.n_vocab, n = std::min(r.n_tokens, ds_.n_made);
    std::vector<bk::ScreenCands> c((size_t) n);
    std::vector<float> l((size_t) V);
    if (core::device_copy(c.data(), ds_.cands, (size_t) n * sizeof(bk::ScreenCands), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    for (int t = 0; t < n; ++t) {
        if (t > 0 && r.tokens[t] != ds_.made[t - 1]) return;
        if (core::device_copy(l.data(), logits_ + (size_t) t * V, (size_t) V * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return;
        const float T = sampling_.greedy || sampling_.temperature <= 0.0f ? 1.0f : sampling_.temperature;
        const float most = *std::max_element(l.begin(), l.end());
        double sum = 0.0;
        for (float& x : l) x = std::exp((x - most) / T), x = x < sampling_.min_p ? 0.0f : x, sum += x;
        const int32_t h[5] = {(int32_t) (r.pos + t), t, r.n_tokens, r.row_tokens[t], ds_.made[t]};
        const float v[2] = {ds_.subset ? ds_.lp_h[(size_t) t * bk::kLogprobStride] : std::exp(ds_.lp_h[(size_t) t * bk::kLogprobStride]), (float) (1.0 / sum)};
        float p[bk::kScreenCands];
        for (int i = 0; i < bk::kScreenCands; ++i) p[i] = c[(size_t) t].id[i] >= 0 ? (float) (l[(size_t) c[(size_t) t].id[i]] / sum) : 0.0f;
        std::fwrite(h, 4, 5, f), std::fwrite(v, 4, 2, f), std::fwrite(&c[(size_t) t], sizeof(bk::ScreenCands), 1, f), std::fwrite(p, 4, bk::kScreenCands, f);
    }
    std::fflush(f);
}

// Krater: the states a fused MTP block reads (Geometry::mtp_fuse): out[r] = h[r] + fuse . [tap 0 | tap 1 | rms(h[r])], the taps
// as body() kept them behind the rows' streams. `out` may be `h`.
void Session::fuse_rows(Work& w, const float* h, int rows, float* out) {
    const int E = g_.n_embd, most = prompt_rows(rows) ? w.R / 2 : rows;   // a chunk's shared scratch holds 2 E a row
    const uint16_t* taps = (const uint16_t*) (w.streams + (size_t) w.R * kStreams * E);
    for (int r0 = 0; r0 < rows; r0 += most) {
        const int n = std::min(most, rows - r0);
        const float* hr = h + (size_t) r0 * E;
        tap_concat(taps + (size_t) r0 * 2 * E, hr, g_.rms_eps, n, E, w.proj, stream_);
        mx8(w, m_.mtp()->fuse, w.proj, n, w.xf);
        add(hr, w.xf, out + (size_t) r0 * E, (int64_t) n * E, stream_);
    }
}

// The MTP caches of positions pos0 .. pos0 + rows: row i reads the embedding of next[i] and the final state h[i].
bool Session::mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err) {
    const MtpWeights& mt = *m_.mtp();
    const int E = g_.n_embd;
    const bool chunk = &w != &w_;
    for (int r0 = 0; r0 < rows; r0 += w.R) {
        const int n = std::min(w.R, rows - r0);
        if (chunk) prompt_->stage(next + r0, n, pos0 + r0, stream_);
        else stage(w, next + r0, n, pos0 + r0);
        embed_rows(m_.embedding(), w.io, n, E, w.xr, stream_);
        mtp_concat(w.xr, h + (size_t) r0 * E, mt.enorm, mt.hnorm, g_.rms_eps, n, E, w.proj, stream_);   // proj: 2 E a row and more
        mx8(w, mt.eh, w.proj, n, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, n, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, n, w.io + w.R, true);
    }
    return check(err);
}

// The chain of `n` drafts of `rows` slots, a row each (the segments segs_ name, launches only), on the batch window's scratch:
// draft_chain's steps on the window kernels, each slot's attention on its own MTP cache.
void Session::draft_rows(int rows, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    BatchScratch& b = m_.batch();
    Work& w = b.w;
    const int E = g_.n_embd, S = m_.batch_rows();
    const float eps = g_.rms_eps;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = b.dr.io + (size_t) j * S;
        const int32_t* tok = b.dr.io + (size_t) (kMaxDrafts + j) * S;
        int32_t* pick = b.dr.io + (size_t) (kMaxDrafts + 1 + j) * S;
        embed_rows(m_.embedding(), tok, rows, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? b.dr.hin : w.hn, mt.enorm, mt.hnorm, eps, rows, E, b.dr.cat, stream_);
        mx8(w, mt.eh, b.dr.cat, rows, b.dr.x);
        bk::rms_norm_rows(b.dr.x, mt.moe.norm, rows, E, eps, w.xr, stream_);
        bk::rms_norm_rows(b.dr.x, mt.attn_norm, rows, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, rows, pos, keys, w.upd, false, kMtpState);
        add(b.dr.x, w.upd, b.dr.res, (int64_t) rows * E, stream_);
        bk::rms_norm_rows(b.dr.res, mt.ffn_norm, rows, E, eps, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, rows, w.upd);
        moe(w, mt.moe, w.xr, rows, false, w.routed);
        add(w.routed, w.upd, w.upd, (int64_t) rows * E, stream_);
        add(w.upd, b.dr.res, w.upd, (int64_t) rows * E, stream_);
        bk::rms_norm_rows(w.upd, mt.norm, rows, E, eps, w.hn, stream_);
        const Mx8& head = m_.batch_draft_head();
        mx8(w, head, w.hn, rows, b.logits);
        float* lp = b.dr.lp + (size_t) j * S * bk::kLogprobStride;   // a subset's probabilities side by side
        if (m_.batch_draft_map() && bk::sample_greedy_top_prob(b.logits, rows, (int) head.rows, m_.batch_draft_map(), pick, lp, stream_))
            continue;
        if (m_.batch_draft_map()) throw std::runtime_error("the draft head's pick needs thread-block clusters");
        bk::sample_tokens(b.logits, rows, (int) head.rows, nullptr, 0, greedy, pick, stream_);
        bk::row_logprobs(b.logits, rows, (int) head.rows, pick, 0, lp, b.dr.lp_scr, stream_);
    }
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                   int count) {
    if (count <= 1 || !m_.mtp() || m_.batch_rows() < count) return model::ModelSession::draft_batch(peers, anchors, pos, n, count);
    BatchScratch& b = m_.batch();
    const int S = m_.batch_rows();
    std::vector<Session*> on;
    std::vector<int> at;   // the peers' indices
    int most = 0;
    for (int i = 0; i < count; ++i) {
        Session* s = static_cast<Session*>(peers[i]);
        int k = n[i];
        if (model::Result r = s->draft_ready(pos[i], k); !r.ok()) return r;
        if (k == 0) continue;
        m_.draft_ctx(nullptr, 0, anchors[i], stream_);
        s->ds_.pending = k, s->ds_.subset = m_.batch_draft_map() != nullptr;
        on.push_back(s), at.push_back(i);
        most = std::max(most, k);
    }
    // a row of fewer drafts runs the chain's later steps too, its keys at positions its cells must back
    for (size_t r = 0; r < on.size();) {
        const int i = at[r];
        if (on[r]->ds_.pending == most || (pos[i] + most <= m_.context() && on[r]->ensured(pos[i] + most).ok())) {
            ++r;
            continue;
        }
        on[r]->ds_.pending = 0;
        on.erase(on.begin() + (std::ptrdiff_t) r), at.erase(at.begin() + (std::ptrdiff_t) r);
    }
    int64_t most_keys = 1;
    for (size_t r = 0; r < on.size(); ++r) {
        const int i = at[r];
        for (int j = 0; j < kMaxDrafts; ++j) b.dr.io_h[(size_t) j * S + r] = (int32_t) (pos[i] - 1 + j);
        b.dr.io_h[(size_t) kMaxDrafts * S + r] = anchors[i];
        cudaMemcpyAsync(b.dr.hin + r * (size_t) g_.n_embd, on[r]->h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        const int64_t sg_keys = on[r]->keys_of(pos[i] + most - 2);
        most_keys = std::max(most_keys, sg_keys);
        segs_.push_back({on[r], (int) r, 1, pos[i], sg_keys});
    }
    if (on.empty()) return {};
    const int rows = (int) on.size();
    std::string err;
    const auto fail = [&](const std::string& e) {
        segs_.clear();
        for (Session* s : on) s->ds_.pending = 0;
        return model::Result{model::Status::Error, "mistral5: the drafter: " + e};
    };
    cudaMemcpyAsync(b.dr.io, b.dr.io_h, (size_t) (kMaxDrafts + 1) * S * 4, cudaMemcpyHostToDevice, stream_);
    const int slot = (int) (b.stage_n++ % kStage);   // the MTP caches' row table, staged as a window's
    core::window_sync::host_sync(b.stage_ev[slot]);
    stage_row_kv(slot, true);
    cudaEventRecord(b.stage_ev[slot], stream_);
    if (!m_.experts()->begin_window(stream_, err)) return fail(err);
    try {
        const bk::PdlScope pdl(true, true);
        draft_rows(rows, most, most_keys);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    segs_.clear();
    for (int r = 0; r < rows; ++r) {   // each slot's picks and their log probabilities, read by its draft_end
        Drafts& d = on[(size_t) r]->ds_;
        cudaMemcpy2DAsync(d.io_h + kMaxDrafts + 1, 4, b.dr.io + (size_t) (kMaxDrafts + 1) * S + r, (size_t) S * 4, 4,
                          (size_t) d.pending, cudaMemcpyDeviceToHost, stream_);
        cudaMemcpy2DAsync(d.lp_h, bk::kLogprobStride * 4, b.dr.lp + (size_t) r * (m_.batch_draft_map() ? 1 : bk::kLogprobStride),
                          (size_t) S * bk::kLogprobStride * 4, bk::kLogprobStride * 4, (size_t) d.pending, cudaMemcpyDeviceToHost,
                          stream_);
    }
    return {};
}

// Drafts `from` .. `to` of a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state (the
// model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_chain(int from, int to, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    for (int j = from; j < to; ++j) {
        const int32_t* pos = ds_.io + j;
        const int32_t* tok = ds_.io + kMaxDrafts + j;
        core::KraterTime::get().event("D between", stream_);
        embed_rows(m_.embedding(), tok, 1, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? ds_.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds_.cat, stream_);
        mx8(w, mt.eh, ds_.cat, 1, ds_.x);
        bk::rms_norm_rows(ds_.x, mt.moe.norm, 1, E, eps, w.xr, stream_);
        core::KraterTime::get().event("D input", stream_);
        // the routed experts read the block's input before its mixer: they run on the side stream beside the attention and
        // the shared expert (as a window's blocks)
        const bool fork = basalt::gpu::stream_forks_pay();
        if (fork) {
            cudaEventRecord(fork_ev_, stream_);
            cudaStreamWaitEvent(side_, fork_ev_, 0);
            std::swap(stream_, side_);
        }
        moe_start(w, mt.moe, w.xr, 1, false);   // the experts on the card: no wait on the host's
        if (fork) {
            std::swap(stream_, side_);
            cudaEventRecord(join_ev_, side_);
        }
        bk::rms_norm_rows(ds_.x, mt.attn_norm, 1, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, 1, pos, keys, w.upd);
        add(ds_.x, w.upd, ds_.res, E, stream_);
        bk::rms_norm_rows(ds_.res, mt.ffn_norm, 1, E, eps, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, 1, w.upd);
        if (fork) cudaStreamWaitEvent(stream_, join_ev_, 0);
        moe_finish(w, mt.moe, 1, false, w.routed);
        add(w.routed, w.upd, w.upd, E, stream_);
        add(w.upd, ds_.res, w.upd, E, stream_);
        bk::rms_norm_rows(w.upd, mt.norm, 1, E, eps, w.hn, stream_);
        // the draft head through its 2-bit copy: the pick (its token through the draft map), its probability with the
        // map (as sample_greedy_top_prob leaves it), else its log probability (as row_logprobs)
        core::KraterTime::get().event("D experts rest", stream_);
        const Mx8& head = m_.draft_head();
        float* lp = ds_.lp + (size_t) j * bk::kLogprobStride;
        bk::native_quantize_q8_1(w.hn, w.xq, E, 1, stream_);
        bk::mx_screen_top1(m_.head_screen(), head.w, w.xq, E, head.rows, m_.draft_map(), ds_.screen, ds_.io + kMaxDrafts + 1 + j,
                           m_.draft_map() ? lp : nullptr, m_.draft_map() ? nullptr : lp, stream_);
        // the stated chance stays the argmax's, known before the draw: a window's length may follow it (window_drawn)
        if (draw_scale() > 0.0f || pq_file() != nullptr)
            bk::mx_screen_draw(ds_.screen, head.rows, m_.draft_map(), ds_.how, j, ds_.io + kMaxDrafts + 1 + j,
                               ds_.q_ids + (size_t) j * bk::kScreenDrawK, ds_.q_p + (size_t) j * bk::kScreenDrawK,
                               pq_file() != nullptr ? ds_.cands + j : nullptr, stream_);
        core::KraterTime::get().event("D head", stream_);
    }
}

model::Result Session::draft_ready(int64_t pos, int& n) {
    ds_.pending = 0, ds_.n_made = 0, ds_.pos = -1, ds_.drawn = false;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    n = std::min({n, m_.drafts(), kMaxDrafts});
    if (n < 1 || pos < 1 || pos + n > m_.context() || !ensured(pos + n).ok()) {   // unbacked: no drafts
        n = 0;
        return {};
    }
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (stale_ || !settle(pos, err) || mtp_next_ != pos - 1) n = 0;   // the next window reports what is wrong; no state for
    return {};                                                        // the row before the anchor
}

// The server asks for as many drafts as the last window had rows (at least 2): those launch at once, and draft_end adds
// later ones up to the model's most while they pay, so a sure spot need not wait a round for its long window.
model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    core::KraterRound::get().at(1, "server before draft");
    const int asked = n;
    n = n > 0 ? m_.drafts() : 0;
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) return r;
    std::string err;
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    // the settings of the reply's last pick: its first chain after another reply's may still have that one's, which costs
    // acceptance only (a window attaches the proposal the chain really used)
    ds_.drawn = draw_scale() > 0.0f && sampling_.draw_drafts && !sampling_.greedy && sampling_.temperature > 0.0f;
    ds_.pos = pos, ds_.anchor = anchor;
    *ds_.how_h = {ds_.drawn ? sampling_.temperature * draw_scale() : 0.0f, ds_.drawn ? draw_k() : 1, sampling_.seed, (uint64_t) pos};
    m_.draft_ctx(nullptr, 0, anchor, stream_);
    core::small_copy({{ds_.how, ds_.how_h, sizeof(bk::ScreenDraw)}, {ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4},
                      {ds_.hin, h_last_, (size_t) g_.n_embd * 4}}, stream_);
    if (!m_.experts()->begin_window(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    ds_.keys = keys_of(pos + n - 2);
    ds_.want = n;
    static const int first = [] {   // Krater: the drafts launched at once; draft_end launches the later ones one by one
        const char* e = std::getenv("BASALT_KRATER_FIRST");
        return e ? std::max(1, std::atoi(e)) : 3;
    }();
    core::KraterTime::get().event("L window to draft", stream_);
    core::KraterRound::get().at(2, "prepare draft");
    if (!draft_steps(0, std::min({n, asked, first}), err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    core::KraterTime::get().event("D whole draft", stream_);
    core::KraterRound::get().at(3, "start draft");
    return {};
}

// Launches drafts from .. to of the chain (its graph once its shape has run) and the copies of their picks.
bool Session::draft_steps(int from, int to, std::string& err) {
    const uint64_t key = ((uint64_t) ds_.keys << 8) | (uint64_t) (from << 4) | (uint64_t) to;
    try {
        const bk::PdlScope pdl(true, true);
        auto it = ds_.graphs.find(key);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(stream_, err)) return false;
        } else if (ds_.direct.insert(key).second) {
            draft_chain(from, to, ds_.keys);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return false;
            draft_chain(from, to, ds_.keys);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return false;
            ds_.graphs.emplace(key, std::move(gr));
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const size_t n = (size_t) (to - from), at = (size_t) (kMaxDrafts + 1 + from), lp = (size_t) from * bk::kLogprobStride;
    core::small_copy({{ds_.io_h + at, ds_.io + at, n * 4}, {ds_.lp_h + lp, ds_.lp + lp, n * bk::kLogprobStride * 4}}, stream_);
    draft_wait_.mark(stream_);
    ds_.pending = to, ds_.subset = m_.draft_map() != nullptr;
    return true;
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    core::KraterRound::get().at(4, "server in draft");
    if (polled(draft_wait_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    std::string err;
    if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    const int most = std::min(std::max(ds_.want, ds_.pending), max_n);
    for (;;) {
        for (const int upto = std::min(ds_.pending, max_n); n < upto; ++n) {
            ids[n] = ds_.io_h[kMaxDrafts + 1 + n];
            const float v = ds_.lp_h[(size_t) n * bk::kLogprobStride];
            conf[n] = ds_.subset ? v : std::exp(v);   // a subset's probability, else a log probability
        }
        if (n >= most || !need) break;
        conf[n] = 0.95f;   // the next draft pays only if a window would verify it were it a sure one
        if (!need(conf, n, most)) break;
        if (!draft_steps(n, n + 1, err) || polled(draft_wait_) != cudaSuccess)
            return {model::Status::Error, "mistral5: the drafter: " + (err.empty() ? std::string("a later draft failed") : err)};
    }
    std::copy(ids, ids + std::min(n, kMaxDrafts), ds_.made);
    ds_.n_made = std::min(n, kMaxDrafts);
    ds_.pending = ds_.want = 0;
    core::KraterRound::get().at(5, "wait for draft");
    return {};
}

}  // namespace basalt::models::mistral5
