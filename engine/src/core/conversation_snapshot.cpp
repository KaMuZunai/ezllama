#include "strata/core/conversation_snapshot.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "conversation_checked.hpp"
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
struct Layout {
    int format;
    int64_t cells, pooled_rows, page_size;
    size_t data, scales, pooled, value_data, value_scales;
};

bool valid_extent(const QsaState& st, int64_t upto, std::string& error) {
    const int64_t page = strata::kernels::qsa_real_shapes().page_size;
    if (upto < 0 || upto > st.max_cells || upto > std::numeric_limits<int64_t>::max() - (page - 1)) {
        error = "conversation snapshot: invalid K/V extent";
        return false;
    }
    return true;
}

bool layout(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, Layout& l, std::string& error) {
    if (!valid_extent(st, upto, error)) return false;
    if (st.kv_hybrid && (st.kv_mode != 0 || st.kv_q4 || st.kv_int8)) {
        error = "conversation snapshot: hybrid K8V4 requires an identity layout and distinct format flags";
        return false;
    }
    const auto s = strata::kernels::qsa_real_shapes();
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    if (g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim > INT32_MAX || g.idx_key_dim <= 0 ||
        (st.kv_q4 && g.head_dim % 32) || (int8_keys && !st.kv_q4 && g.head_dim % 64)) {
        error = "conversation snapshot: invalid K/V geometry";
        return false;
    }
    const int64_t cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const size_t per = st.kv_q4 ? (size_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                              : (size_t) g.head_dim * (int8_keys ? 1 : 2);
    // Include the moving spare row, not only completed blocks. The checkpoint
    // restore reconstructs that row when rewinding to an earlier prefix.
    const int64_t pooled = index && upto > 0 ? upto / s.idx_block + 1 : 0;
    // Format 3 identifies snapshot K8V4 only; never pass it to the block movers.  Rotated INT8 K/V (#293,
    // STRATA_KV_ROT=1) is another format too (+16): its bytes mean nothing to a state that does not rotate, so a
    // snapshot or prompt checkpoint taken with the rotation never restores into one without it, nor the reverse.
    // (Q4_0 is always rotated: nothing to tell apart; without the rotation the format is the one it always was.)
    const int rotated = st.kv_rot && !st.kv_q4 && !st.kv_hybrid ? 16 : 0;
    l = {(st.kv_hybrid ? 3 : qsa_kv_format(st)) + rotated, cells, pooled, s.page_size, 0, 0, 0, 0, 0};
    using conversation_detail::product;
    if (!product(l.data, {(uint64_t) cells, (uint64_t) g.n_head_kv, per}) ||
        !product(l.scales, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                           int8_keys && !st.kv_q4 ? (uint64_t) (g.head_dim / 64) * 2 : 0}) ||
        !product(l.pooled, {(uint64_t) pooled, (uint64_t) g.idx_key_dim, sizeof(float)})) {
        error = "conversation snapshot: K/V byte count overflow";
        return false;
    }
    l.value_data = l.data;
    l.value_scales = l.scales;
    if (st.kv_hybrid) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   (uint64_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)})) {
            error = "conversation snapshot: hybrid V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    }
    return true;
}

std::array<void*, 5> pools(const QsaState& st, bool resident = false) {
    const bool host = st.kv_mode != 0 && !resident;
    if (st.kv_hybrid) return {st.k_q, st.v_q4, st.k_scale, nullptr, st.idx_pooled};
    if (st.kv_q4)
        return {host ? st.host.k_q4 : st.k_q4, host ? st.host.v_q4 : st.v_q4, nullptr, nullptr, st.idx_pooled};
    if (st.kv_int8)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q : st.v_q,
                host ? st.host.k_scale : st.k_scale, host ? st.host.v_scale : st.v_scale, st.idx_pooled};
    return {host ? st.host.k_pool : st.k_pool, host ? st.host.v_pool : st.v_pool, nullptr, nullptr, st.idx_pooled};
}

bool valid(const QsaState& st, const Layout& l, int64_t upto, std::string& error) {
    if (upto < 0 || upto > st.max_cells || st.n_pages < 0 || l.cells / l.page_size > st.n_pages ||
        st.kv_mode < 0 || st.kv_mode > 2 || st.n_slots <= 0 ||
        (st.kv_mode == 0 && st.n_slots < st.n_pages) ||
        l.pooled_rows > st.idx_pooled_rows || (st.kv_mode != 0 && !st.host.present())) {
        error = "conversation snapshot: invalid K/V extent or missing authoritative host pool";
        return false;
    }
    if (st.kv_mode == 1) {
        const auto& m = st.map;
        if (m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !m.page_table || !m.slot_block ||
            !m.slot_stamp || !m.slot_ref || !m.ctl || !m.miss_block || !m.miss_slot) {
            error = "conversation snapshot: invalid streaming map";
            return false;
        }
    }
    if (st.kv_mode == 2 && (!st.page_table ||
        (st.kv_q4 ? !st.k_q4 || !st.v_q4 : st.kv_int8 ? !st.k_q || !st.v_q || !st.k_scale || !st.v_scale
                                                    : !st.k_pool || !st.v_pool))) {
        error = "conversation snapshot: invalid draft ring";
        return false;
    }
    return true;
}

// Large host-to-host copies on several threads.  A parked conversation or a batch slot's copy moves hundreds of
// megabytes to gigabytes of K/V between pinned pools and host vectors; one thread does about 2.5 GB/s of that (and
// every running request waits meanwhile).  The workers sleep between copies.
class CopyPool {
public:
    struct Range { uint8_t* dst; const uint8_t* src; size_t n; };
    static CopyPool& get() { static CopyPool pool; return pool; }
    void copy(uint8_t* dst, const uint8_t* src, size_t n) { copy_many({Range{dst, src, n}}); }
    // every range, cut into pieces the threads take in turn (a parked image's buffers are 16 MiB segments: one job
    // for all of them, or only a few threads would ever have work)
    void copy_many(const std::vector<Range>& ranges) {
        size_t total = 0;
        for (const Range& r : ranges) total += r.n;
        if (total < 2 * kChunk || workers_.empty()) {
            for (const Range& r : ranges) if (r.n) std::memcpy(r.dst, r.src, r.n);
            return;
        }
        std::lock_guard<std::mutex> one(job_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            pieces_.clear();
            for (const Range& r : ranges)
                for (size_t at = 0; at < r.n; at += kChunk)
                    pieces_.push_back(Range{r.dst + at, r.src + at, std::min(kChunk, r.n - at)});
            next_.store(0);
            done_ = 0;
            ++gen_;
        }
        cv_.notify_all();
        run();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return done_ == pieces_.size() && running_ == 0; });
    }
private:
    static constexpr size_t kChunk = 4u << 20;
    CopyPool() {
        int n = 12;
        if (const char* e = std::getenv("STRATA_COPY_THREADS")) n = std::atoi(e);
        const int hw = (int) std::thread::hardware_concurrency();
        if (hw > 0) n = std::min(n, std::max(1, hw / 2));
        for (int i = 1; i < n; ++i) workers_.emplace_back([this] { loop(); });
        for (auto& w : workers_) w.detach();
    }
    void run() {
        size_t did = 0;
        for (;;) {
            const size_t i = next_.fetch_add(1);
            if (i >= pieces_.size()) break;
            std::memcpy(pieces_[i].dst, pieces_[i].src, pieces_[i].n);
            ++did;
        }
        if (did) {
            std::lock_guard<std::mutex> lk(mu_);
            done_ += did;
        }
    }
    void loop() {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return gen_ != seen; });
            seen = gen_;
            ++running_;
            lk.unlock();
            run();
            lk.lock();
            --running_;
            done_cv_.notify_all();
        }
    }
    std::mutex job_mu_, mu_;
    std::condition_variable cv_, done_cv_;
    std::vector<std::thread> workers_;
    std::vector<Range> pieces_;   // written under mu_ while no worker runs (the last job waited for running_ == 0)
    size_t done_ = 0;
    std::atomic<size_t> next_{0};
    uint64_t gen_ = 0;
    int running_ = 0;
};

// the K/V pools `pools()` returns for this state are host memory the host can address (KV streaming and the draft
// ring: the authoritative copy is the pinned host pool)
bool host_pools(const QsaState& st) {
    static const bool off = std::getenv("STRATA_HOST_COPY") != nullptr && std::getenv("STRATA_HOST_COPY")[0] == '0';
    return !off && st.kv_mode != 0 && !st.kv_hybrid && qsa_kv_host_addressable();
}

bool transfer(void* dst, const void* src, size_t n, std::string& error) {
    if (!n) return true;
    if (!src || !dst) { error = "conversation snapshot: missing state buffer"; return false; }
    // Default handles both device allocations and device-mapped host pool aliases.
    const cudaError_t e = cudaMemcpy(dst, src, n, cudaMemcpyDefault);
    if (e == cudaSuccess) return true;
    error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
    return false;
}
} // namespace

bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                   int64_t upto, bool index, size_t& bytes, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> buffers = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    bytes = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const size_t n = buffers[i]->allocation_peak(sizes[i]);
        if (n == SIZE_MAX || !conversation_detail::add(bytes, n)) {
            error = "conversation snapshot: segmented K/V allocation overflow";
            return false;
        }
    }
    return true;
}

size_t conversation_kv_bytes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index) {
    size_t bytes = 0;
    std::string error;
    return conversation_kv_capture_bytes({}, st, g, upto, index, bytes, error) ? bytes : 0;
}

bool conversation_kv_save(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error,
                          int64_t unchanged_tokens, size_t* reused_bytes) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    if (unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells) {
        error = "conversation snapshot: invalid unchanged prefix";
        return false;
    }
    const int64_t whole_cells = (unchanged_tokens / l.page_size) * l.page_size;
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    const auto src = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<ConversationBuffer*,5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    std::vector<CopyPool::Range> ranges;
    for (size_t i = 0; i < dst.size(); ++i) {
        // Recopy the partial page and the indexer's moving spare row. Completed
        // pages/rows strictly before the first rewritten token remain identical.
        const size_t keep = i == 4 ? (index ? size_t(unchanged_tokens / strata::kernels::qsa_real_shapes().idx_block) * g.idx_key_dim * 4 : 0)
                                  : l.cells ? (sizes[i] / size_t(l.cells)) * size_t(whole_cells) : 0;
        if (keep > dst[i]->size()) { error = "conversation snapshot: missing reusable prefix"; return false; }
        dst[i]->resize(sizes[i], 0, false);   // every byte past `keep` is written just below
        const bool host = i < 4 && host_pools(st);
        if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                if (host && n && src[i]) { ranges.push_back({p, static_cast<const uint8_t*>(src[i]) + at, n}); return true; }
                return transfer(p, src[i] ? static_cast<const uint8_t*>(src[i]) + at : nullptr, n, error);
            })) return false;
        if (reused_bytes) *reused_bytes += keep;
    }
    CopyPool::get().copy_many(ranges);   // the host pools' parts, on the threads
    return true;
}

bool conversation_kv_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                              int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (image.format != l.format || image.cells != l.cells || image.heads != g.n_head_kv ||
        image.head_dim != g.head_dim || image.page_size != l.page_size || image.pooled_rows != l.pooled_rows ||
        image.idx_dim != g.idx_key_dim) {
        error = "conversation snapshot: incompatible K/V geometry";
        return false;
    }
    for (size_t i = 0; i < src.size(); ++i)
        if (src[i]->size() != sizes[i]) { error = "conversation snapshot: invalid K/V payload size"; return false; }
    const auto dst = pools(st);
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
    return true;
}

bool conversation_kv_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t upto, bool index, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto dst = pools(st);
    std::vector<CopyPool::Range> ranges;
    for (size_t i = 0; i < src.size(); ++i) {
        const bool host = i < 4 && host_pools(st);
        if (!src[i]->visit(0, src[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                if (host && n) { ranges.push_back({static_cast<uint8_t*>(dst[i]) + at, p, n}); return true; }
                return transfer(static_cast<uint8_t*>(dst[i]) + at, p, n, error);
            })) return false;
    }
    CopyPool::get().copy_many(ranges);
    // VRAM slots still contain the outgoing conversation. Resolve must refill
    // them from the restored authoritative pools before any attention reads.
    if (st.kv_mode == 1) strata::kernels::kv_stream_reset(st.map, nullptr);
    if (st.kv_mode == 2 && upto > 0) {
        auto shapes = strata::kernels::qsa_real_shapes();
        shapes.n_head_kv = g.n_head_kv; shapes.head_dim = g.head_dim;
        const int64_t end = (upto + shapes.page_size - 1) / shapes.page_size;
        strata::kernels::kv_ring_restore(qsa_attn_pools(st), st.host, qsa_kv_format(st),
                                        std::max<int64_t>(0, end - st.n_slots), end, st.n_slots, shapes, nullptr);
    }
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot residency restore: ") + cudaGetErrorString(status);
    return false;
}

bool conversation_kv_equal(const QsaState& a, const QsaState& b, const ModelGeometry& g, int64_t upto, bool index,
                           std::string& where) {
    Layout la{}, lb{};
    std::string e;
    if (!layout(a, g, upto, index, la, e) || !layout(b, g, upto, index, lb, e) || la.data != lb.data ||
        la.scales != lb.scales) { where = "layouts differ"; return false; }
    if (!host_pools(a) || !host_pools(b)) return true;
    const auto pa = pools(a), pb = pools(b);
    const std::array<size_t,4> sizes = {la.data, la.value_data, la.scales, la.value_scales};
    const char* names[4] = {"K", "V", "K scales", "V scales"};
    for (size_t i = 0; i < 4; ++i) {
        if (!sizes[i] || !pa[i] || !pb[i]) continue;
        const uint8_t* x = static_cast<const uint8_t*>(pa[i]);
        const uint8_t* y = static_cast<const uint8_t*>(pb[i]);
        if (std::memcmp(x, y, sizes[i]) == 0) continue;
        size_t at = 0;
        while (at < sizes[i] && x[at] == y[at]) ++at;
        size_t n_diff = 0, last = at;
        for (size_t q = at; q < sizes[i]; ++q) if (x[q] != y[q]) { ++n_diff; last = q; }
        const size_t per_page = (sizes[i] / size_t(la.cells)) * size_t(la.page_size);
        where = std::string(names[i]) + ": " + std::to_string(n_diff) + " bytes differ, pages " +
                std::to_string(at / per_page) + ".." + std::to_string(last / per_page) + " of " +
                std::to_string(la.cells / la.page_size);
        return false;
    }
    return true;
}

uint64_t conversation_fingerprint(const SessionState& ss, const ModelGeometry& g, int64_t upto) {
    uint64_t h = 1469598103934665603ull;
    bool ok = true;
    auto mix = [&](const uint8_t* p, size_t n) {
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w;
            std::memcpy(&w, p + i, 8);
            h = (h ^ w) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        for (; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    };
    std::vector<uint8_t> buf(1u << 20);
    auto dev = [&](const void* p, size_t n) {   // device memory (or anything cudaMemcpy reads)
        for (size_t at = 0; ok && p != nullptr && at < n;) {
            const size_t c = std::min(buf.size(), n - at);
            if (cudaMemcpy(buf.data(), static_cast<const uint8_t*>(p) + at, c, cudaMemcpyDefault) != cudaSuccess) { ok = false; break; }
            mix(buf.data(), c);
            at += c;
        }
    };
    ConversationStateSizes z;
    std::string e;
    if (!conversation_session_sizes(g, ss, z, e)) return 0;
    upto = std::clamp<int64_t>(upto, 0, ss.max_cells);
    dev(ss.gdn_state, z.gdn);
    dev(ss.ple_hist, ss.ple_hist ? z.ple : 0);
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
        const QsaState& st = ss.qsa_states[ss.qsa_ord0 + j];
        dev(st.idx_tail, z.tail);
        dev(st.idx_dead, z.dead);
        dev(st.idx_block_pos, z.block_pos);
        Layout l{};
        if (!layout(st, g, upto, true, l, e)) return 0;
        dev(st.idx_pooled, l.pooled);
        const auto src = pools(st);
        const std::array<size_t,4> sizes = {l.data, l.value_data, l.scales, l.value_scales};
        for (size_t i = 0; i < 4; ++i) {
            if (!sizes[i] || !src[i]) continue;
            if (host_pools(st)) mix(static_cast<const uint8_t*>(src[i]), sizes[i]);
            else dev(src[i], sizes[i]);
        }
    }
    return ok ? (h ? h : 1) : 0;
}

void conversation_host_copy(void* dst, const void* src, size_t bytes) {
    if (bytes) CopyPool::get().copy(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes);
}

bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t unchanged_tokens,
                          int64_t upto, bool index, std::string& error, size_t* copied_bytes, bool redo_first) {
    Layout lf{}, lt{};
    if (!layout(from, g, upto, index, lf, error) || !valid(from, lf, upto, error) ||
        !layout(to, g, upto, index, lt, error) || !valid(to, lt, upto, error)) return false;
    if (lf.format != lt.format || lf.cells != lt.cells || lf.page_size != lt.page_size || lf.data != lt.data ||
        lf.scales != lt.scales || lf.pooled != lt.pooled || lf.value_data != lt.value_data ||
        lf.value_scales != lt.value_scales || from.kv_mode != to.kv_mode || from.kv_mode == 2) {
        error = "conversation copy: the two states hold their K/V differently";
        return false;
    }
    if (unchanged_tokens < 0 || unchanged_tokens > upto) { error = "conversation copy: invalid unchanged prefix"; return false; }
    const int64_t whole_cells = (unchanged_tokens / lf.page_size) * lf.page_size;
    const auto src = pools(from), dst = pools(to);
    const std::array<size_t,5> sizes = {lf.data, lf.value_data, lf.scales, lf.value_scales, lf.pooled};
    const bool host = host_pools(from) && host_pools(to);
    bool any = false;
    std::vector<CopyPool::Range> ranges;
    for (size_t i = 0; i < sizes.size(); ++i) {
        // as conversation_kv_save keeps them: whole pages before the first rewritten token, and the index rows of
        // the blocks completed before it
        const size_t keep = i == 4 ? (index ? size_t(unchanged_tokens / strata::kernels::qsa_real_shapes().idx_block) * g.idx_key_dim * 4 : 0)
                                  : lf.cells ? (sizes[i] / size_t(lf.cells)) * size_t(whole_cells) : 0;
        if (!sizes[i]) continue;
        if (!src[i] || !dst[i]) { error = "conversation copy: missing state buffer"; return false; }
        if (redo_first && keep > 0) {   // the first page / the first index row again
            const size_t head = std::min(keep, i == 4 ? size_t(g.idx_key_dim) * 4
                                                      : (sizes[i] / size_t(lf.cells)) * size_t(lf.page_size));
            if (i < 4 && host) ranges.push_back({static_cast<uint8_t*>(dst[i]), static_cast<const uint8_t*>(src[i]), head});
            else if (!transfer(dst[i], src[i], head, error)) return false;
            if (copied_bytes) *copied_bytes += head;
            any = any || i < 4;
        }
        if (keep >= sizes[i]) continue;
        if (i < 4 && host)
            ranges.push_back({static_cast<uint8_t*>(dst[i]) + keep, static_cast<const uint8_t*>(src[i]) + keep, sizes[i] - keep});
        else if (!transfer(static_cast<uint8_t*>(dst[i]) + keep, static_cast<const uint8_t*>(src[i]) + keep,
                           sizes[i] - keep, error)) return false;
        if (copied_bytes) *copied_bytes += sizes[i] - keep;
        any = any || i < 4;
    }
    CopyPool::get().copy_many(ranges);
    // the target's VRAM slots hold what it had before: they refill from its host pools as they are asked for
    if (any && to.kv_mode == 1) strata::kernels::kv_stream_reset(to.map, nullptr);
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    error = std::string("conversation copy: ") + cudaGetErrorString(status);
    return false;
}

bool conversation_kv_verify(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, uint64_t& fingerprint, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    std::array<uint8_t, 65536> buffer;
    uint64_t hash = 1469598103934665603ull;
    auto compare = [&](const void* device, const uint8_t* expected, size_t bytes, bool include_hash) {
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = std::min(buffer.size(), bytes - offset);
            if (!transfer(buffer.data(), static_cast<const uint8_t*>(device) + offset, n, error)) return false;
            if (std::memcmp(buffer.data(), expected + offset, n) != 0) {
                error = "conversation snapshot: restored K/V bytes differ";
                return false;
            }
            if (include_hash) for (size_t i = 0; i < n; ++i) { hash ^= buffer[i]; hash *= 1099511628211ull; }
            offset += n;
        }
        return true;
    };
    const std::array<const ConversationBuffer*, 5> saved = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto authoritative = pools(st);
    for (size_t i = 0; i < saved.size(); ++i)
        if (!saved[i]->visit(0, saved[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return compare(static_cast<const uint8_t*>(authoritative[i]) + at, p, n, true);
            })) return false;
    if (st.kv_mode == 2 && image.cells > 0) {
        const auto resident = pools(st, true);
        const int64_t end = image.cells / image.page_size;
        const int64_t begin = std::max<int64_t>(0, end - st.n_slots);
        for (size_t i = 0; i < 4; ++i) {
            if (saved[i]->empty()) continue;
            const size_t page_bytes = saved[i]->size() / size_t(end);
            for (int64_t page = begin; page < end; ++page)
                if (!saved[i]->visit(size_t(page) * page_bytes, page_bytes,
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = size_t(page % st.n_slots) * page_bytes + at - size_t(page) * page_bytes;
                            return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, false);
                        })) return false;
        }
    }
    fingerprint = hash;
    return true;
}

} // namespace strata::core
