// src/prefill/cpu_assist.cpp - see include/strata/prefill/cpu_assist.hpp.
#include "strata/prefill/cpu_assist.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/numa.hpp"

#include <immintrin.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef min
#undef max
#else
#include <pthread.h>
#include <sched.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::prefill {
namespace {
using Clock = std::chrono::steady_clock;
constexpr int TB = 128;   // tokens per expert task: their activations stay in L2 while the rows stream past

// GCC and Clang compile these two for AVX2 whatever the file's flags; MSVC's intrinsics need no such attribute
#if defined(_MSC_VER) && !defined(__clang__)
#define STRATA_TARGET(features)
#else
#define STRATA_TARGET(features) __attribute__((target(features)))
#endif

STRATA_TARGET("avx2,f16c") void f16_row_to_f32(const uint16_t* src, float* dst, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (src + i))));
    for (; i < n; ++i) dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) src[i])));
}
STRATA_TARGET("avx2,fma") void weighted_sum(float* dst, const CpuAssistJob& j, int64_t t, int64_t N) {
    const int32_t a = j.ptr[(size_t) t], b = j.ptr[(size_t) t + 1];
    if (a == b) { std::memset(dst, 0, (size_t) N * 4); return; }
    {
        const float* s0 = j.rows + (size_t) j.idx[(size_t) a] * N;
        const __m256 vw = _mm256_set1_ps(j.wgt[(size_t) a]);
        for (int64_t d = 0; d < N; d += 8) _mm256_storeu_ps(dst + d, _mm256_mul_ps(vw, _mm256_loadu_ps(s0 + d)));
    }
    for (int32_t q = a + 1; q < b; ++q) {
        const float* s = j.rows + (size_t) j.idx[(size_t) q] * N;
        const __m256 vw = _mm256_set1_ps(j.wgt[(size_t) q]);
        for (int64_t d = 0; d < N; d += 8)
            _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(s + d), _mm256_loadu_ps(dst + d)));
    }
}

void pin_to(int core) {
#if defined(_WIN32)
    // these threads are the assist's own and end with it: hard affinity, as the expert pool's workers
    GROUP_AFFINITY target{};
    target.Group = (WORD) (core / 64);
    target.Mask = KAFFINITY(1) << (core & 63);
    (void) SetThreadGroupAffinity(GetCurrentThread(), &target, nullptr);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#endif
}
}  // namespace

struct CpuAssist::Impl {
    int n = 0;
    std::mutex mu;
    std::condition_variable cv;
    bool quit = false;
    std::atomic<uint32_t> gen{0};
    std::atomic<int> left{0};          // workers still in the current job
    std::atomic<bool> done{true};
    CpuAssistJob* job = nullptr;
    // phases
    std::atomic<int64_t> next_a{0}, next_b{0}, next_c{0};
    std::atomic<int> bar_count{0};
    std::atomic<uint32_t> bar_phase{0};
    struct Task { int32_t e, j0, nt; };
    std::vector<Task> tasks;
    // glados: NUMA - the tasks of each node's experts; a worker takes its own node's first
    static constexpr int kNodes = 4;
    int nnodes = 1;
    std::vector<Task> tasks_n[kNodes];
    alignas(64) std::atomic<int64_t> next_n[kNodes] = {};
    std::vector<int> wnode;
    std::vector<std::pair<const void*, int8_t>> node_cache;
    std::vector<uint8_t> act;          // T x act_bytes
    // glados, row mode: each expert's gate/up and down rows cut into chunks (by NUMA part where the arena is split),
    // every chunk for all of the expert's tokens - a thread reads only its node's rows, and a chunk's weights stay in
    // L2 across the token tiles.  Gate/up, then the intermediate's quantization, then down.  STRATA_PF_CPU_ROWS=0: off.
    struct RTask { int32_t e, r0, r1; };
    bool rowmode = false;
    std::vector<RTask> gu_n[kNodes], dn_n[kNodes];
    alignas(64) std::atomic<int64_t> next_gu[kNodes] = {};
    alignas(64) std::atomic<int64_t> next_dn[kNodes] = {};
    alignas(64) std::atomic<int64_t> next_q{0};
    std::vector<float> ffbuf;          // rows x n_ff
    std::vector<uint8_t> hqbuf;        // rows x h_bytes
    int64_t rows_total = 0;
    Clock::time_point t0;
    std::atomic<double> ms{0.0};

    void barrier() {
        const uint32_t ph = bar_phase.load(std::memory_order_acquire);
        if (bar_count.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            bar_count.store(0, std::memory_order_relaxed);
            bar_phase.store(ph + 1, std::memory_order_release);
            return;
        }
        while (bar_phase.load(std::memory_order_acquire) == ph) _mm_pause();
    }
};

CpuAssistModel& cpu_assist_model() {
    static CpuAssistModel m;
    return m;
}

std::mutex& CpuAssist::job_mutex() {
    static std::mutex m;
    return m;
}

CpuAssist* CpuAssist::get() {
    static CpuAssist* inst = [] () -> CpuAssist* {
        if (const char* v = std::getenv("STRATA_PF_CPU"); v != nullptr && v[0] == '0') return nullptr;
        if (!strata::kernels::cpu::native_experts_available()) return nullptr;
        // the topology is read through the calling thread's affinity, and the prompt path's host thread is pinned to
        // one core: ask with the whole machine's mask for a moment
        std::vector<int> cores;
#if defined(_WIN32)
        // Windows: the host thread is steered with CPU Sets, not a hard mask, and the topology does not depend on it
        cores = strata::kernels::cpu::physical_cores(true);
#else
        {
            cpu_set_t prev, all;
            const bool got = pthread_getaffinity_np(pthread_self(), sizeof prev, &prev) == 0;
            CPU_ZERO(&all);
            for (int c = 0; c < (int) std::thread::hardware_concurrency() && c < CPU_SETSIZE; ++c) CPU_SET(c, &all);
            pthread_setaffinity_np(pthread_self(), sizeof all, &all);
            cores = strata::kernels::cpu::physical_cores(true);
            if (got) pthread_setaffinity_np(pthread_self(), sizeof prev, &prev);
        }
#endif
        if (cores.empty()) return nullptr;
        int n = (int) cores.size();
        if (const char* v = std::getenv("STRATA_PF_CPU_THREADS"); v != nullptr && std::atoi(v) > 0) n = std::atoi(v);
        // more threads than physical cores: the SMT siblings (core + the number of logical CPUs / 2)
        const int logical = (int) std::thread::hardware_concurrency();
        std::vector<int> use;
        for (int i = 0; i < n; ++i) {
            const size_t k = (size_t) i % cores.size();
            const int round = i / (int) cores.size();
            use.push_back(round == 0 ? cores[k] : (cores[k] + logical / 2) % logical);
        }
        auto* a = new CpuAssist(n, use);
        auto& m = cpu_assist_model();
        if (const char* v = std::getenv("STRATA_PF_CPU_A_MS")) m.a_ms = std::atof(v);
        if (const char* v = std::getenv("STRATA_PF_CPU_B_MS")) m.b_ms = std::atof(v);
        if (const char* v = std::getenv("STRATA_PF_CPU_FIXED_MS")) m.fixed_ms = std::atof(v);
        std::fprintf(stderr, "strata prefill: CPU assist on %d threads (the CPU computes a prompt chunk's cold experts "
                             "instead of streaming them; STRATA_PF_CPU=0 turns it off)\n", n);
        return a;
    }();
    return inst;
}

CpuAssist::CpuAssist(int n, const std::vector<int>& cores) : impl_(new Impl) {
    impl_->n = n;
    impl_->wnode.assign((size_t) n, 0);
    if (strata::kernels::cpu::numa::enabled()) {
        impl_->nnodes = std::min(strata::kernels::cpu::numa::nodes(), Impl::kNodes);
        for (int i = 0; i < n; ++i)
            impl_->wnode[(size_t) i] = std::min(strata::kernels::cpu::numa::node_of_cpu(cores[(size_t) i]), Impl::kNodes - 1);
        impl_->node_cache.assign(1 << 16, {nullptr, (int8_t) -1});
    }
    for (int i = 0; i < n; ++i) workers_.emplace_back([this, i, c = cores[(size_t) i]] { worker(i, c); });
}

CpuAssist::~CpuAssist() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->quit = true;
    }
    impl_->cv.notify_all();
    for (auto& t : workers_) t.join();
    delete impl_;
}

void CpuAssist::start(CpuAssistJob* job) {
    Impl& m = *impl_;
    const auto& f = *job->f;
    // the expert tasks, largest first (the last ones to start are the short ones)
    m.tasks.clear();
    // tokens per task: at least ~4 tasks per thread, so one expert with many tokens does not hold the layer up alone
    // (a task re-reads its expert's weights, so not below 8 tokens: the AVX-512 kernels' tile)
    int64_t rows = 0;
    for (const auto& ex : job->experts) rows += ex.n;
    const int tb = (int) std::clamp<int64_t>((rows / (4 * (int64_t) m.n) + 7) / 8 * 8, 8, TB);
    for (int32_t e = 0; e < (int32_t) job->experts.size(); ++e)
        for (int32_t j0 = 0; j0 < job->experts[(size_t) e].n; j0 += tb)
            m.tasks.push_back({e, j0, std::min<int32_t>(tb, job->experts[(size_t) e].n - j0)});
    std::stable_sort(m.tasks.begin(), m.tasks.end(), [](const Impl::Task& a, const Impl::Task& b) { return a.nt > b.nt; });
    for (int nd = 0; nd < Impl::kNodes; ++nd) { m.tasks_n[nd].clear(); m.next_n[nd].store(0); }
    if (m.nnodes > 1) {
        // each expert's node (cached by blob: the arena does not move), then the tasks by node, largest first
        std::vector<int8_t> en(job->experts.size(), 0);
        for (size_t e = 0; e < job->experts.size(); ++e) {
            const void* b = job->experts[e].blob;
            const size_t h = (((uintptr_t) b >> 12) * 0x9E3779B97F4A7C15ull) >> 48;
            auto& c = m.node_cache[h];
            if (c.first != b) {
                const int nd = strata::kernels::cpu::numa::node_of_addr(b);
                c = {b, (int8_t) (nd < 0 ? 0 : std::min(nd, Impl::kNodes - 1))};
            }
            en[e] = c.second;
        }
        for (const Impl::Task& t : m.tasks) m.tasks_n[en[(size_t) t.e]].push_back(t);
    }
    if (m.act.size() < (size_t) job->T * f.act_bytes) m.act.resize((size_t) job->T * f.act_bytes);
    static const bool rows_env = [] { const char* v = std::getenv("STRATA_PF_CPU_ROWS"); return !(v && v[0] == '0'); }();
    m.rowmode = rows_env;
    if (m.rowmode) {
        for (int nd = 0; nd < Impl::kNodes; ++nd) {
            m.gu_n[nd].clear(); m.dn_n[nd].clear();
            m.next_gu[nd].store(0); m.next_dn[nd].store(0);
        }
        m.next_q.store(0);
        const int rs = strata::kernels::cpu::numa::row_split().load();
        const int parts = (m.nnodes > 1 && rs > 1) ? rs : 1;
        const int64_t E = (int64_t) job->experts.size(), FF = f.n_ff, N = f.n_embd;
        auto chunk = [&](int64_t total, int64_t lo, int64_t hi, int64_t align) {
            int64_t c = total / (4 * (int64_t) m.n);
            c = std::clamp<int64_t>(c / align * align, lo, hi);
            return c;
        };
        const int64_t cg = chunk(E * FF, 16, 64, 16), cd = chunk(E * N, 64, 256, 64);
        for (int32_t e = 0; e < (int32_t) E; ++e)
            for (int p = 0; p < parts; ++p) {
                const int nd = p % m.nnodes;
                const int64_t g0 = FF * p / parts, g1 = FF * (p + 1) / parts;
                for (int64_t r = g0; r < g1; r += cg) m.gu_n[nd].push_back({e, (int32_t) r, (int32_t) std::min(g1, r + cg)});
                const int64_t d0 = N * p / parts, d1 = N * (p + 1) / parts;
                for (int64_t r = d0; r < d1; r += cd) m.dn_n[nd].push_back({e, (int32_t) r, (int32_t) std::min(d1, r + cd)});
            }
        m.rows_total = (int64_t) job->tok.size();
        if (m.ffbuf.size() < (size_t) (m.rows_total * FF)) m.ffbuf.resize((size_t) (m.rows_total * FF));
        if (m.hqbuf.size() < (size_t) m.rows_total * f.h_bytes) m.hqbuf.resize((size_t) m.rows_total * f.h_bytes);
    }
    m.job = job;
    m.next_a.store(0);
    m.next_b.store(0);
    m.next_c.store(0);
    m.left.store(m.n);
    m.done.store(false);
    m.t0 = Clock::now();
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.gen.fetch_add(1, std::memory_order_acq_rel);
    }
    m.cv.notify_all();
}

double CpuAssist::wait() {
    Impl& m = *impl_;
    while (!m.done.load(std::memory_order_acquire)) _mm_pause();
    return m.ms.load();
}

void CpuAssist::worker(int id, int core) {
    pin_to(core);
    Impl& m = *impl_;
    uint32_t seen = 0;
    static const bool kq_on = [] { const char* v = std::getenv("STRATA_PF_CPU_KQ"); return v == nullptr || v[0] != '0'; }();
    static const bool kq512 = [] {
        const char* v = std::getenv("STRATA_KQ512");
        return strata::kernels::cpu::cpu_avx512bw_ok() && !(v != nullptr && v[0] == '0');
    }();
    std::vector<const void*> actv, hqv;
    std::vector<float*> ffv, outv;
    std::vector<float> xf, ff((size_t) TB * 1024);
    std::vector<uint8_t> hq((size_t) TB * strata::kernels::cpu::kNativeHBytes);
    const void* actp[TB];
    float* ffp[TB];
    const void* hqp[TB];
    float* outp[TB];
    for (;;) {
        // spin briefly (the next layer's job follows within milliseconds while a chunk runs), then sleep
        const auto spin0 = Clock::now();
        while (m.gen.load(std::memory_order_acquire) == seen) {
            if (Clock::now() - spin0 > std::chrono::microseconds(300)) {
                std::unique_lock<std::mutex> lk(m.mu);
                m.cv.wait(lk, [&] { return m.quit || m.gen.load(std::memory_order_acquire) != seen; });
                break;
            }
            _mm_pause();
        }
        if (m.quit) return;
        seen = m.gen.load(std::memory_order_acquire);
        CpuAssistJob& j = *m.job;
        const auto& f = *j.f;
        const int64_t N = f.n_embd, FF = f.n_ff;
        if ((int64_t) ff.size() < TB * FF) ff.resize((size_t) (TB * FF));
        if (xf.size() < (size_t) N) xf.resize((size_t) N);
        if (j.before != nullptr) {
            if (id == 0) j.before(j.before_arg);
            m.barrier();
        }
        // phase A: every token's activation in the gate/up vec_dot format
        for (;;) {
            const int64_t t0 = m.next_a.fetch_add(8, std::memory_order_relaxed);
            if (t0 >= j.T) break;
            for (int64_t t = t0; t < std::min<int64_t>(t0 + 8, j.T); ++t) {
                f16_row_to_f32(j.x16 + t * N, xf.data(), N);
                strata::kernels::cpu::native_quant_act(f, xf.data(), m.act.data() + (size_t) t * f.act_bytes);
            }
        }
        m.barrier();
        if (m.rowmode) {
            // row mode: B1 gate/up chunks, B2 the intermediate's quantization, B3 down chunks
            auto claim = [&](std::vector<Impl::RTask>* lists, std::atomic<int64_t>* ctr, int& scan) -> const Impl::RTask* {
                for (; scan < m.nnodes; ++scan) {
                    const int nd = (m.wnode[(size_t) id] + scan) % m.nnodes;
                    const int64_t k = ctr[nd].fetch_add(1, std::memory_order_relaxed);
                    if (k < (int64_t) lists[nd].size()) return &lists[nd][(size_t) k];
                }
                return nullptr;
            };
            int scan = 0;
            while (const Impl::RTask* tk = claim(m.gu_n, m.next_gu, scan)) {
                const CpuAssistJob::Expert& ex = j.experts[(size_t) tk->e];
                if (actv.size() < (size_t) ex.n) { actv.resize((size_t) ex.n); ffv.resize((size_t) ex.n); hqv.resize((size_t) ex.n); outv.resize((size_t) ex.n); }
                for (int t = 0; t < ex.n; ++t) {
                    const int32_t r = ex.row0 + t;
                    actv[(size_t) t] = m.act.data() + (size_t) j.tok[(size_t) r] * f.act_bytes;
                    ffv[(size_t) t] = m.ffbuf.data() + (size_t) r * FF;
                }
                strata::kernels::cpu::native_gu_rows(f, ex.blob, actv.data(), ex.n, ffv.data(), tk->r0, tk->r1);
            }
            m.barrier();
            for (;;) {
                const int64_t r0 = m.next_q.fetch_add(32, std::memory_order_relaxed);
                if (r0 >= m.rows_total) break;
                for (int64_t r = r0; r < std::min<int64_t>(r0 + 32, m.rows_total); ++r)
                    strata::kernels::cpu::native_quant_h(f, m.ffbuf.data() + (size_t) r * FF, m.hqbuf.data() + (size_t) r * f.h_bytes);
            }
            m.barrier();
            scan = 0;
            while (const Impl::RTask* tk = claim(m.dn_n, m.next_dn, scan)) {
                const CpuAssistJob::Expert& ex = j.experts[(size_t) tk->e];
                if (hqv.size() < (size_t) ex.n) { actv.resize((size_t) ex.n); ffv.resize((size_t) ex.n); hqv.resize((size_t) ex.n); outv.resize((size_t) ex.n); }
                for (int t = 0; t < ex.n; ++t) {
                    const int32_t r = ex.row0 + t;
                    hqv[(size_t) t] = m.hqbuf.data() + (size_t) r * f.h_bytes;
                    outv[(size_t) t] = j.rows + (size_t) r * N;
                }
                strata::kernels::cpu::native_down_rows(f, ex.blob, hqv.data(), ex.n, outv.data(), tk->r0, tk->r1);
            }
        }
        // phase B: the experts, a task = up to TB of one expert's rows (NUMA: the own node's first, then the rest)
        int scan = 0;
        for (; !m.rowmode;) {
            const Impl::Task* tp = nullptr;
            if (m.nnodes > 1) {
                for (; scan < m.nnodes && tp == nullptr; ) {
                    const int nd = (m.wnode[(size_t) id] + scan) % m.nnodes;
                    const int64_t k = m.next_n[nd].fetch_add(1, std::memory_order_relaxed);
                    if (k < (int64_t) m.tasks_n[nd].size()) tp = &m.tasks_n[nd][(size_t) k];
                    else ++scan;
                }
            } else {
                const int64_t k = m.next_b.fetch_add(1, std::memory_order_relaxed);
                if (k < (int64_t) m.tasks.size()) tp = &m.tasks[(size_t) k];
            }
            if (tp == nullptr) break;
            const Impl::Task& tk = *tp;
            const CpuAssistJob::Expert& ex = j.experts[(size_t) tk.e];
            for (int t = 0; t < tk.nt; ++t) {
                const int32_t r = ex.row0 + tk.j0 + t;
                actp[t] = m.act.data() + (size_t) j.tok[(size_t) r] * f.act_bytes;
                ffp[t] = ff.data() + (size_t) t * FF;
                hqp[t] = hq.data() + (size_t) t * f.h_bytes;
                outp[t] = j.rows + (size_t) r * N;
            }
            // the multi-token AVX-2 kernels where they cover the format (bit-exact against ggml-cpu's per-token dot,
            // which the decode path uses): the weights are decoded once per 8 tokens instead of once per token
            // (native_gu_rows / native_down_rows take the AVX-512 kernels where the CPU has them)
            if (kq_on && !kq512 && tk.nt >= 2 && f.gu_type == 12)
                strata::kernels::cpu::kq256_gu_rows(f.gu_type, ex.blob, f.gu_row, f.up_off, (int) N, actp, tk.nt, ffp, 0, (int) FF);
            else
                strata::kernels::cpu::native_gu_rows(f, ex.blob, actp, tk.nt, ffp, 0, (int) FF);
            for (int t = 0; t < tk.nt; ++t) strata::kernels::cpu::native_quant_h(f, ffp[t], (void*) hqp[t]);
            if (kq_on && !kq512 && tk.nt >= 2 && (f.d_type == 7 || f.d_type == 8))
                strata::kernels::cpu::kq256_rows(f.d_type, ex.blob + f.down_off, f.d_row, (int) FF, hqp, tk.nt, outp, 0, (int) N);
            else
                strata::kernels::cpu::native_down_rows(f, ex.blob, hqp, tk.nt, outp, 0, (int) N);
        }
        // phase C: each token's weighted sum of its CPU rows
        if (j.part != nullptr) {
            m.barrier();
            for (;;) {
                const int64_t t0 = m.next_c.fetch_add(16, std::memory_order_relaxed);
                if (t0 >= j.T) break;
                for (int64_t t = t0; t < std::min<int64_t>(t0 + 16, j.T); ++t) weighted_sum(j.part + t * N, j, t, N);
            }
        }
        if (m.left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            m.ms.store(std::chrono::duration<double, std::milli>(Clock::now() - m.t0).count());
            m.done.store(true, std::memory_order_release);
        }
    }
}

}  // namespace strata::prefill
