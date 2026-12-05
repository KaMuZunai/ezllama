// src/kernels/q4opt_bench.cpp - decode kernels of the Qwen4 Q8_0 pack on synthetic weights: each new layout against
// the first kernels, bit for bit, and each one's time inside a captured graph (as a verify window runs them).
//
//     build-q4/q4opt_bench experts [tokens=1,2,3,4] [reps=200]
//
// experts: 40 "layers", each routing every token to 8 of 256 experts drawn from a pool of blobs far larger than the
// GPU's caches (as in decode, every expert read is cold).
#include "strata/core/model_dims.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace K = strata::kernels;
using Clock = std::chrono::steady_clock;

namespace {
constexpr int N = strata::dims::N_EMBD, FF = strata::dims::N_FF, NE = strata::dims::N_EXPERT, KU = strata::dims::N_EXPERT_USED;
constexpr int NL = 40;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

template <typename T> T* dev_alloc(size_t n) { T* p = nullptr; CK(cudaMalloc((void**) &p, n * sizeof(T))); return p; }

struct Plan {   // one layer's groups, on the device
    unsigned long long* ptr; int32_t* start; int32_t* n_groups; int32_t* dst; int32_t* tok; int groups, entries;
};

int bench_experts(const std::vector<int>& toks, int reps) {
    const K::NativeExpertLayout L = K::native_expert_layout(8, 8, N, FF);
    const int POOL = 448;
    std::printf("expert blob %.2f MB (gate/up row %zu B, down row %zu B), pool %d blobs = %.2f GB\n", L.bytes / 1e6, L.gu_row,
                L.d_row, POOL, POOL * (double) L.bytes / 1e9);
    // random Q8_0 blobs with sane block scales
    std::vector<uint8_t> host((size_t) POOL * L.bytes);
    {
        uint64_t s = 0x9E3779B97F4A7C15ull;
        uint64_t* p = (uint64_t*) host.data();
        for (size_t i = 0; i < host.size() / 8; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; p[i] = s; }
        for (size_t b = 0; b + 34 <= host.size(); b += 34) {   // every block: fp16 scale in [2^-9, 2^-8)
            host[b] = (uint8_t) (host[b] & 0xff);
            host[b + 1] = 0x18 | (host[b + 1] & 0x03);
        }
    }
    uint8_t* blobs = dev_alloc<uint8_t>(host.size());
    CK(cudaMemcpy(blobs, host.data(), host.size(), cudaMemcpyHostToDevice));
    host.clear();
    host.shrink_to_fit();
    cudaStream_t cs;
    CK(cudaStreamCreate(&cs));
    std::mt19937 rng(7);
    int failures = 0;
    for (int T : toks) {
        // activations
        std::vector<float> xh((size_t) T * N);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : xh) v = nd(rng);
        float* x = dev_alloc<float>(xh.size());
        CK(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
        uint8_t* xq = dev_alloc<uint8_t>((size_t) T * (N / 32) * 36);
        K::quantize_q8_1_rows(x, T, N, xq, cs);
        const int cap = T * KU;
        std::vector<Plan> plans(NL);
        double avg_groups = 0;
        for (int l = 0; l < NL; ++l) {
            std::map<int, std::vector<std::pair<int, int>>> by;   // expert -> (token, slot)
            for (int t = 0; t < T; ++t) {
                std::vector<int> ids(NE);
                for (int i = 0; i < NE; ++i) ids[i] = i;
                // a token's 8 experts; neighbouring tokens share some (as real windows do): bias to the low ids
                std::shuffle(ids.begin(), ids.begin() + 48, rng);
                std::shuffle(ids.begin() + 24, ids.end(), rng);
                for (int k = 0; k < KU; ++k) by[ids[k * 3 % 32 + (k >= 4 ? 24 : 0)]].push_back({t, k});
            }
            std::vector<unsigned long long> ptr(cap, 0);
            std::vector<int32_t> start(cap + 1, 0), dst(cap, 0), tok(cap, 0);
            int g = 0, e = 0;
            for (auto& [ex, v] : by) {
                ptr[g] = (unsigned long long) (blobs + (size_t) ((l * NE + ex) % POOL) * L.bytes);
                start[g] = e;
                for (auto& [t, k] : v) { dst[e] = t * KU + k; tok[e] = t; ++e; }
                ++g;
            }
            start[g] = e;
            if (e != cap) { std::fprintf(stderr, "plan: %d entries, expected %d\n", e, cap); return 1; }
            Plan& p = plans[l];
            p.groups = g; p.entries = e;
            avg_groups += g;
            p.ptr = dev_alloc<unsigned long long>(cap); p.start = dev_alloc<int32_t>(cap + 1);
            p.n_groups = dev_alloc<int32_t>(4); p.dst = dev_alloc<int32_t>(cap); p.tok = dev_alloc<int32_t>(cap);
            const int32_t cnt[4] = {g, e, 0, 0};
            CK(cudaMemcpy(p.ptr, ptr.data(), cap * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(p.start, start.data(), (cap + 1) * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(p.n_groups, cnt, 16, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(p.dst, dst.data(), cap * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(p.tok, tok.data(), cap * 4, cudaMemcpyHostToDevice));
        }
        void* scratch = dev_alloc<uint8_t>(K::native_expert_scratch_bytes(cap, FF));
        const size_t out_floats = (size_t) NL * cap * N;
        float* out = dev_alloc<float>(out_floats);
        std::vector<float> ref(out_floats), got(out_floats);
        std::printf("T = %d: %.1f groups per layer for %d entries\n", T, avg_groups / NL, cap);
        struct Mode { const char* name; int on, gu, down, phase; };
        const Mode modes[] = {
            {"first kernels          ", 0, 0, 0, 0},
            {"first kernels, gu only ", 0, 0, 0, 1},
            {"gu 1x8                 ", 1, 1, 4, 1}, {"gu 1x4                 ", 1, 2, 4, 1},
            {"gu 2x8                 ", 1, 3, 4, 1}, {"gu 2x4                 ", 1, 4, 4, 1},
            {"gu 2x2                 ", 1, 7, 4, 1}, {"gu 4x4                 ", 1, 5, 4, 1},
            {"gu 4x2                 ", 1, 6, 4, 1},
            {"new, down 1            ", 1, 4, 1, 0}, {"new, down 2            ", 1, 4, 2, 0},
            {"new, down 4            ", 1, 4, 4, 0}, {"new, down 8            ", 1, 4, 8, 0},
            {"new, down 16           ", 1, 4, 16, 0},
        };
        double gu_only_first = 0;
        for (const Mode& m : modes) {
            K::iq_set_q8_expert(m.on, m.gu, m.down);
            K::native_expert_set_mode(-1, m.phase);
            CK(cudaMemset(out, 0, out_floats * 4));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
            for (int l = 0; l < NL; ++l) {
                const Plan& p = plans[l];
                K::native_expert_grouped(L, p.ptr, p.start, p.n_groups, p.dst, p.tok, cap, cap, xq, scratch,
                                         out + (size_t) l * cap * N, cs);
            }
            CK(cudaStreamEndCapture(cs, &graph));
            CK(cudaGraphInstantiate(&exec, graph, 0));
            for (int w = 0; w < 5; ++w) CK(cudaGraphLaunch(exec, cs));
            CK(cudaStreamSynchronize(cs));
            const auto t0 = Clock::now();
            for (int r = 0; r < reps; ++r) CK(cudaGraphLaunch(exec, cs));
            CK(cudaStreamSynchronize(cs));
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / ((double) reps * NL);
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            std::string verdict;
            if (m.phase == 0) {
                CK(cudaMemcpy(got.data(), out, out_floats * 4, cudaMemcpyDeviceToHost));
                if (m.on == 0) { ref = got; verdict = "(reference)"; }
                else {
                    size_t bad = 0;
                    for (size_t i = 0; i < out_floats; ++i) bad += std::memcmp(&ref[i], &got[i], 4) != 0;
                    verdict = bad == 0 ? "bitwise equal" : ("DIFFERS in " + std::to_string(bad) + " values");
                    failures += bad != 0;
                }
            } else if (m.on == 0) gu_only_first = us;
            std::printf("  %s %7.2f us per layer   %s\n", m.name, us, verdict.c_str());
        }
        (void) gu_only_first;
        for (Plan& p : plans) { cudaFree(p.ptr); cudaFree(p.start); cudaFree(p.n_groups); cudaFree(p.dst); cudaFree(p.tok); }
        cudaFree(scratch); cudaFree(out); cudaFree(x); cudaFree(xq);
    }
    K::native_expert_set_mode(-1, 0);
    return failures;
}
// The router's top-k + the all-resident plan: the two kernels against the fused one on random logits (ties included).
int bench_route(const std::vector<int>& toks, int reps) {
    cudaStream_t cs;
    CK(cudaStreamCreate(&cs));
    std::mt19937 rng(23);
    K::native_router_set_enabled(true);
    int failures = 0;
    const int NCALL = 40;
    for (int T : toks) {
        const int cap = 8 * KU;                         // capx as the verifier passes it (max_t x K)
        const size_t plan_i32 = ((size_t) (4 + (cap + 1) + 2 * cap + 2 + 2 * 2 * cap + 4 * cap + 64) + 7) & ~(size_t) 7;   // u64 inside
        std::vector<float> lh((size_t) NCALL * T * NE);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        for (float& v : lh) v = nd(rng);
        for (int c = 0; c < NCALL; c += 5)             // ties: equal logits in some calls
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < 40; ++i) lh[((size_t) c * T + t) * NE + (rng() % NE)] = 3.0f;
        float* logits = dev_alloc<float>(lh.size());
        CK(cudaMemcpy(logits, lh.data(), lh.size() * 4, cudaMemcpyHostToDevice));
        std::vector<int32_t> resh((size_t) NCALL * NE);
        for (size_t i = 0; i < resh.size(); ++i) resh[i] = (int32_t) ((i * 7919u) % 5000u);
        int32_t* res = dev_alloc<int32_t>(resh.size());
        CK(cudaMemcpy(res, resh.data(), resh.size() * 4, cudaMemcpyHostToDevice));
        const size_t n_ids = (size_t) NCALL * T * KU;
        int32_t* ids = dev_alloc<int32_t>(n_ids);
        float* w = dev_alloc<float>(n_ids);
        int32_t* plan = dev_alloc<int32_t>(plan_i32 * NCALL);
        const uint8_t* cache_base = (const uint8_t*) 0x100000000ull;
        std::vector<int32_t> ids_r(n_ids), ids_g(n_ids), pl_r(plan_i32 * NCALL), pl_g(plan_i32 * NCALL);
        std::vector<float> w_r(n_ids), w_g(n_ids);
        std::printf("route+plan T = %d:", T);
        for (int mode = 0; mode < 2; ++mode) {
            CK(cudaMemset(ids, 0xff, n_ids * 4));
            CK(cudaMemset(w, 0, n_ids * 4));
            CK(cudaMemset(plan, 0, plan_i32 * NCALL * 4));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
            for (int c = 0; c < NCALL; ++c) {
                const float* lg = logits + (size_t) c * T * NE;
                int32_t* id = ids + (size_t) c * T * KU;
                float* ww = w + (size_t) c * T * KU;
                int32_t* pl = plan + (size_t) c * plan_i32;
                if (mode == 0) {
                    K::native_router_top10_multi(lg, id, ww, T, cs);
                    K::resident_plan(id, T * KU, KU, res + (size_t) c * NE, NE, cache_base, nullptr, 3342336, pl, cap, nullptr, 0, cs);
                } else {
                    K::native_route_plan(lg, id, ww, T, res + (size_t) c * NE, NE, cache_base, nullptr, 3342336, pl, cap, cs);
                }
            }
            CK(cudaStreamEndCapture(cs, &graph));
            CK(cudaGraphInstantiate(&exec, graph, 0));
            for (int k = 0; k < 3; ++k) CK(cudaGraphLaunch(exec, cs));
            CK(cudaStreamSynchronize(cs));
            const auto t0 = Clock::now();
            for (int r = 0; r < reps; ++r) CK(cudaGraphLaunch(exec, cs));
            CK(cudaStreamSynchronize(cs));
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / ((double) reps * NCALL);
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            auto& ir = mode == 0 ? ids_r : ids_g; auto& wr = mode == 0 ? w_r : w_g; auto& pr = mode == 0 ? pl_r : pl_g;
            CK(cudaMemcpy(ir.data(), ids, n_ids * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(wr.data(), w, n_ids * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(pr.data(), plan, plan_i32 * NCALL * 4, cudaMemcpyDeviceToHost));
            std::printf("  %s %.2f us", mode == 0 ? "two kernels" : "fused", us);
        }
        const bool same = ids_r == ids_g && std::memcmp(w_r.data(), w_g.data(), n_ids * 4) == 0 && pl_r == pl_g;
        int groups = 0;
        for (int c = 0; c < NCALL; ++c) groups += pl_r[(size_t) c * plan_i32];
        std::printf("  %s (%.1f groups a call)\n", same ? "ids, weights and plans bitwise equal" : "DIFFERS", groups / (double) NCALL);
        failures += !same;
        cudaFree(logits); cudaFree(res); cudaFree(ids); cudaFree(w); cudaFree(plan);
    }
    return failures;
}

// The hyper-connection read: NR reads on distinct weights (cold), as a window's layers; tokens share the weights.
// The variant is the environment's (STRATA_GR_V3=1, STRATA_HC_SPLIT, STRATA_GR_V4): run once per setting; the
// checksum line compares runs (v3 / v4 sum in another order than the default read: equal to rounding only).
int bench_hc(const std::vector<int>& toks, int reps) {
    constexpr int HC = strata::dims::HC, D = HC * N, LR = strata::dims::HC_LR;
    const int NR = 80;
    cudaStream_t cs;
    CK(cudaStreamCreate(&cs));
    K::fused_gr_check();
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // weights: bf16 down [LR][D], up [D][LR], inject [HC][D]; f32 norm [D]
    const size_t per = (size_t) LR * D + (size_t) D * LR + (size_t) HC * D;
    std::vector<uint16_t> wh(per * NR);
    for (size_t i = 0; i < wh.size(); ++i) {
        const float v = nd(rng) * 0.02f;
        uint32_t u;
        std::memcpy(&u, &v, 4);
        wh[i] = (uint16_t) (u >> 16);
        if ((i & 0xfff) == 0) rng.discard(1);
    }
    uint16_t* w = dev_alloc<uint16_t>(wh.size());
    CK(cudaMemcpy(w, wh.data(), wh.size() * 2, cudaMemcpyHostToDevice));
    wh.clear(); wh.shrink_to_fit();
    std::vector<float> nh((size_t) D * NR);
    for (float& v : nh) v = 1.0f + 0.1f * nd(rng);
    float* wn = dev_alloc<float>(nh.size());
    CK(cudaMemcpy(wn, nh.data(), nh.size() * 4, cudaMemcpyHostToDevice));
    for (int T : toks) {
        std::vector<float> rh((size_t) T * D), bh((size_t) T * N), ih((size_t) T * HC);
        for (float& v : rh) v = nd(rng);
        for (float& v : bh) v = nd(rng) * 0.3f;
        for (float& v : ih) v = nd(rng);
        float* R0 = dev_alloc<float>(rh.size());
        float* R = dev_alloc<float>(rh.size());
        float* bo = dev_alloc<float>(bh.size());
        float* inj = dev_alloc<float>(ih.size());
        CK(cudaMemcpy(R0, rh.data(), rh.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(bo, bh.data(), bh.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(inj, ih.data(), ih.size() * 4, cudaMemcpyHostToDevice));
        float* lo = dev_alloc<float>((size_t) T * LR);
        float* rs = dev_alloc<float>((size_t) T * HC);
        float* inj_out = dev_alloc<float>((size_t) NR * T * HC);
        float* mixed = dev_alloc<float>((size_t) NR * T * N);
        float* xn = dev_alloc<float>((size_t) 8 * D * 2 + 4096);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
        CK(cudaMemcpyAsync(R, R0, rh.size() * 4, cudaMemcpyDeviceToDevice, cs));   // every launch from the same residual
        for (int r = 0; r < NR; ++r) {
            K::FusedGrArgs fa[K::kFusedGrMaxT];
            const uint16_t* wr = w + (size_t) r * per;
            for (int t = 0; t < T; ++t) {
                K::FusedGrArgs& a = fa[t];
                a.R = R + (size_t) t * D; a.R_out = R + (size_t) t * D; a.apply = true;
                a.bo_prev = bo + (size_t) t * N; a.inj_prev = inj + (size_t) t * HC;
                a.w_norm = wn + (size_t) r * D; a.w_down = wr; a.w_up = wr + (size_t) LR * D;
                a.w_inject = wr + (size_t) LR * D + (size_t) D * LR;
                a.eps = 1e-6f; a.lo = lo + (size_t) t * LR; a.rs = rs + (size_t) t * HC;
                a.inject_out = inj_out + ((size_t) r * T + t) * HC; a.mixed = mixed + ((size_t) r * T + t) * N;
            }
            K::fused_gr_read_multi(fa, T, xn, cs);
        }
        CK(cudaStreamEndCapture(cs, &graph));
        CK(cudaGraphInstantiate(&exec, graph, 0));
        for (int k = 0; k < 3; ++k) CK(cudaGraphLaunch(exec, cs));
        CK(cudaStreamSynchronize(cs));
        const auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r) CK(cudaGraphLaunch(exec, cs));
        CK(cudaStreamSynchronize(cs));
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / ((double) reps * NR);
        std::vector<float> mh((size_t) NR * T * N), jh((size_t) NR * T * HC), rr(rh.size());
        CK(cudaMemcpy(mh.data(), mixed, mh.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(jh.data(), inj_out, jh.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rr.data(), R, rr.size() * 4, cudaMemcpyDeviceToHost));
        double sm = 0, sa = 0, sj = 0, sr = 0;
        for (float v : mh) { sm += v; sa += std::fabs(v); }
        for (float v : jh) sj += v;
        for (float v : rr) sr += std::fabs(v);
        std::printf("hc read T = %d: %.2f us per read   mixed sum %.6f |sum| %.4f inject %.6f |R| %.3f\n", T, us, sm, sa, sj, sr);
        if (const char* dump = std::getenv("BENCH_DUMP")) {
            const std::string fn = std::string(dump) + "." + std::to_string(T);
            if (std::FILE* f = std::fopen(fn.c_str(), "wb")) {
                std::fwrite(mh.data(), 4, mh.size(), f); std::fwrite(jh.data(), 4, jh.size(), f); std::fwrite(rr.data(), 4, rr.size(), f);
                std::fclose(f);
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
        cudaFree(R0); cudaFree(R); cudaFree(bo); cudaFree(inj); cudaFree(lo); cudaFree(rs); cudaFree(inj_out); cudaFree(mixed); cudaFree(xn);
    }
    cudaFree(w); cudaFree(wn);
    return 0;
}

// The prompt path's block selection: the warp scorer against the tensor-core one (scores and the selected cells),
// and the time of each and of the top-k, for 256 queries at a context of `blocks` x 4 cells.
int bench_select(const std::vector<int>& blocks_list, int reps) {
    cudaStream_t cs;
    CK(cudaStreamCreate(&cs));
    std::mt19937 rng(31);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const K::QsaShapes s = K::qsa_real_shapes();
    const int NQ = 256;
    int failures = 0;
    for (int nb : blocks_list) {
        const int64_t max_blocks = nb + 1024;
        std::vector<float> ph((size_t) (nb + 8) * 128), qh((size_t) NQ * 4 * 128), dh(128);
        for (float& v : ph) v = nd(rng);
        for (float& v : qh) v = nd(rng) * 0.3f;
        for (float& v : dh) v = nd(rng);
        // some keys near-duplicates of others (near-ties, as repeated text gives)
        for (int i = 0; i < nb / 50; ++i) {
            const int a = rng() % nb, b2 = rng() % nb;
            for (int d = 0; d < 128; ++d) ph[(size_t) a * 128 + d] = ph[(size_t) b2 * 128 + d] * (1.0f + 1e-6f * (float) (d % 3));
        }
        std::vector<int32_t> sh((size_t) NQ * K::kStepCount);
        for (int q = 0; q < NQ; ++q) K::qsa_step_fill(sh.data() + (size_t) q * K::kStepCount, (int64_t) nb * 4 - NQ + q, s);
        float* pooled = dev_alloc<float>(ph.size());
        float* qd = dev_alloc<float>(qh.size());
        float* dead = dev_alloc<float>(128);
        int32_t* steps = dev_alloc<int32_t>(sh.size());
        CK(cudaMemcpy(pooled, ph.data(), ph.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(qd, qh.data(), qh.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dead, dh.data(), 128 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(steps, sh.data(), sh.size() * 4, cudaMemcpyHostToDevice));
        const size_t ns = (size_t) NQ * max_blocks;
        float* sc_w = dev_alloc<float>(ns);
        float* sc_t = dev_alloc<float>(ns);
        const int64_t cap = K::qsa_selection_width((int64_t) 1 << 40, s);
        int32_t* ids_w = dev_alloc<int32_t>((size_t) NQ * cap);
        int32_t* ids_t = dev_alloc<int32_t>((size_t) NQ * cap);
        CK(cudaMemset(sc_w, 0, ns * 4));
        CK(cudaMemset(sc_t, 0, ns * 4));
        const int64_t active = sh[(size_t) (NQ - 1) * K::kStepCount + K::kStepNBid] + 1;
        auto timed = [&](auto&& fn) {
            fn();
            CK(cudaStreamSynchronize(cs));
            const auto t0 = Clock::now();
            for (int r = 0; r < reps; ++r) fn();
            CK(cudaStreamSynchronize(cs));
            return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
        };
        const double ms_w = timed([&] { K::qsa_block_scores(pooled, dead, qd, steps, NQ, max_blocks, s, sc_w, cs, active); });
        bool tc_ran = true;
        const double ms_t = timed([&] { tc_ran = K::qsa_block_scores_tc(pooled, dead, qd, steps, NQ, max_blocks, s, sc_t, cs, active) && tc_ran; });
        const double ms_k = timed([&] { K::qsa_block_topk(sc_w, steps, NQ, max_blocks, cap, s, ids_w, cs, active); });
        K::qsa_block_topk(sc_t, steps, NQ, max_blocks, cap, s, ids_t, cs, active);
        CK(cudaStreamSynchronize(cs));
        std::printf("select, %d blocks (%d cells), 256 queries: warp scores %.2f ms, tensor-core scores %.2f ms%s, top-k %.2f ms\n",
                    nb, nb * 4, ms_w, ms_t, tc_ran ? "" : " (NOT RUN on this card)", ms_k);
        if (tc_ran) {
            std::vector<float> a(ns), b(ns);
            CK(cudaMemcpy(a.data(), sc_w, ns * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), sc_t, ns * 4, cudaMemcpyDeviceToHost));
            double max_abs = 0, max_ref = 0, sum_abs = 0;
            size_t n = 0;
            for (int q = 0; q < NQ; ++q) {
                const int nbid = sh[(size_t) q * K::kStepCount + K::kStepNBid];
                for (int bb = 0; bb <= nbid && bb < max_blocks; ++bb) {
                    const double d = std::fabs((double) a[(size_t) q * max_blocks + bb] - (double) b[(size_t) q * max_blocks + bb]);
                    max_abs = std::max(max_abs, d);
                    max_ref = std::max(max_ref, (double) std::fabs(a[(size_t) q * max_blocks + bb]));
                    sum_abs += d;
                    ++n;
                }
            }
            std::vector<int32_t> ia((size_t) NQ * cap), ib((size_t) NQ * cap);
            CK(cudaMemcpy(ia.data(), ids_w, ia.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ib.data(), ids_t, ib.size() * 4, cudaMemcpyDeviceToHost));
            int same_q = 0;
            double diff_cells = 0;
            for (int q = 0; q < NQ; ++q) {
                const int w = sh[(size_t) q * K::kStepCount + K::kStepWidth];
                int d = 0;
                for (int i = 0; i < w; ++i) d += ia[(size_t) q * cap + i] != ib[(size_t) q * cap + i];
                same_q += d == 0;
                diff_cells += d;
            }
            std::printf("    scores: max |diff| %.3e (mean %.3e) on scores up to %.1f; selections: %d of %d queries identical, "
                        "%.2f cells differ per query on average (of %d)\n", max_abs, sum_abs / (double) n, max_ref, same_q, NQ,
                        diff_cells / NQ, (int) sh[K::kStepWidth]);
            if (max_abs > 1e-3 * max_ref) ++failures;
        }
        cudaFree(pooled); cudaFree(qd); cudaFree(dead); cudaFree(steps); cudaFree(sc_w); cudaFree(sc_t); cudaFree(ids_w); cudaFree(ids_t);
    }
    return failures;
}

// Q8_0 GEMVs of the decode window: NM matrices of each shape (cold, as a window's layers are), one call each per
// graph launch.
int bench_gemv(const std::vector<int>& toks, int reps) {
    struct Shape { const char* name; int n_in, n_out, nm; };
    const Shape shapes[] = {{"qkv 2048->8192", 2048, 8192, 30}, {"gate 2048->4096", 2048, 4096, 30}, {"out 4096->2048", 4096, 2048, 30},
                            {"k/v 2048->512", 2048, 512, 60},  {"sh down 512->2048", 512, 2048, 60},
                            {"head 2048->151k", 2048, 151936, 2}};
    cudaStream_t cs;
    CK(cudaStreamCreate(&cs));
    std::mt19937 rng(11);
    int failures = 0;
    for (const Shape& sh : shapes) {
        const size_t row_bytes = (size_t) (sh.n_in / 32) * 34, mat = row_bytes * sh.n_out;
        std::vector<uint8_t> host(mat * sh.nm);
        {
            uint64_t s = 0x9E3779B97F4A7C15ull ^ (uint64_t) sh.n_out;
            uint64_t* p = (uint64_t*) host.data();
            for (size_t i = 0; i < host.size() / 8; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; p[i] = s; }
            for (size_t b = 0; b + 34 <= host.size(); b += 34) host[b + 1] = 0x18 | (host[b + 1] & 0x03);
        }
        uint8_t* w = dev_alloc<uint8_t>(host.size());
        CK(cudaMemcpy(w, host.data(), host.size(), cudaMemcpyHostToDevice));
        host.clear();
        host.shrink_to_fit();
        for (int T : toks) {
            std::vector<float> xh((size_t) T * sh.n_in);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float& v : xh) v = nd(rng);
            float* x = dev_alloc<float>(xh.size());
            CK(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
            uint8_t* xq = dev_alloc<uint8_t>((size_t) T * (sh.n_in / 32) * 36);
            K::quantize_q8_1_rows(x, T, sh.n_in, xq, cs);
            const size_t out_floats = (size_t) sh.nm * T * sh.n_out;
            float* out = dev_alloc<float>(out_floats);
            std::vector<float> ref(out_floats), got(out_floats);
            std::printf("%-18s T = %d (%.1f MB):", sh.name, T, mat / 1e6);
            for (int rw : {0}) {   // (a rows-per-warp Q8_0 GEMV was tried here 2026-12-05: bitwise equal, not faster)
                CK(cudaMemset(out, 0, out_floats * 4));
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
                for (int m = 0; m < sh.nm; ++m)
                    K::native_mmvq(8, w + (size_t) m * mat, xq, out + (size_t) m * T * sh.n_out, sh.n_in, sh.n_out, T, cs);
                CK(cudaStreamEndCapture(cs, &graph));
                CK(cudaGraphInstantiate(&exec, graph, 0));
                for (int k = 0; k < 3; ++k) CK(cudaGraphLaunch(exec, cs));
                CK(cudaStreamSynchronize(cs));
                const int rr = std::max(4, reps * 30 / (sh.nm * std::max(1, sh.n_out / 2048)));
                const auto t0 = Clock::now();
                for (int r = 0; r < rr; ++r) CK(cudaGraphLaunch(exec, cs));
                CK(cudaStreamSynchronize(cs));
                const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / ((double) rr * sh.nm);
                CK(cudaGraphExecDestroy(exec));
                CK(cudaGraphDestroy(graph));
                CK(cudaMemcpy(got.data(), out, out_floats * 4, cudaMemcpyDeviceToHost));
                if (rw == 0) { ref = got; std::printf("  first %.2f us (%.0f GB/s)", us, mat / us / 1e3); }
                else {
                    size_t bad = 0;
                    for (size_t i = 0; i < out_floats; ++i) bad += std::memcmp(&ref[i], &got[i], 4) != 0;
                    failures += bad != 0;
                    std::printf("  rows %d: %.2f us%s", rw, us, bad ? " DIFFERS" : " =");
                }
            }
            std::printf("\n");
            cudaFree(x); cudaFree(xq); cudaFree(out);
        }
        cudaFree(w);
    }
    return failures;
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string what = argc > 1 ? argv[1] : "experts";
    std::vector<int> toks;
    {
        std::stringstream ss(argc > 2 ? argv[2] : "1,2,3,4");
        std::string t;
        while (std::getline(ss, t, ',')) toks.push_back(std::atoi(t.c_str()));
    }
    const int reps = argc > 3 ? std::atoi(argv[3]) : 200;
    if (const char* d = std::getenv("BENCH_DEVICE")) CK(cudaSetDevice(std::atoi(d)));
    int failures = 0;
    if (what == "experts") failures += bench_experts(toks, reps);
    else if (what == "gemv") failures += bench_gemv(toks, reps);
    else if (what == "route") failures += bench_route(toks, reps);
    else if (what == "hc") failures += bench_hc(toks, reps);
    else if (what == "select") failures += bench_select(toks, std::max(1, reps / 20));
    else { std::fprintf(stderr, "usage: q4opt_bench experts [tokens=1,2,3,4] [reps]\n"); return 2; }
    std::printf(failures ? "FAILED\n" : "ok\n");
    return failures ? 1 : 0;
}
