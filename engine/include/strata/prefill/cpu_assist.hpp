// include/strata/prefill/cpu_assist.hpp - the CPU's share of a prompt chunk's routed experts (glados).
//
// The prompt path streams every expert the GPU cache does not hold over PCIe, once per chunk.  On a narrow link
// (a V100 trained at PCIe 3.0 x4: 3.2 GB/s, ~1 ms per 3 MB expert) that is ~17 s per chunk whatever its length, while
// the CPU sits idle.  Here the CPU computes the experts whose few tokens do not pay for their copy - with ggml-cpu's
// arithmetic, the same rows the decode path's CPU experts compute - while the GPU computes the cached ones and the
// streamed rest.  One layer at a time: the host hands a job over, enqueues the GPU's experts, then waits for it.
//
// STRATA_PF_CPU=0 turns it off; STRATA_PF_CPU_THREADS sets the workers (default: one per physical core but the
// host's); STRATA_PF_CPU_LOG=1 prints one line per chunk.
#pragma once

#include "strata/kernels/cpu/native_expert.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::prefill {

struct CpuAssistJob {
    const strata::kernels::cpu::NativeFmt* f = nullptr;
    const uint16_t* x16 = nullptr;     ///< T x n_embd FP16 activations (the layer's MoE input)
    int64_t T = 0;
    struct Expert { const uint8_t* blob; int32_t row0, n; };
    std::vector<Expert> experts;       ///< rows [row0, row0 + n) of the CPU's row table, one expert each
    std::vector<int32_t> tok;          ///< the CPU rows' tokens
    float* rows = nullptr;             ///< rows x n_embd: each CPU row's expert output
    /// Partial mode: part[t] = sum over token t's CPU rows of w * row, from the CSR (ptr: T + 1, idx / w per row).
    /// Without it the rows themselves are the result.
    float* part = nullptr;
    std::vector<int32_t> ptr, idx;
    std::vector<float> wgt;
    /// Run by one worker before any reads x16 (the wait for its download), the others wait for it.
    void (*before)(void*) = nullptr;
    void* before_arg = nullptr;
};

class CpuAssist {
public:
    /// The process's assist pool, created on first use (nullptr when off or unavailable).
    static CpuAssist* get();
    int threads() const { return (int) workers_.size(); }
    /// Start `job` on the workers (returns at once; the job must live until wait()).
    void start(CpuAssistJob* job);
    /// Block until the job is done; returns its wall time in ms.
    double wait();
    /// The pool runs one job at a time, and a layer split runs its stages' prompt paths on their own threads (the
    /// next stage reads chunk c while this one reads c + 1): a stage holds this from its layer's split decision
    /// (which also reads the shared cost model) until it has waited for its job and updated the model.
    static std::mutex& job_mutex();
    ~CpuAssist();

private:
    CpuAssist(int n, const std::vector<int>& cores);
    void worker(int id, int core);
    struct Impl;
    Impl* impl_ = nullptr;
    std::vector<std::thread> workers_;
};

/// Measured cost model (ms) for the split, updated from each layer's measured CPU time.
struct CpuAssistModel {
    double a_ms = 0.012;      ///< per CPU expert (its weights read once), the whole pool
    double b_ms = 0.0075;     ///< per CPU row (token-expert), the whole pool
    double fixed_ms = 0.3;    ///< per layer with any CPU work (hand-over, reduce)
    double link_gbps = 3.0;   ///< host -> device, for one streamed expert's cost and the upload
    double scale = 1.0;       ///< measured / predicted, EMA
    /// the streamed side's correction: after each layer, whichever side finished first gets more of the next one
    double gpu_scale = 1.0;
};
CpuAssistModel& cpu_assist_model();

}  // namespace strata::prefill
