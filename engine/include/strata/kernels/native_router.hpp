#pragma once
#include <cstdint>

namespace strata::kernels {
// Configure before session capture. Existing graphs retain their selected kernels.
// This experiment is off by default and does not modify the legacy router.
void native_router_set_enabled(bool enabled);
bool native_router_enabled();

// Pinned CUDA topk-moe contract for ONE token, 512 experts, top 10, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads 512 finite F32 logits; writes 10 I32 IDs and 10 F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
/// n_tok rows at once (logits [n,512], ids/weights [n,10]); each row exactly as the single call.
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
/// native_router_top10_multi and the all-resident plan of the rows' entries (verify_kernels.hpp's resident_plan with
/// no skip word: n_entries = n_tok x K) in one launch, 1..8 rows; ids, weights and plan bitwise the two calls'.
bool native_route_plan_supported(int n_tok);
void native_route_plan(const float* logits, int32_t* ids, float* weights, int n_tok, const int32_t* res_layer, int n_expert,
                       const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                       long long capx, void* stream);
}
