// include/strata/core/model_dims.hpp - the model geometry this engine binary is compiled for.
//
// The engine was written for ONE model (Qwen3.8-Flash-Next) and many kernels carry its sizes as compile-time
// constants (tile widths, shared-memory arrays, static asserts).  This header is the single place those sizes come
// from.  The default is Qwen3.8-Flash-Next; configuring with -DSTRATA_MODEL=qwen4-35b-a3b defines
// STRATA_MODEL_Q4_35B and builds the engine for Qwen4-35B-A3B (same qwen4exp architecture, smaller everywhere):
//
//                         Qwen3.8-Flash-Next   Qwen4-35B-A3B
//   n_embd                      2560               2048
//   layers                        48                 40     (+1 MTP layer in the GGUF, blk.40)
//   GDN v heads                   48                 32     (k heads 16, state 128 in both)
//   QSA q heads                   24                 16     (kv heads 2, head_dim 256 in both)
//   hc_lr                        320                256     (hc = 4 in both)
//   experts / used           512 / 10            256 / 8
//   expert ff                    640                512     (shared expert ff the same)
//   PLE head dim                 160                128     (16 heads in both: 16 x head dim = n_embd)
//   PLE table rows       320,001,536        160,003,584
//
// A binary built for one refuses the other's GGUF (gguf_reader.hpp's architecture guard reads these values).
#pragma once

#include <cstdint>

namespace strata::dims {

#if defined(STRATA_MODEL_Q4_35B)
inline constexpr int N_EMBD = 2048;
inline constexpr int N_LAYERS = 40;
inline constexpr int SSM_V_HEADS = 32;
inline constexpr int N_HEAD = 16;
inline constexpr int HC_LR = 256;
inline constexpr int N_EXPERT = 256;
inline constexpr int N_EXPERT_USED = 8;
inline constexpr int N_FF = 512;
inline constexpr int PLE_HEAD_DIM = 128;
inline constexpr uint64_t PLE_TABLE_ROWS = 160003584ull;
inline constexpr const char* MODEL_NAME = "Qwen4-35B-A3B";
#else
inline constexpr int N_EMBD = 2560;
inline constexpr int N_LAYERS = 48;
inline constexpr int SSM_V_HEADS = 48;
inline constexpr int N_HEAD = 24;
inline constexpr int HC_LR = 320;
inline constexpr int N_EXPERT = 512;
inline constexpr int N_EXPERT_USED = 10;
inline constexpr int N_FF = 640;
inline constexpr int PLE_HEAD_DIM = 160;
inline constexpr uint64_t PLE_TABLE_ROWS = 320001536ull;
inline constexpr const char* MODEL_NAME = "Qwen3.8-Flash-Next";
#endif

// the same in both models
inline constexpr int HC = 4;
inline constexpr int N_HEAD_KV = 2;
inline constexpr int HEAD_DIM = 256;
inline constexpr int SSM_STATE = 128;
inline constexpr int SSM_K_HEADS = 16;
inline constexpr int QSA_INTERVAL = 4;

// derived
inline constexpr int HC_DIM = HC * N_EMBD;                                   // 10240 / 8192
inline constexpr int SSM_VALUE_DIM = SSM_STATE * SSM_V_HEADS;                // 6144 / 4096
inline constexpr int SSM_CONV_CH = 2 * SSM_STATE * SSM_K_HEADS + SSM_VALUE_DIM;  // 10240 / 8192
inline constexpr int QSA_G = N_HEAD / N_HEAD_KV;                             // 12 / 8 query heads per kv head
inline constexpr int Q_DIM = N_HEAD * HEAD_DIM;                              // 6144 / 4096
inline constexpr int Q_FULL = 2 * Q_DIM;                                     // 12288 / 8192 (q | gate per head)
inline constexpr int N_QSA_LAYERS = N_LAYERS / QSA_INTERVAL;                 // 12 / 10
inline constexpr int N_GDN_LAYERS = N_LAYERS - N_QSA_LAYERS;                 // 36 / 30
inline constexpr int N_FF2 = 2 * N_FF;                                       // gate|up rows: 1280 / 1024

static_assert(N_EMBD % 256 == 0 && N_FF % 256 == 0, "K-quant rows need multiples of 256");
static_assert(HC_LR % 32 == 0 && PLE_HEAD_DIM % 32 == 0, "block rows");
static_assert(16 * PLE_HEAD_DIM == N_EMBD, "the PLE's 16 heads make one n_embd row");

}  // namespace strata::dims
