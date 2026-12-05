// include/strata/kernels/cpu/kq_avx512.hpp - glados: AVX-512BW multi-token dot products for UD-Q4_K_XL's expert
// formats (Q4_K gate/up; Q5_1 / Q8_0 down).  See src/kernels/cpu/kq_avx512.cpp.  Call only where cpu_avx512bw_ok().
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// Q4_K (12) for gate/up; Q5_1 (7), Q8_0 (8) for down.
bool kq512_supported(int ggml_type) noexcept;
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1), any number of tokens (Q4_K, Q8_K activations).
void kq512_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1) (Q5_1 against Q8_1, Q8_0 against Q8_0; n % 64 == 0, n <= 2560).
void kq512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
