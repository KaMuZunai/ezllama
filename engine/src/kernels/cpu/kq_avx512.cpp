// src/kernels/cpu/kq_avx512.cpp - glados: AVX-512BW multi-token dot products for Unsloth UD-Q4_K_XL's expert formats
// (Q4_K gate/up against Q8_K activations; Q5_1 down against Q8_1, Q8_0 down against Q8_0), for CPUs with AVX-512BW
// but without VNNI (Skylake-SP / Cascade Lake without it), where ggml-cpu runs these formats on its AVX2 branch.
//
// The integer part of every block is ggml's (the same products of the same 8-bit values, exact), two 32-value groups
// per 512-bit register instead of one per 256-bit one; only the float sums run in another order, so a row's result
// differs from ggml's in the last bits (~1e-7 relative).  The weights are unpacked once per row for up to 8 tokens.
#include "strata/kernels/cpu/kq_avx512.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

constexpr int MT = 8;   // tokens per pass over a row

inline float h2f(const void* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}

// vpermw indices: [2j x16 | 2j+1 x16].  Built where they are used, not as a namespace-scope constant: that would
// be initialised at program start with AVX-512 instructions, on every CPU - an illegal instruction before main() on
// one without AVX-512, which this file's kernels are otherwise never called on (kq512_supported).
inline __m512i scale_idx(int j) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16((short) (2 * j))),
                              _mm256_set1_epi16((short) (2 * j + 1)), 1);
}

// ---- Q4_K x Q8_K: one row against m <= MT tokens
inline void q4k_row(const block_q4_K* x, int nb, const block_q8_K* const* y, int m, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    __m512 acc[MT];
    __m128 accm[MT];
    const __m512i kIdx[4] = {scale_idx(0), scale_idx(1), scale_idx(2), scale_idx(3)};
    for (int t = 0; t < m; ++t) { acc[t] = _mm512_setzero_ps(); accm[t] = _mm_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        const float xd = h2f((const uint8_t*) &x[i]), xdmin = h2f((const uint8_t*) &x[i] + 2);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i ms16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) utmp));   // 8 scales, 8 mins
        const __m128i mins = _mm256_extracti128_si256(ms16, 1);
        const __m512i sc512 = _mm512_castsi256_si512(ms16);
        __m512i W[4], S[4];
        for (int j = 0; j < 4; ++j) {
            const __m256i v = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32 * j));
            const __m512i vv = _mm512_inserti64x4(_mm512_castsi256_si512(v), v, 1);
            // the low nibbles are values [64j, 64j+32), the high ones [64j+32, 64j+64)
            const __m512i sh = _mm512_mask_srli_epi16(vv, (__mmask32) 0xFFFF0000u, vv, 4);
            W[j] = _mm512_and_si512(sh, m4);
            S[j] = _mm512_permutexvar_epi16(kIdx[j], sc512);   // [scale 2j x16 | scale 2j+1 x16]
        }
        for (int t = 0; t < m; ++t) {
            const block_q8_K* yb = y[t] + i;
            __m512i sumi = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                const __m512i q = _mm512_loadu_si512((const void*) (yb->qs + 64 * j));
                sumi = _mm512_add_epi32(sumi, _mm512_madd_epi16(S[j], _mm512_maddubs_epi16(W[j], q)));
            }
            acc[t] = _mm512_fmadd_ps(_mm512_set1_ps(yb->d * xd), _mm512_cvtepi32_ps(sumi), acc[t]);
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) yb->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(-yb->d * xdmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)), accm[t]);
        }
    }
    for (int t = 0; t < m; ++t) {
        __m128 s = accm[t];
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_movehdup_ps(s));
        res[t] = _mm512_reduce_add_ps(acc[t]) + _mm_cvtss_f32(s);
    }
}

// ---- the down rows: a token's Q8_1 / Q8_0 blocks packed in pairs (64 bytes of quants, the two scales) once per call
struct PackedAct {
    alignas(64) int8_t q[2560 / 32 / 2][64];   // up to 2560 values (n % 64 == 0)
    alignas(64) float d[2560 / 32 / 2][16];    // [d0 x8 | d1 x8]
    alignas(64) float s[2560 / 32 / 2][16];    // Q8_1's s (d * sum q), [s0 | s1 | 0 ...] per pair (lane 0, 8)
};

inline void pack_q8_1(const void* act, int nb, PackedAct& p) {
    const block_q8_1* y = (const block_q8_1*) act;
    for (int b = 0; b < nb; b += 2) {
        std::memcpy(p.q[b / 2], y[b].qs, 32);
        std::memcpy(p.q[b / 2] + 32, y[b + 1].qs, 32);
        const float d0 = h2f((const uint8_t*) &y[b]), d1 = h2f((const uint8_t*) &y[b + 1]);
        for (int k = 0; k < 8; ++k) { p.d[b / 2][k] = d0; p.d[b / 2][8 + k] = d1; }
        for (int k = 0; k < 16; ++k) p.s[b / 2][k] = 0.f;
        p.s[b / 2][0] = h2f((const uint8_t*) &y[b] + 2);
        p.s[b / 2][8] = h2f((const uint8_t*) &y[b + 1] + 2);
    }
}
inline void pack_q8_0(const void* act, int nb, PackedAct& p) {
    const block_q8_0* y = (const block_q8_0*) act;
    for (int b = 0; b < nb; b += 2) {
        std::memcpy(p.q[b / 2], y[b].qs, 32);
        std::memcpy(p.q[b / 2] + 32, y[b + 1].qs, 32);
        const float d0 = h2f(&y[b].d), d1 = h2f(&y[b + 1].d);
        for (int k = 0; k < 8; ++k) { p.d[b / 2][k] = d0; p.d[b / 2][8 + k] = d1; }
    }
}

inline __m256i bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    std::memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101,
                                                0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    return _mm256_and_si256(_mm256_set1_epi8(0xF), bytes);
}

// Q5_1 x Q8_1, one row, m tokens (packed)
inline void q5_1_row(const block_q5_1* x, int nb, const PackedAct* const* pa, int m, float* res) {
    const __m512i ones = _mm512_set1_epi16(1);
    __m512 acc[MT];
    for (int t = 0; t < m; ++t) acc[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; b += 2) {
        __m256i q0 = _mm256_or_si256(bytes_from_nibbles_32(x[b].qs),
                                     _mm256_and_si256(bytes_from_bits_32(x[b].qh), _mm256_set1_epi8(0x10)));
        __m256i q1 = _mm256_or_si256(bytes_from_nibbles_32(x[b + 1].qs),
                                     _mm256_and_si256(bytes_from_bits_32(x[b + 1].qh), _mm256_set1_epi8(0x10)));
        const __m512i W = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
        const float d0 = h2f((const uint8_t*) &x[b]), d1 = h2f((const uint8_t*) &x[b + 1]);
        const float m0 = h2f((const uint8_t*) &x[b] + 2), m1 = h2f((const uint8_t*) &x[b + 1] + 2);
        const __m512 Wd = _mm512_insertf32x8(_mm512_set1_ps(d0), _mm256_set1_ps(d1), 1);
        const __m512 Wm = _mm512_insertf32x8(_mm512_set1_ps(m0), _mm256_set1_ps(m1), 1);
        for (int t = 0; t < m; ++t) {
            const PackedAct& p = *pa[t];
            const __m512i q = _mm512_load_si512((const void*) p.q[b / 2]);
            const __m512 f = _mm512_cvtepi32_ps(_mm512_madd_epi16(ones, _mm512_maddubs_epi16(W, q)));
            acc[t] = _mm512_fmadd_ps(f, _mm512_mul_ps(Wd, _mm512_load_ps(p.d[b / 2])), acc[t]);
            acc[t] = _mm512_fmadd_ps(Wm, _mm512_load_ps(p.s[b / 2]), acc[t]);   // lanes 0 and 8: m * s
        }
    }
    for (int t = 0; t < m; ++t) res[t] = _mm512_reduce_add_ps(acc[t]);
}

// Q8_0 x Q8_0, one row, m tokens (packed)
inline void q8_0_row(const block_q8_0* x, int nb, const PackedAct* const* pa, int m, float* res) {
    const __m512i ones = _mm512_set1_epi16(1);
    __m512 acc[MT];
    for (int t = 0; t < m; ++t) acc[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; b += 2) {
        const __m256i x0 = _mm256_loadu_si256((const __m256i*) x[b].qs);
        const __m256i x1 = _mm256_loadu_si256((const __m256i*) x[b + 1].qs);
        const __m512i X = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);
        const __mmask64 neg = _mm512_movepi8_mask(X);
        const __m512i ax = _mm512_abs_epi8(X);
        const __m512 Wd = _mm512_insertf32x8(_mm512_set1_ps(h2f(&x[b].d)), _mm256_set1_ps(h2f(&x[b + 1].d)), 1);
        for (int t = 0; t < m; ++t) {
            const PackedAct& p = *pa[t];
            const __m512i q = _mm512_load_si512((const void*) p.q[b / 2]);
            const __m512i sy = _mm512_mask_sub_epi8(q, neg, _mm512_setzero_si512(), q);
            const __m512 f = _mm512_cvtepi32_ps(_mm512_madd_epi16(ones, _mm512_maddubs_epi16(ax, sy)));
            acc[t] = _mm512_fmadd_ps(f, _mm512_mul_ps(Wd, _mm512_load_ps(p.d[b / 2])), acc[t]);
        }
    }
    for (int t = 0; t < m; ++t) res[t] = _mm512_reduce_add_ps(acc[t]);
}

}  // namespace

bool kq512_supported(int type) noexcept { return type == 12 || type == 7 || type == 8; }

void kq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    (void) type;   // Q4_K only (the caller checks)
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += MT) {
        const int m = nt - t0 < MT ? nt - t0 : MT;
        const block_q8_K* y[MT];
        for (int t = 0; t < m; ++t) y[t] = (const block_q8_K*) act[t0 + t];
        float g[MT], u[MT];
        for (int r = r0; r < r1; ++r) {
            q4k_row((const block_q4_K*) (blob + (size_t) r * gu_row), nb, y, m, g);
            q4k_row((const block_q4_K*) (blob + up_off + (size_t) r * gu_row), nb, y, m, u);
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

void kq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    const int nb = n / 32;
    thread_local PackedAct packs[MT];
    for (int t0 = 0; t0 < nt; t0 += MT) {
        const int m = nt - t0 < MT ? nt - t0 : MT;
        const PackedAct* pa[MT];
        for (int t = 0; t < m; ++t) {
            if (type == 7) pack_q8_1(act[t0 + t], nb, packs[t]);
            else pack_q8_0(act[t0 + t], nb, packs[t]);
            pa[t] = &packs[t];
        }
        float s[MT];
        for (int r = r0; r < r1; ++r) {
            if (type == 7) q5_1_row((const block_q5_1*) (w + (size_t) r * row_bytes), nb, pa, m, s);
            else q8_0_row((const block_q8_0*) (w + (size_t) r * row_bytes), nb, pa, m, s);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
        }
    }
}

}  // namespace strata::kernels::cpu
