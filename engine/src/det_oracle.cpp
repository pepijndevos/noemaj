#include "det_model.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace det {

namespace {

constexpr int32_t kCpuPrefillChunk = 16;

// Exact associative int32 W8A8 matrix-vector multiply (scalar reference, no FMA, exact scale order).
__attribute__((noipa))
void matvec_w8a8_scalar(const W8Matrix & W, const int8_t * qx, float scale_x, float * y) {
    const int32_t rows = W.rows;
    const int32_t cols = W.cols;
    for (int32_t r = 0; r < rows; ++r) {
        const int8_t * wr = W.data.data() + static_cast<size_t>(r) * cols;
        int32_t acc = 0;
        for (int32_t c = 0; c < cols; ++c) {
            acc += static_cast<int32_t>(wr[c]) * static_cast<int32_t>(qx[c]);
        }
        const float combined_scale = W.scale[r] * scale_x;
        y[r] = static_cast<float>(acc) * combined_scale;
    }
}

// Exact deterministic per-group (G=64) W4A8 matvec (fixed ascending group order).
__attribute__((noipa))
void matvec_w4a8_scalar(const W8Matrix & W, const int8_t * qx, float scale_x, float * y) {
    constexpr int32_t G = 64;
    const int32_t rows = W.rows;
    const int32_t cols = W.cols;
    const int32_t ng = cols / G;
    for (int32_t r = 0; r < rows; ++r) {
        const uint8_t * wr = W.w4_data.data() + static_cast<size_t>(r) * (cols / 2);
        const float * gs = W.w4_scale.data() + static_cast<size_t>(r) * ng;
        float sum = 0.0f;
        for (int32_t g = 0; g < ng; ++g) {
            const uint8_t * gp = wr + g * (G / 2);
            const int8_t * xp = qx + g * G;
            int32_t acc = 0;
            for (int32_t k = 0; k < G / 2; ++k) {
                const uint8_t packed = gp[k];
                const int32_t w0 = static_cast<int32_t>(packed & 0x0FU) - 8;
                const int32_t w1 = static_cast<int32_t>(packed >> 4U) - 8;
                acc += w0 * static_cast<int32_t>(xp[2 * k + 0]);
                acc += w1 * static_cast<int32_t>(xp[2 * k + 1]);
            }
            sum = sum + (static_cast<float>(acc) * (gs[g] * scale_x));
        }
        y[r] = sum;
    }
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
inline void xor_bias_u8(const int8_t * qx, uint8_t * qx_u8, int32_t cols) {
    const int32_t cols64 = cols & ~63;
    const __m512i v_bias = _mm512_set1_epi8(static_cast<char>(0x80));
    int32_t c0 = 0;
    for (; c0 < cols64; c0 += 64) {
        __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(qx + c0));
        _mm512_storeu_si512(reinterpret_cast<__m512i *>(qx_u8 + c0), _mm512_xor_si512(v, v_bias));
    }
    for (; c0 < cols; ++c0) {
        qx_u8[c0] = static_cast<uint8_t>(static_cast<uint8_t>(qx[c0]) ^ 0x80U);
    }
}

// Exact 0-bit-identical AVX-512 VNNI W8A8 matvec (4-row unrolled).
__attribute__((noipa))
void matvec_w8a8_vnni(const W8Matrix & W, const int8_t * qx, uint8_t * qx_u8, float scale_x, float * y) {
    const int32_t rows = W.rows;
    const int32_t cols = W.cols;
    const int32_t cols64 = cols & ~63;
    xor_bias_u8(qx, qx_u8, cols);

    int32_t r = 0;
    for (; r + 3 < rows; r += 4) {
        const int8_t * w0 = W.data.data() + static_cast<size_t>(r + 0) * cols;
        const int8_t * w1 = W.data.data() + static_cast<size_t>(r + 1) * cols;
        const int8_t * w2 = W.data.data() + static_cast<size_t>(r + 2) * cols;
        const int8_t * w3 = W.data.data() + static_cast<size_t>(r + 3) * cols;

        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512();
        __m512i a3 = _mm512_setzero_si512();

        for (int32_t c = 0; c < cols64; c += 64) {
            const __m512i vx = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(qx_u8 + c));
            a0 = _mm512_dpbusd_epi32(a0, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(w0 + c)));
            a1 = _mm512_dpbusd_epi32(a1, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(w1 + c)));
            a2 = _mm512_dpbusd_epi32(a2, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(w2 + c)));
            a3 = _mm512_dpbusd_epi32(a3, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(w3 + c)));
        }

        int32_t s0 = _mm512_reduce_add_epi32(a0);
        int32_t s1 = _mm512_reduce_add_epi32(a1);
        int32_t s2 = _mm512_reduce_add_epi32(a2);
        int32_t s3 = _mm512_reduce_add_epi32(a3);

        for (int32_t c = cols64; c < cols; ++c) {
            const int32_t xu = static_cast<int32_t>(qx_u8[c]);
            s0 += xu * static_cast<int32_t>(w0[c]);
            s1 += xu * static_cast<int32_t>(w1[c]);
            s2 += xu * static_cast<int32_t>(w2[c]);
            s3 += xu * static_cast<int32_t>(w3[c]);
        }

        s0 -= 128 * W.row_sum[r + 0];
        s1 -= 128 * W.row_sum[r + 1];
        s2 -= 128 * W.row_sum[r + 2];
        s3 -= 128 * W.row_sum[r + 3];

        y[r + 0] = static_cast<float>(s0) * (W.scale[r + 0] * scale_x);
        y[r + 1] = static_cast<float>(s1) * (W.scale[r + 1] * scale_x);
        y[r + 2] = static_cast<float>(s2) * (W.scale[r + 2] * scale_x);
        y[r + 3] = static_cast<float>(s3) * (W.scale[r + 3] * scale_x);
    }

    for (; r < rows; ++r) {
        const int8_t * wr = W.data.data() + static_cast<size_t>(r) * cols;
        __m512i acc = _mm512_setzero_si512();
        for (int32_t c = 0; c < cols64; c += 64) {
            const __m512i vx = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(qx_u8 + c));
            acc = _mm512_dpbusd_epi32(acc, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wr + c)));
        }
        int32_t s = _mm512_reduce_add_epi32(acc);
        for (int32_t c = cols64; c < cols; ++c) {
            s += static_cast<int32_t>(qx_u8[c]) * static_cast<int32_t>(wr[c]);
        }
        s -= 128 * W.row_sum[r];
        y[r] = static_cast<float>(s) * (W.scale[r] * scale_x);
    }
}

// Register-blocked AVX-512 VNNI W8A8 GEMM tile: computes `rows x TB` outputs reading each weight row ONCE!
template <int TB>
__attribute__((noipa))
void matmat_w8a8_vnni_tile(const W8Matrix & W, const uint8_t * qx_u8, int32_t x_stride,
                           const float * scale_x, float * y, int32_t y_stride) {
    const int32_t rows = W.rows;
    const int32_t cols = W.cols;
    const int32_t cols64 = cols & ~63;

    const uint8_t * xp[TB];
    for (int t = 0; t < TB; ++t) xp[t] = qx_u8 + static_cast<size_t>(t) * x_stride;

    for (int32_t r = 0; r < rows; ++r) {
        const int8_t * wr = W.data.data() + static_cast<size_t>(r) * cols;
        __m512i acc[TB];
        for (int t = 0; t < TB; ++t) acc[t] = _mm512_setzero_si512();

        for (int32_t c = 0; c < cols64; c += 64) {
            const __m512i vw = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wr + c));
            for (int t = 0; t < TB; ++t) {
                const __m512i vx = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(xp[t] + c));
                acc[t] = _mm512_dpbusd_epi32(acc[t], vx, vw);
            }
        }

        const int32_t bias = 128 * W.row_sum[r];
        const float sw = W.scale[r];
        for (int t = 0; t < TB; ++t) {
            int32_t s = _mm512_reduce_add_epi32(acc[t]);
            for (int32_t c = cols64; c < cols; ++c) {
                s += static_cast<int32_t>(xp[t][c]) * static_cast<int32_t>(wr[c]);
            }
            s -= bias;
            y[static_cast<size_t>(t) * y_stride + r] = static_cast<float>(s) * (sw * scale_x[t]);
        }
    }
}

// Vectorized AVX-512 VNNI W4A8 matmat (G=64): uses w_u8 = (w + 8) in [1, 15] directly with signed qx!
// Pre-splits each 64-byte group of qx into [even_32, odd_32] so unpacking nibbles needs zero shuffles!
// Register-blocked in TB chunks + 4-row unrolled for M==1, with zero per-call heap allocations.
template <int TB>
__attribute__((noipa))
void matmat_w4a8_vnni_tile(const W8Matrix & W, const int8_t * qx_split, const int32_t * qx_gsum,
                           const float * scale_x, float * y, int32_t y_stride) {
    constexpr int32_t G = 64;
    const int32_t rows = W.rows;
    const int32_t cols = W.cols;
    const int32_t ng = cols / G;
    const __m256i v_mask = _mm256_set1_epi8(0x0F);

    for (int32_t r = 0; r < rows; ++r) {
        const uint8_t * wr = W.w4_data.data() + static_cast<size_t>(r) * (cols / 2);
        const float * gs = W.w4_scale.data() + static_cast<size_t>(r) * ng;
        float sums[TB];
        for (int t = 0; t < TB; ++t) sums[t] = 0.0f;

        for (int32_t g = 0; g < ng; ++g) {
            const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr + g * 32));
            const __m256i lo = _mm256_and_si256(p, v_mask);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), v_mask);
            const __m512i w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            const float gscale = gs[g];

            for (int t = 0; t < TB; ++t) {
                const __m512i vx = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i *>(qx_split + static_cast<size_t>(t) * cols + g * G));
                const __m512i acc_v = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, vx);
                const int32_t acc = _mm512_reduce_add_epi32(acc_v) - qx_gsum[static_cast<size_t>(t) * ng + g];
                sums[t] = sums[t] + (static_cast<float>(acc) * (gscale * scale_x[t]));
            }
        }
        for (int t = 0; t < TB; ++t) {
            y[static_cast<size_t>(t) * y_stride + r] = sums[t];
        }
    }
}

__attribute__((noipa))
void matvec_w4a8_vnni_4row(const W8Matrix & W, const int8_t * qx_split, const int32_t * qx_gsum,
                           float scale_x, float * y) {
    constexpr int32_t G = 64;
    const int32_t rows = W.rows;
    const int32_t cols = W.cols;
    const int32_t ng = cols / G;
    const int32_t row_bytes = cols / 2;
    const __m256i v_mask = _mm256_set1_epi8(0x0F);

    int32_t r = 0;
    for (; r + 3 < rows; r += 4) {
        const uint8_t * wr0 = W.w4_data.data() + static_cast<size_t>(r + 0) * row_bytes;
        const uint8_t * wr1 = W.w4_data.data() + static_cast<size_t>(r + 1) * row_bytes;
        const uint8_t * wr2 = W.w4_data.data() + static_cast<size_t>(r + 2) * row_bytes;
        const uint8_t * wr3 = W.w4_data.data() + static_cast<size_t>(r + 3) * row_bytes;
        const float * gs0 = W.w4_scale.data() + static_cast<size_t>(r + 0) * ng;
        const float * gs1 = W.w4_scale.data() + static_cast<size_t>(r + 1) * ng;
        const float * gs2 = W.w4_scale.data() + static_cast<size_t>(r + 2) * ng;
        const float * gs3 = W.w4_scale.data() + static_cast<size_t>(r + 3) * ng;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        for (int32_t g = 0; g < ng; ++g) {
            const __m512i vx = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(qx_split + g * G));
            const int32_t gbias = qx_gsum[g];

            const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr0 + g * 32));
            const __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(p0, v_mask)),
                                                  _mm256_and_si256(_mm256_srli_epi16(p0, 4), v_mask), 1);
            const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr1 + g * 32));
            const __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(p1, v_mask)),
                                                  _mm256_and_si256(_mm256_srli_epi16(p1, 4), v_mask), 1);
            const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr2 + g * 32));
            const __m512i w2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(p2, v_mask)),
                                                  _mm256_and_si256(_mm256_srli_epi16(p2, 4), v_mask), 1);
            const __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr3 + g * 32));
            const __m512i w3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(p3, v_mask)),
                                                  _mm256_and_si256(_mm256_srli_epi16(p3, 4), v_mask), 1);

            const int32_t a0 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, vx)) - gbias;
            const int32_t a1 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, vx)) - gbias;
            const int32_t a2 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w2, vx)) - gbias;
            const int32_t a3 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w3, vx)) - gbias;

            s0 = s0 + (static_cast<float>(a0) * (gs0[g] * scale_x));
            s1 = s1 + (static_cast<float>(a1) * (gs1[g] * scale_x));
            s2 = s2 + (static_cast<float>(a2) * (gs2[g] * scale_x));
            s3 = s3 + (static_cast<float>(a3) * (gs3[g] * scale_x));
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < rows; ++r) {
        const uint8_t * wr = W.w4_data.data() + static_cast<size_t>(r) * row_bytes;
        const float * gs = W.w4_scale.data() + static_cast<size_t>(r) * ng;
        float s = 0.0f;
        for (int32_t g = 0; g < ng; ++g) {
            const __m512i vx = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(qx_split + g * G));
            const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr + g * 32));
            const __m512i w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(p, v_mask)),
                                                    _mm256_and_si256(_mm256_srli_epi16(p, 4), v_mask), 1);
            const int32_t acc = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, vx)) - qx_gsum[g];
            s = s + (static_cast<float>(acc) * (gs[g] * scale_x));
        }
        y[r] = s;
    }
}

__attribute__((noipa))
void matmat_w4a8_vnni(const W8Matrix & W, const int8_t * qx, int32_t x_stride,
                      const float * scale_x, float * y, int32_t y_stride, int32_t M) {
    constexpr int32_t G = 64;
    const int32_t cols = W.cols;
    const int32_t ng = cols / G;

    thread_local std::vector<int8_t> qx_split;
    thread_local std::vector<int32_t> qx_gsum;
    const size_t need_split = static_cast<size_t>(M) * cols;
    const size_t need_gsum = static_cast<size_t>(M) * ng;
    if (qx_split.size() < need_split) qx_split.resize(need_split);
    if (qx_gsum.size() < need_gsum) qx_gsum.resize(need_gsum);

    for (int32_t m = 0; m < M; ++m) {
        const int8_t * xm = qx + static_cast<size_t>(m) * x_stride;
        int8_t * dm = qx_split.data() + static_cast<size_t>(m) * cols;
        int32_t * gm = qx_gsum.data() + static_cast<size_t>(m) * ng;
        for (int32_t g = 0; g < ng; ++g) {
            const int8_t * xp = xm + g * G;
            int8_t * dp = dm + g * G;
            int32_t gs = 0;
            for (int32_t k = 0; k < 32; ++k) {
                const int8_t e = xp[2 * k + 0];
                const int8_t o = xp[2 * k + 1];
                dp[k]      = e;
                dp[32 + k] = o;
                gs += static_cast<int32_t>(e) + static_cast<int32_t>(o);
            }
            gm[g] = 8 * gs;
        }
    }

    int32_t m0 = 0;
    for (; m0 + 7 < M; m0 += 8) {
        matmat_w4a8_vnni_tile<8>(W, qx_split.data() + static_cast<size_t>(m0) * cols,
                                 qx_gsum.data() + static_cast<size_t>(m0) * ng,
                                 scale_x + m0, y + static_cast<size_t>(m0) * y_stride, y_stride);
    }
    for (; m0 + 3 < M; m0 += 4) {
        matmat_w4a8_vnni_tile<4>(W, qx_split.data() + static_cast<size_t>(m0) * cols,
                                 qx_gsum.data() + static_cast<size_t>(m0) * ng,
                                 scale_x + m0, y + static_cast<size_t>(m0) * y_stride, y_stride);
    }
    for (; m0 < M; ++m0) {
        matvec_w4a8_vnni_4row(W, qx_split.data() + static_cast<size_t>(m0) * cols,
                              qx_gsum.data() + static_cast<size_t>(m0) * ng,
                              scale_x[m0], y + static_cast<size_t>(m0) * y_stride);
    }
}

// Exact signed int8 dot product using AVX-512BW (_mm512_cvtepi8_epi16 + _mm512_madd_epi16).
inline int32_t dot_i8_avx512(const int8_t * a, const int8_t * b, int32_t n) {
    __m512i acc = _mm512_setzero_si512();
    int32_t d = 0;
    for (; d + 31 < n; d += 32) {
        const __m512i va = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + d)));
        const __m512i vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + d)));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(va, vb));
    }
    int32_t s = _mm512_reduce_add_epi32(acc);
    for (; d < n; ++d) s += static_cast<int32_t>(a[d]) * static_cast<int32_t>(b[d]);
    return s;
}

// Exact ascending-t weighted V sum using AVX-512 16-wide FP32 (0-bit identical to scalar, no FMA).
__attribute__((noipa))
void attn_weighted_v_sum_avx512(const KvCacheQ8 & kv, int32_t layer, int32_t kh, int32_t b,
                                int32_t pos, const float * weights, float sum_w, int32_t HD, float * oh) {
    const int32_t n16 = HD >> 4;
    if (n16 == 4) {
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        for (int32_t t = 0; t <= pos; ++t) {
            const size_t vidx = kv.head_idx(layer, t, kh, b);
            const int8_t * vq = kv.v_q.data() + vidx * 64;
            const __m512 vs = _mm512_set1_ps(kv.v_s[vidx]);
            const __m512 wt = _mm512_set1_ps(weights[t]);
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(wt, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vq + 0)))), vs)));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(wt, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vq + 16)))), vs)));
            a2 = _mm512_add_ps(a2, _mm512_mul_ps(wt, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vq + 32)))), vs)));
            a3 = _mm512_add_ps(a3, _mm512_mul_ps(wt, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vq + 48)))), vs)));
        }
        const __m512 sw = _mm512_set1_ps(sum_w);
        _mm512_storeu_ps(oh + 0,  _mm512_div_ps(a0, sw));
        _mm512_storeu_ps(oh + 16, _mm512_div_ps(a1, sw));
        _mm512_storeu_ps(oh + 32, _mm512_div_ps(a2, sw));
        _mm512_storeu_ps(oh + 48, _mm512_div_ps(a3, sw));
        return;
    }
    if (n16 == 8) {
        __m512 a[8];
        for (int k = 0; k < 8; ++k) a[k] = _mm512_setzero_ps();
        for (int32_t t = 0; t <= pos; ++t) {
            const size_t vidx = kv.head_idx(layer, t, kh, b);
            const int8_t * vq = kv.v_q.data() + vidx * 128;
            const __m512 vs = _mm512_set1_ps(kv.v_s[vidx]);
            const __m512 wt = _mm512_set1_ps(weights[t]);
            for (int k = 0; k < 8; ++k) {
                const __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vq + k * 16))));
                a[k] = _mm512_add_ps(a[k], _mm512_mul_ps(wt, _mm512_mul_ps(vf, vs)));
            }
        }
        const __m512 sw = _mm512_set1_ps(sum_w);
        for (int k = 0; k < 8; ++k) _mm512_storeu_ps(oh + k * 16, _mm512_div_ps(a[k], sw));
        return;
    }
    for (int32_t d = 0; d < HD; ++d) {
        float acc = 0.0f;
        for (int32_t t = 0; t <= pos; ++t) {
            const size_t vidx = kv.head_idx(layer, t, kh, b);
            const float vd = static_cast<float>(kv.v_q[vidx * HD + d]) * kv.v_s[vidx];
            acc = acc + (weights[t] * vd);
        }
        oh[d] = acc / sum_w;
    }
}
#endif

inline void matvec_w8a8(bool use_vnni, const W8Matrix & W, const int8_t * qx, uint8_t * qx_u8,
                        float scale_x, float * y) {
    if (W.is_w4) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (use_vnni) {
            matmat_w4a8_vnni(W, qx, W.cols, &scale_x, y, W.rows, 1);
            return;
        }
#endif
        matvec_w4a8_scalar(W, qx, scale_x, y);
        return;
    }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (use_vnni) {
        matvec_w8a8_vnni(W, qx, qx_u8, scale_x, y);
        return;
    }
#else
    (void)use_vnni;
    (void)qx_u8;
#endif
    matvec_w8a8_scalar(W, qx, scale_x, y);
}

inline void matmat_w8a8(bool use_vnni, const W8Matrix & W, const int8_t * qx, uint8_t * qx_u8,
                        int32_t x_stride, const float * scale_x, float * y, int32_t y_stride, int32_t M) {
    if (W.is_w4) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (use_vnni) {
            matmat_w4a8_vnni(W, qx, x_stride, scale_x, y, y_stride, M);
            return;
        }
#endif
        for (int32_t m = 0; m < M; ++m) {
            matvec_w4a8_scalar(W, qx + static_cast<size_t>(m) * x_stride, scale_x[m],
                               y + static_cast<size_t>(m) * y_stride);
        }
        return;
    }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (use_vnni) {
        for (int32_t m = 0; m < M; ++m) {
            xor_bias_u8(qx + static_cast<size_t>(m) * x_stride,
                        qx_u8 + static_cast<size_t>(m) * x_stride, W.cols);
        }
        int32_t m0 = 0;
        for (; m0 + 15 < M; m0 += 16) {
            matmat_w8a8_vnni_tile<16>(W, qx_u8 + static_cast<size_t>(m0) * x_stride, x_stride,
                                      scale_x + m0, y + static_cast<size_t>(m0) * y_stride, y_stride);
        }
        for (; m0 + 7 < M; m0 += 8) {
            matmat_w8a8_vnni_tile<8>(W, qx_u8 + static_cast<size_t>(m0) * x_stride, x_stride,
                                     scale_x + m0, y + static_cast<size_t>(m0) * y_stride, y_stride);
        }
        for (; m0 + 3 < M; m0 += 4) {
            matmat_w8a8_vnni_tile<4>(W, qx_u8 + static_cast<size_t>(m0) * x_stride, x_stride,
                                     scale_x + m0, y + static_cast<size_t>(m0) * y_stride, y_stride);
        }
        for (; m0 < M; ++m0) {
            matvec_w8a8_vnni(W, qx + static_cast<size_t>(m0) * x_stride,
                             qx_u8 + static_cast<size_t>(m0) * x_stride, scale_x[m0],
                             y + static_cast<size_t>(m0) * y_stride);
        }
        return;
    }
#else
    (void)use_vnni;
    (void)qx_u8;
#endif
    for (int32_t m = 0; m < M; ++m) {
        matvec_w8a8_scalar(W, qx + static_cast<size_t>(m) * x_stride, scale_x[m],
                           y + static_cast<size_t>(m) * y_stride);
    }
}

__attribute__((noipa))
void rmsnorm_exact(const float * x, const float * weight, int32_t n, float eps, float * y) {
    float s = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        s = s + (x[i] * x[i]);
    }
    const float mean = s / static_cast<float>(n);
    const float inv_rms = rsqrt_exact(mean + eps);
    for (int32_t i = 0; i < n; ++i) {
        y[i] = (x[i] * inv_rms) * weight[i];
    }
}

} // namespace

ScalarOracle::ScalarOracle(const DetModelWeights & weights, int32_t max_ctx, bool use_vnni, int32_t max_batch)
    : w_(weights), use_vnni_(use_vnni), max_batch_(max_batch) {
    const ModelConfig & c = w_.cfg;
    rope_.init(max_ctx, c.head_dim, c.rope_base);
    kv_.init(c, max_ctx, max_batch);
    inv_sqrt_head_dim_ = rsqrt_exact(static_cast<float>(c.head_dim));

    const int32_t max_M = std::max(max_batch, kCpuPrefillChunk);
    const int32_t max_in = std::max(c.d_model, std::max(c.d_ff, c.n_heads * c.head_dim));
    x_.resize(static_cast<size_t>(max_M) * c.d_model);
    xnorm_.resize(c.d_model);
    qx_.resize(static_cast<size_t>(max_M) * max_in);
    qx_u8_.resize(static_cast<size_t>(max_M) * max_in);
    sx_.resize(max_M);
    q_.resize(static_cast<size_t>(max_M) * c.n_heads * c.head_dim);
    k_.resize(static_cast<size_t>(max_M) * c.n_kv_heads * c.head_dim);
    v_.resize(static_cast<size_t>(max_M) * c.n_kv_heads * c.head_dim);
    attn_out_.resize(static_cast<size_t>(max_M) * c.n_heads * c.head_dim);
    proj_out_.resize(static_cast<size_t>(max_M) * c.d_model);
    gate_.resize(static_cast<size_t>(max_M) * c.d_ff);
    up_.resize(static_cast<size_t>(max_M) * c.d_ff);
    swiglu_.resize(c.d_ff);
    scores_.resize(max_ctx);
    weights_.resize(max_ctx);
    q_head_i8_.resize(c.head_dim);
}

void ScalarOracle::reset_kv() {
    std::fill(kv_.k_q.begin(), kv_.k_q.end(), int8_t(0));
    std::fill(kv_.k_s.begin(), kv_.k_s.end(), 0.0f);
    std::fill(kv_.v_q.begin(), kv_.v_q.end(), int8_t(0));
    std::fill(kv_.v_s.begin(), kv_.v_s.end(), 0.0f);
}

void ScalarOracle::forward_chunk(const int32_t * tokens, int32_t n_tokens, int32_t start_pos,
                                 std::vector<float> & logits_out,
                                 std::vector<LayerTrace> * trace_out) {
    const int32_t V = w_.cfg.vocab_size;
    logits_out.resize(static_cast<size_t>(n_tokens) * V);
    if (trace_out) trace_out->resize(n_tokens);

    if (use_vnni_ && n_tokens >= 4) {
        for (int32_t t0 = 0; t0 < n_tokens; t0 += kCpuPrefillChunk) {
            const int32_t tc = std::min(kCpuPrefillChunk, n_tokens - t0);
            forward_batched_core(tokens + t0, /*B=*/1, /*T=*/tc, start_pos + t0,
                                 logits_out.data() + static_cast<size_t>(t0) * V,
                                 trace_out ? (&(*trace_out)[t0]) : nullptr);
        }
        return;
    }

    for (int32_t t = 0; t < n_tokens; ++t) {
        const int32_t pos = start_pos + t;
        if (pos < 0 || pos >= kv_.max_ctx) {
            throw std::runtime_error("Token position exceeds max_ctx");
        }
        forward_one_token(tokens[t], pos,
                          logits_out.data() + static_cast<size_t>(t) * V,
                          trace_out ? &(*trace_out)[t] : nullptr);
    }
}

void ScalarOracle::forward_step_batch(const int32_t * tokens, int32_t batch_size, int32_t pos,
                                      std::vector<float> & logits_out) {
    if (batch_size <= 0 || batch_size > max_batch_) {
        throw std::runtime_error("CPU batch_size exceeds max_batch");
    }
    if (pos < 0 || pos >= kv_.max_ctx) {
        throw std::runtime_error("Token position exceeds max_ctx");
    }
    const int32_t V = w_.cfg.vocab_size;
    logits_out.resize(static_cast<size_t>(batch_size) * V);
    if (batch_size == 1) {
        forward_one_token(tokens[0], pos, logits_out.data(), nullptr);
        return;
    }
    forward_batched_core(tokens, batch_size, /*T=*/1, pos, logits_out.data(), nullptr);
}

void ScalarOracle::forward_batched_core(const int32_t * tokens, int32_t B, int32_t T, int32_t start_pos,
                                        float * logits_dst, LayerTrace * trace_dst) {
    const ModelConfig & c = w_.cfg;
    const int32_t M = B * T;
    const int32_t D = c.d_model;
    const int32_t HD = c.head_dim;
    const int32_t q_dim = c.n_heads * HD;
    const int32_t kv_dim = c.n_kv_heads * HD;
    const int32_t FF = c.d_ff;
    const int32_t V = c.vocab_size;
    const int32_t gqa_ratio = c.n_heads / c.n_kv_heads;

    if (start_pos < 0 || start_pos + T > kv_.max_ctx) {
        throw std::runtime_error("Token position exceeds max_ctx");
    }

    // 1. Token embedding lookup
    for (int32_t m = 0; m < M; ++m) {
        const int32_t tid = tokens[m];
        if (tid < 0 || tid >= V) throw std::runtime_error("Token ID out of range");
        const int8_t * erow = w_.token_embd.data.data() + static_cast<size_t>(tid) * D;
        const float esc = w_.token_embd.scale[tid];
        float * xm = x_.data() + static_cast<size_t>(m) * D;
        for (int32_t i = 0; i < D; ++i) xm[i] = static_cast<float>(erow[i]) * esc;
        if (trace_dst) trace_dst[m].layer_sha256.resize(c.n_layers);
    }

    // 2. Transformer layers
    for (int32_t l = 0; l < c.n_layers; ++l) {
        const LayerWeights & lw = w_.layers[l];

        // 2a. Attn RMSNorm + quantize
        for (int32_t m = 0; m < M; ++m) {
            rmsnorm_exact(x_.data() + static_cast<size_t>(m) * D, lw.attn_norm.data(), D, c.rms_eps, xnorm_.data());
            sx_[m] = quantize_row_i8(xnorm_.data(), qx_.data() + static_cast<size_t>(m) * D, D);
        }
        matmat_w8a8(use_vnni_, lw.wq, qx_.data(), qx_u8_.data(), D, sx_.data(), q_.data(), q_dim, M);
        matmat_w8a8(use_vnni_, lw.wk, qx_.data(), qx_u8_.data(), D, sx_.data(), k_.data(), kv_dim, M);
        matmat_w8a8(use_vnni_, lw.wv, qx_.data(), qx_u8_.data(), D, sx_.data(), v_.data(), kv_dim, M);

        // 2b. QK-Norm + RoPE + KV cache store
        for (int32_t m = 0; m < M; ++m) {
            const int32_t b = (T == 1) ? m : (m / T);
            const int32_t pos = (T == 1) ? start_pos : (start_pos + (m % T));
            float * qm = q_.data() + static_cast<size_t>(m) * q_dim;
            float * km = k_.data() + static_cast<size_t>(m) * kv_dim;
            const float * vm = v_.data() + static_cast<size_t>(m) * kv_dim;

            for (int32_t h = 0; h < c.n_heads; ++h) {
                float * qh = qm + static_cast<size_t>(h) * HD;
                if (c.has_qk_norm) rmsnorm_exact(qh, lw.q_norm.data(), HD, c.rms_eps, qh);
                rope_.apply(qh, HD, pos, c.rope_neox);
            }
            for (int32_t kh = 0; kh < c.n_kv_heads; ++kh) {
                float * kh_ptr = km + static_cast<size_t>(kh) * HD;
                if (c.has_qk_norm) rmsnorm_exact(kh_ptr, lw.k_norm.data(), HD, c.rms_eps, kh_ptr);
                rope_.apply(kh_ptr, HD, pos, c.rope_neox);

                const size_t hidx = kv_.head_idx(l, pos, kh, b);
                kv_.k_s[hidx] = quantize_row_i8(kh_ptr, kv_.k_q.data() + hidx * HD, HD);
                kv_.v_s[hidx] = quantize_row_i8(vm + static_cast<size_t>(kh) * HD, kv_.v_q.data() + hidx * HD, HD);
            }
        }

        // 2c. Exact ascending causal attention
        for (int32_t m = 0; m < M; ++m) {
            const int32_t b = (T == 1) ? m : (m / T);
            const int32_t pos = (T == 1) ? start_pos : (start_pos + (m % T));
            const float * qm = q_.data() + static_cast<size_t>(m) * q_dim;
            float * om = attn_out_.data() + static_cast<size_t>(m) * q_dim;

            for (int32_t h = 0; h < c.n_heads; ++h) {
                const int32_t kh = h / gqa_ratio;
                const float * qh = qm + static_cast<size_t>(h) * HD;
                const float q_scale = quantize_row_i8(qh, q_head_i8_.data(), HD);

                float max_s = -1e30f;
                for (int32_t t = 0; t <= pos; ++t) {
                    const size_t kidx = kv_.head_idx(l, t, kh, b);
                    const int8_t * kq = kv_.k_q.data() + kidx * HD;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    const int32_t dot = use_vnni_ ? dot_i8_avx512(q_head_i8_.data(), kq, HD) : [&]() {
                        int32_t s = 0;
                        for (int32_t d = 0; d < HD; ++d) s += static_cast<int32_t>(q_head_i8_[d]) * static_cast<int32_t>(kq[d]);
                        return s;
                    }();
#else
                    int32_t dot = 0;
                    for (int32_t d = 0; d < HD; ++d) dot += static_cast<int32_t>(q_head_i8_[d]) * static_cast<int32_t>(kq[d]);
#endif
                    const float sc = (static_cast<float>(dot) * (q_scale * kv_.k_s[kidx])) * inv_sqrt_head_dim_;
                    scores_[t] = sc;
                    if (t == 0 || sc > max_s) max_s = sc;
                }

                float sum_w = 0.0f;
                for (int32_t t = 0; t <= pos; ++t) {
                    const float wt = declared_exp_q32(scores_[t] - max_s);
                    weights_[t] = wt;
                    sum_w = sum_w + wt;
                }

                float * oh = om + static_cast<size_t>(h) * HD;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (use_vnni_) {
                    attn_weighted_v_sum_avx512(kv_, l, kh, b, pos, weights_.data(), sum_w, HD, oh);
                } else
#endif
                for (int32_t d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (int32_t t = 0; t <= pos; ++t) {
                        const size_t vidx = kv_.head_idx(l, t, kh, b);
                        const float vd = static_cast<float>(kv_.v_q[vidx * HD + d]) * kv_.v_s[vidx];
                        acc = acc + (weights_[t] * vd);
                    }
                    oh[d] = acc / sum_w;
                }
            }
        }

        // 2d. Output projection + residual
        for (int32_t m = 0; m < M; ++m) {
            sx_[m] = quantize_row_i8(attn_out_.data() + static_cast<size_t>(m) * q_dim,
                                     qx_.data() + static_cast<size_t>(m) * q_dim, q_dim);
        }
        matmat_w8a8(use_vnni_, lw.wo, qx_.data(), qx_u8_.data(), q_dim, sx_.data(), proj_out_.data(), D, M);
        for (int32_t i = 0; i < M * D; ++i) x_[i] = x_[i] + proj_out_[i];

        // 2e. FFN RMSNorm + SwiGLU + down projection + residual
        for (int32_t m = 0; m < M; ++m) {
            rmsnorm_exact(x_.data() + static_cast<size_t>(m) * D, lw.ffn_norm.data(), D, c.rms_eps, xnorm_.data());
            sx_[m] = quantize_row_i8(xnorm_.data(), qx_.data() + static_cast<size_t>(m) * D, D);
        }
        matmat_w8a8(use_vnni_, lw.wgate, qx_.data(), qx_u8_.data(), D, sx_.data(), gate_.data(), FF, M);
        matmat_w8a8(use_vnni_, lw.wup, qx_.data(), qx_u8_.data(), D, sx_.data(), up_.data(), FF, M);
        for (int32_t m = 0; m < M; ++m) {
            const float * gm = gate_.data() + static_cast<size_t>(m) * FF;
            const float * um = up_.data() + static_cast<size_t>(m) * FF;
            for (int32_t i = 0; i < FF; ++i) swiglu_[i] = swiglu_exact(gm[i], um[i]);
            sx_[m] = quantize_row_i8(swiglu_.data(), qx_.data() + static_cast<size_t>(m) * FF, FF);
        }
        matmat_w8a8(use_vnni_, lw.wdown, qx_.data(), qx_u8_.data(), FF, sx_.data(), proj_out_.data(), D, M);
        for (int32_t i = 0; i < M * D; ++i) x_[i] = x_[i] + proj_out_[i];

        if (trace_dst) {
            for (int32_t m = 0; m < M; ++m) {
                trace_dst[m].layer_sha256[l] = Sha256::hash_bytes(
                    x_.data() + static_cast<size_t>(m) * D, static_cast<size_t>(D) * sizeof(float));
            }
        }
    }

    // 3. Final RMSNorm + lm_head
    for (int32_t m = 0; m < M; ++m) {
        rmsnorm_exact(x_.data() + static_cast<size_t>(m) * D, w_.output_norm.data(), D, c.rms_eps, xnorm_.data());
        sx_[m] = quantize_row_i8(xnorm_.data(), qx_.data() + static_cast<size_t>(m) * D, D);
    }
    matmat_w8a8(use_vnni_, w_.output_proj(), qx_.data(), qx_u8_.data(), D, sx_.data(), logits_dst, V, M);

    if (trace_dst) {
        Cdf24 cdf;
        for (int32_t m = 0; m < M; ++m) {
            const float * lm = logits_dst + static_cast<size_t>(m) * V;
            trace_dst[m].logits_sha256 = Sha256::hash_bytes(lm, static_cast<size_t>(V) * sizeof(float));
            cdf.build_from_logits(lm, V);
            trace_dst[m].cdf_sha256 = Sha256::hash_bytes(cdf.cdf.data(), cdf.cdf.size() * sizeof(uint32_t));
        }
    }
}

void ScalarOracle::forward_one_token(int32_t token_id, int32_t pos, float * logits_dst, LayerTrace * trace) {
    const ModelConfig & c = w_.cfg;
    const int32_t D = c.d_model;
    const int32_t HD = c.head_dim;
    const int32_t gqa_ratio = c.n_heads / c.n_kv_heads;

    if (token_id < 0 || token_id >= c.vocab_size) {
        throw std::runtime_error("Token ID out of range");
    }

    // 1. Token embedding lookup (dequantize W8 row)
    {
        const int8_t * erow = w_.token_embd.data.data() + static_cast<size_t>(token_id) * D;
        const float esc = w_.token_embd.scale[token_id];
        for (int32_t i = 0; i < D; ++i) {
            x_[i] = static_cast<float>(erow[i]) * esc;
        }
    }

    if (trace) trace->layer_sha256.resize(c.n_layers);

    // 2. Transformer layers
    for (int32_t l = 0; l < c.n_layers; ++l) {
        const LayerWeights & lw = w_.layers[l];

        // 2a. Attention RMSNorm + Q/K/V projections
        rmsnorm_exact(x_.data(), lw.attn_norm.data(), D, c.rms_eps, xnorm_.data());
        const float sx_attn = quantize_row_i8(xnorm_.data(), qx_.data(), D);
        matvec_w8a8(use_vnni_, lw.wq, qx_.data(), qx_u8_.data(), sx_attn, q_.data());
        matvec_w8a8(use_vnni_, lw.wk, qx_.data(), qx_u8_.data(), sx_attn, k_.data());
        matvec_w8a8(use_vnni_, lw.wv, qx_.data(), qx_u8_.data(), sx_attn, v_.data());

        // 2b. Optional QK-Norm (Qwen3) + int16 Q14 RoPE
        for (int32_t h = 0; h < c.n_heads; ++h) {
            float * qh = q_.data() + static_cast<size_t>(h) * HD;
            if (c.has_qk_norm) {
                rmsnorm_exact(qh, lw.q_norm.data(), HD, c.rms_eps, qh);
            }
            rope_.apply(qh, HD, pos, c.rope_neox);
        }
        for (int32_t kh = 0; kh < c.n_kv_heads; ++kh) {
            float * kh_ptr = k_.data() + static_cast<size_t>(kh) * HD;
            if (c.has_qk_norm) {
                rmsnorm_exact(kh_ptr, lw.k_norm.data(), HD, c.rms_eps, kh_ptr);
            }
            rope_.apply(kh_ptr, HD, pos, c.rope_neox);

            // Store quantized K, V into Q8_0 KV cache
            const size_t hidx = kv_.head_idx(l, pos, kh);
            kv_.k_s[hidx] = quantize_row_i8(kh_ptr, kv_.k_q.data() + hidx * HD, HD);
            const float * vh_ptr = v_.data() + static_cast<size_t>(kh) * HD;
            kv_.v_s[hidx] = quantize_row_i8(vh_ptr, kv_.v_q.data() + hidx * HD, HD);
        }

        // 2c. Exact causal attention in fixed ascending key order t = 0..pos
        for (int32_t h = 0; h < c.n_heads; ++h) {
            const int32_t kh = h / gqa_ratio;
            const float * qh = q_.data() + static_cast<size_t>(h) * HD;
            const float q_scale = quantize_row_i8(qh, q_head_i8_.data(), HD);

            float max_s = -1e30f;
            for (int32_t t = 0; t <= pos; ++t) {
                const size_t kidx = kv_.head_idx(l, t, kh);
                const int8_t * kq = kv_.k_q.data() + kidx * HD;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                const int32_t dot = use_vnni_ ? dot_i8_avx512(q_head_i8_.data(), kq, HD) : [&]() {
                    int32_t s = 0;
                    for (int32_t d = 0; d < HD; ++d) s += static_cast<int32_t>(q_head_i8_[d]) * static_cast<int32_t>(kq[d]);
                    return s;
                }();
#else
                int32_t dot = 0;
                for (int32_t d = 0; d < HD; ++d) {
                    dot += static_cast<int32_t>(q_head_i8_[d]) * static_cast<int32_t>(kq[d]);
                }
#endif
                const float sc = (static_cast<float>(dot) * (q_scale * kv_.k_s[kidx])) * inv_sqrt_head_dim_;
                scores_[t] = sc;
                if (t == 0 || sc > max_s) max_s = sc;
            }

            float sum_w = 0.0f;
            for (int32_t t = 0; t <= pos; ++t) {
                const float wt = declared_exp_q32(scores_[t] - max_s);
                weights_[t] = wt;
                sum_w = sum_w + wt;
            }

            float * oh = attn_out_.data() + static_cast<size_t>(h) * HD;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (use_vnni_) {
                attn_weighted_v_sum_avx512(kv_, l, kh, 0, pos, weights_.data(), sum_w, HD, oh);
            } else
#endif
            for (int32_t d = 0; d < HD; ++d) {
                float acc = 0.0f;
                for (int32_t t = 0; t <= pos; ++t) {
                    const size_t vidx = kv_.head_idx(l, t, kh);
                    const float vd = static_cast<float>(kv_.v_q[vidx * HD + d]) * kv_.v_s[vidx];
                    acc = acc + (weights_[t] * vd);
                }
                oh[d] = acc / sum_w;
            }
        }

        // 2d. Output projection + residual
        const float sx_o = quantize_row_i8(attn_out_.data(), qx_.data(), c.n_heads * HD);
        matvec_w8a8(use_vnni_, lw.wo, qx_.data(), qx_u8_.data(), sx_o, proj_out_.data());
        for (int32_t i = 0; i < D; ++i) x_[i] = x_[i] + proj_out_[i];

        // 2e. FFN RMSNorm + SwiGLU + down projection + residual
        rmsnorm_exact(x_.data(), lw.ffn_norm.data(), D, c.rms_eps, xnorm_.data());
        const float sx_ffn = quantize_row_i8(xnorm_.data(), qx_.data(), D);
        matvec_w8a8(use_vnni_, lw.wgate, qx_.data(), qx_u8_.data(), sx_ffn, gate_.data());
        matvec_w8a8(use_vnni_, lw.wup, qx_.data(), qx_u8_.data(), sx_ffn, up_.data());
        for (int32_t i = 0; i < c.d_ff; ++i) {
            swiglu_[i] = swiglu_exact(gate_[i], up_[i]);
        }
        const float sx_down = quantize_row_i8(swiglu_.data(), qx_.data(), c.d_ff);
        matvec_w8a8(use_vnni_, lw.wdown, qx_.data(), qx_u8_.data(), sx_down, proj_out_.data());
        for (int32_t i = 0; i < D; ++i) x_[i] = x_[i] + proj_out_[i];

        if (trace) {
            trace->layer_sha256[l] = Sha256::hash_bytes(x_.data(), static_cast<size_t>(D) * sizeof(float));
        }
    }

    // 3. Final RMSNorm + lm_head
    rmsnorm_exact(x_.data(), w_.output_norm.data(), D, c.rms_eps, xnorm_.data());
    const float sx_lm = quantize_row_i8(xnorm_.data(), qx_.data(), D);
    matvec_w8a8(use_vnni_, w_.output_proj(), qx_.data(), qx_u8_.data(), sx_lm, logits_dst);

    if (trace) {
        trace->logits_sha256 = Sha256::hash_bytes(logits_dst, static_cast<size_t>(c.vocab_size) * sizeof(float));
        Cdf24 cdf;
        cdf.build_from_logits(logits_dst, c.vocab_size);
        trace->cdf_sha256 = Sha256::hash_bytes(cdf.cdf.data(), cdf.cdf.size() * sizeof(uint32_t));
    }
}

} // namespace det
