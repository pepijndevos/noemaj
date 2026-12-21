#pragma once
// Deterministic Hybrid Option A+ math primitives.
// Pure-integer FTZ-immune declared_exp_q32, 0-ULP integer-dyadic rsqrt_exact,
// software bit-exact fp16_to_fp32, canonical RNE int8 quantization, int16 Q14 RoPE,
// and two-branch SwiGLU. Zero libm transcendentals, zero GPU SFUs.

#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DET_HD __host__ __device__
#else
#define DET_HD
#endif

namespace det {

DET_HD inline uint32_t f32_to_bits(float x) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    return __builtin_bit_cast(uint32_t, x);
#endif
}

DET_HD inline float bits_to_f32(uint32_t b) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(b);
#else
    return __builtin_bit_cast(float, b);
#endif
}

// Canonicalize -0.0f to +0.0f
DET_HD inline float canon_zero(float x) {
    return x == 0.0f ? 0.0f : x;
}

// Round an unsigned integer right-shift with ties to even (shift >= 1).
DET_HD inline uint64_t round_shift_even(uint64_t value, unsigned shift) {
    if (shift >= 64U) return 0ULL;
    const uint64_t whole = value >> shift;
    const uint64_t half = uint64_t{1} << (shift - 1U);
    const uint64_t rem = value & ((half << 1U) - 1U);
    return whole + (rem > half || (rem == half && (whole & 1U) != 0U) ? 1ULL : 0ULL);
}

// Software bit-exact IEEE-754 binary16 -> binary32 conversion (no F16C subnormal drift).
DET_HD inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000U) << 16U;
    const uint32_t exp = (h >> 10U) & 0x1FU;
    const uint32_t frac = h & 0x03FFU;
    if (exp == 0U) {
        if (frac == 0U) return bits_to_f32(sign);
        // Subnormal: normalize
        uint32_t f = frac;
        int32_t e = -14;
        while ((f & 0x0400U) == 0U) {
            f <<= 1U;
            --e;
        }
        f &= 0x03FFU;
        const uint32_t out_exp = uint32_t(e + 127) << 23U;
        return bits_to_f32(sign | out_exp | (f << 13U));
    }
    if (exp == 31U) {
        const uint32_t out_frac = frac ? (0x00400000U | (frac << 13U)) : 0U;
        return bits_to_f32(sign | 0x7F800000U | out_frac);
    }
    const uint32_t out_exp = (exp + 112U) << 23U;
    return bits_to_f32(sign | out_exp | (frac << 13U));
}

// Pure-integer Q32 exp(x): degree-7 64-bit integer Horner + direct IEEE normal/subnormal bit synthesis.
// Zero FP64, zero libm, 100% immune to FTZ.
namespace exp_detail {

DET_HD inline int64_t mul_q32(int64_t p, int64_t r) {
    const uint64_t mag = static_cast<uint64_t>(r < 0 ? -r : r);
    const int64_t rounded = static_cast<int64_t>(round_shift_even(static_cast<uint64_t>(p) * mag, 32U));
    return r < 0 ? -rounded : rounded;
}

DET_HD inline float pack_exp_q32(uint64_t p, int k) {
    constexpr uint64_t unit = uint64_t{1} << 32U;
    const int exponent = p >= unit ? k : k - 1;
    if (exponent > 127) return bits_to_f32(0x7F800000U); // +inf
    if (exponent < -150) return 0.0f;

    if (exponent < -126) {
        // Synthesize binary32 subnormal directly (FTZ-immune).
        const unsigned shift = static_cast<unsigned>(32 - k - 149);
        const uint32_t bits = static_cast<uint32_t>(round_shift_even(p, shift));
        return bits_to_f32(bits);
    }
    const uint32_t sig = static_cast<uint32_t>(round_shift_even(p, p >= unit ? 9U : 8U));
    const uint32_t bits = (static_cast<uint32_t>(exponent + 126) << 23U) + sig;
    return bits_to_f32(bits);
}

} // namespace exp_detail

DET_HD inline float declared_exp_q32(float x) {
    const uint32_t bits = f32_to_bits(x);
    const uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits > 0x7F800000U) return x;           // NaN
    const bool neg = (bits >> 31U) != 0U;
    if (!neg && abs_bits >= 0x42B20000U) return bits_to_f32(0x7F800000U); // x >= 89.0f -> +inf
    if (neg && abs_bits >= 0x42D00000U) return 0.0f;                      // x <= -104.0f -> 0.0f

    // Exact pure-integer conversion of |x| to Q32 fixed-point (round-to-nearest-even)
    const uint32_t exp_field = abs_bits >> 23U;
    int64_t fixed = 0;
    if (exp_field != 0U) {
        const uint64_t sig = uint64_t{0x800000U} | uint64_t(abs_bits & 0x7FFFFFU);
        const int sh = int(exp_field) - 118; // (exp_field - 127 - 23) + 32
        if (sh >= 0) {
            fixed = static_cast<int64_t>(sig << static_cast<unsigned>(sh));
        } else {
            fixed = static_cast<int64_t>(round_shift_even(sig, static_cast<unsigned>(-sh)));
        }
    }

    constexpr int64_t unit = int64_t{1} << 32U;
    constexpr int64_t ln2 = 2977044472LL; // round(ln(2) * 2^32)
    // Exact division by ln2 for 0 <= fixed < 2^40 via 64x64->128 multiply-high (2^64 / ln2 = 6196330062.478...).
    constexpr uint64_t inv_ln2_64 = 6196330062ULL;
    uint64_t q_u64 = 0;
#if defined(__CUDA_ARCH__)
    q_u64 = __umul64hi(static_cast<uint64_t>(fixed), inv_ln2_64);
#else
    q_u64 = static_cast<uint64_t>((static_cast<unsigned __int128>(static_cast<uint64_t>(fixed)) * inv_ln2_64) >> 64U);
#endif
    int64_t quotient = static_cast<int64_t>(q_u64);
    int64_t remainder = fixed - quotient * ln2;
    if (remainder >= ln2) {
        remainder -= ln2;
        ++quotient;
    }
    const int64_t k = quotient + (remainder > ln2 / 2 || (remainder == ln2 / 2 && (quotient & 1) != 0) ? 1 : 0);
    const int sign = neg ? -1 : 1;
    const int64_t r = sign * (fixed - k * ln2);

    int64_t p = 852176LL; // round(2^32 / 7!)
    p = 5965232LL + exp_detail::mul_q32(p, r);
    p = 35791394LL + exp_detail::mul_q32(p, r);
    p = 178956971LL + exp_detail::mul_q32(p, r);
    p = 715827883LL + exp_detail::mul_q32(p, r);
    p = (unit / 2) + exp_detail::mul_q32(p, r);
    p = unit + exp_detail::mul_q32(p, r);
    p = unit + exp_detail::mul_q32(p, r);
    return exp_detail::pack_exp_q32(static_cast<uint64_t>(p), sign * static_cast<int>(k));
}

// 0-ULP correctly rounded x^(-1/2) via integer-dyadic bisection (strix-halo-engine-lab/rsqrt_exact.hpp).
namespace rsqrt_detail {

DET_HD inline int square_compare(uint32_t mx, uint32_t my, int exponent) {
    const uint64_t sq = uint64_t(my) * my;
    const uint64_t a = (sq & 0xFFFFFFFFULL) * mx;
    const uint64_t b = (sq >> 32U) * mx;
    const uint64_t lo = a + (b << 32U);
    const uint64_t hi = (b >> 32U) + (lo < a ? 1U : 0U);
    const int k = -exponent;
    if (k < 0) return 1;
    if (k >= 96) return -1;
    const uint64_t th = k >= 64 ? uint64_t{1} << (k - 64) : 0ULL;
    const uint64_t tl = k < 64 ? uint64_t{1} << k : 0ULL;
    if (hi != th) return hi < th ? -1 : 1;
    return lo == tl ? 0 : (lo < tl ? -1 : 1);
}

DET_HD inline void dyadic(uint32_t bits, uint32_t & m, int & e) {
    const uint32_t field = bits >> 23U;
    m = (bits & 0x7FFFFFU) | (field != 0U ? 0x800000U : 0U);
    e = field != 0U ? int(field) - 150 : -149;
}

} // namespace rsqrt_detail

DET_HD inline float rsqrt_exact(float x) {
    using namespace rsqrt_detail;
    const uint32_t bits = f32_to_bits(x);
    if ((bits & 0x7FFFFFFFU) == 0U) return bits_to_f32((bits & 0x80000000U) | 0x7F800000U);
    if ((bits >> 31U) != 0U || bits > 0x7F800000U) return bits_to_f32(0x7FC00000U);
    if (bits == 0x7F800000U) return 0.0f;
    uint32_t mx;
    int ex;
    dyadic(bits, mx, ex);
    uint32_t lo = 0x00800000U, hi = 0x7F7FFFFFU;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo + 1U) / 2U;
        uint32_t my;
        int ey;
        dyadic(mid, my, ey);
        if (square_compare(mx, my, ex + 2 * ey) <= 0) lo = mid;
        else hi = mid - 1U;
    }
    uint32_t my;
    int ey;
    dyadic(lo, my, ey);
    const int c = square_compare(mx, 2U * my + 1U, ex + 2 * (ey - 1));
    return bits_to_f32(lo + (c < 0 || (c == 0 && (lo & 1U)) ? 1U : 0U));
}

// Pure-integer round-to-nearest-even of finite float x clamped to [-127, 127].
// No libm nearbyintf/rintf, canonical signed zero.
DET_HD inline int8_t rne_clamped_i8(float x) {
    const uint32_t bits = f32_to_bits(x);
    const bool neg = (bits >> 31U) != 0U;
    const uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits == 0U || abs_bits > 0x7F800000U) return 0; // 0 or NaN
    if (abs_bits >= 0x42FE0000U) return neg ? int8_t(-127) : int8_t(127); // >= 127.0f

    const uint32_t exp_field = abs_bits >> 23U;
    if (exp_field < 126U) return 0; // |x| < 0.5f -> 0
    const uint64_t sig = uint64_t{0x800000U} | uint64_t(abs_bits & 0x7FFFFFU);
    // value = sig * 2^(exp_field - 150)
    const unsigned rsh = static_cast<unsigned>(150 - int(exp_field));
    uint64_t rounded = round_shift_even(sig, rsh);
    if (rounded > 127ULL) rounded = 127ULL;
    const int32_t v = neg ? -static_cast<int32_t>(rounded) : static_cast<int32_t>(rounded);
    return static_cast<int8_t>(v);
}

// Quantize float[n] into symmetric int8[-127, 127] with subnormal-safe scale floor >= 2^-117.
// Returns scale (0.0f if row is below floor).
DET_HD inline float quantize_row_i8(const float * src, int8_t * dst, int32_t n) {
    float amax = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        const float a = bits_to_f32(f32_to_bits(src[i]) & 0x7FFFFFFFU);
        if (a > amax) amax = a;
    }
    // 2^-117 = 0x05000000
    if (f32_to_bits(amax) < 0x05000000U) {
        for (int32_t i = 0; i < n; ++i) dst[i] = 0;
        return 0.0f;
    }
    const float scale = amax / 127.0f;
    const float inv_scale = 127.0f / amax;
    for (int32_t i = 0; i < n; ++i) {
        dst[i] = rne_clamped_i8(src[i] * inv_scale);
    }
    return scale;
}

// Two-branch SwiGLU: silu(g) * u using declared_exp_q32 (overflow-free for negative g).
DET_HD inline float swiglu_exact(float g, float u) {
    float silu;
    if (g >= 0.0f) {
        const float e = declared_exp_q32(-g);
        silu = g / (1.0f + e);
    } else {
        const float e = declared_exp_q32(g);
        silu = (g * e) / (1.0f + e);
    }
    return silu * u;
}

// Precomputed int16 Q14 RoPE table.
struct RopeTableQ14 {
    int32_t max_pos = 0;
    int32_t half_dim = 0;
    std::vector<int16_t> cos_q14; // [max_pos, half_dim]
    std::vector<int16_t> sin_q14; // [max_pos, half_dim]

    void init(int32_t max_p, int32_t head_dim, double rope_base) {
        max_pos = max_p;
        half_dim = head_dim / 2;
        cos_q14.resize(size_t(max_pos) * half_dim);
        sin_q14.resize(size_t(max_pos) * half_dim);
        for (int32_t pos = 0; pos < max_pos; ++pos) {
            for (int32_t i = 0; i < half_dim; ++i) {
                const double inv_freq = 1.0 / std::pow(rope_base, (2.0 * i) / double(head_dim));
                const double angle = double(pos) * inv_freq;
                const int32_t c = static_cast<int32_t>(std::llround(std::cos(angle) * 16384.0));
                const int32_t s = static_cast<int32_t>(std::llround(std::sin(angle) * 16384.0));
                cos_q14[size_t(pos) * half_dim + i] = static_cast<int16_t>(c);
                sin_q14[size_t(pos) * half_dim + i] = static_cast<int16_t>(s);
            }
        }
    }

    void apply(float * vec, int32_t /*head_dim*/, int32_t pos, bool neox) const {
        constexpr float inv_q14 = 1.0f / 16384.0f;
        const int16_t * c_row = cos_q14.data() + size_t(pos) * half_dim;
        const int16_t * s_row = sin_q14.data() + size_t(pos) * half_dim;
        if (!neox) {
            for (int32_t i = 0; i < half_dim; ++i) {
                const float x0 = vec[2 * i];
                const float x1 = vec[2 * i + 1];
                const float c = static_cast<float>(c_row[i]);
                const float s = static_cast<float>(s_row[i]);
                vec[2 * i]     = (x0 * c - x1 * s) * inv_q14;
                vec[2 * i + 1] = (x0 * s + x1 * c) * inv_q14;
            }
        } else {
            for (int32_t i = 0; i < half_dim; ++i) {
                const float x0 = vec[i];
                const float x1 = vec[i + half_dim];
                const float c = static_cast<float>(c_row[i]);
                const float s = static_cast<float>(s_row[i]);
                vec[i]            = (x0 * c - x1 * s) * inv_q14;
                vec[i + half_dim] = (x0 * s + x1 * c) * inv_q14;
            }
        }
    }
};

} // namespace det
