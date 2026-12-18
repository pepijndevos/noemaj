#include "det_model.hpp"

#include <cstring>
#include <stdexcept>
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace det {

namespace {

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

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
// Exact 0-bit-identical AVX-512 VNNI W8A8 matvec:
// Uses qx_u8 = qx ^ 0x80 (exact +128 bias) + _mm512_dpbusd_epi32 (non-saturating int32)
// and subtracts precomputed 128 * W.row_sum[r]. 4-row unrolled for register reuse of qx_u8.
__attribute__((noipa))
void matvec_w8a8_vnni(const W8Matrix & W, const int8_t * qx, uint8_t * qx_u8, float scale_x, float * y) {
    const int32_t rows = W.rows;
    const int32_t cols = W.cols;
    const int32_t cols64 = cols & ~63;

    // Bias qx into unsigned [1, 255] via XOR 0x80
    const __m512i v_bias = _mm512_set1_epi8(static_cast<char>(0x80));
    int32_t c0 = 0;
    for (; c0 < cols64; c0 += 64) {
        __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(qx + c0));
        _mm512_storeu_si512(reinterpret_cast<__m512i *>(qx_u8 + c0), _mm512_xor_si512(v, v_bias));
    }
    for (; c0 < cols; ++c0) {
        qx_u8[c0] = static_cast<uint8_t>(static_cast<uint8_t>(qx[c0]) ^ 0x80U);
    }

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
#endif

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

inline void matvec_w8a8(bool use_vnni, const W8Matrix & W, const int8_t * qx, uint8_t * qx_u8,
                        float scale_x, float * y) {
    if (W.is_w4) {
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

ScalarOracle::ScalarOracle(const DetModelWeights & weights, int32_t max_ctx, bool use_vnni)
    : w_(weights), use_vnni_(use_vnni) {
    const ModelConfig & c = w_.cfg;
    rope_.init(max_ctx, c.head_dim, c.rope_base);
    kv_.init(c, max_ctx);
    inv_sqrt_head_dim_ = rsqrt_exact(static_cast<float>(c.head_dim));

    x_.resize(c.d_model);
    xnorm_.resize(c.d_model);
    const int32_t max_in = std::max(c.d_model, std::max(c.d_ff, c.n_heads * c.head_dim));
    qx_.resize(max_in);
    qx_u8_.resize(max_in);
    q_.resize(c.n_heads * c.head_dim);
    k_.resize(c.n_kv_heads * c.head_dim);
    v_.resize(c.n_kv_heads * c.head_dim);
    attn_out_.resize(c.n_heads * c.head_dim);
    proj_out_.resize(c.d_model);
    gate_.resize(c.d_ff);
    up_.resize(c.d_ff);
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
                int32_t dot = 0;
                for (int32_t d = 0; d < HD; ++d) {
                    dot += static_cast<int32_t>(q_head_i8_[d]) * static_cast<int32_t>(kq[d]);
                }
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
