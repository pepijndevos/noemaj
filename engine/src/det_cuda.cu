// Deterministic CUDA backend compiled with: --fmad=false -ftz=false -std=c++20 -O3
// Shares exact pure-integer math from det_math.hpp (declared_exp_q32, rsqrt_exact, rne_clamped_i8, swiglu_exact).

#ifndef DET_HIP_SHIM
#include "det_cuda.hpp"
#include "det_math.hpp"
#include "det_sha256.hpp"

#include <cuda_runtime.h>
#define DET_DP4A(a, b, c) __dp4a((a), (b), (c))
#define DET_SHFL_DOWN(v, off) __shfl_down_sync(0xFFFFFFFFU, (v), (off))
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace det {

namespace {

#define CUDA_CHECK(expr)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (expr);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__) \
                                     + " at " + __FILE__ + ":" + std::to_string(__LINE__));  \
        }                                                                                    \
    } while (0)

struct DevW8Matrix {
    int32_t rows = 0;
    int32_t cols = 0;
    int8_t * data = nullptr;
    float * scale = nullptr;

    void upload(const W8Matrix & m) {
        rows = m.rows;
        cols = m.cols;
        CUDA_CHECK(cudaMalloc(&data, m.data.size()));
        CUDA_CHECK(cudaMemcpy(data, m.data.data(), m.data.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&scale, m.scale.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(scale, m.scale.data(), m.scale.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    void free_dev() {
        if (data) cudaFree(data);
        if (scale) cudaFree(scale);
        data = nullptr;
        scale = nullptr;
    }
};

struct DevLayer {
    float * attn_norm = nullptr;
    float * ffn_norm = nullptr;
    float * q_norm = nullptr;
    float * k_norm = nullptr;
    DevW8Matrix wq, wk, wv, wo, wgate, wup, wdown;

    static float * upload_f32(const std::vector<float> & v) {
        if (v.empty()) return nullptr;
        float * p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    }

    void upload(const LayerWeights & lw) {
        attn_norm = upload_f32(lw.attn_norm);
        ffn_norm = upload_f32(lw.ffn_norm);
        q_norm = upload_f32(lw.q_norm);
        k_norm = upload_f32(lw.k_norm);
        wq.upload(lw.wq); wk.upload(lw.wk); wv.upload(lw.wv); wo.upload(lw.wo);
        wgate.upload(lw.wgate); wup.upload(lw.wup); wdown.upload(lw.wdown);
    }

    void free_dev() {
        if (attn_norm) cudaFree(attn_norm);
        if (ffn_norm) cudaFree(ffn_norm);
        if (q_norm) cudaFree(q_norm);
        if (k_norm) cudaFree(k_norm);
        wq.free_dev(); wk.free_dev(); wv.free_dev(); wo.free_dev();
        wgate.free_dev(); wup.free_dev(); wdown.free_dev();
    }
};

// ---------------------------------------------------------------------------
// Deterministic CUDA kernels (0-bit identical to ScalarOracle)
// ---------------------------------------------------------------------------

__global__ void k_embed_lookup(const int32_t * tokens, const int8_t * embd, const float * embd_scale,
                               float * x, int32_t B, int32_t D) {
    const int32_t b = blockIdx.y;
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || i >= D) return;
    const int32_t tid = tokens[b];
    const int8_t q = embd[static_cast<size_t>(tid) * D + i];
    x[static_cast<size_t>(b) * D + i] = static_cast<float>(q) * embd_scale[tid];
}

// One CTA per batch item `b`: exact ascending sum for RMSNorm + associative max for INT8 quant.
__global__ void k_rmsnorm_quant(const float * x, const float * weight, int8_t * qx, float * scale_x,
                                int32_t B, int32_t D, float eps) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;
    const float * xb = x + static_cast<size_t>(b) * D;
    int8_t * qxb = qx + static_cast<size_t>(b) * D;

    extern __shared__ float smem[];
    // smem[0..D-1] = normalized float, smem[D] = inv_rms, smem[D+1] = amax
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int32_t i = 0; i < D; ++i) {
            s = s + (xb[i] * xb[i]);
        }
        const float mean = s / static_cast<float>(D);
        smem[D] = rsqrt_exact(mean + eps);
    }
    __syncthreads();

    const float inv_rms = smem[D];
    float local_max = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = (xb[i] * inv_rms) * weight[i];
        smem[i] = v;
        const float a = bits_to_f32(f32_to_bits(v) & 0x7FFFFFFFU);
        if (a > local_max) local_max = a;
    }

    // Exact associative max across block via shared array (reuse warp leaders)
    __shared__ float warp_max[32];
    for (int off = 16; off > 0; off >>= 1) {
        const float other = DET_SHFL_DOWN(local_max, off);
        if (other > local_max) local_max = other;
    }
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = local_max;
    __syncthreads();

    if (threadIdx.x == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        float amax = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            if (warp_max[w] > amax) amax = warp_max[w];
        }
        smem[D + 1] = amax;
        if (f32_to_bits(amax) < 0x05000000U) {
            scale_x[b] = 0.0f;
        } else {
            scale_x[b] = amax / 127.0f;
        }
    }
    __syncthreads();

    const float amax = smem[D + 1];
    if (f32_to_bits(amax) < 0x05000000U) {
        for (int32_t i = threadIdx.x; i < D; i += blockDim.x) qxb[i] = 0;
    } else {
        const float inv_scale = 127.0f / amax;
        for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
            qxb[i] = rne_clamped_i8(smem[i] * inv_scale);
        }
    }
}

// Quantize float[B, N] -> int8[B, N] + scale[B]
__global__ void k_quantize_rows(const float * src, int8_t * dst, float * scale_out, int32_t B, int32_t N) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;
    const float * sb = src + static_cast<size_t>(b) * N;
    int8_t * db = dst + static_cast<size_t>(b) * N;

    float local_max = 0.0f;
    for (int32_t i = threadIdx.x; i < N; i += blockDim.x) {
        const float a = bits_to_f32(f32_to_bits(sb[i]) & 0x7FFFFFFFU);
        if (a > local_max) local_max = a;
    }
    __shared__ float warp_max[32];
    __shared__ float s_amax;
    for (int off = 16; off > 0; off >>= 1) {
        const float other = DET_SHFL_DOWN(local_max, off);
        if (other > local_max) local_max = other;
    }
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        float amax = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            if (warp_max[w] > amax) amax = warp_max[w];
        }
        s_amax = amax;
        scale_out[b] = (f32_to_bits(amax) < 0x05000000U) ? 0.0f : (amax / 127.0f);
    }
    __syncthreads();
    const float amax = s_amax;
    if (f32_to_bits(amax) < 0x05000000U) {
        for (int32_t i = threadIdx.x; i < N; i += blockDim.x) db[i] = 0;
    } else {
        const float inv_scale = 127.0f / amax;
        for (int32_t i = threadIdx.x; i < N; i += blockDim.x) {
            db[i] = rne_clamped_i8(sb[i] * inv_scale);
        }
    }
}

// Exact associative int32 __dp4a W8A8 matmul: y[B, rows] = W[rows, cols] @ qx[B, cols].
// Grid: (ceil(rows / 4), B), Block: 128 threads (4 warps, 1 warp per output row).
// cols must be a multiple of 4 (all LLM dims are multiples of 64).
__global__ void k_matmul_w8a8_dp4a(const int8_t * __restrict__ W, const float * __restrict__ scale_w,
                                   const int8_t * __restrict__ qx, const float * __restrict__ scale_x,
                                   float * __restrict__ y, int32_t B, int32_t rows, int32_t cols) {
    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t r = blockIdx.x * 4 + warp_id;
    const int32_t b = blockIdx.y;
    if (r >= rows || b >= B) return;

    const int32_t cols4 = cols >> 2;
    const int32_t * wr4 = reinterpret_cast<const int32_t *>(W + static_cast<size_t>(r) * cols);
    const int32_t * x4  = reinterpret_cast<const int32_t *>(qx + static_cast<size_t>(b) * cols);

    int32_t acc = 0;
    for (int32_t c = lane; c < cols4; c += 32) {
        acc = DET_DP4A(wr4[c], x4[c], acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += DET_SHFL_DOWN(acc, off);
    }
    if (lane == 0) {
        const float combined_scale = scale_w[r] * scale_x[b];
        y[static_cast<size_t>(b) * rows + r] = static_cast<float>(acc) * combined_scale;
    }
}

// Shared-memory tiled W8A8 __dp4a GEMM for B >= 8: loads each W tile [64, 64] ONCE for 32 batch items!
// Grid: (ceil(rows / 64), ceil(B / 32)), Block: (16, 16) = 256 threads.
// Thread (tx, ty) computes 4 rows (ty*4 .. ty*4+3) x 2 batch items (tx*2 .. tx*2+1).
// Exact wrapping int32 accumulation -> 0-bit identical to scalar and dp4a matvec!
__global__ void k_matmul_w8a8_tiled(const int8_t * __restrict__ W, const float * __restrict__ scale_w,
                                    const int8_t * __restrict__ qx, const float * __restrict__ scale_x,
                                    float * __restrict__ y, int32_t B, int32_t rows, int32_t cols) {
    constexpr int BM = 64;
    constexpr int BN = 32;
    constexpr int BK = 64; // 16 int32s

    __shared__ int32_t sW[BM][BK / 4]; // 4 KB
    __shared__ int32_t sX[BN][BK / 4]; // 2 KB

    const int tx = threadIdx.x; // 0..15 (batch pair + K loader)
    const int ty = threadIdx.y; // 0..15 (row quad + M loader)
    const int tid = ty * 16 + tx; // 0..255

    const int row_base = blockIdx.x * BM;
    const int b_base   = blockIdx.y * BN;
    const int cols4    = cols >> 2;

    int32_t acc[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};

    for (int k0 = 0; k0 < cols4; k0 += (BK / 4)) {
        // Load sW[64][16] = 1024 int32s using 256 threads (4 int32s per thread)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 256;
            const int r_loc = idx >> 4;   // 0..63
            const int k_loc = idx & 15;   // 0..15
            const int r_glob = row_base + r_loc;
            const int k_glob = k0 + k_loc;
            int32_t val = 0;
            if (r_glob < rows && k_glob < cols4) {
                val = reinterpret_cast<const int32_t *>(W + static_cast<size_t>(r_glob) * cols)[k_glob];
            }
            sW[r_loc][k_loc] = val;
        }

        // Load sX[32][16] = 512 int32s using 256 threads (2 int32s per thread)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 256;
            const int b_loc = idx >> 4;   // 0..31
            const int k_loc = idx & 15;   // 0..15
            const int b_glob = b_base + b_loc;
            const int k_glob = k0 + k_loc;
            int32_t val = 0;
            if (b_glob < B && k_glob < cols4) {
                val = reinterpret_cast<const int32_t *>(qx + static_cast<size_t>(b_glob) * cols)[k_glob];
            }
            sX[b_loc][k_loc] = val;
        }
        __syncthreads();

        const int r0 = ty * 4;
        const int b0 = tx * 2;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int32_t x0 = sX[b0 + 0][k];
            const int32_t x1 = sX[b0 + 1][k];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int32_t wv = sW[r0 + m][k];
                acc[m][0] = DET_DP4A(wv, x0, acc[m][0]);
                acc[m][1] = DET_DP4A(wv, x1, acc[m][1]);
            }
        }
        __syncthreads();
    }

    const int r0 = row_base + ty * 4;
    const int b0 = b_base + tx * 2;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int rg = r0 + m;
        if (rg < rows) {
            const float sw = scale_w[rg];
            if (b0 + 0 < B) {
                y[static_cast<size_t>(b0 + 0) * rows + rg] = static_cast<float>(acc[m][0]) * (sw * scale_x[b0 + 0]);
            }
            if (b0 + 1 < B) {
                y[static_cast<size_t>(b0 + 1) * rows + rg] = static_cast<float>(acc[m][1]) * (sw * scale_x[b0 + 1]);
            }
        }
    }
}

inline void launch_matmul_w8a8(const DevW8Matrix & W, const int8_t * d_qx, const float * d_scale_x,
                               float * d_y, int32_t B) {
    if (B >= 8) {
        k_matmul_w8a8_tiled<<<dim3((W.rows + 63) / 64, (B + 31) / 32), dim3(16, 16)>>>(
            W.data, W.scale, d_qx, d_scale_x, d_y, B, W.rows, W.cols);
    } else {
        k_matmul_w8a8_dp4a<<<dim3((W.rows + 3) / 4, B), 128>>>(
            W.data, W.scale, d_qx, d_scale_x, d_y, B, W.rows, W.cols);
    }
}

// QK-Norm (optional) + int16 Q14 RoPE on Q[B, n_heads, HD] and K[B, n_kv_heads, HD],
// and quantize K, V into KV cache at `pos`: layout [B, layer, pos, kh, HD].
__global__ void k_q_norm_rope(float * q, const float * q_norm, const int16_t * cos_q14, const int16_t * sin_q14,
                              int32_t B, int32_t n_heads, int32_t HD, int32_t pos, float eps,
                              bool has_qk_norm, bool neox) {
    const int32_t h = blockIdx.x;
    const int32_t b = blockIdx.y;
    if (h >= n_heads || b >= B) return;
    float * qh = q + (static_cast<size_t>(b) * n_heads + h) * HD;

    if (has_qk_norm && threadIdx.x == 0) {
        float s = 0.0f;
        for (int32_t i = 0; i < HD; ++i) s = s + (qh[i] * qh[i]);
        const float inv_rms = rsqrt_exact((s / static_cast<float>(HD)) + eps);
        for (int32_t i = 0; i < HD; ++i) qh[i] = (qh[i] * inv_rms) * q_norm[i];
    }
    __syncthreads();

    const int32_t half = HD >> 1;
    const int16_t * cr = cos_q14 + static_cast<size_t>(pos) * half;
    const int16_t * sr = sin_q14 + static_cast<size_t>(pos) * half;
    constexpr float inv_q14 = 1.0f / 16384.0f;
    for (int32_t i = threadIdx.x; i < half; i += blockDim.x) {
        const float c = static_cast<float>(cr[i]);
        const float s = static_cast<float>(sr[i]);
        if (!neox) {
            const float x0 = qh[2 * i];
            const float x1 = qh[2 * i + 1];
            qh[2 * i]     = (x0 * c - x1 * s) * inv_q14;
            qh[2 * i + 1] = (x0 * s + x1 * c) * inv_q14;
        } else {
            const float x0 = qh[i];
            const float x1 = qh[i + half];
            qh[i]        = (x0 * c - x1 * s) * inv_q14;
            qh[i + half] = (x0 * s + x1 * c) * inv_q14;
        }
    }
}

__global__ void k_kv_norm_rope_store(float * k, const float * v, const float * k_norm,
                                     const int16_t * cos_q14, const int16_t * sin_q14,
                                     int8_t * kv_kq, float * kv_ks, int8_t * kv_vq, float * kv_vs,
                                     int32_t B, int32_t n_layers, int32_t max_ctx, int32_t n_kv_heads,
                                     int32_t HD, int32_t layer, int32_t pos, float eps,
                                     bool has_qk_norm, bool neox) {
    const int32_t kh = blockIdx.x;
    const int32_t b = blockIdx.y;
    if (kh >= n_kv_heads || b >= B) return;
    float * kh_ptr = k + (static_cast<size_t>(b) * n_kv_heads + kh) * HD;
    const float * vh_ptr = v + (static_cast<size_t>(b) * n_kv_heads + kh) * HD;

    if (threadIdx.x == 0) {
        if (has_qk_norm) {
            float s = 0.0f;
            for (int32_t i = 0; i < HD; ++i) s = s + (kh_ptr[i] * kh_ptr[i]);
            const float inv_rms = rsqrt_exact((s / static_cast<float>(HD)) + eps);
            for (int32_t i = 0; i < HD; ++i) kh_ptr[i] = (kh_ptr[i] * inv_rms) * k_norm[i];
        }
        const int32_t half = HD >> 1;
        const int16_t * cr = cos_q14 + static_cast<size_t>(pos) * half;
        const int16_t * sr = sin_q14 + static_cast<size_t>(pos) * half;
        constexpr float inv_q14 = 1.0f / 16384.0f;
        for (int32_t i = 0; i < half; ++i) {
            const float c = static_cast<float>(cr[i]);
            const float s = static_cast<float>(sr[i]);
            if (!neox) {
                const float x0 = kh_ptr[2 * i], x1 = kh_ptr[2 * i + 1];
                kh_ptr[2 * i]     = (x0 * c - x1 * s) * inv_q14;
                kh_ptr[2 * i + 1] = (x0 * s + x1 * c) * inv_q14;
            } else {
                const float x0 = kh_ptr[i], x1 = kh_ptr[i + half];
                kh_ptr[i]        = (x0 * c - x1 * s) * inv_q14;
                kh_ptr[i + half] = (x0 * s + x1 * c) * inv_q14;
            }
        }
        const size_t hidx = ((static_cast<size_t>(b) * n_layers + layer) * max_ctx + pos) * n_kv_heads + kh;
        kv_ks[hidx] = quantize_row_i8(kh_ptr, kv_kq + hidx * HD, HD);
        kv_vs[hidx] = quantize_row_i8(vh_ptr, kv_vq + hidx * HD, HD);
    }
}

// Exact ascending causal attention per (b, h) over t = 0..pos.
// Block size = 128 threads (>= HD). Shared memory holds scores[pos+1], weights[pos+1], q_i8[HD].
__global__ void k_causal_attention_exact(const float * q,
                                         const int8_t * kv_kq, const float * kv_ks,
                                         const int8_t * kv_vq, const float * kv_vs,
                                         float * attn_out,
                                         int32_t B, int32_t n_layers, int32_t max_ctx,
                                         int32_t n_heads, int32_t n_kv_heads, int32_t HD,
                                         int32_t layer, int32_t pos, float inv_sqrt_hd) {
    const int32_t h = blockIdx.x;
    const int32_t b = blockIdx.y;
    if (h >= n_heads || b >= B) return;
    const int32_t kh = h / (n_heads / n_kv_heads);

    extern __shared__ float smem[];
    float * scores = smem;                        // [pos + 1]
    float * weights = smem + (pos + 1);           // [pos + 1]
    __shared__ int8_t q_i8[256];                  // HD <= 256
    __shared__ float s_qscale;
    __shared__ float s_max;
    __shared__ float s_sumw;

    const float * qh = q + (static_cast<size_t>(b) * n_heads + h) * HD;
    if (threadIdx.x == 0) {
        s_qscale = quantize_row_i8(qh, q_i8, HD);
    }
    __syncthreads();

    const float q_scale = s_qscale;
    const int32_t * q4 = reinterpret_cast<const int32_t *>(q_i8);
    const int32_t hd4 = HD >> 2;
    const size_t kv_base = (static_cast<size_t>(b) * n_layers + layer) * max_ctx;

    // 1. Compute scores[t] for t = 0..pos in parallel
    for (int32_t t = threadIdx.x; t <= pos; t += blockDim.x) {
        const size_t kidx = (kv_base + t) * n_kv_heads + kh;
        const int32_t * k4 = reinterpret_cast<const int32_t *>(kv_kq + kidx * HD);
        int32_t dot = 0;
        for (int32_t d4 = 0; d4 < hd4; ++d4) {
            dot = DET_DP4A(q4[d4], k4[d4], dot);
        }
        scores[t] = (static_cast<float>(dot) * (q_scale * kv_ks[kidx])) * inv_sqrt_hd;
    }
    __syncthreads();

    // 2. Exact max_s
    if (threadIdx.x == 0) {
        float m = scores[0];
        for (int32_t t = 1; t <= pos; ++t) {
            if (scores[t] > m) m = scores[t];
        }
        s_max = m;
    }
    __syncthreads();

    // 3. Exact declared_exp_q32(scores[t] - max_s) in parallel
    const float max_s = s_max;
    for (int32_t t = threadIdx.x; t <= pos; t += blockDim.x) {
        weights[t] = declared_exp_q32(scores[t] - max_s);
    }
    __syncthreads();

    // 4. Exact ascending sum_w
    if (threadIdx.x == 0) {
        float sw = 0.0f;
        for (int32_t t = 0; t <= pos; ++t) sw = sw + weights[t];
        s_sumw = sw;
    }
    __syncthreads();

    // 5. Exact ascending weighted V sum per output dimension d (1 thread per d)
    const float sum_w = s_sumw;
    float * oh = attn_out + (static_cast<size_t>(b) * n_heads + h) * HD;
    if (threadIdx.x < HD) {
        const int32_t d = threadIdx.x;
        float acc = 0.0f;
        for (int32_t t = 0; t <= pos; ++t) {
            const size_t vidx = (kv_base + t) * n_kv_heads + kh;
            const float vd = static_cast<float>(kv_vq[vidx * HD + d]) * kv_vs[vidx];
            acc = acc + (weights[t] * vd);
        }
        oh[d] = acc / sum_w;
    }
}

__global__ void k_add_inplace(float * a, const float * b, int32_t N) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) a[i] = a[i] + b[i];
}

__global__ void k_swiglu(const float * gate, const float * up, float * out, int32_t N) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = swiglu_exact(gate[i], up[i]);
}

// GPU-side exact 24-bit CDF builder + compress/decompress symbol lookup (0-bit identical to Cdf24).
// One CTA per batch element `b` (256 threads).
// Mode encode (target_tokens != nullptr): outputs RansSymbol{low, freq} for target_tokens[b].
// Mode decode (slots != nullptr): outputs decoded sym + RansSymbol{low, freq} for slots[b].
__global__ void k_cdf24_step(const float * logits, float * scratch_probs, uint32_t * scratch_freq,
                             int32_t B, int32_t V,
                             const int32_t * target_tokens, const uint32_t * slots,
                             int32_t * dec_sym_out, RansSymbol * rans_out) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;
    const float * lb = logits + static_cast<size_t>(b) * V;
    float * pb = scratch_probs + static_cast<size_t>(b) * V;
    uint32_t * fb = scratch_freq + static_cast<size_t>(b) * V;

    __shared__ float s_max;
    __shared__ int32_t s_argmax;
    __shared__ float s_sump;

    // 1. Parallel max + lowest-index argmax (tie-break: lower index wins!)
    float lmax = -1e38f;
    int32_t larg = V;
    for (int32_t v = threadIdx.x; v < V; v += blockDim.x) {
        const float val = lb[v];
        if (val > lmax || (val == lmax && v < larg)) {
            lmax = val;
            larg = v;
        }
    }
    __shared__ float w_max[32];
    __shared__ int32_t w_arg[32];
    for (int off = 16; off > 0; off >>= 1) {
        const float om = DET_SHFL_DOWN(lmax, off);
        const int32_t oa = DET_SHFL_DOWN(larg, off);
        if (om > lmax || (om == lmax && oa < larg)) {
            lmax = om;
            larg = oa;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        w_max[threadIdx.x >> 5] = lmax;
        w_arg[threadIdx.x >> 5] = larg;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float m = w_max[0];
        int32_t a = w_arg[0];
        for (int w = 1; w < nw; ++w) {
            if (w_max[w] > m || (w_max[w] == m && w_arg[w] < a)) {
                m = w_max[w];
                a = w_arg[w];
            }
        }
        s_max = m;
        s_argmax = a;
    }
    __syncthreads();

    // 2. Parallel declared_exp_q32 + exact 256-chunk tree sum (0-bit identical to Cdf24::build_from_logits!)
    __shared__ float chunk_sums[CDF_BUCKETS];
    const float max_v = s_max;
    const int32_t v0 = static_cast<int32_t>((uint64_t(threadIdx.x) * uint64_t(V)) / CDF_BUCKETS);
    const int32_t v1 = static_cast<int32_t>((uint64_t(threadIdx.x + 1U) * uint64_t(V)) / CDF_BUCKETS);
    {
        float cs = 0.0f;
        for (int32_t v = v0; v < v1; ++v) {
            const float p = declared_exp_q32(lb[v] - max_v);
            pb[v] = p;
            cs = cs + p;
        }
        chunk_sums[threadIdx.x] = cs;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float sp = 0.0f;
        for (uint32_t c = 0; c < CDF_BUCKETS; ++c) sp = sp + chunk_sums[c];
        s_sump = sp;
    }
    __syncthreads();

    // 3. Parallel freq[v] computation + per-chunk uint32 sums (256 contiguous buckets!)
    __shared__ uint32_t chunk_fsum[CDF_BUCKETS];
    const float sum_p = s_sump;
    const uint32_t avail = CDF_TOTAL - static_cast<uint32_t>(V);
    const float avail_f = static_cast<float>(avail);
    {
        uint32_t cfs = 0;
        for (int32_t v = v0; v < v1; ++v) {
            const float scaled = (pb[v] / sum_p) * avail_f;
            uint32_t extra = 0;
            if (scaled > 0.0f) {
                const uint32_t fl = static_cast<uint32_t>(scaled);
                extra = fl > avail ? avail : fl;
            }
            const uint32_t f = 1U + extra;
            fb[v] = f;
            cfs += f;
        }
        chunk_fsum[threadIdx.x] = cfs;
    }
    __syncthreads();

    // 4. Remainder fixup + O(256 + V/256) bucketed prefix sum / decode lookup in thread 0!
    if (threadIdx.x == 0) {
        uint64_t sum_freq = 0;
        for (uint32_t c = 0; c < CDF_BUCKETS; ++c) sum_freq += chunk_fsum[c];

        const int32_t argmax = s_argmax;
        const uint32_t arg_chunk = static_cast<uint32_t>((uint64_t(argmax) * CDF_BUCKETS) / uint64_t(V));
        // Find exact chunk owning argmax (integer division rounding guard)
        uint32_t ac = arg_chunk;
        while (ac + 1U < CDF_BUCKETS &&
               static_cast<int32_t>((uint64_t(ac + 1U) * uint64_t(V)) / CDF_BUCKETS) <= argmax) {
            ++ac;
        }
        while (ac > 0U &&
               static_cast<int32_t>((uint64_t(ac) * uint64_t(V)) / CDF_BUCKETS) > argmax) {
            --ac;
        }

        if (sum_freq <= CDF_TOTAL) {
            const uint32_t delta = static_cast<uint32_t>(CDF_TOTAL - sum_freq);
            fb[argmax] += delta;
            chunk_fsum[ac] += delta;
        } else {
            uint64_t excess = sum_freq - CDF_TOTAL;
            if (fb[argmax] > 1U + excess) {
                const uint32_t delta = static_cast<uint32_t>(excess);
                fb[argmax] -= delta;
                chunk_fsum[ac] -= delta;
            } else {
                for (uint32_t c = 0; c < CDF_BUCKETS && excess > 0; ++c) {
                    const int32_t cv0 = static_cast<int32_t>((uint64_t(c) * uint64_t(V)) / CDF_BUCKETS);
                    const int32_t cv1 = static_cast<int32_t>((uint64_t(c + 1U) * uint64_t(V)) / CDF_BUCKETS);
                    for (int32_t v = cv0; v < cv1 && excess > 0; ++v) {
                        if (fb[v] > 1U) {
                            const uint64_t take = (excess < (fb[v] - 1U)) ? excess : (fb[v] - 1U);
                            fb[v] -= static_cast<uint32_t>(take);
                            chunk_fsum[c] -= static_cast<uint32_t>(take);
                            excess -= take;
                        }
                    }
                }
            }
        }

        if (target_tokens != nullptr) {
            const int32_t tgt = target_tokens[b];
            uint32_t low = 0;
            for (uint32_t c = 0; c < CDF_BUCKETS; ++c) {
                const int32_t cv0 = static_cast<int32_t>((uint64_t(c) * uint64_t(V)) / CDF_BUCKETS);
                const int32_t cv1 = static_cast<int32_t>((uint64_t(c + 1U) * uint64_t(V)) / CDF_BUCKETS);
                if (tgt >= cv1) {
                    low += chunk_fsum[c];
                } else {
                    for (int32_t v = cv0; v < tgt; ++v) low += fb[v];
                    break;
                }
            }
            rans_out[b] = {low, fb[tgt]};
        } else {
            const uint32_t slot = slots[b];
            uint32_t acc = 0;
            int32_t sym = V - 1;
            for (uint32_t c = 0; c < CDF_BUCKETS; ++c) {
                const uint32_t next_c = acc + chunk_fsum[c];
                if (slot < next_c) {
                    const int32_t cv0 = static_cast<int32_t>((uint64_t(c) * uint64_t(V)) / CDF_BUCKETS);
                    const int32_t cv1 = static_cast<int32_t>((uint64_t(c + 1U) * uint64_t(V)) / CDF_BUCKETS);
                    for (int32_t v = cv0; v < cv1; ++v) {
                        const uint32_t next_v = acc + fb[v];
                        if (slot < next_v) {
                            sym = v;
                            break;
                        }
                        acc = next_v;
                    }
                    break;
                }
                acc = next_c;
            }
            dec_sym_out[b] = sym;
            rans_out[b] = {acc, fb[sym]};
        }
    }
}

} // namespace

struct CudaEngine::Impl {
    int32_t max_batch = 1;
    int32_t max_ctx = 2048;
    float inv_sqrt_hd = 0.0f;

    DevW8Matrix token_embd;
    DevW8Matrix lm_head;
    float * output_norm = nullptr;
    std::vector<DevLayer> layers;

    int16_t * d_cos_q14 = nullptr;
    int16_t * d_sin_q14 = nullptr;

    // KV cache: [max_batch, n_layers, max_ctx, n_kv_heads, head_dim]
    int8_t * d_kv_kq = nullptr;
    float * d_kv_ks = nullptr;
    int8_t * d_kv_vq = nullptr;
    float * d_kv_vs = nullptr;
    size_t kv_q_bytes = 0;
    size_t kv_s_bytes = 0;

    // Activation scratch buffers
    int32_t * d_tokens = nullptr;
    int32_t * d_targets = nullptr;
    uint32_t * d_slots = nullptr;
    int32_t * d_dec_sym = nullptr;
    RansSymbol * d_rans = nullptr;

    float * d_x = nullptr;
    int8_t * d_qx = nullptr;
    float * d_scale_x = nullptr;
    float * d_q = nullptr;
    float * d_k = nullptr;
    float * d_v = nullptr;
    float * d_attn_out = nullptr;
    float * d_proj_out = nullptr;
    float * d_gate = nullptr;
    float * d_up = nullptr;
    float * d_swiglu = nullptr;
    float * d_logits = nullptr;
    float * d_cdf_probs = nullptr;
    uint32_t * d_cdf_freq = nullptr;

    ~Impl() {
        token_embd.free_dev();
        lm_head.free_dev();
        if (output_norm) cudaFree(output_norm);
        for (auto & l : layers) l.free_dev();
        if (d_cos_q14) cudaFree(d_cos_q14);
        if (d_sin_q14) cudaFree(d_sin_q14);
        if (d_kv_kq) cudaFree(d_kv_kq);
        if (d_kv_ks) cudaFree(d_kv_ks);
        if (d_kv_vq) cudaFree(d_kv_vq);
        if (d_kv_vs) cudaFree(d_kv_vs);
        if (d_tokens) cudaFree(d_tokens);
        if (d_targets) cudaFree(d_targets);
        if (d_slots) cudaFree(d_slots);
        if (d_dec_sym) cudaFree(d_dec_sym);
        if (d_rans) cudaFree(d_rans);
        if (d_x) cudaFree(d_x);
        if (d_qx) cudaFree(d_qx);
        if (d_scale_x) cudaFree(d_scale_x);
        if (d_q) cudaFree(d_q);
        if (d_k) cudaFree(d_k);
        if (d_v) cudaFree(d_v);
        if (d_attn_out) cudaFree(d_attn_out);
        if (d_proj_out) cudaFree(d_proj_out);
        if (d_gate) cudaFree(d_gate);
        if (d_up) cudaFree(d_up);
        if (d_swiglu) cudaFree(d_swiglu);
        if (d_logits) cudaFree(d_logits);
        if (d_cdf_probs) cudaFree(d_cdf_probs);
        if (d_cdf_freq) cudaFree(d_cdf_freq);
    }

    void run_backbone(const ModelConfig & c, const int32_t * h_tokens, int32_t B, int32_t pos,
                      LayerTrace * trace_b0) {
        if (B <= 0 || B > max_batch) throw std::runtime_error("Batch size out of range");
        if (pos < 0 || pos >= max_ctx) throw std::runtime_error("Pos out of range");

        CUDA_CHECK(cudaMemcpy(d_tokens, h_tokens, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice));

        const int32_t D = c.d_model;
        const int32_t HD = c.head_dim;
        const int32_t q_dim = c.n_heads * HD;
        const int32_t kv_dim = c.n_kv_heads * HD;
        const int32_t FF = c.d_ff;

        // 1. Token embedding lookup
        k_embed_lookup<<<dim3((D + 255) / 256, B), 256>>>(d_tokens, token_embd.data, token_embd.scale, d_x, B, D);

        if (trace_b0) trace_b0->layer_sha256.resize(c.n_layers);
        std::vector<float> h_x_dbg;
        if (trace_b0) h_x_dbg.resize(D);

        // 2. Layers
        for (int32_t l = 0; l < c.n_layers; ++l) {
            const DevLayer & dl = layers[l];

            // Attn RMSNorm + quantize
            k_rmsnorm_quant<<<B, 256, (static_cast<size_t>(D) + 2U) * sizeof(float)>>>(
                d_x, dl.attn_norm, d_qx, d_scale_x, B, D, c.rms_eps);

            // Q, K, V projections
            launch_matmul_w8a8(dl.wq, d_qx, d_scale_x, d_q, B);
            launch_matmul_w8a8(dl.wk, d_qx, d_scale_x, d_k, B);
            launch_matmul_w8a8(dl.wv, d_qx, d_scale_x, d_v, B);

            // QK-Norm + RoPE + KV store
            k_q_norm_rope<<<dim3(c.n_heads, B), 64>>>(
                d_q, dl.q_norm, d_cos_q14, d_sin_q14, B, c.n_heads, HD, pos, c.rms_eps, c.has_qk_norm, c.rope_neox);
            k_kv_norm_rope_store<<<dim3(c.n_kv_heads, B), 32>>>(
                d_k, d_v, dl.k_norm, d_cos_q14, d_sin_q14,
                d_kv_kq, d_kv_ks, d_kv_vq, d_kv_vs,
                B, c.n_layers, max_ctx, c.n_kv_heads, HD, l, pos, c.rms_eps, c.has_qk_norm, c.rope_neox);

            // Exact ascending causal attention
            const size_t attn_smem = 2U * static_cast<size_t>(pos + 1) * sizeof(float);
            k_causal_attention_exact<<<dim3(c.n_heads, B), 128, attn_smem>>>(
                d_q, d_kv_kq, d_kv_ks, d_kv_vq, d_kv_vs, d_attn_out,
                B, c.n_layers, max_ctx, c.n_heads, c.n_kv_heads, HD, l, pos, inv_sqrt_hd);

            // Output projection + residual
            k_quantize_rows<<<B, 256>>>(d_attn_out, d_qx, d_scale_x, B, q_dim);
            launch_matmul_w8a8(dl.wo, d_qx, d_scale_x, d_proj_out, B);
            k_add_inplace<<<(B * D + 255) / 256, 256>>>(d_x, d_proj_out, B * D);

            // FFN RMSNorm + SwiGLU + down projection + residual
            k_rmsnorm_quant<<<B, 256, (static_cast<size_t>(D) + 2U) * sizeof(float)>>>(
                d_x, dl.ffn_norm, d_qx, d_scale_x, B, D, c.rms_eps);
            launch_matmul_w8a8(dl.wgate, d_qx, d_scale_x, d_gate, B);
            launch_matmul_w8a8(dl.wup, d_qx, d_scale_x, d_up, B);
            k_swiglu<<<(B * FF + 255) / 256, 256>>>(d_gate, d_up, d_swiglu, B * FF);
            k_quantize_rows<<<B, 256>>>(d_swiglu, d_qx, d_scale_x, B, FF);
            launch_matmul_w8a8(dl.wdown, d_qx, d_scale_x, d_proj_out, B);
            k_add_inplace<<<(B * D + 255) / 256, 256>>>(d_x, d_proj_out, B * D);

            if (trace_b0) {
                CUDA_CHECK(cudaMemcpy(h_x_dbg.data(), d_x, static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToHost));
                trace_b0->layer_sha256[l] = Sha256::hash_bytes(h_x_dbg.data(), static_cast<size_t>(D) * sizeof(float));
            }
        }

        // 3. Final RMSNorm + lm_head
        k_rmsnorm_quant<<<B, 256, (static_cast<size_t>(D) + 2U) * sizeof(float)>>>(
            d_x, output_norm, d_qx, d_scale_x, B, D, c.rms_eps);
        const DevW8Matrix & out_w = c.tied_embeddings ? token_embd : lm_head;
        launch_matmul_w8a8(out_w, d_qx, d_scale_x, d_logits, B);
    }
};

CudaEngine::CudaEngine(const DetModelWeights & weights, int32_t max_batch, int32_t max_ctx)
    : cfg_(weights.cfg), impl_(std::make_unique<Impl>()) {
    const ModelConfig & c = cfg_;
    impl_->max_batch = max_batch;
    impl_->max_ctx = max_ctx;
    impl_->inv_sqrt_hd = rsqrt_exact(static_cast<float>(c.head_dim));

    impl_->token_embd.upload(weights.token_embd);
    if (!c.tied_embeddings) impl_->lm_head.upload(weights.lm_head);
    impl_->output_norm = DevLayer::upload_f32(weights.output_norm);
    impl_->layers.resize(c.n_layers);
    for (int32_t l = 0; l < c.n_layers; ++l) impl_->layers[l].upload(weights.layers[l]);

    RopeTableQ14 rope;
    rope.init(max_ctx, c.head_dim, c.rope_base);
    CUDA_CHECK(cudaMalloc(&impl_->d_cos_q14, rope.cos_q14.size() * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_sin_q14, rope.sin_q14.size() * sizeof(int16_t)));
    CUDA_CHECK(cudaMemcpy(impl_->d_cos_q14, rope.cos_q14.data(), rope.cos_q14.size() * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(impl_->d_sin_q14, rope.sin_q14.data(), rope.sin_q14.size() * sizeof(int16_t), cudaMemcpyHostToDevice));

    const size_t total_kv_heads = size_t(max_batch) * c.n_layers * max_ctx * c.n_kv_heads;
    impl_->kv_q_bytes = total_kv_heads * c.head_dim;
    impl_->kv_s_bytes = total_kv_heads * sizeof(float);
    CUDA_CHECK(cudaMalloc(&impl_->d_kv_kq, impl_->kv_q_bytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_kv_ks, impl_->kv_s_bytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_kv_vq, impl_->kv_q_bytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_kv_vs, impl_->kv_s_bytes));

    const int32_t max_in = std::max(c.d_model, std::max(c.d_ff, c.n_heads * c.head_dim));
    CUDA_CHECK(cudaMalloc(&impl_->d_tokens, size_t(max_batch) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_targets, size_t(max_batch) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_slots, size_t(max_batch) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_dec_sym, size_t(max_batch) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_rans, size_t(max_batch) * sizeof(RansSymbol)));

    CUDA_CHECK(cudaMalloc(&impl_->d_x, size_t(max_batch) * c.d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_qx, size_t(max_batch) * max_in));
    CUDA_CHECK(cudaMalloc(&impl_->d_scale_x, size_t(max_batch) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_q, size_t(max_batch) * c.n_heads * c.head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_k, size_t(max_batch) * c.n_kv_heads * c.head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_v, size_t(max_batch) * c.n_kv_heads * c.head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_attn_out, size_t(max_batch) * c.n_heads * c.head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_proj_out, size_t(max_batch) * c.d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_gate, size_t(max_batch) * c.d_ff * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_up, size_t(max_batch) * c.d_ff * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_swiglu, size_t(max_batch) * c.d_ff * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_logits, size_t(max_batch) * c.vocab_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_cdf_probs, size_t(max_batch) * c.vocab_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_cdf_freq, size_t(max_batch) * c.vocab_size * sizeof(uint32_t)));

    reset_kv();
}

CudaEngine::~CudaEngine() = default;

void CudaEngine::reset_kv() {
    CUDA_CHECK(cudaMemset(impl_->d_kv_kq, 0, impl_->kv_q_bytes));
    CUDA_CHECK(cudaMemset(impl_->d_kv_ks, 0, impl_->kv_s_bytes));
    CUDA_CHECK(cudaMemset(impl_->d_kv_vq, 0, impl_->kv_q_bytes));
    CUDA_CHECK(cudaMemset(impl_->d_kv_vs, 0, impl_->kv_s_bytes));
}

void CudaEngine::forward_step_batch(const int32_t * tokens, int32_t batch_size, int32_t pos,
                                    std::vector<float> & logits_out, LayerTrace * trace_b0) {
    impl_->run_backbone(cfg_, tokens, batch_size, pos, trace_b0);
    logits_out.resize(static_cast<size_t>(batch_size) * cfg_.vocab_size);
    CUDA_CHECK(cudaMemcpy(logits_out.data(), impl_->d_logits,
                          logits_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (trace_b0) {
        trace_b0->logits_sha256 = Sha256::hash_bytes(logits_out.data(), static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
        Cdf24 cdf;
        cdf.build_from_logits(logits_out.data(), cfg_.vocab_size);
        trace_b0->cdf_sha256 = Sha256::hash_bytes(cdf.cdf.data(), cdf.cdf.size() * sizeof(uint32_t));
    }
}

void CudaEngine::compress_step_batch(const int32_t * input_tokens, const int32_t * target_tokens,
                                     int32_t batch_size, int32_t pos, RansSymbol * syms_out) {
    impl_->run_backbone(cfg_, input_tokens, batch_size, pos, nullptr);
    CUDA_CHECK(cudaMemcpy(impl_->d_targets, target_tokens, static_cast<size_t>(batch_size) * sizeof(int32_t), cudaMemcpyHostToDevice));
    k_cdf24_step<<<batch_size, 256>>>(impl_->d_logits, impl_->d_cdf_probs, impl_->d_cdf_freq,
                                      batch_size, cfg_.vocab_size,
                                      impl_->d_targets, nullptr, nullptr, impl_->d_rans);
    CUDA_CHECK(cudaMemcpy(syms_out, impl_->d_rans, static_cast<size_t>(batch_size) * sizeof(RansSymbol), cudaMemcpyDeviceToHost));
}

void CudaEngine::decompress_step_batch(const int32_t * input_tokens, const uint32_t * slots,
                                       int32_t batch_size, int32_t pos,
                                       int32_t * syms_out, RansSymbol * rans_out) {
    impl_->run_backbone(cfg_, input_tokens, batch_size, pos, nullptr);
    CUDA_CHECK(cudaMemcpy(impl_->d_slots, slots, static_cast<size_t>(batch_size) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    k_cdf24_step<<<batch_size, 256>>>(impl_->d_logits, impl_->d_cdf_probs, impl_->d_cdf_freq,
                                      batch_size, cfg_.vocab_size,
                                      nullptr, impl_->d_slots, impl_->d_dec_sym, impl_->d_rans);
    CUDA_CHECK(cudaMemcpy(syms_out, impl_->d_dec_sym, static_cast<size_t>(batch_size) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(rans_out, impl_->d_rans, static_cast<size_t>(batch_size) * sizeof(RansSymbol), cudaMemcpyDeviceToHost));
}

} // namespace det
