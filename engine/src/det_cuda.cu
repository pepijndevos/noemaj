// Deterministic CUDA backend compiled with: --fmad=false -ftz=false -std=c++20 -O3
// Shares exact pure-integer math from det_math.hpp (declared_exp_q32, rsqrt_exact, rne_clamped_i8, swiglu_exact).

#ifndef DET_HIP_SHIM
#include "det_cuda.hpp"
#include "det_math.hpp"
#include "det_sha256.hpp"

#include <cuda_runtime.h>
#include <mma.h>
#define DET_DP4A(a, b, c) __dp4a((a), (b), (c))
#define DET_SHFL_DOWN(v, off) __shfl_down_sync(0xFFFFFFFFU, (v), (off))
#define DET_SHFL(v, src) __shfl_sync(0xFFFFFFFFU, (v), (src))
#define DET_GRAPH_INSTANTIATE(exec, g) cudaGraphInstantiate((exec), (g), 0)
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
    bool is_w4 = false;
    int8_t * data = nullptr;
    float * scale = nullptr;
    uint8_t * w4_data = nullptr;
    float * w4_scale = nullptr;

    void upload(const W8Matrix & m) {
        rows = m.rows;
        cols = m.cols;
        is_w4 = m.is_w4;
        if (is_w4) {
            CUDA_CHECK(cudaMalloc(&w4_data, m.w4_data.size()));
            CUDA_CHECK(cudaMemcpy(w4_data, m.w4_data.data(), m.w4_data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&w4_scale, m.w4_scale.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(w4_scale, m.w4_scale.data(), m.w4_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMalloc(&data, m.data.size()));
            CUDA_CHECK(cudaMemcpy(data, m.data.data(), m.data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&scale, m.scale.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(scale, m.scale.data(), m.scale.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    void upload_concat2(const W8Matrix & a, const W8Matrix & b) {
        if (a.cols != b.cols || a.is_w4 != b.is_w4) throw std::runtime_error("upload_concat2 mismatch");
        rows = a.rows + b.rows;
        cols = a.cols;
        is_w4 = a.is_w4;
        if (is_w4) {
            const size_t data_bytes = a.w4_data.size() + b.w4_data.size();
            const size_t scale_elems = a.w4_scale.size() + b.w4_scale.size();
            CUDA_CHECK(cudaMalloc(&w4_data, data_bytes));
            CUDA_CHECK(cudaMemcpy(w4_data, a.w4_data.data(), a.w4_data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(w4_data + a.w4_data.size(), b.w4_data.data(), b.w4_data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&w4_scale, scale_elems * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(w4_scale, a.w4_scale.data(), a.w4_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(w4_scale + a.w4_scale.size(), b.w4_scale.data(), b.w4_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            const size_t data_bytes = a.data.size() + b.data.size();
            const size_t scale_elems = a.scale.size() + b.scale.size();
            CUDA_CHECK(cudaMalloc(&data, data_bytes));
            CUDA_CHECK(cudaMemcpy(data, a.data.data(), a.data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(data + a.data.size(), b.data.data(), b.data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&scale, scale_elems * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(scale, a.scale.data(), a.scale.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(scale + a.scale.size(), b.scale.data(), b.scale.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    void upload_concat3(const W8Matrix & a, const W8Matrix & b, const W8Matrix & c) {
        if (a.cols != b.cols || a.cols != c.cols || a.is_w4 != b.is_w4 || a.is_w4 != c.is_w4) {
            throw std::runtime_error("upload_concat3 mismatch");
        }
        rows = a.rows + b.rows + c.rows;
        cols = a.cols;
        is_w4 = a.is_w4;
        if (is_w4) {
            const size_t data_bytes = a.w4_data.size() + b.w4_data.size() + c.w4_data.size();
            const size_t scale_elems = a.w4_scale.size() + b.w4_scale.size() + c.w4_scale.size();
            CUDA_CHECK(cudaMalloc(&w4_data, data_bytes));
            CUDA_CHECK(cudaMemcpy(w4_data, a.w4_data.data(), a.w4_data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(w4_data + a.w4_data.size(), b.w4_data.data(), b.w4_data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(w4_data + a.w4_data.size() + b.w4_data.size(), c.w4_data.data(), c.w4_data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&w4_scale, scale_elems * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(w4_scale, a.w4_scale.data(), a.w4_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(w4_scale + a.w4_scale.size(), b.w4_scale.data(), b.w4_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(w4_scale + a.w4_scale.size() + b.w4_scale.size(), c.w4_scale.data(), c.w4_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            const size_t data_bytes = a.data.size() + b.data.size() + c.data.size();
            const size_t scale_elems = a.scale.size() + b.scale.size() + c.scale.size();
            CUDA_CHECK(cudaMalloc(&data, data_bytes));
            CUDA_CHECK(cudaMemcpy(data, a.data.data(), a.data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(data + a.data.size(), b.data.data(), b.data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(data + a.data.size() + b.data.size(), c.data.data(), c.data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&scale, scale_elems * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(scale, a.scale.data(), a.scale.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(scale + a.scale.size(), b.scale.data(), b.scale.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(scale + a.scale.size() + b.scale.size(), c.scale.data(), c.scale.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    void free_dev() {
        if (data) cudaFree(data);
        if (scale) cudaFree(scale);
        if (w4_data) cudaFree(w4_data);
        if (w4_scale) cudaFree(w4_scale);
        data = nullptr;
        scale = nullptr;
        w4_data = nullptr;
        w4_scale = nullptr;
        is_w4 = false;
    }
};

struct DevLayer {
    float * attn_norm = nullptr;
    float * ffn_norm = nullptr;
    float * q_norm = nullptr;
    float * k_norm = nullptr;
    DevW8Matrix wqkv, wo, wgateup, wdown;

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
        wqkv.upload_concat3(lw.wq, lw.wk, lw.wv);
        wo.upload(lw.wo);
        wgateup.upload_concat2(lw.wgate, lw.wup);
        wdown.upload(lw.wdown);
    }

    void free_dev() {
        if (attn_norm) cudaFree(attn_norm);
        if (ffn_norm) cudaFree(ffn_norm);
        if (q_norm) cudaFree(q_norm);
        if (k_norm) cudaFree(k_norm);
        wqkv.free_dev(); wo.free_dev(); wgateup.free_dev(); wdown.free_dev();
    }
};

struct DecodeOutPacked {
    int32_t sym;
    uint32_t low;
    uint32_t freq;
};

// ---------------------------------------------------------------------------
// Deterministic CUDA / HIP kernels (0-bit identical to ScalarOracle)
// ---------------------------------------------------------------------------

__global__ void k_embed_lookup(const int32_t * tokens, const int8_t * embd, const float * embd_scale,
                               float * x, int32_t M, int32_t D) {
    const int32_t m = blockIdx.y;
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= D) return;
    const int32_t tid = tokens[m];
    const int8_t q = embd[static_cast<size_t>(tid) * D + i];
    x[static_cast<size_t>(m) * D + i] = static_cast<float>(q) * embd_scale[tid];
}

// Fused optional residual add (x += residual) + exact ascending RMSNorm (in smem) + INT8 quantize.
__global__ void k_add_rmsnorm_quant(float * x, const float * residual, const float * weight,
                                    int8_t * qx, float * scale_x,
                                    int32_t M, int32_t D, float eps) {
    const int32_t m = blockIdx.x;
    if (m >= M) return;
    float * xb = x + static_cast<size_t>(m) * D;
    int8_t * qxb = qx + static_cast<size_t>(m) * D;

    extern __shared__ float smem[];
    if (residual != nullptr) {
        const float * rb = residual + static_cast<size_t>(m) * D;
        for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = xb[i] + rb[i];
            xb[i] = v;
            smem[i] = v;
        }
    } else {
        for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
            smem[i] = xb[i];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int32_t i = 0; i < D; ++i) {
            const float v = smem[i];
            s = s + (v * v);
        }
        const float mean = s / static_cast<float>(D);
        smem[D] = rsqrt_exact(mean + eps);
    }
    __syncthreads();

    const float inv_rms = smem[D];
    float local_max = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = (smem[i] * inv_rms) * weight[i];
        smem[i] = v;
        const float a = bits_to_f32(f32_to_bits(v) & 0x7FFFFFFFU);
        if (a > local_max) local_max = a;
    }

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
        scale_x[m] = (f32_to_bits(amax) < 0x05000000U) ? 0.0f : (amax / 127.0f);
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

// Quantize float[M, N] -> int8[M, N] + scale[M]
__global__ void k_quantize_rows(const float * src, int8_t * dst, float * scale_out, int32_t M, int32_t N) {
    const int32_t m = blockIdx.x;
    if (m >= M) return;
    const float * sb = src + static_cast<size_t>(m) * N;
    int8_t * db = dst + static_cast<size_t>(m) * N;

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
        scale_out[m] = (f32_to_bits(amax) < 0x05000000U) ? 0.0f : (amax / 127.0f);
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

// Fused SwiGLU(gate, up) from packed gateup[M, 2*FF] + INT8 quantization -> qx[M, FF], scale_x[M].
__global__ void k_swiglu_quant(const float * gateup, float * scratch_swiglu,
                               int8_t * qx, float * scale_x, int32_t M, int32_t FF, bool use_smem) {
    const int32_t m = blockIdx.x;
    if (m >= M) return;
    const float * gb = gateup + static_cast<size_t>(m) * (2 * FF);
    const float * ub = gb + FF;
    int8_t * qxb = qx + static_cast<size_t>(m) * FF;

    extern __shared__ float smem[];
    float * buf = use_smem ? smem : (scratch_swiglu + static_cast<size_t>(m) * FF);

    float local_max = 0.0f;
    for (int32_t i = threadIdx.x; i < FF; i += blockDim.x) {
        const float v = swiglu_exact(gb[i], ub[i]);
        buf[i] = v;
        const float a = bits_to_f32(f32_to_bits(v) & 0x7FFFFFFFU);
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
        scale_x[m] = (f32_to_bits(amax) < 0x05000000U) ? 0.0f : (amax / 127.0f);
    }
    __syncthreads();

    const float amax = s_amax;
    if (f32_to_bits(amax) < 0x05000000U) {
        for (int32_t i = threadIdx.x; i < FF; i += blockDim.x) qxb[i] = 0;
    } else {
        const float inv_scale = 127.0f / amax;
        for (int32_t i = threadIdx.x; i < FF; i += blockDim.x) {
            qxb[i] = rne_clamped_i8(buf[i] * inv_scale);
        }
    }
}

// Exact associative int32 __dp4a W8A8 matmul for small M (< 8), with int4 vectorized loads.
__global__ void k_matmul_w8a8_dp4a(const int8_t * __restrict__ W, const float * __restrict__ scale_w,
                                   const int8_t * __restrict__ qx, const float * __restrict__ scale_x,
                                   float * __restrict__ y, int32_t M, int32_t rows, int32_t cols) {
    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t r = blockIdx.x * 4 + warp_id;
    const int32_t m = blockIdx.y;
    if (r >= rows || m >= M) return;

    int32_t acc = 0;
    if ((cols & 15) == 0) {
        const int32_t cols16 = cols >> 4;
        const int4 * wr16 = reinterpret_cast<const int4 *>(W + static_cast<size_t>(r) * cols);
        const int4 * x16  = reinterpret_cast<const int4 *>(qx + static_cast<size_t>(m) * cols);
        for (int32_t c = lane; c < cols16; c += 32) {
            const int4 wv = wr16[c];
            const int4 xv = x16[c];
            acc = DET_DP4A(wv.x, xv.x, acc);
            acc = DET_DP4A(wv.y, xv.y, acc);
            acc = DET_DP4A(wv.z, xv.z, acc);
            acc = DET_DP4A(wv.w, xv.w, acc);
        }
    } else {
        const int32_t cols4 = cols >> 2;
        const int32_t * wr4 = reinterpret_cast<const int32_t *>(W + static_cast<size_t>(r) * cols);
        const int32_t * x4  = reinterpret_cast<const int32_t *>(qx + static_cast<size_t>(m) * cols);
        for (int32_t c = lane; c < cols4; c += 32) {
            acc = DET_DP4A(wr4[c], x4[c], acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += DET_SHFL_DOWN(acc, off);
    }
    if (lane == 0) {
        const float combined_scale = scale_w[r] * scale_x[m];
        y[static_cast<size_t>(m) * rows + r] = static_cast<float>(acc) * combined_scale;
    }
}

#ifdef DET_HIP_SHIM
// Shared-memory tiled W8A8 sdot4 GEMM for HIP (RDNA3 Wave32) with int4 vectorized loads.
template <int BN, int TN>
__global__ void k_matmul_w8a8_tiled(const int8_t * __restrict__ W, const float * __restrict__ scale_w,
                                    const int8_t * __restrict__ qx, const float * __restrict__ scale_x,
                                    float * __restrict__ y, int32_t M, int32_t rows, int32_t cols) {
    constexpr int BM = 64;
    constexpr int BK = 64;

    __shared__ int32_t sW[BM][BK / 4];
    __shared__ int32_t sX[BN][BK / 4];

    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int tid = ty * 16 + tx; // 0..255

    const int row_base = blockIdx.x * BM;
    const int b_base   = blockIdx.y * BN;
    const int cols16   = cols >> 4;

    int32_t acc[4][TN];
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        #pragma unroll
        for (int n = 0; n < TN; ++n) acc[m][n] = 0;

    for (int k0 = 0; k0 < cols16; k0 += (BK / 16)) {
        // Load sW[64][16] = 256 int4s -> 1 int4 per thread!
        {
            const int r_loc = tid >> 2;
            const int k4    = tid & 3;
            const int r_glob = row_base + r_loc;
            const int k_glob = k0 + k4;
            int4 val = make_int4(0, 0, 0, 0);
            if (r_glob < rows && k_glob < cols16) {
                val = reinterpret_cast<const int4 *>(W + static_cast<size_t>(r_glob) * cols)[k_glob];
            }
            reinterpret_cast<int4 *>(&sW[r_loc][0])[k4] = val;
        }
        // Load sX[BN][16] = (BN * 4) int4s -> 128 or 256 int4s
        if (tid < BN * 4) {
            const int b_loc = tid >> 2;
            const int k4    = tid & 3;
            const int b_glob = b_base + b_loc;
            const int k_glob = k0 + k4;
            int4 val = make_int4(0, 0, 0, 0);
            if (b_glob < M && k_glob < cols16) {
                val = reinterpret_cast<const int4 *>(qx + static_cast<size_t>(b_glob) * cols)[k_glob];
            }
            reinterpret_cast<int4 *>(&sX[b_loc][0])[k4] = val;
        }
        __syncthreads();

        const int r0 = ty * 4;
        const int b0 = tx * TN;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int32_t xv[TN];
            #pragma unroll
            for (int n = 0; n < TN; ++n) xv[n] = sX[b0 + n][k];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int32_t wv = sW[r0 + m][k];
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    acc[m][n] = DET_DP4A(wv, xv[n], acc[m][n]);
                }
            }
        }
        __syncthreads();
    }

    const int r0 = row_base + ty * 4;
    const int b0 = b_base + tx * TN;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int rg = r0 + m;
        if (rg < rows) {
            const float sw = scale_w[rg];
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                if (b0 + n < M) {
                    y[static_cast<size_t>(b0 + n) * rows + rg] = static_cast<float>(acc[m][n]) * (sw * scale_x[b0 + n]);
                }
            }
        }
    }
}
#else
// Deterministic Turing (sm_75+) INT8 Tensor Core GEMM (wmma s8 x s8 -> exact int32).
template <int BM, int BN, int NWARPS>
__global__ void k_matmul_w8a8_wmma(const int8_t * __restrict__ W, const float * __restrict__ scale_w,
                                   const int8_t * __restrict__ qx, const float * __restrict__ scale_x,
                                   float * __restrict__ y, int32_t M, int32_t rows, int32_t cols) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    using namespace nvcuda;
    constexpr int BK = 64;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int M_WARPS = BM / 16;

    __shared__ union {
        struct {
            signed char sW[BM][BK];
            signed char sX[BN][BK];
        } in;
        int32_t sC[BN][BM];
    } smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int warp_m = (warp_id % M_WARPS) * 16;
    const int warp_n = (warp_id / M_WARPS) * 32;

    const int row_base = blockIdx.x * BM;
    const int b_base   = blockIdx.y * BN;
    const int cols16   = cols >> 4;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc0, acc1;
    wmma::fill_fragment(acc0, 0);
    wmma::fill_fragment(acc1, 0);

    for (int k0 = 0; k0 < cols; k0 += BK) {
        for (int idx = tid; idx < (BM * BK) / 16; idx += NTHREADS) {
            const int r_loc = idx >> 2;
            const int k4    = idx & 3;
            const int r_glob = row_base + r_loc;
            const int k_glob16 = (k0 >> 4) + k4;
            int4 val = make_int4(0, 0, 0, 0);
            if (r_glob < rows && k_glob16 < cols16) {
                val = reinterpret_cast<const int4 *>(W + static_cast<size_t>(r_glob) * cols)[k_glob16];
            }
            reinterpret_cast<int4 *>(&smem.in.sW[r_loc][0])[k4] = val;
        }
        for (int idx = tid; idx < (BN * BK) / 16; idx += NTHREADS) {
            const int b_loc = idx >> 2;
            const int k4    = idx & 3;
            const int b_glob = b_base + b_loc;
            const int k_glob16 = (k0 >> 4) + k4;
            int4 val = make_int4(0, 0, 0, 0);
            if (b_glob < M && k_glob16 < cols16) {
                val = reinterpret_cast<const int4 *>(qx + static_cast<size_t>(b_glob) * cols)[k_glob16];
            }
            reinterpret_cast<int4 *>(&smem.in.sX[b_loc][0])[k4] = val;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> fb0, fb1;
            wmma::load_matrix_sync(fa, &smem.in.sW[warp_m][k], BK);
            wmma::load_matrix_sync(fb0, &smem.in.sX[warp_n + 0][k], BK);
            wmma::load_matrix_sync(fb1, &smem.in.sX[warp_n + 16][k], BK);
            wmma::mma_sync(acc0, fa, fb0, acc0);
            wmma::mma_sync(acc1, fa, fb1, acc1);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.sC[warp_n + 0][warp_m], acc0, BM, wmma::mem_col_major);
    wmma::store_matrix_sync(&smem.sC[warp_n + 16][warp_m], acc1, BM, wmma::mem_col_major);
    __syncthreads();

    for (int idx = tid; idx < BN * BM; idx += NTHREADS) {
        const int n_loc = idx / BM;
        const int m_loc = idx % BM;
        const int b_glob = b_base + n_loc;
        const int r_glob = row_base + m_loc;
        if (b_glob < M && r_glob < rows) {
            const float combined_scale = scale_w[r_glob] * scale_x[b_glob];
            y[static_cast<size_t>(b_glob) * rows + r_glob] =
                static_cast<float>(smem.sC[n_loc][m_loc]) * combined_scale;
        }
    }
#endif
}
#endif

// Exact deterministic per-group (G=64) W4A8 matmul for small M (< 4): 4 warps/block, 1 warp/row,
// 8 lanes per group (4 groups in parallel per warp), strict ascending float group accumulation.
__global__ void k_matmul_w4a8_dp4a(const uint8_t * __restrict__ W4, const float * __restrict__ scale_w4,
                                   const int8_t * __restrict__ qx, const float * __restrict__ scale_x,
                                   float * __restrict__ y, int32_t M, int32_t rows, int32_t cols) {
    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t r = blockIdx.x * 4 + warp_id;
    const int32_t m = blockIdx.y;
    if (r >= rows || m >= M) return;

    const int32_t ng = cols >> 6; // G = 64
    const uint32_t * wr4 = reinterpret_cast<const uint32_t *>(W4 + static_cast<size_t>(r) * (cols >> 1));
    const float * gs = scale_w4 + static_cast<size_t>(r) * ng;
    const uint32_t * x4 = reinterpret_cast<const uint32_t *>(qx + static_cast<size_t>(m) * cols);
    const float sx = scale_x[m];

    const int32_t sg = lane >> 3; // 0..3 (which of 4 groups)
    const int32_t k  = lane & 7;  // 0..7 (which 4-byte packed word in group)

    float sum = 0.0f;
    for (int32_t g0 = 0; g0 < ng; g0 += 4) {
        const int32_t g = g0 + sg;
        int32_t acc = 0;
        if (g < ng) {
            const uint32_t p = wr4[g * 8 + k];
            const int32_t we = static_cast<int32_t>(((p & 0x0F0F0F0FU) + 0x78787878U) ^ 0x80808080U);
            const int32_t wo = static_cast<int32_t>((((p >> 4) & 0x0F0F0F0FU) + 0x78787878U) ^ 0x80808080U);

            const uint32_t xa = x4[g * 16 + 2 * k + 0];
            const uint32_t xb = x4[g * 16 + 2 * k + 1];
            const int32_t xe = static_cast<int32_t>(
                (xa & 0x000000FFU) | ((xa >> 8) & 0x0000FF00U) |
                ((xb & 0x000000FFU) << 16) | ((xb & 0x00FF0000U) << 8));
            const int32_t xo = static_cast<int32_t>(
                ((xa >> 8) & 0x000000FFU) | ((xa >> 16) & 0x0000FF00U) |
                ((xb & 0x0000FF00U) << 8) | (xb & 0xFF000000U));

            acc = DET_DP4A(we, xe, acc);
            acc = DET_DP4A(wo, xo, acc);
        }
        acc += DET_SHFL_DOWN(acc, 4);
        acc += DET_SHFL_DOWN(acc, 2);
        acc += DET_SHFL_DOWN(acc, 1);

        const int32_t a0 = DET_SHFL(acc, 0);
        const int32_t a1 = DET_SHFL(acc, 8);
        const int32_t a2 = DET_SHFL(acc, 16);
        const int32_t a3 = DET_SHFL(acc, 24);
        if (lane == 0) {
            if (g0 + 0 < ng) sum = sum + (static_cast<float>(a0) * (gs[g0 + 0] * sx));
            if (g0 + 1 < ng) sum = sum + (static_cast<float>(a1) * (gs[g0 + 1] * sx));
            if (g0 + 2 < ng) sum = sum + (static_cast<float>(a2) * (gs[g0 + 2] * sx));
            if (g0 + 3 < ng) sum = sum + (static_cast<float>(a3) * (gs[g0 + 3] * sx));
        }
    }
    if (lane == 0) {
        y[static_cast<size_t>(m) * rows + r] = sum;
    }
}

// Shared-memory tiled exact per-group (G=64) W4A8 GEMM for M >= 4 (0-bit identical on CUDA and HIP).
__global__ void k_matmul_w4a8_tiled(const uint8_t * __restrict__ W4, const float * __restrict__ scale_w4,
                                    const int8_t * __restrict__ qx, const float * __restrict__ scale_x,
                                    float * __restrict__ y, int32_t M, int32_t rows, int32_t cols) {
    constexpr int BM = 64;
    constexpr int BN = 32;

    __shared__ uint32_t sW4[BM][8];
    __shared__ float sWs[BM];
    __shared__ int32_t sXe[BN][8];
    __shared__ int32_t sXo[BN][8];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;

    const int row_base = blockIdx.x * BM;
    const int b_base   = blockIdx.y * BN;
    const int ng       = cols >> 6;

    const int r0 = ty * 4;
    const int b0 = tx * 2;
    const float sx0 = (b_base + b0 + 0 < M) ? scale_x[b_base + b0 + 0] : 0.0f;
    const float sx1 = (b_base + b0 + 1 < M) ? scale_x[b_base + b0 + 1] : 0.0f;

    float sum[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};

    for (int g = 0; g < ng; ++g) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 256;
            const int r_loc = idx >> 3;
            const int k_loc = idx & 7;
            const int r_glob = row_base + r_loc;
            uint32_t val = 0;
            if (r_glob < rows) {
                val = reinterpret_cast<const uint32_t *>(W4 + static_cast<size_t>(r_glob) * (cols >> 1))[g * 8 + k_loc];
            }
            sW4[r_loc][k_loc] = val;
        }
        if (tid < BM) {
            const int r_glob = row_base + tid;
            sWs[tid] = (r_glob < rows) ? scale_w4[static_cast<size_t>(r_glob) * ng + g] : 0.0f;
        }
        {
            const int b_loc = tid >> 3;
            const int k_loc = tid & 7;
            const int b_glob = b_base + b_loc;
            int32_t xe = 0, xo = 0;
            if (b_glob < M) {
                const uint32_t * xp = reinterpret_cast<const uint32_t *>(qx + static_cast<size_t>(b_glob) * cols);
                const uint32_t xa = xp[g * 16 + 2 * k_loc + 0];
                const uint32_t xb = xp[g * 16 + 2 * k_loc + 1];
                xe = static_cast<int32_t>(
                    (xa & 0x000000FFU) | ((xa >> 8) & 0x0000FF00U) |
                    ((xb & 0x000000FFU) << 16) | ((xb & 0x00FF0000U) << 8));
                xo = static_cast<int32_t>(
                    ((xa >> 8) & 0x000000FFU) | ((xa >> 16) & 0x0000FF00U) |
                    ((xb & 0x0000FF00U) << 8) | (xb & 0xFF000000U));
            }
            sXe[b_loc][k_loc] = xe;
            sXo[b_loc][k_loc] = xo;
        }
        __syncthreads();

        int32_t acc[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int32_t xe0 = sXe[b0 + 0][k];
            const int32_t xo0 = sXo[b0 + 0][k];
            const int32_t xe1 = sXe[b0 + 1][k];
            const int32_t xo1 = sXo[b0 + 1][k];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t p = sW4[r0 + m][k];
                const int32_t we = static_cast<int32_t>(((p & 0x0F0F0F0FU) + 0x78787878U) ^ 0x80808080U);
                const int32_t wo = static_cast<int32_t>((((p >> 4) & 0x0F0F0F0FU) + 0x78787878U) ^ 0x80808080U);
                acc[m][0] = DET_DP4A(we, xe0, acc[m][0]);
                acc[m][0] = DET_DP4A(wo, xo0, acc[m][0]);
                acc[m][1] = DET_DP4A(we, xe1, acc[m][1]);
                acc[m][1] = DET_DP4A(wo, xo1, acc[m][1]);
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float gs = sWs[r0 + m];
            sum[m][0] = sum[m][0] + (static_cast<float>(acc[m][0]) * (gs * sx0));
            sum[m][1] = sum[m][1] + (static_cast<float>(acc[m][1]) * (gs * sx1));
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int rg = row_base + r0 + m;
        if (rg < rows) {
            if (b_base + b0 + 0 < M) {
                y[static_cast<size_t>(b_base + b0 + 0) * rows + rg] = sum[m][0];
            }
            if (b_base + b0 + 1 < M) {
                y[static_cast<size_t>(b_base + b0 + 1) * rows + rg] = sum[m][1];
            }
        }
    }
}

inline void launch_matmul_w8a8(const DevW8Matrix & W, const int8_t * d_qx, const float * d_scale_x,
                               float * d_y, int32_t M, cudaStream_t stream = nullptr) {
    if (W.is_w4) {
        if (M >= 4) {
            k_matmul_w4a8_tiled<<<dim3((W.rows + 63) / 64, (M + 31) / 32), dim3(16, 16), 0, stream>>>(
                W.w4_data, W.w4_scale, d_qx, d_scale_x, d_y, M, W.rows, W.cols);
        } else {
            k_matmul_w4a8_dp4a<<<dim3((W.rows + 3) / 4, M), 128, 0, stream>>>(
                W.w4_data, W.w4_scale, d_qx, d_scale_x, d_y, M, W.rows, W.cols);
        }
        return;
    }
#ifndef DET_HIP_SHIM
    if (M > 32 && (W.cols & 15) == 0) {
        k_matmul_w8a8_wmma<64, 64, 8><<<dim3((W.rows + 63) / 64, (M + 63) / 64), 256, 0, stream>>>(
            W.data, W.scale, d_qx, d_scale_x, d_y, M, W.rows, W.cols);
        return;
    }
    if (M >= 8 && (W.cols & 15) == 0) {
        if (W.rows <= 2048) {
            k_matmul_w8a8_wmma<16, 32, 1><<<dim3((W.rows + 15) / 16, (M + 31) / 32), 32, 0, stream>>>(
                W.data, W.scale, d_qx, d_scale_x, d_y, M, W.rows, W.cols);
        } else {
            k_matmul_w8a8_wmma<32, 32, 2><<<dim3((W.rows + 31) / 32, (M + 31) / 32), 64, 0, stream>>>(
                W.data, W.scale, d_qx, d_scale_x, d_y, M, W.rows, W.cols);
        }
        return;
    }
#else
    if (M > 32 && (W.cols & 15) == 0) {
        k_matmul_w8a8_tiled<64, 4><<<dim3((W.rows + 63) / 64, (M + 63) / 64), dim3(16, 16), 0, stream>>>(
            W.data, W.scale, d_qx, d_scale_x, d_y, M, W.rows, W.cols);
        return;
    }
    if (M >= 8 && (W.cols & 15) == 0) {
        k_matmul_w8a8_tiled<32, 2><<<dim3((W.rows + 63) / 64, (M + 31) / 32), dim3(16, 16), 0, stream>>>(
            W.data, W.scale, d_qx, d_scale_x, d_y, M, W.rows, W.cols);
        return;
    }
#endif
    k_matmul_w8a8_dp4a<<<dim3((W.rows + 3) / 4, M), 128, 0, stream>>>(
        W.data, W.scale, d_qx, d_scale_x, d_y, M, W.rows, W.cols);
}

// Fused parallel Q/K optional QK-Norm + int16 Q14 RoPE + K/V Q8_0 KV cache store.
// Supports both decode (T == 1) and batched prefill (T > 1): m = blockIdx.y = b * T + t_rel, pos = start_pos + t_rel.
__global__ void k_qkv_norm_rope_store(float * qkv, const float * q_norm, const float * k_norm,
                                      const int16_t * cos_q14, const int16_t * sin_q14,
                                      int8_t * kv_kq, float * kv_ks, int8_t * kv_vq, float * kv_vs,
                                      int32_t B, int32_t T, int32_t start_pos, const int32_t * d_pos_ptr,
                                      int32_t n_layers, int32_t max_ctx,
                                      int32_t n_heads, int32_t n_kv_heads, int32_t HD,
                                      int32_t layer, float eps,
                                      bool has_qk_norm, bool neox) {
    const int32_t blk = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t M = B * T;
    if (m >= M || blk >= n_heads + n_kv_heads) return;

    const int32_t sp = (d_pos_ptr != nullptr) ? *d_pos_ptr : start_pos;
    const int32_t b = (T == 1) ? m : (m / T);
    const int32_t pos = (T == 1) ? sp : (sp + (m % T));

    const int32_t q_dim = n_heads * HD;
    const int32_t kv_dim = n_kv_heads * HD;
    const int32_t qkv_dim = q_dim + 2 * kv_dim;
    float * base = qkv + static_cast<size_t>(m) * qkv_dim;

    const int32_t half = HD >> 1;
    const int16_t * cr = cos_q14 + static_cast<size_t>(pos) * half;
    const int16_t * sr = sin_q14 + static_cast<size_t>(pos) * half;
    constexpr float inv_q14 = 1.0f / 16384.0f;

    __shared__ float s_vec[256];
    __shared__ float s_inv_rms;
    __shared__ float s_amax;
    __shared__ float warp_max[4];

    if (blk < n_heads) {
        float * qh = base + static_cast<size_t>(blk) * HD;
        for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) s_vec[i] = qh[i];
        __syncthreads();
        if (has_qk_norm) {
            if (threadIdx.x == 0) {
                float s = 0.0f;
                for (int32_t i = 0; i < HD; ++i) s = s + (s_vec[i] * s_vec[i]);
                s_inv_rms = rsqrt_exact((s / static_cast<float>(HD)) + eps);
            }
            __syncthreads();
            const float ir = s_inv_rms;
            for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) {
                s_vec[i] = (s_vec[i] * ir) * q_norm[i];
            }
            __syncthreads();
        }
        for (int32_t i = threadIdx.x; i < half; i += blockDim.x) {
            const float c = static_cast<float>(cr[i]);
            const float s = static_cast<float>(sr[i]);
            if (!neox) {
                const float x0 = s_vec[2 * i], x1 = s_vec[2 * i + 1];
                qh[2 * i]     = (x0 * c - x1 * s) * inv_q14;
                qh[2 * i + 1] = (x0 * s + x1 * c) * inv_q14;
            } else {
                const float x0 = s_vec[i], x1 = s_vec[i + half];
                qh[i]        = (x0 * c - x1 * s) * inv_q14;
                qh[i + half] = (x0 * s + x1 * c) * inv_q14;
            }
        }
        return;
    }

    const int32_t kh = blk - n_heads;
    const float * kh_in = base + q_dim + static_cast<size_t>(kh) * HD;
    const float * vh_in = base + q_dim + kv_dim + static_cast<size_t>(kh) * HD;
    const size_t hidx = ((static_cast<size_t>(b) * n_layers + layer) * max_ctx + pos) * n_kv_heads + kh;

    for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) s_vec[i] = kh_in[i];
    __syncthreads();
    if (has_qk_norm) {
        if (threadIdx.x == 0) {
            float s = 0.0f;
            for (int32_t i = 0; i < HD; ++i) s = s + (s_vec[i] * s_vec[i]);
            s_inv_rms = rsqrt_exact((s / static_cast<float>(HD)) + eps);
        }
        __syncthreads();
        const float ir = s_inv_rms;
        for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) {
            s_vec[i] = (s_vec[i] * ir) * k_norm[i];
        }
        __syncthreads();
    }
    for (int32_t i = threadIdx.x; i < half; i += blockDim.x) {
        const float c = static_cast<float>(cr[i]);
        const float s = static_cast<float>(sr[i]);
        if (!neox) {
            const float x0 = s_vec[2 * i], x1 = s_vec[2 * i + 1];
            s_vec[2 * i]     = (x0 * c - x1 * s) * inv_q14;
            s_vec[2 * i + 1] = (x0 * s + x1 * c) * inv_q14;
        } else {
            const float x0 = s_vec[i], x1 = s_vec[i + half];
            s_vec[i]        = (x0 * c - x1 * s) * inv_q14;
            s_vec[i + half] = (x0 * s + x1 * c) * inv_q14;
        }
    }
    __syncthreads();

    {
        float lmax = 0.0f;
        for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) {
            const float a = bits_to_f32(f32_to_bits(s_vec[i]) & 0x7FFFFFFFU);
            if (a > lmax) lmax = a;
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float o = DET_SHFL_DOWN(lmax, off);
            if (o > lmax) lmax = o;
        }
        if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = lmax;
        __syncthreads();
        if (threadIdx.x == 0) {
            const int nw = (blockDim.x + 31) >> 5;
            float amax = 0.0f;
            for (int w = 0; w < nw; ++w) if (warp_max[w] > amax) amax = warp_max[w];
            s_amax = amax;
            kv_ks[hidx] = (f32_to_bits(amax) < 0x05000000U) ? 0.0f : (amax / 127.0f);
        }
        __syncthreads();
        const float amax = s_amax;
        int8_t * kdst = kv_kq + hidx * HD;
        if (f32_to_bits(amax) < 0x05000000U) {
            for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) kdst[i] = 0;
        } else {
            const float inv = 127.0f / amax;
            for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) kdst[i] = rne_clamped_i8(s_vec[i] * inv);
        }
    }

    {
        float lmax = 0.0f;
        for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) {
            const float v = vh_in[i];
            s_vec[i] = v;
            const float a = bits_to_f32(f32_to_bits(v) & 0x7FFFFFFFU);
            if (a > lmax) lmax = a;
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float o = DET_SHFL_DOWN(lmax, off);
            if (o > lmax) lmax = o;
        }
        if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = lmax;
        __syncthreads();
        if (threadIdx.x == 0) {
            const int nw = (blockDim.x + 31) >> 5;
            float amax = 0.0f;
            for (int w = 0; w < nw; ++w) if (warp_max[w] > amax) amax = warp_max[w];
            s_amax = amax;
            kv_vs[hidx] = (f32_to_bits(amax) < 0x05000000U) ? 0.0f : (amax / 127.0f);
        }
        __syncthreads();
        const float amax = s_amax;
        int8_t * vdst = kv_vq + hidx * HD;
        if (f32_to_bits(amax) < 0x05000000U) {
            for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) vdst[i] = 0;
        } else {
            const float inv = 127.0f / amax;
            for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) vdst[i] = rne_clamped_i8(s_vec[i] * inv);
        }
    }
}

// Exact ascending causal attention per (m, h) over t = 0..pos (supports T == 1 and batched prefill T > 1).
__global__ void k_causal_attention_exact(const float * qkv, int32_t qkv_dim,
                                         const int8_t * kv_kq, const float * kv_ks,
                                         const int8_t * kv_vq, const float * kv_vs,
                                         float * attn_out,
                                         int32_t B, int32_t T, int32_t start_pos, const int32_t * d_pos_ptr,
                                         int32_t n_layers, int32_t max_ctx,
                                         int32_t n_heads, int32_t n_kv_heads, int32_t HD,
                                         int32_t layer, float inv_sqrt_hd) {
    const int32_t h = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t M = B * T;
    if (h >= n_heads || m >= M) return;

    const int32_t sp = (d_pos_ptr != nullptr) ? *d_pos_ptr : start_pos;
    const int32_t b = (T == 1) ? m : (m / T);
    const int32_t pos = (T == 1) ? sp : (sp + (m % T));
    const int32_t kh = h / (n_heads / n_kv_heads);

    extern __shared__ float smem[];
    float * scores = smem;                        // [pos + 1] (reused in-place as weights!)
    float * s_vs   = smem + (pos + 1);            // [pos + 1] cached kv_vs for V-accumulation
    __shared__ int8_t q_i8[256];
    __shared__ float s_qscale;
    __shared__ float s_amax;
    __shared__ float s_max;
    __shared__ float s_sumw;
    __shared__ float warp_red[8];

    const float * qh = qkv + static_cast<size_t>(m) * qkv_dim + static_cast<size_t>(h) * HD;
    {
        float lmax = 0.0f;
        for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) {
            const float a = bits_to_f32(f32_to_bits(qh[i]) & 0x7FFFFFFFU);
            if (a > lmax) lmax = a;
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float o = DET_SHFL_DOWN(lmax, off);
            if (o > lmax) lmax = o;
        }
        if ((threadIdx.x & 31) == 0) warp_red[threadIdx.x >> 5] = lmax;
        __syncthreads();
        if (threadIdx.x == 0) {
            const int nw = (blockDim.x + 31) >> 5;
            float amax = 0.0f;
            for (int w = 0; w < nw; ++w) if (warp_red[w] > amax) amax = warp_red[w];
            s_amax = amax;
            s_qscale = (f32_to_bits(amax) < 0x05000000U) ? 0.0f : (amax / 127.0f);
        }
        __syncthreads();
        const float amax = s_amax;
        if (f32_to_bits(amax) < 0x05000000U) {
            for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) q_i8[i] = 0;
        } else {
            const float inv = 127.0f / amax;
            for (int32_t i = threadIdx.x; i < HD; i += blockDim.x) q_i8[i] = rne_clamped_i8(qh[i] * inv);
        }
    }
    __syncthreads();

    const float q_scale = s_qscale;
    const int32_t hd16 = HD >> 4;
    const int32_t hd4 = HD >> 2;
    const size_t kv_base = (static_cast<size_t>(b) * n_layers + layer) * max_ctx;

    float lmax_s = -1e38f;
    if ((HD & 15) == 0) {
        const int4 * q16 = reinterpret_cast<const int4 *>(q_i8);
        for (int32_t t = threadIdx.x; t <= pos; t += blockDim.x) {
            const size_t kidx = (kv_base + t) * n_kv_heads + kh;
            const int4 * k16 = reinterpret_cast<const int4 *>(kv_kq + kidx * HD);
            int32_t dot = 0;
            for (int32_t d16 = 0; d16 < hd16; ++d16) {
                const int4 qv = q16[d16];
                const int4 kv = k16[d16];
                dot = DET_DP4A(qv.x, kv.x, dot);
                dot = DET_DP4A(qv.y, kv.y, dot);
                dot = DET_DP4A(qv.z, kv.z, dot);
                dot = DET_DP4A(qv.w, kv.w, dot);
            }
            const float sc = (static_cast<float>(dot) * (q_scale * kv_ks[kidx])) * inv_sqrt_hd;
            scores[t] = sc;
            if (sc > lmax_s) lmax_s = sc;
        }
    } else {
        const int32_t * q4 = reinterpret_cast<const int32_t *>(q_i8);
        for (int32_t t = threadIdx.x; t <= pos; t += blockDim.x) {
            const size_t kidx = (kv_base + t) * n_kv_heads + kh;
            const int32_t * k4 = reinterpret_cast<const int32_t *>(kv_kq + kidx * HD);
            int32_t dot = 0;
            for (int32_t d4 = 0; d4 < hd4; ++d4) {
                dot = DET_DP4A(q4[d4], k4[d4], dot);
            }
            const float sc = (static_cast<float>(dot) * (q_scale * kv_ks[kidx])) * inv_sqrt_hd;
            scores[t] = sc;
            if (sc > lmax_s) lmax_s = sc;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float o = DET_SHFL_DOWN(lmax_s, off);
        if (o > lmax_s) lmax_s = o;
    }
    if ((threadIdx.x & 31) == 0) warp_red[threadIdx.x >> 5] = lmax_s;
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float m_val = warp_red[0];
        for (int w = 1; w < nw; ++w) if (warp_red[w] > m_val) m_val = warp_red[w];
        s_max = m_val;
    }
    __syncthreads();

    const float max_s = s_max;
    for (int32_t t = threadIdx.x; t <= pos; t += blockDim.x) {
        scores[t] = declared_exp_q32(scores[t] - max_s);
        s_vs[t] = kv_vs[(kv_base + t) * n_kv_heads + kh];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float sw = 0.0f;
        for (int32_t t = 0; t <= pos; ++t) sw = sw + scores[t];
        s_sumw = sw;
    }
    __syncthreads();

    const float sum_w = s_sumw;
    float * oh = attn_out + (static_cast<size_t>(m) * n_heads + h) * HD;
    if (threadIdx.x < HD) {
        const int32_t d = threadIdx.x;
        float acc = 0.0f;
        const size_t stride_v = static_cast<size_t>(n_kv_heads) * HD;
        const int8_t * vp = kv_vq + (kv_base * n_kv_heads + kh) * HD + d;
        for (int32_t t = 0; t <= pos; ++t) {
            const float vd = static_cast<float>(vp[static_cast<size_t>(t) * stride_v]) * s_vs[t];
            acc = acc + (scores[t] * vd);
        }
        oh[d] = acc / sum_w;
    }
}

__global__ void k_add_inplace(float * a, const float * b, int32_t N) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) a[i] = a[i] + b[i];
}

// Zero-global-scratch GPU-side exact 24-bit CDF builder + compress/decompress symbol lookup
// (0-bit identical to Cdf24::build_from_logits). One CTA per item `m` (256 threads).
__global__ void k_cdf24_step(const float * __restrict__ logits, int32_t M, int32_t V,
                             const int32_t * __restrict__ target_tokens,
                             const uint32_t * __restrict__ slots,
                             RansSymbol * __restrict__ enc_out,
                             DecodeOutPacked * __restrict__ dec_out) {
    const int32_t m = blockIdx.x;
    if (m >= M) return;
    const float * lb = logits + static_cast<size_t>(m) * V;

    __shared__ float s_max;
    __shared__ int32_t s_argmax;
    __shared__ float s_sump;
    __shared__ uint32_t s_arg_freq;
    __shared__ uint32_t s_arg_chunk;
    __shared__ int64_t s_arg_delta;
    __shared__ uint32_t s_win_chunk;
    __shared__ uint32_t s_base_low;
    __shared__ uint32_t s_fallback;

    // 1. Parallel max + lowest-index argmax (strict > / lower index tie-break)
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
        float mv = w_max[0];
        int32_t a = w_arg[0];
        for (int w = 1; w < nw; ++w) {
            if (w_max[w] > mv || (w_max[w] == mv && w_arg[w] < a)) {
                mv = w_max[w];
                a = w_arg[w];
            }
        }
        s_max = mv;
        s_argmax = a;
    }
    __syncthreads();

    // 2. Parallel declared_exp_q32 + exact 256-chunk tree sum (0-bit identical to Cdf24!)
    __shared__ float chunk_sums[CDF_BUCKETS];
    const float max_v = s_max;
    const int32_t v0 = static_cast<int32_t>((uint64_t(threadIdx.x) * uint64_t(V)) / CDF_BUCKETS);
    const int32_t v1 = static_cast<int32_t>((uint64_t(threadIdx.x + 1U) * uint64_t(V)) / CDF_BUCKETS);
    {
        float cs = 0.0f;
        for (int32_t v = v0; v < v1; ++v) {
            cs = cs + declared_exp_q32(lb[v] - max_v);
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

    // 3. Parallel per-chunk uint32 freq sums (zero global writes!)
    __shared__ uint32_t chunk_fsum[CDF_BUCKETS];
    const float sum_p = s_sump;
    const uint32_t avail = CDF_TOTAL - static_cast<uint32_t>(V);
    const float avail_f = static_cast<float>(avail);
    const int32_t argmax = s_argmax;
    {
        uint32_t cfs = 0;
        for (int32_t v = v0; v < v1; ++v) {
            const float p = declared_exp_q32(lb[v] - max_v);
            const float scaled = (p / sum_p) * avail_f;
            uint32_t extra = 0;
            if (scaled > 0.0f) {
                const uint32_t fl = static_cast<uint32_t>(scaled);
                extra = fl > avail ? avail : fl;
            }
            const uint32_t f = 1U + extra;
            if (v == argmax) {
                s_arg_freq = f;
                s_arg_chunk = threadIdx.x;
            }
            cfs += f;
        }
        chunk_fsum[threadIdx.x] = cfs;
    }
    __syncthreads();

    // 4. Remainder fixup + parallel Hillis-Steele prefix sum to locate winning chunk
    if (threadIdx.x == 0) {
        uint64_t sum_freq = 0;
        for (uint32_t c = 0; c < CDF_BUCKETS; ++c) sum_freq += chunk_fsum[c];

        const uint32_t ac = s_arg_chunk;
        s_fallback = 0U;
        if (sum_freq <= CDF_TOTAL) {
            const int64_t delta = static_cast<int64_t>(CDF_TOTAL - sum_freq);
            s_arg_delta = delta;
            chunk_fsum[ac] += static_cast<uint32_t>(delta);
        } else {
            const uint64_t excess = sum_freq - CDF_TOTAL;
            if (s_arg_freq > 1U + excess) {
                s_arg_delta = -static_cast<int64_t>(excess);
                chunk_fsum[ac] -= static_cast<uint32_t>(excess);
            } else {
                s_arg_delta = 0;
                s_fallback = 1U;
            }
        }
    }
    __syncthreads();

    // 5. Parallel prefix sum over 256 chunks + parallel compute/scan of winning chunk (zero serial scans!)
    if (s_fallback == 0U) {
        __shared__ uint32_t chunk_prefix[CDF_BUCKETS];
        chunk_prefix[threadIdx.x] = chunk_fsum[threadIdx.x];
        __syncthreads();
        for (uint32_t off = 1; off < CDF_BUCKETS; off <<= 1) {
            const uint32_t add = (threadIdx.x >= off) ? chunk_prefix[threadIdx.x - off] : 0U;
            __syncthreads();
            chunk_prefix[threadIdx.x] += add;
            __syncthreads();
        }
        const uint32_t c_exc = (threadIdx.x == 0) ? 0U : chunk_prefix[threadIdx.x - 1];
        const uint32_t c_inc = chunk_prefix[threadIdx.x];
        if (target_tokens != nullptr) {
            const int32_t tgt = target_tokens[m];
            if (tgt >= v0 && tgt < v1) {
                s_win_chunk = threadIdx.x;
                s_base_low = c_exc;
            }
        } else {
            const uint32_t slot = slots[m];
            if (slot >= c_exc && slot < c_inc) {
                s_win_chunk = threadIdx.x;
                s_base_low = c_exc;
            }
        }
        __syncthreads();

        const uint32_t wc = s_win_chunk;
        const int32_t cv0 = static_cast<int32_t>((uint64_t(wc) * uint64_t(V)) / CDF_BUCKETS);
        const int32_t cv1 = static_cast<int32_t>((uint64_t(wc + 1U) * uint64_t(V)) / CDF_BUCKETS);
        const int32_t wlen = cv1 - cv0;
        const int64_t adelta = s_arg_delta;

        __shared__ uint32_t s_win_f[1024];
        __shared__ uint32_t s_win_inc[1024];
        for (int32_t idx = threadIdx.x; idx < wlen; idx += blockDim.x) {
            const int32_t v = cv0 + idx;
            const float p = declared_exp_q32(lb[v] - max_v);
            const float scaled = (p / sum_p) * avail_f;
            uint32_t extra = 0;
            if (scaled > 0.0f) {
                const uint32_t fl = static_cast<uint32_t>(scaled);
                extra = fl > avail ? avail : fl;
            }
            uint32_t f = 1U + extra;
            if (v == argmax) {
                f = static_cast<uint32_t>(static_cast<int64_t>(f) + adelta);
            }
            s_win_f[idx] = f;
        }
        __syncthreads();

        uint32_t running_base = s_base_low;
        for (int32_t base = 0; base < wlen; base += 256) {
            const int32_t idx = base + threadIdx.x;
            const uint32_t val = (idx < wlen) ? s_win_f[idx] : 0U;
            s_win_inc[idx] = val;
            __syncthreads();
            for (int32_t off = 1; off < 256; off <<= 1) {
                const uint32_t add = (threadIdx.x >= off) ? s_win_inc[base + threadIdx.x - off] : 0U;
                __syncthreads();
                s_win_inc[idx] += add;
                __syncthreads();
            }
            if (idx < wlen) {
                const uint32_t inc = running_base + s_win_inc[idx];
                const uint32_t exc = inc - val;
                if (target_tokens != nullptr) {
                    if (cv0 + idx == target_tokens[m]) {
                        enc_out[m] = {exc, val};
                    }
                } else {
                    const uint32_t slot = slots[m];
                    if (slot >= exc && slot < inc) {
                        dec_out[m] = {cv0 + idx, exc, val};
                    }
                }
            }
            running_base += s_win_inc[base + 255];
            __syncthreads();
        }
        return;
    }

    // Rare theoretical fallback when sum_freq > CDF_TOTAL and freq[argmax] <= 1 + excess
    if (threadIdx.x == 0) {
        uint64_t sum_freq = 0;
        for (uint32_t c = 0; c < CDF_BUCKETS; ++c) sum_freq += chunk_fsum[c];
        uint64_t excess = sum_freq - CDF_TOTAL;
        uint32_t acc = 0;
        const int32_t tgt = (target_tokens != nullptr) ? target_tokens[m] : -1;
        const uint32_t slot = (slots != nullptr) ? slots[m] : 0U;
        for (int32_t v = 0; v < V; ++v) {
            const float p = declared_exp_q32(lb[v] - max_v);
            const float scaled = (p / sum_p) * avail_f;
            uint32_t extra = 0;
            if (scaled > 0.0f) {
                const uint32_t fl = static_cast<uint32_t>(scaled);
                extra = fl > avail ? avail : fl;
            }
            uint32_t f = 1U + extra;
            if (excess > 0 && f > 1U) {
                const uint64_t take = (excess < (f - 1U)) ? excess : (f - 1U);
                f -= static_cast<uint32_t>(take);
                excess -= take;
            }
            if (target_tokens != nullptr) {
                if (v == tgt) {
                    enc_out[m] = {acc, f};
                    return;
                }
            } else {
                if (slot < acc + f) {
                    dec_out[m] = {v, acc, f};
                    return;
                }
            }
            acc += f;
        }
    }
}

} // namespace

struct CudaEngine::Impl {
    static constexpr int32_t kLmChunk = 128;

    int32_t max_batch = 1;
    int32_t max_M = 512;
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

    // Activation scratch buffers (sized for max_M tokens)
    int32_t * d_pos = nullptr;
    int32_t * d_tokens = nullptr;
    int32_t * d_targets = nullptr;
    uint32_t * d_slots = nullptr;
    RansSymbol * d_rans = nullptr;
    DecodeOutPacked * d_dec_out = nullptr;

    cudaStream_t stream = nullptr;
    int32_t dec_graph_B = 0;
    cudaGraph_t dec_graph = nullptr;
    cudaGraphExec_t dec_graph_exec = nullptr;

    float * d_x = nullptr;
    int8_t * d_qx = nullptr;
    float * d_scale_x = nullptr;
    float * d_qkv = nullptr;
    float * d_attn_out = nullptr;
    float * d_proj_out = nullptr;
    float * d_gateup = nullptr;
    float * d_swiglu = nullptr;
    float * d_logits = nullptr; // sized for min(max_M, kLmChunk) * V (or max_batch * V for forward_step_batch)
    int32_t logits_cap = 0;

    // Pinned host staging buffers for zero-copy-overhead async decode transfers
    int32_t * h_pos = nullptr;
    int32_t * h_tokens = nullptr;
    uint32_t * h_slots = nullptr;
    DecodeOutPacked * h_dec_out = nullptr;

    ~Impl() {
        if (h_pos) cudaFreeHost(h_pos);
        if (h_tokens) cudaFreeHost(h_tokens);
        if (h_slots) cudaFreeHost(h_slots);
        if (h_dec_out) cudaFreeHost(h_dec_out);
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
        if (dec_graph_exec) cudaGraphExecDestroy(dec_graph_exec);
        if (dec_graph) cudaGraphDestroy(dec_graph);
        if (stream) cudaStreamDestroy(stream);
        if (d_pos) cudaFree(d_pos);
        if (d_tokens) cudaFree(d_tokens);
        if (d_targets) cudaFree(d_targets);
        if (d_slots) cudaFree(d_slots);
        if (d_rans) cudaFree(d_rans);
        if (d_dec_out) cudaFree(d_dec_out);
        if (d_x) cudaFree(d_x);
        if (d_qx) cudaFree(d_qx);
        if (d_scale_x) cudaFree(d_scale_x);
        if (d_qkv) cudaFree(d_qkv);
        if (d_attn_out) cudaFree(d_attn_out);
        if (d_proj_out) cudaFree(d_proj_out);
        if (d_gateup) cudaFree(d_gateup);
        if (d_swiglu) cudaFree(d_swiglu);
        if (d_logits) cudaFree(d_logits);
    }

    // Enqueues layers 0..n_layers-1 + final RMSNorm on `st` -> leaves normalized quantized hidden state
    // in (d_qx, d_scale_x) for M = B * T tokens. Caller copies d_tokens beforehand.
    void enqueue_backbone_body(const ModelConfig & c, int32_t B, int32_t T,
                               int32_t start_pos, const int32_t * d_pos_ptr,
                               size_t attn_smem, cudaStream_t st, LayerTrace * trace_b0) {
        const int32_t M = B * T;
        const int32_t D = c.d_model;
        const int32_t HD = c.head_dim;
        const int32_t q_dim = c.n_heads * HD;
        const int32_t kv_dim = c.n_kv_heads * HD;
        const int32_t qkv_dim = q_dim + 2 * kv_dim;
        const int32_t FF = c.d_ff;
        const bool swiglu_smem = (FF <= 4096);
        const size_t rms_smem = (static_cast<size_t>(D) + 2U) * sizeof(float);
        const size_t swiglu_smem_bytes = swiglu_smem ? (static_cast<size_t>(FF) * sizeof(float)) : 0U;

        k_embed_lookup<<<dim3((D + 255) / 256, M), 256, 0, st>>>(d_tokens, token_embd.data, token_embd.scale, d_x, M, D);

        if (trace_b0) trace_b0->layer_sha256.resize(c.n_layers);
        std::vector<float> h_x_dbg;
        if (trace_b0) h_x_dbg.resize(D);

        for (int32_t l = 0; l < c.n_layers; ++l) {
            const DevLayer & dl = layers[l];

            const float * prev_res = (l > 0 && !trace_b0) ? d_proj_out : nullptr;
            k_add_rmsnorm_quant<<<M, 256, rms_smem, st>>>(
                d_x, prev_res, dl.attn_norm, d_qx, d_scale_x, M, D, c.rms_eps);

            launch_matmul_w8a8(dl.wqkv, d_qx, d_scale_x, d_qkv, M, st);

            k_qkv_norm_rope_store<<<dim3(c.n_heads + c.n_kv_heads, M), 64, 0, st>>>(
                d_qkv, dl.q_norm, dl.k_norm, d_cos_q14, d_sin_q14,
                d_kv_kq, d_kv_ks, d_kv_vq, d_kv_vs,
                B, T, start_pos, d_pos_ptr, c.n_layers, max_ctx, c.n_heads, c.n_kv_heads, HD, l,
                c.rms_eps, c.has_qk_norm, c.rope_neox);

            k_causal_attention_exact<<<dim3(c.n_heads, M), 128, attn_smem, st>>>(
                d_qkv, qkv_dim, d_kv_kq, d_kv_ks, d_kv_vq, d_kv_vs, d_attn_out,
                B, T, start_pos, d_pos_ptr, c.n_layers, max_ctx, c.n_heads, c.n_kv_heads, HD, l, inv_sqrt_hd);

            k_quantize_rows<<<M, 256, 0, st>>>(d_attn_out, d_qx, d_scale_x, M, q_dim);
            launch_matmul_w8a8(dl.wo, d_qx, d_scale_x, d_proj_out, M, st);

            k_add_rmsnorm_quant<<<M, 256, rms_smem, st>>>(
                d_x, d_proj_out, dl.ffn_norm, d_qx, d_scale_x, M, D, c.rms_eps);

            launch_matmul_w8a8(dl.wgateup, d_qx, d_scale_x, d_gateup, M, st);
            k_swiglu_quant<<<M, 256, swiglu_smem_bytes, st>>>(
                d_gateup, d_swiglu, d_qx, d_scale_x, M, FF, swiglu_smem);
            launch_matmul_w8a8(dl.wdown, d_qx, d_scale_x, d_proj_out, M, st);

            if (trace_b0) {
                k_add_inplace<<<(M * D + 255) / 256, 256, 0, st>>>(d_x, d_proj_out, M * D);
                CUDA_CHECK(cudaMemcpy(h_x_dbg.data(), d_x, static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToHost));
                trace_b0->layer_sha256[l] = Sha256::hash_bytes(h_x_dbg.data(), static_cast<size_t>(D) * sizeof(float));
            }
        }

        // Final RMSNorm -> quantized hidden state in (d_qx, d_scale_x)
        k_add_rmsnorm_quant<<<M, 256, rms_smem, st>>>(
            d_x, trace_b0 ? nullptr : d_proj_out, output_norm, d_qx, d_scale_x, M, D, c.rms_eps);
    }

    void run_backbone_body(const ModelConfig & c, const int32_t * h_tokens,
                           int32_t B, int32_t T, int32_t start_pos, LayerTrace * trace_b0) {
        const int32_t M = B * T;
        if (B <= 0 || B > max_batch) throw std::runtime_error("Batch size out of range");
        if (T <= 0 || M > max_M) throw std::runtime_error("Chunk M = B*T exceeds max_M");
        if (start_pos < 0 || start_pos + T > max_ctx) throw std::runtime_error("Pos out of range");

        CUDA_CHECK(cudaMemcpy(d_tokens, h_tokens, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice));
        const size_t attn_smem = 2U * static_cast<size_t>(start_pos + T) * sizeof(float);
        enqueue_backbone_body(c, B, T, start_pos, nullptr, attn_smem, nullptr, trace_b0);
    }
};

CudaEngine::CudaEngine(const DetModelWeights & weights, int32_t max_batch, int32_t max_ctx)
    : cfg_(weights.cfg), impl_(std::make_unique<Impl>()) {
    const ModelConfig & c = cfg_;
    impl_->max_batch = max_batch;
    impl_->max_M = std::max(max_batch, 512);
    impl_->max_ctx = max_ctx;
    impl_->inv_sqrt_hd = rsqrt_exact(static_cast<float>(c.head_dim));
    impl_->logits_cap = std::max(max_batch, Impl::kLmChunk);
    CUDA_CHECK(cudaMallocHost(&impl_->h_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&impl_->h_tokens, size_t(max_batch) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&impl_->h_slots, size_t(max_batch) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMallocHost(&impl_->h_dec_out, size_t(max_batch) * sizeof(DecodeOutPacked)));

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

    const int32_t max_M = impl_->max_M;
    const int32_t max_in = std::max(c.d_model, std::max(c.d_ff, c.n_heads * c.head_dim));
    const int32_t qkv_dim = (c.n_heads + 2 * c.n_kv_heads) * c.head_dim;
    CUDA_CHECK(cudaStreamCreate(&impl_->stream));
    CUDA_CHECK(cudaMalloc(&impl_->d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_tokens, size_t(max_M) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_targets, size_t(max_M) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_slots, size_t(max_batch) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_rans, size_t(max_M) * sizeof(RansSymbol)));
    CUDA_CHECK(cudaMalloc(&impl_->d_dec_out, size_t(max_batch) * sizeof(DecodeOutPacked)));

    CUDA_CHECK(cudaMalloc(&impl_->d_x, size_t(max_M) * c.d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_qx, size_t(max_M) * max_in));
    CUDA_CHECK(cudaMalloc(&impl_->d_scale_x, size_t(max_M) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_qkv, size_t(max_M) * qkv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_attn_out, size_t(max_M) * c.n_heads * c.head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_proj_out, size_t(max_M) * c.d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_gateup, size_t(max_M) * 2 * c.d_ff * sizeof(float)));
    if (c.d_ff > 4096) {
        CUDA_CHECK(cudaMalloc(&impl_->d_swiglu, size_t(max_M) * c.d_ff * sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc(&impl_->d_logits, size_t(impl_->logits_cap) * c.vocab_size * sizeof(float)));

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
    impl_->run_backbone_body(cfg_, tokens, batch_size, 1, pos, trace_b0);
    const DevW8Matrix & out_w = cfg_.tied_embeddings ? impl_->token_embd : impl_->lm_head;
    launch_matmul_w8a8(out_w, impl_->d_qx, impl_->d_scale_x, impl_->d_logits, batch_size);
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
    compress_chunk_batch(input_tokens, target_tokens, batch_size, pos, 1, syms_out);
}

void CudaEngine::compress_chunk_batch(const int32_t * input_tokens, const int32_t * target_tokens,
                                      int32_t batch_size, int32_t start_pos, int32_t n_tokens,
                                      RansSymbol * syms_out) {
    const int32_t M = batch_size * n_tokens;
    // If M > max_M, split along time automatically
    if (M > impl_->max_M) {
        const int32_t max_t = std::max(1, impl_->max_M / batch_size);
        std::vector<int32_t> sub_in, sub_tgt;
        std::vector<RansSymbol> sub_out;
        for (int32_t t0 = 0; t0 < n_tokens; t0 += max_t) {
            const int32_t tc = std::min(max_t, n_tokens - t0);
            sub_in.resize(static_cast<size_t>(batch_size) * tc);
            sub_tgt.resize(static_cast<size_t>(batch_size) * tc);
            sub_out.resize(static_cast<size_t>(batch_size) * tc);
            for (int32_t b = 0; b < batch_size; ++b) {
                std::memcpy(&sub_in[size_t(b) * tc], &input_tokens[size_t(b) * n_tokens + t0], size_t(tc) * sizeof(int32_t));
                std::memcpy(&sub_tgt[size_t(b) * tc], &target_tokens[size_t(b) * n_tokens + t0], size_t(tc) * sizeof(int32_t));
            }
            compress_chunk_batch(sub_in.data(), sub_tgt.data(), batch_size, start_pos + t0, tc, sub_out.data());
            for (int32_t b = 0; b < batch_size; ++b) {
                std::memcpy(&syms_out[size_t(b) * n_tokens + t0], &sub_out[size_t(b) * tc], size_t(tc) * sizeof(RansSymbol));
            }
        }
        return;
    }

    impl_->run_backbone_body(cfg_, input_tokens, batch_size, n_tokens, start_pos, nullptr);
    CUDA_CHECK(cudaMemcpy(impl_->d_targets, target_tokens, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice));

    const DevW8Matrix & out_w = cfg_.tied_embeddings ? impl_->token_embd : impl_->lm_head;
    const int32_t D = cfg_.d_model;
    const int32_t V = cfg_.vocab_size;
    for (int32_t m0 = 0; m0 < M; m0 += impl_->logits_cap) {
        const int32_t cm = std::min(impl_->logits_cap, M - m0);
        launch_matmul_w8a8(out_w, impl_->d_qx + static_cast<size_t>(m0) * D, impl_->d_scale_x + m0, impl_->d_logits, cm);
        k_cdf24_step<<<cm, 256>>>(impl_->d_logits, cm, V,
                                  impl_->d_targets + m0, nullptr,
                                  impl_->d_rans + m0, nullptr);
    }
    CUDA_CHECK(cudaMemcpy(syms_out, impl_->d_rans, static_cast<size_t>(M) * sizeof(RansSymbol), cudaMemcpyDeviceToHost));
}

void CudaEngine::decompress_step_batch(const int32_t * input_tokens, const uint32_t * slots,
                                       int32_t batch_size, int32_t pos,
                                       int32_t * syms_out, RansSymbol * rans_out) {
    if (batch_size <= 0 || batch_size > impl_->max_batch) throw std::runtime_error("Batch size out of range");
    if (pos < 0 || pos >= impl_->max_ctx) throw std::runtime_error("Pos out of range");

    cudaStream_t st = impl_->stream;
    *impl_->h_pos = pos;
    std::memcpy(impl_->h_tokens, input_tokens, static_cast<size_t>(batch_size) * sizeof(int32_t));
    std::memcpy(impl_->h_slots, slots, static_cast<size_t>(batch_size) * sizeof(uint32_t));
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_pos, impl_->h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_tokens, impl_->h_tokens, static_cast<size_t>(batch_size) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_slots, impl_->h_slots, static_cast<size_t>(batch_size) * sizeof(uint32_t), cudaMemcpyHostToDevice, st));

    const size_t fixed_attn_smem = 2U * static_cast<size_t>(impl_->max_ctx) * sizeof(float);
    if (fixed_attn_smem <= 48U * 1024U) {
        if (impl_->dec_graph_B != batch_size) {
            if (impl_->dec_graph_exec) { cudaGraphExecDestroy(impl_->dec_graph_exec); impl_->dec_graph_exec = nullptr; }
            if (impl_->dec_graph) { cudaGraphDestroy(impl_->dec_graph); impl_->dec_graph = nullptr; }
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            impl_->enqueue_backbone_body(cfg_, batch_size, 1, 0, impl_->d_pos, fixed_attn_smem, st, nullptr);
            const DevW8Matrix & out_w = cfg_.tied_embeddings ? impl_->token_embd : impl_->lm_head;
            launch_matmul_w8a8(out_w, impl_->d_qx, impl_->d_scale_x, impl_->d_logits, batch_size, st);
            k_cdf24_step<<<batch_size, 256, 0, st>>>(impl_->d_logits, batch_size, cfg_.vocab_size,
                                                     nullptr, impl_->d_slots,
                                                     nullptr, impl_->d_dec_out);
            CUDA_CHECK(cudaStreamEndCapture(st, &impl_->dec_graph));
            CUDA_CHECK(DET_GRAPH_INSTANTIATE(&impl_->dec_graph_exec, impl_->dec_graph));
            impl_->dec_graph_B = batch_size;
        }
        CUDA_CHECK(cudaGraphLaunch(impl_->dec_graph_exec, st));
    } else {
        const size_t attn_smem = 2U * static_cast<size_t>(pos + 1) * sizeof(float);
        impl_->enqueue_backbone_body(cfg_, batch_size, 1, pos, nullptr, attn_smem, st, nullptr);
        const DevW8Matrix & out_w = cfg_.tied_embeddings ? impl_->token_embd : impl_->lm_head;
        launch_matmul_w8a8(out_w, impl_->d_qx, impl_->d_scale_x, impl_->d_logits, batch_size, st);
        k_cdf24_step<<<batch_size, 256, 0, st>>>(impl_->d_logits, batch_size, cfg_.vocab_size,
                                                 nullptr, impl_->d_slots,
                                                 nullptr, impl_->d_dec_out);
    }

    CUDA_CHECK(cudaMemcpyAsync(impl_->h_dec_out, impl_->d_dec_out,
                               static_cast<size_t>(batch_size) * sizeof(DecodeOutPacked), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    for (int32_t i = 0; i < batch_size; ++i) {
        syms_out[i] = impl_->h_dec_out[i].sym;
        rans_out[i] = {impl_->h_dec_out[i].low, impl_->h_dec_out[i].freq};
    }
}

void CudaEngine::spec_verify_prefill(const int32_t * inp, const int32_t * draft, int32_t k, int32_t start_pos,
                                     RansSymbol * draft_rans_out) {
    const int32_t T = k + 1;
    if (k <= 0 || T > impl_->logits_cap) throw std::runtime_error("spec_verify_prefill: invalid k");
    if (start_pos < 0 || start_pos + T > impl_->max_ctx) throw std::runtime_error("spec_verify_prefill: pos out of range");

    impl_->run_backbone_body(cfg_, inp, 1, T, start_pos, nullptr);
    const DevW8Matrix & out_w = cfg_.tied_embeddings ? impl_->token_embd : impl_->lm_head;
    launch_matmul_w8a8(out_w, impl_->d_qx, impl_->d_scale_x, impl_->d_logits, T);
    CUDA_CHECK(cudaMemcpy(impl_->d_targets, draft, static_cast<size_t>(k) * sizeof(int32_t), cudaMemcpyHostToDevice));
    k_cdf24_step<<<k, 256>>>(impl_->d_logits, k, cfg_.vocab_size,
                             impl_->d_targets, nullptr,
                             impl_->d_rans, nullptr);
    CUDA_CHECK(cudaMemcpy(draft_rans_out, impl_->d_rans, static_cast<size_t>(k) * sizeof(RansSymbol), cudaMemcpyDeviceToHost));
}

void CudaEngine::spec_resolve_slot(int32_t j, uint32_t slot, int32_t * sym_out, RansSymbol * rans_out) {
    if (j < 0 || j >= impl_->logits_cap) throw std::runtime_error("spec_resolve_slot: j out of range");
    cudaStream_t st = impl_->stream;
    impl_->h_slots[0] = slot;
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_slots, impl_->h_slots, sizeof(uint32_t), cudaMemcpyHostToDevice, st));
    k_cdf24_step<<<1, 256, 0, st>>>(impl_->d_logits + static_cast<size_t>(j) * cfg_.vocab_size, 1, cfg_.vocab_size,
                                    nullptr, impl_->d_slots,
                                    nullptr, impl_->d_dec_out);
    CUDA_CHECK(cudaMemcpyAsync(impl_->h_dec_out, impl_->d_dec_out, sizeof(DecodeOutPacked), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    *sym_out = impl_->h_dec_out[0].sym;
    *rans_out = {impl_->h_dec_out[0].low, impl_->h_dec_out[0].freq};
}

} // namespace det
