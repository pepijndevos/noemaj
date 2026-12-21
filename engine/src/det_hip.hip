// Deterministic AMD ROCm HIP backend (gfx1102 Wave32).
// Reuses det_cuda.cu kernels verbatim with HIP runtime + exact non-saturating sdot4.

#define DET_HIP_SHIM 1
#include "det_hip.hpp"
#include "det_math.hpp"
#include "det_sha256.hpp"

#include <hip/hip_runtime.h>

// Map CUDA runtime symbols to HIP runtime symbols
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaMalloc hipMalloc
#define cudaFree(p) (void)hipFree(p)
#define cudaMallocHost hipHostMalloc
#define cudaFreeHost(p) (void)hipHostFree(p)
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemset hipMemset
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaStream_t hipStream_t
#define cudaStreamCreate hipStreamCreate
#define cudaStreamDestroy(s) (void)hipStreamDestroy(s)
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaGraphDestroy(g) (void)hipGraphDestroy(g)
#define cudaGraphExecDestroy(e) (void)hipGraphExecDestroy(e)
#define cudaGraphLaunch hipGraphLaunch
#define DET_GRAPH_INSTANTIATE(exec, g) hipGraphInstantiate((exec), (g), nullptr, nullptr, 0)

// Exact non-saturating signed int8x4 -> int32 dot product on RDNA3 (gfx1102: v_dot4_i32_iu8)
__device__ inline int32_t det_hip_sdot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}
#define DET_DP4A(a, b, c) det_hip_sdot4((a), (b), (c))
#define DET_SHFL_DOWN(v, off) __shfl_down((v), (off), 32)
#define DET_SHFL(v, src) __shfl((v), (src), 32)

#define CudaEngine HipEngine
#include "det_cuda.cu"
#undef CudaEngine
