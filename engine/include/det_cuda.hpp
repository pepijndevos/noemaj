#pragma once
// Deterministic RTX 5000 (sm_75+) CUDA backend for Hybrid Option A+ W8A8 engine.
// Guaranteed 0-bit diff vs CPU ScalarOracle & AVX-512 VNNI across all layers, logits, and 24-bit CDFs.

#include "det_cdf_rans.hpp"
#include "det_gguf.hpp"
#include "det_model.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace det {

class CudaEngine {
public:
    CudaEngine(const DetModelWeights & weights, int32_t max_batch, int32_t max_ctx = 2048);
    ~CudaEngine();

    CudaEngine(const CudaEngine &) = delete;
    CudaEngine & operator=(const CudaEngine &) = delete;

    void reset_kv();

    // Advance `batch_size` independent streams by 1 token each at KV position `pos`.
    // tokens: [batch_size], logits_out: [batch_size * vocab_size] (host).
    // If trace_b0 != nullptr, populates per-layer + logits + CDF SHA-256 for batch element 0.
    void forward_step_batch(const int32_t * tokens, int32_t batch_size, int32_t pos,
                            std::vector<float> & logits_out,
                            LayerTrace * trace_b0 = nullptr);

    // Fast GPU-side compression step: advance `batch_size` streams at `pos`, build exact 24-bit CDF
    // on GPU, and return ONLY `(low, freq)` (8 bytes/stream) for `target_tokens[0..batch_size-1]`.
    void compress_step_batch(const int32_t * input_tokens, const int32_t * target_tokens,
                             int32_t batch_size, int32_t pos,
                             RansSymbol * syms_out);

    // Batched prefill compression: advance `batch_size` streams by `n_tokens` steps from `start_pos`.
    // Layouts: [batch_size, n_tokens] row-major (index = b * n_tokens + t).
    void compress_chunk_batch(const int32_t * input_tokens, const int32_t * target_tokens,
                              int32_t batch_size, int32_t start_pos, int32_t n_tokens,
                              RansSymbol * syms_out);

    // Fast GPU-side decompression step: advance `batch_size` streams at `pos`, build exact 24-bit CDF
    // on GPU, look up `slots[0..batch_size-1]`, and return `(decoded_sym, low, freq)` per stream.
    void decompress_step_batch(const int32_t * input_tokens, const uint32_t * slots,
                               int32_t batch_size, int32_t pos,
                               int32_t * syms_out, RansSymbol * rans_out);

    const ModelConfig & cfg() const { return cfg_; }

private:
    struct Impl;
    ModelConfig cfg_;
    std::unique_ptr<Impl> impl_;
};

} // namespace det
