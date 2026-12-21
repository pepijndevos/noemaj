#pragma once
// Deterministic AMD RX 7600 XT (gfx1102) HIP backend for Hybrid Option A+ W8A8 engine.
// Guaranteed 0-bit diff vs CPU Scalar, CPU AVX-512 VNNI, and NVIDIA RTX 5000 CUDA.

#include "det_cdf_rans.hpp"
#include "det_gguf.hpp"
#include "det_model.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace det {

class HipEngine {
public:
    HipEngine(const DetModelWeights & weights, int32_t max_batch, int32_t max_ctx = 2048);
    ~HipEngine();

    HipEngine(const HipEngine &) = delete;
    HipEngine & operator=(const HipEngine &) = delete;

    void reset_kv();

    void forward_step_batch(const int32_t * tokens, int32_t batch_size, int32_t pos,
                            std::vector<float> & logits_out,
                            LayerTrace * trace_b0 = nullptr);

    void compress_step_batch(const int32_t * input_tokens, const int32_t * target_tokens,
                             int32_t batch_size, int32_t pos,
                             RansSymbol * syms_out);

    void compress_chunk_batch(const int32_t * input_tokens, const int32_t * target_tokens,
                              int32_t batch_size, int32_t start_pos, int32_t n_tokens,
                              RansSymbol * syms_out);

    void decompress_step_batch(const int32_t * input_tokens, const uint32_t * slots,
                               int32_t batch_size, int32_t pos,
                               int32_t * syms_out, RansSymbol * rans_out);

    void spec_verify_prefill(const int32_t * inp, const int32_t * draft, int32_t k, int32_t start_pos,
                             RansSymbol * draft_rans_out);

    void spec_resolve_slot(int32_t j, uint32_t slot, int32_t * sym_out, RansSymbol * rans_out);

    const ModelConfig & cfg() const { return cfg_; }

private:
    struct Impl;
    ModelConfig cfg_;
    std::unique_ptr<Impl> impl_;
};

} // namespace det
