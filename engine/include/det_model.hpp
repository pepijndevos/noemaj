#pragma once
// Canonical scalar Hybrid Option A+ deterministic inference oracle.
// Guarantees 0-bit diff between prefill(T), decode(1), and arbitrary chunking.

#include "det_cdf_rans.hpp"
#include "det_gguf.hpp"
#include "det_math.hpp"
#include "det_sha256.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace det {

struct KvCacheQ8 {
    int32_t max_batch = 1;
    int32_t n_layers = 0;
    int32_t max_ctx = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;

    // Layout: [batch, layer, pos, kv_head, head_dim]
    std::vector<int8_t> k_q;
    std::vector<float>  k_s; // [batch, layer, pos, kv_head]
    std::vector<int8_t> v_q;
    std::vector<float>  v_s; // [batch, layer, pos, kv_head]

    void init(const ModelConfig & c, int32_t max_context, int32_t max_b = 1) {
        max_batch = max_b;
        n_layers = c.n_layers;
        max_ctx = max_context;
        n_kv_heads = c.n_kv_heads;
        head_dim = c.head_dim;
        const size_t total_heads = size_t(max_batch) * n_layers * max_ctx * n_kv_heads;
        k_q.assign(total_heads * head_dim, 0);
        k_s.assign(total_heads, 0.0f);
        v_q.assign(total_heads * head_dim, 0);
        v_s.assign(total_heads, 0.0f);
    }

    size_t head_idx(int32_t layer, int32_t pos, int32_t kh, int32_t batch_idx = 0) const {
        return ((size_t(batch_idx) * n_layers + layer) * max_ctx + pos) * n_kv_heads + kh;
    }
};

struct LayerTrace {
    std::vector<std::string> layer_sha256; // [n_layers] hash of hidden state after each layer
    std::string logits_sha256;
    std::string cdf_sha256;
};

class ScalarOracle {
public:
    explicit ScalarOracle(const DetModelWeights & weights, int32_t max_ctx = 2048,
                          bool use_vnni = true, int32_t max_batch = 1);

    void reset_kv();

    // Forward a chunk of tokens starting at kv_pos = start_pos (stream 0).
    // Returns logits for every position in the chunk: [n_tokens, vocab_size].
    // Optionally populates per-token LayerTrace when trace_out != nullptr.
    void forward_chunk(const int32_t * tokens, int32_t n_tokens, int32_t start_pos,
                       std::vector<float> & logits_out,
                       std::vector<LayerTrace> * trace_out = nullptr);

    // Advance `batch_size` independent streams by 1 token at `pos` (amortizes DDR5 weight reads!).
    // tokens: [batch_size], logits_out: [batch_size * vocab_size].
    void forward_step_batch(const int32_t * tokens, int32_t batch_size, int32_t pos,
                            std::vector<float> & logits_out);

    const ModelConfig & cfg() const { return w_.cfg; }
    bool vnni_enabled() const { return use_vnni_; }

private:
    void forward_one_token(int32_t token_id, int32_t pos, float * logits_dst, LayerTrace * trace);
    void forward_batched_core(const int32_t * tokens, int32_t B, int32_t T, int32_t start_pos,
                              float * logits_dst, LayerTrace * trace_dst);

    const DetModelWeights & w_;
    bool use_vnni_ = true;
    int32_t max_batch_ = 1;
    RopeTableQ14 rope_;
    KvCacheQ8 kv_;
    float inv_sqrt_head_dim_ = 0.0f;

    // Reusable scratch buffers (zero heap churn per token)
    std::vector<float> x_;
    std::vector<float> xnorm_;
    std::vector<int8_t> qx_;
    std::vector<uint8_t> qx_u8_;
    std::vector<float> sx_;
    std::vector<float> q_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> attn_out_;
    std::vector<float> proj_out_;
    std::vector<float> gate_;
    std::vector<float> up_;
    std::vector<float> swiglu_;
    std::vector<float> scores_;
    std::vector<float> weights_;
    std::vector<int8_t> q_head_i8_;
};

} // namespace det
