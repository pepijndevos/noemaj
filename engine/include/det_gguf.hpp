#pragma once
// Minimal dependency-free GGUF v3 loader -> canonical per-channel symmetric W8A8 weights.
// Supports Llama (SmolLM2, TinyLlama) and Qwen3 (with QK-Norm) architectures.

#include "det_math.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace det {

struct W8Matrix {
    int32_t rows = 0; // out_features
    int32_t cols = 0; // in_features
    std::vector<int8_t> data;     // [rows, cols], strictly in [-127, 127]
    std::vector<float> scale;     // [rows], per-output-channel scale
    std::vector<int32_t> row_sum; // [rows], sum_k data[r, k] (for x86 VNNI +128 bias)
    // Optional W4A8 per-group (G=64) symmetric [-7, +7] packed representation (2 weights/byte, bias +8)
    bool is_w4 = false;
    std::vector<uint8_t> w4_data; // [rows, cols / 2]
    std::vector<float> w4_scale;  // [rows, cols / 64]
};

struct ModelConfig {
    std::string arch;
    int32_t n_layers = 0;
    int32_t d_model = 0;
    int32_t d_ff = 0;
    int32_t n_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t vocab_size = 0;
    int32_t bos_id = 0;
    int32_t eos_id = 0;
    double rope_base = 10000.0;
    float rms_eps = 1e-5f;
    bool rope_neox = false;
    bool has_qk_norm = false;
    bool tied_embeddings = true;
};

struct LayerWeights {
    std::vector<float> attn_norm; // [d_model]
    std::vector<float> ffn_norm;  // [d_model]
    std::vector<float> q_norm;    // [head_dim] (Qwen3 only)
    std::vector<float> k_norm;    // [head_dim] (Qwen3 only)

    W8Matrix wq;   // [n_heads * head_dim, d_model]
    W8Matrix wk;   // [n_kv_heads * head_dim, d_model]
    W8Matrix wv;   // [n_kv_heads * head_dim, d_model]
    W8Matrix wo;   // [d_model, n_heads * head_dim]
    W8Matrix wgate;// [d_ff, d_model]
    W8Matrix wup;  // [d_ff, d_model]
    W8Matrix wdown;// [d_model, d_ff]
};

struct DetModelWeights {
    ModelConfig cfg;
    W8Matrix token_embd; // [vocab_size, d_model]
    W8Matrix lm_head;    // [vocab_size, d_model] (empty if tied_embeddings)
    std::vector<float> output_norm; // [d_model]
    std::vector<LayerWeights> layers;
    std::vector<std::string> vocab_tokens; // raw GGUF tokenizer.ggml.tokens
    std::vector<std::string> bpe_merges;   // raw GGUF tokenizer.ggml.merges

    const W8Matrix & output_proj() const {
        return cfg.tied_embeddings ? token_embd : lm_head;
    }
};

namespace gguf_detail {

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0; // 0=F32, 1=F16, 8=Q8_0
    uint64_t offset = 0;
};

struct Reader {
    std::ifstream ifs;

    explicit Reader(const std::string & path) : ifs(path, std::ios::binary) {
        if (!ifs) throw std::runtime_error("Cannot open GGUF: " + path);
    }

    template <typename T>
    T read() {
        T v{};
        ifs.read(reinterpret_cast<char *>(&v), sizeof(T));
        if (!ifs) throw std::runtime_error("Unexpected EOF in GGUF");
        return v;
    }

    std::string read_str() {
        const uint64_t len = read<uint64_t>();
        std::string s(len, '\0');
        if (len > 0) {
            ifs.read(s.data(), static_cast<std::streamsize>(len));
            if (!ifs) throw std::runtime_error("Unexpected EOF reading GGUF string");
        }
        return s;
    }

    void skip_val(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: ifs.seekg(1, std::ios::cur); break;
            case 2: case 3: ifs.seekg(2, std::ios::cur); break;
            case 4: case 5: case 6: ifs.seekg(4, std::ios::cur); break;
            case 10: case 11: case 12: ifs.seekg(8, std::ios::cur); break;
            case 8: { const uint64_t len = read<uint64_t>(); ifs.seekg(static_cast<std::streamoff>(len), std::ios::cur); break; }
            case 9: {
                const uint32_t et = read<uint32_t>();
                const uint64_t n = read<uint64_t>();
                if (et == 8 || et == 9) {
                    for (uint64_t i = 0; i < n; ++i) skip_val(et);
                } else {
                    static constexpr size_t sz_tbl[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                    ifs.seekg(static_cast<std::streamoff>(n * sz_tbl[et]), std::ios::cur);
                }
                break;
            }
            default: throw std::runtime_error("Unknown GGUF value type: " + std::to_string(vtype));
        }
    }
};

inline void dequant_row_to_f32(std::ifstream & ifs, uint64_t byte_off, uint32_t ggml_type,
                               int32_t cols, std::vector<float> & out) {
    out.resize(cols);
    ifs.seekg(static_cast<std::streamoff>(byte_off), std::ios::beg);
    if (ggml_type == 0U) { // F32
        ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(cols * 4));
    } else if (ggml_type == 1U) { // F16
        std::vector<uint16_t> raw(cols);
        ifs.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(cols * 2));
        for (int32_t i = 0; i < cols; ++i) out[i] = fp16_to_fp32(raw[i]);
    } else if (ggml_type == 8U) { // Q8_0 (32 elems per block: 2B fp16 + 32B int8 = 34B)
        if (cols % 32 != 0) throw std::runtime_error("Q8_0 cols not multiple of 32");
        const int32_t nb = cols / 32;
        std::vector<uint8_t> buf(static_cast<size_t>(nb) * 34U);
        ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        for (int32_t b = 0; b < nb; ++b) {
            const uint8_t * blk = buf.data() + static_cast<size_t>(b) * 34U;
            uint16_t d16;
            std::memcpy(&d16, blk, 2);
            const float d = fp16_to_fp32(d16);
            const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
            for (int32_t j = 0; j < 32; ++j) {
                out[b * 32 + j] = d * static_cast<float>(qs[j]);
            }
        }
    } else {
        throw std::runtime_error("Unsupported GGUF tensor type (expected F32/F16/Q8_0): " + std::to_string(ggml_type));
    }
}

inline uint64_t row_byte_stride(uint32_t ggml_type, int32_t cols) {
    if (ggml_type == 0U) return static_cast<uint64_t>(cols) * 4ULL;
    if (ggml_type == 1U) return static_cast<uint64_t>(cols) * 2ULL;
    if (ggml_type == 8U) return static_cast<uint64_t>(cols / 32) * 34ULL;
    throw std::runtime_error("Unsupported ggml_type: " + std::to_string(ggml_type));
}

inline W8Matrix load_w8_matrix(std::ifstream & ifs, uint64_t data_base, const TensorInfo & ti) {
    if (ti.dims.size() != 2) throw std::runtime_error("Expected 2D tensor: " + ti.name);
    W8Matrix m;
    m.cols = static_cast<int32_t>(ti.dims[0]);
    m.rows = static_cast<int32_t>(ti.dims[1]);
    m.data.resize(static_cast<size_t>(m.rows) * m.cols);
    m.scale.resize(m.rows);
    m.row_sum.resize(m.rows);

    const uint64_t stride = row_byte_stride(ti.type, m.cols);
    std::vector<float> tmp;
    for (int32_t r = 0; r < m.rows; ++r) {
        dequant_row_to_f32(ifs, data_base + ti.offset + static_cast<uint64_t>(r) * stride,
                           ti.type, m.cols, tmp);
        int8_t * dst = m.data.data() + static_cast<size_t>(r) * m.cols;
        m.scale[r] = quantize_row_i8(tmp.data(), dst, m.cols);
        int32_t s = 0;
        for (int32_t c = 0; c < m.cols; ++c) s += static_cast<int32_t>(dst[c]);
        m.row_sum[r] = s;
    }
    return m;
}

inline std::vector<float> load_f32_vec(std::ifstream & ifs, uint64_t data_base, const TensorInfo & ti) {
    if (ti.dims.size() != 1) throw std::runtime_error("Expected 1D tensor: " + ti.name);
    std::vector<float> out;
    dequant_row_to_f32(ifs, data_base + ti.offset, ti.type, static_cast<int32_t>(ti.dims[0]), out);
    return out;
}

} // namespace gguf_detail

inline DetModelWeights load_gguf_w8a8(const std::string & path) {
    using namespace gguf_detail;
    Reader r(path);

    char magic[4];
    r.ifs.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Not a GGUF file");
    const uint32_t version = r.read<uint32_t>();
    if (version < 2 || version > 3) throw std::runtime_error("Unsupported GGUF version");
    const uint64_t n_tensors = r.read<uint64_t>();
    const uint64_t n_kv = r.read<uint64_t>();

    std::unordered_map<std::string, uint64_t> kv_u64;
    std::unordered_map<std::string, double> kv_f64;
    std::unordered_map<std::string, std::string> kv_str;
    std::vector<std::string> vocab_tokens;
    std::vector<std::string> bpe_merges;

    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = r.read_str();
        const uint32_t vt = r.read<uint32_t>();
        if (vt == 4) kv_u64[key] = r.read<uint32_t>();
        else if (vt == 5) kv_u64[key] = static_cast<uint64_t>(r.read<int32_t>());
        else if (vt == 10) kv_u64[key] = r.read<uint64_t>();
        else if (vt == 6) kv_f64[key] = static_cast<double>(r.read<float>());
        else if (vt == 12) kv_f64[key] = r.read<double>();
        else if (vt == 8) kv_str[key] = r.read_str();
        else if (vt == 9 && (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges")) {
            const uint32_t et = r.read<uint32_t>();
            const uint64_t n = r.read<uint64_t>();
            if (et != 8) throw std::runtime_error("Expected string array for " + key);
            auto & dst = (key == "tokenizer.ggml.tokens") ? vocab_tokens : bpe_merges;
            dst.reserve(static_cast<size_t>(n));
            for (uint64_t k = 0; k < n; ++k) dst.push_back(r.read_str());
        } else {
            r.skip_val(vt);
        }
    }

    std::unordered_map<std::string, TensorInfo> tensors;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo ti;
        ti.name = r.read_str();
        const uint32_t nd = r.read<uint32_t>();
        ti.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) ti.dims[d] = r.read<uint64_t>();
        ti.type = r.read<uint32_t>();
        ti.offset = r.read<uint64_t>();
        tensors[ti.name] = std::move(ti);
    }

    const uint64_t alignment = kv_u64.count("general.alignment") ? kv_u64["general.alignment"] : 32ULL;
    const uint64_t pos = static_cast<uint64_t>(r.ifs.tellg());
    const uint64_t data_base = ((pos + alignment - 1ULL) / alignment) * alignment;

    DetModelWeights w;
    ModelConfig & c = w.cfg;
    c.arch = kv_str.at("general.architecture");
    const std::string p = c.arch + ".";
    c.n_layers = static_cast<int32_t>(kv_u64.at(p + "block_count"));
    c.d_model = static_cast<int32_t>(kv_u64.at(p + "embedding_length"));
    c.d_ff = static_cast<int32_t>(kv_u64.at(p + "feed_forward_length"));
    c.n_heads = static_cast<int32_t>(kv_u64.at(p + "attention.head_count"));
    c.n_kv_heads = static_cast<int32_t>(kv_u64.at(p + "attention.head_count_kv"));
    c.head_dim = kv_u64.count(p + "attention.key_length")
                     ? static_cast<int32_t>(kv_u64.at(p + "attention.key_length"))
                     : (c.d_model / c.n_heads);
    c.rope_base = kv_f64.count(p + "rope.freq_base") ? kv_f64.at(p + "rope.freq_base") : 10000.0;
    c.rms_eps = static_cast<float>(kv_f64.at(p + "attention.layer_norm_rms_epsilon"));
    c.bos_id = kv_u64.count("tokenizer.ggml.bos_token_id") ? static_cast<int32_t>(kv_u64["tokenizer.ggml.bos_token_id"]) : 0;
    c.eos_id = kv_u64.count("tokenizer.ggml.eos_token_id") ? static_cast<int32_t>(kv_u64["tokenizer.ggml.eos_token_id"]) : 0;
    c.rope_neox = (c.arch == "qwen3" || c.arch == "qwen2");

    w.token_embd = load_w8_matrix(r.ifs, data_base, tensors.at("token_embd.weight"));
    c.vocab_size = w.token_embd.rows;
    w.vocab_tokens = std::move(vocab_tokens);
    w.bpe_merges = std::move(bpe_merges);
    w.output_norm = load_f32_vec(r.ifs, data_base, tensors.at("output_norm.weight"));
    if (tensors.count("output.weight")) {
        c.tied_embeddings = false;
        w.lm_head = load_w8_matrix(r.ifs, data_base, tensors.at("output.weight"));
    } else {
        c.tied_embeddings = true;
    }

    c.has_qk_norm = tensors.count("blk.0.attn_q_norm.weight") > 0;
    w.layers.resize(c.n_layers);
    for (int32_t l = 0; l < c.n_layers; ++l) {
        const std::string bp = "blk." + std::to_string(l) + ".";
        LayerWeights & lw = w.layers[l];
        lw.attn_norm = load_f32_vec(r.ifs, data_base, tensors.at(bp + "attn_norm.weight"));
        lw.ffn_norm  = load_f32_vec(r.ifs, data_base, tensors.at(bp + "ffn_norm.weight"));
        if (c.has_qk_norm) {
            lw.q_norm = load_f32_vec(r.ifs, data_base, tensors.at(bp + "attn_q_norm.weight"));
            lw.k_norm = load_f32_vec(r.ifs, data_base, tensors.at(bp + "attn_k_norm.weight"));
        }
        lw.wq    = load_w8_matrix(r.ifs, data_base, tensors.at(bp + "attn_q.weight"));
        lw.wk    = load_w8_matrix(r.ifs, data_base, tensors.at(bp + "attn_k.weight"));
        lw.wv    = load_w8_matrix(r.ifs, data_base, tensors.at(bp + "attn_v.weight"));
        lw.wo    = load_w8_matrix(r.ifs, data_base, tensors.at(bp + "attn_output.weight"));
        lw.wgate = load_w8_matrix(r.ifs, data_base, tensors.at(bp + "ffn_gate.weight"));
        lw.wup   = load_w8_matrix(r.ifs, data_base, tensors.at(bp + "ffn_up.weight"));
        lw.wdown = load_w8_matrix(r.ifs, data_base, tensors.at(bp + "ffn_down.weight"));
    }
    return w;
}

// Convert a loaded W8Matrix into deterministic per-group (G=64) symmetric W4A8 ([-7, +7]).
// Keeps embedding/lm_head untouched if called only on backbone matrices.
inline void quantize_w8_to_w4(W8Matrix & m) {
    constexpr int32_t G = 64;
    if (m.cols % G != 0) throw std::runtime_error("W4A8 requires cols % 64 == 0");
    const int32_t ng = m.cols / G;
    m.w4_data.resize(static_cast<size_t>(m.rows) * (m.cols / 2));
    m.w4_scale.resize(static_cast<size_t>(m.rows) * ng);
    for (int32_t r = 0; r < m.rows; ++r) {
        const int8_t * src = m.data.data() + static_cast<size_t>(r) * m.cols;
        const float rscale = m.scale[r];
        uint8_t * dst = m.w4_data.data() + static_cast<size_t>(r) * (m.cols / 2);
        float * gs = m.w4_scale.data() + static_cast<size_t>(r) * ng;
        for (int32_t g = 0; g < ng; ++g) {
            float amax = 0.0f;
            float vals[G];
            for (int32_t k = 0; k < G; ++k) {
                const float v = static_cast<float>(src[g * G + k]) * rscale;
                vals[k] = v;
                const float a = bits_to_f32(f32_to_bits(v) & 0x7FFFFFFFU);
                if (a > amax) amax = a;
            }
            if (f32_to_bits(amax) < 0x05000000U) {
                gs[g] = 0.0f;
                for (int32_t k = 0; k < G / 2; ++k) dst[g * (G / 2) + k] = 0x88U;
            } else {
                gs[g] = amax / 7.0f;
                const float inv = 7.0f / amax;
                for (int32_t k = 0; k < G; k += 2) {
                    int32_t q0 = rne_clamped_i8(vals[k + 0] * inv);
                    int32_t q1 = rne_clamped_i8(vals[k + 1] * inv);
                    if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
                    if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
                    dst[g * (G / 2) + (k / 2)] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
                }
            }
        }
    }
    m.is_w4 = true;
    m.data.clear(); m.data.shrink_to_fit();
    m.scale.clear(); m.scale.shrink_to_fit();
    m.row_sum.clear(); m.row_sum.shrink_to_fit();
}

inline void convert_backbone_to_w4a8(DetModelWeights & w) {
    for (auto & lw : w.layers) {
        quantize_w8_to_w4(lw.wq);
        quantize_w8_to_w4(lw.wk);
        quantize_w8_to_w4(lw.wv);
        quantize_w8_to_w4(lw.wo);
        quantize_w8_to_w4(lw.wgate);
        quantize_w8_to_w4(lw.wup);
        quantize_w8_to_w4(lw.wdown);
    }
}

} // namespace det
