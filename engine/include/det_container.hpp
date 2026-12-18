#pragma once
// Hardened .detz archive container format (v1).
// Stores magic, version, canonical W8A8 model SHA-256, block size, raw byte length,
// full-file SHA-256, and per-block (n_tokens, comp_bytes, rANS payload).

#include "det_gguf.hpp"
#include "det_sha256.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace det {

constexpr char DETZ_MAGIC[4] = {'D', 'E', 'T', 'Z'};
constexpr uint32_t DETZ_VERSION = 1U;

struct DetzBlock {
    uint32_t n_tokens = 0;
    std::vector<uint8_t> rans_bytes;
};

struct DetzArchive {
    std::array<uint8_t, 32> model_sha256{};
    std::array<uint8_t, 32> file_sha256{};
    uint32_t block_size = 1024;
    uint64_t raw_size = 0;
    std::vector<DetzBlock> blocks;
};

// Deterministic fingerprint of canonical W8A8 weights + model config.
inline std::array<uint8_t, 32> compute_model_sha256(const DetModelWeights & w) {
    Sha256 h;
    auto feed_w8 = [&](const W8Matrix & m) {
        h.update(&m.rows, sizeof(m.rows));
        h.update(&m.cols, sizeof(m.cols));
        h.update(&m.is_w4, sizeof(m.is_w4));
        if (m.is_w4) {
            h.update(m.w4_data.data(), m.w4_data.size());
            h.update(m.w4_scale.data(), m.w4_scale.size() * sizeof(float));
        } else {
            h.update(m.data.data(), m.data.size());
            h.update(m.scale.data(), m.scale.size() * sizeof(float));
        }
    };
    h.update(w.cfg.arch.data(), w.cfg.arch.size());
    h.update(&w.cfg.n_layers, sizeof(w.cfg.n_layers));
    h.update(&w.cfg.d_model, sizeof(w.cfg.d_model));
    h.update(&w.cfg.d_ff, sizeof(w.cfg.d_ff));
    h.update(&w.cfg.n_heads, sizeof(w.cfg.n_heads));
    h.update(&w.cfg.n_kv_heads, sizeof(w.cfg.n_kv_heads));
    h.update(&w.cfg.head_dim, sizeof(w.cfg.head_dim));
    h.update(&w.cfg.vocab_size, sizeof(w.cfg.vocab_size));
    h.update(&w.cfg.bos_id, sizeof(w.cfg.bos_id));
    h.update(&w.cfg.rope_base, sizeof(w.cfg.rope_base));
    h.update(&w.cfg.rms_eps, sizeof(w.cfg.rms_eps));
    feed_w8(w.token_embd);
    if (!w.cfg.tied_embeddings) feed_w8(w.lm_head);
    h.update(w.output_norm.data(), w.output_norm.size() * sizeof(float));
    for (const auto & lw : w.layers) {
        h.update(lw.attn_norm.data(), lw.attn_norm.size() * sizeof(float));
        h.update(lw.ffn_norm.data(), lw.ffn_norm.size() * sizeof(float));
        if (w.cfg.has_qk_norm) {
            h.update(lw.q_norm.data(), lw.q_norm.size() * sizeof(float));
            h.update(lw.k_norm.data(), lw.k_norm.size() * sizeof(float));
        }
        feed_w8(lw.wq); feed_w8(lw.wk); feed_w8(lw.wv); feed_w8(lw.wo);
        feed_w8(lw.wgate); feed_w8(lw.wup); feed_w8(lw.wdown);
    }
    return h.digest();
}

inline void write_detz(const std::string & path, const DetzArchive & ar) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open output archive: " + path);
    auto wr = [&](const void * p, size_t n) {
        ofs.write(reinterpret_cast<const char *>(p), static_cast<std::streamsize>(n));
        if (!ofs) throw std::runtime_error("Write failed on " + path);
    };
    wr(DETZ_MAGIC, 4);
    const uint32_t ver = DETZ_VERSION;
    wr(&ver, 4);
    wr(ar.model_sha256.data(), 32);
    wr(ar.file_sha256.data(), 32);
    wr(&ar.block_size, 4);
    wr(&ar.raw_size, 8);
    const uint32_t n_blocks = static_cast<uint32_t>(ar.blocks.size());
    wr(&n_blocks, 4);
    for (const auto & blk : ar.blocks) {
        wr(&blk.n_tokens, 4);
        const uint32_t csz = static_cast<uint32_t>(blk.rans_bytes.size());
        wr(&csz, 4);
        if (csz > 0) wr(blk.rans_bytes.data(), csz);
    }
}

inline DetzArchive read_detz(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open archive: " + path);
    auto rd = [&](void * p, size_t n) {
        ifs.read(reinterpret_cast<char *>(p), static_cast<std::streamsize>(n));
        if (!ifs) throw std::runtime_error("Truncated or unreadable .detz archive: " + path);
    };
    char magic[4];
    rd(magic, 4);
    if (std::memcmp(magic, DETZ_MAGIC, 4) != 0) throw std::runtime_error("Invalid .detz magic");
    uint32_t ver = 0;
    rd(&ver, 4);
    if (ver != DETZ_VERSION) throw std::runtime_error("Unsupported .detz version: " + std::to_string(ver));

    DetzArchive ar;
    rd(ar.model_sha256.data(), 32);
    rd(ar.file_sha256.data(), 32);
    rd(&ar.block_size, 4);
    rd(&ar.raw_size, 8);
    uint32_t n_blocks = 0;
    rd(&n_blocks, 4);
    if (n_blocks > 10'000'000U) throw std::runtime_error("Insane block count in .detz header");

    ar.blocks.resize(n_blocks);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        rd(&ar.blocks[b].n_tokens, 4);
        uint32_t csz = 0;
        rd(&csz, 4);
        if (csz > 64U * 1024U * 1024U) throw std::runtime_error("Block payload exceeds safety cap");
        ar.blocks[b].rans_bytes.resize(csz);
        if (csz > 0) rd(ar.blocks[b].rans_bytes.data(), csz);
    }
    return ar;
}

} // namespace det
