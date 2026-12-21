// detzip — Deterministic LLM lossless compressor CLI (v1: Scalar Hybrid Option A+ W8A8 + 24-bit rANS).
// Usage:
//   detzip compress   <model.gguf> <input> <output.detz> [--block-size 1024] [--threads 8]
//   detzip decompress <model.gguf> <input.detz> <output> [--threads 8]
//   detzip verify     <model.gguf> <input> [--block-size 1024] [--threads 8]

#include "det_cdf_rans.hpp"
#include "det_container.hpp"
#include "det_gguf.hpp"
#include "det_model.hpp"
#include "det_sha256.hpp"
#include "det_speculative.hpp"
#include "det_tokenizer.hpp"
#ifdef DET_ENABLE_CUDA
#include "det_cuda.hpp"
#endif
#ifdef DET_ENABLE_HIP
#include "det_hip.hpp"
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace det;

static std::vector<uint8_t> read_all_bytes(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file: " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                 std::istreambuf_iterator<char>());
}

static void write_all_bytes(const std::string & path, const uint8_t * data, size_t len) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open output file: " + path);
    if (len > 0) ofs.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(len));
    if (!ofs) throw std::runtime_error("Failed writing " + path);
}

static DetzArchive compress_buffer(const DetModelWeights & weights,
                                   const ByteBpeTokenizer & tok,
                                   const std::array<uint8_t, 32> & model_hash,
                                   const std::vector<uint8_t> & raw,
                                   uint32_t block_size,
                                   int n_threads) {
    DetzArchive ar;
    ar.model_sha256 = model_hash;
    Sha256 fh;
    fh.update(raw.data(), raw.size());
    ar.file_sha256 = fh.digest();
    ar.block_size = block_size;
    ar.raw_size = raw.size();

    if (raw.empty()) return ar;

    const auto tokens = tok.encode_bytes(raw.data(), raw.size());
    // Sanity invariant: raw-byte tokenizer MUST round-trip 100% bit-exact before we even run the LLM
    {
        const std::string rt = tok.decode_bytes(tokens);
        if (rt.size() != raw.size() || std::memcmp(rt.data(), raw.data(), raw.size()) != 0) {
            throw std::runtime_error("FATAL: tokenizer round-trip mismatch!");
        }
    }

    const size_t n_blocks = (tokens.size() + block_size - 1U) / block_size;
    ar.blocks.resize(n_blocks);

    const int workers = std::max(1, std::min<int>(n_threads, static_cast<int>(n_blocks)));
    std::atomic<size_t> next_blk{0};

    auto worker_fn = [&]() {
        ScalarOracle oracle(weights, static_cast<int32_t>(block_size) + 16);
        const int32_t V = weights.cfg.vocab_size;
        std::vector<float> logits;
        Cdf24 cdf;

        while (true) {
            const size_t b = next_blk.fetch_add(1U);
            if (b >= n_blocks) break;

            const size_t off = b * block_size;
            const uint32_t len = static_cast<uint32_t>(std::min<size_t>(block_size, tokens.size() - off));

            std::vector<int32_t> inp(len);
            inp[0] = weights.cfg.bos_id;
            for (uint32_t i = 1; i < len; ++i) inp[i] = tokens[off + i - 1U];

            oracle.reset_kv();
            oracle.forward_chunk(inp.data(), static_cast<int32_t>(len), 0, logits, nullptr);

            std::vector<RansSymbol> syms(len);
            for (uint32_t t = 0; t < len; ++t) {
                cdf.build_from_logits(logits.data() + static_cast<size_t>(t) * V, V);
                const int32_t target = tokens[off + t];
                syms[t] = {cdf.cdf[target], cdf.freq[target]};
            }
            ar.blocks[b].n_tokens = len;
            ar.blocks[b].rans_bytes = Rans24::encode_block(syms);
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (int i = 0; i < workers; ++i) threads.emplace_back(worker_fn);
    for (auto & th : threads) th.join();

    return ar;
}

static std::vector<uint8_t> decompress_archive(const DetModelWeights & weights,
                                               const ByteBpeTokenizer & tok,
                                               const std::array<uint8_t, 32> & model_hash,
                                               const DetzArchive & ar,
                                               int n_threads,
                                               int spec_k) {
    if (ar.model_sha256 != model_hash) {
        throw std::runtime_error("Model SHA-256 mismatch! Archive was compressed with a different model/quant.");
    }
    if (ar.raw_size == 0) return {};

    const size_t n_blocks = ar.blocks.size();
    std::vector<std::string> decoded_blocks(n_blocks);

    // Only batch multiple blocks per thread once all worker threads are saturated!
    const size_t B_grp = (spec_k > 0)
        ? 1U
        : std::min<size_t>(8U, std::max<size_t>(1U, n_blocks / static_cast<size_t>(std::max(1, n_threads))));
    const int32_t eff_spec_k = (spec_k > 0) ? spec_k : 0;

    const size_t n_groups = (n_blocks + B_grp - 1U) / B_grp;
    const int workers = std::max(1, std::min<int>(n_threads, static_cast<int>(n_groups)));
    std::atomic<size_t> next_grp{0};

    auto worker_fn = [&]() {
        ScalarOracle oracle(weights, static_cast<int32_t>(ar.block_size) + 32, /*use_vnni=*/true,
                            static_cast<int32_t>(B_grp));
        const int32_t V = weights.cfg.vocab_size;
        std::vector<float> step_logits;
        Cdf24 cdf;
        SuffixCopyProposer proposer;
        std::vector<int32_t> draft(std::max<int32_t>(1, eff_spec_k));
        std::vector<int32_t> inp(std::max<int32_t>(1, eff_spec_k) + 1);

        while (true) {
            const size_t g = next_grp.fetch_add(1U);
            if (g >= n_groups) break;

            const size_t b0 = g * B_grp;
            const int32_t B = static_cast<int32_t>(std::min<size_t>(B_grp, n_blocks - b0));
            if (B == 1 && eff_spec_k > 0) {
                const auto & blk = ar.blocks[b0];
                Rans24::Decoder dec;
                dec.init(blk.rans_bytes.data(), blk.rans_bytes.size());
                decoded_blocks[b0].reserve(blk.n_tokens * 4U);
                proposer.reset(blk.n_tokens);
                oracle.reset_kv();

                int32_t cur = weights.cfg.bos_id;
                uint32_t pos = 0;
                while (pos < blk.n_tokens) {
                    const int32_t rem = static_cast<int32_t>(blk.n_tokens - pos);
                    const int32_t k = proposer.propose(draft.data(), std::min(eff_spec_k, rem - 1));
                    inp[0] = cur;
                    for (int32_t j = 0; j < k; ++j) inp[j + 1] = draft[j];

                    oracle.forward_chunk(inp.data(), k + 1, static_cast<int32_t>(pos), step_logits, nullptr);
                    for (int32_t j = 0; j <= k; ++j) {
                        cdf.build_from_logits(step_logits.data() + static_cast<size_t>(j) * V, V);
                        const int32_t sym = cdf.lookup(dec.peek_slot());
                        dec.advance(cdf.cdf[sym], cdf.freq[sym]);
                        decoded_blocks[b0].append(tok.token_bytes(sym));
                        proposer.push(sym);
                        cur = sym;
                        ++pos;
                        if (j < k && sym != draft[j]) break;
                    }
                }
                if (dec.x != Rans24::RANS_L || dec.ptr != dec.end) {
                    throw std::runtime_error("rANS final state mismatch in block " + std::to_string(b0));
                }
                continue;
            }

            uint32_t max_len = 0;
            std::vector<Rans24::Decoder> decs(B);
            std::vector<int32_t> cur(B, weights.cfg.bos_id);
            for (int32_t i = 0; i < B; ++i) {
                const auto & blk = ar.blocks[b0 + i];
                decs[i].init(blk.rans_bytes.data(), blk.rans_bytes.size());
                if (blk.n_tokens > max_len) max_len = blk.n_tokens;
                decoded_blocks[b0 + i].reserve(blk.n_tokens * 4U);
            }

            oracle.reset_kv();
            for (uint32_t t = 0; t < max_len; ++t) {
                oracle.forward_step_batch(cur.data(), B, static_cast<int32_t>(t), step_logits);
                for (int32_t i = 0; i < B; ++i) {
                    if (t < ar.blocks[b0 + i].n_tokens) {
                        cdf.build_from_logits(step_logits.data() + static_cast<size_t>(i) * V, V);
                        const int32_t sym = cdf.lookup(decs[i].peek_slot());
                        decs[i].advance(cdf.cdf[sym], cdf.freq[sym]);
                        decoded_blocks[b0 + i].append(tok.token_bytes(sym));
                        cur[i] = sym;
                    }
                }
            }
            for (int32_t i = 0; i < B; ++i) {
                if (decs[i].x != Rans24::RANS_L || decs[i].ptr != decs[i].end) {
                    throw std::runtime_error("rANS final state mismatch in block " + std::to_string(b0 + i));
                }
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (int i = 0; i < workers; ++i) threads.emplace_back(worker_fn);
    for (auto & th : threads) th.join();

    std::string joined;
    joined.reserve(ar.raw_size);
    for (const auto & s : decoded_blocks) {
        joined.append(s);
    }
    const std::string unescaped = tok.unescape_if_needed(joined);
    std::vector<uint8_t> out(unescaped.begin(), unescaped.end());

    Sha256 fh;
    fh.update(out.data(), out.size());
    if (out.size() != ar.raw_size || fh.digest() != ar.file_sha256) {
        throw std::runtime_error("FATAL: decompressed file SHA-256 mismatch!");
    }
    return out;
}

#if defined(DET_ENABLE_CUDA) || defined(DET_ENABLE_HIP)
template <typename GpuEngineT>
static DetzArchive compress_buffer_gpu(const DetModelWeights & weights,
                                       const ByteBpeTokenizer & tok,
                                       const std::array<uint8_t, 32> & model_hash,
                                       const std::vector<uint8_t> & raw,
                                       uint32_t block_size,
                                       int max_batch) {
    DetzArchive ar;
    ar.model_sha256 = model_hash;
    Sha256 fh;
    fh.update(raw.data(), raw.size());
    ar.file_sha256 = fh.digest();
    ar.block_size = block_size;
    ar.raw_size = raw.size();
    if (raw.empty()) return ar;

    const auto tokens = tok.encode_bytes(raw.data(), raw.size());
    {
        const std::string rt = tok.decode_bytes(tokens);
        if (rt.size() != raw.size() || std::memcmp(rt.data(), raw.data(), raw.size()) != 0) {
            throw std::runtime_error("FATAL: tokenizer round-trip mismatch!");
        }
    }

    const size_t n_blocks = (tokens.size() + block_size - 1U) / block_size;
    ar.blocks.resize(n_blocks);
    const int32_t B_cap = std::max(1, std::min<int32_t>(max_batch, static_cast<int32_t>(n_blocks)));
    GpuEngineT gpu(weights, B_cap, static_cast<int32_t>(block_size) + 16);

    for (size_t b0 = 0; b0 < n_blocks; b0 += static_cast<size_t>(B_cap)) {
        const int32_t B = static_cast<int32_t>(std::min<size_t>(B_cap, n_blocks - b0));
        uint32_t max_len = 0;
        std::vector<uint32_t> lens(B);
        std::vector<std::vector<RansSymbol>> block_syms(B);
        for (int32_t i = 0; i < B; ++i) {
            const size_t off = (b0 + i) * block_size;
            lens[i] = static_cast<uint32_t>(std::min<size_t>(block_size, tokens.size() - off));
            if (lens[i] > max_len) max_len = lens[i];
            block_syms[i].resize(lens[i]);
        }

        gpu.reset_kv();
        const uint32_t T_chunk = static_cast<uint32_t>(std::max<int32_t>(1, 512 / B));
        std::vector<int32_t> inp, tgt;
        std::vector<RansSymbol> chunk_out;
        for (uint32_t t0 = 0; t0 < max_len; t0 += T_chunk) {
            const uint32_t tc = std::min(T_chunk, max_len - t0);
            const size_t M = static_cast<size_t>(B) * tc;
            inp.resize(M);
            tgt.resize(M);
            chunk_out.resize(M);
            for (int32_t i = 0; i < B; ++i) {
                const size_t off = (b0 + i) * block_size;
                for (uint32_t dt = 0; dt < tc; ++dt) {
                    const uint32_t t = t0 + dt;
                    const size_t idx = static_cast<size_t>(i) * tc + dt;
                    if (t < lens[i]) {
                        inp[idx] = (t == 0) ? weights.cfg.bos_id : tokens[off + t - 1U];
                        tgt[idx] = tokens[off + t];
                    } else {
                        inp[idx] = weights.cfg.bos_id;
                        tgt[idx] = weights.cfg.bos_id;
                    }
                }
            }
            gpu.compress_chunk_batch(inp.data(), tgt.data(), B, static_cast<int32_t>(t0),
                                     static_cast<int32_t>(tc), chunk_out.data());
            for (int32_t i = 0; i < B; ++i) {
                for (uint32_t dt = 0; dt < tc; ++dt) {
                    const uint32_t t = t0 + dt;
                    if (t < lens[i]) block_syms[i][t] = chunk_out[static_cast<size_t>(i) * tc + dt];
                }
            }
        }
        for (int32_t i = 0; i < B; ++i) {
            ar.blocks[b0 + i].n_tokens = lens[i];
            ar.blocks[b0 + i].rans_bytes = Rans24::encode_block(block_syms[i]);
        }
    }
    return ar;
}

template <typename GpuEngineT>
static std::vector<uint8_t> decompress_archive_gpu(const DetModelWeights & weights,
                                                   const ByteBpeTokenizer & tok,
                                                   const std::array<uint8_t, 32> & model_hash,
                                                   const DetzArchive & ar,
                                                   int max_batch,
                                                   int spec_k) {
    if (ar.model_sha256 != model_hash) {
        throw std::runtime_error("Model SHA-256 mismatch!");
    }
    if (ar.raw_size == 0) return {};

    const size_t n_blocks = ar.blocks.size();
    std::vector<std::string> decoded_blocks(n_blocks);
    const int32_t B_cap = (spec_k > 0) ? 1 : std::max(1, std::min<int32_t>(max_batch, static_cast<int32_t>(n_blocks)));
    const int32_t eff_spec_k = (spec_k > 0) ? spec_k : ((spec_k < 0 && B_cap == 1) ? 15 : 0);
    GpuEngineT gpu(weights, B_cap, static_cast<int32_t>(ar.block_size) + 32);

    for (size_t b0 = 0; b0 < n_blocks; b0 += static_cast<size_t>(B_cap)) {
        const int32_t B = static_cast<int32_t>(std::min<size_t>(B_cap, n_blocks - b0));
        if (B == 1 && eff_spec_k > 0) {
            const auto & blk = ar.blocks[b0];
            Rans24::Decoder dec;
            dec.init(blk.rans_bytes.data(), blk.rans_bytes.size());
            decoded_blocks[b0].reserve(blk.n_tokens * 4U);
            SuffixCopyProposer proposer;
            proposer.reset(blk.n_tokens);
            gpu.reset_kv();

            std::vector<int32_t> draft(eff_spec_k);
            std::vector<int32_t> inp(eff_spec_k + 1);
            std::vector<RansSymbol> draft_rs(eff_spec_k);

            int32_t cur = weights.cfg.bos_id;
            uint32_t pos = 0;
            while (pos < blk.n_tokens) {
                const int32_t rem = static_cast<int32_t>(blk.n_tokens - pos);
                const int32_t k = proposer.propose(draft.data(), std::min(eff_spec_k, rem - 1));
                if (k == 0) {
                    const uint32_t slot = dec.peek_slot();
                    int32_t sym = 0;
                    RansSymbol rs{};
                    gpu.decompress_step_batch(&cur, &slot, 1, static_cast<int32_t>(pos), &sym, &rs);
                    dec.advance(rs.low, rs.freq);
                    decoded_blocks[b0].append(tok.token_bytes(sym));
                    proposer.push(sym);
                    cur = sym;
                    ++pos;
                    continue;
                }

                inp[0] = cur;
                for (int32_t j = 0; j < k; ++j) inp[j + 1] = draft[j];
                gpu.spec_verify_prefill(inp.data(), draft.data(), k, static_cast<int32_t>(pos), draft_rs.data());

                int32_t j_miss = k;
                for (int32_t j = 0; j < k; ++j) {
                    const uint32_t slot = dec.peek_slot();
                    const RansSymbol rs = draft_rs[j];
                    if (slot >= rs.low && slot < rs.low + rs.freq) {
                        dec.advance(rs.low, rs.freq);
                        const int32_t sym = draft[j];
                        decoded_blocks[b0].append(tok.token_bytes(sym));
                        proposer.push(sym);
                        cur = sym;
                        ++pos;
                    } else {
                        j_miss = j;
                        break;
                    }
                }
                // Resolve the mismatch token (or bonus (k+1)-th token when j_miss == k)
                const uint32_t slot = dec.peek_slot();
                int32_t sym = 0;
                RansSymbol rs{};
                gpu.spec_resolve_slot(j_miss, slot, &sym, &rs);
                dec.advance(rs.low, rs.freq);
                decoded_blocks[b0].append(tok.token_bytes(sym));
                proposer.push(sym);
                cur = sym;
                ++pos;
            }
            if (dec.x != Rans24::RANS_L || dec.ptr != dec.end) {
                throw std::runtime_error("rANS final state mismatch in block " + std::to_string(b0));
            }
            continue;
        }

        uint32_t max_len = 0;
        std::vector<Rans24::Decoder> decs(B);
        std::vector<int32_t> cur(B, weights.cfg.bos_id);
        for (int32_t i = 0; i < B; ++i) {
            const auto & blk = ar.blocks[b0 + i];
            decs[i].init(blk.rans_bytes.data(), blk.rans_bytes.size());
            if (blk.n_tokens > max_len) max_len = blk.n_tokens;
            decoded_blocks[b0 + i].reserve(blk.n_tokens * 4U);
        }

        gpu.reset_kv();
        std::vector<uint32_t> slots(B);
        std::vector<int32_t> syms(B);
        std::vector<RansSymbol> rs(B);
        for (uint32_t t = 0; t < max_len; ++t) {
            for (int32_t i = 0; i < B; ++i) {
                slots[i] = (t < ar.blocks[b0 + i].n_tokens) ? decs[i].peek_slot() : 0U;
            }
            gpu.decompress_step_batch(cur.data(), slots.data(), B, static_cast<int32_t>(t), syms.data(), rs.data());
            for (int32_t i = 0; i < B; ++i) {
                if (t < ar.blocks[b0 + i].n_tokens) {
                    decs[i].advance(rs[i].low, rs[i].freq);
                    decoded_blocks[b0 + i].append(tok.token_bytes(syms[i]));
                    cur[i] = syms[i];
                }
            }
        }
        for (int32_t i = 0; i < B; ++i) {
            if (decs[i].x != Rans24::RANS_L || decs[i].ptr != decs[i].end) {
                throw std::runtime_error("rANS final state mismatch in block " + std::to_string(b0 + i));
            }
        }
    }

    std::string joined;
    joined.reserve(ar.raw_size);
    for (const auto & s : decoded_blocks) joined.append(s);
    const std::string unescaped = tok.unescape_if_needed(joined);
    std::vector<uint8_t> out(unescaped.begin(), unescaped.end());
    Sha256 fh;
    fh.update(out.data(), out.size());
    if (out.size() != ar.raw_size || fh.digest() != ar.file_sha256) {
        throw std::runtime_error("FATAL: decompressed file SHA-256 mismatch!");
    }
    return out;
}
#endif

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::cerr << "Usage:\n"
                  << "  detzip compress   <model.gguf> <input> <output.detz> [--block-size 1024] [--threads 8]\n"
                  << "  detzip decompress <model.gguf> <input.detz> <output> [--threads 8]\n"
                  << "  detzip verify     <model.gguf> <input> [--block-size 1024] [--threads 8]\n";
        return 1;
    }

    const std::string cmd = argv[1];
    const std::string model_path = argv[2];
    const std::string in_path = argv[3];
    std::string out_path;
    uint32_t block_size = 1024;
    int n_threads = 8;
    bool use_cuda = false;
    bool use_hip = false;
    bool use_w4 = false;
    int gpu_batch = 32;
    int spec_k = -1; // -1=auto (K=15 GPU / K=7 CPU for single-stream), 0=off, >0=force K
    (void)gpu_batch;

    int arg_i = 4;
    if (cmd == "compress" || cmd == "decompress") {
        if (argc < 5) { std::cerr << "Missing output path\n"; return 1; }
        out_path = argv[4];
        arg_i = 5;
    }
    for (; arg_i < argc; ++arg_i) {
        std::string a = argv[arg_i];
        if (a == "--block-size" && arg_i + 1 < argc) block_size = static_cast<uint32_t>(std::stoul(argv[++arg_i]));
        else if (a == "--threads" && arg_i + 1 < argc) n_threads = std::stoi(argv[++arg_i]);
        else if (a == "--cuda") use_cuda = true;
        else if (a == "--hip") use_hip = true;
        else if (a == "--w4") use_w4 = true;
        else if (a == "--batch" && arg_i + 1 < argc) gpu_batch = std::stoi(argv[++arg_i]);
        else if (a == "--spec-k" && arg_i + 1 < argc) spec_k = std::stoi(argv[++arg_i]);
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }

    DetModelWeights weights = load_gguf_w8a8(model_path);
    if (use_w4) convert_backbone_to_w4a8(weights);
    const auto model_hash = compute_model_sha256(weights);
    ByteBpeTokenizer tok;
    tok.init(weights.vocab_tokens, weights.bpe_merges);

    auto do_compress = [&](const std::vector<uint8_t> & raw) {
#ifdef DET_ENABLE_CUDA
        if (use_cuda) return compress_buffer_gpu<CudaEngine>(weights, tok, model_hash, raw, block_size, gpu_batch);
#else
        if (use_cuda) throw std::runtime_error("Built without CUDA support");
#endif
#ifdef DET_ENABLE_HIP
        if (use_hip) return compress_buffer_gpu<HipEngine>(weights, tok, model_hash, raw, block_size, gpu_batch);
#else
        if (use_hip) throw std::runtime_error("Built without HIP support");
#endif
        return compress_buffer(weights, tok, model_hash, raw, block_size, n_threads);
    };
    auto do_decompress = [&](const DetzArchive & ar) {
#ifdef DET_ENABLE_CUDA
        if (use_cuda) return decompress_archive_gpu<CudaEngine>(weights, tok, model_hash, ar, gpu_batch, spec_k);
#else
        if (use_cuda) throw std::runtime_error("Built without CUDA support");
#endif
#ifdef DET_ENABLE_HIP
        if (use_hip) return decompress_archive_gpu<HipEngine>(weights, tok, model_hash, ar, gpu_batch, spec_k);
#else
        if (use_hip) throw std::runtime_error("Built without HIP support");
#endif
        return decompress_archive(weights, tok, model_hash, ar, n_threads, spec_k);
    };

    if (cmd == "compress") {
        const auto raw = read_all_bytes(in_path);
        auto t0 = std::chrono::steady_clock::now();
        const auto ar = do_compress(raw);
        write_detz(out_path, ar);
        auto t1 = std::chrono::steady_clock::now();
        const auto comp = read_all_bytes(out_path);
        const double sec = std::max(std::chrono::duration<double>(t1 - t0).count(), 1e-9);
        const double bpb = (static_cast<double>(comp.size()) * 8.0) / std::max<double>(raw.size(), 1.0);
        std::printf("Compressed %zu B -> %zu B (%.3f bpb, %.2fx) in %.2fs (%.2f KB/s)\n",
                    raw.size(), comp.size(), bpb,
                    static_cast<double>(raw.size()) / std::max<double>(comp.size(), 1.0),
                    sec, (static_cast<double>(raw.size()) / 1024.0) / sec);
    } else if (cmd == "decompress") {
        const auto ar = read_detz(in_path);
        auto t0 = std::chrono::steady_clock::now();
        const auto out = do_decompress(ar);
        write_all_bytes(out_path, out.data(), out.size());
        auto t1 = std::chrono::steady_clock::now();
        const double sec = std::max(std::chrono::duration<double>(t1 - t0).count(), 1e-9);
        std::printf("Decompressed %zu B (SHA-256 verified) in %.2fs (%.2f KB/s)\n",
                    out.size(), sec, (static_cast<double>(out.size()) / 1024.0) / sec);
    } else if (cmd == "verify") {
        const auto raw = read_all_bytes(in_path);
        const std::string tmp_ar = "/tmp/detzip_verify.detz";
        auto t0 = std::chrono::steady_clock::now();
        const auto ar = do_compress(raw);
        write_detz(tmp_ar, ar);
        auto t1 = std::chrono::steady_clock::now();
        const auto ar_read = read_detz(tmp_ar);
        const auto rec = do_decompress(ar_read);
        auto t2 = std::chrono::steady_clock::now();
        if (rec != raw) {
            std::cerr << "FAIL: round-trip mismatch!\n";
            return 1;
        }
        const auto comp = read_all_bytes(tmp_ar);
        const double enc_s = std::max(std::chrono::duration<double>(t1 - t0).count(), 1e-9);
        const double dec_s = std::max(std::chrono::duration<double>(t2 - t1).count(), 1e-9);
        const double bpb = (static_cast<double>(comp.size()) * 8.0) / std::max<double>(raw.size(), 1.0);
        std::printf("VERIFY PASS: %zu B -> %zu B (%.3f bpb, %.2fx) | enc %.2f KB/s | dec %.2f KB/s\n",
                    raw.size(), comp.size(), bpb,
                    static_cast<double>(raw.size()) / std::max<double>(comp.size(), 1.0),
                    (static_cast<double>(raw.size()) / 1024.0) / enc_s,
                    (static_cast<double>(raw.size()) / 1024.0) / dec_s);
    } else {
        std::cerr << "Unknown command: " << cmd << "\n";
        return 1;
    }
    return 0;
}
