// Part 0 GGUF compression survey harness (linked against local llama.cpp Zen4 CPU backend).
// Measures exact compressor-equivalent bits/byte (bpb) across independent blocks
// (scoring every token including pos 0 after BOS), shared-prefix priming,
// adversarial tokenizer round-trip checks, and CPU prefill + decode throughput.

#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

static std::string read_file_bytes(const fs::path & p, size_t max_bytes) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open " + p.string());
    }
    std::string data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (max_bytes > 0 && data.size() > max_bytes) {
        data.resize(max_bytes);
    }
    return data;
}

static std::vector<llama_token> tokenize_bytes(const llama_vocab * vocab, const std::string & raw) {
    int32_t cap = (int32_t)raw.size() + 16;
    std::vector<llama_token> toks(cap);
    int32_t n = llama_tokenize(vocab, raw.data(), (int32_t)raw.size(), toks.data(), cap,
                               /*add_special=*/false, /*parse_special=*/false);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(vocab, raw.data(), (int32_t)raw.size(), toks.data(), (int32_t)toks.size(),
                           false, false);
    }
    if (n < 0) {
        throw std::runtime_error("llama_tokenize failed");
    }
    toks.resize(n);
    return toks;
}

static std::string detokenize_bytes(const llama_vocab * vocab, const std::vector<llama_token> & toks) {
    if (toks.empty()) return {};
    int32_t cap = (int32_t)toks.size() * 8 + 64;
    std::string out(cap, '\0');
    int32_t n = llama_detokenize(vocab, toks.data(), (int32_t)toks.size(), out.data(), cap,
                                 /*remove_special=*/false, /*unparse_special=*/false);
    if (n < 0) {
        out.resize(-n);
        n = llama_detokenize(vocab, toks.data(), (int32_t)toks.size(), out.data(), (int32_t)out.size(),
                             false, false);
    }
    if (n < 0) {
        throw std::runtime_error("llama_detokenize failed");
    }
    out.resize(n);
    return out;
}

static double row_nll_bits(const float * logits, int32_t vocab_size, llama_token target) {
    double max_v = -1e300;
    for (int32_t i = 0; i < vocab_size; ++i) {
        if ((double)logits[i] > max_v) max_v = (double)logits[i];
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        sum_exp += std::exp((double)logits[i] - max_v);
    }
    double lse = std::log(sum_exp) + max_v;
    double nll_nats = lse - (double)logits[target];
    return nll_nats / std::log(2.0);
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back((char)c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back((char)c);
    }
    return out;
}

int main(int argc, char ** argv) {
    std::string model_path;
    fs::path corpus_path;
    std::string block_sizes_str = "256,512,1024,2048";
    int prefix_tokens = 0;
    int n_threads = 10;
    size_t max_bytes = 0;
    std::string kv_type_str = "f16";
    std::string jsonl_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--corpus") corpus_path = next();
        else if (a == "--block-sizes") block_sizes_str = next();
        else if (a == "--prefix-tokens") prefix_tokens = std::stoi(next());
        else if (a == "--threads") n_threads = std::stoi(next());
        else if (a == "--max-bytes") max_bytes = std::stoull(next());
        else if (a == "--kv-type") kv_type_str = next();
        else if (a == "--jsonl") jsonl_path = next();
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }

    if (model_path.empty() || corpus_path.empty()) {
        std::cerr << "Usage: score_gguf --model M.gguf --corpus DIR [--block-sizes 256,512,1024,2048] "
                     "[--prefix-tokens 0] [--threads 10] [--max-bytes 0] [--kv-type f16|q8_0] [--jsonl out.jsonl]\n";
        return 1;
    }

    std::vector<int> block_sizes;
    {
        std::stringstream ss(block_sizes_str);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) block_sizes.push_back(std::stoi(item));
        }
    }

    std::vector<fs::path> files;
    if (fs::is_regular_file(corpus_path)) {
        files.push_back(corpus_path);
    } else {
        for (const auto & e : fs::directory_iterator(corpus_path)) {
            if (e.is_regular_file() && e.path().filename().string().rfind(".", 0) != 0) {
                files.push_back(e.path());
            }
        }
        std::sort(files.begin(), files.end());
    }

    llama_log_set(quiet_log, nullptr);
    ggml_backend_load("/home/pepijn/code/llms/llama.cpp/build-agentic/bin/libggml-cpu-zen4.so");
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::cerr << "Failed to load model: " << model_path << "\n";
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t vocab_size = llama_vocab_n_tokens(vocab);
    llama_token bos_id = llama_vocab_bos(vocab);
    if (bos_id < 0) bos_id = llama_vocab_eos(vocab);
    if (bos_id < 0) bos_id = 0;
    const uint64_t model_bytes = fs::file_size(model_path);
    const std::string model_name = fs::path(model_path).filename().string();

    int max_blk = *std::max_element(block_sizes.begin(), block_sizes.end());
    uint32_t max_ctx = (uint32_t)(max_blk + prefix_tokens + 16);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = max_ctx;
    cparams.n_batch = max_ctx;
    cparams.n_ubatch = std::min<uint32_t>(512, max_ctx);
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.offload_kqv = false;
    cparams.op_offload = false;
    cparams.no_perf = true;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (kv_type_str == "q8_0") {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
    } else {
        cparams.type_k = GGML_TYPE_F16;
        cparams.type_v = GGML_TYPE_F16;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::cerr << "Failed to create llama_context\n";
        return 1;
    }
    llama_memory_t mem = llama_get_memory(ctx);

    // 1. Adversarial byte-level tokenizer round-trip checks
    std::vector<std::pair<std::string, std::string>> adv = {
        {"nul_bytes", std::string("hello\0world\0\0end", 16)},
        {"special_tokens", "literal <|endoftext|> and <|im_start|> and <s></s>"},
        {"weird_whitespace", "  \t\r\n\n\r   trailing "},
        {"utf8_multilingual", "Nederlands: \xC3\xA9\xC3\xA9n, caf\xC3\xA9, na\xC3\xAFve, \xE2\x82\xAC""100 \xE2\x80\x94 \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E \xF0\x9F\x9A\x80\n"},
        {"invalid_utf8", std::string("prefix \xff\xfe\x80\x81 suffix", 18)},
    };
    bool all_rt_ok = true;
    std::cerr << "Tokenizer round-trip (" << model_name << ", vocab=" << vocab_size << "):";
    for (const auto & [name, raw] : adv) {
        auto ids = tokenize_bytes(vocab, raw);
        auto dec = detokenize_bytes(vocab, ids);
        bool ok = (dec == raw);
        if (!ok) all_rt_ok = false;
        std::cerr << " " << name << "=" << (ok ? "PASS" : "FAIL");
    }
    std::cerr << "\n";

    // 2. Quick 128-token single-step decode speed benchmark (with 256-tok prompt)
    double decode_tok_s = 0.0;
    {
        llama_memory_clear(mem, true);
        llama_batch b = llama_batch_init(256, 0, 1);
        for (int i = 0; i < 256; ++i) {
            b.token[i] = bos_id;
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (i == 255);
        }
        b.n_tokens = 256;
        llama_decode(ctx, b);
        llama_batch_free(b);

        llama_batch d = llama_batch_init(1, 0, 1);
        auto t0 = std::chrono::steady_clock::now();
        const int dec_steps = 128;
        for (int step = 0; step < dec_steps; ++step) {
            d.token[0] = bos_id;
            d.pos[0] = 256 + step;
            d.n_seq_id[0] = 1;
            d.seq_id[0][0] = 0;
            d.logits[0] = true;
            d.n_tokens = 1;
            llama_decode(ctx, d);
        }
        auto t1 = std::chrono::steady_clock::now();
        llama_batch_free(d);
        double sec = std::chrono::duration<double>(t1 - t0).count();
        decode_tok_s = dec_steps / std::max(sec, 1e-9);
    }

    std::ofstream jout;
    if (!jsonl_path.empty()) {
        fs::create_directories(fs::path(jsonl_path).parent_path());
        jout.open(jsonl_path, std::ios::app);
    }

    std::printf("| %-28s | %-18s | %4s | %4s | %3s | %6s | %5s | %9s | %9s |\n",
                "Model", "File", "Blk", "Pfx", "KV", "bpb", "B/tok", "Pref KB/s", "Dec KB/s");
    std::printf("|------------------------------|--------------------|------|------|-----|--------|-------|-----------|-----------|\n");

    const uint32_t ubatch = cparams.n_ubatch;
    llama_batch batch = llama_batch_init(ubatch, 0, 1);

    for (const auto & path : files) {
        std::string raw = read_file_bytes(path, max_bytes);
        if (raw.empty()) continue;
        std::vector<llama_token> tokens = tokenize_bytes(vocab, raw);
        std::string dec_check = detokenize_bytes(vocab, tokens);
        bool file_rt_ok = (dec_check == raw);
        std::string label = path.filename().string();

        for (int block_size : block_sizes) {
            double total_bits = 0.0;
            size_t total_tokens = 0;
            const int pfx_len = std::min<int>(prefix_tokens, (int)tokens.size());

            auto t0 = std::chrono::steady_clock::now();

            // Pre-evaluate shared prefix once if prefix_tokens > 0
            // We evaluate [bos_id] + prefix[0..pfx_len-1] into KV pos 0..pfx_len
            // Actually, for block 0 we score prefix from scratch; for blocks >= 1 we reuse
            // [bos_id] + prefix[0..pfx_len-1] in KV pos 0..pfx_len.
            bool prefix_cached = false;

            size_t start = 0;
            while (start < tokens.size()) {
                size_t chunk_len = std::min<size_t>(block_size, tokens.size() - start);
                const llama_token * chunk = tokens.data() + start;

                int pos_offset = 0;
                if (start == 0 || pfx_len == 0) {
                    llama_memory_clear(mem, true);
                    prefix_cached = false;
                } else {
                    if (!prefix_cached) {
                        // Cache [bos_id] + tokens[0..pfx_len-1] at positions 0..pfx_len
                        llama_memory_clear(mem, true);
                        std::vector<llama_token> pfx_inp;
                        pfx_inp.reserve(1 + pfx_len);
                        pfx_inp.push_back(bos_id);
                        pfx_inp.insert(pfx_inp.end(), tokens.begin(), tokens.begin() + pfx_len);
                        for (size_t off = 0; off < pfx_inp.size(); off += ubatch) {
                            size_t n = std::min<size_t>(ubatch, pfx_inp.size() - off);
                            for (size_t i = 0; i < n; ++i) {
                                batch.token[i] = pfx_inp[off + i];
                                batch.pos[i] = (llama_pos)(off + i);
                                batch.n_seq_id[i] = 1;
                                batch.seq_id[i][0] = 0;
                                // We need the logit at the very last prefix token to predict chunk[0]!
                                batch.logits[i] = (off + i + 1 == pfx_inp.size());
                            }
                            batch.n_tokens = (int32_t)n;
                            if (llama_decode(ctx, batch) != 0) {
                                std::cerr << "llama_decode failed on prefix\n";
                                return 1;
                            }
                        }
                        prefix_cached = true;
                    } else {
                        // Evict previous block tokens, keep [0..pfx_len] (length 1 + pfx_len)
                        // Note: we need logit at pos pfx_len to predict chunk[0], so keep [0..pfx_len-1]
                        // and re-eval the last prefix token tokens[pfx_len-1] at pos pfx_len.
                        llama_memory_seq_rm(mem, 0, pfx_len, -1);
                    }
                    pos_offset = pfx_len;
                }

                // Build inputs for this chunk:
                // - Cold block (start==0 or pfx_len==0): inp = [bos_id, chunk[0], ..., chunk[chunk_len-2]]
                //   at pos 0..chunk_len-1, predicting chunk[0..chunk_len-1].
                // - Primed block (start>0 and pfx_len>0):
                //   If prefix_cached was just computed, pos pfx_len already has logits for chunk[0]!
                //   Simpler & exact: keep KV [0..pfx_len-1] (bos + prefix[0..pfx_len-2]), and feed
                //   [prefix[pfx_len-1], chunk[0], ..., chunk[chunk_len-2]] at pos pfx_len..pfx_len+chunk_len-1.
                std::vector<llama_token> inp;
                inp.reserve(chunk_len);
                if (start == 0 || pfx_len == 0) {
                    inp.push_back(bos_id);
                    for (size_t i = 0; i + 1 < chunk_len; ++i) inp.push_back(chunk[i]);
                } else {
                    if (prefix_cached && start == (size_t)block_size) {
                        // First primed block: also trim pos pfx_len so it's identical to subsequent blocks
                        llama_memory_seq_rm(mem, 0, pfx_len, -1);
                    }
                    inp.push_back(tokens[pfx_len - 1]);
                    for (size_t i = 0; i + 1 < chunk_len; ++i) inp.push_back(chunk[i]);
                }

                for (size_t off = 0; off < inp.size(); off += ubatch) {
                    size_t n = std::min<size_t>(ubatch, inp.size() - off);
                    for (size_t i = 0; i < n; ++i) {
                        batch.token[i] = inp[off + i];
                        batch.pos[i] = (llama_pos)(pos_offset + off + i);
                        batch.n_seq_id[i] = 1;
                        batch.seq_id[i][0] = 0;
                        batch.logits[i] = true;
                    }
                    batch.n_tokens = (int32_t)n;
                    if (llama_decode(ctx, batch) != 0) {
                        std::cerr << "llama_decode failed\n";
                        return 1;
                    }
                    for (size_t i = 0; i < n; ++i) {
                        const float * logits = llama_get_logits_ith(ctx, (int32_t)i);
                        total_bits += row_nll_bits(logits, vocab_size, chunk[off + i]);
                    }
                }

                total_tokens += chunk_len;
                start += chunk_len;
            }

            auto t1 = std::chrono::steady_clock::now();
            double sec = std::max(std::chrono::duration<double>(t1 - t0).count(), 1e-9);
            double bpb = total_bits / (double)raw.size();
            double b_per_tok = (double)raw.size() / std::max<double>((double)total_tokens, 1.0);
            double pref_kb_s = ((double)raw.size() / 1024.0) / sec;
            double dec_kb_s = (decode_tok_s * b_per_tok) / 1024.0;

            std::printf("| %-28s | %-18s | %4d | %4d | %3s | %6.3f | %5.2f | %9.1f | %9.2f |\n",
                        model_name.c_str(), label.c_str(), block_size, pfx_len,
                        kv_type_str.c_str(), bpb, b_per_tok, pref_kb_s, dec_kb_s);
            std::fflush(stdout);

            if (jout.is_open()) {
                jout << "{\"backend\":\"llamacpp-zen4\""
                     << ",\"model\":\"" << json_escape(model_name) << "\""
                     << ",\"model_bytes\":" << model_bytes
                     << ",\"vocab_size\":" << vocab_size
                     << ",\"kv_type\":\"" << kv_type_str << "\""
                     << ",\"file\":\"" << json_escape(label) << "\""
                     << ",\"raw_bytes\":" << raw.size()
                     << ",\"tokens\":" << total_tokens
                     << ",\"bytes_per_token\":" << b_per_tok
                     << ",\"block_size\":" << block_size
                     << ",\"prefix_tokens\":" << pfx_len
                     << ",\"total_bits\":" << total_bits
                     << ",\"bpb\":" << bpb
                     << ",\"prefill_tok_s\":" << ((double)total_tokens / sec)
                     << ",\"prefill_KB_s\":" << pref_kb_s
                     << ",\"decode_tok_s\":" << decode_tok_s
                     << ",\"decode_KB_s\":" << dec_kb_s
                     << ",\"adv_roundtrip_ok\":" << (all_rt_ok ? "true" : "false")
                     << ",\"file_roundtrip_ok\":" << (file_rt_ok ? "true" : "false")
                     << "}\n";
                jout.flush();
            }
        }
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
