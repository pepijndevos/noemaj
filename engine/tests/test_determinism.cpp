#include "det_cdf_rans.hpp"
#include "det_gguf.hpp"
#include "det_math.hpp"
#include "det_model.hpp"
#include "det_sha256.hpp"
#include "det_speculative.hpp"
#include "det_tokenizer.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

using namespace det;

static void require(bool cond, const char * msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

static void test_math_primitives() {
    std::cout << "[1/4] Testing math primitives (declared_exp_q32, rsqrt_exact, fp16_to_fp32, rne_i8)...\n";

    // 1. declared_exp_q32 accuracy & edge cases
    require(declared_exp_q32(0.0f) == 1.0f, "exp(0) == 1");
    require(declared_exp_q32(-104.0f) == 0.0f, "exp(-104) == 0");
    require(std::isinf(declared_exp_q32(89.0f)), "exp(89) == +inf");
    require(std::isnan(declared_exp_q32(NAN)), "exp(NaN) == NaN");

    double max_rel = 0.0;
    for (int i = -850; i <= 850; ++i) {
        const float x = static_cast<float>(i) * 0.1f;
        const float got = declared_exp_q32(x);
        const double ref = std::exp(static_cast<double>(x));
        if (ref > 1e-37) {
            const double rel = std::abs(static_cast<double>(got) - ref) / ref;
            if (rel > max_rel) max_rel = rel;
        }
    }
    require(max_rel < 1e-6, "declared_exp_q32 relative error < 1e-6");

    // 2. rsqrt_exact 0-ULP check
    const float rsqrt_cases[] = {1.0f, 4.0f, 64.0f, 128.0f, 1e-5f, 1e-38f, 1e-42f, 3.14159265f, 1e20f};
    for (float x : rsqrt_cases) {
        const float got = rsqrt_exact(x);
        const float ref = static_cast<float>(1.0 / std::sqrt(static_cast<double>(x)));
        require(f32_to_bits(got) == f32_to_bits(ref), "rsqrt_exact 0-ULP bit match");
    }

    // 3. fp16_to_fp32 check
    require(fp16_to_fp32(0x3C00U) == 1.0f, "fp16 1.0");
    require(fp16_to_fp32(0xBC00U) == -1.0f, "fp16 -1.0");
    require(fp16_to_fp32(0x0001U) == std::ldexp(1.0f, -24), "fp16 min subnormal");
    require(fp16_to_fp32(0x0000U) == 0.0f, "fp16 +0");

    // 4. rne_clamped_i8 tie-to-even & clamping
    require(rne_clamped_i8(0.5f) == 0, "rne(0.5) == 0 (even)");
    require(rne_clamped_i8(1.5f) == 2, "rne(1.5) == 2 (even)");
    require(rne_clamped_i8(2.5f) == 2, "rne(2.5) == 2 (even)");
    require(rne_clamped_i8(-128.0f) == -127, "rne(-128) clamped to -127");
    require(rne_clamped_i8(200.0f) == 127, "rne(200) clamped to 127");

    std::cout << "  PASS (declared_exp_q32 max_rel=" << max_rel << ", rsqrt_exact 0-ULP)\n";
}

static void test_cdf_and_rans() {
    std::cout << "[2/4] Testing 24-bit integer CDF + 256-bucket rANS across 32k/49k/152k vocabs...\n";
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 4.0f);

    for (int32_t V : {32000, 49152, 151936}) {
        std::vector<float> logits(V);
        for (int32_t v = 0; v < V; ++v) logits[v] = dist(rng);

        Cdf24 cdf;
        cdf.build_from_logits(logits.data(), V);
        require(cdf.cdf[0] == 0U && cdf.cdf[V] == CDF_TOTAL, "CDF endpoints exact");
        for (int32_t v = 0; v < V; ++v) {
            require(cdf.freq[v] >= 1U, "freq >= 1");
            require(cdf.cdf[v + 1] - cdf.cdf[v] == cdf.freq[v], "CDF prefix sum consistent");
        }

        // Test 256 tokens encode -> decode round-trip
        std::vector<int32_t> tokens(256);
        std::vector<RansSymbol> syms(256);
        std::uniform_int_distribution<int32_t> tok_dist(0, V - 1);
        for (int i = 0; i < 256; ++i) {
            tokens[i] = tok_dist(rng);
            syms[i] = {cdf.cdf[tokens[i]], cdf.freq[tokens[i]]};
        }

        const auto encoded = Rans24::encode_block(syms);
        Rans24::Decoder dec;
        dec.init(encoded.data(), encoded.size());
        for (int i = 0; i < 256; ++i) {
            const uint32_t slot = dec.peek_slot();
            const int32_t sym = cdf.lookup(slot);
            require(sym == tokens[i], "rANS decoded symbol exact match");
            dec.advance(cdf.cdf[sym], cdf.freq[sym]);
        }
        require(dec.x == Rans24::RANS_L && dec.ptr == dec.end, "rANS final state exact");
    }
    std::cout << "  PASS (all 3 vocab sizes bit-exact)\n";
}

static void test_prefill_eq_decode(const DetModelWeights & weights) {
    std::cout << "[3/4] Testing prefill == decode == irregular chunking (0-bit diff)...\n";
    const int32_t V = weights.cfg.vocab_size;

    // 24 deterministic pseudo-random tokens
    std::vector<int32_t> seq = {
        weights.cfg.bos_id, 504, 2118, 314, 260, 1234, 42, 999,
        17, 8192, 300, 12, 4444, 555, 66, 7777,
        88, 99, 1010, 2020, 3030, 4040, 5050, 6060
    };
    for (auto & t : seq) t = ((t % V) + V) % V;
    const int32_t N = static_cast<int32_t>(seq.size());

    ScalarOracle scalar_oracle(weights, 256, /*use_vnni=*/false);
    ScalarOracle vnni_oracle(weights, 256, /*use_vnni=*/true);

    // Mode A: pure scalar full prefill chunk of N
    std::vector<float> logits_a;
    std::vector<LayerTrace> trace_a;
    scalar_oracle.reset_kv();
    scalar_oracle.forward_chunk(seq.data(), N, 0, logits_a, &trace_a);

    // Mode B: AVX-512 VNNI token-by-token decode (chunk = 1)
    std::vector<float> logits_b(static_cast<size_t>(N) * V);
    std::vector<LayerTrace> trace_b(N);
    vnni_oracle.reset_kv();
    for (int32_t t = 0; t < N; ++t) {
        std::vector<float> step_logits;
        std::vector<LayerTrace> step_trace;
        vnni_oracle.forward_chunk(&seq[t], 1, t, step_logits, &step_trace);
        std::memcpy(logits_b.data() + static_cast<size_t>(t) * V, step_logits.data(), static_cast<size_t>(V) * sizeof(float));
        trace_b[t] = std::move(step_trace[0]);
    }

    // Mode C: AVX-512 VNNI irregular chunks [1, 7, 3, 5, 8]
    const int32_t chunks[] = {1, 7, 3, 5, 8};
    std::vector<float> logits_c(static_cast<size_t>(N) * V);
    std::vector<LayerTrace> trace_c(N);
    vnni_oracle.reset_kv();
    int32_t pos = 0;
    for (int32_t clen : chunks) {
        std::vector<float> chunk_logits;
        std::vector<LayerTrace> chunk_trace;
        vnni_oracle.forward_chunk(seq.data() + pos, clen, pos, chunk_logits, &chunk_trace);
        std::memcpy(logits_c.data() + static_cast<size_t>(pos) * V, chunk_logits.data(),
                    static_cast<size_t>(clen) * V * sizeof(float));
        for (int32_t i = 0; i < clen; ++i) trace_c[pos + i] = std::move(chunk_trace[i]);
        pos += clen;
    }

    for (int32_t t = 0; t < N; ++t) {
        for (int32_t l = 0; l < weights.cfg.n_layers; ++l) {
            require(trace_a[t].layer_sha256[l] == trace_b[t].layer_sha256[l], "scalar prefill == vnni decode layer hash");
            require(trace_a[t].layer_sha256[l] == trace_c[t].layer_sha256[l], "scalar prefill == vnni chunked layer hash");
        }
        require(trace_a[t].logits_sha256 == trace_b[t].logits_sha256, "scalar prefill == vnni decode logits hash");
        require(trace_a[t].logits_sha256 == trace_c[t].logits_sha256, "scalar prefill == vnni chunked logits hash");
        require(trace_a[t].cdf_sha256 == trace_b[t].cdf_sha256, "scalar prefill == vnni decode CDF hash");
        require(trace_a[t].cdf_sha256 == trace_c[t].cdf_sha256, "scalar prefill == vnni chunked CDF hash");
    }

    std::cout << "  PASS (0-bit diff: Scalar == AVX-512 VNNI across all " << N << " tokens x "
              << weights.cfg.n_layers << " layers + logits + 24-bit CDFs)\n";
    std::cout << "  Final token CDF SHA-256: " << trace_a.back().cdf_sha256 << "\n";

    // 4. End-to-end compress (prefill) -> rANS -> decompress (step-by-step decode) round-trip!
    std::cout << "[4/4] Testing end-to-end compress (prefill) -> rANS -> decompress (decode) round-trip...\n";
    std::vector<int32_t> payload(seq.begin() + 1, seq.end()); // tokens to compress after BOS
    const int32_t M = static_cast<int32_t>(payload.size());
    std::vector<RansSymbol> syms(M);
    double nll_bits = 0.0;
    for (int32_t t = 0; t < M; ++t) {
        Cdf24 cdf;
        cdf.build_from_logits(logits_a.data() + static_cast<size_t>(t) * V, V);
        const int32_t target = payload[t];
        syms[t] = {cdf.cdf[target], cdf.freq[target]};
        nll_bits += -std::log2(static_cast<double>(cdf.freq[target]) / static_cast<double>(CDF_TOTAL));
    }
    const auto bitstream = Rans24::encode_block(syms);

    // Decompress purely from bitstream + BOS using VNNI step-by-step decode!
    Rans24::Decoder dec;
    dec.init(bitstream.data(), bitstream.size());
    vnni_oracle.reset_kv();
    int32_t cur_tok = weights.cfg.bos_id;
    std::vector<int32_t> recovered;
    recovered.reserve(M);
    for (int32_t t = 0; t < M; ++t) {
        std::vector<float> step_logits;
        vnni_oracle.forward_chunk(&cur_tok, 1, t, step_logits, nullptr);
        Cdf24 cdf;
        cdf.build_from_logits(step_logits.data(), V);
        const uint32_t slot = dec.peek_slot();
        const int32_t sym = cdf.lookup(slot);
        dec.advance(cdf.cdf[sym], cdf.freq[sym]);
        recovered.push_back(sym);
        cur_tok = sym;
    }
    require(recovered == payload, "End-to-end decompressed token stream matches payload!");
    require(dec.x == Rans24::RANS_L && dec.ptr == dec.end, "End-to-end rANS final state exact!");
    std::cout << "  PASS (" << M << " tokens compressed to " << bitstream.size()
              << " bytes; theoretical=" << (nll_bits / 8.0) << " B)\n";
}

int main(int argc, char ** argv) {
    test_math_primitives();
    test_cdf_and_rans();

    if (argc < 2) {
        std::cout << "No GGUF path provided; skipping model tests.\n";
        return 0;
    }
    const std::string model_path = argv[1];
    std::cout << "Loading " << model_path << " into canonical W8A8...\n";
    auto t0 = std::chrono::steady_clock::now();
    const DetModelWeights weights = load_gguf_w8a8(model_path);
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "  Loaded arch=" << weights.cfg.arch
              << " L=" << weights.cfg.n_layers
              << " D=" << weights.cfg.d_model
              << " V=" << weights.cfg.vocab_size
              << " qk_norm=" << weights.cfg.has_qk_norm
              << " in " << std::chrono::duration<double>(t1 - t0).count() << "s\n";

    test_prefill_eq_decode(weights);

    // Optional 5th check: real-text bpb & rANS round-trip on a whitespace-separated token ID file
    if (argc >= 4) {
        const std::string tok_file = argv[2];
        const size_t raw_bytes = std::stoull(argv[3]);
        std::ifstream ifs(tok_file);
        std::vector<int32_t> toks;
        int32_t id;
        while (ifs >> id) toks.push_back(id);
        require(!toks.empty(), "Token file non-empty");
        std::cout << "[5/5] Real-text bpb & rANS round-trip (" << toks.size()
                  << " tokens, " << raw_bytes << " raw bytes)...\n";

        const int32_t M = static_cast<int32_t>(toks.size());
        const int32_t V = weights.cfg.vocab_size;
        std::vector<int32_t> inp;
        inp.reserve(M);
        inp.push_back(weights.cfg.bos_id);
        for (int32_t i = 0; i + 1 < M; ++i) inp.push_back(toks[i]);

        ScalarOracle oracle(weights, M + 16);
        std::vector<float> logits;
        auto s0 = std::chrono::steady_clock::now();
        oracle.forward_chunk(inp.data(), M, 0, logits, nullptr);
        auto s1 = std::chrono::steady_clock::now();

        std::vector<RansSymbol> syms(M);
        double nll_bits = 0.0;
        for (int32_t t = 0; t < M; ++t) {
            Cdf24 cdf;
            cdf.build_from_logits(logits.data() + static_cast<size_t>(t) * V, V);
            const int32_t target = toks[t];
            syms[t] = {cdf.cdf[target], cdf.freq[target]};
            nll_bits += -std::log2(static_cast<double>(cdf.freq[target]) / static_cast<double>(CDF_TOTAL));
        }
        const auto bitstream = Rans24::encode_block(syms);

        // Verify decode of first 32 tokens (full decode takes same time as prefill in scalar mode)
        Rans24::Decoder dec;
        dec.init(bitstream.data(), bitstream.size());
        oracle.reset_kv();
        int32_t cur = weights.cfg.bos_id;
        const int32_t check_n = std::min<int32_t>(M, 32);
        for (int32_t t = 0; t < check_n; ++t) {
            std::vector<float> step_logits;
            oracle.forward_chunk(&cur, 1, t, step_logits, nullptr);
            Cdf24 cdf;
            cdf.build_from_logits(step_logits.data(), V);
            const int32_t sym = cdf.lookup(dec.peek_slot());
            require(sym == toks[t], "Real-text rANS decode mismatch!");
            dec.advance(cdf.cdf[sym], cdf.freq[sym]);
            cur = sym;
        }
        const double sec = std::chrono::duration<double>(s1 - s0).count();
        const double theo_bpb = nll_bits / static_cast<double>(raw_bytes);
        const double actual_bpb = (static_cast<double>(bitstream.size()) * 8.0) / static_cast<double>(raw_bytes);
        std::printf("  PASS! Theoretical=%.3f bpb | Actual rANS=%.3f bpb (%zu B / %zu B = %.2fx) | scalar %.1f tok/s\n",
                    theo_bpb, actual_bpb, bitstream.size(), raw_bytes,
                    static_cast<double>(raw_bytes) / static_cast<double>(bitstream.size()),
                    static_cast<double>(M) / sec);
    }

    // 5. W4A8 (G=64) Scalar == AVX-512 VNNI parity check
    {
        std::cout << "[5/5] Testing W4A8 (G=64) Scalar == AVX-512 VNNI (0-bit diff)...\n";
        DetModelWeights w4_weights = weights;
        convert_backbone_to_w4a8(w4_weights);
        const int32_t V = w4_weights.cfg.vocab_size;
        std::vector<int32_t> seq = {w4_weights.cfg.bos_id, 504, 2118, 314, 260, 1234, 42, 999};
        for (auto & t : seq) t = ((t % V) + V) % V;
        const int32_t N = static_cast<int32_t>(seq.size());

        ScalarOracle w4_scalar(w4_weights, 64, /*use_vnni=*/false);
        ScalarOracle w4_vnni(w4_weights, 64, /*use_vnni=*/true);
        std::vector<float> la, lb;
        std::vector<LayerTrace> ta, tb;
        w4_scalar.forward_chunk(seq.data(), N, 0, la, &ta);
        w4_vnni.forward_chunk(seq.data(), N, 0, lb, &tb);
        for (int32_t t = 0; t < N; ++t) {
            for (int32_t l = 0; l < w4_weights.cfg.n_layers; ++l) {
                require(ta[t].layer_sha256[l] == tb[t].layer_sha256[l], "W4A8 scalar == vnni layer hash");
            }
            require(ta[t].logits_sha256 == tb[t].logits_sha256, "W4A8 scalar == vnni logits hash");
            require(ta[t].cdf_sha256 == tb[t].cdf_sha256, "W4A8 scalar == vnni CDF hash");
        }
        std::cout << "  PASS (0-bit diff: W4A8 Scalar == AVX-512 VNNI across " << N << " tokens)\n";
    }

    // 6. Real-text tokenizer + rANS + exact speculative decompression regression test
    {
        std::cout << "[6/6] Testing real-text rANS + exact speculative decompression...\n";
        const std::string sample =
            "def deterministic_compress(tokens, model):\n"
            "    # Deterministic lossless compression with exact speculative decompression.\n"
            "    total = 0\n"
            "    for token in tokens:\n"
            "        total += deterministic_compress_step(token, model)\n"
            "    return total\n"
            "\n"
            "def deterministic_decompress(tokens, model):\n"
            "    # Deterministic lossless compression with exact speculative decompression.\n"
            "    total = 0\n"
            "    for token in tokens:\n"
            "        total += deterministic_compress_step(token, model)\n"
            "    return total\n";

        ByteBpeTokenizer tok;
        tok.init(weights.vocab_tokens, weights.bpe_merges);
        const auto toks = tok.encode_bytes(reinterpret_cast<const uint8_t *>(sample.data()), sample.size());
        require(tok.decode_bytes(toks) == sample, "Real-text tokenizer round-trip");

        const int32_t M = static_cast<int32_t>(toks.size());
        const int32_t V = weights.cfg.vocab_size;
        std::vector<int32_t> inp(M);
        inp[0] = weights.cfg.bos_id;
        for (int32_t i = 1; i < M; ++i) inp[i] = toks[i - 1];

        ScalarOracle oracle(weights, M + 32, /*use_vnni=*/true);
        std::vector<float> logits;
        oracle.forward_chunk(inp.data(), M, 0, logits, nullptr);

        std::vector<RansSymbol> syms(M);
        Cdf24 cdf;
        for (int32_t t = 0; t < M; ++t) {
            cdf.build_from_logits(logits.data() + static_cast<size_t>(t) * V, V);
            syms[t] = {cdf.cdf[toks[t]], cdf.freq[toks[t]]};
        }
        const auto bitstream = Rans24::encode_block(syms);
        const std::string bs_hash = Sha256::hash_bytes(bitstream.data(), bitstream.size());

        // Exact speculative decompression
        Rans24::Decoder dec;
        dec.init(bitstream.data(), bitstream.size());
        oracle.reset_kv();
        SuffixCopyProposer prop;
        prop.reset(M);
        std::vector<int32_t> rec;
        rec.reserve(M);
        std::vector<int32_t> draft(7), sinp(8);
        int32_t cur = weights.cfg.bos_id;
        int32_t pos = 0;
        int32_t n_calls = 0;
        int32_t n_accepts = 0;
        while (pos < M) {
            const int32_t k = prop.propose(draft.data(), std::min<int32_t>(7, M - pos - 1));
            sinp[0] = cur;
            for (int32_t j = 0; j < k; ++j) sinp[j + 1] = draft[j];
            std::vector<float> sl;
            oracle.forward_chunk(sinp.data(), k + 1, pos, sl, nullptr);
            ++n_calls;
            for (int32_t j = 0; j <= k; ++j) {
                cdf.build_from_logits(sl.data() + static_cast<size_t>(j) * V, V);
                const int32_t sym = cdf.lookup(dec.peek_slot());
                dec.advance(cdf.cdf[sym], cdf.freq[sym]);
                rec.push_back(sym);
                prop.push(sym);
                cur = sym;
                ++pos;
                if (j < k) {
                    if (sym == draft[j]) ++n_accepts;
                    else break;
                }
            }
        }
        require(rec == toks, "Speculative decompressed tokens exact match");
        require(dec.x == Rans24::RANS_L && dec.ptr == dec.end, "Speculative rANS final state");
        require(n_accepts > 0, "Speculative proposer achieved accepts on repetitive real text");
        std::cout << "  PASS (" << sample.size() << " B -> " << bitstream.size()
                  << " B, sha256=" << bs_hash.substr(0, 16) << "..., "
                  << M << " toks in " << n_calls << " calls, " << n_accepts << " spec accepts)\n";
    }

    std::cout << "ALL DETERMINISM TESTS PASSED.\n";
    return 0;
}
