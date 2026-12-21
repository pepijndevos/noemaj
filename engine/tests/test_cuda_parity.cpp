#include "det_cdf_rans.hpp"
#include "det_cuda.hpp"
#include "det_gguf.hpp"
#include "det_model.hpp"
#include "det_sha256.hpp"
#include "det_speculative.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace det;

static void require(bool cond, const char * msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "Usage: test_cuda_parity <model.gguf>\n";
        return 1;
    }
    const std::string model_path = argv[1];
    std::cout << "Loading " << model_path << " into canonical W8A8...\n";
    const DetModelWeights weights = load_gguf_w8a8(model_path);
    const int32_t V = weights.cfg.vocab_size;

    std::vector<int32_t> seq = {
        weights.cfg.bos_id, 504, 2118, 314, 260, 1234, 42, 999,
        17, 8192, 300, 12, 4444, 555, 66, 7777,
        88, 99, 1010, 2020, 3030, 4040, 5050, 6060
    };
    for (auto & t : seq) t = ((t % V) + V) % V;
    const int32_t N = static_cast<int32_t>(seq.size());

    // 1. CPU Scalar reference
    ScalarOracle cpu(weights, 256, /*use_vnni=*/false);
    std::vector<float> cpu_logits;
    std::vector<LayerTrace> cpu_trace;
    cpu.forward_chunk(seq.data(), N, 0, cpu_logits, &cpu_trace);

    // 2. RTX 5000 CUDA at B=1 AND B=8 (batch-invariance + CPU==GPU 0-bit diff!)
    CudaEngine gpu(weights, /*max_batch=*/8, /*max_ctx=*/256);

    for (int32_t B : {1, 8}) {
        gpu.reset_kv();
        std::vector<int32_t> step_toks(B);
        std::vector<float> gpu_logits;
        for (int32_t t = 0; t < N; ++t) {
            for (int32_t b = 0; b < B; ++b) {
                step_toks[b] = (b == 0) ? seq[t] : ((seq[t] + 137 * b) % V);
            }
            LayerTrace gt;
            gpu.forward_step_batch(step_toks.data(), B, t, gpu_logits, &gt);
            for (int32_t l = 0; l < weights.cfg.n_layers; ++l) {
                if (gt.layer_sha256[l] != cpu_trace[t].layer_sha256[l]) {
                    std::cerr << "MISMATCH at B=" << B << " token=" << t << " layer=" << l
                              << "\n  CPU: " << cpu_trace[t].layer_sha256[l]
                              << "\n  GPU: " << gt.layer_sha256[l] << "\n";
                    return 1;
                }
            }
            if (gt.logits_sha256 != cpu_trace[t].logits_sha256) {
                std::cerr << "LOGITS MISMATCH at B=" << B << " token=" << t << "\n";
                return 1;
            }
            if (gt.cdf_sha256 != cpu_trace[t].cdf_sha256) {
                std::cerr << "CDF MISMATCH at B=" << B << " token=" << t << "\n";
                return 1;
            }
        }
        std::cout << "  PASS (0-bit diff: CPU Scalar == RTX 5000 CUDA at B=" << B
                  << " across all " << N << " tokens x " << weights.cfg.n_layers << " layers + logits + CDF)\n";
    }
    std::cout << "  Verified CDF SHA-256: " << cpu_trace.back().cdf_sha256 << "\n";

    // 3. Cross-hardware compress on RTX 5000 CUDA (GPU-side CDF) -> decompress on CPU Scalar!
    std::vector<int32_t> payload(seq.begin() + 1, seq.end());
    const int32_t M = static_cast<int32_t>(payload.size());
    std::vector<RansSymbol> gpu_syms(M);
    gpu.reset_kv();
    for (int32_t t = 0; t < M; ++t) {
        const int32_t inp = seq[t];
        const int32_t tgt = payload[t];
        gpu.compress_step_batch(&inp, &tgt, 1, t, &gpu_syms[t]);
    }
    const auto gpu_bitstream = Rans24::encode_block(gpu_syms);

    // Decompress GPU-created bitstream on CPU Scalar!
    {
        Rans24::Decoder dec;
        dec.init(gpu_bitstream.data(), gpu_bitstream.size());
        cpu.reset_kv();
        int32_t cur = weights.cfg.bos_id;
        std::vector<int32_t> rec(M);
        for (int32_t t = 0; t < M; ++t) {
            std::vector<float> sl;
            cpu.forward_chunk(&cur, 1, t, sl, nullptr);
            Cdf24 cdf;
            cdf.build_from_logits(sl.data(), V);
            const int32_t sym = cdf.lookup(dec.peek_slot());
            dec.advance(cdf.cdf[sym], cdf.freq[sym]);
            rec[t] = sym;
            cur = sym;
        }
        require(rec == payload, "GPU-compressed -> CPU-decompressed exact match");
        require(dec.x == Rans24::RANS_L && dec.ptr == dec.end, "GPU->CPU rANS final state");
    }

    // 4. Decompress GPU-created bitstream on RTX 5000 CUDA (GPU-side CDF lookup)!
    {
        Rans24::Decoder dec;
        dec.init(gpu_bitstream.data(), gpu_bitstream.size());
        gpu.reset_kv();
        int32_t cur = weights.cfg.bos_id;
        std::vector<int32_t> rec(M);
        for (int32_t t = 0; t < M; ++t) {
            const uint32_t slot = dec.peek_slot();
            int32_t sym = 0;
            RansSymbol rs{};
            gpu.decompress_step_batch(&cur, &slot, 1, t, &sym, &rs);
            dec.advance(rs.low, rs.freq);
            rec[t] = sym;
            cur = sym;
        }
        require(rec == payload, "GPU-compressed -> GPU-decompressed exact match");
        require(dec.x == Rans24::RANS_L && dec.ptr == dec.end, "GPU->GPU rANS final state");
    }

    std::cout << "  PASS (Cross-hardware RTX 5000 CUDA <-> CPU Scalar rANS round-trip 100% bit-exact!)\n";

    // 5. W4A8 (G=64) GPU parity check at B=1 (dp4a) and B=8 (tiled)
    {
        DetModelWeights w4 = weights;
        convert_backbone_to_w4a8(w4);
        ScalarOracle cpu_w4(w4, 256, /*use_vnni=*/false);
        std::vector<float> cpu_w4_logits;
        std::vector<LayerTrace> cpu_w4_trace;
        cpu_w4.forward_chunk(seq.data(), 8, 0, cpu_w4_logits, &cpu_w4_trace);

        CudaEngine gpu_w4(w4, /*max_batch=*/8, /*max_ctx=*/256);
        for (int32_t B : {1, 8}) {
            gpu_w4.reset_kv();
            std::vector<int32_t> step_toks(B);
            std::vector<float> gpu_logits;
            for (int32_t t = 0; t < 8; ++t) {
                for (int32_t b = 0; b < B; ++b) {
                    step_toks[b] = (b == 0) ? seq[t] : ((seq[t] + 137 * b) % V);
                }
                LayerTrace gt;
                gpu_w4.forward_step_batch(step_toks.data(), B, t, gpu_logits, &gt);
                for (int32_t l = 0; l < w4.cfg.n_layers; ++l) {
                    require(gt.layer_sha256[l] == cpu_w4_trace[t].layer_sha256[l], "W4A8 CUDA layer hash mismatch");
                }
                require(gt.logits_sha256 == cpu_w4_trace[t].logits_sha256, "W4A8 CUDA logits hash mismatch");
                require(gt.cdf_sha256 == cpu_w4_trace[t].cdf_sha256, "W4A8 CUDA CDF hash mismatch");
            }
            std::cout << "  PASS (0-bit diff: W4A8 CPU Scalar == RTX 5000 CUDA at B=" << B << ")\n";
        }
    }

    // 6. GPU Exact Speculative Decompression parity check (repetitive sequence)
    {
        std::vector<int32_t> rseq = {
            weights.cfg.bos_id, 100, 200, 300, 400, 500, 600, 700, 800,
            100, 200, 300, 400, 500, 600, 700, 800,
            100, 200, 300, 400, 999, 600, 700, 800
        };
        for (auto & t : rseq) t = ((t % V) + V) % V;
        const int32_t RM = static_cast<int32_t>(rseq.size()) - 1;
        std::vector<int32_t> rpay(rseq.begin() + 1, rseq.end());
        std::vector<RansSymbol> rsyms(RM);
        gpu.reset_kv();
        gpu.compress_chunk_batch(rseq.data(), rpay.data(), 1, 0, RM, rsyms.data());
        const auto rbs = Rans24::encode_block(rsyms);

        Rans24::Decoder dec;
        dec.init(rbs.data(), rbs.size());
        gpu.reset_kv();
        SuffixCopyProposer prop;
        prop.reset(RM);
        std::vector<int32_t> rec;
        std::vector<int32_t> draft(7), sinp(8);
        std::vector<RansSymbol> drs(7);
        int32_t cur = weights.cfg.bos_id;
        int32_t pos = 0;
        int32_t accepts = 0;
        while (pos < RM) {
            const int32_t k = prop.propose(draft.data(), std::min<int32_t>(7, RM - pos - 1));
            if (k == 0) {
                const uint32_t slot = dec.peek_slot();
                int32_t sym = 0;
                RansSymbol rs{};
                gpu.decompress_step_batch(&cur, &slot, 1, pos, &sym, &rs);
                dec.advance(rs.low, rs.freq);
                rec.push_back(sym);
                prop.push(sym);
                cur = sym;
                ++pos;
                continue;
            }
            sinp[0] = cur;
            for (int32_t j = 0; j < k; ++j) sinp[j + 1] = draft[j];
            gpu.spec_verify_prefill(sinp.data(), draft.data(), k, pos, drs.data());
            int32_t j_miss = k;
            for (int32_t j = 0; j < k; ++j) {
                const uint32_t slot = dec.peek_slot();
                if (slot >= drs[j].low && slot < drs[j].low + drs[j].freq) {
                    dec.advance(drs[j].low, drs[j].freq);
                    rec.push_back(draft[j]);
                    prop.push(draft[j]);
                    cur = draft[j];
                    ++pos;
                    ++accepts;
                } else {
                    j_miss = j;
                    break;
                }
            }
            const uint32_t slot = dec.peek_slot();
            int32_t sym = 0;
            RansSymbol rs{};
            gpu.spec_resolve_slot(j_miss, slot, &sym, &rs);
            dec.advance(rs.low, rs.freq);
            rec.push_back(sym);
            prop.push(sym);
            cur = sym;
            ++pos;
        }
        require(rec == rpay, "CUDA speculative decompression exact match");
        require(dec.x == Rans24::RANS_L && dec.ptr == dec.end, "CUDA speculative rANS final state");
        require(accepts > 0, "CUDA speculative accepts > 0");
        std::cout << "  PASS (CUDA exact speculative decompression: " << RM << " toks, " << accepts << " spec accepts)\n";
    }
    return 0;
}
