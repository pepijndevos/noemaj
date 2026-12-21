# Roadmap and Future Work

Status as of 2026-12-18. Items marked [x] are done and verified.

## Done
- [x] Part 0 CPU survey (`survey/`, `results/part0_cpu_summary.md`)
- [x] Locked numerical spec (`engine/SPEC.md`): Hybrid Option A+, W8A8, Q8 KV, 24-bit CDF (256-chunk tree sum), rANS
- [x] Scalar oracle + AVX-512 VNNI backend (0-bit diff), including batched prefill GEMM, AVX-512 causal attention, batched multi-block CPU decode, and vectorized AVX-512 VNNI W4A8
- [x] NVIDIA CUDA (sm_75, Turing INT8 Tensor Core WMMA + fused kernels + batched prefill + zero-scratch CDF + CUDA Graphs) and AMD HIP (gfx1102, fused kernels + batched prefill + zero-scratch CDF + HIP Graphs) backends (0-bit diff vs CPU, identical archives)
- [x] `detzip` CLI (compress / decompress / verify), `.detz` container, raw-byte BPE tokenizer

## Known gaps / caveats
- Binary/ELF input is badly served by text LLMs (SmolLM2 expands it). Needs a typed-block router.
- SmolLM2 vocab lacks 6 control bytes; handled by an 0x1B escape in the tokenizer.
- W4A8 has no GPU path yet (CPU now has a vectorized AVX-512 VNNI W4A8 kernel).
- Tokenizer pre-split is a hand-written approximation of the Qwen2/SmolLM regex; only the encoder uses it,
  so the format is unaffected, but ratios depend on it.
- Test token-ID fixtures in `test_determinism.cpp` are arbitrary; add a real-text regression hash.

## Next steps (priority order)
1. Typed-block router: text/code/JSON -> detzip, ELF/binary/high-entropy -> xz/zstd (+ x86 BCJ filter).
2. `preflate-rs` DEFLATE unwrapping (zip/gzip/docx/pdf) and Rust CLI/container wrapper.
3. GPU speed: Turing INT8 tensor cores (mma.sync m8n8k16), CUDA/HIP graphs, parallel CDF lookup.
4. Exact speculative decompression (suffix-automaton / copy proposers) for single-stream use.
5. W4A8 vectorized CPU kernel (L3-resident) and GPU kernels; KL-guided mixed precision (lookatmyquant, GSQ/RCO).
6. Online context mixing (n-gram/LZP + integer logit mixer) with batch-catchup confidence skipping.
7. Larger evaluation: full-size corpus files, enwik8-style comparisons against cmix/nncp/ts_zip.
8. Float-free attention variant (detllm-style fused integer attention) as a benchmark branch.

## Side quests (see notes-fpga-tiny.md)
- Gowin FPGA target: weights compiled into logic, LUT-based integer multiplies, tiny model.
- Train a tiny byte-level model locally (nanoGPT/modded-nanogpt style, QAT, forward-KL distillation).
- Tiny x86-64 machine-code predictor trained on local pacman/.so data + BCJ filter.
- Looped transformer self-drafting as a diagonal wavefront pipeline (B = L loop-staggered tokens).
