# Roadmap and Future Work

Status as of 2026-12-21. Items marked [x] are done and verified.

## Done
- [x] Part 0 CPU survey (`survey/`, `results/part0_cpu_summary.md`)
- [x] Locked numerical spec (`engine/SPEC.md`): Hybrid Option A+, W8A8, Q8 KV, 24-bit CDF (256-chunk tree sum), rANS
- [x] Scalar oracle + AVX-512 VNNI backend (0-bit diff), including batched prefill GEMM, AVX-512 causal attention, batched multi-block CPU decode, and register-blocked zero-alloc AVX-512 VNNI W4A8
- [x] NVIDIA CUDA (sm_75, Turing INT8 Tensor Core WMMA + `int4` vectorized kernels + batched prefill + parallel Hillis-Steele zero-scratch CDF + pinned host staging + CUDA Graphs + W4A8 kernels) and AMD HIP (gfx1102, `64x64`/`64x32` `int4` tiled sdot4 GEMM + fused kernels + batched prefill + parallel zero-scratch CDF + HIP Graphs + W4A8 kernels) backends (0-bit diff vs CPU, identical archives)
- [x] Exact speculative decompression (`det_speculative.hpp`, L1-resident 2/3/4-gram suffix copy proposer + zero-logit-transfer GPU verification via `spec_verify_prefill`/`spec_resolve_slot`, up to 1.91x faster single-stream GPU decode on logs/JSON with 0-bit diff)
- [x] `detzip` CLI (compress / decompress / verify, `--w4`, `--spec-k`, `--cuda`, `--hip`), `.detz` container, raw-byte BPE tokenizer, real-text regression hash in `test_determinism.cpp`

## Known gaps / caveats
- Binary/ELF input is badly served by text LLMs (SmolLM2 expands it). Needs a typed-block router.
- SmolLM2 vocab lacks 6 control bytes; handled by an 0x1B escape in the tokenizer.
- Tokenizer pre-split is a hand-written approximation of the Qwen2/SmolLM regex; only the encoder uses it,
  so the format is unaffected, but ratios depend on it.

## Next steps (priority order)
1. Typed-block router: text/code/JSON -> detzip, ELF/binary/high-entropy -> xz/zstd (+ x86 BCJ filter).
2. `preflate-rs` DEFLATE unwrapping (zip/gzip/docx/pdf) and Rust CLI/container wrapper.
3. KL-guided mixed precision (lookatmyquant, GSQ/RCO) on top of the W4A8/W8A8 CPU+GPU kernels.
4. Online context mixing (n-gram/LZP + integer logit mixer) with batch-catchup confidence skipping.
5. Larger evaluation: full-size corpus files, enwik8-style comparisons against cmix/nncp/ts_zip.
6. Float-free attention variant (detllm-style fused integer attention) as a benchmark branch.

## Side quests (see notes-fpga-tiny.md)
- Gowin FPGA target: weights compiled into logic, LUT-based integer multiplies, tiny model.
- Train a tiny byte-level model locally (nanoGPT/modded-nanogpt style, QAT, forward-KL distillation).
- Tiny x86-64 machine-code predictor trained on local pacman/.so data + BCJ filter.
- Looped transformer self-drafting as a diagonal wavefront pipeline (B = L loop-staggered tokens).
