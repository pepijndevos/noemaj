# Roadmap — Noemaj: compresia din tei

Status as of **2026-12-21**. Items marked `[x]` are implemented and verified.

---

## Done
- [x] **Model & quantization survey** ([benchmarks/results/model_survey.md](benchmarks/results/model_survey.md)) across post-cutoff English, Dutch, source code, and logs/JSON.
- [x] **Locked numerical spec** ([docs/SPEC.md](docs/SPEC.md)): exact `int32` matmuls + pure-integer nonlinearities, W8A8 & W4A8 (`G=64`), Q8 KV cache, 24-bit CDF (256-chunk tree sum), 256-bucket rANS.
- [x] **CPU backends (0-bit diff):** Scalar oracle + AVX-512 VNNI (batched prefill GEMM, AVX-512 causal attention, batched multi-block CPU decode, register-blocked zero-alloc AVX-512 VNNI W4A8).
- [x] **GPU backends (0-bit diff vs CPU, identical archives):**
  - NVIDIA CUDA (`sm_75`): Turing INT8 Tensor Core WMMA, `int4` vectorized kernels, batched prefill, parallel Hillis-Steele zero-scratch CDF, pinned host staging, CUDA Graphs, W4A8 kernels.
  - AMD HIP (`gfx1102`): `64x64`/`64x32` `int4` tiled `sdot4` GEMM, fused kernels, batched prefill, parallel zero-scratch CDF, HIP Graphs, W4A8 kernels.
- [x] **Exact speculative decompression** ([engine/include/det_speculative.hpp](engine/include/det_speculative.hpp)): L1-resident 2/3/4-gram suffix-copy proposer + zero-logit-transfer GPU verification (`spec_verify_prefill` / `spec_resolve_slot`), up to **1.91×** faster single-stream GPU decode on logs/JSON with 0-bit diff.
- [x] **Prototype `detzip` CLI & `.detz` container:** `compress` / `decompress` / `verify`, `--w4`, `--spec-k`, `--cuda`, `--hip`, raw-byte BPE tokenizer, and cross-backend parity tests.

---

## Known Gaps & Caveats
- **Binary / ELF input:** Text-only LLMs expand raw machine code (`SmolLM2-135M` gets ~7.39 bpb on `/usr/bin/zstd` vs `xz -9`'s 3.08 bpb). Rather than adding a classical block router, we plan to solve this by training binary-capable / byte-level models.
- **SmolLM2 control-byte escape:** SmolLM2's vocabulary omits 6 control bytes, currently handled via an implicit `0x1B` escape in [det_tokenizer.hpp](engine/include/det_tokenizer.hpp). This should become explicit in the container header or disappear with byte-complete vocabs.
- **Tokenizer pre-split:** The encoder uses a hand-written approximation of the Qwen2/SmolLM regex. The decoder never runs it (so format compatibility is unaffected), but compression ratios depend on it.

---

## Next Steps (Priority Order)

1. **Unified C++20 `detzip` CLI & Container UX**
   - Single binary with runtime backend selection (`--backend auto|cuda|hip|cpu`) and runtime CPU ISA dispatch (AVX-512 VNNI / AVX2 / scalar fallback instead of hardcoded `-mavx512vnni`).
   - Self-describing `.detz` header: record model identifier, quant mode (`w8`/`w4`), and feature flags alongside `model_sha256` so decompression does not require remembering flags.
   - Streaming I/O (`stdin`/`stdout`, chunked reads without loading whole files into RAM), `Q4_K_M` GGUF loading, progress output, and complete `--help`.

2. **DEFLATE Unwrapping via `preflate-rs` C API**
   - Call Microsoft's actively maintained `preflate-rs` through its C ABI (`dll/`) as an optional shared library from C++20.
   - Unwrap DEFLATE-wrapped containers (zip, gzip, docx, pdf, zlib) into plaintext + compact reconstruction metadata, compress the plaintext with the neural engine, and reconstruct the bit-exact original container on decode.

3. **Performance & Mixed-Precision Optimization**
   - **KL-guided mixed precision** (`lookatmyquant` / GSQ + RCO) on top of the W4A8/W8A8 CPU+GPU kernels, including frequency-bucketed `lm_head` quantization (currently `lm_head` stays W8A8 even under `--w4`).
   - CPU/GPU hot-path optimizations: overlapping rANS & host staging with GPU batches, larger batched decode, and eliminating remaining launch/copy overheads.

4. **Online Context Mixing & Confidence Skipping**
   - Deterministic integer n-gram / LZP predictor mixed with LLM logits, plus batch-catchup confidence skipping (skipping LLM forward passes when the local predictor is confident, reducing compute while improving ratio on repetitive data).

5. **Binary-Capable & Custom Tiny Model Training**
   - Train byte-level (`V=256`) or byte-complete small models (1M–15M+ params) locally on mixed text, source code, and x86-64 ELF machine code (`.text` sections from system `.so`/package corpora, held-out packages for uncontaminated testing).
   - Techniques: `modded-nanogpt` recipes (Muon, QK-Norm, ReLU²/SwiGLU, weight-tied/looped layers), direct **1.58-bit / 2-bit / 4-bit QAT** so models are born hardware-native, and **forward-KL distillation** from `Qwen3-0.6B-Base` / `TinyLlama-1.1B` ($D_{\text{KL}}(P_{\text{teacher}} \| P_{\text{student}})$ directly minimizes excess bits/byte).
   - Explore invertible x86 BCJ pre-filtering (relative → absolute branch offsets) so the neural model focuses on instruction grammar, and nano-scale **Engram tables** (hashed n-gram embedding lookups for fixed opcode/prologue patterns) or **nano MoE**.

6. **Full-Scale SOTA Evaluation**
   - Full-corpus and `enwik8`/`enwik9` head-to-head benchmarks across CPU, NVIDIA CUDA, and AMD HIP against `zstd`, `xz`, `brotli`, `cmix`, `nncp`, and `ts_zip`, tracked in [benchmarks/results/](benchmarks/results/).

7. **Float-Free Attention Variant**
   - Benchmark a `detllm`-style fused integer attention profile as an optional predictor profile.

---

## Path to File Format Stability (v1.0)

`.detz` is currently **experimental (v0)**. Because a 1-bit change in `context → uint32_t cdf[V]` makes an archive undecodable, we will keep the format fluid through **Next Steps #1–#4** and freeze **v1.0** once the following gates are met:

1. **Predictor pipeline settled:** Canonical quantization formats (W8A8 / W4A8 / mixed-precision `lm_head`), online context mixing / confidence skipping (if included in v1), and `preflate` container framing are finalized.
2. **Explicit layered versioning:** The `.detz` header cleanly separates `container_version`, `predictor_profile_id` (allowing future profiles like float-free attention without breaking v1), `transform_flags` (e.g., preflate, escape rules), and `model_sha256`.
3. **Spec matches implementation 1:1:** [docs/SPEC.md](docs/SPEC.md) fully specifies every active v1 operation (weights, activations, attention, CDF, rANS, mixer, container).
4. **Frozen golden test vectors:** Checked-in `.detz` archives and per-layer/CDF SHA-256 hashes verified across multiple compilers (GCC + Clang), CPU ISAs (x86 + ARM when available), and GPU vendors (NVIDIA + AMD), backed by an automated check that no vendor `libm` or implicit FMA contraction enters deterministic translation units.

*(Optimizations that do **not** change `cdf[V]`—new kernels, backends, speculative decompression drafters, and encoder-side tokenization—remain free to evolve after v1.0 without breaking compatibility.)*

---

## Hardware & Research Side Quests

### Gowin FPGA Target
- Open-source toolchain (`Yosys` + `nextpnr-himbaechel` / `Apicula`) targeting Tang Primer 25K / Tang Mega 138K.
- Compile a tiny **200K–3M parameter** byte-level (`V=256`) or tiny-vocab (`V=512..2048`) predictor directly into on-chip BSRAM + LUT-ROMs + constant-folded adder trees (with optional external PSRAM/SDRAM/DDR3).
- At 1.58-bit ternary (`{-1, 0, +1}`) or 2-bit weights, constant-coefficient matvecs eliminate DSP multipliers entirely (LUT4/carry-chain adder trees or `T-MAC`-style 4-weight LUTs), paired with an on-chip streaming 16/24-bit rANS coder (`< 0.005 bpb` floor overhead at `V=256`).
- Architecture candidates: **looped Transformer** (1–2 unique blocks looped 4–8×) or **tiny RWKV** (`L3TC`-style constant recurrent state, zero KV RAM).

### Branch-Predicted Diagonal Wavefront Pipelining
- On an $L$-loop weight-shared Transformer, run single-stream (`B=1`) decompression like a branch-predicted CPU pipeline: early-exit at loop 1 drafts $\hat{x}_t$ (zero extra weights), and steady-state runs a `B = L` batched GEMM advancing $L$ consecutive tokens at staggered loop depths simultaneously.
- Because per-loop KV caches at loop $l$ only depend on positions $0..t$ already written on the previous cycle, there is no data hazard—hits amortize weight bandwidth by $L\times$ with zero bitstream change, and mispredicts flush speculative KV slots cleanly.

### Exploratory: Generative / Diffusion Image Compression
- Store only the residual/surprise a deterministic diffusion or flow prior cannot predict (e.g., coarse base + adaptive quadtree residuals or vision-token compression), requiring the same bit-exact integer determinism for sampling.
