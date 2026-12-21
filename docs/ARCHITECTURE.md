# Architecture & Design Choices

**Noemaj** is a lossless compressor that uses a small pretrained language model as its probability predictor, paired with a cross-hardware bit-exact inference engine and a 24-bit rANS entropy coder.

This document explains the landscape of neural lossless compression, why cross-hardware determinism is the central systems problem, and the design decisions behind Noemaj. For the exact bit-level numerical specification, see [SPEC.md](SPEC.md).

---

## 1. The Field: Neural Lossless Compression

By Shannon's source coding theorem, any probability model $P(x_t \mid x_{<t})$ paired with an arithmetic or ANS coder compresses a byte stream to approximately its cross-entropy:

$$\text{bits per byte (bpb)} \approx \frac{1}{|B|} \sum_t -\log_2 P(x_t \mid x_{<t}) + \text{coder overhead}$$

Classical compressors (`zstd`, `xz`, `brotli`) rely on LZ77 match finding and local statistical tables. They run at tens to hundreds of MB/s, but plateau around **2.0–2.6 bpb** on natural language and source code because they have no world knowledge or long-range semantic prior.

Small pretrained LLMs (135M–1B parameters) routinely achieve **0.75–1.3 bpb** on unseen text and source code—cutting compressed sizes by **2×–3×** relative to `brotli -11` and `xz -9`—at the cost of much higher compute per byte (~$10^5$–$10^8$ ops/byte vs tens of ops/byte for LZ coders).

### Related Systems

| System | Model | Entropy Coder | Determinism | Speed (reported) | Ratio (bpb) |
|---|---|---|---|---|---|
| **`ts_zip`** (Bellard, 2024) | RWKV 169M v4 (8-bit weights, BF16) | Arithmetic coder | Cross-CPU/GPU/thread (closed-source; method unpublished) | Up to ~1 MB/s (RTX 4090) | `enwik9` 1.084, `enwik8` 1.106 |
| **`nncp`** (Bellard) | Transformer-XL / LSTM (online-trained) | Arithmetic coder | Cross-CPU/OS on CPU backend only | ~2.8 days / GB decode | `enwik9` 0.854 |
| **`Nacrith`** (2026) | SmolLM2-135M + n-gram (1–4) + adaptive bias | 32-bit AC, 24-bit CDF | Identical HW/SW only (`llama.cpp`) | ~20–30 tok/s/worker + 30–70% confidence skip | `enwik8` 0.939, `alice29` 0.918 |
| **`L3TC`** (AAAI 2025) | RWKV 200K–3.2M | Entropy coder | Not specified | Up to 1.30 MB/s (mobile) | ~48% bit saving vs `gzip` |
| **`FineZip`** (2024) | LLM + per-file LoRA | Rank-based | Not specified | 54× faster than LLMZip | ~50% vs classical |
| **`LLMZip`** (2023) | LLaMA-7B (512-tok window) | Rank+zlib / AC | Not specified | ~9.5 days (benchmark corpus) | `text8` 0.69 (AC) / 1.05 (rank) |
| **Noemaj** (this project) | Llama / Qwen3 GQA (SmolLM2-135M, Qwen3-0.6B-Base, …) | 24-bit CDF + 256-bucket rANS | **Open-spec 0-bit diff:** Scalar CPU == AVX-512 VNNI == NVIDIA CUDA == AMD HIP, plus `prefill == decode == any batch` | Multi-backend batched + up to 1.91× exact spec decode | Post-cutoff mean: **0.956** (Qwen3-0.6B-Base), **1.282** (SmolLM2-135M) |

---

## 2. The Core Constraint: Determinism *Is* the File Format

In an LLM-based compressor, **compression runs as prefill** (parallel across all tokens in a block) and **decompression runs as decode** (autoregressive, one token at a time). If a single probability bucket in `cdf[V]` differs by 1 part in $2^{24}$ between encoder and decoder, the rANS state diverges and every subsequent byte is garbage.

Standard GPU/CPU inference engines (`llama.cpp`, `vLLM`, `PyTorch`) cannot guarantee cross-hardware bit-exactness because of seven distinct sources of drift:

1. **Non-associative floating-point reduction order:** split-K GEMMs, warp shuffles, SIMD lane widths, and thread counts reassociate FP32 sums.
2. **Batch invariance:** serving kernels choose different tilings for batch size $B=1$ (decode) vs $B=N$ (prefill).
3. **Implicit FMA contraction:** `a*b + c` rounds once when fused and twice when unfused depending on compiler flags and ISA.
4. **Transcendentals:** `expf`, `logf`, `sqrtf`, `rsqrtf` vary by 1–4 ULPs across `glibc`, `musl`, MSVC, CUDA `__expf`, and AMD `v_exp_f32`.
5. **Subnormals / FTZ:** flush-to-zero modes differ across CPUs, GPUs, and runtime states.
6. **Tensor core internal rounding:** FP16/BF16/FP8 MMA instructions have vendor- and generation-specific internal accumulation widths.
7. **FlashAttention tiling:** online softmax rescaling reorders sums across key tiles differently in prefill vs decode.

---

## 3. Noemaj's Design Choices

### 3.1 Hybrid Integer / Specified-Float Arithmetic
Instead of fighting float non-associativity in matrix multiplications or taking the accuracy/complexity hit of all-fixed-point activations everywhere, Noemaj combines exact integer matrix multiplications with strictly specified, `libm`-free glue:

- **Exact integer matmuls:** weights are canonical symmetric `int8_t` in `[-127, +127]` (excluding `-128` so signed negation and x86 VNNI `+128` bias subtraction never overflow) or per-group `G=64` symmetric `int4` (`[-7, +7]`). Activations are dynamically quantized per token to `int8_t[-127, +127]`. Accumulation is exact `int32_t`, which is strictly associative regardless of tiling, SIMD width, or tensor-core layout (`vpdpbusd` on AVX-512 VNNI, Turing INT8 `wmma` on CUDA `sm_75`, `sdot4` on AMD RDNA 3 `gfx1102`).
- **Zero-`libm`, pure-integer nonlinearities:** `declared_exp_q32` (Q32 range reduction + 64-bit integer Horner polynomial + direct IEEE-754 bit synthesis), 0-ULP `rsqrt_exact` via integer-dyadic bisection, two-branch SwiGLU, and `int16` Q14 RoPE tables. All vendor `libm` and GPU SFU calls are banned, and compilers run with `-ffp-contract=off` / `--fmad=false -ftz=false`.

### 3.2 Pure Transformer, Q8 KV Cache, and Independent Blocks
- **Why pure Transformers (Llama / Qwen3 GQA) first:** In recurrent / linear-attention models (RWKV, Mamba, hybrid DeltaNet), chunkwise-parallel prefill and step-by-step recurrent decode are algebraically equivalent in $\mathbb{R}$ but not bit-identical in finite precision. Pure Transformers allow fast batched prefill on encode while guaranteeing `prefill == decode`, and make KV rollback for speculative decompression trivial.
- **Independent 1024-token blocks:** Our block-size sweep ([model_survey.md](../benchmarks/results/model_survey.md)) showed that 1024–2048 tokens sits near the bpb knee. At 1024 tokens, exact ascending-order causal attention is cheap, completely immune to FlashAttention tiling drift, and enables embarrassingly parallel multi-block compression and batched multi-block decompression.
- **Unified `Q8_0` KV cache:** Both prefill and decode read K and V exclusively through the quantized KV cache (`≤ 0.001 bpb` impact), enforcing exact parity between encode and decode.

### 3.3 24-Bit Integer CDF & 256-Bucket rANS
- Logits are converted to `uint32_t freq[V]` summing to `1 << 24` (`16,777,216`) using a fixed **256-chunk deterministic tree sum** (which maps cleanly to parallel GPU reductions with 0-bit diff against CPU).
- Every symbol gets `freq[v] >= 1` (`< 0.01 bits/token` floor overhead on 49k vocab), with the rounding remainder assigned deterministically to the lowest-index `argmax`.
- 256 coarse buckets give $O(1)$ coarse jump + short binary search on decode; on GPU, CDF construction and symbol lookup run on-device so only `(sym, low, freq)` (12 bytes/step) crosses PCIe instead of full logit vectors.

### 3.4 Exact Speculative Decompression (Zero Format Change)
Single-stream (`B=1`) decompression of small files cannot saturate GPU compute through block batching. Noemaj solves this with **exact speculative decompression** ([det_speculative.hpp](../engine/include/det_speculative.hpp)):
- An L1-resident 2/3/4-gram suffix-copy proposer drafts up to $K$ tokens from already-decoded history in $O(1)$ time.
- The target model runs a single $(K+1)$-token prefill pass in VRAM and checks each draft token's `(low, freq)` directly against the rANS stream—accepting all matching tokens and getting the first mismatch (or bonus) token for free.
- Because `prefill == decode` is bit-exact, the bitstream is **100% unchanged**; any decoder can speculate or not without affecting compatibility.

### 3.5 Tokenizer-Free Decoder
- Lossless compression must round-trip **any** byte sequence—including NUL bytes, invalid UTF-8, unusual whitespace, and literal special-token strings like `<|endoftext|>`.
- Noemaj's raw-byte BPE encoder never interprets special tokens and never rejects invalid UTF-8. More importantly, **the decoder does not run a tokenizer or regex engine at all**: it only concatenates `vocab[id] → bytes` from a lookup table. This removes cross-platform regex differences from the format contract and leaves the encoder free to optimize tokenization (e.g., DP segmentation) without changing the decoder.

### 3.6 Model Findings & Forward Direction
Key takeaways from our model survey ([model_survey.md](../benchmarks/results/model_survey.md)):
- **Always use Base models, never Instruct/Thinking:** Post-training inflates compressed size by ~13% (`Qwen3-0.6B-Base` beat `Qwen3-0.6B` Instruct by `-0.128 bpb` across every slice).
- **Vocab size is a major speed/ratio lever:** A 152k vocab (`Qwen3`) imposes a heavy `lm_head` + CDF bandwidth tax compared to 32k–49k (`TinyLlama`, `SmolLM2`).
- **No classical block router:** Rather than falling back to `xz`/`zstd` for non-text blocks, our direction is to **train better byte-level / binary-inclusive neural models** so a single neural architecture handles text, code, and binaries cleanly.
- **DEFLATE unwrapping (`preflate-rs` via C ABI):** Real-world archives contain many DEFLATE-wrapped payloads (zip, gzip, docx, pdf). Rather than maintaining a custom C++ preflate fork or introducing a Rust top-level wrapper, the plan is to call Microsoft's maintained `preflate-rs` through its C API (`dll/`), unwrap plaintext + compact reconstruction metadata, and compress the plaintext with the neural engine.
