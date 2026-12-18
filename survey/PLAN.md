# Part 0 — Model, Quantization & Block-Size Survey Plan

Goal: rank candidate models, vocabulary sizes, block sizes, and quantization schemes by **bits per byte (bpb)** and **bytes/sec** before writing the Part 1 deterministic engine.

## 1. Test corpus (`../corpus/`)

Avoid training-set contamination (`enwik8` / `alice29` / Wikipedia). Collect ~0.5–2 MB per slice:

| Slice | Contents | Notes |
|---|---|---|
| `en_postcutoff.txt` | Late-2026 articles / essays / release notes | Clean English natural language |
| `nl_postcutoff.txt` | Late-2026 Dutch articles / notes | Tests multilingual & tokenizer efficiency |
| `code.txt` | Concatenated source files from local repos (`*.py`, `*.rs`, `*.c`, `*.cpp`) | High-value real personal data |
| `logs_json.txt` | Structured logs / JSON / YAML / Markdown | Tests template predictability vs `zstd` |

Also run a one-time `file` / extension byte-share breakdown on a representative personal backup directory to ground the corpus weights.

## 2. Classical baselines (`baselines.py`)

Measure every slice with:
- `gzip -9`
- `zstd -19`
- `xz -9`
- `brotli -q 11` (if installed)

Record: `bpb`, `compress MB/s`, `decompress MB/s`.

## 3. Model matrix (`score_llm.py`)

| Family | Candidate models | Vocab size | Architecture notes |
|---|---|---|---|
| SmolLM2 | `SmolLM2-135M`, `SmolLM2-360M`, `SmolLM2-1.7B` | 49,152 | Pure Transformer, compact vocab, Nacrith baseline |
| Qwen3 | `Qwen3-0.6B`, `Qwen3-1.7B` | 151,936 | Strong bpb, tests the 150k `lm_head` + softmax tax |
| Llama / 32k | `TinyLlama-1.1B` or `Llama-3.2-1B` | 32k / 128k | Vocab-size comparison |
| RWKV | `rwkv-4-169m` / `rwkv-6` small | 50k–65k | Constant state, `ts_zip` comparison |
| Looped | `Inkling-2-Mini` | — | Tiny weight footprint, self-drafting candidate |

## 4. Required sweeps

1. **Tokenizer round-trip check (pass/fail gate):**
   - Exact `decode(encode(b)) == b` on every corpus slice.
   - Adversarial suite: NUL bytes, invalid UTF-8, trailing/mixed whitespace, literal special tokens (`<|endoftext|>`, `<|im_start|>`, `<s>`, `</s>`).
2. **Block-size sweep:** `256, 512, 1024, 2048, 4096` tokens (independent blocks, scoring *every* token including position 0).
   - Decision: if `1024` or `2048` is near the bpb knee, Part 1 can use naive exact attention instead of tiled FlashAttention.
3. **Shared-prefix priming:** compare cold block start vs. priming every block with the first `256` tokens of the slice/file.
4. **Quantization sweep (GGUF / HF):** `F16/BF16` vs `Q8_0` vs `Q6_K` vs `Q4_K_M`, plus KV cache `F16` vs `Q8_0` → measure exact Δbpb per quant step.
5. **Throughput & bottleneck profile:**
   - Measure prefill bytes/s and decode bytes/s on RTX 5000 (CUDA) and Ryzen 7950X (CPU AVX-512 VNNI).
   - Separate backbone forward-pass time from `lm_head` + softmax time.

## 5. Exit criteria for Part 0

- Ranked Pareto table: `(model, quant, block_size)` → `(bpb per slice, Δbpb vs zstd/xz, decode KB/s, prefill MB/s, model MB)`.
- Concrete pick of the first target model, vocab, block size, and weight/KV precision for Part 1.
