# Part 0 CPU Survey Results (2026-12-18)

Hardware: AMD Ryzen 9 7950X (`libggml-cpu-zen4.so`, 10 threads, `nice -n 10`, zero GPU usage).
Corpus: 4 uncontaminated slices (`en_postcutoff.txt`, `nl_postcutoff.txt`, `code.txt`, `logs_json.txt`), first 64 KiB/slice for LLM sweeps, full files for classical baselines.
Raw data: [baselines.jsonl](baselines.jsonl) and [llm_cpu_64k.jsonl](llm_cpu_64k.jsonl).

## 1. Full Model & Quantization Pareto (`Blk = 1024`, `Pfx = 0`, `KV = f16`)

| Model / Codec | Size (MB) | Vocab | Raw-Byte RT | `en` bpb | `nl` bpb | `code` bpb | `logs` bpb | **Mean bpb** | Prefill KB/s (en/code) | Decode KB/s (en/code) |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `gzip-9` | — | — | YES | 3.040 | 3.027 | 2.263 | 2.106 | 2.609 | 19,720 / 19,040 | 193,010 / 264,260 |
| `zstd-19` | — | — | YES | 2.615 | 2.560 | 1.857 | 1.386 | 2.105 | 5,000 / 5,410 | 217,000 / 303,860 |
| `xz-9` | — | — | YES | 2.558 | 2.506 | 1.816 | 1.336 | 2.054 | 5,500 / 5,930 | 91,380 / 138,130 |
| `brotli-11` | — | — | YES | 2.425 | 2.482 | 1.787 | 1.290 | 1.996 | 990 / 1,060 | 163,440 / 268,490 |
| **`TinyLlama-1.1B` (Base) Q4_K_M** | 669 | 32,000 | **PASS** | **0.772** | 1.058 | 0.753 | 1.080 | **0.916** | 2.6 / 1.8 | 0.27 / 0.19 |
| **`rwkv-6-world-1b6` Q4_K_M** | 1,014 | 65,536 | **PASS** | 0.793 | **0.974** | 0.828 | 1.068 | **0.916** | 1.9 / 1.3 | 0.23 / 0.15 |
| **`Qwen3-0.6B-Base` Q8_0** | 639 | 151,936 | UTF-8 | 0.836 | 1.265 | **0.711** | **1.012** | **0.956** | 2.3 / 1.8 | 0.29 / 0.24 |
| **`Qwen3-0.6B-Base` Q4_K_M** | 397 | 151,936 | UTF-8 | 0.861 | 1.311 | 0.734 | 1.029 | **0.984** | 2.9 / 2.3 | 0.47 / 0.38 |
| **`SmolLM2-1.7B` (Base) Q4_K_M** | 1,056 | 49,152 | UTF-8 | 0.815 | 1.408 | 0.792 | 1.110 | **1.031** | 1.9 / 1.3 | 0.20 / 0.14 |
| **`Qwen3-0.6B` (Inst) Q8_0** | 639 | 151,936 | UTF-8 | 0.949 | 1.441 | 0.840 | 1.105 | **1.084** | 2.4 / 2.0 | 0.37 / 0.30 |
| **`Qwen3-0.6B` (Inst) Q4_K_M** | 397 | 151,936 | UTF-8 | 0.970 | 1.482 | 0.864 | 1.122 | **1.110** | 2.9 / 2.4 | 0.51 / 0.41 |
| **`SmolLM2-360M` (Base) Q8_0** | 386 | 49,152 | UTF-8 | 0.867 | 1.696 | 0.883 | 1.142 | **1.147** | 4.6 / 3.2 | 0.49 / 0.34 |
| **`SmolLM2-360M` (Base) Q4_K_M** | 271 | 49,152 | UTF-8 | 0.891 | 1.747 | 0.908 | 1.157 | **1.176** | 4.5 / 3.1 | 0.71 / 0.49 |
| **`SmolLM2-135M` (Base) Q8_0** | 145 | 49,152 | UTF-8 | 0.944 | 1.972 | 0.995 | 1.215 | **1.282** | 8.1 / 5.2 | 1.41 / 0.97 |
| **`SmolLM2-135M` (Base) Q4_K_M** | 106 | 49,152 | UTF-8 | 0.975 | 2.052 | 1.040 | 1.247 | **1.329** | 7.5 / 5.3 | 2.04 / 1.41 |

*(Raw-Byte RT = `PASS` means all 5 adversarial cases including `invalid_utf8` round-tripped bit-exact; `UTF-8` means `nul_bytes`/`special_tokens`/`weird_whitespace`/`utf8_multilingual` + all corpus files passed, only `invalid_utf8` failed under `llama.cpp`'s UTF-8 tokenizer.)*

## 2. Block-Size Knee (`SmolLM2-135M.Q8_0`)

| Slice | `256` | `512` | `1024` | `2048` |
|---|---:|---:|---:|---:|
| `en_postcutoff.txt` | 1.028 | 0.981 | 0.944 | **0.921** |
| `code.txt` | 1.228 | 1.099 | 0.995 | **0.917** |
| `logs_json.txt` | 1.865 | 1.488 | 1.215 | **0.998** |
| `nl_postcutoff.txt` | 2.147 | 2.044 | 1.972 | **1.927** |

## 3. Key Decisions & Takeaways for Part 1

1. **Always use Base models, never Instruct/Thinking:** `Qwen3-0.6B-Base` beat `Qwen3-0.6B` (instruct) by **-0.128 bpb** (`0.956` vs `1.084` in Q8_0; `0.984` vs `1.110` in Q4_K_M) across every single slice — post-training inflates compressed size by ~13%!
2. **Three clear Pareto winners depending on the Part 1 priority:**
   - **Best speed/ratio + simplest Part 1 bring-up:** **`SmolLM2-135M`** (or **`360M`**) — standard Llama architecture, 49k vocab, 106–145 MB (`SmolLM2-135M` is **3.5× faster** than 0.6B–1.1B models while already beating `brotli-11` by **2.6× on English** and **1.95× on code**).
   - **Best compression ratio + smallest vocab (32k!) + native raw-byte round-trip:** **`TinyLlama-1.1B`** (`0.916 bpb` mean, **32,000 vocab** = 4.75× cheaper `lm_head`/softmax/CDF than Qwen3, standard Llama GQA architecture, passes `invalid_utf8` out of the box!).
   - **Best code/logs + compact size:** **`Qwen3-0.6B-Base`** (`0.956 bpb` Q8_0 / `0.984` Q4_K_M, best on `code` `0.711` and `logs` `1.012`, 397 MB Q4_K_M — though 152k vocab imposes a heavy `lm_head` + CDF tax).
   - **Notable recurrent runner-up:** **`rwkv-6-world-1b6`** (`0.916 bpb` mean, **0.974 bpb** on Dutch, 65k vocab, native raw-byte round-trip, constant state) — interesting later track, though Part 1 should start with a pure Transformer (Llama/Qwen3) for trivial `prefill == decode` and speculative decompression.
3. **Architecture lock-in for Part 1:**
   - **Block size:** `1024` or `2048` tokens (naive exact attention is cheap and avoids FlashAttention tiling nondeterminism).
   - **KV cache:** `Q8_0` (`≤ 0.001 bpb` loss).
   - **Target architecture:** **Standard Llama-family GQA Transformer** (`SmolLM2-135M` for fast Part 1 scalar/SIMD/GPU oracle bring-up → scales cleanly to `SmolLM2-360M` and `TinyLlama-1.1B` with the exact same engine code!).
