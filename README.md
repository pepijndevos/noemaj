# Noemaj: compresia din tei

A cross-hardware, bit-exact **deterministic LLM lossless compressor** written in C++20, CUDA, and HIP.

> **Status: Experimental (pre-v1.0).** The `.detz` archive format, CLI flags, and model profiles are actively evolving and **not yet stable**. See [ROADMAP.md](ROADMAP.md) for the path to v1.0 format stability.

---

## What It Is & Why

Pretrained small language models (135M–1B parameters) predict unseen text and source code far better than classical LZ/Brotli/LZMA compressors—cutting compressed sizes by **2×–3×** relative to `zstd -19`, `xz -9`, and `brotli -11`.

The catch is **determinism**: compression runs as parallel *prefill*, while decompression runs as autoregressive *decode*. In standard LLM engines, floating-point reassociation, FMA contraction, vendor `libm`/SFU transcendentals, and FlashAttention tiling cause slight numerical drift across batch sizes, compilers, and GPU vendors. A single 1-bit difference in a probability table breaks arithmetic decoding completely.

**Noemaj** solves this by treating the inference math as the file format itself:
- **Exact integer matrix math:** model weights (8-bit, or optionally 4-bit) are multiplied against 8-bit quantized activations into exact 32-bit integer sums. Because integer addition is associative, CPU SIMD, NVIDIA tensor cores, and AMD GPUs all get the exact same result regardless of tiling or batch size.
- **Strictly specified glue & pure-integer nonlinearities:** between matrix multiplies, values stay in standard 32-bit floats using only basic `+`, `-`, `*`, `/` in a fixed order (no fused multiply-add contraction, no FlashAttention tiling, and no vendor `libm` or GPU fast-math instructions). Nonlinear operations (`exp`, `1/sqrt`, rounding) are implemented in portable integer bit-math, and the final softmax is summed in a fixed 256-chunk tree so CPU and GPU produce the exact same 24-bit frequency table for rANS coding.
- **0-bit diff across backends:** Scalar CPU, AVX-512, NVIDIA CUDA, and AMD HIP produce **bit-identical** `.detz` archives, and parallel prefill (compression) matches step-by-step decode (decompression) down to the last bit.
- **Exact speculative decompression:** a tiny n-gram suffix-copy drafter guesses upcoming tokens from already-decoded history and verifies them in parallel on GPU with zero format change (up to **1.91×** faster single-stream decode on logs/JSON).
- **Tokenizer-free decoder:** raw-byte BPE encoding handles arbitrary bytes (NULs, invalid UTF-8, literal special tokens), while decoding uses only a `token_id → bytes` lookup table.

For the full design rationale and comparison with related systems (`ts_zip`, `nncp`, `Nacrith`, `L3TC`), see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). For the bit-level numerical specification, see [docs/SPEC.md](docs/SPEC.md).

---

## Headline Compression Results

Measured on an uncontaminated 4-slice post-cutoff corpus (`en_postcutoff.txt`, `nl_postcutoff.txt`, `code.txt`, `logs_json.txt`, `block_size = 1024`). Lower **bits per byte (bpb)** is better (`8.0 bpb` = uncompressed):

| Codec / Model | Model Size | English | Dutch | Code | Logs / JSON | **Mean bpb** | vs. `brotli-11` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gzip -9` | — | 3.040 | 3.027 | 2.263 | 2.106 | 2.609 | 0.77× |
| `zstd -19` | — | 2.615 | 2.560 | 1.857 | 1.386 | 2.105 | 0.95× |
| `xz -9` | — | 2.558 | 2.506 | 1.816 | 1.336 | 2.054 | 0.97× |
| `brotli -11` | — | 2.425 | 2.482 | 1.787 | 1.290 | 1.996 | 1.00× |
| **`SmolLM2-135M` (Base) Q8_0** | 145 MB | 0.944 | 1.972 | 0.995 | 1.215 | **1.282** | **1.56×** (2.57× on EN) |
| **`SmolLM2-360M` (Base) Q8_0** | 386 MB | 0.867 | 1.696 | 0.883 | 1.142 | **1.147** | **1.74×** (2.80× on EN) |
| **`Qwen3-0.6B-Base` Q8_0** | 639 MB | 0.836 | 1.265 | **0.711** | **1.012** | **0.956** | **2.09×** (2.90× on EN) |
| **`TinyLlama-1.1B` (Base) Q4_K_M** | 669 MB | **0.772** | 1.058 | 0.753 | 1.080 | **0.916** | **2.18×** (3.14× on EN) |

Full survey tables, block-size sweeps, and raw JSONL data are in [benchmarks/results/model_survey.md](benchmarks/results/model_survey.md).

---

## Building & Usage

> **Note:** The CLI and build targets are currently prototype-stage and will be unified into a single runtime-dispatched binary (see [ROADMAP.md](ROADMAP.md)).

### Build

Requires a C++20 compiler (`g++` / `clang++`), and optionally CUDA (`nvcc`) or ROCm (`hipcc`):

```bash
cd engine

# CPU (Scalar + AVX-512 VNNI)
make

# Optional GPU backends (adjust -arch / --offload-arch in engine/Makefile for your GPU)
make cuda
make hip
```

### Run (`detzip`)

Supported models: Llama-family (`SmolLM2`, `TinyLlama`) and `Qwen3` GGUFs in `Q8_0`, `F16`, or `F32` format (always prefer **Base** models over Instruct models).

```bash
# Compress a file (CPU)
./engine/build/detzip compress <model.gguf> input.txt output.detz --threads 8

# Decompress and SHA-256 verify
./engine/build/detzip decompress <model.gguf> output.detz restored.txt --threads 8

# End-to-end compress + decompress + bit-exact round-trip check
./engine/build/detzip verify <model.gguf> input.txt --threads 8

# Optional flags:
#   --w4            Use 4-bit backbone weights instead of 8-bit (faster/smaller; must match on decompress)
#   --block-size N  Tokens per independent block (default: 1024)
#   --spec-k K      Speculative decode draft depth (-1=auto, 0=off, >0=force K)
#   --batch B       GPU batch size for multi-block encode/decode (default: 32)
#   --cuda / --hip  Enable GPU backend (with detzip_cuda / detzip_hip)
```

### Determinism & Parity Tests

```bash
cd engine
./build/test_determinism <model.gguf>
./build/test_cuda_parity <model.gguf>
./build/test_hip_parity  <model.gguf>
```

---

## Repository Layout

```text
.
├── README.md                    # Project overview, headline results, build & usage
├── ROADMAP.md                   # Completed work, next steps, v1.0 stability gates, training & FPGA plans
├── LICENSE                      # MIT License
├── docs/
│   ├── ARCHITECTURE.md          # Field overview, determinism challenges, and design choices
│   └── SPEC.md                  # Bit-exact numerical & entropy coding specification
├── engine/
│   ├── Makefile
│   ├── include/                 # Deterministic math, GGUF loader, tokenizer, rANS, speculative decode, container
│   ├── src/                     # CPU oracle/AVX-512, CUDA, HIP engines, and detzip CLI
│   └── tests/                   # CPU determinism and CUDA/HIP 0-bit parity tests
└── benchmarks/
    ├── baselines.py             # Classical compressor baseline runner (gzip, zstd, xz, brotli)
    ├── fetch_postcutoff.py      # Post-cutoff Wikipedia text fetcher for uncontaminated eval
    └── results/
        ├── model_survey.md      # Model, quantization, and block-size Pareto survey
        ├── baselines.jsonl      # Raw classical baseline data
        └── llm_cpu_64k.jsonl    # Raw LLM survey data
```

---

## License

MIT — see [LICENSE](LICENSE).
