# Deterministic Compression Engine — Numerical & Format Spec (v1)

Status: **Locked for Part 1 Milestone 1–2 (Scalar Oracle & Cross-Backend Reference)**.

The function `context_tokens → uint32_t cdf[V]` **is** the archive format. Every operation below is specified down to the exact bit pattern so that:
- `prefill(T) == decode(1) == any_chunking` (0-bit diff)
- `Scalar == AVX-512 VNNI == CUDA == HIP` (0-bit diff)
- `compress(bytes) → archive → decompress(archive) == bytes` (bit-exact lossless)

---

## 1. Compiler & Floating-Point Hygiene

All deterministic translation units MUST be compiled with:
- Host C++20 (`gcc`/`clang`): `-std=c++20 -O3 -ffp-contract=off -fno-fast-math -fno-associative-math -fwrapv` (and `__attribute__((noipa))` on cross-TU FP glue boundaries)
- CUDA (future): `--fmad=false -ftz=false`
- HIP (future): `-ffp-contract=off -mno-unsafe-fp-atomics` + `asm volatile("" : "+v"(v))` RN32 barriers on FP32 ops
- **Banned everywhere in the deterministic domain:** `libm` transcendentals (`expf`, `logf`, `sinf`, `cosf`, `sqrtf`, `tanhf`), GPU SFUs (`__expf`, `rsqrtf`, `v_exp_f32`), implicit FMA contraction, and hardware FP16 conversion instructions (`F16C` subnormal drift).

---

## 2. Weight & Activation Quantization (v1: Per-Channel Symmetric W8A8)

- **Weights (`W[out, in]`):**
  - Stored as symmetric `int8_t` in `[-127, +127]` (`-128` is **strictly forbidden** so `x86` `_mm256_sign_epi8` / `vpdpbusd` and signed negation never overflow).
  - Per-output-channel `float scale_w[out]` (`>= 2^-117` subnormal-safe floor, canonical `+0.0f` for zero rows).
  - Precomputed `int32_t row_sum[out] = sum_k W[out, k]` stored alongside weights for exact `+128` XOR bias subtraction on x86 VNNI (`vpdpbusd`).
  - Conversion from GGUF `Q8_0` → canonical W8A8 is deterministic using software `fp16_to_fp32`, exact row max-abs, and canonical round-to-nearest-even (`rne_clamped_i8`).
- **Dynamic per-token activations (`x[in]`):**
  - `amax = max_k |x[k]|` (associative, exact).
  - If `amax < 2^-117` (subnormal-safe floor): all `qx[k] = 0`, `scale_x = 0.0f`.
  - Otherwise: `scale_x = amax / 127.0f`, `inv_scale = 127.0f / amax`, and `qx[k] = clamp(rne_int32(x[k] * inv_scale), -127, 127)`.
- **Matmul (`y[out] = W @ x`):**
  - Exact associative `int32_t acc = sum_{k=0}^{in-1} int32_t(W[out, k]) * int32_t(qx[k])` (no overflow up to `in = 131,072` since `127 * 127 * 131072 < 2^31`).
  - Dequantize: `y[out] = float(acc) * (scale_w[out] * scale_x)` (exact order: multiply scales first, then multiply `float(acc)`).

---

## 3. Pure-Integer Nonlinearities (FTZ-Immune, Zero `libm`)

1. **`declared_exp_q32(float x)`:**
   - Pure integer Q32 range reduction + degree-7 64-bit integer Horner polynomial + direct IEEE-754 normal/subnormal bit synthesis (derived from `strix-halo-engine-lab/declared_exp.hpp`, with pure integer bit-extraction replacing `double` conversion).
   - Clamps: `x <= -104.0f → +0.0f`, `x >= 89.0f → +inf`.
2. **`rsqrt_exact(float x)`:**
   - 0-ULP correctly rounded `x^(-1/2)` (round-to-nearest-even) via integer-dyadic bisection (`strix-halo-engine-lab/rsqrt_exact.hpp`).
3. **RMSNorm (`y[i] = x[i] * inv_rms * weight[i]`):**
   - Ascending sum `s = sum_{i=0}^{D-1} (x[i] * x[i])` in FP32.
   - `mean = s / float(D)`, `inv_rms = rsqrt_exact(mean + eps)`.
   - `y[i] = (x[i] * inv_rms) * weight[i]`.
4. **Two-branch SwiGLU (`silu(g) * u`):**
   - For `g >= 0`: `e = declared_exp_q32(-g)`, `silu = g / (1.0f + e)`.
   - For `g < 0`: `e = declared_exp_q32(g)`, `silu = (g * e) / (1.0f + e)`.
   - Output: `silu * u`. (Avoids overflow for large negative `g`.)
5. **`int16` Q14 RoPE:**
   - Precomputed `(cos_q14[pos, pair], sin_q14[pos, pair])` table in `int16_t` (`round(val * 16384)`, exact deterministic table from `pos` and `rope_base` computed once in `double` at startup or stored in model header).
   - Applied as `(x0 * float(c) - x1 * float(s)) * (1.0f / 16384.0f)` and `(x0 * float(s) + x1 * float(c)) * (1.0f / 16384.0f)` (exact power-of-2 scale `2^-14`).
   - Pair layout: `NORM` `(2i, 2i+1)` for Llama/SmolLM2/TinyLlama; `NEOX` `(i, i + head_dim/2)` for Qwen3.

---

## 4. Batch-Invariant Attention & `Q8_0` KV Cache

- **KV Cache (`Q8_0` per-head-token):**
  - After Q/K projection (and optional QK-Norm + RoPE), each head's `K[head_dim]` and `V[head_dim]` vector is quantized to symmetric `int8_t[-127, 127]` + `float scale` (same `rne_clamped_i8` rule) and stored in the KV cache.
  - Both prefill and decode read K/V *only* through the quantized KV cache (so `prefill == decode` is exact).
- **Attention (`pos` attending to `t = 0..pos`):**
  - For each query head `h` (mapped to KV head `kh = h / (n_heads / n_kv_heads)`):
    - Compute `score[t] = (float(dot_i32(q_i8, k_i8[t])) * (q_scale * k_scale[t])) * inv_sqrt_d` where `inv_sqrt_d = rsqrt_exact(float(head_dim))`.
    - `m = max_{t=0..pos} score[t]`.
    - Ascending loop `t = 0..pos`: `w[t] = declared_exp_q32(score[t] - m)`, `sum_w += w[t]`.
    - Ascending loop `t = 0..pos` per output dim `d`: `acc[d] += w[t] * (float(v_i8[t, d]) * v_scale[t])`.
    - Output: `out[d] = acc[d] / sum_w`.
  - Independent `1024`-token blocks keep this naive exact loop fast and completely immune to FlashAttention tiling drift.

---

## 5. Exact 24-Bit Integer CDF & 256-Bucket rANS

- **Logits → `uint32_t freq[V]` (`TOTAL = 1u << 24 = 16,777,216`, `MIN_PROB = 1`):**
  1. `m = max_{v=0}^{V-1} logits[v]`.
  2. `p[v] = declared_exp_q32(logits[v] - m)`. Sum `p[v]` using a fixed 256-chunk deterministic tree sum: for chunk `b = 0..255`, `v0 = (b * V) / 256`, `v1 = ((b + 1) * V) / 256`, ascending `chunk_sums[b] = sum_{v=v0}^{v1-1} p[v]`, then ascending `sum_p = sum_{b=0}^{255} chunk_sums[b]`.
  3. `avail = TOTAL - V` (reserving 1 for every symbol).
  4. `freq[v] = 1 + uint32_t(floor((p[v] / sum_p) * float(avail)))` (clamped if needed so `sum <= TOTAL`).
  5. Let `argmax` = lowest index `v` maximizing `logits[v]` (strict `>`). Add `int64_t(TOTAL) - int64_t(sum_freq)` to `freq[argmax]`.
  6. Invariants: `freq[v] >= 1` for all `v`, `sum_v freq[v] == (1u << 24)`.
- **Prefix sums & 256 coarse buckets:**
  - `cdf[0] = 0`, `cdf[v + 1] = cdf[v] + freq[v]`, `cdf[V] = 1u << 24`.
  - Bucket `b = (v * 256) / V` (or `b = v >> shift`) stores `bucket_cdf[b]` for O(1) coarse jump + short binary search on decode.
- **rANS (`SCALE_BITS = 24`, 64-bit state, 32-bit renorm):**
  - State invariant: `x in [RANS_L, (RANS_L << 32) - 1]` with `RANS_L = 1ULL << 31`.
  - Encode (LIFO, reverse over block `t = N-1 .. 0`): renorm while `x >= ((uint64_t(freq) << (31 - 24 + 32)))` emitting `uint32_t(x)`, then `x = ((x / freq) << 24) + (x % freq) + low`.
  - Decode (strictly forward `t = 0 .. N-1`): `slot = uint32_t(x & ((1u << 24) - 1))`, find `sym` with `cdf[sym] <= slot < cdf[sym+1]`, `x = freq * (x >> 24) + (slot - low)`, renorm if `x < RANS_L` by pulling `uint32_t`.
