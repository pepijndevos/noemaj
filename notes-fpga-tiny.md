# Future Side Quest: Consumer FPGA (Gowin) + Custom Tiny-Model Training

Saved for after CPU + GPU deterministic engine milestones are complete.

## 1. Gowin FPGA Target (Open-Source Toolchain: Yosys + nextpnr-himbaechel / Apicula)
- **Core idea:** Quantize the absolute smallest useful predictor (e.g., **200K–3M params**, byte-level `V=256` or tiny-vocab `V=512..2048`) so the entire model fits into every nook of on-chip **BSRAM + LUT-ROMs + constant-folded adder trees** (plus optional external PSRAM/SDRAM/DDR3 on Tang Primer 25K / Tang Mega 138K).
- **Compile weights into logic:** At 1.58-bit ternary (`{-1, 0, +1}`) or 2-bit weights, constant-coefficient matrix-vector products eliminate DSP multipliers completely—each output channel becomes a constant LUT4/carry-chain adder tree (or `T-MAC`-style 4-weight LUT table), paired with an on-chip streaming 16/24-bit rANS coder (with `V=256`, 16-bit CDFs have `<0.005 bits/byte` floor overhead!).
- **Architecture candidates for tiny footprints:**
  - **Looped Transformer** (1–2 unique blocks looped 4–8× → 4–8× weight reuse, tiny state).
  - **Tiny RWKV (`L3TC` style, 200K–3.2M params):** Constant-size recurrent state, zero KV cache RAM, already shown in `L3TC` to beat `gzip`/`zstd`.

## 2. Training Tiny Compression Models Locally (RTX 5000 16 GB)
- **Completely feasible on 1× RTX 5000:** A 200K–5M param byte-level / small-vocab model trains at ~100k–400k tok/s → **1B tokens in ~30–180 minutes**.
- **Techniques to borrow from `modded-nanogpt` & QAT literature:**
  - Muon optimizer, QK-Norm, ReLU²/SwiGLU, U-Net residual skips, weight-tied/looped layers.
  - **Direct 1.58-bit / 2-bit QAT** (STE / BitNet b1.58 / GSQ) so the model is born hardware-native.
  - **Forward-KL distillation from `Qwen3-0.6B-Base` / `TinyLlama-1.1B`:** Minimizing $D_{\text{KL}}(P_{\text{teacher}} \| P_{\text{student}})$ directly minimizes excess compression bits/byte and packs way more compression power into 1M params than raw next-byte cross-entropy alone.

## 3. Domain-Specific Idea: Tiny Byte-Level x86-64 Machine-Code Predictor
- **Why it's exciting:** Text LLMs fail badly on raw ELF binaries (`7.39 bpb` vs `xz -9`'s `3.08 bpb` on `/usr/bin/zstd`) simply because they were never trained on machine code. Yet x86-64 binaries have rich grammar that LZ77/LZMA misses when register assignments or offsets differ:
  - REX + opcode + ModR/M + SIB byte syntax, SysV ABI calling conventions (`rdi/rsi/rdx/rcx/r8/r9`), function prologues/epilogues, GCC/Clang codegen idioms, RIP-relative addressing, and `.plt`/`.got` patterns.
- **Training data is already local:** Unpack `.text` sections from `/usr/lib/*.so` and `/var/cache/pacman/pkg/` (hundreds of MB of real Arch x86-64 machine code; hold out specific packages as an uncontaminated test set).
- **Invertible pre-filter synergy:** Combining a tiny byte-level (`V=256`) 1M–5M param neural predictor with a lossless x86 BCJ filter (converting relative `CALL`/`JMP` offsets to absolute addresses, like `xz --x86`) lets the model focus on instruction grammar while making branch targets predictable.
- **Payoff:** Could plug straight into our typed-block router as the dedicated **ELF/binary codec** alongside `Qwen3-0.6B-Base`/`SmolLM2` for text/code—and at `V=256` + 1M–3M params, it's both blazing fast on CPU/GPU and Gowin-FPGA-sized!

## 4. Branch-Predicted Diagonal Wavefront Pipelining (Looped Transformer Speculative Decompression)
- **Idea:** On an $L$-loop weight-shared transformer, run single-stream (`B=1`) decompression like a branch-predicted CPU instruction pipeline:
  - After loop 1 (or loop $k_{\text{draft}}$) finishes on token $t-1$, take an early-exit draft $\hat{x}_t = \arg\max P_{\text{early}}$ (zero extra weights!).
  - In steady state, every single weight pass runs a **`B = L` batched GEMM** advancing $L$ consecutive tokens at staggered loop depths simultaneously:
    `[tok t at loop L (commits vs rANS), tok t+1 at loop L-1, ..., tok t+L-1 at loop 1 (drafts t+L)]`.
- **Why it works cleanly (zero data hazard):** With standard per-loop KV caches, token $t+1$ at loop $l$ only attends to loop-$l$ KV of positions $0..t$, which token $t$ *already* wrote on the previous cycle!
- **Hit / mispredict behavior (zero bitstream change):**
  - **Hit ($x_t == \hat{x}_t$):** Commit 1 decoded token per **1 loop pass** instead of $L$ loop passes (amortizing weight bandwidth by $L\times$ via the `B = L` GEMM!).
  - **Mispredict ($x_t \ne \hat{x}_t$):** Flush the $L-1$ speculative slots (truncate KV back to $t$) and refill from the true rANS-decoded $x_t$ (gotten for free).
  - Can even branch top-2 on low-confidence early exits (tree speculation) when $B$ has spare compute headroom.


