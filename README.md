# Deterministic LLM Compressor

Workspace for building and evaluating a cross-hardware deterministic LLM-based lossless compressor (see [../llm-compressor-plan.md](../llm-compressor-plan.md)).

## Layout

- `survey/` — **Part 0** model, quantization, block-size, and baseline compression survey
  - `PLAN.md` — Part 0 experimental matrix and checklist
  - `baselines.py` — classical compressor baselines (`zstd`, `xz`, `brotli`, `gzip`)
  - `score_llm.py` — full-block token NLL (bpb), tokenizer round-trip check, and block-size / prefix sweep
- `corpus/` — test slices (post-cutoff English, Dutch, source code, logs/JSON, docs)
- `results/` — benchmark outputs (JSONL / Markdown tables)
- `engine/` — **Part 1** deterministic inference engine (upcoming)

## Model cache / storage note

The root NVMe drive (`/dev/nvme0n1p5`, ~494 GB free) has more headroom than `/home` (~225 GB free). For large model downloads, point HuggingFace / GGUF caches at a directory on the root drive (e.g. `export HF_HOME=/var/tmp/hf-cache` or `/srv/models` if you create one).

## Quick start (Part 0)

```bash
cd /home/pepijn/code/llms/compressor

# 1. Classical baselines on any corpus directory or file
python3 survey/baselines.py corpus/

# 2. LLM bpb + tokenizer round-trip + block-size sweep (HF backend)
uv run --extra hf survey/score_llm.py --backend hf --model HuggingFaceTB/SmolLM2-135M --corpus corpus/ --block-sizes 256,512,1024,2048

# 3. LLM bpb + quant sweep (llama.cpp GGUF backend)
uv run --extra llamacpp survey/score_llm.py --backend llamacpp --model /path/to/model.gguf --corpus corpus/ --block-sizes 512,1024,2048
```
