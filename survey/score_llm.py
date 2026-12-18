#!/usr/bin/env python3
"""Part 0 LLM compression survey harness.

Measures exact compressor-equivalent bits per byte (bpb) across independent blocks,
including the cold-start token of each block, plus optional shared-prefix priming
and adversarial tokenizer round-trip checks.

Supports two backends:
  - hf:       HuggingFace transformers + PyTorch (fast batched GPU/CPU scoring)
  - llamacpp: llama-cpp-python (GGUF quantization sweeps)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ADVERSARIAL_CASES: list[tuple[str, bytes]] = [
    ("nul_bytes", b"hello\x00world\x00\x00end"),
    ("special_tokens", b"literal <|endoftext|> and <|im_start|> and <s></s>"),
    ("weird_whitespace", b"  \t\r\n\n\r   trailing "),
    ("utf8_multilingual", "Nederlands: één, café, naïve, €100 — 日本語 🚀\n".encode("utf-8")),
    ("invalid_utf8", b"prefix \xff\xfe\x80\x81 suffix"),
]


def iter_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(
        p for p in target.rglob("*") if p.is_file() and not p.name.startswith(".")
    )


def log_softmax_nll_bits(logits: np.ndarray, targets: np.ndarray) -> float:
    """Exact sum of -log2 P(target | logits) over a sequence of positions."""
    # logits: [N, V], targets: [N]
    logits_f64 = logits.astype(np.float64, copy=False)
    row_max = np.max(logits_f64, axis=-1, keepdims=True)
    shifted = logits_f64 - row_max
    lse = np.log(np.sum(np.exp(shifted), axis=-1)) + row_max[:, 0]
    target_logits = logits_f64[np.arange(len(targets)), targets]
    nll_nats = float(np.sum(lse - target_logits))
    return nll_nats / math.log(2.0)


def check_hf_tokenizer_roundtrip(tokenizer: Any, corpus_samples: list[tuple[str, bytes]]) -> dict[str, bool]:
    results: dict[str, bool] = {}
    for name, raw in ADVERSARIAL_CASES + corpus_samples:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            # Standard HF text tokenizers expect str; record as False for raw invalid UTF-8.
            results[name] = False
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        results[name] = decoded.encode("utf-8") == raw
    return results


def score_hf(
    model_id: str,
    files: list[Path],
    base_path: Path,
    block_sizes: list[int],
    prefix_tokens: int,
    device: str,
    dtype_str: str,
) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    dtype = dtype_map[dtype_str]

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()

    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        bos_id = tokenizer.eos_token_id
    if bos_id is None:
        raise RuntimeError(f"Model {model_id} has neither bos_token_id nor eos_token_id")

    vocab_size = int(model.config.vocab_size)
    n_params = sum(p.numel() for p in model.parameters())

    samples = [
        (p.name, p.read_bytes()[:4096]) for p in files[:3]
    ]
    rt = check_hf_tokenizer_roundtrip(tokenizer, samples)
    print(f"Tokenizer round-trip ({model_id}, vocab={vocab_size}): {rt}", file=sys.stderr)

    rows: list[dict[str, Any]] = []
    for path in files:
        raw = path.read_bytes()
        if not raw:
            continue
        text = raw.decode("utf-8", errors="strict")
        tokens = tokenizer.encode(text, add_special_tokens=False)
        label = str(path.relative_to(base_path)) if base_path.is_dir() else path.name

        for block_size in block_sizes:
            total_bits = 0.0
            total_tokens = 0
            t0 = time.perf_counter()

            # Optional shared prefix taken from start of file; scored once in block 0,
            # then prepended (unscored) to subsequent blocks.
            prefix = tokens[:prefix_tokens] if prefix_tokens > 0 else []
            start_offset = 0

            with torch.inference_mode():
                while start_offset < len(tokens):
                    chunk = tokens[start_offset : start_offset + block_size]
                    if start_offset == 0 or not prefix:
                        inp_list = [bos_id] + chunk[:-1]
                        target_list = chunk
                        score_from = 0
                    else:
                        inp_list = [bos_id] + prefix + chunk[:-1]
                        target_list = chunk
                        score_from = len(prefix)

                    inp = torch.tensor([inp_list], dtype=torch.long, device=device)
                    logits = model(inp).logits[0, score_from:].float()
                    targets = torch.tensor(target_list, dtype=torch.long, device=device)
                    loss_nats = torch.nn.functional.cross_entropy(
                        logits, targets, reduction="sum"
                    ).item()
                    total_bits += loss_nats / math.log(2.0)
                    total_tokens += len(chunk)
                    start_offset += block_size

            elapsed = max(time.perf_counter() - t0, 1e-9)
            rows.append(
                {
                    "backend": "hf",
                    "model": model_id,
                    "dtype": dtype_str,
                    "params": n_params,
                    "vocab_size": vocab_size,
                    "file": label,
                    "raw_bytes": len(raw),
                    "tokens": total_tokens,
                    "bytes_per_token": len(raw) / max(total_tokens, 1),
                    "block_size": block_size,
                    "prefix_tokens": prefix_tokens,
                    "total_bits": total_bits,
                    "bpb": total_bits / len(raw),
                    "prefill_tok_s": total_tokens / elapsed,
                    "prefill_KB_s": (len(raw) / 1024.0) / elapsed,
                    "roundtrip_ok": all(
                        v for k, v in rt.items() if k != "invalid_utf8"
                    ),
                }
            )
    return rows


def score_llamacpp(
    model_path: str,
    files: list[Path],
    base_path: Path,
    block_sizes: list[int],
    prefix_tokens: int,
    n_gpu_layers: int,
    n_threads: int,
) -> list[dict[str, Any]]:
    from llama_cpp import Llama

    max_ctx = max(block_sizes) + prefix_tokens + 16
    llm = Llama(
        model_path=model_path,
        n_ctx=max_ctx,
        n_batch=max_ctx,
        n_gpu_layers=n_gpu_layers,
        n_threads=n_threads,
        logits_all=True,
        verbose=False,
    )
    bos_id = llm.token_bos()
    vocab_size = llm.n_vocab()

    # Adversarial byte-level round-trip check
    rt: dict[str, bool] = {}
    for name, raw in ADVERSARIAL_CASES:
        ids = llm.tokenize(raw, add_bos=False, special=False)
        decoded = llm.detokenize(ids, special=False)
        rt[name] = decoded == raw
    print(f"Tokenizer round-trip ({Path(model_path).name}, vocab={vocab_size}): {rt}", file=sys.stderr)

    rows: list[dict[str, Any]] = []
    for path in files:
        raw = path.read_bytes()
        if not raw:
            continue
        tokens = llm.tokenize(raw, add_bos=False, special=False)
        label = str(path.relative_to(base_path)) if base_path.is_dir() else path.name

        for block_size in block_sizes:
            total_bits = 0.0
            total_tokens = 0
            prefix = tokens[:prefix_tokens] if prefix_tokens > 0 else []
            start_offset = 0
            t0 = time.perf_counter()

            while start_offset < len(tokens):
                chunk = tokens[start_offset : start_offset + block_size]
                if start_offset == 0 or not prefix:
                    inp_list = [bos_id] + chunk[:-1]
                    score_from = 0
                else:
                    inp_list = [bos_id] + prefix + chunk[:-1]
                    score_from = len(prefix)

                llm.reset()
                llm.eval(inp_list)
                logits = np.asarray(llm.scores[score_from : len(inp_list)], dtype=np.float32)
                targets = np.asarray(chunk, dtype=np.int64)
                total_bits += log_softmax_nll_bits(logits, targets)
                total_tokens += len(chunk)
                start_offset += block_size

            elapsed = max(time.perf_counter() - t0, 1e-9)
            rows.append(
                {
                    "backend": "llamacpp",
                    "model": Path(model_path).name,
                    "dtype": "gguf",
                    "vocab_size": vocab_size,
                    "file": label,
                    "raw_bytes": len(raw),
                    "tokens": total_tokens,
                    "bytes_per_token": len(raw) / max(total_tokens, 1),
                    "block_size": block_size,
                    "prefix_tokens": prefix_tokens,
                    "total_bits": total_bits,
                    "bpb": total_bits / len(raw),
                    "prefill_tok_s": total_tokens / elapsed,
                    "prefill_KB_s": (len(raw) / 1024.0) / elapsed,
                    "roundtrip_ok": all(rt.values()),
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["hf", "llamacpp"], required=True)
    parser.add_argument("--model", required=True, help="HF model ID or GGUF path")
    parser.add_argument("--corpus", type=Path, required=True, help="File or directory")
    parser.add_argument("--block-sizes", default="512,1024,2048")
    parser.add_argument("--prefix-tokens", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--n-threads", type=int, default=16)
    parser.add_argument("--jsonl", type=Path, default=None)
    args = parser.parse_args()

    files = iter_files(args.corpus)
    if not files:
        print(f"No files found under {args.corpus}", file=sys.stderr)
        return 1

    block_sizes = [int(x) for x in args.block_sizes.split(",") if x.strip()]

    if args.backend == "hf":
        rows = score_hf(
            args.model, files, args.corpus, block_sizes, args.prefix_tokens, args.device, args.dtype
        )
    else:
        rows = score_llamacpp(
            args.model, files, args.corpus, block_sizes, args.prefix_tokens, args.n_gpu_layers, args.n_threads
        )

    print(
        f"| {'Model':<26} | {'File':<20} | {'Blk':>5} | {'Pfx':>4} | "
        f"{'bpb':>6} | {'B/tok':>5} | {'Prefill KB/s':>12} |"
    )
    print(f"|{'-'*28}|{'-'*22}|{'-'*7}|{'-'*6}|{'-'*8}|{'-'*7}|{'-'*14}|")
    for r in rows:
        print(
            f"| {str(r['model']):<26} | {str(r['file']):<20} | {r['block_size']:>5} | "
            f"{r['prefix_tokens']:>4} | {r['bpb']:>6.3f} | {r['bytes_per_token']:>5.2f} | "
            f"{r['prefill_KB_s']:>12.1f} |"
        )

    if args.jsonl:
        args.jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.jsonl.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
