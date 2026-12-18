#!/usr/bin/env python3
"""Download small Part 0 candidate GGUF models into models/compressor/."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

OUT_DIR = Path("/home/pepijn/code/llms/models/compressor")

# (repo_id, preferred_filename_substrings)
TARGETS: list[tuple[str, list[str]]] = [
    ("QuantFactory/SmolLM2-135M-GGUF", ["Q8_0.gguf", "Q4_K_M.gguf"]),
    ("QuantFactory/SmolLM2-360M-GGUF", ["Q8_0.gguf", "Q4_K_M.gguf"]),
    ("unsloth/Qwen3-0.6B-GGUF", ["Q8_0.gguf", "Q4_K_M.gguf"]),
]


def list_repo_files(repo_id: str) -> list[str]:
    url = f"https://huggingface.co/api/models/{repo_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "LLMCompressorSurvey/0.1"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [s["rfilename"] for s in data.get("siblings", [])]


def download_file(repo_id: str, filename: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"Already exists: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    print(f"Downloading {repo_id}/{filename} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "LLMCompressorSurvey/0.1"})
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as f:
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
        print(f"  -> {dest.name} ({done / 1e6:.1f} MB / {total / 1e6:.1f} MB)", flush=True)
    tmp.rename(dest)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for repo_id, suffixes in TARGETS:
        try:
            files = list_repo_files(repo_id)
        except Exception as e:
            print(f"WARN: failed to list {repo_id}: {e}", file=sys.stderr)
            continue
        for suf in suffixes:
            matches = [f for f in files if f.endswith(suf) and "/" not in f]
            if not matches:
                print(f"WARN: no *{suf} in {repo_id}; available: {[f for f in files if f.endswith('.gguf')][:8]}")
                continue
            fname = matches[0]
            download_file(repo_id, fname, OUT_DIR / fname)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
