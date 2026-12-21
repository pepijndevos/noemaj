#!/usr/bin/env python3
"""Classical compressor baselines (gzip, zstd, xz, brotli) reporting bits/byte and MB/s."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

COMPRESSORS: list[tuple[str, list[str], list[str]]] = [
    ("gzip-9", ["gzip", "-9", "-c"], ["gzip", "-d", "-c"]),
    ("zstd-19", ["zstd", "-19", "-q", "-c"], ["zstd", "-d", "-q", "-c"]),
    ("xz-9", ["xz", "-9", "-c"], ["xz", "-d", "-c"]),
    ("brotli-11", ["brotli", "-q", "11", "-c"], ["brotli", "-d", "-c"]),
]


def iter_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(
        p for p in target.rglob("*") if p.is_file() and not p.name.startswith(".")
    )


def bench_one(data: bytes, enc_cmd: list[str], dec_cmd: list[str]) -> dict[str, float]:
    t0 = time.perf_counter()
    enc = subprocess.run(enc_cmd, input=data, capture_output=True, check=True)
    t1 = time.perf_counter()
    dec = subprocess.run(dec_cmd, input=enc.stdout, capture_output=True, check=True)
    t2 = time.perf_counter()

    if dec.stdout != data:
        raise RuntimeError(f"Round-trip mismatch for {enc_cmd[0]}")

    raw_bytes = len(data)
    comp_bytes = len(enc.stdout)
    enc_s = max(t1 - t0, 1e-9)
    dec_s = max(t2 - t1, 1e-9)
    return {
        "raw_bytes": raw_bytes,
        "comp_bytes": comp_bytes,
        "bpb": (comp_bytes * 8.0) / raw_bytes,
        "ratio": raw_bytes / max(comp_bytes, 1),
        "enc_MB_s": (raw_bytes / 1e6) / enc_s,
        "dec_MB_s": (raw_bytes / 1e6) / dec_s,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="File or corpus directory")
    parser.add_argument("--jsonl", type=Path, default=None, help="Optional JSONL output")
    args = parser.parse_args()

    files = iter_files(args.path)
    if not files:
        print(f"No files found under {args.path}", file=sys.stderr)
        return 1

    available = [
        (name, enc, dec) for name, enc, dec in COMPRESSORS if shutil.which(enc[0])
    ]
    if not available:
        print("No supported compressors found in PATH", file=sys.stderr)
        return 1

    rows: list[dict[str, object]] = []
    print(f"| {'File':<28} | {'Bytes':>10} | {'Codec':<10} | {'bpb':>6} | {'Enc MB/s':>9} | {'Dec MB/s':>9} |")
    print(f"|{'-'*30}|{'-'*12}|{'-'*12}|{'-'*8}|{'-'*11}|{'-'*11}|")

    for path in files:
        data = path.read_bytes()
        if not data:
            continue
        label = str(path.relative_to(args.path)) if args.path.is_dir() else path.name
        for name, enc, dec in available:
            res = bench_one(data, enc, dec)
            row = {"file": label, "codec": name, **res}
            rows.append(row)
            print(
                f"| {label:<28} | {res['raw_bytes']:>10} | {name:<10} | "
                f"{res['bpb']:>6.3f} | {res['enc_MB_s']:>9.2f} | {res['dec_MB_s']:>9.2f} |"
            )

    if args.jsonl:
        args.jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.jsonl.open("a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
