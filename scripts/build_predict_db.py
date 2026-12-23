#!/usr/bin/env python3
"""Build a `librime-predict`-compatible TSV (`context\\tprediction\\tcount`).

Reads line-delimited plain text or JSONL (`{"text": ...}`) corpora and extracts
pruned 1-to-3-character continuation counts with zero external dependencies.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


def iter_texts(paths: list[Path]):
    for p in paths:
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                if p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz"):
                    txt = json.loads(s).get("text", "")
                elif "\t" in s and s.split("\t", 1)[0].isdigit():
                    txt = s.split("\t")[-1]
                else:
                    txt = s
                if len(txt) >= 2:
                    yield txt


def build_predict_tsv(
    inputs: list[Path],
    out_tsv: Path,
    *,
    max_entries: int = 65000,
    min_count: int = 2,
    max_per_context: int = 8,
    max_ctx_len: int = 3,
) -> tuple[int, int]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for txt in iter_texts(inputs):
        n = len(txt)
        for i in range(1, n):
            nxt = txt[i]
            for L in range(1, min(max_ctx_len, i) + 1):
                counts[txt[i - L : i]][nxt] += 1

    rows: list[tuple[str, str, int]] = []
    for ctx, ctr in counts.items():
        for ch, c in ctr.most_common(max_per_context):
            if c >= min_count:
                rows.append((ctx, ch, c))
    rows.sort(key=lambda x: (-x[2], -len(x[0]), x[0], x[1]))
    rows = rows[:max_entries]

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    ctxs = set()
    with out_tsv.open("w", encoding="utf-8") as f:
        f.write("# Rime predict table (HakkaCL, 1-3 char continuation counts)\n")
        for ctx, ch, c in rows:
            ctxs.add(ctx)
            f.write(f"{ctx}\t{ch}\t{c}\n")
    return len(ctxs), len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a librime-predict-compatible TSV table.")
    ap.add_argument("--input", type=Path, action="append", required=True, help="Input text/TSV/JSONL(.gz) corpus file.")
    ap.add_argument("--out", type=Path, required=True, help="Output TSV path.")
    ap.add_argument("--max-entries", type=int, default=65000, help="Maximum total rows to retain.")
    ap.add_argument("--min-count", type=int, default=2, help="Minimum transition count.")
    ap.add_argument("--max-per-context", type=int, default=8, help="Maximum predictions retained per context.")
    ap.add_argument("--max-ctx-len", type=int, default=3, help="Maximum character context length (1-4).")
    args = ap.parse_args()

    n_ctx, n_rows = build_predict_tsv(
        args.input,
        args.out,
        max_entries=args.max_entries,
        min_count=args.min_count,
        max_per_context=args.max_per_context,
        max_ctx_len=max(1, min(4, args.max_ctx_len)),
    )
    print(f"Wrote {n_rows:,} entries ({n_ctx:,} contexts) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
