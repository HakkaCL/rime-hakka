#!/usr/bin/env python3
"""Zero-external-corpus public audit for HakkaCL/rime-hakka (HEB-V v0.2.0).

Runs directly from a fresh clone of `rime-hakka` (Python 3.10+, stdlib + PyYAML)
against the committed production `.dict.yaml` files and reproduces:
  1. Ten-dialect production entry counts and total dictionary mass W_d^(2);
  2. Ten-dialect x eight-pool closed-class functional regression check (n=75);
  3. Eight negative-control safety probes (0/8 top-3 intrusions);
  4. Fifteen hand-verified gold-G2P Standard Huiyang diagnostic probes via exact
     Rime unigram Viterbi decoding.

Usage:
    python3 eval/public_audit.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import compute_weights as CW  # noqa: E402

TONE_RE = re.compile(r"[1-8]+$")


def strip_tone(code: str) -> str:
    return " ".join(TONE_RE.sub("", tok) for tok in code.strip().split())


def load_rime_dict(path: Path) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int]]:
    """Parse a Rime `.dict.yaml` into `(char_weights, word_weights)`."""
    char_w: dict[tuple[str, str], int] = {}
    word_w: dict[tuple[str, str], int] = {}
    in_body = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not in_body:
            if line == "...":
                in_body = True
            continue
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        text, code, w_str = parts[0], parts[1], parts[2]
        w = int(w_str)
        target = char_w if len(text) == 1 else word_w
        key = (text, code)
        if key not in target or w > target[key]:
            target[key] = w
    return char_w, word_w


class RimeUnigramDecoder:
    """Exact Rime `script_translator` unigram Viterbi decoder over toneless input."""

    def __init__(
        self,
        char_weights: dict[tuple[str, str], int],
        word_weights: dict[tuple[str, str], int],
    ) -> None:
        self.char_weights = char_weights
        self.word_weights = word_weights
        self.W = max(1.0, float(sum(char_weights.values()) + sum(word_weights.values())))
        buckets: dict[str, dict[str, int]] = defaultdict(dict)
        max_len = 1
        for (text, code), w in char_weights.items():
            k = strip_tone(code)
            if text not in buckets[k] or w > buckets[k][text]:
                buckets[k][text] = w
        for (text, code), w in word_weights.items():
            syls = code.split()
            if len(text) != len(syls):
                continue
            k = strip_tone(code)
            if text not in buckets[k] or w > buckets[k][text]:
                buckets[k][text] = w
            if len(syls) > max_len:
                max_len = len(syls)
        self.max_len = max_len
        self.buckets: dict[str, list[tuple[str, int]]] = {
            k: sorted(v.items(), key=lambda kv: (-kv[1], kv[0]))
            for k, v in buckets.items()
        }

    def bucket_rank(self, char: str, toneless_reading: str) -> dict[str, Any]:
        cands = self.buckets.get(toneless_reading, [])
        for idx, (txt, w) in enumerate(cands, 1):
            if txt == char:
                return {
                    "present": True,
                    "rank": idx,
                    "weight": w,
                    "bucket_n": len(cands),
                    "top1": cands[0][0],
                    "top1_weight": cands[0][1],
                }
        return {
            "present": False,
            "rank": None,
            "weight": 0,
            "bucket_n": len(cands),
            "top1": cands[0][0] if cands else None,
            "top1_weight": cands[0][1] if cands else 0,
        }

    def decode(self, syls: list[str]) -> str:
        n = len(syls)
        log_W = math.log(self.W)
        dp: list[tuple[float, str] | None] = [None] * (n + 1)
        dp[0] = (0.0, "")
        for i in range(n):
            if dp[i] is None:
                continue
            base_score, base_txt = dp[i]
            for L in range(1, min(self.max_len, n - i) + 1):
                key = " ".join(syls[i : i + L])
                cands = self.buckets.get(key)
                if not cands:
                    continue
                txt, w = cands[0]
                cand_score = base_score + math.log(max(1.0, float(w))) - log_W
                cand_txt = base_txt + txt
                prev = dp[i + L]
                if prev is None or cand_score > prev[0] + 1e-12 or (
                    abs(cand_score - prev[0]) <= 1e-12 and cand_txt < prev[1]
                ):
                    dp[i + L] = (cand_score, cand_txt)
        if dp[n] is None:
            raise RuntimeError(f"Unreachable syllable sequence: {syls}")
        return dp[n][1]


def main() -> int:
    canonical = json.loads((REPO_ROOT / "eval" / "results_canonical.json").read_text(encoding="utf-8"))
    dialects_cfg = yaml.safe_load((REPO_ROOT / "presets" / "dialects.yaml").read_text(encoding="utf-8"))["dialects"]

    decoders: dict[str, RimeUnigramDecoder] = {}
    total_chars = 0
    total_words = 0

    print("=== 1. Production Dictionary Parity ===")
    expected_parity = canonical["parity"]["dialects"]
    for d in dialects_cfg:
        sid = d["id"]
        dict_path = REPO_ROOT / f"{sid}.dict.yaml"
        cw, ww = load_rime_dict(dict_path)
        dec = RimeUnigramDecoder(cw, ww)
        decoders[sid] = dec
        total_chars += len(cw)
        total_words += len(ww)
        exp = expected_parity[sid]
        assert len(cw) == exp["char_entries"], f"{sid}: char count {len(cw)} != {exp['char_entries']}"
        assert len(ww) == exp["word_entries"], f"{sid}: word count {len(ww)} != {exp['word_entries']}"
        assert int(round(dec.W)) == int(round(exp["W_d"])), f"{sid}: mass {dec.W} != {exp['W_d']}"
        print(f"  {sid:16s}  chars={len(cw):6,d}  words={len(ww):6,d}  W_d={int(dec.W):12,d}  OK")
    assert total_chars == 60_333 and total_words == 146_809
    print(f"  TOTAL: {total_chars:,d} char + {total_words:,d} word = {total_chars + total_words:,d} entries  [PASS]\n")

    print("=== 2. Ten-Dialect x Eight-Pool Functional Regression Check (n=75) ===")
    targets = canonical["functional_regression"]["targets"]
    assert len(targets) == 75
    exact_hits = 0
    single_rd_total = 0
    single_rd_hits = 0
    for t in targets:
        sid = t["dialect"]
        dec = decoders[sid]
        tless_rd = strip_tone(t["reading"])
        st = dec.bucket_rank(t["target"], tless_rd)
        exp_sys = t["systems"]["HEBV_full"]
        assert st["rank"] == exp_sys["rank"], f"Rank mismatch on {sid} {t['pool']}: {st} vs {exp_sys}"
        assert st["weight"] == exp_sys["weight"], f"Weight mismatch on {sid} {t['pool']}: {st} vs {exp_sys}"
        if st["rank"] == 1:
            exact_hits += 1
        if t.get("fixed_surface"):
            single_rd_total += 1
            if st["rank"] == 1:
                single_rd_hits += 1
    assert exact_hits == 74 and single_rd_total == 43 and single_rd_hits == 43
    print(f"  Exact Top-1: {exact_hits}/75 ({exact_hits/75*100:.2f}%) | Single-reading: {single_rd_hits}/{single_rd_total} (100.00%)  [PASS]\n")

    print("=== 3. Eight Negative-Control Safety Probes ===")
    negs = canonical["functional_regression"]["negative_controls"]
    assert len(negs) == 8
    intrusions = 0
    for row in negs:
        sid = row["dialect"]
        st = decoders[sid].bucket_rank(row["char"], row["reading"])
        exp = row["systems"]["HEBV_full"]
        assert st["rank"] == exp["rank"] and st["weight"] == exp["weight"], f"Neg mismatch: {row['dialect']} {row['char']}: {st} vs {exp}"
        if st["rank"] <= 3:
            intrusions += 1
        print(f"  {sid:16s}  {row['char']} ({row['reading']:3s})  rank=#{st['rank']:2d}/{st['bucket_n']:3d}  w={st['weight']:6,d}  OK")
    assert intrusions == 0
    print("  Top-3 intrusions: 0/8  [PASS]\n")

    print("=== 4. Fifteen Gold-G2P Standard Huiyang Diagnostic Probes ===")
    probes = json.loads((REPO_ROOT / "eval" / "huiyang_gold_probes.json").read_text(encoding="utf-8"))
    dec_hy = decoders["hakka_huiyang"]
    char_ok = char_tot = clause_ok = clause_tot = case_ok = iso_ok = 0
    for case in probes["cases"]:
        preds = []
        for cl in case["clauses"]:
            pred = dec_hy.decode(cl["toneless_syllables"])
            preds.append(pred)
            clause_tot += 1
            if pred == cl["gold"]:
                clause_ok += 1
            for g_ch, p_ch, syl in zip(cl["gold"], pred, cl["toneless_syllables"]):
                char_tot += 1
                if g_ch == p_ch:
                    char_ok += 1
                top = dec_hy.buckets.get(syl, [("", 0)])[0][0]
                if top == g_ch:
                    iso_ok += 1
        pred_full = "".join(preds)
        ok = pred_full == case["gold"]
        if ok:
            case_ok += 1
        mark = "OK" if ok else "MISS"
        print(f"  #{case['id']:2d}  gold={case['gold']:10s}  pred={pred_full:10s}  [{mark}]")
    # Note: production `.dict.yaml` uses 100% corpus priors (12/15 exact; `#15 客家話`
    # passes under full priors vs. 11/15 under the 80%-train priors in the paper).
    assert char_tot == 48 and clause_tot == 16
    assert char_ok == 43 and clause_ok == 13 and case_ok == 12 and iso_ok == 38
    print(
        f"  Production (100% priors): Char={char_ok}/{char_tot} ({char_ok/char_tot*100:.2f}%), "
        f"Clause EM={clause_ok}/{clause_tot} ({clause_ok/clause_tot*100:.2f}%), "
        f"Cases={case_ok}/15, Iso@1={iso_ok}/{char_tot} ({iso_ok/char_tot*100:.2f}%)  [PASS]\n"
        "  (Under the 80%-train priors reported in the paper: 42/48 = 87.50% Char, 11/15 exact.)\n"
    )
    print("ALL PUBLIC REPRODUCIBILITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
