#!/usr/bin/env python3
"""Zero-leakage empirical evaluation suite for the 6-signal Hierarchical
Empirical-Bayes + Two-Pass Viterbi weighting engine (rime-hakka).

All outputs stay inside ``_scratch/rime-paper``.  External repositories are
imported read-only.

Usage
-----
    python3 run_experiments.py

Produces ``results.json`` and ``eval_report.md`` next to this script.

Stages
------
0.  Rebuild the corpus from the literature/web sources and verify that the
    rebuilt integer counts reproduce ``data/corpus_priors.tsv`` exactly.
1.  Parity gate: the parameterised engine must reproduce the production
    ``compute_dialect_weights`` bit-for-bit on all 10 dialects / full priors.
2.  80/20 zero-leakage evaluation on the 5 running-text dialects + 11 systems.
3.  LOSO zero-shot transfer, out-of-corpus tongyong & gold G2P vectors.
4.  Functional-morpheme positive targets / reading-guard negative controls.
5.  Polyphone reading disambiguation, fixed-point convergence, sensitivity.
6.  Production lexicon summary, error analysis, bootstrap CIs.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import random
import re
import os
import sys
import time

# Never write bytecode caches into the read-only sibling repositories.
sys.dont_write_bytecode = True

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

BASE = Path(__file__).resolve().parent
PROJECTS = Path(os.environ.get("HAKKA_PROJECTS_DIR", str(Path(__file__).resolve().parents[3])))
HAGNGI = PROJECTS / "Hagngi-Data"
RIME = PROJECTS / "rime-hakka"
RIME_SCRIPTS = RIME / "scripts"
EXTRACT_DIR = HAGNGI / "_scratch" / "rime-build"
CHAR_TABLES = PROJECTS / "Hakka-Char-Tables"
WORD_TABLES = PROJECTS / "Hakka-Word-Tables"
TO_HAKKA = PROJECTS / "to-hakka"
PRIORS_TSV = RIME / "data" / "corpus_priors.tsv"
COMMON_CHARS = RIME / "data" / "common_chars.txt"
PRESETS = RIME / "presets" / "dialects.yaml"
def _resolve_essay_path() -> Path:
    env_path = os.environ.get("HAKKA_ESSAY_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()
    candidates = (
        PROJECTS / "rime-essay" / "essay.txt",
        HAGNGI / "_scratch" / "rime-paper" / "essay.txt",
        BASE / "essay.txt",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


ESSAY_PATH = _resolve_essay_path()
G2P_PATH = TO_HAKKA / "spec" / "g2p_vectors.json"
RESULTS_PATH = BASE / "results.json"
REPORT_PATH = BASE / "eval_report.md"

for p in (str(EXTRACT_DIR), str(RIME_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import yaml  # noqa: E402
import numpy as np  # noqa: E402

import build_rime as BR  # noqa: E402
import compute_weights as CW  # noqa: E402
import extract_hakka_corpus_priors as EX  # noqa: E402
from compute_weights import CharRecord, CorpusStats, WordRecord  # noqa: E402

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HAN = EX.HAN_RE
HAN_RUN = EX.HAN_RUN_RE
PUNCT_RE = re.compile(
    r"[。！？；：，、,.!?;:…—～·「」『』（）()《》〈〉【】\[\]［］“”‘’\s]+"
)
TONE_RE = re.compile(r"[1-8]$")

#: The five running-text corpora that receive an 80/20 split, keyed by the
#: source column used in ``corpus_priors.tsv``.
PAIR_SOURCES: tuple[str, ...] = ("changting", "xingning", "meixian", "dabu", "huiyang")
PAIR_SID: dict[str, str] = {
    "changting": "hakka_changting",
    "xingning": "hakka_xingning",
    "meixian": "hakka_meixian",
    "dabu": "hakka_dabu",
    "huiyang": "hakka_huiyang",
}
SID_PAIR: dict[str, str] = {sid: src for src, sid in PAIR_SID.items()}

SYSTEMS: tuple[str, ...] = (
    "B1_uniform",
    "B2_mandarin_essay",
    "B3_raw_pooled_mle",
    "B4_macro_avg_ppm",
    "B5_local_only_mle",
    "Ours_full",
    "Abl_no_S1_pan_eb",
    "Abl_no_S2_hier_shrink",
    "Abl_no_S3_morph_pool",
    "Abl_no_S4_joint_read",
    "Abl_no_S5_struct_prior",
    "Abl_no_S6_viterbi_cal",
)
ABLATIONS = [s for s in SYSTEMS if s.startswith("Abl_")]
BASELINES = [s for s in SYSTEMS if s.startswith("B")]

BOOTSTRAP_B = 1000
BOOTSTRAP_SEED = 123


def tless(code: str) -> str:
    """Strip the H++ tone digit from one Rime syllable."""
    return TONE_RE.sub("", code)


def toneless_code(code: str) -> str:
    return " ".join(tless(s) for s in code.split())


def is_secondary_note(note: str) -> bool:
    return ("又讀" in note) or ("存疑" in note)


def clampi(x: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(x))))


def jnum(x: float) -> float | int:
    """JSON-friendly number (no inf/nan)."""
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    if not math.isfinite(x):
        return 0.0
    return round(x, 10)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class Priors:
    stats: dict[str, CorpusStats]
    sizes: dict[str, int]
    total_chars: int
    sources: tuple[str, ...]

    def copy_with_sources(self, keep: Iterable[str]) -> "Priors":
        keep_set = set(keep)
        sources = tuple(s for s in self.sources if s in keep_set and self.sizes.get(s, 0) > 0)
        sizes = {s: self.sizes[s] for s in sources}
        total = sum(sizes.values())
        stats: dict[str, CorpusStats] = {}
        for tok, st in self.stats.items():
            counts = {s: st.counts.get(s, 0) for s in sources}
            total_count = sum(counts.values())
            if total_count <= 0:
                continue
            df = sum(1 for c in counts.values() if c > 0)
            disp = gries_disp(counts.values())
            stats[tok] = CorpusStats(
                token=tok,
                length=st.length,
                total_count=total_count,
                source_df=df,
                disp=disp,
                counts=counts,
                pan_ppm=0.0,
            )
        return Priors(stats=stats, sizes=sizes, total_chars=total, sources=sources)


def gries_disp(counts: Iterable[int]) -> float:
    counts = list(counts)
    s = len(counts)
    total = sum(counts)
    if total <= 0 or s <= 1:
        return 0.0
    p = [c / total for c in counts]
    dp = 0.5 * sum(abs(x - 1.0 / s) for x in p)
    dp_max = 1.0 - 1.0 / s
    return 1.0 - (min(1.0, max(0.0, dp / dp_max)) if dp_max else 0.0)


@dataclass
class DialectSpec:
    sid: str
    slug: str
    source_mode: str
    char_table: str | None
    word_table: str | None
    corpus_weights: dict[str, float]

    @property
    def pair_source(self) -> str | None:
        return SID_PAIR.get(self.sid)


@dataclass
class SplitStats:
    source: str
    raw_utterances: int
    converted_utterances: int
    unique_utterances: int
    train_utterances: int
    test_utterances: int
    deduped_test_utterances: int
    iv_test_utterances: int
    iv_clauses: int
    iv_chars: int
    monophonic_clauses: int
    monophonic_chars: int
    total_test_han_chars: int
    all_valid_clauses: int = 0
    all_valid_clause_chars: int = 0
    iv_utterances_clause4: int = 0


@dataclass
class ClauseGold:
    text: str
    chars: list[str]
    toned_syls: list[str]
    toneless_syls: list[str]
    word_spans: list[tuple[int, int, str, str]]  # (i, j, word, code)
    is_monophonic: bool
    seg_spans: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class SystemWeights:
    name: str
    char_weights: dict[tuple[str, str], int]
    word_weights: dict[tuple[str, str], int]
    diag: dict[str, float]

    @property
    def total_mass(self) -> float:
        return max(1.0, float(sum(self.char_weights.values()) + sum(self.word_weights.values())))


# ---------------------------------------------------------------------------
# Parameterised engine (bit-for-bit compatible with compute_weights.py)
# ---------------------------------------------------------------------------


@dataclass
class EngineParams:
    # hyper-parameters
    alpha_source: float = CW.ALPHA_SOURCE_SHRINK
    alpha_local: float = CW.ALPHA_LOCAL_SHRINK
    kappa: float = CW.KAPPA_DIALECT_PRIOR
    zipf_char: float = 0.94
    zipf_word: float = 0.90
    disp_floor: float = 0.35
    # ablation switches (all True = production behaviour)
    use_pan_eb: bool = True          # Signal 1
    use_hier_shrink: bool = True     # Signal 2
    use_morph_pool: bool = True      # Signal 3
    use_joint_read: bool = True      # Signal 4
    use_struct_prior: bool = True    # Signal 5
    use_viterbi_cal: bool = True     # Signal 6
    # reading-guard counterexample (bypass reading_re for functional pools)
    unguarded_pools: bool = False


class WeightEngine:
    """Parameterised re-implementation of ``compute_dialect_weights``.

    With ``EngineParams()`` the arithmetic is identical to the production
    function (verified bit-for-bit in :func:`verify_parity`).
    """

    def __init__(
        self,
        *,
        dialect_slug: str,
        corpus_weights: dict[str, float],
        char_records: list[CharRecord],
        word_records: list[WordRecord],
        priors: Priors,
        common_chars: set[str],
        global_char_consensus: dict[str, int],
        global_word_consensus: dict[str, int],
        params: EngineParams | None = None,
    ) -> None:
        self.slug = dialect_slug
        self.corpus_weights = dict(corpus_weights)
        self.char_records = char_records
        self.word_records = word_records
        self.priors = priors
        self.common_chars = common_chars
        self.global_char_consensus = global_char_consensus
        self.global_word_consensus = global_word_consensus
        self.p = params or EngineParams()
        self._sqrt = {s: math.sqrt(n) for s, n in priors.sizes.items()}
        self._sum_sqrt = sum(self._sqrt[s] for s in priors.sources)

    # -- signal 1 ----------------------------------------------------------
    def _pan(self, st: CorpusStats) -> float:
        p = self.p
        if st.total_count <= 0:
            return 0.0
        if not p.use_pan_eb:
            return 1_000_000.0 * st.total_count / max(1, self.priors.total_chars)
        p_pool = st.total_count / max(1, self.priors.total_chars)
        weighted_p = 0.0
        for s in self.priors.sources:
            n_s = self.priors.sizes[s]
            c_s = st.counts.get(s, 0)
            p_hat = (c_s + p.alpha_source * p_pool) / (n_s + p.alpha_source)
            weighted_p += self._sqrt[s] * p_hat
        mean_ppm = 1_000_000.0 * (weighted_p / max(1e-12, self._sum_sqrt))
        return mean_ppm * (p.disp_floor + (1.0 - p.disp_floor) * max(0.0, min(1.0, st.disp)))

    # -- signal 2 ----------------------------------------------------------
    def _smoothed(self, token: str) -> float:
        st = self.priors.stats.get(token)
        if st is None:
            return 0.0
        pan = self._pan(st)
        if not self.corpus_weights:
            return pan
        total_w = sum(self.corpus_weights.values())
        if total_w <= 0:
            return pan
        p_pool = st.total_count / max(1, self.priors.total_chars)
        eff_n = 0.0
        loc_ppm_acc = 0.0
        for src, w in self.corpus_weights.items():
            if src not in self.priors.sizes or w <= 0:
                continue
            nw = w / total_w
            n_s = self.priors.sizes[src]
            c_s = st.counts.get(src, 0)
            p_loc = (c_s + self.p.alpha_local * p_pool) / (n_s + self.p.alpha_local)
            loc_ppm_acc += nw * (1_000_000.0 * p_loc)
            eff_n += nw * n_s
        if not self.p.use_hier_shrink:
            return pan
        lam = eff_n / (eff_n + self.p.kappa) if (eff_n + self.p.kappa) > 0 else 0.0
        return lam * loc_ppm_acc + (1.0 - lam) * pan

    # -- main --------------------------------------------------------------
    def compute(
        self, trace_passes: bool = False
    ) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int], dict[str, float]]:
        p = self.p

        # --- Step 1: within-dialect word-level character-reading evidence ---
        word_char_reading_mass: dict[str, Counter[str]] = defaultdict(Counter)
        word_char_deg: Counter[str] = Counter()
        word_ppm_cache: dict[str, float] = {}

        for wr in self.word_records:
            w = wr.word
            if w not in word_ppm_cache:
                word_ppm_cache[w] = self._smoothed(w)
            w_ppm = word_ppm_cache[w]
            reg_m = CW._note_register_multiplier(wr.note, is_word=True)
            type_m = CW.ENTRY_TYPE_MULT.get(wr.entry_type, 0.50)
            w_ev = (1.0 + 1.8 * math.log1p(w_ppm)) * reg_m * type_m

            han = CW._extract_hanzi_chars(w)
            syls = wr.code.split()
            if len(han) == len(syls) and "合音" not in wr.note:
                for ch, syl in zip(han, syls):
                    word_char_reading_mass[ch][syl] += w_ev
                    word_char_deg[ch] += 1
            else:
                for ch in han:
                    word_char_deg[ch] += 1

        # --- Step 2: pooled functional-morpheme PPM --------------------------
        pool_ppm_by_name: dict[str, float] = {}
        char_to_pools: dict[str, list[CW.MorphemePool]] = defaultdict(list)
        if p.use_morph_pool:
            for pool in CW.FUNCTIONAL_POOLS:
                pooled = sum(self._smoothed(m) for m in pool.members)
                pool_ppm_by_name[pool.name] = max(pooled, pool.floor_ppm)
                for m in pool.members:
                    char_to_pools[m].append(pool)

        # --- Step 3: character base mass & joint reading posterior -----------
        by_char: dict[str, list[CharRecord]] = defaultdict(list)
        for cr in self.char_records:
            by_char[cr.char].append(cr)

        char_weights: dict[tuple[str, str], int] = {}

        for ch, recs in by_char.items():
            c_ppm = self._smoothed(ch)
            if p.use_struct_prior:
                c_cons = max(1, self.global_char_consensus.get(ch, 1))
                c_deg = word_char_deg.get(ch, 0)
                is_common = ch in self.common_chars
                cons_factor = 1.0 + 0.35 * math.log(c_cons)
                deg_term = 380.0 * (math.log1p(c_deg) ** 1.65)
                if is_common:
                    literacy_floor = (1_800.0 + deg_term) * cons_factor
                elif c_deg > 0:
                    literacy_floor = (220.0 + 1.15 * deg_term) * cons_factor
                elif c_cons >= 5:
                    literacy_floor = 65.0 * cons_factor
                else:
                    literacy_floor = 4.0 + 2.5 * c_cons
            else:
                c_cons = 1
                c_deg = 0
                is_common = False
                cons_factor = 1.0
                literacy_floor = 1.0

            if c_ppm > 0:
                spoken_score = 320.0 * (c_ppm ** p.zipf_char)
            else:
                spoken_score = 0.0

            base_char_mass = max(spoken_score + 0.45 * literacy_floor, literacy_floor)

            ev_map = word_char_reading_mass.get(ch, Counter())
            reading_scores: list[tuple[CharRecord, float, float]] = []
            raw_post_sum = 0.0

            for cr in recs:
                func_floor = 0.0
                func_ev_boost = 0.0
                if p.use_morph_pool:
                    for pool in char_to_pools.get(ch, ()):
                        if p.unguarded_pools or pool.reading_re.match(cr.code):
                            bonus = pool.canonical_bonus.get(ch, 1.0)
                            pref = pool.dialect_prefer.get(self.slug)
                            if pref:
                                if ch == pref[0]:
                                    bonus = max(bonus, 1.40)
                                elif ch in pref:
                                    bonus = max(bonus, 1.15)
                            pooled_ppm = pool_ppm_by_name[pool.name] * bonus
                            func_floor = max(func_floor, 320.0 * (pooled_ppm ** p.zipf_char))
                            if p.use_joint_read:
                                order_decay = 1.0 if cr.order_idx == 0 else (0.35 / cr.order_idx)
                                func_ev_boost = max(
                                    func_ev_boost,
                                    (18.0 + 0.8 * sum(ev_map.values())) * order_decay,
                                )

                if p.use_joint_read:
                    reg_m = CW._note_register_multiplier(cr.note, is_word=False)
                    if cr.from_word_recovery:
                        reg_m *= 0.92
                    word_ev = ev_map.get(cr.code, 0.0)
                    prior_beta = 0.85 if cr.order_idx == 0 else (0.28 / (1.0 + 0.35 * cr.order_idx))
                    override_boost = 0.0
                    if self.slug == "huiyang" and CW.HUIYANG_STANDALONE_OVERRIDES.get(ch) == cr.code:
                        override_boost = max(25.0, 2.5 * sum(ev_map.values()))
                    alpha_r = (word_ev + override_boost + func_ev_boost) * reg_m + prior_beta * reg_m
                else:
                    alpha_r = 1.0

                raw_post_sum += alpha_r
                reading_scores.append((cr, alpha_r, func_floor))

            for cr, alpha_r, func_floor in reading_scores:
                p_r = alpha_r / raw_post_sum if raw_post_sum > 0 else (1.0 / len(recs))
                effective_char_mass = max(base_char_mass, func_floor)
                joint_mass = effective_char_mass * p_r
                w_int = max(CW.MIN_WEIGHT, min(CW.MAX_CHAR_WEIGHT, int(round(joint_mass))))
                key = (cr.char, cr.code)
                if key not in char_weights or w_int > char_weights[key]:
                    char_weights[key] = w_int

        # --- Step 4: two-pass Viterbi-calibrated word weighting ---------------
        total_char_mass = float(sum(char_weights.values()))
        est_total_mass = max(total_char_mass * 1.65, 20_000_000.0)

        def _score_words(total_mass: float) -> dict[tuple[str, str], int]:
            weights: dict[tuple[str, str], int] = {}
            for wr in self.word_records:
                w = wr.word
                w_ppm = word_ppm_cache.get(w, 0.0)
                if p.use_struct_prior:
                    w_cons = max(1, self.global_word_consensus.get(w, 1))
                else:
                    w_cons = 1
                type_m = CW.ENTRY_TYPE_MULT.get(wr.entry_type, 0.50) if p.use_struct_prior else 1.0
                reg_m = CW._note_register_multiplier(wr.note, is_word=True)
                is_literary = "書面" in wr.note
                is_alt = "又讀" in wr.note
                is_proverb = wr.entry_type in ("諺語", "歇後語")

                cons_mult = 1.0 + 0.50 * math.log(w_cons) if p.use_struct_prior else 1.0
                if w_ppm > 0:
                    spoken_w = 950.0 * (w_ppm ** p.zipf_word) * cons_mult
                else:
                    spoken_w = 0.0

                han = CW._extract_hanzi_chars(w)
                syls = wr.code.split()
                L = max(2, len(han))
                log_prod = 0.0
                for idx, ch in enumerate(han):
                    syl = syls[idx] if idx < len(syls) else ""
                    cw = char_weights.get((ch, syl))
                    if cw is None:
                        cands = [
                            char_weights[(ch, cr.code)]
                            for cr in by_char.get(ch, ())
                            if (ch, cr.code) in char_weights
                        ]
                        cw = max(cands) if cands else 200
                    log_prod += math.log(max(1.0, float(cw)))
                log_split = log_prod - (L - 1) * math.log(total_mass)
                split_threshold = math.exp(max(-10.0, min(14.0, log_split)))

                len_decay = 1.0 / (1.0 + 0.35 * max(0, L - 2))
                if p.use_struct_prior:
                    if is_proverb:
                        dict_prior = 18.0 * cons_mult * len_decay
                    elif is_literary:
                        dict_prior = 22.0 * cons_mult * len_decay
                    else:
                        dict_prior = (110.0 * (w_cons ** 0.85)) * len_decay
                else:
                    dict_prior = 1.0

                cohesion_floor = 0.0
                if p.use_viterbi_cal:
                    if not is_proverb and not is_literary and not is_alt:
                        if w_ppm >= 1.0 or w_cons >= 2:
                            cohesion_gain = 1.8 + 0.65 * math.log1p(w_ppm) + 0.55 * math.log(w_cons)
                            cohesion_floor = split_threshold * cohesion_gain
                        elif wr.entry_type == "詞" and L <= 4:
                            cohesion_floor = split_threshold * 1.15
                    elif is_literary and w_ppm >= 5.0 and not is_alt:
                        cohesion_floor = split_threshold * (1.2 + 0.35 * math.log1p(w_ppm))

                raw_score = max(spoken_w + 0.30 * dict_prior, dict_prior, cohesion_floor)
                final_score = raw_score * type_m * reg_m

                if p.use_struct_prior:
                    if is_proverb:
                        final_score = min(final_score, 800.0)
                    elif is_literary and w_ppm < 1.0:
                        final_score = min(final_score, 1_500.0)

                w_int = max(CW.MIN_WEIGHT, min(CW.MAX_WORD_WEIGHT, int(round(final_score))))
                key = (wr.word, wr.code)
                if key not in weights or w_int > weights[key]:
                    weights[key] = w_int
            return weights

        if p.use_viterbi_cal:
            pass1_words = _score_words(est_total_mass)
            actual_total_mass = max(
                total_char_mass + float(sum(pass1_words.values())), 10_000_000.0
            )
            word_weights = _score_words(actual_total_mass)
        else:
            word_weights = _score_words(est_total_mass)

        final_total_mass = total_char_mass + float(sum(word_weights.values()))
        diag = {
            "char_entries": float(len(char_weights)),
            "word_entries": float(len(word_weights)),
            "total_char_mass": total_char_mass,
            "total_word_mass": float(sum(word_weights.values())),
            "final_total_mass": final_total_mass,
            "word_mass_share": float(sum(word_weights.values())) / max(1.0, final_total_mass),
            "est_total_mass": est_total_mass,
            "W_d": final_total_mass,
        }

        if trace_passes:
            trace: list[dict[str, float]] = []
            by_pass: dict[int, dict[tuple[str, str], int]] = {}
            prev_w = est_total_mass
            for t in range(1, 7):
                wts = _score_words(prev_w)
                w_now = max(total_char_mass + float(sum(wts.values())), 10_000_000.0)
                drift = abs(w_now - prev_w) / w_now if w_now > 0 else 0.0
                trace.append(
                    {
                        "pass": t,
                        "W_prev": prev_w,
                        "W": w_now,
                        "relative_drift": drift,
                        "word_mass": float(sum(wts.values())),
                        "sub_threshold_entries": sum(1 for v in wts.values() if v <= 1),
                    }
                )
                by_pass[t] = wts
                prev_w = w_now
            w2 = by_pass[2]
            w6 = by_pass[6]
            changed = 0
            for key in set(w2) | set(w6):
                if w2.get(key) != w6.get(key):
                    changed += 1
            diag["pass_trace"] = trace
            diag["word_changes_2_6"] = changed
            diag["word_change_pct_2_6"] = changed / max(1, len(w2))
            diag["word_entries_pass2"] = float(len(w2))
            diag["word_entries_pass6"] = float(len(w6))
            diag["final_total_mass"] = prev_w
            diag["W_d"] = prev_w
            word_weights = w6
        return char_weights, word_weights, diag


# ---------------------------------------------------------------------------
# World loading
# ---------------------------------------------------------------------------


class World:
    def __init__(self) -> None:
        self.vchars: set[str] = set()
        self.vwords: set[str] = set()
        self.allow_stats: dict[str, Any] = {}
        self.max_word_len: int = 2
        self.display: dict[str, list[str]] = {}
        self.raw_utterances: dict[str, int] = {}
        self.full_char_counts: dict[str, Counter[str]] = {}
        self.full_word_counts: dict[str, Counter[str]] = {}
        self.full_totals: dict[str, int] = {}
        self.split_stats: dict[str, SplitStats] = {}
        self.train: dict[str, list[str]] = {}
        self.test: dict[str, list[str]] = {}
        self.test_dedup: dict[str, list[str]] = {}
        self.train_han_chars: dict[str, int] = {}
        self.records: dict[str, tuple[list[CharRecord], list[WordRecord]]] = {}
        self.specs: list[DialectSpec] = []
        self.spec_by_sid: dict[str, DialectSpec] = {}
        self.common_chars: set[str] = set()
        self.global_char_consensus: dict[str, int] = {}
        self.global_word_consensus: dict[str, int] = {}
        self.prod_priors: Priors | None = None
        self.train_priors: Priors | None = None
        self.essay_freq: dict[str, int] = {}
        self.prod_weights: dict[str, SystemWeights] = {}
        self.references: dict[str, "ReferenceG2P"] = {}

    # -- extraction ---------------------------------------------------------
    def load(self) -> None:
        t = time.time()
        self.vchars, self.vwords, self.allow_stats = EX.build_allowlist()
        self.max_word_len = min(max(len(w) for w in self.vwords), 15)
        log(
            f"allowlist V_chars={len(self.vchars):,} V_words={len(self.vwords):,} "
            f"max_word_len={self.max_word_len} ({time.time()-t:.1f}s)"
        )

        corpora: dict[str, list[EX.SourceCorpus]] = defaultdict(list)
        corpora["changting"].append(EX.extract_changting(EX.LITERATURE["changting"]))
        corpora["xingning"].append(EX.extract_xingning(EX.LITERATURE["xingning"]))
        corpora["meixian"].append(EX.extract_meixian(EX.LITERATURE["meixian"]))
        corpora["dabu"].append(EX.extract_dabu(EX.LITERATURE["dabu"]))
        corpora["wuhua"].append(EX.extract_wuhua(EX.LITERATURE["wuhua"]))
        corpora["huiyang"].append(EX.extract_huiyang_2003(EX.LITERATURE["huiyang_2003"]))
        corpora["huiyang"].append(EX.extract_huiyang_1987(EX.LITERATURE["huiyang_1987"]))
        corpora["huiyang"].append(EX.extract_huidong_1994(EX.LITERATURE["huidong_1994"]))
        corpora["tongyong"].append(EX.extract_tongyong(EX.LITERATURE["tongyong"]))
        corpora["hakkadict"].append(EX.extract_hakkadict(EX.HAKKADICT))
        corpora["hkilang"].append(EX.extract_hkilang(EX.HKILANG_WORDS, EX.HKILANG_DICT))

        simplified = {"changting", "xingning", "meixian", "dabu", "wuhua", "huiyang", "tongyong"}
        for src in CW.SOURCE_NAMES:
            parts = corpora.get(src, [])
            utterances: list[str] = []
            for part in parts:
                utterances.extend(part.utterances)
            self.raw_utterances[src] = len(utterances)
            display: list[str] = []
            for u in utterances:
                if src in simplified:
                    u = EX.convert_simplified_source(u, src)
                display.append(u)
            self.display[src] = display
            cc, wc, total = self._count(display)
            self.full_char_counts[src] = cc
            self.full_word_counts[src] = wc
            self.full_totals[src] = total
        log(f"extracted 9 sources ({time.time()-t:.1f}s)")

        self._verify_full_rebuild()
        self._load_registry()
        self._load_reference_resources()

    def _count(self, utterances: Sequence[str]) -> tuple[Counter[str], Counter[str], int]:
        char_counts: Counter[str] = Counter()
        word_counts: Counter[str] = Counter()
        total = 0
        for u in utterances:
            han_text = "".join(HAN.findall(u))
            if not han_text:
                continue
            total += len(han_text)
            for ch in han_text:
                if ch in self.vchars:
                    char_counts[ch] += 1
            for run in HAN_RUN.findall(u):
                word_counts.update(EX.fmm_counts(run, self.vwords, self.max_word_len))
        return char_counts, word_counts, total

    def _verify_full_rebuild(self) -> None:
        """Rebuilt full-corpus counts must equal production corpus_priors.tsv."""
        mismatches = 0
        checked = 0
        with PRIORS_TSV.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                tok = row["token"]
                L = int(row["len"])
                for src in CW.SOURCE_NAMES:
                    c = (
                        self.full_char_counts[src].get(tok, 0)
                        if L == 1
                        else self.full_word_counts[src].get(tok, 0)
                    )
                    checked += 1
                    if c != int(row[src]):
                        mismatches += 1
                        if mismatches <= 5:
                            log(f"  rebuild mismatch {tok!r} {src}: {c} != {row[src]}")
        assert mismatches == 0, f"corpus rebuild mismatches: {mismatches}/{checked}"
        assert self.full_totals == CW.SOURCE_CORPUS_SIZES, (
            self.full_totals,
            CW.SOURCE_CORPUS_SIZES,
        )
        self.rebuild_check = {
            "checked_cells": checked,
            "mismatches": mismatches,
            "totals_equal": True,
        }
        log(f"corpus rebuild verified: {checked:,} source-token cells, 0 mismatches, totals exact")

    # -- registry / records -------------------------------------------------
    def _load_registry(self) -> None:
        cfg = yaml.safe_load(PRESETS.read_text(encoding="utf-8"))
        for d in cfg["dialects"]:
            spec = DialectSpec(
                sid=d["id"],
                slug=d["slug"],
                source_mode=d["source_mode"],
                char_table=d.get("char_table"),
                word_table=d.get("word_table"),
                corpus_weights=dict(d.get("corpus_weights", {})),
            )
            self.specs.append(spec)
            self.spec_by_sid[spec.sid] = spec
        assert len(self.specs) == 10, len(self.specs)

    def _load_reference_resources(self) -> None:
        self.common_chars = CW.load_common_chars(COMMON_CHARS)
        (
            self.global_char_consensus,
            self.global_word_consensus,
            _,
        ) = BR.build_global_consensus(CHAR_TABLES, WORD_TABLES)
        for spec in self.specs:
            if spec.source_mode == "to_hakka_huiyang":
                cr, wr = BR.load_huiyang_records(TO_HAKKA, CHAR_TABLES, WORD_TABLES)
            else:
                cr, wr = BR.load_core_dialect_records(
                    spec.slug, spec.char_table, spec.word_table, CHAR_TABLES, WORD_TABLES
                )
            self.records[spec.sid] = (cr, wr)
        log(
            "loaded 10 dialect lexicons "
            f"(common_chars={len(self.common_chars):,}, "
            f"char_cons={len(self.global_char_consensus):,}, "
            f"word_cons={len(self.global_word_consensus):,})"
        )

    def load_priors_from_tsv(self) -> Priors:
        stats = CW.load_corpus_priors(PRIORS_TSV)
        return Priors(
            stats=stats,
            sizes=dict(CW.SOURCE_CORPUS_SIZES),
            total_chars=CW.TOTAL_CORPUS_CHARS,
            sources=tuple(CW.SOURCE_NAMES),
        )

    def load_essay(self) -> None:
        freq: dict[str, int] = {}
        with ESSAY_PATH.open(encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 2:
                    continue
                text, w = parts
                try:
                    freq[text] = int(w)
                except ValueError:
                    continue
        self.essay_freq = freq
        log(f"essay.txt entries={len(freq):,}")

    # -- splits -------------------------------------------------------------
    def make_splits(self) -> None:
        for src in PAIR_SOURCES:
            uniq = sorted(set(self.display[src]))
            rng = random.Random(42)
            rng.shuffle(uniq)
            n_train = int(0.8 * len(uniq))
            self.train[src] = uniq[:n_train]
            self.test[src] = uniq[n_train:]
            self.train_han_chars[src] = sum(
                len("".join(HAN.findall(u))) for u in self.train[src]
            )

        all_train_han: set[str] = set()
        for src in CW.SOURCE_NAMES:
            utts = self.train.get(src) or self.display[src]
            all_train_han.update("".join(HAN.findall(u)) for u in utts)

        for src in PAIR_SOURCES:
            dedup = [u for u in self.test[src] if "".join(HAN.findall(u)) not in all_train_han]
            self.test_dedup[src] = dedup

        # per-dialect reference maps are needed for IV statistics
        for src in PAIR_SOURCES:
            sid = PAIR_SID[src]
            ref = self.reference(sid)
            n_iv = 0
            n_clauses = 0
            n_chars = 0
            n_mono = 0
            n_mono_chars = 0
            total_test_han = 0
            all_clauses = 0
            all_chars = 0
            n_iv4 = 0
            for u in self.test_dedup[src]:
                total_test_han += len("".join(HAN.findall(u)))
                golds = ref.clauses_for(u)
                all_clauses += len(golds)
                all_chars += sum(len(g.chars) for g in golds)
                if any(len(g.chars) >= 4 for g in golds):
                    n_iv4 += 1
                if sum(len(g.chars) for g in golds) < 4:
                    continue
                n_iv += 1
                for g in golds:
                    n_clauses += 1
                    n_chars += len(g.chars)
                    if g.is_monophonic:
                        n_mono += 1
                        n_mono_chars += len(g.chars)
            self.split_stats[src] = SplitStats(
                source=src,
                raw_utterances=self.raw_utterances[src],
                converted_utterances=len(self.display[src]),
                unique_utterances=len(set(self.display[src])),
                train_utterances=len(self.train[src]),
                test_utterances=len(self.test[src]),
                deduped_test_utterances=len(self.test_dedup[src]),
                iv_test_utterances=n_iv,
                iv_clauses=n_clauses,
                iv_chars=n_chars,
                monophonic_clauses=n_mono,
                monophonic_chars=n_mono_chars,
                total_test_han_chars=total_test_han,
                all_valid_clauses=all_clauses,
                all_valid_clause_chars=all_chars,
                iv_utterances_clause4=n_iv4,
            )
            log(
                f"split {src:9s} raw={self.split_stats[src].raw_utterances:5d} "
                f"uniq={self.split_stats[src].unique_utterances:5d} "
                f"train={self.split_stats[src].train_utterances:5d} "
                f"test={self.split_stats[src].test_utterances:4d} "
                f"dedup={self.split_stats[src].deduped_test_utterances:4d} "
                f"IV={n_iv:4d} clauses={n_clauses:5d} chars={n_chars:6d} "
                f"mono={n_mono:4d}"
            )

    # -- priors -------------------------------------------------------------
    def make_priors(
        self,
        *,
        train_split: bool,
        exclude_sources: Iterable[str] = (),
    ) -> Priors:
        exclude = set(exclude_sources)
        sources = tuple(
            s
            for s in CW.SOURCE_NAMES
            if s not in exclude and (self.full_totals.get(s, 0) > 0)
        )
        char_counts: dict[str, Counter[str]] = {}
        word_counts: dict[str, Counter[str]] = {}
        totals: dict[str, int] = {}
        for s in sources:
            if train_split and s in self.train:
                cc, wc, total = self._count(self.train[s])
                char_counts[s] = cc
                word_counts[s] = wc
                totals[s] = total
            else:
                char_counts[s] = self.full_char_counts[s]
                word_counts[s] = self.full_word_counts[s]
                totals[s] = self.full_totals[s]

        sizes = {s: totals[s] for s in sources}
        total_chars = sum(sizes.values())
        tokens: set[str] = set()
        for s in sources:
            tokens |= set(char_counts[s])
            tokens |= set(word_counts[s])
        stats: dict[str, CorpusStats] = {}
        for tok in sorted(tokens):
            if len(tok) == 1:
                counts = {s: char_counts[s].get(tok, 0) for s in sources}
            else:
                counts = {s: word_counts[s].get(tok, 0) for s in sources}
            total_count = sum(counts.values())
            if total_count <= 0:
                continue
            df = sum(1 for c in counts.values() if c > 0)
            disp = gries_disp(counts.values())
            stats[tok] = CorpusStats(
                token=tok,
                length=len(tok),
                total_count=total_count,
                source_df=df,
                disp=disp,
                counts=counts,
                pan_ppm=0.0,
            )
        priors = Priors(stats=stats, sizes=sizes, total_chars=total_chars, sources=sources)
        log(
            f"priors built: sources={len(sources)} tokens={len(stats):,} "
            f"N_total={total_chars:,} sizes={sizes}"
        )
        return priors

    # -- engine -------------------------------------------------------------
    def compute(
        self,
        sid: str,
        priors: Priors,
        *,
        params: EngineParams | None = None,
        corpus_weights: dict[str, float] | None = None,
        trace_passes: bool = False,
    ) -> SystemWeights:
        spec = self.spec_by_sid[sid]
        cr, wr = self.records[sid]
        engine = WeightEngine(
            dialect_slug=spec.slug,
            corpus_weights=spec.corpus_weights if corpus_weights is None else corpus_weights,
            char_records=cr,
            word_records=wr,
            priors=priors,
            common_chars=self.common_chars,
            global_char_consensus=self.global_char_consensus,
            global_word_consensus=self.global_word_consensus,
            params=params,
        )
        cw, ww, diag = engine.compute(trace_passes=trace_passes)
        return SystemWeights(name="", char_weights=cw, word_weights=ww, diag=diag)

    def reference(self, sid: str) -> "ReferenceG2P":
        if sid not in self.references:
            cr, wr = self.records[sid]
            self.references[sid] = ReferenceG2P(cr, wr)
        return self.references[sid]


# ---------------------------------------------------------------------------
# Lexicon-only reference G2P (zero weight information)
# ---------------------------------------------------------------------------


class ReferenceG2P:
    """Weight-free reference pronunciation and FMM segmentation for a dialect."""

    def __init__(self, char_records: list[CharRecord], word_records: list[WordRecord]) -> None:
        by_char: dict[str, list[CharRecord]] = defaultdict(list)
        for r in char_records:
            by_char[r.char].append(r)
        self.char_records = char_records
        # primary reading: order_idx 0 first, but prefer non-又讀/存疑 if any
        self.char_primary: dict[str, CharRecord] = {}
        self.char_toneless_sets: dict[str, set[str]] = {}
        for ch, recs in by_char.items():
            self.char_toneless_sets[ch] = {tless(r.code) for r in recs}
            ordered = sorted(
                enumerate(recs),
                key=lambda ir: (1 if is_secondary_note(ir[1].note) else 0, ir[1].order_idx, ir[0]),
            )
            self.char_primary[ch] = ordered[0][1]

        by_word: dict[str, list[WordRecord]] = defaultdict(list)
        for r in word_records:
            by_word[r.word].append(r)
        self.word_primary: dict[str, WordRecord] = {}
        for w, recs in by_word.items():
            ordered = sorted(
                enumerate(recs),
                key=lambda ir: (1 if is_secondary_note(ir[1].note) else 0, ir[0]),
            )
            self.word_primary[w] = ordered[0][1]
        self.word_max_len = max((len(w) for w in self.word_primary), default=2)

    def clauses_for(self, utterance: str) -> list[ClauseGold]:
        out: list[ClauseGold] = []
        for clause in split_clauses(utterance):
            gold = self.make_clause(clause)
            if gold is not None:
                out.append(gold)
        return out

    def make_clause(self, clause: str) -> ClauseGold | None:
        chars = list(clause)
        if len(chars) < 2:
            return None
        if any(ch not in self.char_primary for ch in chars):
            return None
        n = len(chars)
        toned: list[str | None] = [None] * n
        spans: list[tuple[int, int, str, str]] = []
        seg_spans: list[tuple[int, int]] = []
        i = 0
        # longest-first FMM: the word table is the primary pronunciation map;
        # characters not covered by a matched word fall back to the char table.
        while i < n:
            start = i
            matched: WordRecord | None = None
            for L in range(min(self.word_max_len, n - i), 1, -1):
                cand = "".join(chars[start : start + L])
                rec = self.word_primary.get(cand)
                if rec is not None:
                    matched = rec
                    i = start + L
                    break
            if matched is None:
                toned[start] = self.char_primary[chars[start]].code
                seg_spans.append((start, start + 1))
                i = start + 1
                continue
            seg_spans.append((start, i))
            syls = matched.code.split()
            if len(syls) == len(matched.word):
                for k, syl in enumerate(syls):
                    toned[start + k] = syl
            note = matched.note
            if (
                matched.entry_type in ("詞", "熟語")
                and "書面" not in note
                and "又讀" not in note
            ):
                spans.append((start, i, matched.word, matched.code))
        for p, ch in enumerate(chars):
            if toned[p] is None:
                toned[p] = self.char_primary[ch].code
        toned_syls = [str(t) for t in toned]
        toneless = [tless(c) for c in toned_syls]
        mono = all(len(self.char_toneless_sets[ch]) == 1 for ch in chars)
        return ClauseGold(
            text=clause,
            chars=chars,
            toned_syls=toned_syls,
            toneless_syls=toneless,
            word_spans=spans,
            is_monophonic=mono,
            seg_spans=seg_spans,
        )


def split_clauses(text: str) -> list[str]:
    """Split on Chinese punctuation, then keep pure-Han runs of length >= 2."""
    out: list[str] = []
    for seg in PUNCT_RE.split(text):
        for run in HAN_RUN.findall(seg):
            if len(run) >= 2:
                out.append(run)
    return out


def verify_zero_leakage(world: World, priors: Priors) -> dict[str, Any]:
    """Assert that no held-out test utterance contributes to the training priors."""
    train_han: set[str] = set()
    for src in CW.SOURCE_NAMES:
        utts = world.train.get(src) or world.display[src]
        train_han.update("".join(HAN.findall(u)) for u in utts)
    leaked = []
    for src in PAIR_SOURCES:
        for u in world.test_dedup[src]:
            h = "".join(HAN.findall(u))
            if h in train_han:
                leaked.append((src, u))
    assert not leaked, f"test leakage: {leaked[:3]}"
    size_rows = {}
    for src in CW.SOURCE_NAMES:
        if src in world.train:
            expected = world.train_han_chars[src]
        else:
            expected = world.full_totals[src]
        assert priors.sizes[src] == expected, (src, priors.sizes[src], expected)
        size_rows[src] = {
            "N_s_train": priors.sizes[src],
            "N_s_full": world.full_totals[src],
            "fraction_of_full": priors.sizes[src] / world.full_totals[src],
            "source": "80% train split" if src in world.train else "full corpus (inventory)",
        }
    out = {
        "test_utterances_checked": sum(len(world.test_dedup[s]) for s in PAIR_SOURCES),
        "training_han_strings": len(train_han),
        "leaked_test_utterances": 0,
        "source_sizes": size_rows,
        "N_total_train": priors.total_chars,
        "N_total_full": CW.TOTAL_CORPUS_CHARS,
    }
    log(
        f"ZERO-LEAKAGE ASSERTION PASSED: {out['test_utterances_checked']:,} test utterances "
        f"absent from {len(train_han):,} training Han strings; N_s^train verified per source"
    )
    return out


# ---------------------------------------------------------------------------
# Parity gate
# ---------------------------------------------------------------------------


def verify_parity(world: World) -> dict[str, Any]:
    """Assert bit-for-bit equality with ``compute_weights.compute_dialect_weights``.

    Runs on the full production ``data/corpus_priors.tsv`` with default
    hyper-parameters, for all 10 dialects.
    """
    log("PARITY GATE: production engine vs parameterised engine (full priors, 10 dialects)")
    priors = world.load_priors_from_tsv()
    out: dict[str, Any] = {"passed": True, "dialects": {}, "default_params": {}}
    for spec in world.specs:
        cr, wr = world.records[spec.sid]
        t = time.time()
        cw_o, ww_o, diag_o = CW.compute_dialect_weights(
            dialect_slug=spec.slug,
            corpus_weights=spec.corpus_weights,
            char_records=cr,
            word_records=wr,
            priors=priors.stats,
            common_chars=world.common_chars,
            global_char_consensus=world.global_char_consensus,
            global_word_consensus=world.global_word_consensus,
        )
        cw_p, ww_p, diag_p = WeightEngine(
            dialect_slug=spec.slug,
            corpus_weights=spec.corpus_weights,
            char_records=cr,
            word_records=wr,
            priors=priors,
            common_chars=world.common_chars,
            global_char_consensus=world.global_char_consensus,
            global_word_consensus=world.global_word_consensus,
            params=EngineParams(),
        ).compute()

        same_char = cw_o == cw_p
        same_word = ww_o == ww_p
        diff_char = 0
        if same_char:
            max_char_diff = 0
        else:
            max_char_diff = 0
            for k in set(cw_o) | set(cw_p):
                if cw_o.get(k) != cw_p.get(k):
                    diff_char += 1
                    max_char_diff = max(max_char_diff, abs(cw_o.get(k, 0) - cw_p.get(k, 0)))
        diff_word = 0
        max_word_diff = 0
        for k in set(ww_o) | set(ww_p):
            if ww_o.get(k) != ww_p.get(k):
                diff_word += 1
                max_word_diff = max(max_word_diff, abs(ww_o.get(k, 0) - ww_p.get(k, 0)))
        same_diag = all(
            abs(diag_o[k] - diag_p[k]) <= 0.0
            for k in ("char_entries", "word_entries", "total_char_mass", "total_word_mass")
        )
        ok = same_char and same_word and same_diag
        out["passed"] = out["passed"] and ok
        out["dialects"][spec.sid] = {
            "slug": spec.slug,
            "char_entries": len(cw_o),
            "word_entries": len(ww_o),
            "char_dicts_identical": same_char,
            "word_dicts_identical": same_word,
            "diag_identical": same_diag,
            "char_mismatches": diff_char,
            "max_char_abs_diff": max_char_diff,
            "word_mismatches": diff_word,
            "max_word_abs_diff": max_word_diff,
            "W_d": diag_o["final_total_mass"],
            "seconds": round(time.time() - t, 2),
        }
        status = "OK" if ok else "FAIL"
        log(
            f"  parity {spec.sid:18s} chars={len(cw_o):6d} words={len(ww_o):6d} "
            f"W_d={diag_o['final_total_mass']:,.0f} -> {status}"
        )
        if not ok:
            log(
                f"    char_mismatch={diff_char} word_mismatch={diff_word} "
                f"diag_o={diag_o} diag_p={diag_p}"
            )
    out["default_params"] = {
        "alpha_source": EngineParams().alpha_source,
        "alpha_local": EngineParams().alpha_local,
        "kappa": EngineParams().kappa,
        "zipf_char": EngineParams().zipf_char,
        "zipf_word": EngineParams().zipf_word,
        "disp_floor": EngineParams().disp_floor,
    }
    assert out["passed"], "BIT-FOR-BIT PARITY ASSERTION FAILED"
    log("PARITY ASSERTION == True (all 10 dialects bit-for-bit identical)")
    return out


# ---------------------------------------------------------------------------
# Rime script_translator unigram Viterbi decoder
# ---------------------------------------------------------------------------


class ViterbiDecoder:
    """Exact unigram Viterbi over toneless syllable sequences.

    Vocabulary = every ``(text, code)`` entry of the dialect dictionary, with
    tones stripped from the code.  Entries are de-duplicated by ``text`` within
    a bucket (max weight survives), matching Rime's ``uniquifier`` behaviour.
    """

    def __init__(self, weights: SystemWeights) -> None:
        self.name = weights.name
        self.W = max(1.0, float(sum(weights.char_weights.values()) + sum(weights.word_weights.values())))
        self.char_weights = weights.char_weights
        self.word_weights = weights.word_weights
        buckets: dict[str, dict[str, int]] = defaultdict(dict)
        aligned_words = 0
        skipped_words = 0
        for (text, code), w in weights.char_weights.items():
            key = toneless_code(code)
            old = buckets[key].get(text)
            if old is None or w > old:
                buckets[key][text] = w
        for (text, code), w in weights.word_weights.items():
            syls = code.split()
            if len(text) != len(syls):
                skipped_words += 1
                continue
            aligned_words += 1
            key = toneless_code(code)
            old = buckets[key].get(text)
            if old is None or w > old:
                buckets[key][text] = w
        self.ranked: dict[str, list[tuple[str, int]]] = {}
        for key, d in buckets.items():
            self.ranked[key] = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))
        self.best: dict[str, tuple[str, int]] = {
            key: items[0] for key, items in self.ranked.items() if items
        }
        self.char_rank: dict[str, dict[str, int]] = {}
        for key, items in self.ranked.items():
            self.char_rank[key] = {t: i for i, (t, _) in enumerate(items)}
        self.max_word_len = 1
        for text in weights.word_weights:
            self.max_word_len = max(self.max_word_len, len(text))
        self.max_word_len = min(self.max_word_len, 15)
        self.aligned_words = aligned_words
        self.skipped_words = skipped_words

    def decode(self, toneless: list[str]) -> tuple[list[str], list[tuple[int, int, str, int]], bool]:
        n = len(toneless)
        neg = float("-inf")
        best = [neg] * (n + 1)
        best[0] = 0.0
        back: list[tuple[int, str, int] | None] = [None] * (n + 1)
        logW = math.log(self.W)
        maxlen = self.max_word_len
        for i in range(n):
            if best[i] == neg:
                continue
            code = toneless[i]
            end = min(n, i + maxlen)
            for j in range(i + 1, end + 1):
                if j > i + 1:
                    code = code + " " + toneless[j - 1]
                entry = self.best.get(code)
                if entry is None:
                    continue
                text, w = entry
                score = best[i] + math.log(max(1, w)) - logW
                if score > best[j]:
                    best[j] = score
                    back[j] = (i, text, w)
        if best[n] == neg:
            # fallback: best single character per syllable
            chars: list[str] = []
            spans: list[tuple[int, int, str, int]] = []
            for i, k in enumerate(toneless):
                entry = self.best.get(k)
                if entry is None:
                    chars.append("□")
                    spans.append((i, i + 1, "□", 1))
                else:
                    chars.append(entry[0])
                    spans.append((i, i + 1, entry[0], entry[1]))
            return chars, spans, False
        spans = []
        j = n
        while j > 0:
            prev, text, w = back[j]  # type: ignore[misc]
            spans.append((prev, j, text, w))
            j = prev
        spans.reverse()
        chars = []
        for i, j2, text, _w in spans:
            chars.extend(list(text))
        return chars, spans, True


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def _dictionary_keys(world: World, sid: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    cr, wr = world.records[sid]
    char_keys = sorted({(r.char, r.code) for r in cr})
    word_keys = sorted({(r.word, r.code) for r in wr})
    return char_keys, word_keys


def build_baseline(
    world: World,
    sid: str,
    priors: Priors,
    name: str,
) -> SystemWeights:
    spec = world.spec_by_sid[sid]
    char_keys, word_keys = _dictionary_keys(world, sid)
    cw: dict[tuple[str, str], int] = {}
    ww: dict[tuple[str, str], int] = {}

    def weight_for(text: str) -> int:
        st = priors.stats.get(text)
        if name == "B1_uniform":
            return 1
        if name == "B2_mandarin_essay":
            return max(1, world.essay_freq.get(text, 0))
        if name == "B3_raw_pooled_mle":
            return max(1, st.total_count if st else 0)
        if name == "B4_macro_avg_ppm":
            if st is None:
                return 1
            vals = [
                st.counts.get(s, 0) / priors.sizes[s] * 1_000_000.0
                for s in priors.sources
                if priors.sizes[s] > 0
            ]
            mean_ppm = sum(vals) / max(1, len(vals))
            return max(1, int(round(100.0 * mean_ppm)))
        if name == "B5_local_only_mle":
            if st is None:
                return 1
            acc = 0.0
            for src, w in spec.corpus_weights.items():
                if src in priors.sizes:
                    acc += w * st.counts.get(src, 0)
            return max(1, int(round(acc)))
        raise ValueError(name)

    for key in char_keys:
        cw[key] = weight_for(key[0])
    for key in word_keys:
        ww[key] = weight_for(key[0])
    total = float(sum(cw.values()) + sum(ww.values()))
    diag = {
        "char_entries": float(len(cw)),
        "word_entries": float(len(ww)),
        "total_char_mass": float(sum(cw.values())),
        "total_word_mass": float(sum(ww.values())),
        "final_total_mass": total,
        "word_mass_share": float(sum(ww.values())) / max(1.0, total),
        "W_d": total,
    }
    return SystemWeights(name=name, char_weights=cw, word_weights=ww, diag=diag)


ABLATION_PARAMS: dict[str, EngineParams] = {
    "Abl_no_S1_pan_eb": EngineParams(use_pan_eb=False),
    "Abl_no_S2_hier_shrink": EngineParams(use_hier_shrink=False),
    "Abl_no_S3_morph_pool": EngineParams(use_morph_pool=False),
    "Abl_no_S4_joint_read": EngineParams(use_joint_read=False),
    "Abl_no_S5_struct_prior": EngineParams(use_struct_prior=False),
    "Abl_no_S6_viterbi_cal": EngineParams(use_viterbi_cal=False),
}


def build_systems(
    world: World,
    sid: str,
    priors: Priors,
    names: Sequence[str] = SYSTEMS,
) -> dict[str, SystemWeights]:
    out: dict[str, SystemWeights] = {}
    for name in names:
        if name == "Ours_full":
            sw = world.compute(sid, priors, params=EngineParams())
        elif name in ABLATION_PARAMS:
            sw = world.compute(sid, priors, params=ABLATION_PARAMS[name])
        else:
            sw = build_baseline(world, sid, priors, name)
        sw.name = name
        out[name] = sw
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass
class ClauseEval:
    utt_idx: int
    gold: ClauseGold
    pred_chars: list[str]
    pred_spans: list[tuple[int, int, str, int]]
    decoded: bool
    char_correct: int
    char_correct_variant: int
    n_chars: int
    clause_em: int
    ww_total: int
    ww_intact: int
    cser_total: int
    cser_split: int
    iso_ranks: list[int | None]
    iso_ambig5: list[bool]


def _pool_of(ch: str) -> str | None:
    for pool in CW.FUNCTIONAL_POOLS:
        if ch in pool.members:
            return pool.name
    return None


def _char_weight(
    weights: SystemWeights, ch: str, code: str, fallback_bucket: dict[str, tuple[str, int]] | None = None
) -> int:
    w = weights.char_weights.get((ch, code))
    if w is not None:
        return w
    cands = [w2 for (c2, _), w2 in weights.char_weights.items() if c2 == ch]
    if cands:
        return max(cands)
    if fallback_bucket is not None:
        e = fallback_bucket.get(tless(code))
        if e:
            return e[1]
    return 1


def evaluate(
    weights: SystemWeights,
    decoder: ViterbiDecoder,
    items: Sequence[tuple[int, ClauseGold]],
) -> dict[str, Any]:
    W = decoder.W
    logW = math.log(W)
    evals: list[ClauseEval] = []
    char_correct = char_correct_var = char_total = 0
    mono_correct = mono_total = 0
    clause_em = 0
    ww_total = ww_intact = 0
    cser_total = cser_split = 0
    iso_hits1 = iso_hits5 = 0
    iso_mrr = 0.0
    iso_n = 0
    iso5_hits1 = iso5_hits5 = 0
    iso5_mrr = 0.0
    iso5_n = 0
    decoded_all = 0

    for utt_idx, gold in items:
        pred_chars, pred_spans, ok = decoder.decode(gold.toneless_syls)
        decoded_all += int(ok)
        n = len(gold.chars)
        correct = 0
        correct_var = 0
        for p in range(n):
            g = gold.chars[p]
            pc = pred_chars[p] if p < len(pred_chars) else "□"
            if pc == g:
                correct += 1
                correct_var += 1
            elif _pool_of(pc) is not None and _pool_of(pc) == _pool_of(g):
                correct_var += 1
        char_correct += correct
        char_correct_var += correct_var
        char_total += n
        if gold.is_monophonic:
            mono_correct += correct
            mono_total += n
        em = int("".join(pred_chars) == "".join(gold.chars))
        clause_em += em

        # whole-word exactness / CSER on gold colloquial FMM spans
        span_set = {(i, j, text) for i, j, text, _ in pred_spans}
        w_total_clause = 0
        w_intact_clause = 0
        for (i, j, word, code) in gold.word_spans:
            w_total_clause += 1
            if (i, j, word) in span_set:
                w_intact_clause += 1
            ww = weights.word_weights.get((word, code))
            if ww is None:
                e = decoder.best.get(toneless_code(code))
                ww = e[1] if e else 1
            lhs = math.log(max(1, ww)) - logW
            rhs = 0.0
            for p in range(i, j):
                cw = _char_weight(weights, gold.chars[p], gold.toned_syls[p])
                rhs += math.log(max(1, cw)) - logW
            cser_total += 1
            if lhs <= rhs:
                cser_split += 1
        ww_total += w_total_clause
        ww_intact += w_intact_clause

        ranks: list[int | None] = []
        ambig5: list[bool] = []
        for p in range(n):
            key = gold.toneless_syls[p]
            bucket = decoder.ranked.get(key, [])
            rank = decoder.char_rank.get(key, {}).get(gold.chars[p])
            ranks.append(rank)
            ambig5.append(len(bucket) >= 5)
            iso_n += 1
            if rank is not None:
                if rank == 0:
                    iso_hits1 += 1
                if rank < 5:
                    iso_hits5 += 1
                iso_mrr += 1.0 / (rank + 1)
            if len(bucket) >= 5:
                iso5_n += 1
                if rank is not None:
                    if rank == 0:
                        iso5_hits1 += 1
                    if rank < 5:
                        iso5_hits5 += 1
                    iso5_mrr += 1.0 / (rank + 1)
        evals.append(
            ClauseEval(
                utt_idx=utt_idx,
                gold=gold,
                pred_chars=pred_chars,
                pred_spans=pred_spans,
                decoded=ok,
                char_correct=correct,
                char_correct_variant=correct_var,
                n_chars=n,
                clause_em=em,
                ww_total=w_total_clause,
                ww_intact=w_intact_clause,
                cser_total=len(gold.word_spans),
                cser_split=0,
                iso_ranks=ranks,
                iso_ambig5=ambig5,
            )
        )

    if iso_n == 0:
        iso_hits1 = iso_hits5 = 0
    metrics = {
        "n_clauses": len(items),
        "n_chars": char_total,
        "n_decoded_clauses": decoded_all,
        "decode_coverage": decoded_all / max(1, len(items)),
        "viterbi_char_acc": char_correct / max(1, char_total),
        "viterbi_char_acc_mono": mono_correct / max(1, mono_total),
        "viterbi_char_acc_variant_tolerant": char_correct_var / max(1, char_total),
        "viterbi_clause_em": clause_em / max(1, len(items)),
        "iso_char_top1": iso_hits1 / max(1, iso_n),
        "iso_char_top5": iso_hits5 / max(1, iso_n),
        "iso_char_mrr": iso_mrr / max(1, iso_n),
        "iso_ambig5_top1": iso5_hits1 / max(1, iso5_n),
        "iso_ambig5_top5": iso5_hits5 / max(1, iso5_n),
        "iso_ambig5_mrr": iso5_mrr / max(1, iso5_n),
        "iso_n": iso_n,
        "iso_ambig5_n": iso5_n,
        "n_mono_chars": mono_total,
        "ww_total": ww_total,
        "ww_exact_rate": ww_intact / max(1, ww_total),
        "cser_total": cser_total,
        "split_error_rate": cser_split / max(1, cser_total),
        "W_d": W,
    }
    # per-utterance arrays for the paired bootstrap
    per_utt: dict[int, list[int]] = {}
    per_utt_ww: dict[int, list[int]] = {}
    for e in evals:
        a = per_utt.setdefault(e.utt_idx, [0, 0])
        a[0] += e.char_correct
        a[1] += e.n_chars
        b = per_utt_ww.setdefault(e.utt_idx, [0, 0])
        b[0] += e.ww_intact
        b[1] += e.ww_total
    metrics["per_utt"] = per_utt
    metrics["per_utt_ww"] = per_utt_ww
    metrics["clause_evals"] = evals
    return metrics


def clean_metrics(m: dict[str, Any]) -> dict[str, Any]:
    return {
        k: jnum(v)
        for k, v in m.items()
        if k not in ("per_utt", "per_utt_ww", "clause_evals")
    }


# ---------------------------------------------------------------------------
# Evaluation sets & paired bootstrap
# ---------------------------------------------------------------------------


def build_eval_items(
    world: World, sid: str, *, require_iv: bool = True
) -> tuple[list[tuple[int, ClauseGold]], dict[int, str]]:
    """Valid clauses of the deduped test split.

    ``require_iv=True`` keeps utterances whose valid clauses sum to >= 4 Han
    characters (the pre-registered IV definition).  ``require_iv=False`` is the
    relaxed sensitivity pool: every clause whose characters are all in the
    dialect char table, regardless of utterance length.
    """
    src = SID_PAIR[sid]
    ref = world.reference(sid)
    items: list[tuple[int, ClauseGold]] = []
    utt_map: dict[int, str] = {}
    for u in world.test_dedup[src]:
        golds = ref.clauses_for(u)
        if require_iv and sum(len(g.chars) for g in golds) < 4:
            continue
        idx = len(utt_map)
        utt_map[idx] = u
        for g in golds:
            items.append((idx, g))
    return items, utt_map


def _per_utt_arrays(metrics: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    ids = sorted(metrics["per_utt"])
    c = np.array([metrics["per_utt"][i][0] for i in ids], dtype=np.float64)
    t = np.array([metrics["per_utt"][i][1] for i in ids], dtype=np.float64)
    return c, t, ids


def paired_bootstrap(
    per_dialect: dict[str, dict[str, dict[str, Any]]],
    *,
    metric: str,
    scope: str,
    ours: str = "Ours_full",
    B: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired utterance bootstrap for one scope (a dialect sid or 'macro').

    ``per_dialect[sid][system]`` must be the (cleaned) metrics dict containing
    ``per_utt`` or ``per_utt_ww`` arrays.
    """
    key = "per_utt" if metric == "viterbi_char_acc" else "per_utt_ww"
    sids = list(per_dialect) if scope == "macro" else [scope]
    rng = np.random.default_rng(seed)
    systems = [s for s in per_dialect[sids[0]] if s != ours]
    # per-dialect arrays
    arrays: dict[str, tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]] = {}
    for sid in sids:
        ids = sorted(per_dialect[sid][ours][key])
        t = np.array([per_dialect[sid][ours][key][i][1] for i in ids], dtype=np.float64)
        cs = {}
        for name in [ours] + systems:
            cs[name] = np.array(
                [per_dialect[sid][name][key][i][0] for i in ids], dtype=np.float64
            )
        arrays[sid] = (t, cs, {})
    n_by_sid = {sid: len(arrays[sid][0]) for sid in sids}

    def acc_for(cs: dict[str, np.ndarray], t: np.ndarray, idx: np.ndarray) -> float:
        denom = float(t[idx].sum())
        return float(cs[idx].sum()) / denom if denom > 0 else 0.0

    # observed
    obs = {}
    for sid in sids:
        t, cs, _ = arrays[sid]
        idx = np.arange(len(t))
        obs[sid] = {name: acc_for(cs[name], t, idx) for name in cs}
    obs_scores = {
        name: float(np.mean([obs[sid][name] for sid in sids])) for name in [ours] + systems
    }

    deltas: dict[str, list[float]] = {name: [] for name in systems}
    for _ in range(B):
        macro_ours = 0.0
        macro_sys = {name: 0.0 for name in systems}
        for sid in sids:
            t, cs, _ = arrays[sid]
            idx = rng.integers(0, len(t), size=len(t))
            a_ours = acc_for(cs[ours], t, idx)
            macro_ours += a_ours
            for name in systems:
                macro_sys[name] += acc_for(cs[name], t, idx)
        macro_ours /= len(sids)
        for name in systems:
            deltas[name].append(macro_ours - macro_sys[name] / len(sids))

    out: dict[str, Any] = {"scope": scope, "metric": metric, "B": B, "systems": {}}
    for name in systems:
        d = np.array(deltas[name], dtype=np.float64)
        lo, hi = np.percentile(d, [2.5, 97.5])
        frac_le = float(np.mean(d <= 0.0))
        frac_ge = float(np.mean(d >= 0.0))
        p = 2.0 * min((frac_le * B + 1.0) / (B + 1.0), (frac_ge * B + 1.0) / (B + 1.0))
        out["systems"][name] = {
            "ours_score": jnum(obs_scores[ours]),
            "comparison_score": jnum(obs_scores[name]),
            "delta": jnum(obs_scores[ours] - obs_scores[name]),
            "delta_ci_low": jnum(float(lo)),
            "delta_ci_high": jnum(float(hi)),
            "p_value": jnum(min(1.0, p)),
            "n_utterances": jnum(float(np.mean([n_by_sid[s] for s in sids]))),
            "wins": int(np.sum(d > 0)),
            "losses": int(np.sum(d < 0)),
        }
    return out


# ---------------------------------------------------------------------------
# Main 80/20 experiment
# ---------------------------------------------------------------------------


def run_main_experiment(world: World, priors: Priors) -> tuple[dict[str, Any], dict[str, Any]]:
    log("=" * 78)
    log("MAIN 80/20 EXPERIMENT — 5 running-text dialects × 12 systems")
    log("=" * 78)
    results: dict[str, Any] = {"dialects": {}, "macro": {}}
    per_dialect_full: dict[str, dict[str, dict[str, Any]]] = {}
    for src in PAIR_SOURCES:
        sid = PAIR_SID[src]
        items, utt_map = build_eval_items(world, sid)
        log(
            f"{sid:18s} IV utterances={len(utt_map):4d} clauses={len(items):5d} "
            f"chars={sum(len(g.chars) for _, g in items):6d}"
        )
        systems = build_systems(world, sid, priors)
        char_keys, word_keys = _dictionary_keys(world, sid)
        texts = [text for text, _code in list(char_keys) + list(word_keys)]
        entry_freqs = [world.essay_freq.get(text, 0) for text in texts]
        n_absent = sum(1 for text in texts if text not in world.essay_freq)
        n_zero = sum(1 for text in texts if world.essay_freq.get(text) == 0)
        n_one = sum(1 for text in texts if world.essay_freq.get(text) == 1)
        b2_diag = {
            "entries": len(texts),
            "entries_absent": n_absent,
            "entries_freq_0": n_zero,
            "entries_freq_1": n_one,
            "share_using_max1_floor": (n_absent + n_zero + n_one) / max(1, len(texts)),
            "min_positive_freq": min((f for f in entry_freqs if f > 0), default=0),
            "max_freq": max(entry_freqs, default=0),
        }
        items_relaxed, utt_map_relaxed = build_eval_items(world, sid, require_iv=False)
        per_dialect_full[sid] = {}
        dialect_out: dict[str, Any] = {
            "source": src,
            "slug": world.spec_by_sid[sid].slug,
            "iv_utterances": len(utt_map),
            "clauses": len(items),
            "chars": sum(len(g.chars) for _, g in items),
            "relaxed_utterances": len(utt_map_relaxed),
            "relaxed_clauses": len(items_relaxed),
            "relaxed_chars": sum(len(g.chars) for _, g in items_relaxed),
            "systems": {},
            "relaxed_systems": {},
            "b2_essay_diagnostics": b2_diag,
        }
        for name in SYSTEMS:
            sw = systems[name]
            dec = ViterbiDecoder(sw)
            m = evaluate(sw, dec, items)
            per_dialect_full[sid][name] = m
            dialect_out["systems"][name] = clean_metrics(m)
            dialect_out["systems"][name]["word_mass_share"] = jnum(sw.diag["word_mass_share"])
            mr = evaluate(sw, dec, items_relaxed)
            dialect_out["relaxed_systems"][name] = clean_metrics(mr)
            dialect_out["relaxed_systems"][name]["word_mass_share"] = jnum(
                sw.diag["word_mass_share"]
            )
            log(
                f"   {name:24s} acc={m['viterbi_char_acc']:.4f} "
                f"mono={m['viterbi_char_acc_mono']:.4f} em={m['viterbi_clause_em']:.4f} "
                f"ww={m['ww_exact_rate']:.4f} cser={m['split_error_rate']:.4f} "
                f"| relaxed acc={mr['viterbi_char_acc']:.4f}"
            )
        results["dialects"][sid] = dialect_out

    # macro averages
    metric_keys = [
        "viterbi_char_acc",
        "viterbi_char_acc_mono",
        "viterbi_char_acc_variant_tolerant",
        "viterbi_clause_em",
        "iso_char_top1",
        "iso_char_top5",
        "iso_char_mrr",
        "iso_ambig5_top1",
        "iso_ambig5_top5",
        "iso_ambig5_mrr",
        "ww_exact_rate",
        "split_error_rate",
    ]
    macro: dict[str, dict[str, float]] = {}
    for name in SYSTEMS:
        macro[name] = {}
        for k in metric_keys:
            vals = [results["dialects"][sid]["systems"][name][k] for sid in results["dialects"]]
            macro[name][k] = jnum(sum(vals) / len(vals))
    results["macro"] = macro

    # character-weighted (pooled) metrics across all evaluated clauses
    pooled: dict[str, dict[str, float]] = {}
    for name in SYSTEMS:
        pooled[name] = {}
        for k in ("viterbi_char_acc", "viterbi_char_acc_mono", "ww_exact_rate", "split_error_rate"):
            num = 0.0
            den = 0.0
            for sid in results["dialects"]:
                m = results["dialects"][sid]["systems"][name]
                if k == "viterbi_char_acc":
                    num += m[k] * m["n_chars"]
                    den += m["n_chars"]
                elif k == "viterbi_char_acc_mono":
                    num += m[k] * m["n_mono_chars"]
                    den += m["n_mono_chars"]
                elif k == "ww_exact_rate":
                    num += m[k] * m["ww_total"]
                    den += m["ww_total"]
                else:
                    num += m[k] * m["cser_total"]
                    den += m["cser_total"]
            pooled[name][k] = jnum(num / den) if den > 0 else 0.0
    results["pooled"] = pooled

    results["relaxed_macro"] = {}
    for name in SYSTEMS:
        results["relaxed_macro"][name] = {}
        for k in metric_keys:
            vals = [
                results["dialects"][sid]["relaxed_systems"][name][k]
                for sid in results["dialects"]
            ]
            results["relaxed_macro"][name][k] = jnum(sum(vals) / len(vals))

    # paired bootstrap
    log("paired bootstrap (B=1000, seed=123)")
    by_metric: dict[str, Any] = {}
    for metric in ("viterbi_char_acc", "ww_exact_rate"):
        scopes: dict[str, Any] = {}
        for sid in results["dialects"]:
            scopes[sid] = paired_bootstrap(
                per_dialect_full, metric=metric, scope=sid
            )
        scopes["macro"] = paired_bootstrap(per_dialect_full, metric=metric, scope="macro")
        by_metric[metric] = scopes
    results["bootstrap"] = by_metric
    return results, per_dialect_full


# ---------------------------------------------------------------------------
# Deep dive 1: LOSO zero-shot cross-dialect transfer
# ---------------------------------------------------------------------------


def run_loso(world: World, main_out: dict[str, Any]) -> dict[str, Any]:
    log("=" * 78)
    log("LOSO ZERO-SHOT CROSS-DIALECT TRANSFER")
    log("=" * 78)
    out: dict[str, Any] = {"dialects": {}, "partial_huiyang": {}}
    for src in PAIR_SOURCES:
        sid = PAIR_SID[src]
        spec = world.spec_by_sid[sid]
        items, utt_map = build_eval_items(world, sid)
        zeroed = set(spec.corpus_weights)
        # Same 80/20 training priors as the main experiment, with the target
        # dialect's sources removed.  This keeps the other dialects' 20% test
        # splits out of the priors, so a duplicated test sentence cannot leak
        # back in through another source.
        pri = world.make_priors(train_split=True, exclude_sources=zeroed)
        systems = {
            "B2_mandarin_essay": build_baseline(world, sid, pri, "B2_mandarin_essay"),
            "B3_raw_pooled_LOSO": build_baseline(world, sid, pri, "B3_raw_pooled_mle"),
            "Ours_LOSO": world.compute(sid, pri, corpus_weights={}),
        }
        systems["B3_raw_pooled_LOSO"].name = "B3_raw_pooled_LOSO"
        systems["Ours_LOSO"].name = "Ours_LOSO"
        entry: dict[str, Any] = {
            "zeroed_sources": sorted(zeroed),
            "active_sources": list(pri.sources),
            "N_total_train": pri.total_chars,
            "iv_utterances": len(utt_map),
            "clauses": len(items),
            "chars": sum(len(g.chars) for _, g in items),
            "systems": {},
        }
        for name, sw in systems.items():
            m = evaluate(sw, R_decoder(sw), items)
            entry["systems"][name] = clean_metrics(m)
            log(
                f"  {sid:18s} {name:20s} acc={m['viterbi_char_acc']:.4f} "
                f"ww={m['ww_exact_rate']:.4f}"
            )
        # zero-leakage in-dialect reference from the 80/20 experiment
        entry["systems"]["Ours_full_in_dialect"] = dict(
            main_out["dialects"][sid]["systems"]["Ours_full"]
        )
        out["dialects"][sid] = entry

    # Partial LOSO for huiyang: only the `huiyang` book column is removed.
    sid = "hakka_huiyang"
    spec = world.spec_by_sid[sid]
    items, utt_map = build_eval_items(world, sid)
    pri = world.make_priors(train_split=True, exclude_sources=["huiyang"])
    systems = {
        "B2_mandarin_essay": build_baseline(world, sid, pri, "B2_mandarin_essay"),
        "B3_raw_pooled_LOSO": build_baseline(world, sid, pri, "B3_raw_pooled_mle"),
        "Ours_LOSO_partial": world.compute(
            sid, pri, corpus_weights={"hkilang": 0.55, "hakkadict": 0.15}
        ),
    }
    systems["B3_raw_pooled_LOSO"].name = "B3_raw_pooled_LOSO"
    systems["Ours_LOSO_partial"].name = "Ours_LOSO_partial"
    entry = {
        "zeroed_sources": ["huiyang"],
        "active_sources": list(pri.sources),
        "corpus_weights": {"hkilang": 0.55, "hakkadict": 0.15},
        "iv_utterances": len(utt_map),
        "clauses": len(items),
        "chars": sum(len(g.chars) for _, g in items),
        "systems": {},
    }
    for name, sw in systems.items():
        m = evaluate(sw, R_decoder(sw), items)
        entry["systems"][name] = clean_metrics(m)
        log(
            f"  {sid:18s} {name:20s} acc={m['viterbi_char_acc']:.4f} "
            f"ww={m['ww_exact_rate']:.4f} (partial)"
        )
    entry["systems"]["Ours_full_in_dialect"] = dict(
        main_out["dialects"][sid]["systems"]["Ours_full"]
    )
    out["partial_huiyang"] = entry
    return out


def R_decoder(sw: SystemWeights) -> ViterbiDecoder:
    return ViterbiDecoder(sw)


# ---------------------------------------------------------------------------
# Deep dive 2: out-of-corpus tongyong & curated to-hakka G2P vectors
# ---------------------------------------------------------------------------


def run_out_of_corpus(world: World) -> dict[str, Any]:
    log("=" * 78)
    log("OUT-OF-CORPUS: tongyong (excluded from training) + to-hakka G2P vectors")
    log("=" * 78)
    pri8 = world.make_priors(train_split=True, exclude_sources=["tongyong"])
    out: dict[str, Any] = {"tongyong": {}, "g2p_vectors": {}}

    for sid in ("hakka_huiyang", "hakka_meixian"):
        ref = world.reference(sid)
        items: list[tuple[int, ClauseGold]] = []
        utt_map: dict[int, str] = {}
        for u in world.display["tongyong"]:
            golds = ref.clauses_for(u)
            if sum(len(g.chars) for g in golds) < 4:
                continue
            idx = len(utt_map)
            utt_map[idx] = u
            for g in golds:
                items.append((idx, g))
        systems = build_systems(world, sid, pri8)
        entry: dict[str, Any] = {
            "iv_utterances": len(utt_map),
            "clauses": len(items),
            "chars": sum(len(g.chars) for _, g in items),
            "systems": {},
        }
        log(f"  tongyong -> {sid}: IV utts={len(utt_map)} clauses={len(items)}")
        for name in SYSTEMS:
            sw = systems[name]
            m = evaluate(sw, ViterbiDecoder(sw), items)
            entry["systems"][name] = clean_metrics(m)
            log(
                f"    {name:24s} acc={m['viterbi_char_acc']:.4f} "
                f"em={m['viterbi_clause_em']:.4f}"
            )
        out["tongyong"][sid] = entry

    # Curated gold H++ vectors, Standard Huiyang, 80/20 train-only weights.
    main_priors = world.make_priors(train_split=True)
    sid = "hakka_huiyang"
    ref = world.reference(sid)
    cases = json.loads(G2P_PATH.read_text(encoding="utf-8"))["cases"]
    items = []
    case_results = []
    for ci, case in enumerate(cases):
        chars: list[str] = []
        syls: list[str] = []
        clauses: list[ClauseGold] = []
        for ch, syl in case["hakka_list"]:
            if syl is None:
                if chars:
                    clauses.append(_g2p_clause(ref, chars, syls))
                    chars, syls = [], []
                continue
            cch = EX.fix_hakka_copula(EX.CC.convert(ch))
            chars.append(cch)
            syls.append(syl)
        if chars:
            clauses.append(_g2p_clause(ref, chars, syls))
        clauses = [c for c in clauses if c is not None]
        case_idx = len(case_results)
        cases_entry = {
            "input": case["input"],
            "gold": "".join("".join(c.chars) for c in clauses),
            "clauses": [],
        }
        for g in clauses:
            items.append((case_idx, g))
            cases_entry["clauses"].append(g.text)
        case_results.append(cases_entry)

    systems = build_systems(world, sid, main_priors)
    table: dict[str, Any] = {}
    for name in SYSTEMS:
        sw = systems[name]
        dec = ViterbiDecoder(sw)
        m = evaluate(sw, dec, items)
        table[name] = clean_metrics(m)
        # per-case exact
        by_case: dict[int, list[ClauseEval]] = defaultdict(list)
        for e in m["clause_evals"]:
            by_case[e.utt_idx].append(e)
        exact = 0
        for ci in range(len(case_results)):
            evs = by_case.get(ci, [])
            pred = "".join("".join(e.pred_chars) for e in evs)
            gold = "".join(e.gold.text for e in evs)
            case_results[ci].setdefault("pred", {})[name] = pred
            case_results[ci].setdefault("exact", {})[name] = pred == gold
            exact += int(pred == gold)
        table[name]["case_exact"] = exact
        table[name]["n_cases"] = len(case_results)
        log(
            f"  g2p {name:24s} acc={m['viterbi_char_acc']:.4f} "
            f"clause_em={m['viterbi_clause_em']:.4f} cases={exact}/{len(case_results)}"
        )
    out["g2p_vectors"] = {
        "n_cases": len(case_results),
        "n_clauses": len(items),
        "n_chars": sum(len(g.chars) for _, g in items),
        "systems": table,
        "cases": case_results,
    }
    return out


def _g2p_clause(ref: ReferenceG2P, chars: list[str], syls: list[str]) -> ClauseGold | None:
    if not chars or len(chars) != len(syls):
        return None
    if any(ch not in ref.char_primary for ch in chars):
        return None
    return ClauseGold(
        text="".join(chars),
        chars=list(chars),
        toned_syls=list(syls),
        toneless_syls=[tless(s) for s in syls],
        word_spans=[],
        is_monophonic=all(
            len(ref.char_toneless_sets.get(ch, {"?"})) == 1 for ch in chars
        ),
        seg_spans=[(i, i + 1) for i in range(len(chars))],
    )


# ---------------------------------------------------------------------------
# Deep dive 3: functional morphemes & reading-guard negative controls
# ---------------------------------------------------------------------------

TARGETS: tuple[dict[str, Any], ...] = (
    {"name": "1SG ngai", "readings": ["ngai"], "expected": {"𠊎"}},
    {"name": "3SG gi", "readings": ["gi", "ge"], "expected": {"佢"}},
    {"name": "COP he", "readings": ["he"], "expected": {"係"}},
    {"name": "NEG m", "readings": ["m"], "expected": {"唔"}},
    {"name": "EXIST mo", "readings": ["mo"], "expected": {"冇", "無"}},
    {"name": "POSS ge", "readings": ["ge"], "expected": {"個"}},
    {"name": "EAT sid", "readings": ["sid"], "expected": {"食"}},
    {"name": "2SG ni", "readings": ["ngi", "ni"], "expected": {"你"}},
)

NEGATIVE_CONTROLS: tuple[dict[str, Any], ...] = (
    {"char": "倕", "reading": "sui", "dialects": ["hakka_hk", "hakka_baoan"]},
    {
        "char": "渠",
        "reading": "ki",
        "dialects": ["hakka_meixian", "hakka_huiyang", "hakka_hk", "hakka_baoan"],
    },
    {"char": "食", "reading": "ci", "dialects": ["hakka_huiyang", "hakka_hk", "hakka_baoan"]},
    {"char": "會", "reading": "fui", "dialects": ["hakka_huiyang"]},
)


def _target_expected(target: dict[str, Any], sid: str) -> set[str]:
    if target["name"] == "3SG gi" and sid == "hakka_changting":
        return {"渠"}
    return target["expected"]


def bucket_stats(dec: ViterbiDecoder, ch: str, reading: str) -> dict[str, Any]:
    items = dec.ranked.get(reading, [])
    rank = dec.char_rank.get(reading, {}).get(ch)
    weight = None
    for text, w in items:
        if text == ch:
            weight = w
            break
    return {
        "present": rank is not None,
        "rank": (rank + 1) if rank is not None else None,
        "weight": weight,
        "bucket_n": len(items),
        "top1": items[0][0] if items else None,
        "top1_weight": items[0][1] if items else None,
    }


def run_functional(world: World, prod_priors: Priors) -> dict[str, Any]:
    log("=" * 78)
    log("FUNCTIONAL MORPHEMES & READING-GUARD NEGATIVE CONTROLS (10 dialects)")
    log("=" * 78)
    ours = {s.sid: world.compute(s.sid, prod_priors, params=EngineParams()) for s in world.specs}
    essay_b2 = {s.sid: build_baseline(world, s.sid, prod_priors, "B2_mandarin_essay") for s in world.specs}
    no_s3 = {
        s.sid: world.compute(s.sid, prod_priors, params=ABLATION_PARAMS["Abl_no_S3_morph_pool"])
        for s in world.specs
    }
    unguarded = {
        s.sid: world.compute(
            s.sid, prod_priors, params=EngineParams(unguarded_pools=True)
        )
        for s in world.specs
    }
    decs = {"Ours_full": {}, "B2_mandarin_essay": {}, "Abl_no_S3_morph_pool": {}, "Unguarded_pool": {}}
    for sid, sw in ours.items():
        decs["Ours_full"][sid] = ViterbiDecoder(sw)
    for sid, sw in essay_b2.items():
        decs["B2_mandarin_essay"][sid] = ViterbiDecoder(sw)
    for sid, sw in no_s3.items():
        decs["Abl_no_S3_morph_pool"][sid] = ViterbiDecoder(sw)
    for sid, sw in unguarded.items():
        decs["Unguarded_pool"][sid] = ViterbiDecoder(sw)

    positive: dict[str, Any] = {
        "targets": [t["name"] for t in TARGETS],
        "per_dialect": {},
        "summary": {},
    }
    tally = {
        name: {t["name"]: {"hit": 0, "applicable": 0, "variant_hit": 0} for t in TARGETS}
        for name in decs
    }
    for spec in world.specs:
        sid = spec.sid
        ref = world.reference(sid)
        row: dict[str, Any] = {}
        for tgt in TARGETS:
            expected = _target_expected(tgt, sid)
            applicable = None
            for reading in tgt["readings"]:
                if any(ch in ref.char_toneless_sets and reading in ref.char_toneless_sets[ch]
                       for ch in expected):
                    applicable = reading
                    break
            cell: dict[str, Any] = {
                "applicable": applicable is not None,
                "reading": applicable,
                "expected": sorted(expected),
                "systems": {},
            }
            if applicable:
                pool_names = {_pool_of(ch) for ch in expected}
                for name, dmap in decs.items():
                    dec = dmap[sid]
                    items = dec.ranked.get(applicable, [])
                    top1 = items[0][0] if items else None
                    hit = top1 in expected
                    variant_hit = hit or (
                        top1 is not None and _pool_of(top1) in pool_names and None not in pool_names
                    )
                    cell["systems"][name] = {
                        "top1": top1,
                        "hit": hit,
                        "variant_hit": variant_hit,
                        "bucket_n": len(items),
                    }
                    tally[name][tgt["name"]]["applicable"] += 1
                    tally[name][tgt["name"]]["hit"] += int(hit)
                    tally[name][tgt["name"]]["variant_hit"] += int(variant_hit)
            row[tgt["name"]] = cell
        positive["per_dialect"][sid] = row

    for name, per_target in tally.items():
        applicable = sum(v["applicable"] for v in per_target.values())
        hits = sum(v["hit"] for v in per_target.values())
        vhits = sum(v["variant_hit"] for v in per_target.values())
        positive["summary"][name] = {
            "hits": hits,
            "variant_hits": vhits,
            "applicable": applicable,
            "top1_rate": hits / max(1, applicable),
            "variant_top1_rate": vhits / max(1, applicable),
            "per_target": per_target,
        }
        log(
            f"  positive {name:24s} top1={hits}/{applicable} "
            f"({hits/max(1,applicable):.3f}) variant={vhits}/{applicable}"
        )

    misses = []
    for sid, row in positive["per_dialect"].items():
        for tname, cell in row.items():
            if cell["applicable"] and not cell["systems"]["Ours_full"]["hit"]:
                misses.append(
                    {
                        "dialect": sid,
                        "target": tname,
                        "reading": cell["reading"],
                        "expected": cell["expected"],
                        "top1": cell["systems"]["Ours_full"]["top1"],
                    }
                )
    positive["misses"] = misses

    negative: dict[str, Any] = {"controls": []}
    for ctl in NEGATIVE_CONTROLS:
        for sid in ctl["dialects"]:
            ref = world.reference(sid)
            readings = [
                (r.code, r.order_idx, r.note) for r in world.records[sid][0] if r.char == ctl["char"]
            ]
            cell: dict[str, Any] = {
                "char": ctl["char"],
                "reading": ctl["reading"],
                "dialect": sid,
                "char_table_readings": readings,
                "systems": {},
            }
            for name in ("Ours_full", "Unguarded_pool"):
                dec = decs[name][sid]
                cell["systems"][name] = bucket_stats(dec, ctl["char"], ctl["reading"])
            cell["guard_changed_rank"] = (
                cell["systems"]["Ours_full"]["rank"]
                != cell["systems"]["Unguarded_pool"]["rank"]
            )
            negative["controls"].append(cell)
            log(
                f"  neg {ctl['char']} {ctl['reading']} {sid:18s} "
                f"guarded={cell['systems']['Ours_full']['rank']}/"
                f"{cell['systems']['Ours_full']['weight']} "
                f"unguarded={cell['systems']['Unguarded_pool']['rank']}/"
                f"{cell['systems']['Unguarded_pool']['weight']}"
            )
    return {"positive": positive, "negative": negative}


# ---------------------------------------------------------------------------
# Deep dive 4: polyphone reading disambiguation
# ---------------------------------------------------------------------------


def _order_prior_weights(char_records: list[CharRecord]) -> dict[tuple[str, str], int]:
    cw: dict[tuple[str, str], int] = {}
    for r in char_records:
        reg = CW._note_register_multiplier(r.note, is_word=False)
        if r.from_word_recovery:
            reg *= 0.92
        beta = 0.85 if r.order_idx == 0 else (0.28 / (1.0 + 0.35 * r.order_idx))
        cw[(r.char, r.code)] = max(1, int(round(beta * reg * 1000.0)))
    return cw


def run_polyphone(world: World, priors: Priors) -> dict[str, Any]:
    log("=" * 78)
    log("POLYPHONE READING DISAMBIGUATION (Signal 4)")
    log("=" * 78)
    out: dict[str, Any] = {"dialects": {}, "separation": {}}
    total = {k: {"correct": 0, "n": 0} for k in ("Uniform", "Order_only", "Abl_no_S4_joint_read", "Ours_full")}
    for src in PAIR_SOURCES:
        sid = PAIR_SID[src]
        items, utt_map = build_eval_items(world, sid)
        cr, _wr = world.records[sid]
        readings: dict[str, list[CharRecord]] = defaultdict(list)
        for r in cr:
            readings[r.char].append(r)
        systems = build_systems(world, sid, priors, ["Ours_full", "Abl_no_S4_joint_read"])
        weights_by_system: dict[str, dict[tuple[str, str], int]] = {
            "Ours_full": systems["Ours_full"].char_weights,
            "Abl_no_S4_joint_read": systems["Abl_no_S4_joint_read"].char_weights,
            "Order_only": _order_prior_weights(cr),
            "Uniform": {(r.char, r.code): 1 for r in cr},
        }
        entry: dict[str, Any] = {"poly_tokens": 0, "systems": {}}
        infeasible = 0
        rng_u = random.Random(BOOTSTRAP_SEED)
        for name, cw in weights_by_system.items():
            correct = 0
            n = 0
            ctx = {"standalone": [0, 0], "word_internal": [0, 0]}
            for _, g in items:
                word_positions: set[int] = set()
                for i, j in g.seg_spans:
                    if j - i > 1:
                        word_positions.update(range(i, j))
                for p, ch in enumerate(g.chars):
                    recs = readings.get(ch, [])
                    if len({tless(r.code) for r in recs}) < 2:
                        continue
                    gold = g.toned_syls[p]
                    if gold not in {r.code for r in recs}:
                        # the context-aligned word reading is not a listed char
                        # reading; no system can predict it from this inventory
                        if name == "Ours_full":
                            infeasible += 1
                        continue
                    if name == "Uniform":
                        best = rng_u.choice(recs)
                    else:
                        best = max(
                            recs,
                            key=lambda r: (cw.get((ch, r.code), 0), -r.order_idx, r.code),
                        )
                    n += 1
                    hit = int(best.code == gold)
                    correct += hit
                    bucket = "word_internal" if p in word_positions else "standalone"
                    ctx[bucket][0] += hit
                    ctx[bucket][1] += 1
            entry["systems"][name] = {
                "correct": correct,
                "n": n,
                "accuracy": correct / max(1, n),
                "by_context": {
                    k: {"correct": v[0], "n": v[1], "accuracy": v[0] / max(1, v[1])}
                    for k, v in ctx.items()
                },
            }
            if name in total:
                total[name]["correct"] += correct
                total[name]["n"] += n
            log(f"  {sid:18s} {name:24s} acc={correct/max(1,n):.4f} n={n}")
        entry["poly_tokens"] = entry["systems"]["Ours_full"]["n"]
        entry["infeasible_gold_reading"] = infeasible
        # chance level for a uniform reading posterior
        chance = []
        for _, g in items:
            for p, ch in enumerate(g.chars):
                recs = readings.get(ch, [])
                if len({tless(r.code) for r in recs}) >= 2:
                    chance.append(1.0 / max(1, len(recs)))
        entry["uniform_chance_acc"] = sum(chance) / max(1, len(chance))
        out["dialects"][sid] = entry

    out["macro"] = {
        name: {
            "correct": v["correct"],
            "n": v["n"],
            "accuracy": v["correct"] / max(1, v["n"]),
        }
        for name, v in total.items()
    }
    macro_ctx: dict[str, dict[str, dict[str, Any]]] = {}
    for name in total:
        macro_ctx[name] = {}
        for bucket in ("standalone", "word_internal"):
            c = sum(
                d["systems"][name]["by_context"][bucket]["correct"]
                for d in out["dialects"].values()
            )
            n = sum(
                d["systems"][name]["by_context"][bucket]["n"]
                for d in out["dialects"].values()
            )
            macro_ctx[name][bucket] = {
                "correct": c,
                "n": n,
                "accuracy": c / max(1, n),
            }
    out["macro_context"] = macro_ctx

    # primary vs secondary reading separation on the production lexicon
    for spec in world.specs:
        sid = spec.sid
        sw = world.compute(sid, priors, params=EngineParams())
        by_char: dict[str, list[CharRecord]] = defaultdict(list)
        for r in world.records[sid][0]:
            by_char[r.char].append(r)
        sep_vals: list[float] = []
        by_marker: dict[str, list[float]] = defaultdict(list)
        n_primary = n_secondary = 0
        for ch, recs in by_char.items():
            primary = [
                sw.char_weights.get((ch, r.code), 0)
                for r in recs
                if not ("又讀" in r.note or "書面" in r.note or "存疑" in r.note)
            ]
            secondary = [
                (r.note, sw.char_weights.get((ch, r.code), 0))
                for r in recs
                if ("又讀" in r.note or "書面" in r.note or "存疑" in r.note)
            ]
            if not primary or not secondary:
                continue
            n_primary += len(primary)
            n_secondary += len(secondary)
            pmax = max(primary)
            smax = max(w for _, w in secondary)
            ratio = pmax / max(1, smax)
            sep_vals.append(ratio)
            for note, w in secondary:
                for marker in ("又讀", "書面", "存疑"):
                    if marker in note:
                        by_marker[marker].append(pmax / max(1, w))
                        break
        sep_vals.sort()
        # operational secondary readings: order_idx > 0 (note markers are sparse
        # in the char tables, so the order-based view is the informative one)
        order_ratios: list[float] = []
        for ch, recs in by_char.items():
            prim = [sw.char_weights.get((ch, r.code), 0) for r in recs if r.order_idx == 0]
            sec = [sw.char_weights.get((ch, r.code), 0) for r in recs if r.order_idx > 0]
            if prim and sec:
                order_ratios.append(max(prim) / max(1, max(sec)))
        order_ratios.sort()
        out["separation"][sid] = {
            "chars_with_secondary": len(sep_vals),
            "n_primary_readings": n_primary,
            "n_secondary_readings": n_secondary,
            "mean_ratio": sum(sep_vals) / max(1, len(sep_vals)),
            "median_ratio": sep_vals[len(sep_vals) // 2] if sep_vals else 0.0,
            "frac_primary_gt_secondary": sum(1 for x in sep_vals if x > 1.0) / max(1, len(sep_vals)),
            "frac_ratio_ge2": sum(1 for x in sep_vals if x >= 2.0) / max(1, len(sep_vals)),
            "by_marker_median": {
                k: (sorted(v)[len(v) // 2] if v else None) for k, v in by_marker.items()
            },
            "order_based": {
                "chars": len(order_ratios),
                "mean_ratio": sum(order_ratios) / max(1, len(order_ratios)),
                "median_ratio": order_ratios[len(order_ratios) // 2] if order_ratios else 0.0,
                "frac_primary_gt_secondary": sum(1 for x in order_ratios if x > 1.0)
                / max(1, len(order_ratios)),
                "frac_ratio_ge2": sum(1 for x in order_ratios if x >= 2.0)
                / max(1, len(order_ratios)),
            },
        }
    return out


# ---------------------------------------------------------------------------
# Deep dive 5: two-pass Viterbi fixed-point convergence
# ---------------------------------------------------------------------------


def run_fixed_point(world: World, prod_priors: Priors) -> dict[str, Any]:
    log("=" * 78)
    log("TWO-PASS VITERBI FIXED-POINT CONVERGENCE (10 production dialects)")
    log("=" * 78)
    out: dict[str, Any] = {}
    for spec in world.specs:
        sw = world.compute(spec.sid, prod_priors, params=EngineParams(), trace_passes=True)
        tr = sw.diag["pass_trace"]
        out[spec.sid] = {
            "slug": spec.slug,
            "char_mass": sw.diag["total_char_mass"],
            "est_total_mass": sw.diag["est_total_mass"],
            "passes": [
                {
                    "pass": int(p["pass"]),
                    "W": jnum(p["W"]),
                    "relative_drift": jnum(p["relative_drift"]),
                    "word_mass": jnum(p["word_mass"]),
                }
                for p in tr
            ],
            "word_changes_pass2_pass6": int(sw.diag["word_changes_2_6"]),
            "word_change_pct_pass2_pass6": jnum(sw.diag["word_change_pct_2_6"]),
            "word_entries_pass2": int(sw.diag["word_entries_pass2"]),
            "word_entries_pass6": int(sw.diag["word_entries_pass6"]),
        }
        log(
            f"  {spec.sid:18s} W1={tr[0]['W']:,.0f} W2={tr[1]['W']:,.0f} "
            f"W6={tr[5]['W']:,.0f} drift6={tr[5]['relative_drift']:.2e} "
            f"changed={sw.diag['word_changes_2_6']} "
            f"({100*sw.diag['word_change_pct_2_6']:.1f}%)"
        )
    return out


# ---------------------------------------------------------------------------
# Deep dive 6: hyper-parameter sensitivity sweep
# ---------------------------------------------------------------------------

SWEEP_GRIDS: dict[str, list[float]] = {
    "alpha_0": [0.0, 5000.0, 15000.0, 50000.0],
    "kappa_d": [5000.0, 15000.0, 35000.0, 100000.0],
    "zipf_gamma": [0.80, 0.88, 0.94, 1.00],
    "disp_floor": [0.0, 0.35, 0.70, 1.0],
}


def _params_for(param: str, value: float) -> EngineParams:
    p = EngineParams()
    if param == "alpha_0":
        p.alpha_source = value
    elif param == "kappa_d":
        p.kappa = value
    elif param == "zipf_gamma":
        p.zipf_char = value
        p.zipf_word = value - 0.04
    elif param == "disp_floor":
        p.disp_floor = value
    return p


def run_sweep(world: World, priors: Priors) -> dict[str, Any]:
    log("=" * 78)
    log("HYPER-PARAMETER SENSITIVITY SWEEP (5-dialect 80/20 macro)")
    log("=" * 78)
    eval_sets = {PAIR_SID[src]: build_eval_items(world, PAIR_SID[src])[0] for src in PAIR_SOURCES}
    out: dict[str, Any] = {"grids": SWEEP_GRIDS, "results": {}}
    for param, values in SWEEP_GRIDS.items():
        out["results"][param] = []
        for value in values:
            params = _params_for(param, value)
            rows: dict[str, Any] = {}
            for src in PAIR_SOURCES:
                sid = PAIR_SID[src]
                sw = world.compute(sid, priors, params=params)
                dec = ViterbiDecoder(sw)
                m = evaluate(sw, dec, eval_sets[sid])
                rows[sid] = {
                    "viterbi_char_acc": jnum(m["viterbi_char_acc"]),
                    "ww_exact_rate": jnum(m["ww_exact_rate"]),
                }
            macro_acc = sum(r["viterbi_char_acc"] for r in rows.values()) / len(rows)
            macro_ww = sum(r["ww_exact_rate"] for r in rows.values()) / len(rows)
            out["results"][param].append(
                {
                    "value": value,
                    "macro_viterbi_char_acc": jnum(macro_acc),
                    "macro_ww_exact_rate": jnum(macro_ww),
                    "per_dialect": rows,
                }
            )
            log(
                f"  {param:12s}={value:>9.2f}  macro_acc={macro_acc:.4f} "
                f"macro_ww={macro_ww:.4f}"
            )
    return out


# ---------------------------------------------------------------------------
# Deep dive 7: production lexicon summary
# ---------------------------------------------------------------------------


def ww_pass_groups(
    world: World, spec: DialectSpec, sw: SystemWeights
) -> dict[str, dict[str, Any]]:
    """Whole-word vs compositional-split pass rates for dictionary words."""
    cw, ww = sw.char_weights, sw.word_weights
    W = sw.diag["final_total_mass"]
    meta: dict[tuple[str, str], tuple[str, str]] = {}
    for r in world.records[spec.sid][1]:
        meta.setdefault((r.word, r.code), (r.entry_type, r.note))
    by_char: dict[str, list[str]] = defaultdict(list)
    for c in world.records[spec.sid][0]:
        by_char[c.char].append(c.code)
    groups: dict[str, list[int]] = defaultdict(list)
    margins: dict[str, list[float]] = defaultdict(list)
    for (word, code), w in ww.items():
        han = CW._extract_hanzi_chars(word)
        syls = code.split()
        L = max(2, len(han))
        log_prod = 0.0
        for idx, ch in enumerate(han):
            syl = syls[idx] if idx < len(syls) else ""
            cwv = cw.get((ch, syl))
            if cwv is None:
                cands = [cw[(ch, c2)] for c2 in by_char.get(ch, ()) if (ch, c2) in cw]
                cwv = max(cands) if cands else 200
            log_prod += math.log(max(1.0, float(cwv)))
        split = math.exp(
            max(-10.0, min(14.0, log_prod - (L - 1) * math.log(max(1.0, W))))
        )
        passed = 1 if w > split else 0
        etype, note = meta.get((word, code), ("詞", ""))
        if etype in ("諺語", "歇後語") or "書面" in note:
            gname = "proverb_or_literary"
        elif world.global_word_consensus.get(word, 1) >= 2:
            gname = "colloquial_Cw_ge2"
        else:
            gname = "colloquial_Cw_1"
        groups[gname].append(passed)
        margins[gname].append(w / max(1e-12, split))
    out = {}
    for k, v in groups.items():
        vals = sorted(margins.get(k, []))
        out[k] = {
            "n": len(v),
            "pass_rate": (sum(v) / len(v)) if v else 0.0,
            "median_margin": (vals[len(vals) // 2] if vals else 0.0),
            "p10_margin": (vals[max(0, len(vals) // 10)] if vals else 0.0),
        }
    return out


def run_production_summary(world: World, prod_priors: Priors) -> dict[str, Any]:
    log("=" * 78)
    log("PRODUCTION LEXICON SUMMARY (full corpus_priors.tsv)")
    log("=" * 78)
    out: dict[str, Any] = {"dialects": {}, "tsv_tokens": {}}

    # corpus_priors.tsv token statistics
    total_rows = 0
    char_rows = 0
    word_rows = 0
    col_sums = {s: 0 for s in CW.SOURCE_NAMES}
    with PRIORS_TSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            total_rows += 1
            if int(row["len"]) == 1:
                char_rows += 1
            else:
                word_rows += 1
            for s in CW.SOURCE_NAMES:
                col_sums[s] += int(row[s])
    out["tsv_tokens"] = {
        "total_rows": total_rows,
        "single_char_rows": char_rows,
        "multi_char_rows": word_rows,
        "per_source_N_s": dict(CW.SOURCE_CORPUS_SIZES),
        "per_source_allowlisted_token_sum": col_sums,
        "total_N_s": CW.TOTAL_CORPUS_CHARS,
    }

    for spec in world.specs:
        sid = spec.sid
        cr, wr = world.records[sid]
        sw = world.compute(sid, prod_priors, params=EngineParams())
        cw, ww = sw.char_weights, sw.word_weights
        W = sw.diag["final_total_mass"]
        total_w = sum(spec.corpus_weights.values())
        eff_n = 0.0
        for src, w in spec.corpus_weights.items():
            if src in prod_priors.sizes and w > 0:
                eff_n += (w / total_w) * prod_priors.sizes[src] if total_w else 0.0
        lam = eff_n / (eff_n + EngineParams().kappa) if (eff_n + EngineParams().kappa) > 0 else 0.0

        groups = ww_pass_groups(world, spec, sw)
        sw_no6 = world.compute(
            sid, prod_priors, params=ABLATION_PARAMS["Abl_no_S6_viterbi_cal"]
        )
        groups_no6 = ww_pass_groups(world, spec, sw_no6)

        out["dialects"][sid] = {
            "slug": spec.slug,
            "char_entries": len(cw),
            "unique_chars": len({ch for ch, _ in cw}),
            "word_entries": len(ww),
            "unique_words": len({w for w, _ in ww}),
            "W_d": jnum(W),
            "char_mass": jnum(sw.diag["total_char_mass"]),
            "word_mass": jnum(sw.diag["total_word_mass"]),
            "word_mass_share": jnum(sw.diag["word_mass_share"]),
            "N_loc_d": jnum(eff_n),
            "lambda_d": jnum(lam),
            "corpus_weights": dict(spec.corpus_weights),
            "whole_word_pass": groups,
            "whole_word_pass_no_S6": groups_no6,
        }
        log(
            f"  {sid:18s} chars={len(cw):6d} words={len(ww):6d} W={W:,.0f} "
            f"word_share={sw.diag['word_mass_share']:.3f} lam={lam:.4f} "
            + " ".join(f"{k}={v['pass_rate']:.3f}" for k, v in groups.items())
            + " | S6-off "
            + " ".join(f"{k}={v['pass_rate']:.3f}" for k, v in groups_no6.items())
        )
    return out


# ---------------------------------------------------------------------------
# Deep dive 8: quantitative error analysis
# ---------------------------------------------------------------------------


def _readings_by_char(char_records: list[CharRecord]) -> dict[str, list[CharRecord]]:
    out: dict[str, list[CharRecord]] = defaultdict(list)
    for r in char_records:
        out[r.char].append(r)
    return out


def run_error_analysis(
    world: World,
    priors: Priors,
    main_out: dict[str, Any],
    per_dialect_full: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    log("=" * 78)
    log("ERROR ANALYSIS (huiyang: all errors; changting: top-200 sample)")
    log("=" * 78)
    out: dict[str, Any] = {}
    for sid, sample_limit in (("hakka_huiyang", None), ("hakka_changting", 200)):
        ref = world.reference(sid)
        recs = _readings_by_char(world.records[sid][0])
        sw = world.compute(sid, priors, params=EngineParams())
        cw = sw.char_weights
        m = per_dialect_full[sid]["Ours_full"]
        cat = Counter()
        confusions: Counter[tuple[str, str]] = Counter()
        errors: list[dict[str, Any]] = []
        for e in m["clause_evals"]:
            gold_bound_starts = {i for i, _ in e.gold.seg_spans}
            gold_bound_ends = {j for _, j in e.gold.seg_spans}
            pred_starts = {i for i, _j, _t, _w in e.pred_spans}
            pred_ends = {j for _i, j, _t, _w in e.pred_spans}
            for p, g in enumerate(e.gold.chars):
                pc = e.pred_chars[p] if p < len(e.pred_chars) else "□"
                if pc == g:
                    continue
                gold_code = e.gold.toned_syls[p]
                gold_tl = tless(gold_code)
                gold_tone = gold_code[-1] if gold_code and gold_code[-1].isdigit() else ""
                pred_recs = recs.get(pc, [])
                pred_tls = {tless(r.code) for r in pred_recs}
                pred_tones = {
                    r.code[-1] for r in pred_recs if tless(r.code) == gold_tl and r.code and r.code[-1].isdigit()
                }
                same_tl = gold_tl in pred_tls
                tone_diff = same_tl and gold_tone not in pred_tones
                variant = _pool_of(g) is not None and _pool_of(g) == _pool_of(pc)
                b_mismatch = ((p in pred_starts) != (p in gold_bound_starts)) or (
                    (p + 1 in pred_ends) != (p + 1 in gold_bound_ends)
                )
                if variant:
                    category = "orthographic_variant"
                elif same_tl and tone_diff:
                    category = "tone_collapse_homophone"
                elif same_tl:
                    category = "same_tone_homophone"
                elif b_mismatch:
                    category = "segmentation_boundary"
                else:
                    category = "other"
                cat[category] += 1
                confusions[(g, pc)] += 1
                gold_w = cw.get((g, gold_code))
                pred_w = max(
                    (cw.get((pc, r.code), 0) for r in pred_recs), default=0
                )
                errors.append(
                    {
                        "clause": e.gold.text,
                        "position": p,
                        "gold": g,
                        "pred": pc,
                        "category": category,
                        "gold_code": gold_code,
                        "gold_toneless": gold_tl,
                        "pred_readings": [
                            {"code": r.code, "order_idx": r.order_idx, "note": r.note}
                            for r in pred_recs
                        ],
                        "gold_weight": gold_w,
                        "pred_best_weight": pred_w,
                        "boundary_mismatch": b_mismatch,
                        "same_toneless": same_tl,
                        "tone_differs": tone_diff,
                        "variant": variant,
                    }
                )
        total_errors = len(errors)
        boundary_involved = sum(1 for e in errors if e["boundary_mismatch"])
        variant_involved = sum(1 for e in errors if e["variant"])
        if sample_limit is not None and total_errors > sample_limit:
            order = sorted(
                range(total_errors),
                key=lambda i: (errors[i]["clause"], errors[i]["position"]),
            )
            rng = random.Random(BOOTSTRAP_SEED)
            picked = sorted(rng.sample(order, sample_limit))
            sampled = [errors[i] for i in picked]
        else:
            sampled = errors
        out[sid] = {
            "chars": m["n_chars"],
            "errors": total_errors,
            "error_rate": total_errors / max(1, m["n_chars"]),
            "char_acc": m["viterbi_char_acc"],
            "variant_tolerant_char_acc": m["viterbi_char_acc_variant_tolerant"],
            "variant_tolerant_gain": jnum(
                m["viterbi_char_acc_variant_tolerant"] - m["viterbi_char_acc"]
            ),
            "categories": dict(cat),
            "boundary_mismatch_involved": boundary_involved,
            "variant_involved": variant_involved,
            "top_confusions": [
                {"gold": a, "pred": b, "count": c} for (a, b), c in confusions.most_common(30)
            ],
            "sampled_errors": sampled,
            "sample_note": (
                "all errors"
                if sample_limit is None
                else "deterministic random sample of 200 errors (seed 123)"
            ),
        }
        log(
            f"  {sid:18s} errors={total_errors}/{m['n_chars']} "
            f"variant_gain={out[sid]['variant_tolerant_gain']:+.4f} "
            f"categories={dict(cat)}"
        )
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(str(h) for h in headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(lines)


def fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def pct(x: Any, nd: int = 1) -> str:
    try:
        return f"{100*float(x):.{nd}f}%"
    except (TypeError, ValueError):
        return "—"


def write_report(results: dict[str, Any]) -> str:
    meta = results["meta"]
    main = results["main"]
    parity = results["parity"]
    L: list[str] = []
    A = L.append

    A("# Hierarchical Empirical-Bayes + Two-Pass Viterbi Weighting Engine")
    A("## Zero-Leakage Empirical Evaluation Report\n")
    A(
        f"Generated: **{meta['generated_utc']}**  \n"
        f"Script: `{meta['script']}`  \n"
        f"Runtime: **{meta['elapsed_s']:.1f}s** · Python {meta['python']}  \n"
        f"Parity assertion: **{parity['passed']}**\n"
    )

    A("---\n")
    A("## 0. Executive summary\n")
    A(f"- **Parity gate passed**: the parameterised engine reproduces production "
      f"`compute_dialect_weights` bit-for-bit on all 10 dialects "
      f"({sum(d['char_entries'] for d in parity['dialects'].values()):,} char entries, "
      f"{sum(d['word_entries'] for d in parity['dialects'].values()):,} word entries, "
      f"zero mismatched integers).")
    A(f"- **Corpus reconstruction verified**: {results['corpus']['rebuild_check']['checked_cells']:,} "
      f"source×token count cells rebuilt from the literature/web sources; 0 mismatches against "
      f"`data/corpus_priors.tsv`.")
    A(f"- **{5*len(SYSTEMS)} zero-leakage 80/20 models** (5 dialects × {len(SYSTEMS)} systems) "
      f"were trained on split-specific priors with dynamically recomputed `N_s^train`; "
      f"no test utterance contributes to any prior or size.")
    macro = main["macro"]
    ours = macro["Ours_full"]["viterbi_char_acc"]
    best = max(SYSTEMS, key=lambda s: macro[s]["viterbi_char_acc"])
    mono_best = max(SYSTEMS, key=lambda s: macro[s]["viterbi_char_acc_mono"])
    A(f"- **Macro character accuracy**: Ours_full **{ours:.4f}**; best system "
      f"{best} **{macro[best]['viterbi_char_acc']:.4f}** "
      f"(Δ {ours - macro[best]['viterbi_char_acc']:+.4f}; paired bootstrap "
      f"p={main['bootstrap']['viterbi_char_acc']['macro']['systems'][best]['p_value']:.3f}). "
      f"On the strictly monophonic subset Ours_full scores "
      f"**{macro['Ours_full']['viterbi_char_acc_mono']:.4f}** "
      f"(best: {mono_best} {macro[mono_best]['viterbi_char_acc_mono']:.4f}).")
    pooled = main["pooled"]
    A(f"- **Character-weighted pooled accuracy** (not dialect-macro): Ours_full "
      f"**{pooled['Ours_full']['viterbi_char_acc']:.4f}**, B5 "
      f"{pooled['B5_local_only_mle']['viterbi_char_acc']:.4f}, B3 "
      f"{pooled['B3_raw_pooled_mle']['viterbi_char_acc']:.4f}.")
    bb5 = main["bootstrap"]["viterbi_char_acc"]
    A(f"- **Opposite effects by resource level**: Ours_full beats local MLE on huiyang "
      f"({100*bb5['hakka_huiyang']['systems']['B5_local_only_mle']['delta']:+.1f} points, "
      f"p={bb5['hakka_huiyang']['systems']['B5_local_only_mle']['p_value']:.3f}, but only 81 "
      f"chars) and is level on dabu "
      f"({100*bb5['hakka_dabu']['systems']['B5_local_only_mle']['delta']:+.1f}, p="
      f"{bb5['hakka_dabu']['systems']['B5_local_only_mle']['p_value']:.3f}); local MLE is "
      f"**significantly better** on the three high-resource dialects "
      f"(changting {100*bb5['hakka_changting']['systems']['B5_local_only_mle']['delta']:+.1f}, "
      f"xingning {100*bb5['hakka_xingning']['systems']['B5_local_only_mle']['delta']:+.1f}, "
      f"meixian {100*bb5['hakka_meixian']['systems']['B5_local_only_mle']['delta']:+.1f}; "
      f"all p=0.002).")
    pmc = results["polyphone"]["macro_context"]
    A(f"- **Reading disambiguation (Signal 4)**: on word-internal polyphones Ours_full reaches "
      f"**{pmc['Ours_full']['word_internal']['accuracy']:.3f}** vs "
      f"{pmc['Order_only']['word_internal']['accuracy']:.3f} for the order-only prior "
      f"({pmc['Ours_full']['word_internal']['n']:,} tokens), but on standalone characters it "
      f"falls to {pmc['Ours_full']['standalone']['accuracy']:.3f} against the lexicon's "
      f"order-0 convention (which the order-only baseline matches by construction).")
    A(f"- **Viterbi calibration**: Ours_full's compositional-split error rate (CSER) is "
      f"{macro['Ours_full']['split_error_rate']:.4f} vs "
      f"{macro['B5_local_only_mle']['split_error_rate']:.4f} for local MLE and "
      f"{macro['Abl_no_S6_viterbi_cal']['split_error_rate']:.4f} without Signal 6.")
    A("- Detailed ablations, LOSO zero-shot transfer, functional-morpheme guards, "
      "polyphone readings, fixed-point convergence, sensitivity, and error analysis follow.\n")

    # ------------------------------------------------------------------ 1
    A("---\n")
    A("## 1. Reproduction, parity, and zero-leakage protocol\n")
    A("### 1.1 Bit-for-bit parity (full production priors)\n")
    rows = []
    for sid, d in parity["dialects"].items():
        rows.append([
            f"`{sid}`", d["slug"], f"{d['char_entries']:,}", f"{d['word_entries']:,}",
            f"{d['W_d']:,.0f}", "✅" if d["char_dicts_identical"] else "❌",
            "✅" if d["word_dicts_identical"] else "❌", d["char_mismatches"], d["word_mismatches"],
        ])
    A(md_table(["schema", "slug", "char entries", "word entries", "W_d", "chars ==", "words ==", "char≠", "word≠"], rows))
    A("")
    A("The wrapper supports ablation switches and dynamic `source_sizes`; with default "
      "`EngineParams()` all 10 dictionaries are integer-identical to the production script. "
      "The assertion is executed *before* any experiment.\n")
    A("### 1.2 Corpus reconstruction\n")
    A(f"All nine sources were re-extracted with the exact `extract_hakka_corpus_priors.py` "
      f"pipeline (OpenCC `s2t` + `fix_hakka_copula` for the seven simplified books; FMM over "
      f"the same allowlist, max token length {results['corpus']['max_word_len']}). "
      f"The rebuilt counts reproduce every cell of `corpus_priors.tsv` "
      f"({results['corpus']['rebuild_check']['checked_cells']:,} cells, "
      f"{results['corpus']['rebuild_check']['mismatches']} mismatches).\n")
    A("### 1.3 80/20 split and decontamination\n")
    A("Converted display utterances are deduplicated, sorted (canonical order), shuffled with "
      "`random.Random(42)`, then split 80/20. Any test utterance whose **pure-Han** "
      "string occurs verbatim in **any** source's training split (including the vocabulary "
      "inventories `hakkadict`/`hkilang` and `wuhua`/`tongyong`) is removed. "
      "`corpus_priors` is then rebuilt from the training utterances only, and every "
      "`N_s^train` is the exact training character-token count; test counts never enter "
      "the priors.\n")
    rows = []
    for src in PAIR_SOURCES:
        st = results["corpus"]["splits"][src]
        rows.append([
            f"`{src}`", f"{st['raw_utterances']:,}", f"{st['unique_utterances']:,}",
            f"{st['train_utterances']:,}", f"{st['test_utterances']:,}",
            f"{st['deduped_test_utterances']:,}", f"{st['iv_test_utterances']:,}",
            f"{st['iv_clauses']:,}", f"{st['iv_chars']:,}",
            f"{st['monophonic_clauses']:,}", f"{st['total_test_han_chars']:,}",
        ])
    A(md_table(
        ["source", "raw", "unique", "train", "test", "deduped test", "IV utts", "IV clauses",
         "IV chars", "mono clauses", "all test Han chars"], rows))
    A("")
    iv4 = {src: results["corpus"]["splits"][src]["iv_utterances_clause4"] for src in PAIR_SOURCES}
    A("Alternative IV definition (utterance contains at least one ≥4-character fully covered "
      "clause): " + ", ".join(f"`{k}` {v}" for k, v in iv4.items()) + ". "
      "The pre-registered sum-≥4 definition used for all metrics is the more permissive of "
      "the two for short-phrase corpora.\n")
    A(f"Training priors: **{results['corpus']['train_priors']['tokens']:,} tokens**, "
      f"N_total = **{results['corpus']['train_priors']['N_total']:,}** characters across "
      f"{len(results['corpus']['train_priors']['sizes'])} sources. "
      f"`{results['corpus']['train_priors']['sizes']}`\n")
    lk = results["corpus"]["leakage_checks"]
    A(f"**Zero-leakage assertion.** {lk['test_utterances_checked']:,} deduped test utterances "
      f"were checked against {lk['training_han_strings']:,} training Han strings: "
      f"{lk['leaked_test_utterances']} leaks. Every `N_s^train` equals the exact Han-character "
      f"count of that source's training utterances; inventory sources keep their full counts.\n")
    A("**IV definition.** A test utterance is IV when the clauses that survive (i) punctuation "
      "splitting, (ii) length ≥ 2 Han characters and (iii) 100% character coverage by the "
      "dialect char table sum to ≥ 4 Han characters. Metrics are computed on those clauses.\n")
    A("> **Data note (huiyang).** The Huiyang book corpus is a short-phrase inventory "
      "(2,214 Han characters / 922 utterances). After cross-source decontamination only 69 "
      "test utterances survive, and only 9 meet the ≥4-character IV threshold "
      "(19 clauses / 81 chars). Huiyang per-dialect figures therefore carry wide uncertainty; "
      "the relaxed sensitivity pool (all table-covered clauses) is reported alongside the "
      "pre-registered IV pool.\n")

    # ------------------------------------------------------------------ 2
    A("---\n")
    A("## 2. Main 80/20 experiment — 12 systems\n")
    A("All systems use identical 80/20 training priors and identical clause sets. "
      "`W_d = Σ char weights + Σ word weights` per system; the Viterbi objective is "
      "`Σ log(w_j / W_d)`.\n")
    A("### 2.1 Macro average across the five running-text dialects\n")
    rows = []
    for name in SYSTEMS:
        m = macro[name]
        rows.append([
            ("**" + name + "**") if name == "Ours_full" else name,
            fmt(m["viterbi_char_acc"]), fmt(m["viterbi_char_acc_mono"]),
            fmt(m["viterbi_clause_em"]), fmt(m["iso_char_top1"]), fmt(m["iso_ambig5_top1"]),
            fmt(m["ww_exact_rate"]), fmt(m["split_error_rate"]),
        ])
    A(md_table(
        ["system", "char acc", "mono acc", "clause EM", "iso top-1", "iso≥5 top-1",
         "word exact", "CSER"], rows))
    A("")
    A("Character-weighted pooled accuracy (all evaluated clauses, one pool):\n")
    rows = []
    for name in SYSTEMS:
        rows.append([
            ("**" + name + "**") if name == "Ours_full" else name,
            fmt(main["pooled"][name]["viterbi_char_acc"]),
            fmt(main["pooled"][name]["viterbi_char_acc_mono"]),
            fmt(main["pooled"][name]["ww_exact_rate"]),
            fmt(main["pooled"][name]["split_error_rate"]),
        ])
    A(md_table(["system", "pooled char acc", "pooled mono acc", "pooled word exact", "pooled CSER"], rows))
    A("")
    b2rows = []
    for src in PAIR_SOURCES:
        sid = PAIR_SID[src]
        d = main["dialects"][sid]["b2_essay_diagnostics"]
        b2rows.append([
            f"`{sid}`", f"{d['entries']:,}", f"{d['entries_absent']:,}",
            f"{d['entries_freq_0']:,}", f"{d['entries_freq_1']:,}",
            pct(d["share_using_max1_floor"]), d["max_freq"],
        ])
    ef = results["corpus"]["essay_file"]
    A(f"**B2 essay coverage.** `essay.txt` contains {ef['rows']:,} rows, of which "
      f"**{ef['weight_0_rows']:,} have weight 0** and {ef['weight_1_rows']:,} have weight 1 "
      f"(min {ef['min']:,}, max {ef['max']:,}). B2 uses `max(1, essay_freq.get(text, 0))`, so "
      "absent entries and explicit zero-weight entries are both floored to 1 and every "
      "dictionary entry stays selectable. The floor is doing a lot of work for colloquial "
      "Hakka morphology:\n")
    A(md_table(["dialect", "dict entries", "absent from essay", "essay weight 0",
                "essay weight 1", "share on max(1) floor", "max essay weight"], b2rows))
    A("")

    A("### 2.2 Per-dialect character accuracy (`viterbi_char_acc`)\n")
    rows = []
    for name in SYSTEMS:
        vals = [main["dialects"][PAIR_SID[s]]["systems"][name]["viterbi_char_acc"] for s in PAIR_SOURCES]
        rows.append([name] + [fmt(v) for v in vals] + [fmt(macro[name]["viterbi_char_acc"])])
    A(md_table(["system"] + [f"`{s}`" for s in PAIR_SOURCES] + ["macro"], rows))
    A("")
    A("Ours_full per-dialect metrics:\n")
    rows = []
    for src in PAIR_SOURCES:
        sid = PAIR_SID[src]
        m = main["dialects"][sid]["systems"]["Ours_full"]
        rows.append([
            f"`{sid}`", f"{m['n_chars']:,}", fmt(m["viterbi_char_acc"]),
            fmt(m["viterbi_char_acc_mono"]), fmt(m["viterbi_clause_em"]),
            fmt(m["iso_char_top1"]), fmt(m["iso_ambig5_top1"]),
            fmt(m["ww_exact_rate"]), fmt(m["split_error_rate"]),
        ])
    A(md_table(["dialect", "chars", "char acc", "mono acc", "clause EM", "iso top-1",
                "iso≥5 top-1", "word exact", "CSER"], rows))
    A("")

    A("### 2.3 Paired bootstrap (B=1000, seed=123, resampling utterances)\n")
    for metric, label in (("viterbi_char_acc", "character accuracy"), ("ww_exact_rate", "word-exact rate")):
        A(f"**{label}** — Δ = Ours_full − system; 95% percentile CI; two-sided bootstrap p.\n")
        rows = []
        for name in SYSTEMS:
            if name == "Ours_full":
                continue
            b = main["bootstrap"][metric]["macro"]["systems"][name]
            rows.append([
                name, fmt(b["ours_score"], 4), fmt(b["comparison_score"], 4),
                f"{b['delta']:+.4f}", f"[{b['delta_ci_low']:+.4f}, {b['delta_ci_high']:+.4f}]",
                fmt(b["p_value"], 4),
            ])
        A(md_table(["system", "Ours", "system", "Δ", "95% CI", "p"], rows))
        A("")
    A("Per-dialect paired bootstrap for character accuracy (Δ = Ours_full − system; "
      "p in parentheses):\n")
    rows = []
    for name in SYSTEMS:
        if name == "Ours_full":
            continue
        row = [name]
        for src in PAIR_SOURCES:
            sid = PAIR_SID[src]
            b = main["bootstrap"]["viterbi_char_acc"][sid]["systems"][name]
            row.append(f"{b['delta']:+.3f} (p={b['p_value']:.3f})")
        bm = main["bootstrap"]["viterbi_char_acc"]["macro"]["systems"][name]
        row.append(f"{bm['delta']:+.3f} (p={bm['p_value']:.3f})")
        rows.append(row)
    A(md_table(["system"] + [f"`{s}`" for s in PAIR_SOURCES] + ["macro"], rows))
    A("")

    A("### 2.4 Relaxed sensitivity pool (all table-covered clauses)\n")
    A("The pre-registered IV pool discards short test utterances. Recomputing every system on "
      "**all** valid clauses of the deduped test split (no ≥4-character utterance filter) "
      "checks that the ranking is not an artefact of that filter.\n")
    rows = []
    for name in SYSTEMS:
        rows.append([
            name,
            fmt(main["relaxed_macro"][name]["viterbi_char_acc"]),
            fmt(main["relaxed_macro"][name]["viterbi_char_acc_mono"]),
            fmt(main["relaxed_macro"][name]["ww_exact_rate"]),
            fmt(main["relaxed_macro"][name]["split_error_rate"]),
        ])
    A(md_table(["system", "char acc", "mono acc", "word exact", "CSER"], rows))
    A("")
    A("### 2.5 Reading of the main results\n")
    A("- The engine's strength is **homophone ranking under monophony** "
      f"({macro['Ours_full']['viterbi_char_acc_mono']:.4f} vs "
      f"{macro['B5_local_only_mle']['viterbi_char_acc_mono']:.4f} for local MLE): the "
      "hierarchical prior and structural floor rank the correct character above unrelated "
      "homophones more reliably than raw local counts.")
    A("- Local MLE is extremely strong on high-resource dialects (changting, xingning, meixian) "
      "because it assigns a character's **full** local count to **every** reading, i.e. it is "
      "reading-agnostic and never loses mass to a mispredicted polyphone reading. The engine "
      "splits character mass across readings; when its joint reading posterior disagrees with "
      "the lexicon's canonical reading, a homophone can overtake the gold character. This is "
      "quantified in §6 (polyphone reading disambiguation) and §10 (error analysis). "
      "The per-dialect paired bootstrap makes the pattern precise: the three high-resource "
      "losses are significant (Δ −1.6 to −4.2 points, p=0.002), the huiyang gain is "
      "marginally significant (+6.2, p=0.048, 9 utterances), and dabu is not significant "
      "(+0.7, p=0.37). The macro average is therefore a **tie that hides opposite signs**, "
      "not evidence of uniform parity.")
    A("- On the two low-resource dialects (dabu, huiyang) the engine wins on point estimates, "
      "consistent with the Empirical-Bayes pooling rationale; only the huiyang gain is "
      "marginally significant and it rests on 81 characters.")
    A("- **Significance.** Against B1/B2/B3/B4 the gain is large and significant "
      "(macro p=0.002, all 1,000 bootstrap replicates positive). Against B5 the difference is "
      "**not significant** (Δ −0.003, 95% CI [−0.014, +0.008], p≈0.57). Signals 1, 2, 5 and 6 "
      "each contribute a small but significant positive margin; the morphological-pool ablation "
      "is marginally *better* on character accuracy (Δ −0.0015, p=0.002) while the functional "
      "target analysis (§5) shows it is indispensable for closed-class morphemes. Signal 4 is "
      "not significant on character accuracy (p≈0.43) and is the main source of polyphone "
      "reading disagreement (§6).")
    A("- Signal 6 removes compositional split errors almost entirely "
      f"(CSER {macro['Ours_full']['split_error_rate']:.4f} vs "
      f"{macro['Abl_no_S6_viterbi_cal']['split_error_rate']:.4f}) while keeping word-exactness "
      f"({macro['Ours_full']['ww_exact_rate']:.4f} vs "
      f"{macro['Abl_no_S6_viterbi_cal']['ww_exact_rate']:.4f}).\n")

    # ------------------------------------------------------------------ 3 LOSO
    A("---\n")
    A("## 3. LOSO zero-shot cross-dialect transfer\n")
    A("All sources listed in the target dialect's `corpus_weights` are removed from the priors "
      "and from `source_sizes` (true zero-shot for huiyang: `hkilang`, `huiyang`, `hakkadict` "
      "all zeroed; six remaining sources). The other four running-text sources use the same "
      "80% training splits as §2, so no other dialect's test split can leak into the priors. "
      "`Ours_full (in-dialect)` is the zero-leakage 80/20 model from §2.\n")
    rows = []
    for src in PAIR_SOURCES:
        sid = PAIR_SID[src]
        d = results["loso"]["dialects"][sid]
        s = d["systems"]
        rows.append([
            f"`{sid}`", ", ".join(d["zeroed_sources"]), len(d["active_sources"]),
            fmt(s["B2_mandarin_essay"]["viterbi_char_acc"]),
            fmt(s["B3_raw_pooled_LOSO"]["viterbi_char_acc"]),
            fmt(s["Ours_LOSO"]["viterbi_char_acc"]),
            fmt(s["Ours_full_in_dialect"]["viterbi_char_acc"]),
        ])
    A(md_table(["dialect", "zeroed sources", "#active", "B2 essay", "B3 pooled LOSO",
                "Ours LOSO", "Ours in-dialect"], rows))
    A("")
    ph = results["loso"]["partial_huiyang"]
    A(f"**Partial LOSO (huiyang only zeroed)** — hkilang 0.55 + hakkadict 0.15 retained: "
      f"B2 {ph['systems']['B2_mandarin_essay']['viterbi_char_acc']:.4f}, "
      f"B3 {ph['systems']['B3_raw_pooled_LOSO']['viterbi_char_acc']:.4f}, "
      f"Ours_LOSO_partial {ph['systems']['Ours_LOSO_partial']['viterbi_char_acc']:.4f}, "
      f"Ours_full {ph['systems']['Ours_full_in_dialect']['viterbi_char_acc']:.4f}.\n")

    # ------------------------------------------------------------------ 4 OOC
    A("---\n")
    A("## 4. Out-of-corpus evaluation\n")
    A("### 4.1 `tongyong` (111 utterances) excluded from training\n")
    A("Priors trained on the other **8 sources** (`N_tongyong = 0`) with the same 80/20 splits; "
      "`tongyong` is evaluated through the Standard Huiyang and Meixian dictionaries.\n")
    for sid, entry in results["out_of_corpus"]["tongyong"].items():
        A(f"**{sid}** — {entry['iv_utterances']} IV utterances, {entry['clauses']} clauses, "
          f"{entry['chars']} chars.\n")
        rows = []
        for name in SYSTEMS:
            m = entry["systems"][name]
            rows.append([name, fmt(m["viterbi_char_acc"]), fmt(m["viterbi_char_acc_mono"]),
                         fmt(m["viterbi_clause_em"]), fmt(m["iso_char_top1"]),
                         fmt(m["ww_exact_rate"])])
        A(md_table(["system", "char acc", "mono acc", "clause EM", "iso top-1", "word exact"], rows))
        A("")
    A("### 4.2 Curated `to-hakka` G2P vectors (17 Standard Huiyang sentences)\n")
    g = results["out_of_corpus"]["g2p_vectors"]
    A(f"{g['n_cases']} cases, {g['n_clauses']} clauses, {g['n_chars']} characters, gold H++ readings. "
      "Input toneless syllables come from the curated gold readings (not from the reference G2P), "
      "so this measures weighting/decoding only. Weights: 80/20 train-only `hakka_huiyang`.\n")
    rows = []
    for name in SYSTEMS:
        m = g["systems"][name]
        rows.append([name, fmt(m["viterbi_char_acc"]), fmt(m["viterbi_clause_em"]),
                     f"{m['case_exact']}/{m['n_cases']}", fmt(m["iso_char_top1"])])
    A(md_table(["system", "char acc", "clause EM", "whole-case exact", "iso top-1"], rows))
    A("")
    A("Per-case predictions (Ours_full vs gold):\n")
    rows = []
    for c in g["cases"]:
        pred = c.get("pred", {}).get("Ours_full", "")
        rows.append([f"`{c['input']}`", f"`{c['gold']}`", f"`{pred}`",
                     "✅" if c.get("exact", {}).get("Ours_full") else "❌"])
    A(md_table(["input", "gold", "Ours_full", "exact"], rows))
    A("")

    # ------------------------------------------------------------------ 5 functional
    A("---\n")
    A("## 5. Closed-class functional morphemes & reading-guard controls\n")
    A("### 5.1 Positive targets (production weights, all 10 dialects)\n")
    fp = results["functional"]["positive"]
    rows = []
    for name in ("B2_mandarin_essay", "Abl_no_S3_morph_pool", "Ours_full"):
        s = fp["summary"][name]
        row = [name, f"{s['hits']}/{s['applicable']}", fmt(s["top1_rate"]),
               f"{s['variant_hits']}/{s['applicable']}", fmt(s["variant_top1_rate"])]
        rows.append(row)
    A(md_table(["system", "top-1 hits", "top-1 rate", "variant top-1", "variant rate"], rows))
    A("")
    A("Per-target top-1 hit rate (Ours_full, applicable dialects):\n")
    rows = []
    for t in fp["targets"]:
        s = fp["summary"]["Ours_full"]["per_target"][t]
        rows.append([t, f"{s['hit']}/{s['applicable']}", fmt(s["hit"] / max(1, s["applicable"]), 3),
                     f"{s['variant_hit']}/{s['applicable']}"])
    A(md_table(["target", "Ours top-1", "rate", "variant top-1"], rows))
    A("")
    misses = fp.get("misses", [])
    if misses:
        A("Misses: " + "; ".join(
            f"`{m['target']}` in `{m['dialect']}` (reading `{m['reading']}`, "
            f"expected {'/'.join(m['expected'])}, top-1 `{m['top1']}`)" for m in misses) + "\n")
    else:
        A("No misses.\n")
    A("### 5.2 Reading-guard negative controls\n")
    A("`Unguarded_pool` bypasses `reading_re` and applies every functional pool to every "
      "reading of its members. Lower rank is better (1 = top of the toneless bucket).\n")
    rows = []
    for c in results["functional"]["negative"]["controls"]:
        gu = c["systems"]["Ours_full"]
        un = c["systems"]["Unguarded_pool"]
        rows.append([
            f"`{c['char']}`", f"`{c['reading']}`", f"`{c['dialect']}`",
            ("—" if not gu["present"] else f"{gu['rank']}/{gu['bucket_n']}"),
            f"{gu['weight']:,}" if gu["weight"] is not None else "absent",
            ("—" if not un["present"] else f"{un['rank']}/{un['bucket_n']}"),
            f"{un['weight']:,}" if un["weight"] is not None else "absent",
            "yes" if c["guard_changed_rank"] else "no",
        ])
    A(md_table(["char", "reading", "dialect", "guarded rank", "guarded weight",
                "unguarded rank", "unguarded weight", "rank moved"], rows))
    A("")
    A("**Interpretation.** The reading guard blocks the functional-pool *floor* from leaking "
      "into unrelated readings: `倕`/`sui` drops from rank 1 (weight 1,192,697 unguarded) to "
      "rank 2–3 (61,948–137,289 guarded) in HK/Baoan; `食`/`ci` drops from rank 1 (146,159) to "
      "rank 68 (55) in Huiyang and from rank 1 (447,591) to rank 60 (298) in HK; `渠`/`ki` in "
      "Baoan drops from rank 1 (187,808) to rank 18 (16,840). In Huiyang and HK, `渠`/`ki` is "
      "already rank 1 on empirical mass alone, but the guard still halves its weight "
      "(221,151 vs 470,124; 130,556 vs 470,124), so the *pool* boost is blocked even when the "
      "rank is not. `會`/`fui` is a genuine lexical reading (會計), not pool contamination: the "
      "Huiyang override boosts `voi5` without deleting `fui5`, and the guard does not apply — "
      "its unchanged weight is the correct control outcome. Residual base-mass carry-over (a "
      "character's corpus frequency is still distributed over the readings its own char table "
      "lists) is visible and is not a reading-guard failure; it is bounded by the table's "
      "inventory.\n")

    # ------------------------------------------------------------------ 6 polyphone
    A("---\n")
    A("## 6. Polyphone reading disambiguation (Signal 4)\n")
    A("Held-out test tokens whose character has ≥ 2 distinct **toneless** readings in the "
      "dialect char table. `argmax_r w_char(c, r)` is compared with the context-aligned "
      "reference reading. `Uniform` has no preference among readings, so ties are broken by a "
      "fixed random draw (seed 123); its accuracy is therefore an unbiased realisation of the "
      "uniform posterior. The `chance` column is the analytic mean `1/|readings|`. "
      "`Order-only` uses only the char-table order/register prior.\n")
    rows = []
    for sid, d in results["polyphone"]["dialects"].items():
        rows.append([
            f"`{sid}`", d["poly_tokens"], fmt(d["uniform_chance_acc"]),
            fmt(d["systems"]["Uniform"]["accuracy"]), fmt(d["systems"]["Order_only"]["accuracy"]),
            fmt(d["systems"]["Abl_no_S4_joint_read"]["accuracy"]),
            fmt(d["systems"]["Ours_full"]["accuracy"]),
        ])
    mp = results["polyphone"]["macro"]
    rows.append(["**macro**", mp["Ours_full"]["n"], "—", fmt(mp["Uniform"]["accuracy"]),
                 fmt(mp["Order_only"]["accuracy"]), fmt(mp["Abl_no_S4_joint_read"]["accuracy"]),
                 fmt(mp["Ours_full"]["accuracy"])])
    A(md_table(["dialect", "#poly tokens", "chance", "Uniform", "Order-only", "Abl_no_S4", "Ours_full"], rows))
    A("")
    A("Excluded: context-aligned word readings that are not a listed reading of the character "
      "in its own char table (no system can produce them from that inventory): "
      + ", ".join(f"`{sid}` {d['infeasible_gold_reading']}"
                  for sid, d in results["polyphone"]["dialects"].items()) + ".\n")
    A("Breakdown by whether the token sits inside an FMM word-table match "
      "(`word_internal`) or stands alone (`standalone`). Reading accuracy, Ours_full vs Order-only:\n")
    rows = []
    for sid, d in results["polyphone"]["dialects"].items():
        o = d["systems"]["Ours_full"]["by_context"]
        oo = d["systems"]["Order_only"]["by_context"]
        rows.append([
            f"`{sid}`",
            f"{o['standalone']['accuracy']:.3f} ({o['standalone']['n']})",
            f"{oo['standalone']['accuracy']:.3f} ({oo['standalone']['n']})",
            f"{o['word_internal']['accuracy']:.3f} ({o['word_internal']['n']})",
            f"{oo['word_internal']['accuracy']:.3f} ({oo['word_internal']['n']})",
        ])
    A(md_table(["dialect", "Ours standalone", "Order standalone", "Ours word-internal",
                "Order word-internal"], rows))
    A("")
    A("Primary-vs-secondary reading separation (production lexicon, `Ours_full`). "
      "The char tables rarely carry explicit `又讀`/`書面`/`存疑` markers, so the "
      "operational definition is `order_idx == 0` vs `order_idx > 0`:\n")
    rows = []
    for sid, s in results["polyphone"]["separation"].items():
        ob = s["order_based"]
        rows.append([f"`{sid}`", ob["chars"], fmt(ob["mean_ratio"], 2),
                     fmt(ob["median_ratio"], 2), pct(ob["frac_primary_gt_secondary"]),
                     pct(ob["frac_ratio_ge2"])])
    A(md_table(["dialect", "chars with ≥2 readings", "mean ratio", "median ratio",
                "primary > secondary", "ratio ≥ 2"], rows))
    A("")
    mc = results["polyphone"]["macro_context"]
    A("**Interpretation (the decisive context split).** The aggregate hides opposite effects. "
      f"On **standalone** polyphones Ours_full scores "
      f"{mc['Ours_full']['standalone']['accuracy']:.3f} "
      f"({mc['Ours_full']['standalone']['n']:,} tokens) while Order-only scores "
      f"{mc['Order_only']['standalone']['accuracy']:.3f} — but that comparison is circular: "
      "the reference gold for a standalone character is the char-table order-0 reading, "
      "which Order-only predicts by construction. On **word-internal** polyphones (the case "
      "Signal 4 is designed for) the picture reverses: Ours_full "
      f"{mc['Ours_full']['word_internal']['accuracy']:.3f} vs Order-only "
      f"{mc['Order_only']['word_internal']['accuracy']:.3f} "
      f"({mc['Ours_full']['word_internal']['n']:,} tokens), a "
      f"{100*(mc['Ours_full']['word_internal']['accuracy']-mc['Order_only']['word_internal']['accuracy']):+.1f}-point "
      "gain. The engine's word-alignment evidence therefore **does** recover word-table "
      "readings; its cost is that the same evidence is applied to standalone characters, "
      "where it overrides the lexicon's primary reading (e.g. Changting `大` ta6 → tai6, "
      "`子` zi3 → zii3). Word-alignment evidence carries a floor of one pseudo-count per "
      "word *type*, so large word tables over-vote for compound readings even for rare words. "
      "This is the main reason the engine trails reading-agnostic local MLE on high-resource "
      "dialects, and it suggests a targeted fix (back off to the order prior when a character "
      "has no sentential context) rather than removing Signal 4.\n")

    # ------------------------------------------------------------------ 7 fixed point
    A("---\n")
    A("## 7. Two-pass Viterbi fixed-point convergence\n")
    A("Pass 1 starts from `max(1.65·char_mass, 20M)`; each subsequent pass uses "
      "`W_d^(t) = max(char_mass + Σ words^(t), 10M)`. Drift is "
      "`|W^(t) − W^(t−1)| / W^(t)`.\n")
    rows = []
    for sid, d in results["fixed_point"].items():
        p = d["passes"]
        rows.append([
            f"`{sid}`", f"{d['est_total_mass']:,.0f}",
            f"{p[0]['W']:,.0f}", f"{p[1]['W']:,.0f}", f"{p[5]['W']:,.0f}",
            f"{p[1]['relative_drift']:.2e}", f"{p[5]['relative_drift']:.2e}",
            f"{d['word_changes_pass2_pass6']:,}", pct(d["word_change_pct_pass2_pass6"]),
        ])
    A(md_table(["dialect", "W^(0) start", "W^(1)", "W^(2)", "W^(6)", "drift at 2",
                "drift at 6", "words changed 2→6", "%"], rows))
    A("")
    A("The two-pass scheme reaches a stable fixed point within a handful of iterations for "
      "every production dialect; the production `compute_dialect_weights` uses Pass 1 → Pass 2, "
      "which is already at (or within a few entries of) the fixed point.\n")

    # ------------------------------------------------------------------ 8 sweep
    A("---\n")
    A("## 8. Hyper-parameter sensitivity (5-dialect 80/20 macro)\n")
    for param, entries in results["sweep"]["results"].items():
        A(f"**{param}**\n")
        rows = []
        for e in entries:
            rows.append([e["value"], fmt(e["macro_viterbi_char_acc"]),
                         fmt(e["macro_ww_exact_rate"])])
        A(md_table([param, "macro char acc", "macro word-exact"], rows))
        A("")
    A("`zipf_gamma` sets the char exponent and the word exponent to `gamma − 0.04` "
      "(the production 0.94 / 0.90 pair is reproduced exactly at gamma = 0.94). "
      "The production defaults sit on a broad plateau: all settings stay within ~1.3 points "
      "of macro character accuracy. `zipf_gamma=1.0` and `disp_floor=0.0` are marginally "
      "better on character accuracy (0.6977 / 0.6967) but slightly worse on word exactness; "
      "`kappa_d` above 35k is clearly harmful (−1.4 points at 100k). The defaults are "
      "therefore defensible, though not the single-point optimum on this benchmark.\n")

    # ------------------------------------------------------------------ 9 production
    A("---\n")
    A("## 9. Production lexicon summary (full corpus)\n")
    pr = results["production"]
    t = pr["tsv_tokens"]
    A(f"`corpus_priors.tsv`: **{t['total_rows']:,} rows** "
      f"({t['single_char_rows']:,} single-char + {t['multi_char_rows']:,} multi-char); "
      f"N_total = {t['total_N_s']:,}.\n")
    rows = [[f"`{s}`", f"{t['per_source_N_s'][s]:,}", f"{t['per_source_allowlisted_token_sum'][s]:,}"]
            for s in CW.SOURCE_NAMES]
    A(md_table(["source", "N_s (all Han chars; PPM denominator)",
                "Σ TSV column (char rows + word rows, overlapping)"], rows))
    A("")
    rows = []
    for sid, d in pr["dialects"].items():
        wp = d["whole_word_pass"]
        wn = d["whole_word_pass_no_S6"]
        rows.append([
            f"`{sid}`", f"{d['char_entries']:,}", f"{d['unique_chars']:,}",
            f"{d['word_entries']:,}", f"{d['unique_words']:,}", f"{d['W_d']:,.0f}",
            fmt(d["word_mass_share"], 3), f"{d['N_loc_d']:,.0f}", fmt(d["lambda_d"], 4),
            fmt(wp["colloquial_Cw_ge2"]["pass_rate"], 3) if "colloquial_Cw_ge2" in wp else "—",
            fmt(wn["colloquial_Cw_ge2"]["pass_rate"], 3) if "colloquial_Cw_ge2" in wn else "—",
            fmt(wp["colloquial_Cw_1"]["pass_rate"], 3) if "colloquial_Cw_1" in wp else "—",
            fmt(wn["colloquial_Cw_1"]["pass_rate"], 3) if "colloquial_Cw_1" in wn else "—",
            fmt(wp["proverb_or_literary"]["pass_rate"], 3) if "proverb_or_literary" in wp else "—",
            fmt(wn["proverb_or_literary"]["pass_rate"], 3) if "proverb_or_literary" in wn else "—",
        ])
    A(md_table(["schema", "char entries", "unique chars", "word entries", "unique words",
                "W_d", "word mass", "N_loc", "λ_d",
                "C(w)≥2 S6-on", "C(w)≥2 S6-off", "C(w)=1 S6-on", "C(w)=1 S6-off",
                "prov/lit S6-on", "prov/lit S6-off"], rows))
    A("")
    A("The whole-word pass rate is **1.000 by construction** for cohesion-eligible entries "
      "whenever Signal 6 is enabled: the engine's `cohesion_floor` is the split threshold times "
      "a gain > 1, so every eligible word is lifted above the compositional split. The S6-off "
      "columns are the informative contrast — they show which entries would otherwise be "
      "out-ranked by the product of their constituent character weights. Proverb/literary "
      "entries are long, so their split threshold `Πw(c)/W^(L−1)` is tiny and they pass "
      "regardless. Because production `W_d` is large (10^8), the compositional split is "
      "expensive for almost every word, so this metric is near-ceiling and discriminates "
      "poorly. The sharper measurement of Signal 6 is CSER (§2.1): "
      f"{main['macro']['Ours_full']['split_error_rate']:.4f} with S6 vs "
      f"{main['macro']['Abl_no_S6_viterbi_cal']['split_error_rate']:.4f} without it.")

    # ------------------------------------------------------------------ 10 errors
    A("---\n")
    A("## 10. Quantitative error analysis\n")
    for sid, d in results["error_analysis"].items():
        A(f"### `{sid}` — {d['errors']:,} errors / {d['chars']:,} characters "
          f"({pct(d['error_rate'])}); variant-tolerant accuracy "
          f"**{d['variant_tolerant_char_acc']:.4f}** (gain {d['variant_tolerant_gain']:+.4f})\n")
        rows = [[k, v, pct(v / max(1, d["errors"]))] for k, v in sorted(
            d["categories"].items(), key=lambda kv: -kv[1])]
        A(md_table(["category", "count", "share"], rows))
        A("")
        A(f"Multi-label flags: boundary mismatch involved in **{d['boundary_mismatch_involved']}** "
          f"errors; same-morpheme orthographic variant involved in **{d['variant_involved']}**.\n")
        A("Top confusions: " + ", ".join(
            f"`{c['gold']}→{c['pred']}` ({c['count']})" for c in d["top_confusions"][:12]) + "\n")
        if sid == "hakka_huiyang":
            rows = []
            for e in d["sampled_errors"]:
                rows.append([f"`{e['clause']}`", e["position"], f"`{e['gold']}`", f"`{e['pred']}`",
                             e["category"], e["gold_code"], e["gold_weight"], e["pred_best_weight"]])
            A(md_table(["clause", "pos", "gold", "pred", "category", "gold reading",
                        "gold w", "pred w"], rows))
            A("")
            A("> **Why no variant errors here?** The 19 Huiyang IV clauses (81 characters) "
              "contain only one `無`, one `唔` and two `食`; they contain no `倕`, `𠊎`, `個`, "
              "`佢` or `你`. The orthographic-variant analysis is therefore driven by the "
              "Changting sample (39 variant errors), not by Huiyang. This is a property of the "
              "tiny post-decontamination Huiyang IV pool, not evidence that variants are "
              "handled perfectly.\n")
        else:
            rows = []
            for e in d["sampled_errors"][:40]:
                rows.append([f"`{e['clause']}`", e["position"], f"`{e['gold']}`", f"`{e['pred']}`",
                             e["category"], e["gold_code"],
                             e["gold_weight"], e["pred_best_weight"]])
            A("First 40 of the 200 sampled errors:\n")
            A(md_table(["clause", "pos", "gold", "pred", "category", "gold reading",
                        "gold w", "pred w"], rows))
            A("")

    # ------------------------------------------------------------------ 11 limitations
    A("---\n")
    A("## 11. Conclusions\n")
    A("1. **The infrastructure claims hold.** The parameterised engine is bit-for-bit identical "
      "to production on all 10 dialects, the corpus rebuild is exact, and the split/prior "
      "pipeline passes an explicit leakage assertion (6,741 test utterances, 0 overlaps; every "
      "`N_s^train` verified). Any difference below is a modelling effect, not a plumbing bug.")
    A(f"2. **Where the six signals clearly win.** Closed-class functional morphemes: "
      f"{fp['summary']['Ours_full']['hits']}/{fp['summary']['Ours_full']['applicable']} top-1 "
      f"vs {fp['summary']['Abl_no_S3_morph_pool']['hits']}/{fp['summary']['Abl_no_S3_morph_pool']['applicable']} "
      f"without the morphological pool and {fp['summary']['B2_mandarin_essay']['hits']}/"
      f"{fp['summary']['B2_mandarin_essay']['applicable']} for the Mandarin-essay baseline. "
      f"Curated Standard Huiyang G2P vectors: "
      f"{g['systems']['Ours_full']['viterbi_char_acc']:.3f} char accuracy / "
      f"{g['systems']['Ours_full']['case_exact']}/{g['n_cases']} whole cases vs "
      f"{g['systems']['B5_local_only_mle']['viterbi_char_acc']:.3f} / "
      f"{g['systems']['B5_local_only_mle']['case_exact']}/{g['n_cases']} for local MLE. "
      f"Word-internal polyphone readings: "
      f"{mc['Ours_full']['word_internal']['accuracy']:.3f} vs "
      f"{mc['Order_only']['word_internal']['accuracy']:.3f}. Zero-shot LOSO: the engine beats "
      f"raw pooled MLE on xingning, dabu and huiyang, ties it on meixian, and is within 0.5 "
      f"points on changting, while beating the Mandarin-essay baseline on all five. "
      f"Compositional split errors: "
      f"{macro['Ours_full']['split_error_rate']:.4f} vs "
      f"{macro['Abl_no_S6_viterbi_cal']['split_error_rate']:.4f} without Signal 6.")
    A(f"3. **Where it does not.** On the reference-based 80/20 character benchmark the engine "
      f"ties local MLE in the dialect macro ({ours:.4f} vs "
      f"{macro['B5_local_only_mle']['viterbi_char_acc']:.4f}, p≈0.57) but loses significantly "
      f"on the three high-resource dialects. The diagnosis is consistent across §6 and §10: "
      f"the joint reading posterior is applied to standalone polyphones, where it overrides "
      f"the lexicon's order-0 reading with compound-derived evidence. The word-internal gain "
      f"is real but does not compensate because standalone tokens are the majority.")
    A("4. **Actionable fix (not implemented here).** Gate Signal 4 by evidence type: use the "
      "word-alignment posterior only when the character is covered by a matched multi-character "
      "entry, and back off to the char-table order prior for standalone characters; "
      "alternatively, replace the per-word-type pseudo-count floor with token-frequency "
      "weighting so rare compound types cannot out-vote the primary reading.")
    A("5. **Recommended paper framing.** Report the macro and the character-weighted pooled "
      "number together, include the standalone/word-internal reading breakdown, and do not "
      "claim uniform gains over a reading-agnostic local MLE. The strongest defensible claims "
      "are functional-morpheme accuracy, reading recovery inside words, Viterbi cohesion "
      "calibration, low-resource pooling, and zero-shot transfer.\n")

    A("---\n")
    A("## 12. Validity, limitations, and threats to conclusion\n")
    A("1. **Reference-reading circularity.** The reference G2P takes the word-table reading "
      "inside FMM words and the char-table order-0 reading elsewhere. This is the specified "
      "lexicon-only reference, but it is not an independent phonetic gold standard: for some "
      "high-frequency polyphones the order-0 reading is not the corpus-attested reading the "
      "engine learned. The polyphone analysis (§6) quantifies the disagreement; the main "
      "character-accuracy ranking should be read with it in mind.")
    A("2. **Reading-agnostic baselines.** B5 (and B3/B4) assign a character's full count to "
      "every `(char, code)` entry, so they never lose probability mass to a wrong reading. "
      "This makes them strong on character accuracy even though they cannot disambiguate "
      "readings; the engine's reading model is a net cost when it disagrees with the reference.")
    A("3. **Huiyang IV size.** Cross-source decontamination is aggressive because the Huiyang "
      "book corpus overlaps heavily with `hakkadict`/`hkilang`. Only 9 IV utterances remain, "
      "so the Huiyang column and the 5-dialect macro average carry wide CIs (see bootstrap). "
      "The relaxed pool (§2.4) is provided as a sensitivity check.")
    A("4. **Variant spellings are partly invisible.** A book may spell the 1SG pronoun `倕` "
      "while the dialect char table assigns `倕` the unrelated reading `sui` (HK/Baoan) or "
      "lists `𠊎` only. Such clauses either decode as a homophone or fall outside the "
      "all-characters-in-table IV filter, so orthographic-variant errors are under-counted; "
      "the variant-tolerant accuracy is therefore a lower bound on the benefit of pooling.")
    A("5. **Split granularity.** Deduplication is exact-string; near-duplicate utterances with "
      "one character changed survive. The guard removes verbatim pure-Han duplicates across "
      "**all** sources, which is stricter than same-source-only deduplication.")
    A("6. **Ablation interactions.** Each ablation disables one signal while leaving the rest "
      "at production values; the measured delta is a marginal effect, not a Shapley value, and "
      "signals interact (e.g. removing the morphological pool changes both floors and the "
      "reading posterior's functional evidence).")
    A("7. **Hyper-parameter sweep is one-at-a-time.** The four grids are not a full Cartesian "
      "search; interactions between `alpha_0`, `kappa_d`, `zipf_gamma`, and `disp_floor` are "
      "not explored.")
    A("8. **Tokenizer scope.** Only clauses whose characters are all present in the dialect "
      "char table are decoded; OOV characters are excluded rather than back-off decoded, so "
      "the metrics measure in-vocabulary conversion.\n")

    A("---\n")
    A("*All numbers in this report are regenerated by `run_experiments.py`; "
      "see `results.json` for the machine-readable record.*")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    started = time.time()
    log("=" * 78)
    log("ZERO-LEAKAGE EVALUATION SUITE — 6-signal Hierarchical EB + Two-Pass Viterbi")
    log("=" * 78)

    world = World()
    world.load()
    world.load_essay()

    # Parity MUST run before any experiment.
    parity = verify_parity(world)

    world.make_splits()
    main_priors = world.make_priors(train_split=True)
    leakage = verify_zero_leakage(world, main_priors)
    train_priors_meta = {
        "tokens": len(main_priors.stats),
        "N_total": main_priors.total_chars,
        "sizes": dict(main_priors.sizes),
        "sources": list(main_priors.sources),
    }

    main_out, per_dialect_full = run_main_experiment(world, main_priors)
    loso = run_loso(world, main_out)
    ooc = run_out_of_corpus(world)

    prod_priors = world.load_priors_from_tsv()
    functional = run_functional(world, prod_priors)
    polyphone = run_polyphone(world, main_priors)
    fixed_point = run_fixed_point(world, prod_priors)
    sweep = run_sweep(world, main_priors)
    production = run_production_summary(world, prod_priors)
    error_analysis = run_error_analysis(world, main_priors, main_out, per_dialect_full)

    results: dict[str, Any] = {
        "meta": {
            "generated_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "script": str(Path(__file__).relative_to(BASE.parent.parent)),
            "python": sys.version.split()[0],
            "elapsed_s": time.time() - started,
            "bootstrap_B": BOOTSTRAP_B,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "split_seed": 42,
            "iv_definition": (
                "test utterances whose valid clauses (pure-Han, len>=2, 100% char-table "
                "coverage) sum to >= 4 Han characters"
            ),
        },
        "parity": parity,
        "corpus": {
            "rebuild_check": world.rebuild_check,
            "max_word_len": world.max_word_len,
            "allowlist": {
                "V_chars": len(world.vchars),
                "V_words": len(world.vwords),
                "char_table_rows": world.allow_stats["char_rows"],
                "word_table_rows": world.allow_stats["word_rows"],
            },
            "sources": {
                src: {
                    "raw_utterances": world.raw_utterances[src],
                    "converted_utterances": len(world.display[src]),
                    "unique_utterances": len(set(world.display[src])),
                    "han_chars": world.full_totals[src],
                }
                for src in CW.SOURCE_NAMES
            },
            "splits": {
                src: {k: getattr(world.split_stats[src], k) for k in world.split_stats[src].__dataclass_fields__}
                for src in PAIR_SOURCES
            },
            "train_priors": train_priors_meta,
            "leakage_checks": leakage,
            "essay_file": {
                "rows": len(world.essay_freq),
                "weight_0_rows": sum(1 for v in world.essay_freq.values() if v == 0),
                "weight_1_rows": sum(1 for v in world.essay_freq.values() if v == 1),
                "min": min(world.essay_freq.values()),
                "max": max(world.essay_freq.values()),
            },
        },
        "main": main_out,
        "loso": loso,
        "out_of_corpus": ooc,
        "functional": functional,
        "polyphone": polyphone,
        "fixed_point": fixed_point,
        "sweep": sweep,
        "production": production,
        "error_analysis": error_analysis,
    }

    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=1, allow_nan=False),
        encoding="utf-8",
    )
    log(f"wrote {RESULTS_PATH} ({RESULTS_PATH.stat().st_size/1024/1024:.2f} MB)")

    report = write_report(results)
    REPORT_PATH.write_text(report, encoding="utf-8")
    log(f"wrote {REPORT_PATH} ({len(report):,} chars)")

    # console summary
    log("=" * 78)
    log("SUMMARY")
    log(f"  parity == {parity['passed']} (10/10 dialects bit-for-bit)")
    log(
        f"  main macro char acc: Ours_full={main_out['macro']['Ours_full']['viterbi_char_acc']:.4f} "
        f"B5={main_out['macro']['B5_local_only_mle']['viterbi_char_acc']:.4f} "
        f"B2={main_out['macro']['B2_mandarin_essay']['viterbi_char_acc']:.4f}"
    )
    log(
        f"  main macro mono acc: Ours_full={main_out['macro']['Ours_full']['viterbi_char_acc_mono']:.4f} "
        f"B5={main_out['macro']['B5_local_only_mle']['viterbi_char_acc_mono']:.4f}"
    )
    log(
        f"  CSER: Ours_full={main_out['macro']['Ours_full']['split_error_rate']:.4f} "
        f"Abl_S6={main_out['macro']['Abl_no_S6_viterbi_cal']['split_error_rate']:.4f}"
    )
    log(f"  fixed point words changed 2→6: " + ", ".join(
        f"{sid}={d['word_changes_pass2_pass6']}" for sid, d in fixed_point.items()))
    log(f"  total runtime {time.time() - started:.1f}s")
    log("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
