#!/usr/bin/env python3
"""Zero-leakage empirical evaluation of the HEB-V v0.2.0 weighting engine.

This script is self-contained with respect to the *evaluation harness*: it
imports the exact `World`, `ViterbiDecoder`, `make_splits()`,
`build_eval_items()`, essay loader and corpus extractor from
`run_experiments.py` (read-only), after installing an import shim for the two
v0.1.0 constants that the new production `compute_weights.py` deliberately
removed.  It implements `WeightEngineV2`, a parameterised re-implementation of
production `compute_weights.compute_dialect_weights` (v0.2.0), and asserts
bit-for-bit parity on all 10 production dialects before any experiment runs.

Outputs
-------
    results_v2.json
    canonical_numbers_v2.md
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
import os
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

sys.dont_write_bytecode = True

BASE = Path(__file__).resolve().parent
PROJECTS = Path(os.environ.get("HAKKA_PROJECTS_DIR", str(Path(__file__).resolve().parents[3])))
RIME = PROJECTS / "rime-hakka"
RIME_SCRIPTS = RIME / "scripts"
EXTRACT_DIR = PROJECTS / "Hagngi-Data" / "_scratch" / "rime-build"
for _p in (str(EXTRACT_DIR), str(RIME_SCRIPTS), str(BASE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import compute_weights as CW  # noqa: E402

# ---------------------------------------------------------------------------
# Import shim for run_experiments.py (v0.1.0 harness, do not edit it).
# `run_experiments` defines EngineParams with the old ALPHA_LOCAL_SHRINK and its
# v0.1 engine reads HUIYANG_STANDALONE_OVERRIDES.  Neither constant exists in
# the v0.2.0 production module.  We add them in memory only; the on-disk
# repositories are untouched.
# ---------------------------------------------------------------------------
if not hasattr(CW, "ALPHA_LOCAL_SHRINK"):
    CW.ALPHA_LOCAL_SHRINK = 8_000.0
if not hasattr(CW, "HUIYANG_STANDALONE_OVERRIDES"):
    CW.HUIYANG_STANDALONE_OVERRIDES = {
        "的": "did7",
        "分": "fun1",
        "發": "fad7",
        "知": "zi1",
        "坐": "co1",
        "會": "voi5",
        "重": "cung5",
        "還": "han2",
    }

import run_experiments as RE  # noqa: E402

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


PAIR_SOURCES = RE.PAIR_SOURCES
PAIR_SID = RE.PAIR_SID
SID_PAIR = RE.SID_PAIR
HAN = RE.HAN


def tless(code: str) -> str:
    return RE.tless(code)


# ---------------------------------------------------------------------------
# System registry
# ---------------------------------------------------------------------------
SYSTEMS: tuple[str, ...] = (
    "B1_uniform",
    "B2_mandarin_essay",
    "B3_raw_pooled_mle",
    "B4_macro_avg_ppm",
    "B5_local_only_mle",
    "B5_local_norm",
    "B5_local_rate_norm",
    "HEBV_v01_legacy",
    "HEBV_full",
    "Abl_no_S1_pan_eb",
    "Abl_no_S2_hier_shrink",
    "Abl_no_S2_homograph_iso",
    "Abl_no_S3_morph_pool",
    "Abl_no_S4_joint_read",
    "Abl_no_S5_struct_prior",
    "Abl_no_S6_viterbi_cal",
)
BASELINES = tuple(s for s in SYSTEMS if s.startswith("B"))
ABLATIONS = tuple(s for s in SYSTEMS if s.startswith("Abl_"))

BOOTSTRAP_B = 10_000
BOOTSTRAP_SEED = 123

#: Exact orthographic-variant equivalence sets requested for `var_tol_acc`.
VARIANT_SETS: tuple[frozenset[str], ...] = (
    frozenset({"𠊎", "倕", "涯", "崖"}),
    frozenset({"你", "㚢", "爾", "汝", "攸"}),
    frozenset({"佢", "渠"}),
    frozenset({"唔", "毋"}),
    frozenset({"冇", "無"}),
    frozenset({"個", "嘅"}),
)
VARIANT_GROUP: dict[str, int] = {
    ch: i for i, group in enumerate(VARIANT_SETS) for ch in group
}


def is_variant(gold: str, pred: str) -> bool:
    if gold == pred:
        return True
    g = VARIANT_GROUP.get(gold)
    return g is not None and g == VARIANT_GROUP.get(pred)


#: v0.1.0 functional pools (old 2SG without `li`; old EXIST_NEG with `vu`).
OLD_FUNCTIONAL_POOLS: tuple[CW.MorphemePool, ...] = (
    CW.MorphemePool(
        name="1SG",
        members=("𠊎", "倕", "涯", "崖"),
        reading_re=re.compile(r"^(ngai|nga|nia)[1235]?$"),
        canonical_bonus={"𠊎": 1.35, "倕": 1.05, "涯": 0.45, "崖": 0.40},
        floor_ppm=6_000.0,
        dialect_prefer={
            "meixian": ("𠊎", "倕"),
            "changting": ("𠊎", "倕"),
            "xingning": ("𠊎", "倕"),
            "wuhua": ("𠊎", "崖"),
        },
    ),
    CW.MorphemePool(
        name="2SG",
        members=("你", "爾", "汝", "攸"),
        reading_re=re.compile(r"^(ngi|ni|n|hen)[1235]?$"),
        canonical_bonus={"你": 1.25, "爾": 0.65, "汝": 0.55, "攸": 0.45},
        floor_ppm=3_500.0,
    ),
    CW.MorphemePool(
        name="3SG",
        members=("佢", "渠"),
        reading_re=re.compile(r"^(gi|gia|gie|ge)[1235]?$"),
        canonical_bonus={"佢": 1.30, "渠": 0.45},
        floor_ppm=5_200.0,
        dialect_prefer={"changting": ("渠", "佢")},
    ),
    CW.MorphemePool(
        name="NEG",
        members=("唔", "毋"),
        reading_re=re.compile(r"^(m|ng|ung)[1235]?$"),
        canonical_bonus={"唔": 1.35, "毋": 0.35},
        floor_ppm=8_000.0,
    ),
    CW.MorphemePool(
        name="EXIST_NEG",
        members=("冇", "無"),
        reading_re=re.compile(r"^(mo|moo|mau|meu|vu)[1235]?$"),
        canonical_bonus={"冇": 1.15, "無": 1.10},
        floor_ppm=3_000.0,
    ),
    CW.MorphemePool(
        name="POSSESSIVE",
        members=("個", "嘅"),
        reading_re=re.compile(r"^(ge|gei|gai|go)[356]?$"),
        canonical_bonus={"個": 1.30, "嘅": 0.90},
        floor_ppm=4_800.0,
    ),
    CW.MorphemePool(
        name="COPULA",
        members=("係",),
        reading_re=re.compile(r"^(he|hei|shii|sii|si)[56]?$"),
        canonical_bonus={"係": 1.25},
        floor_ppm=4_500.0,
    ),
    CW.MorphemePool(
        name="CORE_EAT",
        members=("食",),
        reading_re=re.compile(r"^(sid|shid|shii|sed)[5678]?$"),
        canonical_bonus={"食": 1.15},
        floor_ppm=3_600.0,
    ),
)


@contextmanager
def old_pools_active():
    saved = CW.FUNCTIONAL_POOLS
    CW.FUNCTIONAL_POOLS = OLD_FUNCTIONAL_POOLS  # type: ignore[assignment]
    try:
        yield
    finally:
        CW.FUNCTIONAL_POOLS = saved  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Parameterised v0.2.0 engine
# ---------------------------------------------------------------------------
@dataclass
class ParamsV2:
    alpha_source: float = CW.ALPHA_SOURCE_SHRINK
    kappa: float = CW.KAPPA_DIALECT_PRIOR
    disp_floor: float = CW.DISPERSION_FLOOR
    zipf_char: float = CW.ZIPF_CHAR_EXP
    zipf_word: float = CW.ZIPF_WORD_EXP
    beta_primary: float = CW.PRIOR_BETA_PRIMARY
    beta_secondary: float = CW.PRIOR_BETA_SECONDARY
    func_boost_base: float = CW.FUNC_BOOST_BASE
    dict_eps: float = CW.WORD_ALIGN_DICT_EPS
    log_slope: float = CW.WORD_ALIGN_LOG_SLOPE
    # Signal switches (True = production behaviour)
    use_pan_eb: bool = True
    isolate_homograph: bool = True
    use_morph_pool: bool = True
    use_joint_read: bool = True
    use_struct_prior: bool = True
    use_viterbi_cal: bool = True
    # Reading-guard counterexample
    unguarded_pools: bool = False


ABLATION_PARAMS: dict[str, ParamsV2] = {
    "Abl_no_S1_pan_eb": ParamsV2(use_pan_eb=False),
    "Abl_no_S2_homograph_iso": ParamsV2(isolate_homograph=False),
    "Abl_no_S3_morph_pool": ParamsV2(use_morph_pool=False),
    "Abl_no_S4_joint_read": ParamsV2(use_joint_read=False),
    "Abl_no_S5_struct_prior": ParamsV2(use_struct_prior=False),
    "Abl_no_S6_viterbi_cal": ParamsV2(use_viterbi_cal=False),
}


class WeightEngineV2:
    """Parameterised re-implementation of `compute_weights.compute_dialect_weights`.

    With ``ParamsV2()`` the arithmetic is bit-for-bit identical to the v0.2.0
    production function; verified on all 10 dialects / full priors by
    :func:`run_parity_gate`.
    """

    def __init__(
        self,
        *,
        dialect_slug: str,
        corpus_weights: dict[str, float],
        char_records: list[CW.CharRecord],
        word_records: list[CW.WordRecord],
        priors: RE.Priors,
        common_chars: set[str],
        global_char_consensus: dict[str, int],
        global_word_consensus: dict[str, int],
        params: ParamsV2 | None = None,
    ) -> None:
        self.slug = dialect_slug
        self.corpus_weights = dict(corpus_weights)
        self.char_records = char_records
        self.word_records = word_records
        self.priors = priors
        self.common_chars = common_chars
        self.global_char_consensus = global_char_consensus
        self.global_word_consensus = global_word_consensus
        self.p = params or ParamsV2()
        self._sqrt = {s: math.sqrt(n) for s, n in priors.sizes.items() if n > 0}
        self._sum_sqrt = sum(self._sqrt[s] for s in priors.sources if s in self._sqrt)

    # -- Signal 1 ---------------------------------------------------------
    def _pan(self, st: CW.CorpusStats) -> float:
        p = self.p
        if st.total_count <= 0:
            return 0.0
        if not p.use_pan_eb:
            return 1_000_000.0 * st.total_count / max(1, self.priors.total_chars)
        p_pool = st.total_count / max(1, self.priors.total_chars)
        weighted_p = 0.0
        for s in self.priors.sources:
            n_s = self.priors.sizes.get(s, 0)
            if n_s <= 0 or s not in self._sqrt:
                continue
            c_s = st.counts.get(s, 0)
            p_hat = (c_s + p.alpha_source * p_pool) / (n_s + p.alpha_source)
            weighted_p += self._sqrt[s] * p_hat
        mean_ppm = 1_000_000.0 * (weighted_p / max(1e-12, self._sum_sqrt))
        return mean_ppm * (
            p.disp_floor + (1.0 - p.disp_floor) * max(0.0, min(1.0, st.disp))
        )

    # -- Signal 2 ---------------------------------------------------------
    def _smoothed(self, token: str, *, isolate_homograph: bool = False) -> float:
        st = self.priors.stats.get(token)
        if st is None or st.total_count <= 0:
            return 0.0
        pan = 0.0 if isolate_homograph else self._pan(st)
        if not self.corpus_weights:
            return pan
        total_w = sum(
            w
            for src, w in self.corpus_weights.items()
            if src in self.priors.sizes and self.priors.sizes[src] > 0 and w > 0
        )
        if total_w <= 0:
            return pan
        acc = 0.0
        for src, w in self.corpus_weights.items():
            if src not in self.priors.sizes or w <= 0:
                continue
            nw = w / total_w
            n_s = self.priors.sizes[src]
            c_s = st.counts.get(src, 0)
            acc += nw * (
                (1_000_000.0 * c_s + self.p.kappa * pan) / (n_s + self.p.kappa)
            )
        return acc

    # -- Main -------------------------------------------------------------
    def compute(
        self, trace_passes: bool = False
    ) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int], dict[str, Any]]:
        p = self.p

        by_char: dict[str, list[CW.CharRecord]] = defaultdict(list)
        for cr in self.char_records:
            by_char[cr.char].append(cr)

        char_to_pools: dict[str, list[CW.MorphemePool]] = defaultdict(list)
        if p.use_morph_pool:
            for pool in CW.FUNCTIONAL_POOLS:
                for m in pool.members:
                    char_to_pools[m].append(pool)

        # --- cross-dialect homograph isolation ---------------------------
        isolated_homographs: set[str] = set()
        if p.isolate_homograph:
            for ch, plist in char_to_pools.items():
                multi_plist = [
                    pool for pool in plist if pool.name in CW.MULTI_ORTHOGRAPHY_POOLS
                ]
                if not multi_plist or ch not in by_char:
                    continue
                if not any(
                    pool.reading_re.match(cr.code)
                    for pool in multi_plist
                    for cr in by_char[ch]
                ):
                    isolated_homographs.add(ch)

        # --- Step 1: word-level character-reading evidence ---------------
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
            w_ev = (p.dict_eps + p.log_slope * math.log1p(w_ppm)) * reg_m * type_m

            han = CW._extract_hanzi_chars(w)
            syls = wr.code.split()
            if len(han) == len(syls) and "合音" not in wr.note:
                for ch, syl in zip(han, syls):
                    word_char_reading_mass[ch][syl] += w_ev
                    word_char_deg[ch] += 1
            else:
                for ch in han:
                    word_char_deg[ch] += 1

        # --- Step 2: pooled closed-class functional morpheme PPM ---------
        pool_ppm_by_name: dict[str, float] = {}
        if p.use_morph_pool:
            for pool in CW.FUNCTIONAL_POOLS:
                pooled = sum(self._smoothed(m) for m in pool.members)
                pool_ppm_by_name[pool.name] = max(pooled, pool.floor_ppm)

        # --- Step 3: character base mass and joint reading posterior -----
        char_weights: dict[tuple[str, str], int] = {}

        for ch, recs in by_char.items():
            c_ppm = self._smoothed(
                ch, isolate_homograph=(ch in isolated_homographs)
            )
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
                cons_factor = 1.0
                literacy_floor = 0.0

            spoken_score = 320.0 * (c_ppm ** p.zipf_char) if c_ppm > 0 else 0.0
            base_char_mass = max(spoken_score, literacy_floor)

            ev_map = word_char_reading_mass.get(ch, Counter())
            comp_ev_map = {r: math.sqrt(v) for r, v in ev_map.items() if v > 0.0}
            total_comp_ev = sum(comp_ev_map.values())

            pool_match_seen: Counter[str] = Counter()
            reading_scores: list[tuple[CW.CharRecord, float, float]] = []
            raw_post_sum = 0.0

            for cr in recs:
                reg_m = CW._note_register_multiplier(cr.note, is_word=False)
                if cr.from_word_recovery:
                    reg_m *= 0.92
                word_ev = comp_ev_map.get(cr.code, 0.0)

                prior_beta = (
                    p.beta_primary
                    if cr.order_idx == 0
                    else (p.beta_secondary / (1.0 + 0.35 * cr.order_idx))
                )

                func_floor = 0.0
                func_ev_boost = 0.0
                if p.use_morph_pool:
                    for pool in char_to_pools.get(ch, ()):
                        if p.unguarded_pools or pool.reading_re.match(cr.code):
                            mrank = pool_match_seen[pool.name]
                            pool_match_seen[pool.name] += 1
                            bonus = pool.canonical_bonus.get(ch, 1.0)
                            pref = pool.dialect_prefer.get(self.slug)
                            if pref:
                                if ch == pref[0]:
                                    bonus = max(bonus, 1.40)
                                elif ch in pref:
                                    bonus = max(bonus, 1.15)
                            pooled_ppm = pool_ppm_by_name[pool.name] * bonus
                            func_floor = max(
                                func_floor, 320.0 * (pooled_ppm ** p.zipf_char)
                            )
                            if p.use_joint_read:
                                match_decay = 1.0 if mrank == 0 else (0.35 / mrank)
                                func_ev_boost = max(
                                    func_ev_boost,
                                    (p.func_boost_base + 1.5 * total_comp_ev)
                                    * match_decay,
                                )

                if p.use_joint_read:
                    alpha_r = (word_ev + func_ev_boost + prior_beta) * reg_m
                else:
                    # Uniform P_d(r | c) = 1 / |R_d(c)| (register discounts off)
                    alpha_r = 1.0

                raw_post_sum += alpha_r
                reading_scores.append((cr, alpha_r, func_floor))

            for cr, alpha_r, func_floor in reading_scores:
                p_r = (
                    alpha_r / raw_post_sum
                    if raw_post_sum > 0
                    else (1.0 / len(recs))
                )
                effective_char_mass = max(base_char_mass, func_floor)
                joint_mass = effective_char_mass * p_r
                w_int = max(
                    CW.MIN_WEIGHT,
                    min(CW.MAX_CHAR_WEIGHT, int(round(joint_mass))),
                )
                key = (cr.char, cr.code)
                if key not in char_weights or w_int > char_weights[key]:
                    char_weights[key] = w_int

        # --- Step 4: two-pass Viterbi-calibrated word weighting ----------
        total_char_mass = float(sum(char_weights.values()))
        est_total_mass = max(total_char_mass * 1.65, 20_000_000.0)

        def _score_words(total_mass: float) -> dict[tuple[str, str], int]:
            weights: dict[tuple[str, str], int] = {}
            for wr in self.word_records:
                w = wr.word
                w_ppm = word_ppm_cache.get(w, 0.0)
                w_cons = (
                    max(1, self.global_word_consensus.get(w, 1))
                    if p.use_struct_prior
                    else 1
                )
                type_m = (
                    CW.ENTRY_TYPE_MULT.get(wr.entry_type, 0.50)
                    if p.use_struct_prior
                    else 1.0
                )
                reg_m = CW._note_register_multiplier(wr.note, is_word=True)
                is_literary = "書面" in wr.note
                is_alt = "又讀" in wr.note
                is_proverb = wr.entry_type in ("諺語", "歇後語")

                cons_mult = (
                    1.0 + 0.50 * math.log(w_cons) if p.use_struct_prior else 1.0
                )
                spoken_w = (
                    950.0 * (w_ppm ** p.zipf_word) * cons_mult if w_ppm > 0 else 0.0
                )

                han = CW._extract_hanzi_chars(w)
                syls = wr.code.split()
                L = max(2, len(han))
                log_prod = 0.0
                for idx, ch in enumerate(han):
                    syl = syls[idx] if idx < len(syls) else ""
                    cw_val = char_weights.get((ch, syl))
                    if cw_val is None:
                        cands = [
                            char_weights[(ch, cr.code)]
                            for cr in by_char.get(ch, ())
                            if (ch, cr.code) in char_weights
                        ]
                        cw_val = max(cands) if cands else 200
                    log_prod += math.log(max(1.0, float(cw_val)))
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
                    dict_prior = 0.0

                cohesion_floor = 0.0
                if p.use_viterbi_cal:
                    if not is_proverb and not is_literary and not is_alt:
                        if w_ppm >= 1.0 or w_cons >= 2:
                            cohesion_gain = (
                                1.8
                                + 0.65 * math.log1p(w_ppm)
                                + 0.55 * math.log(w_cons)
                            )
                            cohesion_floor = split_threshold * cohesion_gain
                        elif wr.entry_type == "詞" and L <= 4:
                            cohesion_floor = split_threshold * 1.15
                    elif is_literary and w_ppm >= 5.0 and not is_alt:
                        cohesion_floor = split_threshold * (
                            1.2 + 0.35 * math.log1p(w_ppm)
                        )

                raw_score = max(
                    spoken_w + 0.30 * dict_prior, dict_prior, cohesion_floor
                )
                final_score = raw_score * type_m * reg_m

                if p.use_struct_prior:
                    if is_proverb:
                        final_score = min(final_score, 800.0)
                    elif is_literary and w_ppm < 1.0:
                        final_score = min(final_score, 1_500.0)

                w_int = max(
                    CW.MIN_WEIGHT,
                    min(CW.MAX_WORD_WEIGHT, int(round(final_score))),
                )
                key = (wr.word, wr.code)
                if key not in weights or w_int > weights[key]:
                    weights[key] = w_int
            return weights

        if p.use_viterbi_cal:
            pass1_words = _score_words(est_total_mass)
            actual_total_mass = max(
                total_char_mass + float(sum(pass1_words.values())),
                10_000_000.0,
            )
            word_weights = _score_words(actual_total_mass)
        else:
            word_weights = _score_words(est_total_mass)

        final_total_mass = total_char_mass + float(sum(word_weights.values()))
        diag: dict[str, Any] = {
            "char_entries": float(len(char_weights)),
            "word_entries": float(len(word_weights)),
            "total_char_mass": total_char_mass,
            "total_word_mass": float(sum(word_weights.values())),
            "final_total_mass": final_total_mass,
            "word_mass_share": float(sum(word_weights.values()))
            / max(1.0, final_total_mass),
            "est_total_mass": est_total_mass,
            "W_d": final_total_mass,
        }

        if trace_passes:
            trace: list[dict[str, float]] = []
            by_pass: dict[int, dict[tuple[str, str], int]] = {}
            prev_w = est_total_mass
            for t in range(1, 7):
                wts = _score_words(prev_w)
                w_now = max(
                    total_char_mass + float(sum(wts.values())), 10_000_000.0
                )
                drift = abs(w_now - prev_w) / w_now if w_now > 0 else 0.0
                trace.append(
                    {
                        "pass": float(t),
                        "W_prev": float(prev_w),
                        "W": float(w_now),
                        "relative_drift": float(drift),
                        "word_mass": float(sum(wts.values())),
                        "sub_threshold_entries": float(
                            sum(1 for v in wts.values() if v <= 1)
                        ),
                    }
                )
                by_pass[t] = wts
                prev_w = w_now
            w2 = by_pass[2]
            w6 = by_pass[6]
            changed = sum(
                1
                for key in set(w2) | set(w6)
                if w2.get(key) != w6.get(key)
            )
            diag["pass_trace"] = trace
            diag["word_changes_2_6"] = changed
            diag["word_change_pct_2_6"] = changed / max(1, len(w2))
            diag["word_entries_pass2"] = float(len(w2))
            diag["word_entries_pass6"] = float(len(w6))
            diag["final_total_mass"] = prev_w
            diag["W_d"] = prev_w
            word_weights = w6

        return char_weights, word_weights, diag


def make_empty_priors_like(priors: RE.Priors) -> RE.Priors:
    return priors


def compute_v2(
    world: RE.World,
    sid: str,
    priors: RE.Priors,
    *,
    params: ParamsV2 | None = None,
    corpus_weights: dict[str, float] | None = None,
    trace_passes: bool = False,
    name: str = "",
) -> RE.SystemWeights:
    spec = world.spec_by_sid[sid]
    cr, wr = world.records[sid]
    engine = WeightEngineV2(
        dialect_slug=spec.slug,
        corpus_weights=(
            spec.corpus_weights if corpus_weights is None else corpus_weights
        ),
        char_records=cr,
        word_records=wr,
        priors=priors,
        common_chars=world.common_chars,
        global_char_consensus=world.global_char_consensus,
        global_word_consensus=world.global_word_consensus,
        params=params,
    )
    cw, ww, diag = engine.compute(trace_passes=trace_passes)
    return RE.SystemWeights(name=name, char_weights=cw, word_weights=ww, diag=diag)


def compute_legacy(
    world: RE.World,
    sid: str,
    priors: RE.Priors,
    *,
    corpus_weights: dict[str, float] | None = None,
    name: str = "HEBV_v01_legacy",
) -> RE.SystemWeights:
    """Exact v0.1.0 engine: double shrinkage, old pools, 8 Huiyang overrides."""
    spec = world.spec_by_sid[sid]
    cr, wr = world.records[sid]
    params = RE.EngineParams(
        alpha_source=15_000.0,
        alpha_local=8_000.0,
        kappa=35_000.0,
        zipf_char=0.94,
        zipf_word=0.90,
        disp_floor=0.35,
        use_pan_eb=True,
        use_hier_shrink=True,
        use_morph_pool=True,
        use_joint_read=True,
        use_struct_prior=True,
        use_viterbi_cal=True,
        unguarded_pools=False,
    )
    with old_pools_active():
        engine = RE.WeightEngine(
            dialect_slug=spec.slug,
            corpus_weights=(
                spec.corpus_weights if corpus_weights is None else corpus_weights
            ),
            char_records=cr,
            word_records=wr,
            priors=priors,
            common_chars=world.common_chars,
            global_char_consensus=world.global_char_consensus,
            global_word_consensus=world.global_word_consensus,
            params=params,
        )
        cw, ww, diag = engine.compute()
    return RE.SystemWeights(name=name, char_weights=cw, word_weights=ww, diag=diag)


# ---------------------------------------------------------------------------
# Baselines (B1-B5)
# ---------------------------------------------------------------------------
def _char_reading_counts(world: RE.World, sid: str) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for cr in world.records[sid][0]:
        counts[cr.char] += 1
    return counts


def _local_count(
    st: CW.CorpusStats | None,
    spec: RE.DialectSpec,
    priors: RE.Priors,
) -> float:
    if st is None:
        return 0.0
    acc = 0.0
    for src, w in spec.corpus_weights.items():
        if src in priors.sizes:
            acc += w * st.counts.get(src, 0)
    return acc


def _local_rate(
    st: CW.CorpusStats | None,
    spec: RE.DialectSpec,
    priors: RE.Priors,
) -> float:
    if st is None:
        return 0.0
    acc = 0.0
    for src, w in spec.corpus_weights.items():
        if src in priors.sizes:
            n_s = priors.sizes[src]
            if n_s > 0:
                acc += w * 1_000_000.0 * st.counts.get(src, 0) / n_s
    return acc


def build_baseline_v2(
    world: RE.World,
    sid: str,
    priors: RE.Priors,
    name: str,
) -> RE.SystemWeights:
    spec = world.spec_by_sid[sid]
    char_keys, word_keys = RE._dictionary_keys(world, sid)
    n_reads = _char_reading_counts(world, sid)
    cw: dict[tuple[str, str], int] = {}
    ww: dict[tuple[str, str], int] = {}

    def weight_for(text: str, is_char: bool) -> int:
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
                if priors.sizes.get(s, 0) > 0
            ]
            mean_ppm = sum(vals) / max(1, len(vals))
            return max(1, int(round(100.0 * mean_ppm)))
        if name == "B5_local_only_mle":
            return max(1, int(round(_local_count(st, spec, priors))))
        if name == "B5_local_norm":
            acc = _local_count(st, spec, priors)
            denom = max(1, n_reads.get(text, 1)) if is_char else 1
            return max(1, int(round(acc / denom)))
        if name == "B5_local_rate_norm":
            acc = _local_rate(st, spec, priors)
            denom = max(1, n_reads.get(text, 1)) if is_char else 1
            return max(1, int(round(100.0 * acc / denom)))
        raise ValueError(name)

    for key in char_keys:
        cw[key] = weight_for(key[0], True)
    for key in word_keys:
        ww[key] = weight_for(key[0], False)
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
    return RE.SystemWeights(name=name, char_weights=cw, word_weights=ww, diag=diag)


def build_systems(
    world: RE.World,
    sid: str,
    priors: RE.Priors,
    names: Sequence[str] = SYSTEMS,
    *,
    corpus_weights: dict[str, float] | None = None,
) -> dict[str, RE.SystemWeights]:
    out: dict[str, RE.SystemWeights] = {}
    for name in names:
        if name in BASELINES:
            sw = build_baseline_v2(world, sid, priors, name)
        elif name == "HEBV_full":
            sw = compute_v2(
                world,
                sid,
                priors,
                params=ParamsV2(),
                corpus_weights=corpus_weights,
                name=name,
            )
        elif name == "HEBV_v01_legacy":
            sw = compute_legacy(
                world, sid, priors, corpus_weights=corpus_weights, name=name
            )
        elif name == "Abl_no_S2_hier_shrink":
            sw = compute_v2(
                world,
                sid,
                priors,
                params=ParamsV2(),
                corpus_weights={},
                name=name,
            )
        elif name in ABLATION_PARAMS:
            sw = compute_v2(
                world,
                sid,
                priors,
                params=ABLATION_PARAMS[name],
                corpus_weights=corpus_weights,
                name=name,
            )
        else:
            raise ValueError(name)
        sw.name = name
        out[name] = sw
    return out


# ---------------------------------------------------------------------------
# Parity gate and zero-leakage gate
# ---------------------------------------------------------------------------
def run_parity_gate(world: RE.World, prod_priors: RE.Priors) -> dict[str, Any]:
    log("=" * 78)
    log("BIT-FOR-BIT PARITY GATE: WeightEngineV2 vs compute_weights (v0.2.0)")
    log("=" * 78)
    out: dict[str, Any] = {
        "passed": True,
        "engine": "WeightEngineV2",
        "production": "compute_weights.compute_dialect_weights",
        "dialects": {},
        "totals": {},
    }
    total_char_entries = 0
    total_word_entries = 0
    total_char_mismatches = 0
    total_word_mismatches = 0
    for spec in world.specs:
        cr, wr = world.records[spec.sid]
        t = time.time()
        cw_o, ww_o, diag_o = CW.compute_dialect_weights(
            dialect_slug=spec.slug,
            corpus_weights=spec.corpus_weights,
            char_records=cr,
            word_records=wr,
            priors=prod_priors.stats,
            common_chars=world.common_chars,
            global_char_consensus=world.global_char_consensus,
            global_word_consensus=world.global_word_consensus,
        )
        sw_p = compute_v2(
            world, spec.sid, prod_priors, params=ParamsV2(), name="parity"
        )
        cw_p, ww_p, diag_p = sw_p.char_weights, sw_p.word_weights, sw_p.diag
        diff_char = 0
        max_char_diff = 0
        for key in set(cw_o) | set(cw_p):
            a, b = cw_o.get(key), cw_p.get(key)
            if a != b:
                diff_char += 1
                max_char_diff = max(max_char_diff, abs((a or 0) - (b or 0)))
        diff_word = 0
        max_word_diff = 0
        for key in set(ww_o) | set(ww_p):
            a, b = ww_o.get(key), ww_p.get(key)
            if a != b:
                diff_word += 1
                max_word_diff = max(max_word_diff, abs((a or 0) - (b or 0)))
        diag_keys = (
            "char_entries",
            "word_entries",
            "total_char_mass",
            "total_word_mass",
            "final_total_mass",
        )
        diag_diff = {
            k: abs(float(diag_o[k]) - float(diag_p[k])) for k in diag_keys
        }
        same_diag = all(v == 0.0 for v in diag_diff.values())
        ok = diff_char == 0 and diff_word == 0 and same_diag
        out["passed"] = out["passed"] and ok
        total_char_entries += len(cw_o)
        total_word_entries += len(ww_o)
        total_char_mismatches += diff_char
        total_word_mismatches += diff_word
        out["dialects"][spec.sid] = {
            "slug": spec.slug,
            "char_entries": len(cw_o),
            "word_entries": len(ww_o),
            "char_mismatches": diff_char,
            "word_mismatches": diff_word,
            "max_char_abs_diff": max_char_diff,
            "max_word_abs_diff": max_word_diff,
            "diag_max_abs_diff": max(diag_diff.values()),
            "char_dicts_identical": cw_o == cw_p,
            "word_dicts_identical": ww_o == ww_p,
            "W_d": float(diag_o["final_total_mass"]),
            "seconds": round(time.time() - t, 3),
        }
        log(
            f"  {spec.sid:18s} chars={len(cw_o):6d} words={len(ww_o):6d} "
            f"char≠{diff_char} word≠{diff_word} diagΔ={max(diag_diff.values()):.1e} "
            f"{'OK' if ok else 'FAIL'}"
        )
    out["totals"] = {
        "char_entries": total_char_entries,
        "word_entries": total_word_entries,
        "char_mismatches": total_char_mismatches,
        "word_mismatches": total_word_mismatches,
        "mismatches": total_char_mismatches + total_word_mismatches,
    }
    assert out["passed"], "BIT-FOR-BIT PARITY ASSERTION FAILED"
    assert total_char_entries == 60_333, total_char_entries
    assert total_word_entries == 146_809, total_word_entries
    assert total_char_mismatches == 0 and total_word_mismatches == 0
    log(
        f"PARITY ASSERTION PASSED: {total_char_entries:,} char entries + "
        f"{total_word_entries:,} word entries, 0 mismatched integers"
    )
    return out


def run_leakage_gate(world: RE.World, main_priors: RE.Priors) -> dict[str, Any]:
    out = RE.verify_zero_leakage(world, main_priors)
    assert out["test_utterances_checked"] == 6_730, out["test_utterances_checked"]
    assert out["training_han_strings"] == 114_835, out["training_han_strings"]
    assert out["leaked_test_utterances"] == 0
    return out


if __name__ == "__main__" and "--smoke" in sys.argv:
    world = RE.World()
    world.load()
    world.load_essay()
    prod_priors = world.load_priors_from_tsv()
    parity = run_parity_gate(world, prod_priors)
    world.make_splits()
    main_priors = world.make_priors(train_split=True)
    leakage = run_leakage_gate(world, main_priors)
    print(json.dumps({"parity": parity["totals"], "leakage": leakage}, ensure_ascii=False, indent=1))
    raise SystemExit(0)


# ---------------------------------------------------------------------------
# Evaluation and per-utterance arrays
# ---------------------------------------------------------------------------
METRIC_KEYS: tuple[str, ...] = (
    "char_acc",
    "var_tol_acc",
    "mono_acc",
    "clause_em",
    "iso_top1",
    "iso_top5",
    "iso_mrr",
    "ww_exact",
    "cser",
)
BOOT_METRICS: tuple[str, ...] = (
    "char_acc",
    "var_tol_acc",
    "mono_acc",
    "iso_mrr",
    "ww_exact",
)
UTT_METRICS: tuple[str, ...] = BOOT_METRICS


def r6(x: float) -> float:
    return round(float(x), 6)


def evaluate_system(
    weights: RE.SystemWeights,
    items: Sequence[tuple[int, RE.ClauseGold]],
    *,
    n_utt: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate one system and build exact utterance-level numerator arrays."""
    dec = RE.ViterbiDecoder(weights)
    m = RE.evaluate(weights, dec, items)
    evals: list[RE.ClauseEval] = m["clause_evals"]

    char_correct = sum(e.char_correct for e in evals)
    var_correct = sum(e.char_correct_variant for e in evals)
    mono_correct = sum(e.char_correct for e in evals if e.gold.is_monophonic)
    clause_correct = sum(e.clause_em for e in evals)
    ww_intact = sum(e.ww_intact for e in evals)
    iso_top1_hits = sum(
        1 for e in evals for r in e.iso_ranks if r == 0
    )
    iso_top5_hits = sum(
        1 for e in evals for r in e.iso_ranks if r is not None and r < 5
    )
    iso_mrr_sum = sum(
        1.0 / (r + 1) for e in evals for r in e.iso_ranks if r is not None
    )
    cser_split = int(round(m["split_error_rate"] * m["cser_total"]))
    n_chars = int(m["n_chars"])
    n_clauses = int(m["n_clauses"])
    n_mono = int(m["n_mono_chars"])
    iso_n = int(m["iso_n"])
    ww_total = int(m["ww_total"])
    cser_total = int(m["cser_total"])

    metrics: dict[str, Any] = {
        "n_clauses": n_clauses,
        "n_chars": n_chars,
        "n_mono_chars": n_mono,
        "iso_n": iso_n,
        "ww_total": ww_total,
        "cser_total": cser_total,
        "char_correct": char_correct,
        "var_correct": var_correct,
        "mono_correct": mono_correct,
        "clause_correct": clause_correct,
        "iso_top1_hits": iso_top1_hits,
        "iso_top5_hits": iso_top5_hits,
        "iso_mrr_sum": r6(iso_mrr_sum),
        "ww_intact": ww_intact,
        "cser_split": cser_split,
        "char_acc": r6(char_correct / max(1, n_chars)),
        "var_tol_acc": r6(var_correct / max(1, n_chars)),
        "mono_acc": r6(mono_correct / max(1, n_mono)),
        "clause_em": r6(clause_correct / max(1, n_clauses)),
        "iso_top1": r6(iso_top1_hits / max(1, iso_n)),
        "iso_top5": r6(iso_top5_hits / max(1, iso_n)),
        "iso_mrr": r6(iso_mrr_sum / max(1, iso_n)),
        "ww_exact": r6(ww_intact / max(1, ww_total)),
        "cser": r6(cser_split / max(1, cser_total)),
        "decode_coverage": r6(m["decode_coverage"]),
        "word_mass_share": r6(weights.diag.get("word_mass_share", 0.0)),
        "W_d": r6(weights.diag.get("final_total_mass", 1.0)),
    }

    num = np.zeros((len(UTT_METRICS), n_utt), dtype=np.float64)
    den = np.zeros((len(UTT_METRICS), n_utt), dtype=np.float64)
    for e in evals:
        i = e.utt_idx
        num[0, i] += e.char_correct
        num[1, i] += e.char_correct_variant
        if e.gold.is_monophonic:
            num[2, i] += e.char_correct
        num[3, i] += sum(
            1.0 / (r + 1) for r in e.iso_ranks if r is not None
        )
        num[4, i] += e.ww_intact
        den[0, i] += e.n_chars
        den[1, i] += e.n_chars
        if e.gold.is_monophonic:
            den[2, i] += e.n_chars
        den[3, i] += len(e.iso_ranks)
        den[4, i] += e.ww_total
    arrays = {"num": num, "den": den}
    return metrics, arrays


def aggregate_macro(
    per_dialect: dict[str, dict[str, dict[str, Any]]],
    names: Sequence[str],
) -> dict[str, dict[str, float]]:
    sids = list(per_dialect)
    macro: dict[str, dict[str, float]] = {}
    for name in names:
        macro[name] = {
            key: r6(
                sum(per_dialect[sid][name][key] for sid in sids) / len(sids)
            )
            for key in METRIC_KEYS
        }
    return macro


def aggregate_pooled(
    per_dialect: dict[str, dict[str, dict[str, Any]]],
    names: Sequence[str],
) -> dict[str, dict[str, float]]:
    sids = list(per_dialect)
    pooled: dict[str, dict[str, float]] = {}
    for name in names:
        char_num = sum(per_dialect[sid][name]["char_correct"] for sid in sids)
        char_den = sum(per_dialect[sid][name]["n_chars"] for sid in sids)
        var_num = sum(per_dialect[sid][name]["var_correct"] for sid in sids)
        mono_num = sum(per_dialect[sid][name]["mono_correct"] for sid in sids)
        mono_den = sum(per_dialect[sid][name]["n_mono_chars"] for sid in sids)
        clause_num = sum(per_dialect[sid][name]["clause_correct"] for sid in sids)
        clause_den = sum(per_dialect[sid][name]["n_clauses"] for sid in sids)
        t1 = sum(per_dialect[sid][name]["iso_top1_hits"] for sid in sids)
        t5 = sum(per_dialect[sid][name]["iso_top5_hits"] for sid in sids)
        mrr = sum(per_dialect[sid][name]["iso_mrr_sum"] for sid in sids)
        iso_den = sum(per_dialect[sid][name]["iso_n"] for sid in sids)
        ww = sum(per_dialect[sid][name]["ww_intact"] for sid in sids)
        ww_den = sum(per_dialect[sid][name]["ww_total"] for sid in sids)
        cs = sum(per_dialect[sid][name]["cser_split"] for sid in sids)
        cs_den = sum(per_dialect[sid][name]["cser_total"] for sid in sids)
        pooled[name] = {
            "char_acc": r6(char_num / max(1, char_den)),
            "var_tol_acc": r6(var_num / max(1, char_den)),
            "mono_acc": r6(mono_num / max(1, mono_den)),
            "clause_em": r6(clause_num / max(1, clause_den)),
            "iso_top1": r6(t1 / max(1, iso_den)),
            "iso_top5": r6(t5 / max(1, iso_den)),
            "iso_mrr": r6(mrr / max(1, iso_den)),
            "ww_exact": r6(ww / max(1, ww_den)),
            "cser": r6(cs / max(1, cs_den)),
        }
    return pooled


def _summarize_delta(
    delta: np.ndarray, observed: float
) -> dict[str, Any]:
    lo, hi = np.percentile(delta, [2.5, 97.5])
    n_le = int(np.sum(delta <= 0.0))
    n_ge = int(np.sum(delta >= 0.0))
    m = delta.size
    p = 2.0 * min((n_le + 1.0) / (m + 1.0), (n_ge + 1.0) / (m + 1.0))
    return {
        "delta": r6(observed),
        "delta_ci_low": r6(float(lo)),
        "delta_ci_high": r6(float(hi)),
        "p_value": r6(min(1.0, p)),
        "wins": int(np.sum(delta > 0.0)),
        "losses": int(np.sum(delta < 0.0)),
    }


def run_paired_bootstrap(
    per_utt: dict[str, dict[str, dict[str, np.ndarray]]],
    per_dialect_metrics: dict[str, dict[str, dict[str, Any]]],
    *,
    B: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired utterance-level bootstrap, HEBV_full minus every other system.

    A single set of multinomial resampling counts per dialect is shared across
    metrics (common random numbers); the p-value formula is exactly the one in
    `run_experiments.paired_bootstrap`:
        p = 2 * min((n_le + 1) / (B + 1), (n_ge + 1) / (B + 1)), capped at 1.
    With B = 10,000 the floor is 2 / 10,001 = 0.00019998.
    """
    sids = list(per_utt)
    systems = [s for s in SYSTEMS if s != "HEBV_full"]
    full_idx = SYSTEMS.index("HEBV_full")
    other_idx = [i for i, s in enumerate(SYSTEMS) if s != "HEBV_full"]
    m_metrics = len(BOOT_METRICS)
    n_sys = len(SYSTEMS)

    observed: dict[str, dict[str, dict[str, float]]] = {}
    for sid in sids:
        observed[sid] = {
            name: {
                mk: per_dialect_metrics[sid][name][mk] for mk in BOOT_METRICS
            }
            for name in SYSTEMS
        }

    # results[metric][scope][system]
    results: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        mk: {sid: {} for sid in sids} for mk in BOOT_METRICS
    }
    for mk in BOOT_METRICS:
        results[mk]["macro"] = {}

    macro_delta = {
        mk: {name: np.zeros(B, dtype=np.float64) for name in systems}
        for mk in BOOT_METRICS
    }
    macro_obs = {
        mk: {
            name: float(
                np.mean(
                    [
                        observed[sid]["HEBV_full"][mk]
                        - observed[sid][name][mk]
                        for sid in sids
                    ]
                )
            )
            for name in systems
        }
        for mk in BOOT_METRICS
    }

    for sid in sids:
        data = per_utt[sid]
        n = data["n"]
        # Multinomial utterance weights: one row = one bootstrap replicate.
        rng = np.random.default_rng(seed)
        counts = np.zeros((B, n), dtype=np.float32)
        for row in range(B):
            idx = rng.integers(0, n, size=n)
            counts[row] = np.bincount(idx, minlength=n).astype(np.float32)

        for mi, mk in enumerate(BOOT_METRICS):
            t = data["den"][mi]
            num_all = data["num"]  # (S, M, n)
            D = num_all[full_idx, mi, :][None, :] - num_all[other_idx, mi, :]  # (S-1, n)
            den_b = counts @ t
            num_b = counts @ D.T
            with np.errstate(divide="ignore", invalid="ignore"):
                delta = np.where(
                    den_b[:, None] > 0,
                    num_b / np.where(den_b[:, None] > 0, den_b[:, None], 1.0),
                    0.0,
                )
            # observed delta
            den_obs = float(t.sum())
            for si, name in enumerate(systems):
                obs_delta = float(
                    (
                        num_all[full_idx, mi, :].sum()
                        - num_all[other_idx[si], mi, :].sum()
                    )
                    / den_obs
                ) if den_obs > 0 else 0.0
                summ = _summarize_delta(delta[:, si], obs_delta)
                summ["ours_score"] = r6(
                    observed[sid]["HEBV_full"][mk]
                )
                summ["comparison_score"] = r6(observed[sid][name][mk])
                summ["n_utterances"] = n
                results[mk][sid][name] = summ
                macro_delta[mk][name] += delta[:, si] / len(sids)
        log(f"  bootstrap {sid:18s} n_utt={n:5d} counts={counts.shape}")

    for mk in BOOT_METRICS:
        for name in systems:
            summ = _summarize_delta(macro_delta[mk][name], macro_obs[mk][name])
            summ["ours_score"] = r6(
                float(np.mean([observed[sid]["HEBV_full"][mk] for sid in sids]))
            )
            summ["comparison_score"] = r6(
                float(np.mean([observed[sid][name][mk] for sid in sids]))
            )
            summ["n_utterances"] = int(
                round(np.mean([per_utt[sid]["n"] for sid in sids]))
            )
            results[mk]["macro"][name] = summ

    return {
        "B": B,
        "seed": seed,
        "p_floor": 2.0 / (B + 1.0),
        "metrics": results,
        "observed": observed,
    }


def holm_adjust(pvals: dict[str, float]) -> dict[str, Any]:
    m = len(pvals)
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (key, p) in enumerate(ordered):
        val = min(1.0, (m - rank) * p)
        running = max(running, val)
        adjusted[key] = r6(running)
    return {
        "family_size": m,
        "raw": {k: r6(v) for k, v in pvals.items()},
        "adjusted": adjusted,
        "ordered": [k for k, _ in ordered],
    }


def run_holm(
    bootstrap: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    sids = [PAIR_SID[s] for s in PAIR_SOURCES]
    for metric in ("char_acc", "mono_acc"):
        for baseline in ("B5_local_only_mle", "B5_local_norm"):
            pvals = {
                sid: bootstrap["metrics"][metric][sid][baseline]["p_value"]
                for sid in sids
            }
            key = f"{metric}__vs__{baseline}"
            out[key] = holm_adjust(pvals)
    return out


# ---------------------------------------------------------------------------
# Main 80/20 experiment
# ---------------------------------------------------------------------------
def run_main_experiment(
    world: RE.World, priors: RE.Priors
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, np.ndarray]]]]:
    log("=" * 78)
    log("MAIN 80/20 EXPERIMENT: 5 running-text dialects x 16 systems")
    log("=" * 78)
    results: dict[str, Any] = {"dialects": {}, "macro": {}, "pooled": {},
                               "relaxed_macro": {}, "relaxed_counts": {}}
    per_utt: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    per_dialect_for_boot: dict[str, dict[str, dict[str, Any]]] = {}

    for src in PAIR_SOURCES:
        sid = PAIR_SID[src]
        items, utt_map = RE.build_eval_items(world, sid)
        items_relaxed, utt_map_relaxed = RE.build_eval_items(
            world, sid, require_iv=False
        )
        n_utt = len(utt_map)
        log(
            f"{sid:18s} IV utts={n_utt:4d} clauses={len(items):5d} "
            f"chars={sum(len(g.chars) for _, g in items):6d} | "
            f"relaxed clauses={len(items_relaxed):5d} "
            f"chars={sum(len(g.chars) for _, g in items_relaxed):6d}"
        )
        systems = build_systems(world, sid, priors)
        entry: dict[str, Any] = {
            "source": src,
            "slug": world.spec_by_sid[sid].slug,
            "iv_utterances": n_utt,
            "clauses": len(items),
            "chars": sum(len(g.chars) for _, g in items),
            "relaxed_utterances": len(utt_map_relaxed),
            "relaxed_clauses": len(items_relaxed),
            "relaxed_chars": sum(len(g.chars) for _, g in items_relaxed),
            "systems": {},
            "relaxed_systems": {},
        }
        per_dialect_for_boot[sid] = {}
        num_by_system: list[np.ndarray] = []
        den_ref: np.ndarray | None = None
        for name in SYSTEMS:
            sw = systems[name]
            metrics, arrays = evaluate_system(sw, items, n_utt=n_utt)
            entry["systems"][name] = metrics
            per_dialect_for_boot[sid][name] = metrics
            num_by_system.append(arrays["num"])
            if den_ref is None:
                den_ref = arrays["den"]
            else:
                assert np.array_equal(den_ref, arrays["den"]), (sid, name)
            relaxed_metrics, _ = evaluate_system(sw, items_relaxed, n_utt=len(utt_map_relaxed))
            entry["relaxed_systems"][name] = relaxed_metrics
            log(
                f"   {name:26s} acc={metrics['char_acc']:.4f} "
                f"var={metrics['var_tol_acc']:.4f} mono={metrics['mono_acc']:.4f} "
                f"em={metrics['clause_em']:.4f} mrr={metrics['iso_mrr']:.4f} "
                f"ww={metrics['ww_exact']:.4f} cser={metrics['cser']:.4f}"
            )
        results["dialects"][sid] = entry
        per_utt[sid] = {
            "num": np.stack(num_by_system, axis=0),
            "den": den_ref,
            "n": n_utt,
        }

    names = list(SYSTEMS)
    results["macro"] = aggregate_macro(
        {sid: results["dialects"][sid]["systems"] for sid in results["dialects"]},
        names,
    )
    results["pooled"] = aggregate_pooled(
        {sid: results["dialects"][sid]["systems"] for sid in results["dialects"]},
        names,
    )
    results["relaxed_macro"] = aggregate_macro(
        {
            sid: results["dialects"][sid]["relaxed_systems"]
            for sid in results["dialects"]
        },
        names,
    )
    for sid in results["dialects"]:
        d = results["dialects"][sid]
        results["relaxed_counts"][sid] = {
            "utterances": d["relaxed_utterances"],
            "clauses": d["relaxed_clauses"],
            "chars": d["relaxed_chars"],
        }

    log("paired utterance bootstrap (B=10,000, seed=123)")
    bootstrap = run_paired_bootstrap(per_utt, per_dialect_for_boot)
    results["bootstrap"] = bootstrap
    results["holm"] = run_holm(bootstrap)
    return results, per_utt


# ===========================================================================
# Shared helpers for Items 4-11
# ===========================================================================
ASSERTIONS: list[dict[str, Any]] = []


def require(cond: Any, name: str, detail: str = "") -> None:
    """Record and enforce one named assertion in the final ledger."""
    ok = bool(cond)
    ASSERTIONS.append({"name": name, "passed": ok, "detail": detail})
    if not ok:
        raise AssertionError(f"{name}: {detail}")


def _items(
    world: RE.World, sid: str, *, require_iv: bool = True
) -> tuple[list[tuple[int, RE.ClauseGold]], dict[int, str]]:
    return RE.build_eval_items(world, sid, require_iv=require_iv)


def _quick(
    sw: RE.SystemWeights,
    items: Sequence[tuple[int, RE.ClauseGold]],
    n_utt: int,
) -> dict[str, Any]:
    metrics, _arrays = evaluate_system(sw, items, n_utt=max(1, n_utt))
    return metrics


def _system(
    world: RE.World,
    sid: str,
    priors: RE.Priors,
    name: str,
    *,
    corpus_weights: dict[str, float] | None = None,
) -> RE.SystemWeights:
    return build_systems(
        world, sid, priors, [name], corpus_weights=corpus_weights
    )[name]


def _subset(metrics: dict[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {k: metrics[k] for k in keys if k in metrics}


# ===========================================================================
# Item 4: LOSO zero-shot transfer (5 varieties + Huiyang partial LOSO)
# ===========================================================================
LOSO_METRICS = ("char_acc", "mono_acc", "ww_exact", "clause_em", "var_tol_acc")


def run_loso(world: RE.World, main_out: dict[str, Any]) -> dict[str, Any]:
    log("=" * 78)
    log("ITEM 4: LOSO ZERO-SHOT CROSS-DIALECT TRANSFER")
    log("=" * 78)
    out: dict[str, Any] = {"dialects": {}, "partial_huiyang": {}}
    for src in PAIR_SOURCES:
        sid = PAIR_SID[src]
        spec = world.spec_by_sid[sid]
        items, utt_map = _items(world, sid)
        zeroed = set(spec.corpus_weights)
        pri = world.make_priors(train_split=True, exclude_sources=zeroed)
        require(
            not (zeroed & set(pri.sources)),
            f"loso_zeroed_{sid}",
            f"zeroed={sorted(zeroed)} active={list(pri.sources)}",
        )
        systems: dict[str, RE.SystemWeights] = {
            "B2_mandarin_essay": build_baseline_v2(
                world, sid, pri, "B2_mandarin_essay"
            ),
            "B3_raw_pooled_LOSO": build_baseline_v2(
                world, sid, pri, "B3_raw_pooled_mle"
            ),
            "HEBV_v01_LOSO": compute_legacy(
                world, sid, pri, corpus_weights={}, name="HEBV_v01_LOSO"
            ),
            "HEBV_LOSO": compute_v2(
                world,
                sid,
                pri,
                params=ParamsV2(),
                corpus_weights={},
                name="HEBV_LOSO",
            ),
        }
        systems["B3_raw_pooled_LOSO"].name = "B3_raw_pooled_LOSO"
        entry: dict[str, Any] = {
            "source": src,
            "slug": spec.slug,
            "zeroed_sources": sorted(zeroed),
            "active_sources": list(pri.sources),
            "N_total_train": pri.total_chars,
            "iv_utterances": len(utt_map),
            "clauses": len(items),
            "chars": sum(len(g.chars) for _, g in items),
            "systems": {},
        }
        for name, sw in systems.items():
            metrics = _quick(sw, items, len(utt_map))
            entry["systems"][name] = metrics
            log(
                f"  {sid:18s} {name:22s} char={metrics['char_acc']:.4f} "
                f"mono={metrics['mono_acc']:.4f} ww={metrics['ww_exact']:.4f}"
            )
        entry["systems"]["HEBV_full_in_dialect"] = dict(
            main_out["dialects"][sid]["systems"]["HEBV_full"]
        )
        out["dialects"][sid] = entry

    # Huiyang partial LOSO: only the `huiyang` book column is zeroed.
    sid = "hakka_huiyang"
    items, utt_map = _items(world, sid)
    pri = world.make_priors(train_split=True, exclude_sources=["huiyang"])
    require(
        "huiyang" not in pri.sources,
        "loso_partial_huiyang_excludes_book",
        f"active={list(pri.sources)}",
    )
    partial_cw = {"hkilang": 0.55, "hakkadict": 0.15}
    systems = {
        "B2_mandarin_essay": build_baseline_v2(
            world, sid, pri, "B2_mandarin_essay"
        ),
        "B3_raw_pooled_LOSO": build_baseline_v2(
            world, sid, pri, "B3_raw_pooled_mle"
        ),
        "HEBV_v01_LOSO_partial": compute_legacy(
            world,
            sid,
            pri,
            corpus_weights=partial_cw,
            name="HEBV_v01_LOSO_partial",
        ),
        "HEBV_LOSO_partial": compute_v2(
            world,
            sid,
            pri,
            params=ParamsV2(),
            corpus_weights=partial_cw,
            name="HEBV_LOSO_partial",
        ),
    }
    systems["B3_raw_pooled_LOSO"].name = "B3_raw_pooled_LOSO"
    entry = {
        "source": "huiyang",
        "slug": "huiyang",
        "zeroed_sources": ["huiyang"],
        "active_sources": list(pri.sources),
        "corpus_weights": dict(partial_cw),
        "N_total_train": pri.total_chars,
        "iv_utterances": len(utt_map),
        "clauses": len(items),
        "chars": sum(len(g.chars) for _, g in items),
        "systems": {},
    }
    for name, sw in systems.items():
        metrics = _quick(sw, items, len(utt_map))
        entry["systems"][name] = metrics
        log(
            f"  {sid:18s} {name:22s} char={metrics['char_acc']:.4f} "
            f"mono={metrics['mono_acc']:.4f} ww={metrics['ww_exact']:.4f} (partial)"
        )
    entry["systems"]["HEBV_full_in_dialect"] = dict(
        main_out["dialects"][sid]["systems"]["HEBV_full"]
    )
    out["partial_huiyang"] = entry
    return out


# ===========================================================================
# Item 5: out-of-corpus Tongyong (N_tongyong = 0)
# ===========================================================================
TONGYONG_SYSTEMS: tuple[str, ...] = (
    "B1_uniform",
    "B2_mandarin_essay",
    "B3_raw_pooled_mle",
    "B4_macro_avg_ppm",
    "B5_local_only_mle",
    "B5_local_norm",
    "B5_local_rate_norm",
    "HEBV_v01_legacy",
    "HEBV_full",
    "Abl_no_S4_joint_read",
)


def run_out_of_corpus(world: RE.World) -> dict[str, Any]:
    log("=" * 78)
    log("ITEM 5: OUT-OF-CORPUS TONGYONG (N_tongyong = 0)")
    log("=" * 78)
    pri = world.make_priors(train_split=True, exclude_sources=["tongyong"])
    require(
        "tongyong" not in pri.sources and pri.sizes.get("tongyong", 0) == 0,
        "tongyong_excluded_from_all_training_priors",
        f"sources={list(pri.sources)} N_total={pri.total_chars}",
    )
    out: dict[str, Any] = {"N_tongyong": 0, "dialects": {}}
    for sid in ("hakka_huiyang", "hakka_meixian"):
        ref = world.reference(sid)
        items: list[tuple[int, RE.ClauseGold]] = []
        utt_map: dict[int, str] = {}
        for u in world.display["tongyong"]:
            golds = ref.clauses_for(u)
            if sum(len(g.chars) for g in golds) < 4:
                continue
            idx = len(utt_map)
            utt_map[idx] = u
            for g in golds:
                items.append((idx, g))
        systems = build_systems(world, sid, pri, TONGYONG_SYSTEMS)
        entry: dict[str, Any] = {
            "iv_utterances": len(utt_map),
            "clauses": len(items),
            "chars": sum(len(g.chars) for _, g in items),
            "systems": {},
        }
        log(
            f"  tongyong -> {sid}: IV utts={len(utt_map)} clauses={len(items)} "
            f"chars={entry['chars']}"
        )
        for name in TONGYONG_SYSTEMS:
            metrics = _quick(systems[name], items, len(utt_map))
            entry["systems"][name] = metrics
            log(
                f"    {name:26s} char={metrics['char_acc']:.4f} "
                f"mono={metrics['mono_acc']:.4f} ww={metrics['ww_exact']:.4f}"
            )
        out["dialects"][sid] = entry
    require(
        out["dialects"]["hakka_huiyang"]["iv_utterances"] == 76
        and out["dialects"]["hakka_huiyang"]["clauses"] == 98
        and out["dialects"]["hakka_huiyang"]["chars"] == 536,
        "tongyong_huiyang_counts",
        str({k: out["dialects"]["hakka_huiyang"][k] for k in ("iv_utterances", "clauses", "chars")}),
    )
    require(
        out["dialects"]["hakka_meixian"]["iv_utterances"] == 40
        and out["dialects"]["hakka_meixian"]["clauses"] == 51
        and out["dialects"]["hakka_meixian"]["chars"] == 246,
        "tongyong_meixian_counts",
        str({k: out["dialects"]["hakka_meixian"][k] for k in ("iv_utterances", "clauses", "chars")}),
    )
    return out


# ===========================================================================
# Item 6: deduplicated 15 gold-G2P Huiyang diagnostic probes
# ===========================================================================
G2P_SYSTEMS: tuple[str, ...] = (
    "B1_uniform",
    "B2_mandarin_essay",
    "B3_raw_pooled_mle",
    "B4_macro_avg_ppm",
    "B5_local_only_mle",
    "B5_local_norm",
    "B5_local_rate_norm",
    "HEBV_v01_legacy",
    "HEBV_full",
    "Abl_no_S3_morph_pool",
    "Abl_no_S4_joint_read",
)


def _g2p_cases(world: RE.World, sid: str) -> list[dict[str, Any]]:
    """Load, clause-align, and deduplicate the to-hakka gold vectors by gold string."""
    ref = world.reference(sid)
    raw = json.loads(RE.G2P_PATH.read_text(encoding="utf-8"))["cases"]
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    duplicates: list[dict[str, str]] = []
    for case in raw:
        chars: list[str] = []
        syls: list[str] = []
        clauses: list[RE.ClauseGold] = []
        for ch, syl in case["hakka_list"]:
            if syl is None:
                if chars:
                    clause = RE._g2p_clause(ref, chars, syls)
                    if clause is not None:
                        clauses.append(clause)
                    chars, syls = [], []
                continue
            chars.append(RE.EX.fix_hakka_copula(RE.EX.CC.convert(ch)))
            syls.append(syl)
        if chars:
            clause = RE._g2p_clause(ref, chars, syls)
            if clause is not None:
                clauses.append(clause)
        if not clauses:
            continue
        gold = "".join(g.text for g in clauses)
        if gold in seen:
            duplicates.append({"input": case["input"], "gold": gold})
            continue
        seen.add(gold)
        out.append({"input": case["input"], "gold": gold, "clauses": clauses})
    return out, duplicates


def _verify_no_huiyang_overrides(
    world: RE.World, priors: RE.Priors, reference_sw: RE.SystemWeights
) -> dict[str, Any]:
    """Prove HEBV_full never consults the v0.1.0 hardcoded Huiyang overrides."""
    had = hasattr(CW, "HUIYANG_STANDALONE_OVERRIDES")
    saved = getattr(CW, "HUIYANG_STANDALONE_OVERRIDES", None)
    if had:
        delattr(CW, "HUIYANG_STANDALONE_OVERRIDES")
    try:
        sw = compute_v2(
            world, "hakka_huiyang", priors, params=ParamsV2(), name="no_override_check"
        )
    finally:
        if had:
            setattr(CW, "HUIYANG_STANDALONE_OVERRIDES", saved)
    identical = (
        sw.char_weights == reference_sw.char_weights
        and sw.word_weights == reference_sw.word_weights
    )
    require(
        identical,
        "hebv_full_zero_hardcoded_huiyang_overrides",
        "weights identical with CW.HUIYANG_STANDALONE_OVERRIDES deleted",
    )
    return {
        "hardcoded_overrides_in_HEBV_full": 0,
        "attribute_deleted_during_probe": had,
        "weights_identical_without_attribute": identical,
    }


def run_g2p_probes(world: RE.World, priors: RE.Priors) -> dict[str, Any]:
    log("=" * 78)
    log("ITEM 6: DEDUPLICATED 15 GOLD-G2P HUIYANG PROBES")
    log("=" * 78)
    sid = "hakka_huiyang"
    cases, duplicates = _g2p_cases(world, sid)
    require(
        len(cases) == 15,
        "g2p_dedup_cases_15",
        f"cases={len(cases)} duplicates={duplicates}",
    )
    n_clauses = sum(len(c["clauses"]) for c in cases)
    n_chars = sum(len(g.chars) for c in cases for g in c["clauses"])
    require(n_clauses == 16, "g2p_clauses_16", f"clauses={n_clauses}")
    require(n_chars == 48, "g2p_chars_48", f"chars={n_chars}")

    items: list[tuple[int, RE.ClauseGold]] = []
    for ci, case in enumerate(cases):
        for g in case["clauses"]:
            items.append((ci, g))
    systems = build_systems(world, sid, priors, G2P_SYSTEMS)
    override_check = _verify_no_huiyang_overrides(
        world, priors, systems["HEBV_full"]
    )

    table: dict[str, Any] = {}
    for name in G2P_SYSTEMS:
        sw = systems[name]
        metrics = RE.evaluate(sw, RE.ViterbiDecoder(sw), items)
        evals: list[RE.ClauseEval] = metrics["clause_evals"]
        by_case: dict[int, list[RE.ClauseEval]] = defaultdict(list)
        for e in evals:
            by_case[e.utt_idx].append(e)
        case_exact = 0
        for ci, case in enumerate(cases):
            pred = "".join(
                "".join(e.pred_chars) for e in by_case.get(ci, [])
            )
            case[f"pred_{name}"] = pred
            case[f"exact_{name}"] = pred == case["gold"]
            case_exact += int(pred == case["gold"])
        table[name] = {
            "char_acc": r6(metrics["viterbi_char_acc"]),
            "var_tol_acc": r6(metrics["viterbi_char_acc_variant_tolerant"]),
            "mono_acc": r6(metrics["viterbi_char_acc_mono"]),
            "clause_em": r6(metrics["viterbi_clause_em"]),
            "iso_top1": r6(metrics["iso_char_top1"]),
            "iso_mrr": r6(metrics["iso_char_mrr"]),
            "ww_exact": r6(metrics["ww_exact_rate"]),
            "case_exact": case_exact,
            "n_cases": len(cases),
            "n_clauses": n_clauses,
            "n_chars": n_chars,
        }
        log(
            f"  g2p {name:26s} char={table[name]['char_acc']:.4f} "
            f"em={table[name]['clause_em']:.4f} "
            f"cases={case_exact}/{len(cases)}"
        )

    per_case = [
        {
            "input": c["input"],
            "gold": c["gold"],
            "clauses": [g.text for g in c["clauses"]],
            "chars": sum(len(g.chars) for g in c["clauses"]),
            "pred_HEBV_full": c["pred_HEBV_full"],
            "exact_HEBV_full": bool(c["exact_HEBV_full"]),
            "per_system_exact": {
                name: bool(c[f"exact_{name}"]) for name in G2P_SYSTEMS
            },
        }
        for c in cases
    ]
    require(
        table["HEBV_full"]["char_acc"] >= 0.0,
        "g2p_full_metrics_computed",
        f"char_acc={table['HEBV_full']['char_acc']}",
    )
    return {
        "n_cases": len(cases),
        "n_clauses": n_clauses,
        "n_chars": n_chars,
        "duplicates_removed": duplicates,
        "systems": table,
        "cases": per_case,
        "override_check": override_check,
    }


# ===========================================================================
# Item 7: 10-dialect x 8-pool functional audit + reading-guard controls
# ===========================================================================
FUNCTIONAL_POSITIVE_SYSTEMS: tuple[str, ...] = (
    "HEBV_full",
    "Abl_no_S3_morph_pool",
    "HEBV_v01_legacy",
    "B5_local_only_mle",
    "B5_local_norm",
    "B5_local_rate_norm",
    "B2_mandarin_essay",
)
FUNCTIONAL_NEGATIVE_SYSTEMS: tuple[str, ...] = (
    "HEBV_full",
    "Abl_no_S2_homograph_iso",
    "Unguarded_pool",
    "HEBV_v01_legacy",
    "B5_local_only_mle",
    "B5_local_norm",
    "B2_mandarin_essay",
)
FUNCTIONAL_SYSTEMS: tuple[str, ...] = tuple(
    dict.fromkeys(FUNCTIONAL_POSITIVE_SYSTEMS + FUNCTIONAL_NEGATIVE_SYSTEMS)
)

#: The 8 pre-registered reading-guard negative controls (dialect, char, reading).
NEGATIVE_CONTROLS: tuple[tuple[str, str, str], ...] = (
    ("hakka_huiyang", "渠", "ki"),
    ("hakka_hk", "渠", "ki"),
    ("hakka_baoan", "渠", "ki"),
    ("hakka_hk", "倕", "sui"),
    ("hakka_baoan", "倕", "sui"),
    ("hakka_huiyang", "食", "ci"),
    ("hakka_hk", "食", "ci"),
    ("hakka_huiyang", "攸", "iu"),
)


def _bucket_stats(dec: RE.ViterbiDecoder, ch: str, reading: str) -> dict[str, Any]:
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


def _functional_targets(
    world: RE.World,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    targets: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    for spec in world.specs:
        cr, _ = world.records[spec.sid]
        by_char: dict[str, list[RE.CharRecord]] = defaultdict(list)
        for r in cr:
            by_char[r.char].append(r)
        for pool in CW.FUNCTIONAL_POOLS:
            pref = pool.dialect_prefer.get(spec.slug, ())
            ordered = list(pref) + [m for m in pool.members if m not in pref]
            found: tuple[str, RE.CharRecord] | None = None
            for member in ordered:
                recs = sorted(
                    by_char.get(member, ()), key=lambda r: (r.order_idx, r.code)
                )
                for rec in recs:
                    if pool.reading_re.match(rec.code):
                        found = (member, rec)
                        break
                if found:
                    break
            if found is None:
                missing.append({"dialect": spec.sid, "pool": pool.name})
                continue
            member, rec = found
            recs = by_char.get(member, [])
            targets.append(
                {
                    "dialect": spec.sid,
                    "slug": spec.slug,
                    "pool": pool.name,
                    "target": member,
                    "reading": rec.code,
                    "reading_toneless": tless(rec.code),
                    "reading_order": rec.order_idx,
                    "target_is_first": member == pool.members[0],
                    "target_is_preferred": member == (
                        pref[0] if pref else pool.members[0]
                    ),
                    "n_readings": len({r.code for r in recs}),
                    "n_toneless_readings": len({tless(r.code) for r in recs}),
                    "fixed_surface": len({r.code for r in recs}) == 1,
                    "pool_members": list(pool.members),
                }
            )
    return targets, missing


def run_functional_audit(world: RE.World, prod_priors: RE.Priors) -> dict[str, Any]:
    log("=" * 78)
    log("ITEM 7: 10-DIALECT x 8-POOL FUNCTIONAL MORPHEME AUDIT")
    log("=" * 78)
    targets, missing = _functional_targets(world)
    require(len(targets) == 75, "functional_targets_75", f"n={len(targets)}")
    require(len(missing) == 5, "functional_missing_5", str(missing))
    fixed = [t for t in targets if t["fixed_surface"]]
    require(len(fixed) == 43, "functional_fixed_surface_43", f"n={len(fixed)}")

    # Build the union of positive-audit and negative-control systems once.
    all_sw: dict[str, dict[str, RE.SystemWeights]] = {
        name: {} for name in FUNCTIONAL_SYSTEMS
    }
    for spec in world.specs:
        sid = spec.sid
        core_names = [n for n in FUNCTIONAL_SYSTEMS if n != "Unguarded_pool"]
        built = build_systems(world, sid, prod_priors, core_names)
        for name in core_names:
            all_sw[name][sid] = built[name]
        all_sw["Unguarded_pool"][sid] = compute_v2(
            world,
            sid,
            prod_priors,
            params=ParamsV2(unguarded_pools=True, isolate_homograph=False),
            name="Unguarded_pool",
        )
    decs: dict[str, dict[str, RE.ViterbiDecoder]] = {
        name: {sid: RE.ViterbiDecoder(sw) for sid, sw in per_sid.items()}
        for name, per_sid in all_sw.items()
    }

    tally: dict[str, dict[str, int]] = {
        name: {"hits": 0, "variant_hits": 0, "applicable": 0}
        for name in FUNCTIONAL_POSITIVE_SYSTEMS
    }
    pool_tally: dict[str, dict[str, dict[str, int]]] = {
        name: {} for name in FUNCTIONAL_POSITIVE_SYSTEMS
    }
    fixed_tally: dict[str, dict[str, int]] = {
        name: {"hits": 0, "variant_hits": 0, "applicable": 0}
        for name in FUNCTIONAL_POSITIVE_SYSTEMS
    }
    cells: list[dict[str, Any]] = []
    for target in targets:
        sid = target["dialect"]
        reading = target["reading_toneless"]
        members = target["pool_members"]
        cell = dict(target)
        cell["systems"] = {}
        for name in FUNCTIONAL_POSITIVE_SYSTEMS:
            stats = _bucket_stats(decs[name][sid], target["target"], reading)
            hit = stats["top1"] == target["target"]
            variant_hit = stats["top1"] in members
            cell["systems"][name] = {
                **stats,
                "hit": hit,
                "variant_hit": variant_hit,
            }
            tally[name]["applicable"] += 1
            tally[name]["hits"] += int(hit)
            tally[name]["variant_hits"] += int(variant_hit)
            pt = pool_tally[name].setdefault(
                target["pool"], {"hits": 0, "variant_hits": 0, "applicable": 0}
            )
            pt["applicable"] += 1
            pt["hits"] += int(hit)
            pt["variant_hits"] += int(variant_hit)
            if target["fixed_surface"]:
                fixed_tally[name]["applicable"] += 1
                fixed_tally[name]["hits"] += int(hit)
                fixed_tally[name]["variant_hits"] += int(variant_hit)
        cells.append(cell)

    summary = {}
    for name in FUNCTIONAL_POSITIVE_SYSTEMS:
        t = tally[name]
        f = fixed_tally[name]
        summary[name] = {
            "hits": t["hits"],
            "variant_hits": t["variant_hits"],
            "applicable": t["applicable"],
            "exact_rate": r6(t["hits"] / max(1, t["applicable"])),
            "variant_rate": r6(t["variant_hits"] / max(1, t["applicable"])),
            "fixed_hits": f["hits"],
            "fixed_variant_hits": f["variant_hits"],
            "fixed_applicable": f["applicable"],
            "fixed_exact_rate": r6(f["hits"] / max(1, f["applicable"])),
            "fixed_variant_rate": r6(f["variant_hits"] / max(1, f["applicable"])),
            "per_pool": pool_tally[name],
        }
        log(
            f"  positive {name:26s} exact={t['hits']}/{t['applicable']} "
            f"variant={t['variant_hits']}/{t['applicable']} | fixed "
            f"{f['hits']}/{f['applicable']}"
        )

    misses: dict[str, list[dict[str, Any]]] = {
        name: [] for name in FUNCTIONAL_POSITIVE_SYSTEMS
    }
    for cell in cells:
        for name in FUNCTIONAL_POSITIVE_SYSTEMS:
            if not cell["systems"][name]["hit"]:
                misses[name].append(
                    {
                        "dialect": cell["dialect"],
                        "pool": cell["pool"],
                        "target": cell["target"],
                        "reading": cell["reading"],
                        "top1": cell["systems"][name]["top1"],
                        "rank": cell["systems"][name]["rank"],
                        "weight": cell["systems"][name]["weight"],
                        "bucket_n": cell["systems"][name]["bucket_n"],
                        "variant_hit": cell["systems"][name]["variant_hit"],
                    }
                )
    for name in FUNCTIONAL_POSITIVE_SYSTEMS:
        log(f"  misses {name:26s} {len(misses[name]):2d}")

    # ---- 8 reading-guard negative controls --------------------------------
    controls: list[dict[str, Any]] = []
    for sid, ch, reading in NEGATIVE_CONTROLS:
        readings = [
            {"code": r.code, "order_idx": r.order_idx, "note": r.note}
            for r in world.records[sid][0]
            if r.char == ch
        ]
        cell = {
            "dialect": sid,
            "char": ch,
            "reading": reading,
            "char_table_readings": readings,
            "systems": {},
        }
        for name in FUNCTIONAL_NEGATIVE_SYSTEMS:
            cell["systems"][name] = _bucket_stats(decs[name][sid], ch, reading)
        full = cell["systems"]["HEBV_full"]
        unguarded = cell["systems"]["Unguarded_pool"]
        cell["guard_effect"] = {
            "full_rank": full["rank"],
            "full_weight": full["weight"],
            "unguarded_rank": unguarded["rank"],
            "unguarded_weight": unguarded["weight"],
            "weight_ratio_unguarded_over_full": (
                r6(unguarded["weight"] / max(1, full["weight"]))
                if full["weight"] is not None and unguarded["weight"] is not None
                else None
            ),
            "homograph_iso_rank": cell["systems"]["Abl_no_S2_homograph_iso"]["rank"],
            "homograph_iso_weight": cell["systems"]["Abl_no_S2_homograph_iso"]["weight"],
            "legacy_rank": cell["systems"]["HEBV_v01_legacy"]["rank"],
            "legacy_weight": cell["systems"]["HEBV_v01_legacy"]["weight"],
        }
        controls.append(cell)
        log(
            f"  neg {ch} {reading:4s} {sid:18s} "
            f"full=#{full['rank']}/{full['bucket_n']} (w={full['weight']}) "
            f"unguarded=#{unguarded['rank']}/{unguarded['bucket_n']} "
            f"(w={unguarded['weight']})"
        )
    require(len(controls) == 8, "negative_controls_8", f"n={len(controls)}")
    for cell in controls:
        full = cell["systems"]["HEBV_full"]
        unguarded = cell["systems"]["Unguarded_pool"]
        require(
            unguarded["weight"] is not None
            and full["weight"] is not None
            and unguarded["weight"] >= full["weight"],
            f"guard_suppresses_{cell['dialect']}_{cell['char']}_{cell['reading']}",
            f"full={full['weight']} unguarded={unguarded['weight']}",
        )
    for sid in ("hakka_huiyang", "hakka_hk"):
        cell = next(
            c for c in controls if c["dialect"] == sid and c["char"] == "食" and c["reading"] == "ci"
        )
        full = cell["systems"]["HEBV_full"]
        require(
            full["rank"] is not None and full["rank"] > 1,
            f"reading_guard_suppresses_bad_si_{sid}",
            f"rank={full['rank']} weight={full['weight']}",
        )

    return {
        "n_dialects": len(world.specs),
        "n_pools": len(CW.FUNCTIONAL_POOLS),
        "n_cells_expected": len(world.specs) * len(CW.FUNCTIONAL_POOLS),
        "n_targets": len(targets),
        "n_missing": len(missing),
        "missing": missing,
        "n_fixed_surface": len(fixed),
        "fixed_surface_definition": "target char has exactly one reading in that dialect (n_readings == 1)",
        "targets": cells,
        "summary": summary,
        "misses": misses,
        "negative_controls": controls,
    }


# ===========================================================================
# Item 8: polyphone reading disambiguation
# ===========================================================================
POLY_SYSTEMS: tuple[str, ...] = (
    "Chance",
    "Uniform",
    "Order-Only",
    "HEBV_v01_legacy",
    "HEBV_full",
    "Abl_no_S4_joint_read",
)


def _order_prior_weights(
    char_records: Sequence[RE.CharRecord],
) -> dict[tuple[str, str], int]:
    """v0.1.0 order-only reading prior (beta0 primary 0.85, secondary 0.28)."""
    cw: dict[tuple[str, str], int] = {}
    for r in char_records:
        reg = CW._note_register_multiplier(r.note, is_word=False)
        if r.from_word_recovery:
            reg *= 0.92
        beta = 0.85 if r.order_idx == 0 else (0.28 / (1.0 + 0.35 * r.order_idx))
        cw[(r.char, r.code)] = max(1, int(round(beta * reg * 1000.0)))
    return cw


def run_polyphone(world: RE.World, priors: RE.Priors) -> dict[str, Any]:
    log("=" * 78)
    log("ITEM 8: POLYPHONE READING DISAMBIGUATION")
    log("=" * 78)
    out: dict[str, Any] = {
        "dialects": {},
        "macro": {},
        "macro_context": {},
        "systems": list(POLY_SYSTEMS),
    }
    totals: dict[str, dict[str, Any]] = {
        name: {
            "correct": 0.0,
            "n": 0,
            "standalone": [0.0, 0],
            "word_internal": [0.0, 0],
        }
        for name in POLY_SYSTEMS
    }
    grand_n = 0
    grand_ctx = {"standalone": 0, "word_internal": 0}

    for src in PAIR_SOURCES:
        sid = PAIR_SID[src]
        items, _utt_map = _items(world, sid)
        cr, _wr = world.records[sid]
        readings: dict[str, list[RE.CharRecord]] = defaultdict(list)
        for r in cr:
            readings[r.char].append(r)
        systems = build_systems(
            world, sid, priors, ["HEBV_full", "Abl_no_S4_joint_read"]
        )
        weights_by_system: dict[str, dict[tuple[str, str], int]] = {
            "HEBV_full": systems["HEBV_full"].char_weights,
            "Abl_no_S4_joint_read": systems["Abl_no_S4_joint_read"].char_weights,
            "HEBV_v01_legacy": compute_legacy(
                world, sid, priors, name="HEBV_v01_legacy"
            ).char_weights,
            "Order-Only": _order_prior_weights(cr),
        }

        # Freeze the exact token set (all six systems must score the same n).
        tokens: list[dict[str, Any]] = []
        infeasible = 0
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
                    # context-aligned word reading absent from the char table
                    infeasible += 1
                    continue
                tokens.append(
                    {
                        "char": ch,
                        "gold": gold,
                        "bucket": "word_internal" if p in word_positions else "standalone",
                        "recs": recs,
                    }
                )
        entry: dict[str, Any] = {
            "poly_tokens": len(tokens),
            "infeasible_gold_reading": infeasible,
            "context_counts": {
                "standalone": sum(1 for t in tokens if t["bucket"] == "standalone"),
                "word_internal": sum(1 for t in tokens if t["bucket"] == "word_internal"),
            },
            "systems": {},
        }
        rng = random.Random(BOOTSTRAP_SEED)
        for name in POLY_SYSTEMS:
            correct = 0.0
            ctx = {"standalone": [0.0, 0], "word_internal": [0.0, 0]}
            if name == "Chance":
                for t in tokens:
                    expected = 1.0 / max(1, len(t["recs"]))
                    correct += expected
                    ctx[t["bucket"]][0] += expected
                    ctx[t["bucket"]][1] += 1
            elif name == "Uniform":
                for t in tokens:
                    best = rng.choice(t["recs"])
                    hit = 1.0 if best.code == t["gold"] else 0.0
                    correct += hit
                    ctx[t["bucket"]][0] += hit
                    ctx[t["bucket"]][1] += 1
            else:
                cw = weights_by_system[name]
                for t in tokens:
                    ch = t["char"]
                    best = max(
                        t["recs"],
                        key=lambda r: (cw.get((ch, r.code), 0), -r.order_idx, r.code),
                    )
                    hit = 1.0 if best.code == t["gold"] else 0.0
                    correct += hit
                    ctx[t["bucket"]][0] += hit
                    ctx[t["bucket"]][1] += 1
            entry["systems"][name] = {
                "correct": r6(correct),
                "n": len(tokens),
                "accuracy": r6(correct / max(1, len(tokens))),
                "by_context": {
                    key: {
                        "correct": r6(v[0]),
                        "n": v[1],
                        "accuracy": r6(v[0] / max(1, v[1])),
                    }
                    for key, v in ctx.items()
                },
            }
            totals[name]["correct"] += correct
            totals[name]["n"] += len(tokens)
            for bucket in ("standalone", "word_internal"):
                totals[name][bucket][0] += ctx[bucket][0]
                totals[name][bucket][1] += ctx[bucket][1]
            log(
                f"  {sid:18s} {name:22s} acc={correct / max(1, len(tokens)):.4f} "
                f"n={len(tokens)} "
                f"(standalone {ctx['standalone'][0] / max(1, ctx['standalone'][1]):.3f}, "
                f"word {ctx['word_internal'][0] / max(1, ctx['word_internal'][1]):.3f})"
            )
        entry["chance_floor"] = entry["systems"]["Chance"]["accuracy"]
        out["dialects"][sid] = entry
        grand_n += len(tokens)
        for bucket in ("standalone", "word_internal"):
            grand_ctx[bucket] += entry["context_counts"][bucket]

    for name in POLY_SYSTEMS:
        t = totals[name]
        out["macro"][name] = {
            "correct": r6(t["correct"]),
            "n": t["n"],
            "accuracy": r6(t["correct"] / max(1, t["n"])),
        }
        out["macro_context"][name] = {
            bucket: {
                "correct": r6(t[bucket][0]),
                "n": t[bucket][1],
                "accuracy": r6(t[bucket][0] / max(1, t[bucket][1])),
            }
            for bucket in ("standalone", "word_internal")
        }
    out["grand_n"] = grand_n
    out["grand_context"] = grand_ctx
    require(grand_n > 0, "poly_tokens_nonzero", f"n={grand_n}")
    require(
        sum(grand_ctx.values()) == grand_n,
        "poly_context_partition",
        str(grand_ctx),
    )
    require(
        out["macro"]["HEBV_full"]["accuracy"] > out["macro"]["Chance"]["accuracy"],
        "poly_full_beats_chance",
        f"full={out['macro']['HEBV_full']['accuracy']} chance={out['macro']['Chance']['accuracy']}",
    )
    require(
        out["macro_context"]["HEBV_full"]["word_internal"]["accuracy"]
        > out["macro_context"]["Abl_no_S4_joint_read"]["word_internal"]["accuracy"],
        "poly_joint_read_improves_word_internal",
        f"full={out['macro_context']['HEBV_full']['word_internal']['accuracy']} "
        f"noS4={out['macro_context']['Abl_no_S4_joint_read']['word_internal']['accuracy']}",
    )
    return out


# ===========================================================================
# Item 9: 6-pass Viterbi fixed point + production lexicon summary
# ===========================================================================
def run_fixed_point(world: RE.World, prod_priors: RE.Priors) -> dict[str, Any]:
    log("=" * 78)
    log("ITEM 9: 6-PASS VITERBI FIXED-POINT + PRODUCTION SUMMARY")
    log("=" * 78)
    kappa = ParamsV2().kappa
    out: dict[str, Any] = {
        "kappa_d": kappa,
        "dialects": {},
        "summary": {},
        "lambda_eff_formula": "sum_s nw_s * N_s / (N_s + kappa_d)",
    }
    for spec in world.specs:
        sid = spec.sid
        sw = compute_v2(
            world, sid, prod_priors, params=ParamsV2(), trace_passes=True, name="trace"
        )
        tr = sw.diag["pass_trace"]
        assert len(tr) == 6
        W0 = float(sw.diag["est_total_mass"])
        W1 = float(tr[0]["W"])
        W2 = float(tr[1]["W"])
        W6 = float(tr[5]["W"])
        drift2 = float(tr[1]["relative_drift"])
        drift6 = float(tr[5]["relative_drift"])
        changed = int(sw.diag["word_changes_2_6"])
        word_mass2 = float(tr[1]["word_mass"])
        char_mass = float(sw.diag["total_char_mass"])
        word_share2 = word_mass2 / max(1.0, char_mass + word_mass2)
        weight_sum = sum(
            w
            for src, w in spec.corpus_weights.items()
            if src in prod_priors.sizes and prod_priors.sizes.get(src, 0) > 0 and w > 0
        )
        n_loc = 0.0
        lam_eff = 0.0
        if weight_sum > 0:
            for src, w in spec.corpus_weights.items():
                n_s = prod_priors.sizes.get(src, 0)
                if n_s <= 0 or w <= 0:
                    continue
                nw = w / weight_sum
                n_loc += nw * n_s
                lam_eff += nw * (n_s / (n_s + kappa))
        out["dialects"][sid] = {
            "slug": spec.slug,
            "corpus_weights": dict(spec.corpus_weights),
            "N_loc": n_loc,
            "kappa_d": kappa,
            "lambda_eff": r6(lam_eff),
            "W0": W0,
            "W1": W1,
            "W2": W2,
            "W6": W6,
            "relative_drift_pass2": float(drift2),
            "relative_drift_pass6": float(drift6),
            "word_changes_pass2_to_pass6": changed,
            "word_change_pct_pass2_to_pass6": r6(
                changed / max(1, int(sw.diag["word_entries_pass2"]))
            ),
            "word_entries_pass2": int(sw.diag["word_entries_pass2"]),
            "word_entries_pass6": int(sw.diag["word_entries_pass6"]),
            "pass_trace": [
                {
                    "pass": int(p["pass"]),
                    "W": float(p["W"]),
                    "relative_drift": float(p["relative_drift"]),
                    "word_mass": float(p["word_mass"]),
                    "sub_threshold_entries": int(p["sub_threshold_entries"]),
                }
                for p in tr
            ],
        }
        out["summary"][sid] = {
            "slug": spec.slug,
            "chars": len(sw.char_weights),
            "uniq_c": len({ch for ch, _ in sw.char_weights}),
            "words": len(sw.word_weights),
            "uniq_w": len({w for w, _ in sw.word_weights}),
            "W_d_pass2": W2,
            "char_mass": char_mass,
            "word_mass_pass2": word_mass2,
            "word_share_pass2": r6(word_share2),
            "N_loc": n_loc,
            "lambda_eff": r6(lam_eff),
            "corpus_weights": dict(spec.corpus_weights),
        }
        log(
            f"  {sid:18s} W0={W0:,.0f} W1={W1:,.0f} W2={W2:,.0f} "
            f"W6={W6:,.0f} drift2={drift2:.2e} drift6={drift6:.2e} "
            f"chg2->6={changed} lam_eff={lam_eff:.4f}"
        )
    require(len(out["dialects"]) == 10, "fixed_point_10_dialects", "")
    require(
        all(float(d["relative_drift_pass6"]) <= 1e-6 for d in out["dialects"].values()),
        "fixed_point_converged_pass6",
        str(
            {
                sid: d["relative_drift_pass6"]
                for sid, d in out["dialects"].items()
            }
        ),
    )
    return out


# ===========================================================================
# Ablation wiring check (all switches must change at least one weight)
# ===========================================================================
def run_ablation_wiring(
    world: RE.World, priors: RE.Priors
) -> dict[str, Any]:
    log("=" * 78)
    log("ABLATION WIRING CHECK (5 test dialects)")
    log("=" * 78)
    full = {
        PAIR_SID[src]: _system(world, PAIR_SID[src], priors, "HEBV_full")
        for src in PAIR_SOURCES
    }
    out: dict[str, Any] = {}
    for name in ABLATIONS:
        per_dialect = {}
        total = 0
        for src in PAIR_SOURCES:
            sid = PAIR_SID[src]
            abl = _system(world, sid, priors, name)
            ref = full[sid]
            char_changed = sum(
                1
                for key in set(ref.char_weights) | set(abl.char_weights)
                if ref.char_weights.get(key) != abl.char_weights.get(key)
            )
            word_changed = sum(
                1
                for key in set(ref.word_weights) | set(abl.word_weights)
                if ref.word_weights.get(key) != abl.word_weights.get(key)
            )
            per_dialect[sid] = {
                "char_entries_changed": char_changed,
                "word_entries_changed": word_changed,
                "total_changed": char_changed + word_changed,
            }
            total += char_changed + word_changed
        out[name] = {"total_changed": total, "per_dialect": per_dialect}
        require(
            total > 0,
            f"ablation_wired_{name}",
            f"changed entries={total}",
        )
        log(f"  {name:28s} changed entries={total:,}")
    return out


# ===========================================================================
# Item 10: one-at-a-time hyperparameter sensitivity
# ===========================================================================
SWEEP_GRIDS: dict[str, list[float]] = {
    "alpha_0": [0.0, 5_000.0, 15_000.0, 50_000.0],
    "kappa_d": [2_000.0, 5_000.0, 10_000.0, 25_000.0, 50_000.0],
    "zeta_c": [0.80, 0.88, 0.94, 1.00],
    "eta": [0.00, 0.35, 0.70, 1.00],
    "beta0_primary": [0.85, 1.50, 2.00, 3.00],
}
SWEEP_METRICS = ("char_acc", "mono_acc", "ww_exact", "iso_mrr")


def _params_for_sweep(param: str, value: float) -> ParamsV2:
    p = ParamsV2()
    if param == "alpha_0":
        p.alpha_source = value
    elif param == "kappa_d":
        p.kappa = value
    elif param == "zeta_c":
        p.zipf_char = value
        p.zipf_word = value - 0.04
    elif param == "eta":
        p.disp_floor = value
    elif param == "beta0_primary":
        p.beta_primary = value
    else:
        raise ValueError(param)
    return p


def run_sweep(
    world: RE.World,
    priors: RE.Priors,
    main_macro: dict[str, dict[str, float]],
) -> dict[str, Any]:
    log("=" * 78)
    log("ITEM 10: ONE-AT-A-TIME HYPERPARAMETER SENSITIVITY (5-dialect macro)")
    log("=" * 78)
    eval_sets = {
        PAIR_SID[src]: _items(world, PAIR_SID[src]) for src in PAIR_SOURCES
    }
    out: dict[str, Any] = {
        "grids": SWEEP_GRIDS,
        "metrics": list(SWEEP_METRICS),
        "baseline": {
            "alpha_0": ParamsV2().alpha_source,
            "kappa_d": ParamsV2().kappa,
            "zeta_c": ParamsV2().zipf_char,
            "eta": ParamsV2().disp_floor,
            "beta0_primary": ParamsV2().beta_primary,
        },
        "results": {},
    }
    for param, values in SWEEP_GRIDS.items():
        rows: list[dict[str, Any]] = []
        for value in values:
            params = _params_for_sweep(param, value)
            per_dialect: dict[str, Any] = {}
            for src in PAIR_SOURCES:
                sid = PAIR_SID[src]
                items, utt_map = eval_sets[sid]
                sw = compute_v2(
                    world, sid, priors, params=params, name=f"sweep_{param}"
                )
                metrics = _quick(sw, items, len(utt_map))
                per_dialect[sid] = _subset(metrics, SWEEP_METRICS)
            macro = {
                key: r6(
                    sum(per_dialect[sid][key] for sid in per_dialect)
                    / len(per_dialect)
                )
                for key in SWEEP_METRICS
            }
            rows.append(
                {
                    "value": value,
                    "macro": macro,
                    "per_dialect": per_dialect,
                }
            )
            log(
                f"  {param:14s}={value:>9.2f} char={macro['char_acc']:.4f} "
                f"mono={macro['mono_acc']:.4f} ww={macro['ww_exact']:.4f} "
                f"mrr={macro['iso_mrr']:.4f}"
            )
        out["results"][param] = rows

    # The production-value row must reproduce the main experiment exactly.
    baseline_rows = {
        "alpha_0": 15_000.0,
        "kappa_d": 10_000.0,
        "zeta_c": 0.94,
        "eta": 0.35,
        "beta0_primary": 2.00,
    }
    for param, value in baseline_rows.items():
        row = next(r for r in out["results"][param] if r["value"] == value)
        for metric in SWEEP_METRICS:
            require(
                abs(row["macro"][metric] - main_macro["HEBV_full"][metric]) < 1e-9,
                f"sweep_baseline_matches_main_{param}_{metric}",
                f"{row['macro'][metric]} vs {main_macro['HEBV_full'][metric]}",
            )
    return out


# ===========================================================================
# Item 11: quantitative error analysis + S3 token-level diff
# ===========================================================================
def _error_bundle(
    world: RE.World,
    sid: str,
    priors: RE.Priors,
    *,
    sample_limit: int | None,
) -> dict[str, Any]:
    items, utt_map = _items(world, sid)
    sw = _system(world, sid, priors, "HEBV_full")
    dec = RE.ViterbiDecoder(sw)
    metrics = RE.evaluate(sw, dec, items)
    recs: dict[str, list[RE.CharRecord]] = defaultdict(list)
    for r in world.records[sid][0]:
        recs[r.char].append(r)
    cat: Counter[str] = Counter()
    confusions: Counter[tuple[str, str]] = Counter()
    errors: list[dict[str, Any]] = []
    for e in metrics["clause_evals"]:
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
                r.code[-1]
                for r in pred_recs
                if tless(r.code) == gold_tl and r.code and r.code[-1].isdigit()
            }
            same_tl = gold_tl in pred_tls
            tone_diff = same_tl and gold_tone not in pred_tones
            variant = is_variant(g, pc)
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
                    "gold_weight": sw.char_weights.get((g, gold_code)),
                    "pred_best_weight": max(
                        (sw.char_weights.get((pc, r.code), 0) for r in pred_recs),
                        default=0,
                    ),
                    "boundary_mismatch": b_mismatch,
                    "same_toneless": same_tl,
                    "tone_differs": tone_diff,
                    "variant": variant,
                }
            )
    total_errors = len(errors)
    if sample_limit is not None and total_errors > sample_limit:
        order = sorted(
            range(total_errors),
            key=lambda i: (errors[i]["clause"], errors[i]["position"]),
        )
        rng = random.Random(BOOTSTRAP_SEED)
        picked = sorted(rng.sample(order, sample_limit))
        sampled = [errors[i] for i in picked]
        sample_note = f"deterministic random sample of {sample_limit} errors (seed 123)"
    else:
        sampled = errors
        sample_note = "all errors"
    return {
        "dialect": sid,
        "chars": int(metrics["n_chars"]),
        "clauses": len(items),
        "errors": total_errors,
        "error_rate": r6(total_errors / max(1, metrics["n_chars"])),
        "char_acc": r6(metrics["viterbi_char_acc"]),
        "variant_tolerant_char_acc": r6(
            metrics["viterbi_char_acc_variant_tolerant"]
        ),
        "variant_tolerant_gain": r6(
            metrics["viterbi_char_acc_variant_tolerant"]
            - metrics["viterbi_char_acc"]
        ),
        "categories": dict(cat),
        "boundary_mismatch_involved": sum(
            1 for e in errors if e["boundary_mismatch"]
        ),
        "variant_involved": sum(1 for e in errors if e["variant"]),
        "top_confusions": [
            {"gold": a, "pred": b, "count": c}
            for (a, b), c in confusions.most_common(30)
        ],
        "sampled_errors": sampled,
        "sample_note": sample_note,
    }


def run_s3_diff(world: RE.World, priors: RE.Priors) -> dict[str, Any]:
    log("=" * 78)
    log("ITEM 11b: -S3 TOKEN-LEVEL DIFF (Meixian & Changting)")
    log("=" * 78)
    out: dict[str, Any] = {"dialects": {}}
    for sid in ("hakka_meixian", "hakka_changting"):
        items, utt_map = _items(world, sid)
        sw_full = _system(world, sid, priors, "HEBV_full")
        sw_s3 = _system(world, sid, priors, "Abl_no_S3_morph_pool")
        m_full = RE.evaluate(sw_full, RE.ViterbiDecoder(sw_full), items)
        m_s3 = RE.evaluate(sw_s3, RE.ViterbiDecoder(sw_s3), items)
        diffs: Counter[tuple[str, str, str]] = Counter()
        gains: Counter[tuple[str, str, str]] = Counter()
        losses: Counter[tuple[str, str, str]] = Counter()
        total_diff = 0
        variant_diff = 0
        wu_to_mo = 0
        gold_wu = 0
        for (_uid, g), ef, e3 in zip(
            items, m_full["clause_evals"], m_s3["clause_evals"]
        ):
            for gc, po, p3 in zip(g.chars, ef.pred_chars, e3.pred_chars):
                if gc == "屋":
                    gold_wu += 1
                if po == p3:
                    continue
                total_diff += 1
                if is_variant(gc, po) or is_variant(gc, p3):
                    variant_diff += 1
                if gc == "屋" and po == "無":
                    wu_to_mo += 1
                if po == gc and p3 != gc:
                    gains[(gc, p3, po)] += 1
                elif p3 == gc and po != gc:
                    losses[(gc, po, p3)] += 1
                diffs[(gc, po, p3)] += 1
        entry = {
            "utterances": len(utt_map),
            "clauses": len(items),
            "chars": int(m_full["n_chars"]),
            "total_diff": total_diff,
            "variant_diff": variant_diff,
            "variant_share": r6(variant_diff / max(1, total_diff)),
            "gold_wu_tokens": gold_wu,
            "wu_to_mo": wu_to_mo,
            "full": {
                "char_acc": r6(m_full["viterbi_char_acc"]),
                "var_tol_acc": r6(m_full["viterbi_char_acc_variant_tolerant"]),
                "mono_acc": r6(m_full["viterbi_char_acc_mono"]),
                "ww_exact": r6(m_full["ww_exact_rate"]),
            },
            "noS3": {
                "char_acc": r6(m_s3["viterbi_char_acc"]),
                "var_tol_acc": r6(m_s3["viterbi_char_acc_variant_tolerant"]),
                "mono_acc": r6(m_s3["viterbi_char_acc_mono"]),
                "ww_exact": r6(m_s3["ww_exact_rate"]),
            },
            "top_gains_full_vs_noS3": [
                {"gold": k[0], "noS3": k[1], "full": k[2], "count": v}
                for k, v in gains.most_common(10)
            ],
            "top_losses_full_vs_noS3": [
                {"gold": k[0], "full": k[1], "noS3": k[2], "count": v}
                for k, v in losses.most_common(10)
            ],
            "top_diffs": [
                {"gold": k[0], "full": k[1], "noS3": k[2], "count": v}
                for k, v in diffs.most_common(10)
            ],
        }
        out["dialects"][sid] = entry
        log(
            f"  {sid:18s} diff={total_diff} variant={variant_diff} "
            f"({100 * entry['variant_share']:.1f}%) 屋->無={wu_to_mo} "
            f"gold_屋={gold_wu} | full={entry['full']['char_acc']:.4f} "
            f"noS3={entry['noS3']['char_acc']:.4f}"
        )
    for sid in ("hakka_meixian", "hakka_changting"):
        require(
            out["dialects"][sid]["wu_to_mo"] == 0,
            f"s3_house_to_none_zero_{sid}",
            f"count={out['dialects'][sid]['wu_to_mo']}",
        )
    require(
        out["dialects"]["hakka_changting"]["gold_wu_tokens"] > 0,
        "s3_changting_house_tokens_present",
        f"n={out['dialects']['hakka_changting']['gold_wu_tokens']}",
    )
    return out


def run_error_analysis(world: RE.World, priors: RE.Priors) -> dict[str, Any]:
    log("=" * 78)
    log("ITEM 11a: QUANTITATIVE ERROR ANALYSIS (Huiyang & Changting)")
    log("=" * 78)
    out: dict[str, Any] = {}
    for sid, limit in (("hakka_huiyang", None), ("hakka_changting", 200)):
        out[sid] = _error_bundle(world, sid, priors, sample_limit=limit)
        log(
            f"  {sid:18s} errors={out[sid]['errors']}/{out[sid]['chars']} "
            f"cats={out[sid]['categories']}"
        )
    return out


# ===========================================================================
# Reporting
# ===========================================================================
OUT_DIR = Path(os.environ.get("HAKKA_EVAL_OUT_DIR", str(BASE))).expanduser().resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_V2_PATH = OUT_DIR / "results_v2.json"
REPORT_V2_PATH = OUT_DIR / "canonical_numbers_v2.md"
SHORT_SID = {
    "hakka_changting": "CT",
    "hakka_xingning": "XN",
    "hakka_meixian": "MX",
    "hakka_dabu": "DB",
    "hakka_huiyang": "HY",
    "hakka_wuhua": "WH",
    "hakka_baoan": "BA",
    "hakka_hk": "HK",
    "hakka_huidong": "HD",
    "hakka_danshui": "DS",
}
ERROR_CATEGORIES = (
    "tone_collapse_homophone",
    "same_tone_homophone",
    "orthographic_variant",
    "segmentation_boundary",
    "other",
)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(_jsonable(v) for v in obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _pct(x: Any, nd: int = 2) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):.{nd}f}"


def _num(x: Any, nd: int = 4) -> str:
    if x is None:
        return "—"
    return f"{float(x):.{nd}f}"


def _pp(x: Any, nd: int = 3) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):+.{nd}f}"


def _esc(x: Any) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


def _md(headers: Sequence[Any], rows: Iterable[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(_esc(h) for h in headers) + " |"]
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        out.append("| " + " | ".join(_esc(v) for v in row) + " |")
    return "\n".join(out)


def build_corpus_meta(
    world: RE.World,
    prod_priors: RE.Priors,
    main_priors: RE.Priors,
    parity: dict[str, Any],
    leakage: dict[str, Any],
) -> dict[str, Any]:
    total_rows = char_rows = word_rows = 0
    col_sums = {s: 0 for s in CW.SOURCE_NAMES}
    with RE.PRIORS_TSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            total_rows += 1
            if int(row["len"]) == 1:
                char_rows += 1
            else:
                word_rows += 1
            for s in CW.SOURCE_NAMES:
                col_sums[s] += int(row[s])
    split_stats = {}
    for src, st in world.split_stats.items():
        split_stats[src] = {
            name: getattr(st, name) for name in st.__dataclass_fields__
        }
    essay_oov = {}
    for src in PAIR_SOURCES:
        sid = PAIR_SID[src]
        char_keys, word_keys = RE._dictionary_keys(world, sid)
        keys = list(char_keys) + list(word_keys)
        absent = 0
        zero = 0
        one = 0
        for text, _code in keys:
            freq = world.essay_freq.get(text)
            if freq is None:
                absent += 1
            elif freq == 0:
                zero += 1
            elif freq == 1:
                one += 1
        floor = absent + zero + one
        essay_oov[sid] = {
            "entries": len(keys),
            "absent": absent,
            "zero": zero,
            "one": one,
            "floor_share": r6(floor / max(1, len(keys))),
        }
    return {
        "tsv": {
            "path": str(RE.PRIORS_TSV),
            "total_rows": total_rows,
            "single_char_rows": char_rows,
            "multi_char_rows": word_rows,
            "per_source_N_s": dict(CW.SOURCE_CORPUS_SIZES),
            "per_source_allowlisted_token_sum": col_sums,
            "N_total": CW.TOTAL_CORPUS_CHARS,
        },
        "allowlist": {
            "V_chars": len(world.vchars),
            "V_words": len(world.vwords),
            "max_word_len": world.max_word_len,
            "common_chars": len(world.common_chars),
        },
        "rebuild": world.rebuild_check,
        "parity": parity["totals"],
        "leakage": leakage,
        "prod_priors": {
            "tokens": len(prod_priors.stats),
            "N_total": prod_priors.total_chars,
            "sources": list(prod_priors.sources),
        },
        "main_priors": {
            "tokens": len(main_priors.stats),
            "N_total": main_priors.total_chars,
            "sources": list(main_priors.sources),
            "sizes": dict(main_priors.sizes),
        },
        "split_stats": split_stats,
        "essay_oov": essay_oov,
    }


def build_report(results: dict[str, Any]) -> str:
    A: list[str] = []
    add = A.append
    meta = results["meta"]
    corpus = results["corpus"]
    main = results["main"]
    wiring = results["ablation_wiring"]
    loso = results["loso"]
    tong = results["tongyong"]
    g2p = results["g2p"]
    fun = results["functional"]
    poly = results["polyphone"]
    fp = results["fixed_point"]
    sweep = results["sweep"]
    err = results["error_analysis"]
    s3 = results["s3_diff"]

    add("# Canonical Verified Numbers — HEB-V v0.2.0")
    add("")
    add(
        f"Generated by `run_eval_v2.py` at {meta['timestamp']} "
        f"({meta['elapsed_seconds']:.1f}s runtime). Engine "
        f"`compute_weights.py` v0.2.0; bootstrap `B = {meta['bootstrap_B']:,}`, "
        f"`seed = {meta['bootstrap_seed']}`."
    )
    add("")
    add(
        "**Single source of truth.** Every number below is emitted directly by the "
        "script after all assertions pass; none is transcribed by hand."
    )
    add("")
    add("## 0. Assertion Ledger")
    add("")
    rows = [
        [a["name"], "PASS" if a["passed"] else "FAIL", _esc(str(a["detail"])[:200])]
        for a in results["assertions"]
    ]
    add(_md(["assertion", "status", "detail"], rows))
    add("")
    add(
        f"**{sum(1 for a in results['assertions'] if a['passed'])}"
        f"/{len(results['assertions'])} assertions passed.**"
    )
    add("")

    # ------------------------------------------------------------------ corpus
    add("## 1. Corpus, Parity, and Zero-Leakage Split")
    add("")
    t = corpus["tsv"]
    add(
        f"- `corpus_priors.tsv`: **{t['total_rows']:,} rows** "
        f"({t['single_char_rows']:,} single-char + {t['multi_char_rows']:,} multi-char); "
        f"N_total = **{t['N_total']:,}** Han chars across 9 sources."
    )
    n_s = t["per_source_N_s"]
    add(
        "- Source sizes N_s: "
        + ", ".join(f"`{s}`={n_s[s]:,}" for s in CW.SOURCE_NAMES)
        + f" (max/min = {max(n_s.values()) / max(1, min(n_s.values())):.1f}x)."
    )
    al = corpus["allowlist"]
    add(
        f"- Allowlist: V_chars = **{al['V_chars']:,}**, V_words = **{al['V_words']:,}**, "
        f"max_word_len = {al['max_word_len']}, common chars = {al['common_chars']:,}."
    )
    rb = corpus["rebuild"]
    add(
        f"- Corpus rebuild: {rb['checked_cells']:,} source-token cells, "
        f"**{rb['mismatches']} mismatches**."
    )
    p = corpus["parity"]
    add(
        f"- Bit-for-bit parity: **{p['char_entries']:,} char entries + "
        f"{p['word_entries']:,} word entries**, **{p['mismatches']} mismatched integers**."
    )
    lk = corpus["leakage"]
    add(
        f"- Zero leakage: **{lk['test_utterances_checked']:,}** deduped test utterances vs "
        f"**{lk['training_han_strings']:,}** training Han strings, "
        f"**{lk['leaked_test_utterances']} overlaps**."
    )
    mp = corpus["main_priors"]
    add(
        f"- Main 80/20 training priors: **{mp['tokens']:,} tokens**, "
        f"N_total_train = **{mp['N_total']:,}** chars."
    )
    add("")
    add("### Per-source 80/20 split stats")
    add("")
    rows = []
    for src in PAIR_SOURCES:
        st = corpus["split_stats"][src]
        rows.append(
            [
                src,
                f"{st['raw_utterances']:,}",
                f"{st['unique_utterances']:,}",
                f"{st['train_utterances']:,}",
                f"{st['test_utterances']:,}",
                f"{st['deduped_test_utterances']:,}",
                f"{st['iv_test_utterances']:,}",
                f"{st['iv_clauses']:,}",
                f"{st['iv_chars']:,}",
                f"{st['all_valid_clauses']:,}",
                f"{st['all_valid_clause_chars']:,}",
            ]
        )
    add(
        _md(
            [
                "source",
                "raw",
                "unique",
                "train",
                "test",
                "dedup test",
                "IV utts",
                "IV clauses",
                "IV chars",
                "relaxed clauses",
                "relaxed chars",
            ],
            rows,
        )
    )
    add("")

    # -------------------------------------------------------------------- main
    add(f"## 2. Main 80/20 Results (5 running-text dialects, {main['dialects'][PAIR_SID['changting']]['chars'] + main['dialects'][PAIR_SID['xingning']]['chars'] + main['dialects'][PAIR_SID['meixian']]['chars'] + main['dialects'][PAIR_SID['dabu']]['chars'] + main['dialects'][PAIR_SID['huiyang']]['chars']:,} IV chars)")
    add("")
    add("### 2.1 Macro average (unweighted mean of the five dialects)")
    add("")
    rows = []
    for name in SYSTEMS:
        m = main["macro"][name]
        rows.append(
            [
                name,
                _pct(m["char_acc"]),
                _pct(m["var_tol_acc"]),
                _pct(m["mono_acc"]),
                _pct(m["clause_em"]),
                _pct(m["iso_top1"]),
                _pct(m["iso_top5"]),
                _num(m["iso_mrr"]),
                _pct(m["ww_exact"]),
                _pct(m["cser"]),
            ]
        )
    add(
        _md(
            [
                "system",
                "char_acc",
                "var_tol",
                "mono_acc",
                "clause_EM",
                "iso_top1",
                "iso_top5",
                "iso_MRR",
                "ww_exact",
                "CSER",
            ],
            rows,
        )
    )
    add("")
    add("### 2.2 Per-dialect char accuracy")
    add("")
    sids5 = [PAIR_SID[s] for s in PAIR_SOURCES]
    rows = [
        [name] + [_pct(main["dialects"][sid]["systems"][name]["char_acc"]) for sid in sids5]
        for name in SYSTEMS
    ]
    add(_md(["system"] + [SHORT_SID[sid] for sid in sids5], rows))
    add("")
    add("### 2.3 Per-dialect monophonic accuracy")
    add("")
    rows = [
        [name] + [_pct(main["dialects"][sid]["systems"][name]["mono_acc"]) for sid in sids5]
        for name in SYSTEMS
    ]
    add(_md(["system"] + [SHORT_SID[sid] for sid in sids5], rows))
    add("")
    add("### 2.3b `HEBV_full` per-dialect full metrics")
    add("")
    rows = []
    for sid in sids5:
        m = main["dialects"][sid]["systems"]["HEBV_full"]
        rows.append(
            [
                SHORT_SID[sid],
                f"{m['n_chars']:,}",
                _pct(m["char_acc"]),
                _pct(m["var_tol_acc"]),
                _pct(m["mono_acc"]),
                _pct(m["clause_em"]),
                _pct(m["iso_top1"]),
                _pct(m["iso_top5"]),
                _num(m["iso_mrr"]),
                _pct(m["ww_exact"]),
                _pct(m["cser"]),
            ]
        )
    add(
        _md(
            [
                "dialect",
                "chars",
                "char",
                "var_tol",
                "mono",
                "clause_EM",
                "top1",
                "top5",
                "MRR",
                "ww",
                "CSER",
            ],
            rows,
        )
    )
    add("")
    add("### 2.4 Character-weighted pooled (all IV chars) and relaxed all-clause macro")
    add("")
    rows = []
    for name in SYSTEMS:
        po = main["pooled"][name]
        re_ = main["relaxed_macro"][name]
        rows.append(
            [
                name,
                _pct(po["char_acc"]),
                _pct(po["mono_acc"]),
                _pct(po["ww_exact"]),
                _pct(po["cser"]),
                _pct(re_["char_acc"]),
                _pct(re_["mono_acc"]),
                _pct(re_["ww_exact"]),
                _pct(re_["cser"]),
            ]
        )
    add(
        _md(
            [
                "system",
                "pooled char",
                "pooled mono",
                "pooled ww",
                "pooled CSER",
                "relaxed char",
                "relaxed mono",
                "relaxed ww",
                "relaxed CSER",
            ],
            rows,
        )
    )
    add("")
    rc = main["relaxed_counts"]["hakka_huiyang"]
    rh = main["dialects"]["hakka_huiyang"]["relaxed_systems"]["HEBV_full"]
    add(
        f"Huiyang relaxed pool: **{rc['clauses']} clauses / {rc['chars']} chars** "
        f"({rc['utterances']} utterances); `HEBV_full` relaxed char = "
        f"{_pct(rh['char_acc'])}%, mono = {_pct(rh['mono_acc'])}%, "
        f"clause EM = {_pct(rh['clause_em'])}%."
    )
    add("")

    add("### 2.5 Paired utterance bootstrap (B = 10,000, seed = 123; HEBV_full − system)")
    add("")
    boot = main["bootstrap"]
    for metric in BOOT_METRICS:
        add(f"**{metric} — macro**")
        add("")
        is_mrr = metric == "iso_mrr"
        rows = []
        for name in SYSTEMS:
            if name == "HEBV_full":
                continue
            s = boot["metrics"][metric]["macro"][name]
            if is_mrr:
                rows.append(
                    [
                        name,
                        _num(s["ours_score"]),
                        _num(s["comparison_score"]),
                        _num(s["delta"]),
                        f"[{_num(s['delta_ci_low'])}, {_num(s['delta_ci_high'])}]",
                        _num(s["p_value"], 4),
                        s["wins"],
                        s["losses"],
                    ]
                )
            else:
                rows.append(
                    [
                        name,
                        _pct(s["ours_score"]),
                        _pct(s["comparison_score"]),
                        _pp(s["delta"]),
                        f"[{_pp(s['delta_ci_low'])}, {_pp(s['delta_ci_high'])}]",
                        _num(s["p_value"], 4),
                        s["wins"],
                        s["losses"],
                    ]
                )
        add(
            _md(
                [
                    "system",
                    "ours",
                    "comparison",
                    "Δ" if is_mrr else "Δ (pp)",
                    "95% CI" if is_mrr else "95% CI (pp)",
                    "p",
                    "wins",
                    "losses",
                ],
                rows,
            )
        )
        add("")
    for metric in ("char_acc", "var_tol_acc", "mono_acc", "iso_mrr"):
        is_mrr = metric == "iso_mrr"
        add(f"**{metric} — per dialect ({'Δ' if is_mrr else 'Δ pp'}, p)**")
        add("")
        for name in SYSTEMS:
            if name == "HEBV_full":
                continue
            cells = []
            for sid in sids5:
                s = boot["metrics"][metric][sid][name]
                delta = _num(s["delta"]) if is_mrr else _pp(s["delta"], 2)
                cells.append(f"{SHORT_SID[sid]} {delta} (p={s['p_value']:.4f})")
            add(f"- vs {name}: " + ", ".join(cells))
        add("")
    add("### 2.6 Holm–Bonferroni (family = 5 per-dialect tests)")
    add("")
    for key, h in main["holm"].items():
        raw = ", ".join(f"{SHORT_SID[sid]} {h['raw'][sid]:.4f}" for sid in sids5)
        adj = ", ".join(f"{SHORT_SID[sid]} {h['adjusted'][sid]:.4f}" for sid in sids5)
        add(f"- `{key}`: raw [{raw}]; Holm [{adj}]")
    add("")
    add("### 2.7 essay.txt OOV / floor rates")
    add("")
    rows = [
        [
            sid,
            f"{v['entries']:,}",
            f"{v['absent']:,}",
            v["zero"],
            v["one"],
            _pct(v["floor_share"], 1),
        ]
        for sid, v in corpus["essay_oov"].items()
    ]
    add(_md(["dialect", "entries", "absent", "zero", "one", "floor share"], rows))
    add("")
    add("### 2.8 Ablation wiring check (weights must change)")
    add("")
    rows = []
    for name in ABLATIONS:
        w = wiring[name]
        per = w["per_dialect"]
        rows.append(
            [
                name,
                f"{w['total_changed']:,}",
                f"{per[PAIR_SID['changting']]['total_changed']:,}",
                f"{per[PAIR_SID['xingning']]['total_changed']:,}",
                f"{per[PAIR_SID['meixian']]['total_changed']:,}",
                f"{per[PAIR_SID['dabu']]['total_changed']:,}",
                f"{per[PAIR_SID['huiyang']]['total_changed']:,}",
            ]
        )
    add(
        _md(
            ["ablation", "total changed", "CT", "XN", "MX", "DB", "HY"],
            rows,
        )
    )
    add("")

    # -------------------------------------------------------------------- LOSO
    add("## 3. LOSO Zero-Shot Transfer")
    add("")
    for metric, label in (
        ("char_acc", "char accuracy"),
        ("mono_acc", "monophonic accuracy"),
        ("ww_exact", "whole-word exact"),
    ):
        add(f"**{label} (%)**")
        add("")
        rows = []
        for sid in sids5:
            e = loso["dialects"][sid]
            row = [SHORT_SID[sid]]
            for name in (
                "B2_mandarin_essay",
                "B3_raw_pooled_LOSO",
                "HEBV_v01_LOSO",
                "HEBV_LOSO",
                "HEBV_full_in_dialect",
            ):
                row.append(_pct(e["systems"][name][metric]))
            rows.append(row)
        add(
            _md(
                ["dialect", "B2", "B3 LOSO", "v0.1 LOSO", "v0.2 LOSO", "v0.2 in-dialect"],
                rows,
            )
        )
        add("")
    ph = loso["partial_huiyang"]
    add(
        "**Huiyang partial LOSO** (only the `huiyang` book zeroed; "
        f"corpus weights {ph['corpus_weights']}, active sources {ph['active_sources']}):"
    )
    add("")
    rows = []
    for name in (
        "B2_mandarin_essay",
        "B3_raw_pooled_LOSO",
        "HEBV_v01_LOSO_partial",
        "HEBV_LOSO_partial",
        "HEBV_full_in_dialect",
    ):
        m = ph["systems"][name]
        rows.append(
            [
                name,
                _pct(m["char_acc"]),
                _pct(m["mono_acc"]),
                _pct(m["ww_exact"]),
            ]
        )
    add(_md(["system", "char_acc", "mono_acc", "ww_exact"], rows))
    add("")

    # --------------------------------------------------------------- tongyong
    add("## 4. Out-of-Corpus Tongyong (N_tongyong = 0)")
    add("")
    add(
        f"Tongyong is excluded from every training prior used here "
        f"(`N_tongyong = {tong['N_tongyong']}`); the same 80/20 train priors are used "
        "for the other eight sources."
    )
    add("")
    rows = []
    for name in TONGYONG_SYSTEMS:
        row = [name]
        for sid in ("hakka_huiyang", "hakka_meixian"):
            m = tong["dialects"][sid]["systems"][name]
            row += [_pct(m["char_acc"]), _pct(m["mono_acc"]), _pct(m["ww_exact"])]
        rows.append(row)
    add(
        _md(
            [
                "system",
                "HY char",
                "HY mono",
                "HY ww",
                "MX char",
                "MX mono",
                "MX ww",
            ],
            rows,
        )
    )
    add("")
    for sid in ("hakka_huiyang", "hakka_meixian"):
        e = tong["dialects"][sid]
        add(
            f"- {sid}: {e['iv_utterances']} IV utterances, {e['clauses']} clauses, "
            f"{e['chars']} chars."
        )
    add("")

    # --------------------------------------------------------------------- g2p
    add("## 5. Deduplicated 15 Gold-G2P Huiyang Probes")
    add("")
    add(
        f"**{g2p['n_cases']} cases / {g2p['n_clauses']} clauses / "
        f"{g2p['n_chars']} chars** after deduplicating the 17 curated vectors by "
        f"Traditional gold string (removed: {g2p['duplicates_removed']})."
    )
    add("")
    oc = g2p["override_check"]
    add(
        f"Hardcoded Huiyang overrides in `HEBV_full`: **{oc['hardcoded_overrides_in_HEBV_full']}** "
        f"(weights identical with `CW.HUIYANG_STANDALONE_OVERRIDES` deleted: "
        f"{oc['weights_identical_without_attribute']})."
    )
    add("")
    rows = []
    for name in G2P_SYSTEMS:
        m = g2p["systems"][name]
        rows.append(
            [
                name,
                _pct(m["char_acc"]),
                _pct(m["clause_em"]),
                f"{m['case_exact']}/{m['n_cases']}",
                _pct(m["iso_top1"]),
                _pct(m["var_tol_acc"]),
            ]
        )
    add(_md(["system", "char_acc", "clause_EM", "cases", "iso_top1", "var_tol"], rows))
    add("")
    add("**Per-case `HEBV_full` predictions**")
    add("")
    rows = [
        [
            c["input"],
            c["gold"],
            c["pred_HEBV_full"],
            "yes" if c["exact_HEBV_full"] else "no",
        ]
        for c in g2p["cases"]
    ]
    add(_md(["input", "gold", "HEBV_full prediction", "exact"], rows))
    add("")

    # -------------------------------------------------------------- functional
    add("## 6. 10-Dialect × 8-Pool Functional Morpheme Audit")
    add("")
    add(
        f"Production priors; {fun['n_dialects']} dialects × {fun['n_pools']} pools = "
        f"{fun['n_cells_expected']} cells. **Applicable targets n = {fun['n_targets']}**, "
        f"missing = {fun['n_missing']} ({fun['missing']}). "
        f"Fixed-surface subset (one reading only): **n = {fun['n_fixed_surface']}**."
    )
    add("")
    rows = []
    for name in FUNCTIONAL_POSITIVE_SYSTEMS:
        s = fun["summary"][name]
        rows.append(
            [
                name,
                f"{s['hits']}/{s['applicable']}",
                _pct(s["exact_rate"]),
                f"{s['variant_hits']}/{s['applicable']}",
                _pct(s["variant_rate"]),
                f"{s['fixed_hits']}/{s['fixed_applicable']}",
                _pct(s["fixed_exact_rate"]),
            ]
        )
    add(
        _md(
            [
                "system",
                "exact",
                "exact %",
                "variant",
                "variant %",
                "fixed exact",
                "fixed %",
            ],
            rows,
        )
    )
    add("")
    add("**Per-pool exact hits (n = applicable)**")
    add("")
    pools = [pool.name for pool in CW.FUNCTIONAL_POOLS]
    rows = []
    for pool in pools:
        row = [pool, fun["summary"]["HEBV_full"]["per_pool"][pool]["applicable"]]
        for name in FUNCTIONAL_POSITIVE_SYSTEMS:
            v = fun["summary"][name]["per_pool"].get(pool)
            row.append(f"{v['hits']}/{v['applicable']}" if v else "—")
        rows.append(row)
    add(_md(["pool", "n"] + list(FUNCTIONAL_POSITIVE_SYSTEMS), rows))
    add("")
    add("**Every target and the `HEBV_full` top-1**")
    add("")
    rows = []
    for c in fun["targets"]:
        s = c["systems"]["HEBV_full"]
        rows.append(
            [
                SHORT_SID[c["dialect"]],
                c["pool"],
                c["target"],
                c["reading"],
                "yes" if c["fixed_surface"] else "no",
                s["top1"],
                f"{s['rank']}/{s['bucket_n']}" if s["rank"] else "—",
                s["weight"],
                "hit" if s["hit"] else "MISS",
            ]
        )
    add(
        _md(
            [
                "dialect",
                "pool",
                "target",
                "reading",
                "one-reading",
                "top1",
                "rank/bucket",
                "weight",
                "result",
            ],
            rows,
        )
    )
    add("")
    add("**Every miss, by system**")
    add("")
    for name in FUNCTIONAL_POSITIVE_SYSTEMS:
        ms = fun["misses"][name]
        add(f"- `{name}` ({len(ms)} misses): " + "; ".join(
            f"{SHORT_SID[m['dialect']]} {m['pool']} {m['target']}→{m['top1']}"
            for m in ms
        ))
    add("")
    add("### 6.1 Reading-guard negative controls")
    add("")
    rows = []
    for c in fun["negative_controls"]:
        row = [SHORT_SID[c["dialect"]], c["char"], c["reading"]]
        for name in FUNCTIONAL_NEGATIVE_SYSTEMS:
            s = c["systems"][name]
            row.append(f"#{s['rank']}/{s['bucket_n']} ({s['weight']})")
        rows.append(row)
    add(_md(["dialect", "char", "reading"] + list(FUNCTIONAL_NEGATIVE_SYSTEMS), rows))
    add("")
    rows = []
    for c in fun["negative_controls"]:
        g = c["guard_effect"]
        rows.append(
            [
                SHORT_SID[c["dialect"]],
                c["char"],
                c["reading"],
                f"#{g['full_rank']} ({g['full_weight']})",
                f"#{g['unguarded_rank']} ({g['unguarded_weight']})",
                _num(g["weight_ratio_unguarded_over_full"], 2),
                f"#{g['homograph_iso_rank']} ({g['homograph_iso_weight']})",
                f"#{g['legacy_rank']} ({g['legacy_weight']})",
            ]
        )
    add(
        _md(
            [
                "dialect",
                "char",
                "reading",
                "HEBV_full",
                "Unguarded",
                "unguarded/full weight",
                "no homograph iso",
                "v0.1 legacy",
            ],
            rows,
        )
    )
    add("")

    # ---------------------------------------------------------------- polyphone
    add("## 7. Polyphone Reading Disambiguation")
    add("")
    add(
        f"Total polyphonic tokens: **{poly['grand_n']:,}** "
        f"(standalone {poly['grand_context']['standalone']:,}, "
        f"word-internal {poly['grand_context']['word_internal']:,})."
    )
    add("")
    for sid in sids5:
        e = poly["dialects"][sid]
        add(
            f"**{sid}** — n = {e['poly_tokens']:,} "
            f"(standalone {e['context_counts']['standalone']:,}, "
            f"word-internal {e['context_counts']['word_internal']:,}); "
            f"infeasible gold readings = {e['infeasible_gold_reading']}."
        )
        add("")
        rows = []
        for name in POLY_SYSTEMS:
            s = e["systems"][name]
            rows.append(
                [
                    name,
                    _pct(s["accuracy"]),
                    f"{_pct(s['by_context']['standalone']['accuracy'])} "
                    f"(n={s['by_context']['standalone']['n']})",
                    f"{_pct(s['by_context']['word_internal']['accuracy'])} "
                    f"(n={s['by_context']['word_internal']['n']})",
                ]
            )
        add(_md(["system", "overall", "standalone", "word-internal"], rows))
        add("")
    add("**Macro across the five dialects**")
    add("")
    rows = []
    for name in POLY_SYSTEMS:
        m = poly["macro"][name]
        ctx = poly["macro_context"][name]
        rows.append(
            [
                name,
                _pct(m["accuracy"]),
                _pct(ctx["standalone"]["accuracy"]),
                _pct(ctx["word_internal"]["accuracy"]),
            ]
        )
    add(_md(["system", "overall", "standalone", "word-internal"], rows))
    add("")

    # ------------------------------------------------------------- fixed point
    add("## 8. 6-Pass Viterbi Fixed-Point Convergence")
    add("")
    rows = []
    for sid in [spec["sid"] for spec in results["meta"]["_specs"]]:
        d = fp["dialects"][sid]
        rows.append(
            [
                sid,
                f"{d['W0']:,.0f}",
                f"{d['W1']:,.0f}",
                f"{d['W2']:,.0f}",
                f"{d['W6']:,.0f}",
                f"{d['relative_drift_pass2']:.2e}",
                f"{d['relative_drift_pass6']:.2e}",
                f"{d['word_changes_pass2_to_pass6']} "
                f"({_pct(d['word_change_pct_pass2_to_pass6'], 2)}%)",
            ]
        )
    add(
        _md(
            [
                "dialect",
                "W⁰",
                "W¹",
                "W²",
                "W⁶",
                "drift²",
                "drift⁶",
                "changed 2→6",
            ],
            rows,
        )
    )
    add("")
    add("## 9. Production 10-Dialect Lexicon Summary")
    add("")
    rows = []
    for sid, s in fp["summary"].items():
        rows.append(
            [
                sid,
                f"{s['chars']:,}",
                f"{s['uniq_c']:,}",
                f"{s['words']:,}",
                f"{s['uniq_w']:,}",
                f"{s['W_d_pass2']:,.0f}",
                _pct(s["word_share_pass2"], 2),
                f"{s['N_loc']:,.0f}",
                _num(s["lambda_eff"], 4),
            ]
        )
    add(
        _md(
            [
                "dialect",
                "chars",
                "uniq_c",
                "words",
                "uniq_w",
                "W_d²",
                "word share",
                "N_loc",
                "λ_eff",
            ],
            rows,
        )
    )
    add("")
    add(
        r"$\lambda_{\mathrm{eff}} = \sum_s \tilde{w}_s \, N_s/(N_s+\kappa_d)$ "
        f"with `kappa_d = {fp['kappa_d']:.0f}`."
    )
    add("")

    # ------------------------------------------------------------------- sweep
    add("## 10. Hyperparameter Sensitivity (5-Dialect 80/20 Macro)")
    add("")
    for param, rows_ in sweep["results"].items():
        add(f"**{param}** (baseline = {sweep['baseline'][param]})")
        add("")
        rows = []
        for r in rows_:
            m = r["macro"]
            rows.append(
                [
                    f"{r['value']:g}",
                    _pct(m["char_acc"]),
                    _pct(m["mono_acc"]),
                    _pct(m["ww_exact"]),
                    _num(m["iso_mrr"], 4),
                ]
            )
        add(_md(["value", "macro char", "macro mono", "macro ww", "macro MRR"], rows))
        add("")

    # ------------------------------------------------------------------- error
    add("## 11. Quantitative Error Analysis")
    add("")
    rows = []
    for sid, e in err.items():
        rows.append(
            [
                sid,
                f"{e['chars']:,}",
                f"{e['errors']:,}",
                _pct(e["error_rate"]),
                _pct(e["char_acc"]),
                _pct(e["variant_tolerant_char_acc"]),
                _pp(e["variant_tolerant_gain"]),
                f"{e['boundary_mismatch_involved']:,}",
                f"{e['variant_involved']:,}",
            ]
        )
    add(
        _md(
            [
                "dialect",
                "chars",
                "errors",
                "error rate",
                "char_acc",
                "var_tol_acc",
                "var gain (pp)",
                "boundary",
                "variant",
            ],
            rows,
        )
    )
    add("")
    rows = []
    for sid, e in err.items():
        rows.append(
            [sid] + [f"{e['categories'].get(c, 0):,}" for c in ERROR_CATEGORIES]
        )
    add(_md(["dialect"] + list(ERROR_CATEGORIES), rows))
    add("")
    for sid, e in err.items():
        add(f"**Top confusions — {sid}**")
        add("")
        rows = [
            [c["gold"], c["pred"], f"{c['count']:,}"] for c in e["top_confusions"][:15]
        ]
        add(_md(["gold", "predicted", "count"], rows))
        add("")
    add("### 11.1 `-S3` Token-Level Diff (Meixian & Changting)")
    add("")
    rows = []
    for sid, d in s3["dialects"].items():
        rows.append(
            [
                sid,
                d["total_diff"],
                d["variant_diff"],
                _pct(d["variant_share"]),
                d["gold_wu_tokens"],
                d["wu_to_mo"],
                _pct(d["full"]["char_acc"]),
                _pct(d["noS3"]["char_acc"]),
                _pct(d["full"]["var_tol_acc"]),
                _pct(d["noS3"]["var_tol_acc"]),
            ]
        )
    add(
        _md(
            [
                "dialect",
                "total diff",
                "variant diff",
                "variant share",
                "gold 屋",
                "屋→無",
                "full char",
                "−S3 char",
                "full var_tol",
                "−S3 var_tol",
            ],
            rows,
        )
    )
    add("")
    add(
        "`屋 → 無` = **"
        + str(s3["dialects"]["hakka_meixian"]["wu_to_mo"])
        + "** (Meixian) and **"
        + str(s3["dialects"]["hakka_changting"]["wu_to_mo"])
        + "** (Changting); both are asserted zero."
    )
    add("")
    for sid, d in s3["dialects"].items():
        add(f"**{sid}** — top gains (full correct, −S3 wrong):")
        add("")
        add(
            _md(
                ["gold", "−S3", "full", "count"],
                [
                    [g["gold"], g["noS3"], g["full"], g["count"]]
                    for g in d["top_gains_full_vs_noS3"]
                ],
            )
        )
        add("")
        add(f"**{sid}** — top losses (full wrong, −S3 correct):")
        add("")
        add(
            _md(
                ["gold", "full", "−S3", "count"],
                [
                    [g["gold"], g["full"], g["noS3"], g["count"]]
                    for g in d["top_losses_full_vs_noS3"]
                ],
            )
        )
        add("")

    add("## 12. Reproduction")
    add("")
    add("```bash")
    add("python3 eval/full_benchmark/run_eval_v2.py")
    add("```")
    add("")
    add(
        "The script re-runs the parity and leakage gates first and aborts on any "
        "assertion failure; `results_v2.json` contains the full machine-readable output."
    )
    add("")
    return "\n".join(A)


# ===========================================================================
# Entry point
# ===========================================================================
def main() -> int:
    log("=" * 78)
    log("HEB-V v0.2.0 FULL EVALUATION (Items 1-11)")
    log("=" * 78)
    world = RE.World()
    world.load()
    world.load_essay()
    world.make_splits()

    prod_priors = world.load_priors_from_tsv()
    parity = run_parity_gate(world, prod_priors)
    require(
        parity["passed"],
        "parity_gate_passed",
        f"mismatches={parity['totals']['mismatches']}",
    )
    require(
        parity["totals"]["char_entries"] == 60_333
        and parity["totals"]["word_entries"] == 146_809,
        "parity_entry_counts",
        str(parity["totals"]),
    )

    main_priors = world.make_priors(train_split=True)
    leakage = run_leakage_gate(world, main_priors)
    require(
        leakage["leaked_test_utterances"] == 0
        and leakage["test_utterances_checked"] == 6_730
        and leakage["training_han_strings"] == 114_835,
        "leakage_gate_passed",
        str({k: leakage[k] for k in ("test_utterances_checked", "training_han_strings", "leaked_test_utterances")}),
    )

    corpus = build_corpus_meta(world, prod_priors, main_priors, parity, leakage)

    main_results, _per_utt = run_main_experiment(world, main_priors)
    ablation_wiring = run_ablation_wiring(world, main_priors)
    loso = run_loso(world, main_results)
    tongyong = run_out_of_corpus(world)
    g2p = run_g2p_probes(world, main_priors)
    functional = run_functional_audit(world, prod_priors)
    polyphone = run_polyphone(world, main_priors)
    fixed_point = run_fixed_point(world, prod_priors)
    sweep = run_sweep(world, main_priors, main_results["macro"])
    error_analysis = run_error_analysis(world, main_priors)
    s3_diff = run_s3_diff(world, main_priors)

    require(
        all(a["passed"] for a in ASSERTIONS),
        "all_assertions_passed",
        f"prior_n={len(ASSERTIONS)}",
    )
    elapsed = time.time() - T0
    results: dict[str, Any] = {
        "meta": {
            "script": str(Path(__file__).resolve()),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": round(elapsed, 3),
            "engine": "compute_weights.py v0.2.0",
            "bootstrap_B": BOOTSTRAP_B,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "systems": list(SYSTEMS),
            "pair_sources": list(PAIR_SOURCES),
            "_specs": [
                {
                    "sid": spec.sid,
                    "slug": spec.slug,
                    "source_mode": spec.source_mode,
                    "corpus_weights": dict(spec.corpus_weights),
                }
                for spec in world.specs
            ],
        },
        "corpus": corpus,
        "parity": parity,
        "leakage": leakage,
        "main": main_results,
        "ablation_wiring": ablation_wiring,
        "loso": loso,
        "tongyong": tongyong,
        "g2p": g2p,
        "functional": functional,
        "polyphone": polyphone,
        "fixed_point": fixed_point,
        "sweep": sweep,
        "error_analysis": error_analysis,
        "s3_diff": s3_diff,
        "assertions": ASSERTIONS,
    }
    results = _jsonable(results)
    RESULTS_V2_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log(f"wrote {RESULTS_V2_PATH} ({RESULTS_V2_PATH.stat().st_size:,} bytes)")
    report = build_report(results)
    REPORT_V2_PATH.write_text(report, encoding="utf-8")
    log(f"wrote {REPORT_V2_PATH} ({REPORT_V2_PATH.stat().st_size:,} bytes)")
    assert RESULTS_V2_PATH.exists() and RESULTS_V2_PATH.stat().st_size > 100_000
    assert REPORT_V2_PATH.exists() and REPORT_V2_PATH.stat().st_size > 20_000
    log(
        f"DONE in {elapsed:.1f}s — {len(ASSERTIONS)} assertions passed, "
        f"{len(report.splitlines()):,} report lines"
    )
    return 0


if __name__ == "__main__" and "--smoke" not in sys.argv:
    raise SystemExit(main())
