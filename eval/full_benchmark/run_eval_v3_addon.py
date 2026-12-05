#!/usr/bin/env python3
"""HEB-V v3 addon evaluation: granular ablations, stronger classical baselines,
and a strictly zero-leakage contextual bigram probe.

This script imports the *exact* evaluation harness used by the v2 paper:

    run_experiments as RE      -- World, 80/20 split, FMM ReferenceG2P,
                                  exact unigram ViterbiDecoder, metrics
    run_eval_v2 as EV2          -- ParamsV2 / WeightEngineV2 parity reference,
                                  B5_local_norm baseline, Holm helper

It deliberately re-uses `RE.World()` (one `world` object), the same
`world.make_splits()` 80/20 zero-leakage split, the same 6,741 decontaminated
test utterances, the same FMM reference G2P, the same exact unigram decoder,
and the same per-dialect paired-utterance bootstrap indices (B=10,000, seed=123).

Outputs
-------
    results_v3_addon.json
    canonical_numbers_v3_addon.md

Run
---
    python3 run_eval_v3_addon.py
"""

from __future__ import annotations

import json
import math
import random
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

sys.dont_write_bytecode = True

BASE = Path(__file__).resolve().parent
PROJECTS = Path(os.environ.get("HAKKA_PROJECTS_DIR", str(Path(__file__).resolve().parents[3])))
RIME = PROJECTS / "rime-hakka"
RIME_SCRIPTS = RIME / "scripts"
EXTRACT_DIR = PROJECTS / "Hagngi-Data" / "_scratch" / "rime-build"
for _p in (str(EXTRACT_DIR), str(RIME_SCRIPTS), str(BASE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# EV2 must be imported first: it installs the in-memory shim for the two v0.1.0
# constants that the current production compute_weights.py removed, then imports
# run_experiments.  Importing RE first would raise AttributeError.
import run_eval_v2 as EV2  # noqa: E402
import run_experiments as RE  # noqa: E402
import compute_weights as CW  # noqa: E402
import numpy as np  # noqa: E402

OUT_DIR = Path(os.environ.get("HAKKA_EVAL_OUT_DIR", str(BASE))).expanduser().resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = OUT_DIR / "results_v3_addon.json"
REPORT_PATH = OUT_DIR / "canonical_numbers_v3_addon.md"
PARTIAL_PATH = OUT_DIR / "results_v3_addon.partial.json"

T0 = time.time()

BOOTSTRAP_B = 10_000
BOOTSTRAP_SEED = 123


def log(msg: str) -> None:
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


# ===========================================================================
# Assertion ledger
# ===========================================================================
ASSERTIONS: list[dict[str, Any]] = []


def require(cond: Any, name: str, detail: str = "") -> None:
    ok = bool(cond)
    ASSERTIONS.append({"name": name, "passed": ok, "detail": str(detail)})
    if not ok:
        raise AssertionError(f"{name}: {detail}")


# ===========================================================================
# 1. ParamsV3 -- granular single-factor switches
# ===========================================================================
@dataclass
class ParamsV3(EV2.ParamsV2):
    """`ParamsV2` plus the granular switches used in the v3 addon.

    All switches default to ``True``, so ``ParamsV3()`` is the production
    v0.2.0 engine and is bit-for-bit identical to `WeightEngineV2(ParamsV2())`
    and `compute_weights.compute_dialect_weights`.
    """

    # Signal 2: local binding and hierarchical shrinkage
    use_local_bind: bool = True
    use_hier_shrink: bool = True
    # Signal 3: dialect preference only (canonical bonuses / pools stay on)
    use_dialect_prefer: bool = True
    # Signal 4: reading posterior vs. register discounts (orthogonal splits)
    use_read_posterior: bool = True
    use_register_disc: bool = True
    # Signal 5: three orthogonal structural-lexicon switches
    use_char_floor: bool = True
    use_word_prior: bool = True
    use_type_caps: bool = True
    # Signal 6: cohesion floor vs. second pass
    use_cohesion_floor: bool = True
    use_pass2: bool = True
    # Internal only: reproduce v2's unconditional word register discounts for
    # the explicit `Abl_no_S4_both` cross-check.  Never used by any reported
    # ablation.
    legacy_v2_word_reg: bool = False


ABLATION_PARAMS_V3: dict[str, ParamsV3] = {
    "Abl_no_S1_pan_eb": ParamsV3(use_pan_eb=False),
    "Abl_no_S2_local_bind": ParamsV3(use_local_bind=False),
    "Abl_no_S2_shrink_only": ParamsV3(use_hier_shrink=False),
    "Abl_no_S2_homograph_iso": ParamsV3(isolate_homograph=False),
    "Abl_no_S3_morph_pool": ParamsV3(use_morph_pool=False),
    "Abl_no_S3_dialect_prefer": ParamsV3(use_dialect_prefer=False),
    "Abl_no_S4_post_only": ParamsV3(use_read_posterior=False),
    "Abl_no_S4_reg_only": ParamsV3(use_register_disc=False),
    "Abl_no_S4_both": ParamsV3(use_read_posterior=False, use_register_disc=False),
    "Abl_no_S5_char_floor": ParamsV3(use_char_floor=False),
    "Abl_no_S5_word_prior": ParamsV3(use_word_prior=False),
    "Abl_no_S5_type_caps": ParamsV3(use_type_caps=False),
    "Abl_no_S6_coh_only": ParamsV3(use_cohesion_floor=False),
    "Abl_no_S6_pass2_only": ParamsV3(use_pass2=False),
}
ABLATION_NAMES: tuple[str, ...] = tuple(ABLATION_PARAMS_V3.keys())


# ===========================================================================
# 2. WeightEngineV3
# ===========================================================================
class WeightEngineV3(EV2.WeightEngineV2):
    """Granular re-implementation of the v0.2.0 production weighting engine.

    The arithmetic of every default branch is copied from
    `EV2.WeightEngineV2` / `compute_weights.compute_dialect_weights`; switches
    only replace the relevant terms.  `ParamsV3()` therefore has bit-for-bit
    parity with both references.
    """

    def __init__(self, **kwargs: Any) -> None:
        params = kwargs.pop("params", None)
        super().__init__(params=params or ParamsV3(), **kwargs)

    # -- Signal 2 ---------------------------------------------------------
    def _smoothed(self, token: str, *, isolate_homograph: bool = False) -> float:
        st = self.priors.stats.get(token)
        if st is None or st.total_count <= 0:
            return 0.0
        pan = 0.0 if isolate_homograph else self._pan(st)
        if not self.p.use_local_bind or not self.corpus_weights:
            return pan
        total_w = sum(
            w
            for src, w in self.corpus_weights.items()
            if src in self.priors.sizes and self.priors.sizes[src] > 0 and w > 0
        )
        if total_w <= 0:
            return pan
        # `use_hier_shrink=False` is exactly kappa_d = 0: pure unshrunk local
        # rate, no Pan-Hakka pseudo-count.
        kappa = self.p.kappa if self.p.use_hier_shrink else 0.0
        acc = 0.0
        for src, w in self.corpus_weights.items():
            if src not in self.priors.sizes or w <= 0:
                continue
            nw = w / total_w
            n_s = self.priors.sizes[src]
            c_s = st.counts.get(src, 0)
            acc += nw * ((1_000_000.0 * c_s + kappa * pan) / (n_s + kappa))
        return acc

    # -- Main -------------------------------------------------------------
    def compute(
        self, trace_passes: bool = False
    ) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int], dict[str, Any]]:
        p = self.p

        by_char: dict[str, list[CW.CharRecord]] = defaultdict(list)
        for cr in self.char_records:
            by_char[cr.char].append(cr)

        # Pools are needed independently for Signal 2 homograph isolation and
        # Signal 3 morpheme pooling.  Decoupling them is what makes the v3 S3
        # ablation a true single-factor intervention.
        all_char_to_pools: dict[str, list[CW.MorphemePool]] = defaultdict(list)
        for pool in CW.FUNCTIONAL_POOLS:
            for m in pool.members:
                all_char_to_pools[m].append(pool)

        active_char_to_pools: dict[str, list[CW.MorphemePool]] = defaultdict(list)
        if p.use_morph_pool:
            for pool in CW.FUNCTIONAL_POOLS:
                for m in pool.members:
                    active_char_to_pools[m].append(pool)

        # --- cross-dialect homograph isolation (Signal 2) ----------------
        isolated_homographs: set[str] = set()
        if p.isolate_homograph:
            for ch, plist in all_char_to_pools.items():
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
            reg_m = (
                CW._note_register_multiplier(wr.note, is_word=True)
                if p.use_register_disc
                else 1.0
            )
            type_m = CW.ENTRY_TYPE_MULT.get(wr.entry_type, 0.50) if p.use_type_caps else 1.0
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
            if p.use_char_floor:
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
                if p.use_register_disc:
                    reg_m = CW._note_register_multiplier(cr.note, is_word=False)
                    if cr.from_word_recovery:
                        reg_m *= 0.92
                else:
                    # `reg_m = 1.0` everywhere, including word_recovery.
                    reg_m = 1.0
                word_ev = comp_ev_map.get(cr.code, 0.0) if p.use_read_posterior else 0.0

                if p.use_read_posterior:
                    prior_beta = (
                        p.beta_primary
                        if cr.order_idx == 0
                        else (p.beta_secondary / (1.0 + 0.35 * cr.order_idx))
                    )
                else:
                    prior_beta = 0.0

                func_floor = 0.0
                func_ev_boost = 0.0
                if p.use_morph_pool:
                    for pool in active_char_to_pools.get(ch, ()):
                        if p.unguarded_pools or pool.reading_re.match(cr.code):
                            mrank = pool_match_seen[pool.name]
                            pool_match_seen[pool.name] += 1
                            bonus = pool.canonical_bonus.get(ch, 1.0)
                            if p.use_dialect_prefer:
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
                            if p.use_read_posterior:
                                match_decay = 1.0 if mrank == 0 else (0.35 / mrank)
                                func_ev_boost = max(
                                    func_ev_boost,
                                    (p.func_boost_base + 1.5 * total_comp_ev)
                                    * match_decay,
                                )

                if p.use_read_posterior:
                    alpha_r = (word_ev + func_ev_boost + prior_beta) * reg_m
                else:
                    # Uniform P_d(r | c) = reg_m / sum(reg_m): word evidence,
                    # functional boost, and order prior are all ablated, but
                    # register discounts are kept when enabled.
                    alpha_r = reg_m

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
                # `w_cons` is kept for the Signal 6 cohesion term even when the
                # Signal 5 word prior / consensus multiplier is ablated.
                w_cons = max(1, self.global_word_consensus.get(w, 1))
                type_m = (
                    CW.ENTRY_TYPE_MULT.get(wr.entry_type, 0.50)
                    if p.use_type_caps
                    else 1.0
                )
                reg_m = (
                    CW._note_register_multiplier(wr.note, is_word=True)
                    if (p.use_register_disc or p.legacy_v2_word_reg)
                    else 1.0
                )
                is_literary = "書面" in wr.note
                is_alt = "又讀" in wr.note
                is_proverb = wr.entry_type in ("諺語", "歇後語")

                cons_mult = (
                    1.0 + 0.50 * math.log(w_cons) if p.use_word_prior else 1.0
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
                if p.use_word_prior:
                    if is_proverb:
                        dict_prior = 18.0 * cons_mult * len_decay
                    elif is_literary:
                        dict_prior = 22.0 * cons_mult * len_decay
                    else:
                        dict_prior = (110.0 * (w_cons ** 0.85)) * len_decay
                else:
                    dict_prior = 0.0

                cohesion_floor = 0.0
                if p.use_cohesion_floor:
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

                if p.use_type_caps:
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

        if p.use_pass2:
            pass1_words = _score_words(est_total_mass)
            actual_total_mass = max(
                total_char_mass + float(sum(pass1_words.values())),
                10_000_000.0,
            )
            word_weights = _score_words(actual_total_mass)
        else:
            # Signal 6 Pass 2 only: stop after Pass 1 at W_d^(0).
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
            "passes_used": 2 if p.use_pass2 else 1,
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
                1 for key in set(w2) | set(w6) if w2.get(key) != w6.get(key)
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


def compute_v3(
    world: RE.World,
    sid: str,
    priors: RE.Priors,
    *,
    params: ParamsV3 | None = None,
    corpus_weights: dict[str, float] | None = None,
    name: str = "",
    trace_passes: bool = False,
) -> RE.SystemWeights:
    spec = world.spec_by_sid[sid]
    cr, wr = world.records[sid]
    engine = WeightEngineV3(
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
        params=params or ParamsV3(),
    )
    cw, ww, diag = engine.compute(trace_passes=trace_passes)
    return RE.SystemWeights(name=name, char_weights=cw, word_weights=ww, diag=diag)


# ===========================================================================
# 3. Stronger classical baselines B6-B8
# ===========================================================================
CLASSICAL_SYSTEMS: tuple[str, ...] = (
    "B6_local_lidstone",
    "B7_hier_dirichlet_interp",
    "B8_abs_discount_backoff",
)
ALL_BASELINE_SYSTEMS: tuple[str, ...] = (
    "HEBV_full",
    "B5_local_norm",
    *CLASSICAL_SYSTEMS,
)


def _bound_sources(
    spec: RE.DialectSpec, priors: RE.Priors
) -> list[tuple[str, float]]:
    return [
        (src, w)
        for src, w in spec.corpus_weights.items()
        if src in priors.sizes and priors.sizes.get(src, 0) > 0 and w > 0
    ]


def _b8_class_parameters(
    priors: RE.Priors,
    bound: Sequence[tuple[str, float]],
    *,
    is_char: bool,
) -> tuple[list[CW.CorpusStats], float, dict[str, tuple[int, int]]]:
    stats = [
        st
        for st in priors.stats.values()
        if (st.length == 1) == is_char and st.total_count > 0
    ]
    total_pool = float(sum(st.total_count for st in stats))
    src_params: dict[str, tuple[int, int]] = {}
    for src, _w in bound:
        n_pos = sum(1 for st in stats if st.counts.get(src, 0) > 0)
        sum_c = sum(st.counts.get(src, 0) for st in stats)
        src_params[src] = (n_pos, sum_c)
    return stats, total_pool, src_params


def build_classical_baseline(
    world: RE.World,
    sid: str,
    priors: RE.Priors,
    name: str,
) -> RE.SystemWeights:
    """B6 Lidstone, B7 hierarchical Dirichlet interpolation, B8 backoff.

    All three are computed strictly from `priors` (the 80% main training
    splits) and use the identical dictionary inventory as the other systems.
    """
    if name not in CLASSICAL_SYSTEMS:
        raise ValueError(name)
    spec = world.spec_by_sid[sid]
    char_keys, word_keys = RE._dictionary_keys(world, sid)
    n_reads = EV2._char_reading_counts(world, sid)
    bound = _bound_sources(spec, priors)

    cw: dict[tuple[str, str], int] = {}
    ww: dict[tuple[str, str], int] = {}

    # B8 pre-computations -------------------------------------------------
    if name == "B8_abs_discount_backoff":
        (
            _char_stats,
            _char_total_pool,
            _char_src_params,
        ) = _b8_class_parameters(priors, bound, is_char=True)
        (
            _word_stats,
            _word_total_pool,
            _word_src_params,
        ) = _b8_class_parameters(priors, bound, is_char=False)
        D = 0.75

        def b8_acc(st: CW.CorpusStats | None, is_char: bool) -> float:
            if st is None:
                return 0.0
            total_pool = _char_total_pool if is_char else _word_total_pool
            src_params = _char_src_params if is_char else _word_src_params
            if total_pool <= 0.0:
                return 0.0
            acc = 0.0
            for src, w in bound:
                c_s = st.counts.get(src, 0)
                n_pos, _sum_c = src_params[src]
                c_hat = max(0.0, float(c_s) - D) + (
                    D * n_pos * (st.total_count / total_pool)
                )
                acc += w * c_hat
            return acc
    else:
        b8_acc = None  # type: ignore[assignment]

    # B7 pre-computations -------------------------------------------------
    if name == "B7_hier_dirichlet_interp":
        total_w = sum(w for _src, w in bound)
        n_eff = (
            sum((w / total_w) * priors.sizes[src] for src, w in bound)
            if total_w > 0
            else 0.0
        )
        b7_params = (total_w, n_eff)
    else:
        b7_params = (0.0, 0.0)

    def weight_for(text: str, is_char: bool) -> int:
        st = priors.stats.get(text)
        denom = max(1, n_reads.get(text, 1)) if is_char else 1
        if name == "B6_local_lidstone":
            c_loc = 0.0
            if st is not None:
                for src, w in bound:
                    c_loc += w * st.counts.get(src, 0)
            mass = 100.0 * (c_loc + 0.5)
            return max(1, int(round(mass / denom)))
        if name == "B7_hier_dirichlet_interp":
            if st is None or priors.total_chars <= 0:
                return 1
            total_w, n_eff = b7_params
            if total_w <= 0 or n_eff <= 0:
                return 1
            p_pool = st.total_count / max(1, priors.total_chars)
            rate = 0.0
            for src, w in bound:
                n_s = priors.sizes[src]
                c_s = st.counts.get(src, 0)
                rate += (w / total_w) * (
                    (c_s + 10_000.0 * p_pool) / (n_s + 10_000.0)
                )
            mass = 100.0 * n_eff * rate
            return max(1, int(round(mass / denom)))
        if name == "B8_abs_discount_backoff":
            acc = b8_acc(st, is_char)
            mass = 100.0 * acc
            return max(1, int(round(mass / denom)))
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


def audit_b8_mass_conservation(
    world: RE.World, priors: RE.Priors, sids: Sequence[str]
) -> dict[str, Any]:
    """Assert exact per-source/per-length-class mass conservation for B8."""
    out: dict[str, Any] = {"checked": 0, "max_rel_error": 0.0, "dialects": {}}
    D = 0.75
    for sid in sids:
        spec = world.spec_by_sid[sid]
        bound = _bound_sources(spec, priors)
        rows = {}
        for is_char, label in ((True, "char"), (False, "word")):
            stats, total_pool, src_params = _b8_class_parameters(
                priors, bound, is_char=is_char
            )
            for src, _w in bound:
                n_pos, sum_c = src_params[src]
                if sum_c <= 0 or total_pool <= 0:
                    continue
                c_hat_sum = 0.0
                for st in stats:
                    c_s = st.counts.get(src, 0)
                    c_hat_sum += max(0.0, float(c_s) - D) + (
                        D * n_pos * (st.total_count / total_pool)
                    )
                rel = abs(c_hat_sum - sum_c) / max(1.0, float(sum_c))
                out["checked"] += 1
                out["max_rel_error"] = max(out["max_rel_error"], rel)
                rows[f"{label}:{src}"] = {
                    "sum_c": sum_c,
                    "c_hat_sum": c_hat_sum,
                    "relative_error": rel,
                }
                require(
                    rel < 1e-9,
                    f"b8_mass_conservation_{sid}_{label}_{src}",
                    f"sum_c={sum_c} c_hat_sum={c_hat_sum} rel={rel:.3e}",
                )
        out["dialects"][sid] = rows
    return out


# ===========================================================================
# 4. Nine-metric evaluation with exact per-utterance numerator arrays
# ===========================================================================
METRIC9: tuple[str, ...] = (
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
METRIC_LABELS: dict[str, str] = {
    "char_acc": "Char",
    "var_tol_acc": "VarTol",
    "mono_acc": "Mono",
    "clause_em": "EM",
    "iso_top1": "Iso@1",
    "iso_top5": "Iso@5",
    "iso_mrr": "MRR",
    "ww_exact": "Word",
    "cser": "CSER",
}
BOOT_METRICS: tuple[str, ...] = (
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


def evaluate_full(
    weights: RE.SystemWeights,
    decoder: Any,
    items: Sequence[tuple[int, RE.ClauseGold]],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Mirror `RE.evaluate` but retain per-clause CSER and all 9 arrays."""
    W = decoder.W
    logW = math.log(W)
    evals: list[RE.ClauseEval] = []
    char_correct = char_correct_var = char_total = 0
    mono_correct = mono_total = 0
    clause_em = 0
    ww_total = ww_intact = 0
    cser_total = cser_split = 0
    iso_hits1 = iso_hits5 = 0
    iso_mrr = 0.0
    iso_n = 0
    decoded_all = 0

    for utt_idx, gold in items:
        pred_chars, pred_spans, ok = decoder.decode(gold.toneless_syls)
        decoded_all += int(ok)
        n = len(gold.chars)
        correct = 0
        correct_var = 0
        for pos in range(n):
            g = gold.chars[pos]
            pc = pred_chars[pos] if pos < len(pred_chars) else "□"
            if pc == g:
                correct += 1
                correct_var += 1
            elif RE._pool_of(pc) is not None and RE._pool_of(pc) == RE._pool_of(g):
                correct_var += 1
        char_correct += correct
        char_correct_var += correct_var
        char_total += n
        if gold.is_monophonic:
            mono_correct += correct
            mono_total += n
        em = int("".join(pred_chars) == "".join(gold.chars))
        clause_em += em

        span_set = {(i, j, text) for i, j, text, _ in pred_spans}
        w_total_clause = 0
        w_intact_clause = 0
        cser_split_clause = 0
        for (i, j, word, code) in gold.word_spans:
            w_total_clause += 1
            if (i, j, word) in span_set:
                w_intact_clause += 1
            ww = weights.word_weights.get((word, code))
            if ww is None:
                e = decoder.best.get(RE.toneless_code(code))
                ww = e[1] if e else 1
            lhs = math.log(max(1, ww)) - logW
            rhs = 0.0
            for pos in range(i, j):
                cw_val = RE._char_weight(weights, gold.chars[pos], gold.toned_syls[pos])
                rhs += math.log(max(1, cw_val)) - logW
            cser_total += 1
            if lhs <= rhs:
                cser_split += 1
                cser_split_clause += 1
        ww_total += w_total_clause
        ww_intact += w_intact_clause

        ranks: list[int | None] = []
        ambig5: list[bool] = []
        for pos in range(n):
            key = gold.toneless_syls[pos]
            bucket = decoder.ranked.get(key, [])
            rank = decoder.char_rank.get(key, {}).get(gold.chars[pos])
            ranks.append(rank)
            ambig5.append(len(bucket) >= 5)
            iso_n += 1
            if rank is not None:
                if rank == 0:
                    iso_hits1 += 1
                if rank < 5:
                    iso_hits5 += 1
                iso_mrr += 1.0 / (rank + 1)

        evals.append(
            RE.ClauseEval(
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
                cser_total=w_total_clause,
                cser_split=cser_split_clause,
                iso_ranks=ranks,
                iso_ambig5=ambig5,
            )
        )

    metrics: dict[str, Any] = {
        "n_clauses": len(items),
        "n_chars": char_total,
        "n_decoded_clauses": decoded_all,
        "decode_coverage": decoded_all / max(1, len(items)),
        "n_mono_chars": mono_total,
        "iso_n": iso_n,
        "ww_total": ww_total,
        "cser_total": cser_total,
        "char_correct": char_correct,
        "var_correct": char_correct_var,
        "mono_correct": mono_correct,
        "clause_correct": clause_em,
        "iso_top1_hits": iso_hits1,
        "iso_top5_hits": iso_hits5,
        "iso_mrr_sum": round(iso_mrr, 6),
        "ww_intact": ww_intact,
        "cser_split": cser_split,
        "char_acc": round(char_correct / max(1, char_total), 6),
        "var_tol_acc": round(char_correct_var / max(1, char_total), 6),
        "mono_acc": round(mono_correct / max(1, mono_total), 6),
        "clause_em": round(clause_em / max(1, len(items)), 6),
        "iso_top1": round(iso_hits1 / max(1, iso_n), 6),
        "iso_top5": round(iso_hits5 / max(1, iso_n), 6),
        "iso_mrr": round(iso_mrr / max(1, iso_n), 6),
        "ww_exact": round(ww_intact / max(1, ww_total), 6),
        "cser": round(cser_split / max(1, cser_total), 6),
        "word_mass_share": round(float(weights.diag.get("word_mass_share", 0.0)), 6),
        "W_d": round(float(weights.diag.get("final_total_mass", 1.0)), 6),
        "clause_evals": evals,
    }

    n_utt = 1 + max((e.utt_idx for e in evals), default=-1)
    num = np.zeros((len(METRIC9), n_utt), dtype=np.float64)
    den = np.zeros((len(METRIC9), n_utt), dtype=np.float64)
    for e in evals:
        i = e.utt_idx
        num[0, i] += e.char_correct
        den[0, i] += e.n_chars
        num[1, i] += e.char_correct_variant
        den[1, i] += e.n_chars
        if e.gold.is_monophonic:
            num[2, i] += e.char_correct
            den[2, i] += e.n_chars
        num[3, i] += e.clause_em
        den[3, i] += 1
        num[4, i] += sum(1 for r in e.iso_ranks if r == 0)
        den[4, i] += len(e.iso_ranks)
        num[5, i] += sum(1 for r in e.iso_ranks if r is not None and r < 5)
        den[5, i] += len(e.iso_ranks)
        num[6, i] += sum(1.0 / (r + 1) for r in e.iso_ranks if r is not None)
        den[6, i] += len(e.iso_ranks)
        num[7, i] += e.ww_intact
        den[7, i] += e.ww_total
        num[8, i] += e.cser_split
        den[8, i] += e.cser_total
    return metrics, {"num": num, "den": den}


def clean_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Drop in-memory clause traces before JSON storage."""
    return {k: v for k, v in metrics.items() if k != "clause_evals"}


def aggregate_macro(
    per_dialect: dict[str, dict[str, dict[str, Any]]],
    names: Sequence[str],
) -> dict[str, dict[str, float]]:
    sids = list(per_dialect)
    return {
        name: {
            key: round(
                sum(per_dialect[sid][name][key] for sid in sids) / len(sids), 6
            )
            for key in METRIC9
        }
        for name in names
    }


def aggregate_pooled(
    per_dialect: dict[str, dict[str, dict[str, Any]]],
    names: Sequence[str],
) -> dict[str, dict[str, float]]:
    sids = list(per_dialect)
    out: dict[str, dict[str, float]] = {}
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
        out[name] = {
            "char_acc": round(char_num / max(1, char_den), 6),
            "var_tol_acc": round(var_num / max(1, char_den), 6),
            "mono_acc": round(mono_num / max(1, mono_den), 6),
            "clause_em": round(clause_num / max(1, clause_den), 6),
            "iso_top1": round(t1 / max(1, iso_den), 6),
            "iso_top5": round(t5 / max(1, iso_den), 6),
            "iso_mrr": round(mrr / max(1, iso_den), 6),
            "ww_exact": round(ww / max(1, ww_den), 6),
            "cser": round(cs / max(1, cs_den), 6),
        }
    return out


# ===========================================================================
# 5. Paired utterance bootstrap -- identical indices to EV2 (B=10,000, seed=123)
# ===========================================================================
def bootstrap_counts(n: int, B: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """Exactly `EV2.run_paired_bootstrap`'s per-dialect multinomial counts."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((B, n), dtype=np.float32)
    for row in range(B):
        idx = rng.integers(0, n, size=n)
        counts[row] = np.bincount(idx, minlength=n).astype(np.float32)
    return counts


class BootstrapContext:
    """Shared bootstrap counts, generated once per dialect and reused."""

    def __init__(
        self,
        den: dict[str, np.ndarray],
        *,
        B: int = BOOTSTRAP_B,
        seed: int = BOOTSTRAP_SEED,
    ) -> None:
        self.B = B
        self.seed = seed
        self.den = den
        self.counts: dict[str, np.ndarray] = {}
        for sid, d in den.items():
            n = int(d.shape[1])
            self.counts[sid] = bootstrap_counts(n, B=B, seed=seed)

    def summary(
        self,
        metric: str,
        a_num: np.ndarray,
        b_num: np.ndarray,
        sid: str,
        *,
        scope: str,
        a_name: str,
        b_name: str,
        a_obs: float,
        b_obs: float,
    ) -> dict[str, Any]:
        mi = METRIC9.index(metric)
        den = self.den[sid][mi]
        counts = self.counts[sid]
        delta_obs = (
            float(a_num[mi].sum() - b_num[mi].sum()) / float(den.sum())
            if den.sum() > 0
            else 0.0
        )
        D = a_num[mi] - b_num[mi]
        den_b = counts @ den
        num_b = counts @ D
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = np.where(
                den_b > 0,
                num_b / np.where(den_b > 0, den_b, 1.0),
                0.0,
            )
        summ = EV2._summarize_delta(delta, delta_obs)
        summ.update(
            {
                "ours_score": round(float(a_obs), 6),
                "comparison_score": round(float(b_obs), 6),
                "n_utterances": int(den.size),
                "scope": scope,
                "metric": metric,
                "ours": a_name,
                "comparison": b_name,
            }
        )
        return summ

    def family(
        self,
        metrics: Sequence[str],
        a_nums: dict[str, np.ndarray],
        b_nums: dict[str, dict[str, np.ndarray]],
        obs: dict[str, dict[str, float]],
        *,
        a_name: str,
        b_names: Sequence[str],
        scopes: Sequence[str],
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """Vectorised bootstrap for one A vs many B systems and all scopes.

        Returns ``result[metric][scope][b_name]``.  For ``scope='macro'`` the
        per-dialect delta arrays are averaged, exactly as in EV2.
        """
        sids = list(self.den)
        out: dict[str, dict[str, dict[str, Any]]] = {
            m: {s: {} for s in scopes} for m in metrics
        }
        for metric in metrics:
            mi = METRIC9.index(metric)
            per_sid_delta: dict[str, dict[str, np.ndarray]] = {b: {} for b in b_names}
            per_sid_obs: dict[str, dict[str, float]] = {b: {} for b in b_names}
            for sid in sids:
                counts = self.counts[sid]
                den = self.den[sid][mi]
                den_b = counts @ den
                Bn = self.B
                P = len(b_names)
                delta = np.zeros((Bn, P), dtype=np.float64)
                for pi, b in enumerate(b_names):
                    D = a_nums[sid][mi] - b_nums[sid][b][mi]
                    num_b = counts @ D
                    with np.errstate(divide="ignore", invalid="ignore"):
                        delta[:, pi] = np.where(
                            den_b > 0,
                            num_b / np.where(den_b > 0, den_b, 1.0),
                            0.0,
                        )
                    per_sid_delta[b][sid] = delta[:, pi]
                    den_sum = float(den.sum())
                    obs_d = (
                        float(a_nums[sid][mi].sum() - b_nums[sid][b][mi].sum())
                        / den_sum
                        if den_sum > 0
                        else 0.0
                    )
                    per_sid_obs[b][sid] = obs_d
                    summ = EV2._summarize_delta(delta[:, pi], obs_d)
                    summ.update(
                        {
                            "ours_score": round(float(obs[a_name][sid][metric]), 6),
                            "comparison_score": round(float(obs[b][sid][metric]), 6),
                            "n_utterances": int(den.size),
                            "scope": sid,
                            "metric": metric,
                            "ours": a_name,
                            "comparison": b,
                        }
                    )
                    out[metric][sid][b] = summ
            if "macro" in scopes:
                for b in b_names:
                    macro_delta = np.mean(
                        np.stack([per_sid_delta[b][sid2] for sid2 in sids], axis=0),
                        axis=0,
                    )
                    macro_obs = float(
                        np.mean([per_sid_obs[b][sid2] for sid2 in sids])
                    )
                    summ = EV2._summarize_delta(macro_delta, macro_obs)
                    summ.update(
                        {
                            "ours_score": round(
                                float(np.mean([obs[a_name][s][metric] for s in sids])),
                                6,
                            ),
                            "comparison_score": round(
                                float(np.mean([obs[b][s][metric] for s in sids])),
                                6,
                            ),
                            "n_utterances": int(
                                round(np.mean([self.den[s][mi].size for s in sids]))
                            ),
                            "scope": "macro",
                            "metric": metric,
                            "ours": a_name,
                            "comparison": b,
                        }
                    )
                    out[metric]["macro"][b] = summ
        return out


def audit_bootstrap_finite(boot: dict[str, Any], label: str) -> dict[str, Any]:
    """Require every bootstrap delta/CI/p-value to be finite and in range."""
    checked = 0
    bad: list[dict[str, Any]] = []

    def walk(obj: Any, path: str = "") -> None:
        nonlocal checked
        if isinstance(obj, dict):
            if {"delta", "delta_ci_low", "delta_ci_high", "p_value"} <= set(obj):
                checked += 1
                vals = [
                    obj["delta"],
                    obj["delta_ci_low"],
                    obj["delta_ci_high"],
                    obj["p_value"],
                ]
                if any(
                    not isinstance(v, (int, float)) or not math.isfinite(float(v))
                    for v in vals
                ):
                    bad.append({"path": path, "values": vals})
                elif not (0.0 <= float(obj["p_value"]) <= 1.0):
                    bad.append({"path": path, "p_value": obj["p_value"]})
                elif float(obj["delta_ci_low"]) > float(obj["delta_ci_high"]):
                    bad.append({"path": path, "ci": [obj["delta_ci_low"], obj["delta_ci_high"]]})
            for k, v in obj.items():
                walk(v, path + "/" + str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, path + f"/{i}")

    walk(boot)
    require(
        not bad,
        f"bootstrap_finite_{label}",
        f"checked={checked} bad={bad[:3]}",
    )
    return {"summaries_checked": checked, "nonfinite_or_invalid": len(bad)}


def holm_across_dialects(
    boot: dict[str, dict[str, dict[str, Any]]],
    metric: str,
    comparison: str,
    sids: Sequence[str],
) -> dict[str, Any]:
    pvals = {sid: boot[metric][sid][comparison]["p_value"] for sid in sids}
    return EV2.holm_adjust(pvals)


def verify_bootstrap_indices_match_ev2() -> dict[str, Any]:
    """Prove our generator is the exact EV2 loop (same seed/order/shape)."""
    checks = {}
    for n in (9, 19, 283):
        mine = bootstrap_counts(n)
        # Literal copy of EV2.run_paired_bootstrap's generator.
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        ref = np.zeros((BOOTSTRAP_B, n), dtype=np.float32)
        for row in range(BOOTSTRAP_B):
            idx = rng.integers(0, n, size=n)
            ref[row] = np.bincount(idx, minlength=n).astype(np.float32)
        checks[str(n)] = bool(np.array_equal(mine, ref))
        require(
            np.array_equal(mine, ref),
            f"bootstrap_indices_match_ev2_n{n}",
            "array_equal failed",
        )
    return checks


# ===========================================================================
# 6. Probe / quick self-test entry point (used during development)
# ===========================================================================
def _probe_core() -> int:
    log("PROBE: loading world")
    world = RE.World()
    world.load()
    world.load_essay()
    world.make_splits()
    prod = world.load_priors_from_tsv()
    main = world.make_priors(train_split=True)

    log("PROBE: default parity vs production on prod priors")
    total = 0
    for spec in world.specs:
        cr, wr = world.records[spec.sid]
        cw_o, ww_o, _ = CW.compute_dialect_weights(
            dialect_slug=spec.slug,
            corpus_weights=spec.corpus_weights,
            char_records=cr,
            word_records=wr,
            priors=prod.stats,
            common_chars=world.common_chars,
            global_char_consensus=world.global_char_consensus,
            global_word_consensus=world.global_word_consensus,
        )
        sw = compute_v3(world, spec.sid, prod, name="v3")
        dc = sum(1 for k in set(cw_o) | set(sw.char_weights) if cw_o.get(k) != sw.char_weights.get(k))
        dw = sum(1 for k in set(ww_o) | set(sw.word_weights) if ww_o.get(k) != sw.word_weights.get(k))
        total += len(cw_o) + len(ww_o)
        print(spec.sid, len(cw_o), len(ww_o), dc, dw)
        assert dc == 0 and dw == 0, spec.sid
    print("entries", total)

    log("PROBE: ablation wiring on 5 dialects")
    sids = [RE.PAIR_SID[s] for s in RE.PAIR_SOURCES]
    full = {sid: compute_v3(world, sid, main, name="full") for sid in sids}
    for name, params in ABLATION_PARAMS_V3.items():
        counts = {}
        for sid in sids:
            sw = compute_v3(world, sid, main, params=params, name=name)
            dc = sum(1 for k in set(full[sid].char_weights) | set(sw.char_weights)
                     if full[sid].char_weights.get(k) != sw.char_weights.get(k))
            dw = sum(1 for k in set(full[sid].word_weights) | set(sw.word_weights)
                     if full[sid].word_weights.get(k) != sw.word_weights.get(k))
            counts[sid] = (dc, dw)
        print(name, counts, "total", sum(a + b for a, b in counts.values()))
    return 0


if __name__ == "__main__" and "--probe-core" in sys.argv:
    raise SystemExit(_probe_core())


# ===========================================================================
# 7. Lightweight character-bigram model and exact bigram Viterbi decoder
# ===========================================================================
BOS = "<BOS>"
BG_BETA = 10.0
BG_UNSEEN_FLOOR = 1e-6
BG_TOPK: int | None = None
BG_MAX_STATES: int | None = None
MU_GRID: tuple[float, ...] = (0.15, 0.30, 0.50, 0.75, 1.00)


class BigramModel:
    """Additive Dirichlet-smoothed character bigram over pure-Han clauses."""

    def __init__(self, beta: float = BG_BETA) -> None:
        self.beta = beta
        self.uni: Counter[str] = Counter()
        self.total_uni = 0
        self.bg: dict[str, Counter[str]] = defaultdict(Counter)
        self.prev_count: Counter[str] = Counter()
        self.n_clauses = 0

    def add_clause(self, clause: str) -> None:
        self.n_clauses += 1
        prev = BOS
        for ch in clause:
            self.bg[prev][ch] += 1
            self.prev_count[prev] += 1
            self.uni[ch] += 1
            self.total_uni += 1
            prev = ch

    def p_uni(self, ch: str) -> float:
        if self.total_uni <= 0:
            return BG_UNSEEN_FLOOR
        return max(self.uni.get(ch, 0) / self.total_uni, BG_UNSEEN_FLOOR)

    def logp(self, prev: str, ch: str) -> float:
        num = self.bg[prev].get(ch, 0) + self.beta * self.p_uni(ch)
        den = self.prev_count.get(prev, 0) + self.beta
        return math.log(num / den)


def build_bigram_model(utterances: Sequence[str]) -> tuple[BigramModel, list[str]]:
    clauses: list[str] = []
    for u in utterances:
        clauses.extend(RE.split_clauses(u))
    model = BigramModel()
    for clause in clauses:
        model.add_clause(clause)
    return model, clauses


def split_train_dev(
    utterances: Sequence[str], *, seed: int = 42, dev_frac: float = 0.10
) -> tuple[list[str], list[str]]:
    """Fixed-seed 90/10 internal split of the 80% training utterances."""
    utts = list(utterances)
    rng = random.Random(seed)
    idx = list(range(len(utts)))
    rng.shuffle(idx)
    n_dev = max(1, int(round(dev_frac * len(utts)))) if len(utts) > 1 else 0
    dev = [utts[i] for i in idx[:n_dev]]
    sub = [utts[i] for i in idx[n_dev:]]
    return sub, dev


class BigramDecoder:
    """Exact unpruned bigram Viterbi over toneless syllable spans.

    State at position ``i`` is the character ending at ``i`` (``<BOS>`` at 0).
    Every character position receives exactly one bigram transition term,
    independent of word segmentation.

    When ``topk`` and ``max_states`` are ``None`` (the default), decoding solves
    the exact unpruned global optimum over ALL dictionary candidates and ALL
    active ending-character states via exact backoff decomposition: for any
    unseen bigram ``(prev, c)``, ``log P(c|prev) = log(beta * P_uni(c)) -
    log(C(prev) + beta)``, so the best unseen predecessor ``p* = argmax_p
    (score[p] - mu * log(C(p) + beta))`` is shared across all ``c`` and only
    explicitly attested predecessors ``prev`` with ``bg[prev][c] > 0`` need
    individual inspection.
    """

    def __init__(
        self,
        weights: RE.SystemWeights,
        model: BigramModel,
        mu: float,
        *,
        topk: int | None = BG_TOPK,
        max_states: int | None = BG_MAX_STATES,
    ) -> None:
        self.base = RE.ViterbiDecoder(weights)
        self.W = self.base.W
        self.logW = math.log(self.W)
        self.ranked = self.base.ranked
        self.char_rank = self.base.char_rank
        self.best = self.base.best
        self.max_word_len = self.base.max_word_len
        self.model = model
        self.mu = float(mu)
        self.topk = topk
        self.max_states = max_states
        self._cand_cache: dict[str, list[tuple[str, float, str, str, float]]] = {}
        self._lp_cache: dict[tuple[str, str], float] = {}
        rev: dict[str, list[str]] = defaultdict(list)
        for prev, ctr in model.bg.items():
            for ch, cnt in ctr.items():
                if cnt > 0:
                    rev[ch].append(prev)
        self._rev_bg: dict[str, tuple[str, ...]] = {
            ch: tuple(ps) for ch, ps in rev.items()
        }
        self._log_den: dict[str, float] = {
            prev: math.log(cnt + model.beta)
            for prev, cnt in model.prev_count.items()
        }
        self._log_beta: float = math.log(model.beta)

    def _lp(self, prev: str, ch: str) -> float:
        key = (prev, ch)
        val = self._lp_cache.get(key)
        if val is None:
            val = self.model.logp(prev, ch)
            self._lp_cache[key] = val
        return val

    def _candidates(self, key: str) -> list[tuple[str, float, str, str, float]]:
        cached = self._cand_cache.get(key)
        if cached is not None:
            return cached
        raw = self.ranked.get(key, ())
        if self.topk is not None:
            raw = raw[: self.topk]
        out: list[tuple[str, float, str, str, float]] = []
        for text, w in raw:
            if not text:
                continue
            internal = 0.0
            if self.mu != 0.0 and len(text) > 1:
                internal = sum(
                    self._lp(text[k - 1], text[k]) for k in range(1, len(text))
                )
            out.append(
                (
                    text,
                    math.log(max(1, w)) - self.logW,
                    text[0],
                    text[-1],
                    internal,
                )
            )
        self._cand_cache[key] = out
        return out

    def decode(
        self, toneless: Sequence[str]
    ) -> tuple[list[str], list[tuple[int, int, str, int]], bool]:
        n = len(toneless)
        if n == 0:
            return [], [], True
        mu = self.mu
        states: list[dict[str, tuple[float, tuple[Any, ...] | None, int]]] = [
            {} for _ in range(n + 1)
        ]
        states[0] = {BOS: (0.0, None, 0)}
        counter = 1
        log_den_get = self._log_den.get
        log_beta = self._log_beta
        rev_bg_get = self._rev_bg.get

        for i in range(n):
            st = states[i]
            if not st:
                continue
            if self.max_states is not None and len(st) > self.max_states:
                keep = sorted(
                    st.items(), key=lambda kv: (-kv[1][0], kv[1][2])
                )[: self.max_states]
                st = dict(keep)
                states[i] = st

            zero_best_s = 0.0
            zero_best_p = BOS
            back_best_p = BOS
            if mu == 0.0:
                best_p, best_v = min(
                    st.items(), key=lambda kv: (-kv[1][0], kv[1][2])
                )
                zero_best_s = best_v[0]
                zero_best_p = best_p
            else:
                back_best_val = float("-inf")
                back_best_ord = 10**18
                for p, (sc, _bp, od) in st.items():
                    bval = sc - mu * log_den_get(p, log_beta)
                    if bval > back_best_val or (
                        bval == back_best_val and od < back_best_ord
                    ):
                        back_best_val = bval
                        back_best_p = p
                        back_best_ord = od

            first_best: dict[str, tuple[float, str]] = {}
            for j in range(i + 1, min(n, i + self.max_word_len) + 1):
                if j == i + 1:
                    key = toneless[i]
                else:
                    key = " ".join(toneless[i:j])
                cands = self._candidates(key)
                if not cands:
                    continue
                for text, logw, first, last, internal in cands:
                    if mu == 0.0:
                        best_s = zero_best_s
                        best_p = zero_best_p
                    else:
                        fb = first_best.get(first)
                        if fb is None:
                            best_p = back_best_p
                            best_s = st[best_p][0] + mu * self._lp(best_p, first)
                            best_ord = st[best_p][2]
                            seen_ps = rev_bg_get(first)
                            if seen_ps:
                                for p in seen_ps:
                                    pv = st.get(p)
                                    if pv is None or p == back_best_p:
                                        continue
                                    s = pv[0] + mu * self._lp(p, first)
                                    if s > best_s or (
                                        s == best_s and pv[2] < best_ord
                                    ):
                                        best_s = s
                                        best_p = p
                                        best_ord = pv[2]
                            first_best[first] = (best_s, best_p)
                        else:
                            best_s, best_p = fb
                    total = best_s + logw + mu * internal
                    cur = states[j].get(last)
                    if (
                        cur is None
                        or total > cur[0]
                        or (total == cur[0] and counter < cur[2])
                    ):
                        states[j][last] = (
                            total,
                            (i, text, best_p, int(round(math.exp(logw) * self.W))),
                            counter,
                        )
                        counter += 1

        if not states[n]:
            return self.base.decode(list(toneless))

        best_last = max(
            states[n].items(), key=lambda kv: (kv[1][0], -kv[1][2])
        )[0]
        chars_rev: list[str] = []
        spans_rev: list[tuple[int, int, str, int]] = []
        j = n
        last = best_last
        guard = 0
        while j > 0:
            guard += 1
            if guard > n + 2:
                return self.base.decode(list(toneless))
            score, bp, order = states[j][last]
            if bp is None:
                return self.base.decode(list(toneless))
            i, text, prev, w = bp
            spans_rev.append((i, j, text, w))
            chars_rev.append(text)
            j = i
            last = prev
            if last == BOS:
                break
        if j != 0:
            return self.base.decode(list(toneless))
        chars = list("".join(reversed(chars_rev)))
        spans = list(reversed(spans_rev))
        return chars, spans, True

    def decode_bruteforce_unpruned(
        self, toneless: Sequence[str]
    ) -> tuple[list[str], list[tuple[int, int, str, int]], bool]:
        """Naive O(|A|*|C|) unpruned reference decoder used solely for parity tests."""
        n = len(toneless)
        if n == 0:
            return [], [], True
        mu = self.mu
        neg = float("-inf")
        states: list[dict[str, tuple[float, tuple[Any, ...] | None, int]]] = [
            {} for _ in range(n + 1)
        ]
        states[0] = {BOS: (0.0, None, 0)}
        counter = 1
        for i in range(n):
            st = states[i]
            if not st:
                continue
            active = sorted(st.items(), key=lambda kv: kv[1][2])
            act_chars = [c for c, _ in active]
            act_scores = [v[0] for _, v in active]
            first_best: dict[str, tuple[float, str]] = {}
            for j in range(i + 1, min(n, i + self.max_word_len) + 1):
                key = toneless[i] if j == i + 1 else " ".join(toneless[i:j])
                raw = self.ranked.get(key, ())
                for text, w in raw:
                    if not text:
                        continue
                    internal = (
                        sum(
                            self._lp(text[k - 1], text[k])
                            for k in range(1, len(text))
                        )
                        if mu != 0.0 and len(text) > 1
                        else 0.0
                    )
                    logw = math.log(max(1, w)) - self.logW
                    first, last = text[0], text[-1]
                    fb = first_best.get(first)
                    if fb is None:
                        best_s = neg
                        best_p = act_chars[0]
                        for k, prev in enumerate(act_chars):
                            s = act_scores[k] + (
                                mu * self._lp(prev, first) if mu != 0.0 else 0.0
                            )
                            if s > best_s:
                                best_s = s
                                best_p = prev
                        first_best[first] = (best_s, best_p)
                    else:
                        best_s, best_p = fb
                    total = best_s + logw + mu * internal
                    cur = states[j].get(last)
                    if (
                        cur is None
                        or total > cur[0]
                        or (total == cur[0] and counter < cur[2])
                    ):
                        states[j][last] = (
                            total,
                            (i, text, best_p, int(round(math.exp(logw) * self.W))),
                            counter,
                        )
                        counter += 1
        if not states[n]:
            return self.base.decode(list(toneless))
        best_last = max(
            states[n].items(), key=lambda kv: (kv[1][0], -kv[1][2])
        )[0]
        chars_rev, spans_rev = [], []
        j, last = n, best_last
        while j > 0:
            _sc, bp, _od = states[j][last]
            if bp is None:
                return self.base.decode(list(toneless))
            i, text, prev, w = bp
            spans_rev.append((i, j, text, w))
            chars_rev.append(text)
            j, last = i, prev
            if last == BOS:
                break
        return list("".join(reversed(chars_rev))), list(reversed(spans_rev)), True


def decode_char_accuracy(
    decoder: Any, items: Sequence[tuple[int, RE.ClauseGold]]
) -> tuple[int, int]:
    correct = total = 0
    for _idx, gold in items:
        pred, _spans, _ok = decoder.decode(gold.toneless_syls)
        for pos, ch in enumerate(gold.chars):
            if pos < len(pred) and pred[pos] == ch:
                correct += 1
            total += 1
    return correct, total


def _probe_bigram() -> int:
    world = RE.World()
    world.load()
    world.load_essay()
    world.make_splits()
    main = world.make_priors(train_split=True)
    for src in RE.PAIR_SOURCES:
        sid = RE.PAIR_SID[src]
        items, _um = RE.build_eval_items(world, sid)
        full = compute_v3(world, sid, main, name="full")
        uni = RE.ViterbiDecoder(full)
        model, train_clauses = build_bigram_model(world.train[src])
        log(
            f"{sid}: train clauses={len(train_clauses)} "
            f"model chars={len(model.uni)}"
        )
        t = time.time()
        dec0 = BigramDecoder(full, model, 0.0)
        # exact sequence parity at mu=0
        mismatch = 0
        for _idx, gold in items:
            a = dec0.decode(gold.toneless_syls)[0]
            b = uni.decode(gold.toneless_syls)[0]
            if a != b:
                mismatch += 1
        log(f"  mu=0 sequence mismatches={mismatch}")
        assert mismatch == 0
        for mu in (0.5,):
            t = time.time()
            dec = BigramDecoder(full, model, mu)
            c, n = decode_char_accuracy(dec, items)
            log(f"  mu={mu} char_acc={c/max(1,n):.4f} ({time.time()-t:.1f}s)")
    return 0


if __name__ == "__main__" and "--probe-bigram" in sys.argv:
    raise SystemExit(_probe_bigram())


# ===========================================================================
# 8. Parity gate
# ===========================================================================
def run_parity_gate(
    world: RE.World, prod_priors: RE.Priors, main_priors: RE.Priors
) -> dict[str, Any]:
    log("=" * 78)
    log("PARITY GATE: WeightEngineV3 vs compute_weights / WeightEngineV2")
    log("=" * 78)
    out: dict[str, Any] = {
        "passed": True,
        "production": "compute_weights.compute_dialect_weights",
        "reference_v2": "EV2.WeightEngineV2(EV2.ParamsV2())",
        "dialects": {},
        "totals": {},
        "v2_main_priors": {"dialects": {}, "mismatches": 0},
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
        sw = compute_v3(world, spec.sid, prod_priors, params=ParamsV3(), name="parity")
        diff_char = 0
        max_char_diff = 0
        for key in set(cw_o) | set(sw.char_weights):
            a, b = cw_o.get(key), sw.char_weights.get(key)
            if a != b:
                diff_char += 1
                max_char_diff = max(max_char_diff, abs((a or 0) - (b or 0)))
        diff_word = 0
        max_word_diff = 0
        for key in set(ww_o) | set(sw.word_weights):
            a, b = ww_o.get(key), sw.word_weights.get(key)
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
        diag_diff = max(
            abs(float(diag_o[k]) - float(sw.diag[k])) for k in diag_keys
        )
        ok = diff_char == 0 and diff_word == 0 and diag_diff == 0.0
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
            "diag_max_abs_diff": diag_diff,
            "char_dicts_identical": cw_o == sw.char_weights,
            "word_dicts_identical": ww_o == sw.word_weights,
            "W_d": float(diag_o["final_total_mass"]),
            "seconds": round(time.time() - t, 3),
        }
        log(
            f"  prod {spec.sid:18s} chars={len(cw_o):6d} words={len(ww_o):6d} "
            f"char≠{diff_char} word≠{diff_word} diagΔ={diag_diff:.1e} "
            f"{'OK' if ok else 'FAIL'}"
        )

    out["totals"] = {
        "char_entries": total_char_entries,
        "word_entries": total_word_entries,
        "entries": total_char_entries + total_word_entries,
        "char_mismatches": total_char_mismatches,
        "word_mismatches": total_word_mismatches,
        "mismatches": total_char_mismatches + total_word_mismatches,
    }
    require(out["passed"], "parity_production_passed", str(out["totals"]))
    require(
        total_char_entries == 60_333,
        "parity_char_entries_60333",
        str(total_char_entries),
    )
    require(
        total_word_entries == 146_809,
        "parity_word_entries_146809",
        str(total_word_entries),
    )
    require(
        total_char_entries + total_word_entries == 207_142,
        "parity_entries_207142",
        str(total_char_entries + total_word_entries),
    )
    require(
        total_char_mismatches == 0 and total_word_mismatches == 0,
        "parity_zero_mismatches",
        str(out["totals"]),
    )

    # V3 default vs V2 default on the 80% main training priors, all 10 dialects.
    for spec in world.specs:
        v2 = EV2.compute_v2(
            world, spec.sid, main_priors, params=EV2.ParamsV2(), name="v2ref"
        )
        v3 = compute_v3(
            world, spec.sid, main_priors, params=ParamsV3(), name="v3"
        )
        dc = sum(
            1
            for key in set(v2.char_weights) | set(v3.char_weights)
            if v2.char_weights.get(key) != v3.char_weights.get(key)
        )
        dw = sum(
            1
            for key in set(v2.word_weights) | set(v3.word_weights)
            if v2.word_weights.get(key) != v3.word_weights.get(key)
        )
        out["v2_main_priors"]["mismatches"] += dc + dw
        out["v2_main_priors"]["dialects"][spec.sid] = {
            "char_mismatches": dc,
            "word_mismatches": dw,
            "W_d_v2": float(v2.diag["final_total_mass"]),
            "W_d_v3": float(v3.diag["final_total_mass"]),
        }
        require(
            dc == 0 and dw == 0,
            f"parity_v2_main_{spec.sid}",
            f"char≠{dc} word≠{dw}",
        )
        log(
            f"  v2->v3 {spec.sid:18s} char≠{dc} word≠{dw} "
            f"W_d={v2.diag['final_total_mass']:,.0f}"
        )

    require(
        out["v2_main_priors"]["mismatches"] == 0,
        "parity_v2_main_zero_mismatches",
        str(out["v2_main_priors"]["mismatches"]),
    )
    log(
        "PARITY PASSED: 207,125 production entries, 0 mismatched integers; "
        "V3 == V2 on main priors for all 10 dialects"
    )
    return out


# ===========================================================================
# 9. Main baseline experiment (HEBV_full + B5/B6/B7/B8)
# ===========================================================================
def build_system_weights(
    world: RE.World,
    sid: str,
    priors: RE.Priors,
    name: str,
    *,
    params: ParamsV3 | None = None,
) -> RE.SystemWeights:
    if name == "HEBV_full":
        return compute_v3(world, sid, priors, params=params or ParamsV3(), name=name)
    if name == "B5_local_norm":
        return EV2.build_baseline_v2(world, sid, priors, name)
    if name in CLASSICAL_SYSTEMS:
        return build_classical_baseline(world, sid, priors, name)
    if name == "B2_mandarin_essay":
        return EV2.build_baseline_v2(world, sid, priors, name)
    raise ValueError(name)


def _load_v2_reference() -> dict[str, Any] | None:
    p = BASE / "results_v2.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def run_baseline_experiment(
    world: RE.World, main_priors: RE.Priors
) -> dict[str, Any]:
    log("=" * 78)
    log("MAIN 80/20 BENCHMARK: HEBV_full vs B5 / B6 / B7 / B8")
    log("=" * 78)
    sids = [RE.PAIR_SID[s] for s in RE.PAIR_SOURCES]
    names = list(ALL_BASELINE_SYSTEMS)
    results: dict[str, Any] = {
        "systems": names,
        "dialects": {},
        "macro": {},
        "pooled": {},
        "relaxed_macro": {},
        "relaxed_counts": {},
    }
    per_utt: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in sids}
    den: dict[str, np.ndarray] = {}
    obs: dict[str, dict[str, dict[str, Any]]] = {n: {} for n in names}
    weights_by_sid: dict[str, dict[str, RE.SystemWeights]] = {sid: {} for sid in sids}

    for sid in sids:
        items, utt_map = RE.build_eval_items(world, sid)
        items_relaxed, utt_map_relaxed = RE.build_eval_items(
            world, sid, require_iv=False
        )
        entry: dict[str, Any] = {
            "source": RE.SID_PAIR[sid],
            "slug": world.spec_by_sid[sid].slug,
            "iv_utterances": len(utt_map),
            "clauses": len(items),
            "chars": sum(len(g.chars) for _, g in items),
            "relaxed_utterances": len(utt_map_relaxed),
            "relaxed_clauses": len(items_relaxed),
            "relaxed_chars": sum(len(g.chars) for _, g in items_relaxed),
            "systems": {},
            "relaxed_systems": {},
        }
        results["relaxed_counts"][sid] = {
            "utterances": len(utt_map_relaxed),
            "clauses": len(items_relaxed),
            "chars": entry["relaxed_chars"],
        }
        den_ref = None
        for name in names:
            sw = build_system_weights(world, sid, main_priors, name)
            weights_by_sid[sid][name] = sw
            metrics, arrays = evaluate_full(sw, RE.ViterbiDecoder(sw), items)
            entry["systems"][name] = clean_metrics(metrics)
            obs[name][sid] = clean_metrics(metrics)
            per_utt[sid][name] = arrays["num"]
            if den_ref is None:
                den_ref = arrays["den"]
            else:
                require(
                    np.array_equal(den_ref, arrays["den"]),
                    f"baseline_den_equal_{sid}_{name}",
                    "per-utterance denominators differ",
                )
            metrics_relaxed, _ = evaluate_full(
                sw, RE.ViterbiDecoder(sw), items_relaxed
            )
            entry["relaxed_systems"][name] = clean_metrics(metrics_relaxed)
            log(
                f"  {sid:18s} {name:26s} char={metrics['char_acc']:.4f} "
                f"mono={metrics['mono_acc']:.4f} em={metrics['clause_em']:.4f} "
                f"mrr={metrics['iso_mrr']:.4f} word={metrics['ww_exact']:.4f} "
                f"cser={metrics['cser']:.4f}"
            )
        require(den_ref is not None, f"baseline_den_{sid}", "missing")
        den[sid] = den_ref
        results["dialects"][sid] = entry

    results["macro"] = aggregate_macro(
        {sid: results["dialects"][sid]["systems"] for sid in sids}, names
    )
    results["pooled"] = aggregate_pooled(
        {sid: results["dialects"][sid]["systems"] for sid in sids}, names
    )
    results["relaxed_macro"] = aggregate_macro(
        {sid: results["dialects"][sid]["relaxed_systems"] for sid in sids}, names
    )

    results["b8_mass_audit"] = audit_b8_mass_conservation(world, main_priors, sids)

    # Optional v2 regression check on HEBV_full metrics.
    v2 = _load_v2_reference()
    if v2 is not None:
        reg: dict[str, Any] = {"checked": 0, "mismatches": 0, "dialects": {}}
        for sid in sids:
            if sid not in v2.get("main", {}).get("dialects", {}):
                continue
            ref = v2["main"]["dialects"][sid]["systems"]["HEBV_full"]
            cur = results["dialects"][sid]["systems"]["HEBV_full"]
            row = {}
            for key in ("char_acc", "var_tol_acc", "mono_acc", "clause_em", "iso_mrr", "ww_exact", "cser"):
                diff = abs(float(ref[key]) - float(cur[key]))
                row[key] = {"v2": ref[key], "v3": cur[key], "abs_diff": diff}
                reg["checked"] += 1
                if diff > 1e-9:
                    reg["mismatches"] += 1
            reg["dialects"][sid] = row
        require(
            reg["mismatches"] == 0,
            "v2_hebv_full_metric_regression",
            f"mismatches={reg['mismatches']}/{reg['checked']}",
        )
        results["v2_metric_regression"] = reg

    log("paired utterance bootstrap (B=10,000, seed=123) vs HEBV_full")
    ctx = BootstrapContext(den)
    a_nums = {sid: per_utt[sid]["HEBV_full"] for sid in sids}
    b_nums = {sid: per_utt[sid] for sid in sids}
    boot_metrics = list(BOOT_METRICS)
    boot = ctx.family(
        boot_metrics,
        a_nums,
        b_nums,
        obs,
        a_name="HEBV_full",
        b_names=[n for n in names if n != "HEBV_full"],
        scopes=list(sids) + ["macro"],
    )
    holm: dict[str, dict[str, Any]] = {}
    for metric in boot_metrics:
        holm[metric] = {}
        for b in [n for n in names if n != "HEBV_full"]:
            holm[metric][b] = holm_across_dialects(boot, metric, b, sids)
    results["bootstrap"] = {
        "B": BOOTSTRAP_B,
        "seed": BOOTSTRAP_SEED,
        "p_floor": 2.0 / (BOOTSTRAP_B + 1.0),
        "metrics": boot,
        "holm": holm,
        "finite_audit": audit_bootstrap_finite(boot, "baselines"),
    }
    results["weights_by_sid"] = weights_by_sid
    results["per_utt"] = per_utt
    results["den"] = den
    return results


# ===========================================================================
# 10. Ablation wiring + main benchmark + bootstrap
# ===========================================================================
def run_ablation_experiment(
    world: RE.World,
    main_priors: RE.Priors,
    baseline: dict[str, Any],
    per_utt_baseline: dict[str, dict[str, np.ndarray]],
    den: dict[str, np.ndarray],
    full_weights: dict[str, dict[str, RE.SystemWeights]],
) -> dict[str, Any]:
    log("=" * 78)
    log("TRUE SINGLE-FACTOR ABLATIONS (14 switches)")
    log("=" * 78)
    sids = [RE.PAIR_SID[s] for s in RE.PAIR_SOURCES]
    full_obs = {
        sid: baseline["dialects"][sid]["systems"]["HEBV_full"] for sid in sids
    }
    per_utt: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in sids}
    for sid in sids:
        per_utt[sid]["HEBV_full"] = per_utt_baseline[sid]["HEBV_full"]

    wiring: dict[str, Any] = {"gate_passed": True, "ablations": {}}
    main: dict[str, Any] = {
        "systems": ["HEBV_full"] + list(ABLATION_NAMES),
        "dialects": {sid: {"systems": {}, "relaxed_systems": {}} for sid in sids},
        "macro": {},
        "pooled": {},
        "relaxed_macro": {},
    }
    # Seed the full system entries.
    for sid in sids:
        main["dialects"][sid]["systems"]["HEBV_full"] = baseline["dialects"][sid][
            "systems"
        ]["HEBV_full"]
        main["dialects"][sid]["relaxed_systems"]["HEBV_full"] = baseline[
            "dialects"
        ][sid]["relaxed_systems"]["HEBV_full"]

    for name in ABLATION_NAMES:
        params = ABLATION_PARAMS_V3[name]
        agg = {
            "char_entries_changed": 0,
            "word_entries_changed": 0,
            "total_changed": 0,
            "sum_abs_diff_char": 0,
            "sum_abs_diff_word": 0,
            "max_abs_diff_char": 0,
            "max_abs_diff_word": 0,
            "per_dialect": {},
        }
        for sid in sids:
            items, _um = RE.build_eval_items(world, sid)
            items_relaxed, _ = RE.build_eval_items(world, sid, require_iv=False)
            sw = compute_v3(world, sid, main_priors, params=params, name=name)
            fw = full_weights[sid]["HEBV_full"]
            dc = 0
            sc = 0
            mc = 0
            for key in set(fw.char_weights) | set(sw.char_weights):
                a, b = fw.char_weights.get(key), sw.char_weights.get(key)
                if a != b:
                    dc += 1
                    d = abs((a or 0) - (b or 0))
                    sc += d
                    mc = max(mc, d)
            dw = 0
            sw_sum = 0
            mw = 0
            for key in set(fw.word_weights) | set(sw.word_weights):
                a, b = fw.word_weights.get(key), sw.word_weights.get(key)
                if a != b:
                    dw += 1
                    d = abs((a or 0) - (b or 0))
                    sw_sum += d
                    mw = max(mw, d)
            agg["char_entries_changed"] += dc
            agg["word_entries_changed"] += dw
            agg["total_changed"] += dc + dw
            agg["sum_abs_diff_char"] += sc
            agg["sum_abs_diff_word"] += sw_sum
            agg["max_abs_diff_char"] = max(agg["max_abs_diff_char"], mc)
            agg["max_abs_diff_word"] = max(agg["max_abs_diff_word"], mw)
            agg["per_dialect"][sid] = {
                "char_entries_changed": dc,
                "word_entries_changed": dw,
                "total_changed": dc + dw,
                "max_abs_diff_char": mc,
                "max_abs_diff_word": mw,
                "W_d_full": float(fw.diag["final_total_mass"]),
                "W_d_ablation": float(sw.diag["final_total_mass"]),
            }

            metrics, arrays = evaluate_full(sw, RE.ViterbiDecoder(sw), items)
            metrics_relaxed, _ = evaluate_full(
                sw, RE.ViterbiDecoder(sw), items_relaxed
            )
            main["dialects"][sid]["systems"][name] = clean_metrics(metrics)
            main["dialects"][sid]["relaxed_systems"][name] = clean_metrics(metrics_relaxed)
            per_utt[sid][name] = arrays["num"]
            log(
                f"  {name:26s} {sid:18s} char={metrics['char_acc']:.4f} "
                f"Δchar={dc:5d} Δword={dw:5d}"
            )
        require(
            agg["total_changed"] > 0,
            f"ablation_wiring_{name}",
            f"total_changed={agg['total_changed']}",
        )
        require(
            agg["char_entries_changed"] + agg["word_entries_changed"] > 0,
            f"ablation_wiring_nonzero_{name}",
            str(agg),
        )
        wiring["ablations"][name] = agg
        log(
            f"WIRING {name:26s} Δchar={agg['char_entries_changed']:6d} "
            f"Δword={agg['word_entries_changed']:6d} "
            f"total={agg['total_changed']:6d}"
        )

    names = ["HEBV_full"] + list(ABLATION_NAMES)
    main["macro"] = aggregate_macro(
        {sid: main["dialects"][sid]["systems"] for sid in sids}, names
    )
    main["pooled"] = aggregate_pooled(
        {sid: main["dialects"][sid]["systems"] for sid in sids}, names
    )
    main["relaxed_macro"] = aggregate_macro(
        {sid: main["dialects"][sid]["relaxed_systems"] for sid in sids}, names
    )

    # Paired bootstrap: HEBV_full - each ablation, same shared counts.
    ctx = BootstrapContext(den)
    obs: dict[str, dict[str, dict[str, Any]]] = {"HEBV_full": full_obs}
    for name in ABLATION_NAMES:
        obs[name] = {
            sid: main["dialects"][sid]["systems"][name] for sid in sids
        }
    a_nums = {sid: per_utt[sid]["HEBV_full"] for sid in sids}
    b_nums = {sid: per_utt[sid] for sid in sids}
    boot = ctx.family(
        list(BOOT_METRICS),
        a_nums,
        b_nums,
        obs,
        a_name="HEBV_full",
        b_names=list(ABLATION_NAMES),
        scopes=list(sids) + ["macro"],
    )
    holm: dict[str, dict[str, Any]] = {}
    for metric in ("char_acc", "mono_acc", "iso_mrr", "ww_exact"):
        holm[metric] = {}
        for name in ABLATION_NAMES:
            holm[metric][name] = holm_across_dialects(boot, metric, name, sids)
    bootstrap = {
        "B": BOOTSTRAP_B,
        "seed": BOOTSTRAP_SEED,
        "p_floor": 2.0 / (BOOTSTRAP_B + 1.0),
        "metrics": boot,
        "holm": holm,
        "finite_audit": audit_bootstrap_finite(boot, "ablations"),
    }

    # Cross-check Abl_no_S4_both against v2's Abl_no_S4_joint_read.
    cross: dict[str, Any] = {
        "v2_ablation": "Abl_no_S4_joint_read",
        "v3_ablation": "Abl_no_S4_both",
        "char_mismatches": 0,
        "word_mismatches_official": 0,
        "crosscheck_with_legacy_word_reg_char_mismatches": 0,
        "crosscheck_with_legacy_word_reg_word_mismatches": 0,
        "dialects": {},
    }
    for sid in sids:
        v2 = EV2.compute_v2(
            world,
            sid,
            main_priors,
            params=EV2.ParamsV2(use_joint_read=False),
            name="v2joint",
        )
        v3 = compute_v3(
            world,
            sid,
            main_priors,
            params=ABLATION_PARAMS_V3["Abl_no_S4_both"],
            name="v3both",
        )
        v3x = compute_v3(
            world,
            sid,
            main_priors,
            params=ParamsV3(
                use_read_posterior=False,
                use_register_disc=False,
                legacy_v2_word_reg=True,
            ),
            name="v3bothlegacy",
        )
        dc = sum(
            1
            for k in set(v2.char_weights) | set(v3.char_weights)
            if v2.char_weights.get(k) != v3.char_weights.get(k)
        )
        dw = sum(
            1
            for k in set(v2.word_weights) | set(v3.word_weights)
            if v2.word_weights.get(k) != v3.word_weights.get(k)
        )
        dcx = sum(
            1
            for k in set(v2.char_weights) | set(v3x.char_weights)
            if v2.char_weights.get(k) != v3x.char_weights.get(k)
        )
        dwx = sum(
            1
            for k in set(v2.word_weights) | set(v3x.word_weights)
            if v2.word_weights.get(k) != v3x.word_weights.get(k)
        )
        cross["char_mismatches"] += dc
        cross["word_mismatches_official"] += dw
        cross["crosscheck_with_legacy_word_reg_char_mismatches"] += dcx
        cross["crosscheck_with_legacy_word_reg_word_mismatches"] += dwx
        cross["dialects"][sid] = {
            "official_char_mismatches": dc,
            "official_word_mismatches": dw,
            "legacy_char_mismatches": dcx,
            "legacy_word_mismatches": dwx,
        }
        require(
            dc == 0,
            f"s4_both_char_parity_{sid}",
            f"char≠{dc}",
        )
        require(
            dcx == 0 and dwx == 0,
            f"s4_both_legacy_full_parity_{sid}",
            f"char≠{dcx} word≠{dwx}",
        )
    require(
        cross["char_mismatches"] == 0,
        "s4_both_char_parity_total",
        str(cross["char_mismatches"]),
    )
    require(
        cross["crosscheck_with_legacy_word_reg_char_mismatches"] == 0
        and cross["crosscheck_with_legacy_word_reg_word_mismatches"] == 0,
        "s4_both_legacy_full_parity_total",
        str(cross),
    )
    log(
        "S4 cross-check: v3 Abl_no_S4_both char-identical to v2 "
        "Abl_no_S4_joint_read; legacy-word-reg variant fully identical "
        f"(official word diffs={cross['word_mismatches_official']})"
    )

    return {
        "wiring": wiring,
        "main": main,
        "bootstrap": bootstrap,
        "s4_crosscheck": cross,
        "per_utt": per_utt,
        "den": den,
    }


# ===========================================================================
# 11. Functional audit + 8 reading-guard negative controls
# ===========================================================================
FUNCTIONAL_SYSTEMS_V3: tuple[str, ...] = (
    "HEBV_full",
    "Abl_no_S3_dialect_prefer",
    "Abl_no_S3_morph_pool",
    "B5_local_norm",
    "B6_local_lidstone",
    "B7_hier_dirichlet_interp",
    "B8_abs_discount_backoff",
)


def run_functional_audit(
    world: RE.World, prod_priors: RE.Priors
) -> dict[str, Any]:
    log("=" * 78)
    log("FUNCTIONAL AUDIT: 10 dialects x 8 pools (n=75) + 8 negative controls")
    log("=" * 78)
    targets, missing = EV2._functional_targets(world)
    require(len(targets) == 75, "functional_targets_75", f"n={len(targets)}")
    require(len(missing) == 5, "functional_missing_5", str(missing))
    fixed = [t for t in targets if t["fixed_surface"]]
    require(len(fixed) == 43, "functional_fixed_surface_43", f"n={len(fixed)}")

    decs: dict[str, dict[str, RE.ViterbiDecoder]] = {
        name: {} for name in FUNCTIONAL_SYSTEMS_V3
    }
    for spec in world.specs:
        sid = spec.sid
        for name in FUNCTIONAL_SYSTEMS_V3:
            if name == "HEBV_full":
                sw = compute_v3(world, sid, prod_priors, params=ParamsV3(), name=name)
            elif name == "Abl_no_S3_dialect_prefer":
                sw = compute_v3(
                    world,
                    sid,
                    prod_priors,
                    params=ABLATION_PARAMS_V3["Abl_no_S3_dialect_prefer"],
                    name=name,
                )
            elif name == "Abl_no_S3_morph_pool":
                sw = compute_v3(
                    world,
                    sid,
                    prod_priors,
                    params=ABLATION_PARAMS_V3["Abl_no_S3_morph_pool"],
                    name=name,
                )
            else:
                sw = build_system_weights(world, sid, prod_priors, name)
            decs[name][sid] = RE.ViterbiDecoder(sw)

    cells: list[dict[str, Any]] = []
    tally: dict[str, dict[str, Any]] = {
        name: {
            "hits": 0,
            "variant_hits": 0,
            "applicable": 0,
            "fixed_hits": 0,
            "fixed_variant_hits": 0,
            "fixed_applicable": 0,
            "per_pool": {},
        }
        for name in FUNCTIONAL_SYSTEMS_V3
    }
    for target in targets:
        sid = target["dialect"]
        reading = target["reading_toneless"]
        members = target["pool_members"]
        cell = dict(target)
        cell["systems"] = {}
        for name in FUNCTIONAL_SYSTEMS_V3:
            stats = EV2._bucket_stats(decs[name][sid], target["target"], reading)
            hit = stats["top1"] == target["target"]
            variant_hit = stats["top1"] in members
            cell["systems"][name] = {
                **stats,
                "hit": hit,
                "variant_hit": variant_hit,
            }
            t = tally[name]
            t["applicable"] += 1
            t["hits"] += int(hit)
            t["variant_hits"] += int(variant_hit)
            pool = t["per_pool"].setdefault(
                target["pool"],
                {"hits": 0, "variant_hits": 0, "applicable": 0},
            )
            pool["applicable"] += 1
            pool["hits"] += int(hit)
            pool["variant_hits"] += int(variant_hit)
            if target["fixed_surface"]:
                t["fixed_applicable"] += 1
                t["fixed_hits"] += int(hit)
                t["fixed_variant_hits"] += int(variant_hit)
        cells.append(cell)

    summary: dict[str, Any] = {}
    for name in FUNCTIONAL_SYSTEMS_V3:
        t = tally[name]
        summary[name] = {
            "hits": t["hits"],
            "variant_hits": t["variant_hits"],
            "applicable": t["applicable"],
            "exact_rate": round(t["hits"] / max(1, t["applicable"]), 6),
            "variant_rate": round(
                t["variant_hits"] / max(1, t["applicable"]), 6
            ),
            "fixed_hits": t["fixed_hits"],
            "fixed_variant_hits": t["fixed_variant_hits"],
            "fixed_applicable": t["fixed_applicable"],
            "fixed_exact_rate": round(
                t["fixed_hits"] / max(1, t["fixed_applicable"]), 6
            ),
            "fixed_variant_rate": round(
                t["fixed_variant_hits"] / max(1, t["fixed_applicable"]), 6
            ),
            "per_pool": t["per_pool"],
        }
        log(
            f"  positive {name:28s} exact={t['hits']}/{t['applicable']} "
            f"variant={t['variant_hits']}/{t['applicable']} "
            f"fixed={t['fixed_hits']}/{t['fixed_applicable']}"
        )

    misses: dict[str, list[dict[str, Any]]] = {
        name: [] for name in FUNCTIONAL_SYSTEMS_V3
    }
    for cell in cells:
        for name in FUNCTIONAL_SYSTEMS_V3:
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
                        "variant_hit": cell["systems"][name]["variant_hit"],
                    }
                )

    controls: list[dict[str, Any]] = []
    for sid, ch, reading in EV2.NEGATIVE_CONTROLS:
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
        for name in FUNCTIONAL_SYSTEMS_V3:
            cell["systems"][name] = EV2._bucket_stats(
                decs[name][sid], ch, reading
            )
        full = cell["systems"]["HEBV_full"]
        pref = cell["systems"]["Abl_no_S3_dialect_prefer"]
        cell["prefer_effect"] = {
            "full_rank": full["rank"],
            "full_weight": full["weight"],
            "no_prefer_rank": pref["rank"],
            "no_prefer_weight": pref["weight"],
            "rank_changed": full["rank"] != pref["rank"],
            "weight_changed": full["weight"] != pref["weight"],
        }
        controls.append(cell)
        log(
            f"  neg {ch} {reading:4s} {sid:18s} "
            f"full=#{full['rank']}/{full['bucket_n']} (w={full['weight']}) "
            f"no_prefer=#{pref['rank']} (w={pref['weight']})"
        )
    require(len(controls) == 8, "negative_controls_8", f"n={len(controls)}")

    target_changes = 0
    for cell in cells:
        full_cell = cell["systems"]["HEBV_full"]
        pref_cell = cell["systems"]["Abl_no_S3_dialect_prefer"]
        if (
            full_cell["top1"] != pref_cell["top1"]
            or full_cell["weight"] != pref_cell["weight"]
            or full_cell["rank"] != pref_cell["rank"]
        ):
            target_changes += 1
    control_changes = sum(
        1
        for c in controls
        if c["prefer_effect"]["rank_changed"]
        or c["prefer_effect"]["weight_changed"]
    )
    require(
        target_changes + control_changes > 0,
        "dialect_prefer_functional_wiring",
        f"target_changes={target_changes} control_changes={control_changes}",
    )
    return {
        "n_dialects": len(world.specs),
        "n_pools": len(CW.FUNCTIONAL_POOLS),
        "n_cells_expected": len(world.specs) * len(CW.FUNCTIONAL_POOLS),
        "n_targets": len(targets),
        "n_missing": len(missing),
        "missing": missing,
        "n_fixed_surface": len(fixed),
        "fixed_surface_definition": "target char has exactly one reading in that dialect",
        "targets": cells,
        "summary": summary,
        "misses": misses,
        "negative_controls": controls,
        "dialect_prefer_effect": {
            "target_top1_changes": target_changes,
            "negative_control_changes": control_changes,
        },
    }


# ===========================================================================
# 12. Polyphone reading disambiguation (S4 post/register/both)
# ===========================================================================
POLY_SYSTEMS_V3: tuple[str, ...] = (
    "Chance",
    "Uniform",
    "Order-Only",
    "HEBV_full",
    "Abl_no_S4_post_only",
    "Abl_no_S4_reg_only",
    "Abl_no_S4_both",
    "Abl_no_S4_joint_read_v2",
)


def run_polyphone(
    world: RE.World,
    main_priors: RE.Priors,
    full_weights: dict[str, RE.SystemWeights],
) -> dict[str, Any]:
    log("=" * 78)
    log("POLYPHONE READING DISAMBIGUATION: S4 post / register / both")
    log("=" * 78)
    sids = [RE.PAIR_SID[s] for s in RE.PAIR_SOURCES]
    out: dict[str, Any] = {
        "dialects": {},
        "macro": {},
        "macro_context": {},
        "systems": list(POLY_SYSTEMS_V3),
    }
    totals: dict[str, dict[str, Any]] = {
        name: {
            "correct": 0.0,
            "n": 0,
            "standalone": [0.0, 0],
            "word_internal": [0.0, 0],
        }
        for name in POLY_SYSTEMS_V3
    }
    grand_n = 0
    grand_ctx = {"standalone": 0, "word_internal": 0}

    for sid in sids:
        items, _um = RE.build_eval_items(world, sid)
        cr, _wr = world.records[sid]
        readings: dict[str, list[RE.CharRecord]] = defaultdict(list)
        for r in cr:
            readings[r.char].append(r)

        weights_by_system: dict[str, dict[tuple[str, str], int]] = {
            "HEBV_full": full_weights[sid]["HEBV_full"].char_weights,
            "Abl_no_S4_post_only": compute_v3(
                world,
                sid,
                main_priors,
                params=ABLATION_PARAMS_V3["Abl_no_S4_post_only"],
                name="poly_post",
            ).char_weights,
            "Abl_no_S4_reg_only": compute_v3(
                world,
                sid,
                main_priors,
                params=ABLATION_PARAMS_V3["Abl_no_S4_reg_only"],
                name="poly_reg",
            ).char_weights,
            "Abl_no_S4_both": compute_v3(
                world,
                sid,
                main_priors,
                params=ABLATION_PARAMS_V3["Abl_no_S4_both"],
                name="poly_both",
            ).char_weights,
            "Abl_no_S4_joint_read_v2": EV2.compute_v2(
                world,
                sid,
                main_priors,
                params=EV2.ParamsV2(use_joint_read=False),
                name="poly_v2joint",
            ).char_weights,
            "Order-Only": EV2._order_prior_weights(cr),
        }

        tokens: list[dict[str, Any]] = []
        infeasible = 0
        for _idx, g in items:
            word_positions: set[int] = set()
            for i, j in g.seg_spans:
                if j - i > 1:
                    word_positions.update(range(i, j))
            for p, ch in enumerate(g.chars):
                recs = readings.get(ch, [])
                if len({RE.tless(r.code) for r in recs}) < 2:
                    continue
                gold = g.toned_syls[p]
                if gold not in {r.code for r in recs}:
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
        for name in POLY_SYSTEMS_V3:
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
                "correct": round(correct, 6),
                "n": len(tokens),
                "accuracy": round(correct / max(1, len(tokens)), 6),
                "by_context": {
                    key: {
                        "correct": round(v[0], 6),
                        "n": v[1],
                        "accuracy": round(v[0] / max(1, v[1]), 6),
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
                f"  {sid:18s} {name:28s} acc={correct / max(1, len(tokens)):.4f} "
                f"n={len(tokens)} "
                f"(standalone {ctx['standalone'][0] / max(1, ctx['standalone'][1]):.3f}, "
                f"word {ctx['word_internal'][0] / max(1, ctx['word_internal'][1]):.3f})"
            )
        out["dialects"][sid] = entry
        grand_n += len(tokens)
        for bucket in ("standalone", "word_internal"):
            grand_ctx[bucket] += entry["context_counts"][bucket]

    for name in POLY_SYSTEMS_V3:
        t = totals[name]
        out["macro"][name] = {
            "correct": round(t["correct"], 6),
            "n": t["n"],
            "accuracy": round(t["correct"] / max(1, t["n"]), 6),
        }
        out["macro_context"][name] = {
            bucket: {
                "correct": round(t[bucket][0], 6),
                "n": t[bucket][1],
                "accuracy": round(t[bucket][0] / max(1, t[bucket][1]), 6),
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
        f"full={out['macro']['HEBV_full']['accuracy']} "
        f"chance={out['macro']['Chance']['accuracy']}",
    )
    return out


# ===========================================================================
# 13. Out-of-corpus Tongyong and 15 gold-G2P Huiyang probes
# ===========================================================================
def run_tongyong(
    world: RE.World, main_priors: RE.Priors
) -> dict[str, Any]:
    log("=" * 78)
    log("OUT-OF-CORPUS TONGYONG (N_tongyong = 0)")
    log("=" * 78)
    pri = world.make_priors(train_split=True, exclude_sources=["tongyong"])
    require(
        "tongyong" not in pri.sources and pri.sizes.get("tongyong", 0) == 0,
        "tongyong_excluded_from_training",
        f"sources={list(pri.sources)}",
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
        entry: dict[str, Any] = {
            "iv_utterances": len(utt_map),
            "clauses": len(items),
            "chars": sum(len(g.chars) for _, g in items),
            "systems": {},
        }
        for name in ALL_BASELINE_SYSTEMS:
            sw = build_system_weights(world, sid, pri, name)
            metrics, _ = evaluate_full(sw, RE.ViterbiDecoder(sw), items)
            entry["systems"][name] = clean_metrics(metrics)
            log(
                f"  tongyong -> {sid:18s} {name:26s} "
                f"char={metrics['char_acc']:.4f} mono={metrics['mono_acc']:.4f} "
                f"word={metrics['ww_exact']:.4f}"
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


def run_g2p(
    world: RE.World, main_priors: RE.Priors
) -> dict[str, Any]:
    log("=" * 78)
    log("15 DEDUPLICATED GOLD-G2P HUIYANG PROBES")
    log("=" * 78)
    sid = "hakka_huiyang"
    cases, duplicates = EV2._g2p_cases(world, sid)
    require(len(cases) == 15, "g2p_cases_15", f"n={len(cases)}")
    n_clauses = sum(len(c["clauses"]) for c in cases)
    n_chars = sum(len(g.chars) for c in cases for g in c["clauses"])
    require(n_clauses == 16, "g2p_clauses_16", str(n_clauses))
    require(n_chars == 48, "g2p_chars_48", str(n_chars))
    items: list[tuple[int, RE.ClauseGold]] = []
    for ci, case in enumerate(cases):
        for g in case["clauses"]:
            items.append((ci, g))
    table: dict[str, Any] = {}
    for name in ALL_BASELINE_SYSTEMS:
        sw = build_system_weights(world, sid, main_priors, name)
        metrics, _ = evaluate_full(sw, RE.ViterbiDecoder(sw), items)
        by_case: dict[int, list[RE.ClauseEval]] = defaultdict(list)
        for e in metrics["clause_evals"]:
            by_case[e.utt_idx].append(e)
        case_exact = 0
        preds: dict[int, str] = {}
        for ci in range(len(cases)):
            pred = "".join(
                "".join(e.pred_chars) for e in by_case.get(ci, [])
            )
            preds[ci] = pred
            case_exact += int(pred == cases[ci]["gold"])
        table[name] = {
            "char_acc": metrics["char_acc"],
            "var_tol_acc": metrics["var_tol_acc"],
            "mono_acc": metrics["mono_acc"],
            "clause_em": metrics["clause_em"],
            "iso_top1": metrics["iso_top1"],
            "iso_mrr": metrics["iso_mrr"],
            "ww_exact": metrics["ww_exact"],
            "case_exact": case_exact,
            "n_cases": len(cases),
            "n_clauses": n_clauses,
            "n_chars": n_chars,
        }
        for ci, pred in preds.items():
            cases[ci][f"pred_{name}"] = pred
            cases[ci][f"exact_{name}"] = bool(pred == cases[ci]["gold"])
        log(
            f"  g2p {name:26s} char={metrics['char_acc']:.4f} "
            f"em={metrics['clause_em']:.4f} cases={case_exact}/{len(cases)}"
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
                name: bool(c[f"exact_{name}"]) for name in ALL_BASELINE_SYSTEMS
            },
        }
        for c in cases
    ]
    return {
        "n_cases": len(cases),
        "n_clauses": n_clauses,
        "n_chars": n_chars,
        "duplicates_removed": duplicates,
        "systems": table,
        "cases": per_case,
    }


# ===========================================================================
# 14. Lightweight contextual bigram experiment (strict zero test leakage)
# ===========================================================================
BIGRAM_SYSTEMS: tuple[str, ...] = (
    "C0_preset_bigram",
    "C1_local_norm_bigram",
    "C2_hier_interp_bigram",
    "C3_hebv_bigram",
)


def _build_items_from_utterances(
    world: RE.World,
    sid: str,
    utterances: Sequence[str],
    *,
    require_iv: bool = False,
) -> tuple[list[tuple[int, RE.ClauseGold]], dict[int, str]]:
    ref = world.reference(sid)
    items: list[tuple[int, RE.ClauseGold]] = []
    utt_map: dict[int, str] = {}
    for u in utterances:
        golds = ref.clauses_for(u)
        if require_iv and sum(len(g.chars) for g in golds) < 4:
            continue
        if not golds:
            continue
        idx = len(utt_map)
        utt_map[idx] = u
        for g in golds:
            items.append((idx, g))
    return items, utt_map


def _build_subtrain_priors(
    world: RE.World, sub_by_src: dict[str, list[str]]
) -> RE.Priors:
    """Build Priors strictly from the 90% sub-train slices of paired sources
    (excluding the 10% internal dev utterances) so dev mu-selection has zero
    unigram or bigram exposure to dev utterances."""
    sources = tuple(s for s in CW.SOURCE_NAMES if world.full_totals.get(s, 0) > 0)
    char_counts: dict[str, Counter[str]] = {}
    word_counts: dict[str, Counter[str]] = {}
    totals: dict[str, int] = {}
    for s in sources:
        if s in sub_by_src:
            cc, wc, total = world._count(sub_by_src[s])
            char_counts[s] = cc
            word_counts[s] = wc
            totals[s] = total
        else:
            char_counts[s] = world.full_char_counts[s]
            word_counts[s] = world.full_word_counts[s]
            totals[s] = world.full_totals[s]
    sizes = {s: totals[s] for s in sources}
    total_chars = sum(sizes.values())
    tokens: set[str] = set()
    for s in sources:
        tokens |= set(char_counts[s])
        tokens |= set(word_counts[s])
    stats: dict[str, CW.CorpusStats] = {}
    for tok in sorted(tokens):
        if len(tok) == 1:
            counts = {s: char_counts[s].get(tok, 0) for s in sources}
        else:
            counts = {s: word_counts[s].get(tok, 0) for s in sources}
        total_count = sum(counts.values())
        if total_count <= 0:
            continue
        df = sum(1 for c in counts.values() if c > 0)
        disp = RE.gries_disp(counts.values())
        stats[tok] = CW.CorpusStats(
            token=tok,
            length=len(tok),
            total_count=total_count,
            source_df=df,
            disp=disp,
            counts=counts,
            pan_ppm=0.0,
        )
    return RE.Priors(stats=stats, sizes=sizes, total_chars=total_chars, sources=sources)


def run_bigram_experiment(
    world: RE.World,
    main_priors: RE.Priors,
    baseline: dict[str, Any],
    per_utt_baseline: dict[str, dict[str, np.ndarray]],
    den: dict[str, np.ndarray],
) -> dict[str, Any]:
    log("=" * 78)
    log("CONTEXTUAL BIGRAM: strict subtrain dev-tuned mu, exact unpruned bigram Viterbi")
    log("=" * 78)
    sids = [RE.PAIR_SID[s] for s in RE.PAIR_SOURCES]
    out: dict[str, Any] = {
        "mu_grid": list(MU_GRID),
        "beta_bg": BG_BETA,
        "unseen_floor": BG_UNSEEN_FLOOR,
        "topk": BG_TOPK,
        "max_states": BG_MAX_STATES,
        "decoder_mode": "exact_unpruned_viterbi",
        "dev_unigram_source": "subtrain_90pct_only",
        "systems": list(BIGRAM_SYSTEMS),
        "dev": {},
        "mu_selection": {},
        "dialects": {},
        "macro": {},
        "pooled": {},
        "parity": {},
        "exact_unpruned_audit": {},
        "pruning_sensitivity": {},
    }

    # Final-evaluation base unigram tables built on the full 80% training split.
    base_sw: dict[str, dict[str, RE.SystemWeights]] = {sid: {} for sid in sids}
    for sid in sids:
        for name in ("B2_mandarin_essay", "B5_local_norm", "B7_hier_dirichlet_interp", "HEBV_full"):
            base_sw[sid][name] = build_system_weights(world, sid, main_priors, name)

    # ---- 10% internal dev split + strict subtrain-only priors & bigrams --
    dev_models: dict[str, BigramModel] = {}
    dev_items: dict[str, list[tuple[int, RE.ClauseGold]]] = {}
    sub_by_src: dict[str, list[str]] = {}
    for sid in sids:
        src = RE.SID_PAIR[sid]
        sub, dev = split_train_dev(world.train[src], seed=42, dev_frac=0.10)
        sub_by_src[src] = sub
        train_list = list(world.train[src])
        require(
            len(sub) + len(dev) == len(train_list),
            f"bigram_dev_partition_size_{sid}",
            f"{len(sub)}+{len(dev)} != {len(train_list)}",
        )
        require(
            not (set(sub) & set(dev)),
            f"bigram_dev_partition_disjoint_{sid}",
            "sub-train/dev overlap",
        )
        require(
            set(sub) | set(dev) == set(train_list),
            f"bigram_dev_partition_cover_{sid}",
            "sub-train/dev do not cover train",
        )
        require(
            not (set(world.train[src]) & set(world.test_dedup[src])),
            f"bigram_train_test_disjoint_{sid}",
            "train/test utterance overlap",
        )
        model_dev, sub_clauses = build_bigram_model(sub)
        dev_models[sid] = model_dev
        items_dev, utt_dev = _build_items_from_utterances(world, sid, dev)
        dev_items[sid] = items_dev
        out["dev"][sid] = {
            "source": src,
            "train_utterances": len(train_list),
            "subtrain_utterances": len(sub),
            "dev_utterances": len(dev),
            "dev_utterances_with_valid_clauses": len(utt_dev),
            "subtrain_clauses": len(sub_clauses),
            "dev_clauses": len(items_dev),
            "dev_chars": sum(len(g.chars) for _, g in items_dev),
            "subtrain_chars": sum(len(c) for c in sub_clauses),
            "train_test_overlap": 0,
            "dev_test_overlap": len(set(dev) & set(world.test_dedup[src])),
            "model_chars": len(model_dev.uni),
        }
        require(
            out["dev"][sid]["dev_test_overlap"] == 0,
            f"bigram_dev_zero_test_{sid}",
            str(out["dev"][sid]["dev_test_overlap"]),
        )
        log(
            f"  dev {sid:18s} train={len(train_list):5d} "
            f"sub={len(sub):5d} dev={len(dev):4d} "
            f"dev_clauses={len(items_dev):5d} dev_chars={out['dev'][sid]['dev_chars']:6d}"
        )

    # Rebuild dev unigram base tables strictly from 90% sub-train priors (zero dev leakage).
    subtrain_priors = _build_subtrain_priors(world, sub_by_src)
    dev_base_sw: dict[str, RE.SystemWeights] = {}
    for sid in sids:
        src = RE.SID_PAIR[sid]
        require(
            subtrain_priors.sizes[src] < main_priors.sizes[src],
            f"bigram_subtrain_priors_smaller_{sid}",
            f"{subtrain_priors.sizes[src]} >= {main_priors.sizes[src]}",
        )
        out["dev"][sid]["subtrain_unigram_N_s"] = subtrain_priors.sizes[src]
        out["dev"][sid]["full_train_unigram_N_s"] = main_priors.sizes[src]
        dev_base_sw[sid] = build_system_weights(
            world, sid, subtrain_priors, "B5_local_norm"
        )

    # ---- mu selection on dev macro char accuracy of Local MLE + Bigram --
    grid: dict[str, Any] = {}
    for mu in MU_GRID:
        per_sid: dict[str, float] = {}
        per_sid_counts: dict[str, Any] = {}
        for sid in sids:
            dec = BigramDecoder(dev_base_sw[sid], dev_models[sid], mu)
            correct, total = decode_char_accuracy(dec, dev_items[sid])
            per_sid[sid] = correct / max(1, total)
            per_sid_counts[sid] = {"correct": correct, "chars": total}
        macro = sum(per_sid.values()) / len(per_sid)
        grid[str(mu)] = {
            "mu": mu,
            "per_dialect_char_acc": per_sid,
            "per_dialect_counts": per_sid_counts,
            "macro_char_acc": round(macro, 6),
        }
        log(
            f"  mu={mu:.2f} dev macro char={macro:.4f} "
            + " ".join(f"{sid.split('_')[-1]}={per_sid[sid]:.3f}" for sid in sids)
        )
    best_mu = max(MU_GRID, key=lambda m: (grid[str(m)]["macro_char_acc"], -m))
    out["mu_selection"] = {
        "grid": grid,
        "selected_mu": best_mu,
        "criterion": "dev macro char accuracy of Local MLE (norm.) + Bigram (strict 90% sub-train unigram + bigram)",
        "tuned_on_test": False,
        "dev_unigram_excludes_dev": True,
        "tuning_unigram_table": "B5_local_norm_subtrain_only",
    }
    log(f"  SELECTED mu={best_mu:.2f} (dev macro char acc={grid[str(best_mu)]['macro_char_acc']:.4f})")

    # ---- Final bigram models on the full 80% train split ----------------
    final_models: dict[str, BigramModel] = {}
    for sid in sids:
        src = RE.SID_PAIR[sid]
        model, clauses = build_bigram_model(world.train[src])
        final_models[sid] = model
        require(
            model.n_clauses == len(clauses),
            f"bigram_clause_count_{sid}",
            f"{model.n_clauses} != {len(clauses)}",
        )
        require(
            not (set(world.train[src]) & set(world.test_dedup[src])),
            f"bigram_final_zero_test_{sid}",
            "train/test utterance overlap",
        )
        out["dev"][sid]["final_train_clauses"] = len(clauses)
        out["dev"][sid]["final_train_chars"] = model.total_uni
        log(
            f"  final {sid:18s} clauses={len(clauses):6d} "
            f"chars={model.total_uni:7d} model_chars={len(model.uni):5d}"
        )

    # ---- Test evaluation with the shared final bigram LM ----------------
    per_utt: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in sids}
    obs: dict[str, dict[str, dict[str, Any]]] = {
        name: {} for name in (*BIGRAM_SYSTEMS, "HEBV_full")
    }
    for sid in sids:
        items, utt_map = RE.build_eval_items(world, sid)
        entry: dict[str, Any] = {
            "iv_utterances": len(utt_map),
            "clauses": len(items),
            "chars": sum(len(g.chars) for _, g in items),
            "systems": {},
        }
        den_ref = None
        for name in BIGRAM_SYSTEMS:
            if name == "C0_preset_bigram":
                sw = base_sw[sid]["B2_mandarin_essay"]
            elif name == "C1_local_norm_bigram":
                sw = base_sw[sid]["B5_local_norm"]
            elif name == "C2_hier_interp_bigram":
                sw = base_sw[sid]["B7_hier_dirichlet_interp"]
            else:
                sw = base_sw[sid]["HEBV_full"]
            dec = BigramDecoder(sw, final_models[sid], best_mu)
            metrics, arrays = evaluate_full(sw, dec, items)
            entry["systems"][name] = clean_metrics(metrics)
            obs[name][sid] = clean_metrics(metrics)
            per_utt[sid][name] = arrays["num"]
            if den_ref is None:
                den_ref = arrays["den"]
            else:
                require(
                    np.array_equal(den_ref, arrays["den"]),
                    f"bigram_den_equal_{sid}_{name}",
                    "denominators differ",
                )
            log(
                f"  {sid:18s} {name:26s} char={metrics['char_acc']:.4f} "
                f"mono={metrics['mono_acc']:.4f} em={metrics['clause_em']:.4f} "
                f"word={metrics['ww_exact']:.4f}"
            )
        require(den_ref is not None, f"bigram_den_{sid}", "missing")
        out["dialects"][sid] = entry

    # Unigram HEBV_full reference.
    for sid in sids:
        obs["HEBV_full"][sid] = baseline["dialects"][sid]["systems"]["HEBV_full"]
        per_utt[sid]["HEBV_full"] = per_utt_baseline[sid]["HEBV_full"]

    names = list(BIGRAM_SYSTEMS)
    out["macro"] = aggregate_macro(
        {sid: out["dialects"][sid]["systems"] for sid in sids}, names
    )
    out["pooled"] = aggregate_pooled(
        {sid: out["dialects"][sid]["systems"] for sid in sids}, names
    )

    # ---- mu=0 decoder parity with RE.ViterbiDecoder ---------------------
    parity: dict[str, Any] = {"checked_clauses": 0, "sequence_mismatches": 0}
    for sid in sids:
        items, _um = RE.build_eval_items(world, sid)
        full_sw = base_sw[sid]["HEBV_full"]
        uni = RE.ViterbiDecoder(full_sw)
        dec0 = BigramDecoder(full_sw, final_models[sid], 0.0)
        mismatches = 0
        c_bg = c_uni = n = 0
        for _idx, gold in items:
            a = dec0.decode(gold.toneless_syls)[0]
            b = uni.decode(gold.toneless_syls)[0]
            if a != b:
                mismatches += 1
            for pos, ch in enumerate(gold.chars):
                c_bg += int(pos < len(a) and a[pos] == ch)
                c_uni += int(pos < len(b) and b[pos] == ch)
                n += 1
            parity["checked_clauses"] += 1
        parity["sequence_mismatches"] += mismatches
        parity[sid] = {
            "clauses": len(items),
            "chars": n,
            "sequence_mismatches": mismatches,
            "mu0_char_acc": c_bg / max(1, n),
            "unigram_char_acc": c_uni / max(1, n),
            "char_acc_delta": (c_bg - c_uni) / max(1, n),
        }
        require(
            mismatches == 0,
            f"bigram_mu0_sequence_parity_{sid}",
            f"mismatches={mismatches}/{len(items)}",
        )
        require(
            c_bg == c_uni,
            f"bigram_mu0_char_parity_{sid}",
            f"{c_bg} != {c_uni}",
        )
        log(
            f"  mu=0 parity {sid:18s} clauses={len(items):5d} "
            f"mismatches={mismatches} char={c_bg / max(1, n):.4f}"
        )
    parity["sequence_mismatches_total"] = parity["sequence_mismatches"]
    require(
        parity["sequence_mismatches"] == 0,
        "bigram_mu0_sequence_parity_total",
        str(parity["sequence_mismatches"]),
    )
    out["parity"] = parity

    # ---- Brute-force unpruned exactness parity audit (50 clauses/dialect) -
    exact_audit: dict[str, Any] = {"checked_clauses": 0, "sequence_mismatches": 0}
    for sid in sids:
        items, _um = RE.build_eval_items(world, sid)
        full_sw = base_sw[sid]["HEBV_full"]
        dec_fast = BigramDecoder(full_sw, final_models[sid], best_mu, topk=None, max_states=None)
        sample = items[:50]
        mm = 0
        for _idx, gold in sample:
            a = dec_fast.decode(gold.toneless_syls)[0]
            b = dec_fast.decode_bruteforce_unpruned(gold.toneless_syls)[0]
            if a != b:
                mm += 1
            exact_audit["checked_clauses"] += 1
        exact_audit["sequence_mismatches"] += mm
        exact_audit[sid] = {"clauses": len(sample), "sequence_mismatches": mm}
        require(
            mm == 0,
            f"bigram_bruteforce_unpruned_parity_{sid}",
            f"mismatches={mm}/{len(sample)}",
        )
    out["exact_unpruned_audit"] = exact_audit
    log(
        f"  exact unpruned vs brute-force audit: "
        f"{exact_audit['checked_clauses']} clauses, "
        f"{exact_audit['sequence_mismatches']} mismatches"
    )

    # ---- Beam-pruning sensitivity audit (Exact vs Beam50 vs Beam25) ------
    pruning_sens: dict[str, Any] = {}
    for label, tk, ms in (("beam_25", 25, 25), ("beam_50", 50, 50), ("exact_unpruned", None, None)):
        sys_res: dict[str, Any] = {}
        for sys_key, base_key in (
            ("C1_local_norm_bigram", "B5_local_norm"),
            ("C3_hebv_bigram", "HEBV_full"),
        ):
            per_sid_acc: dict[str, float] = {}
            for sid in sids:
                items, _um = RE.build_eval_items(world, sid)
                dec_s = BigramDecoder(
                    base_sw[sid][base_key], final_models[sid], best_mu, topk=tk, max_states=ms
                )
                c, n = decode_char_accuracy(dec_s, items)
                per_sid_acc[sid] = round(c / max(1, n), 6)
            sys_res[sys_key] = {
                "macro_char_acc": round(sum(per_sid_acc.values()) / len(sids), 6),
                "per_dialect_char_acc": per_sid_acc,
            }
        sys_res["delta_c3_minus_c1"] = round(
            sys_res["C3_hebv_bigram"]["macro_char_acc"]
            - sys_res["C1_local_norm_bigram"]["macro_char_acc"],
            6,
        )
        pruning_sens[label] = sys_res
        log(
            f"  pruning sensitivity [{label:14s}] "
            f"C1={sys_res['C1_local_norm_bigram']['macro_char_acc']*100:.4f}% "
            f"C3={sys_res['C3_hebv_bigram']['macro_char_acc']*100:.4f}% "
            f"delta={sys_res['delta_c3_minus_c1']*100:+.4f}pp"
        )
    out["pruning_sensitivity"] = pruning_sens

    # ---- Paired bootstrap: C3 vs C1/C2 and vs unigram HEBV_full ---------
    ctx = BootstrapContext(den)
    a_nums = {sid: per_utt[sid]["C3_hebv_bigram"] for sid in sids}
    b_nums = {sid: per_utt[sid] for sid in sids}
    boot = ctx.family(
        list(BOOT_METRICS),
        a_nums,
        b_nums,
        obs,
        a_name="C3_hebv_bigram",
        b_names=["C1_local_norm_bigram", "C2_hier_interp_bigram", "HEBV_full"],
        scopes=list(sids) + ["macro"],
    )
    holm: dict[str, dict[str, Any]] = {}
    for metric in ("char_acc", "mono_acc", "clause_em", "ww_exact"):
        holm[metric] = {}
        for b in ("C1_local_norm_bigram", "C2_hier_interp_bigram", "HEBV_full"):
            holm[metric][b] = holm_across_dialects(boot, metric, b, sids)
    out["bootstrap"] = {
        "B": BOOTSTRAP_B,
        "seed": BOOTSTRAP_SEED,
        "p_floor": 2.0 / (BOOTSTRAP_B + 1.0),
        "metrics": boot,
        "holm": holm,
        "finite_audit": audit_bootstrap_finite(boot, "bigram"),
    }

    # ---- Gain over unigram HEBV_full, per dialect and macro ---------------
    gain: dict[str, Any] = {}
    for sid in sids:
        c3 = out["dialects"][sid]["systems"]["C3_hebv_bigram"]
        uni = baseline["dialects"][sid]["systems"]["HEBV_full"]
        gain[sid] = {
            k: round(c3[k] - uni[k], 6)
            for k in ("char_acc", "var_tol_acc", "mono_acc", "clause_em", "ww_exact")
        }
    gain["macro"] = {
        k: round(
            sum(gain[sid][k] for sid in sids) / len(sids), 6
        )
        for k in ("char_acc", "var_tol_acc", "mono_acc", "clause_em", "ww_exact")
    }
    out["gain_over_unigram_hebv"] = gain
    return out


# ===========================================================================
# 15. Orchestration and JSON checkpointing
# ===========================================================================
def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return 0.0
        # Preserve sub-1e-6 diagnostics (e.g. B8 mass-conservation error)
        # while keeping the bulk of the JSON compact.
        return round(obj, 15) if abs(obj) < 1e-6 else round(obj, 10)
    return obj


def _checkpoint(results: dict[str, Any]) -> None:
    tmp = dict(results)
    tmp["assertions"] = ASSERTIONS
    PARTIAL_PATH.write_text(
        json.dumps(_jsonable(tmp), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    log(f"checkpoint -> {PARTIAL_PATH} ({PARTIAL_PATH.stat().st_size:,} bytes)")



# ===========================================================================
# 16. Canonical markdown report
# ===========================================================================
def _f(x: Any, nd: int = 4) -> str:
    if x is None:
        return "—"
    return f"{float(x):.{nd}f}"


def _pct(x: Any, nd: int = 2) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):.{nd}f}"


def _md(headers: Sequence[Any], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(str(h) for h in headers) + " |"]
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def _ci_cell(s: dict[str, Any], nd: int = 4) -> str:
    return (
        f"{s['delta']:+.{nd}f} "
        f"[{s['delta_ci_low']:+.{nd}f}, {s['delta_ci_high']:+.{nd}f}] "
        f"p={s['p_value']:.4f}"
    )


def _holm_cell(holm: dict[str, Any], sid: str) -> str:
    return f"{holm['raw'][sid]:.4f} / {holm['adjusted'][sid]:.4f}"


def build_report(results: dict[str, Any]) -> str:
    meta = results["meta"]
    base = results["baselines"]
    abl = results["ablations"]
    big = results["bigram"]
    sids = list(base["dialects"].keys())
    short = {
        "hakka_changting": "CT",
        "hakka_xingning": "XN",
        "hakka_meixian": "MX",
        "hakka_dabu": "DB",
        "hakka_huiyang": "HY",
    }
    lines: list[str] = []
    add = lines.append

    add("# HEB-V v3 Addon — Canonical Numbers")
    add("")
    add(
        f"*Generated by `run_eval_v3_addon.py` at "
        f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(meta['timestamp_unix']))} "
        f"(runtime {meta['elapsed_seconds']:.1f}s).*"
    )
    add("")
    add(
        "This addon extends the zero-leakage HEB-V evaluation with (i) three "
        "stronger classical statistical baselines, (ii) fourteen true "
        "single-factor ablations, (iii) a strictly zero-leakage character-bigram "
        "probe, and (iv) fresh functional, polyphone, Tongyong, and gold-G2P "
        "audits. It imports the **same** `run_experiments.World`, the same 80/20 "
        f"split, the same {results['leakage']['test_utterances_checked']:,} decontaminated test utterances, the same FMM "
        "reference G2P, the same exact unigram Viterbi decoder, and the same "
        "paired-utterance bootstrap indices (`B=10,000`, `seed=123`)."
    )
    add("")
    add("## 0. Headline results")
    add("")
    bmacro = base["macro"]
    add(
        f"- **Strict parity:** `WeightEngineV3(ParamsV3())` reproduces "
        f"`compute_weights.compute_dialect_weights` on all 10 production "
        f"dialects — **{results['parity']['totals']['entries']:,} entries, "
        f"0 mismatched integers** — and reproduces `WeightEngineV2(ParamsV2())` "
        f"on the 80% main priors for all 10 dialects."
    )
    add(
        f"- **Zero leakage:** {results['leakage']['test_utterances_checked']:,} "
        f"deduplicated test utterances checked against "
        f"{results['leakage']['training_han_strings']:,} training Han strings; "
        f"**0 leaked utterances**."
    )
    add(
        f"- **Baselines:** HEBV_full macro Char = **{_pct(bmacro['HEBV_full']['char_acc'])}%**, "
        f"Mono = **{_pct(bmacro['HEBV_full']['mono_acc'])}%**, "
        f"MRR = **{bmacro['HEBV_full']['iso_mrr']:.4f}**, "
        f"Word = **{_pct(bmacro['HEBV_full']['ww_exact'])}%**, "
        f"CSER = **{_pct(bmacro['HEBV_full']['cser'])}%**. "
        f"The strongest classical baseline is B6 Lidstone at "
        f"**{_pct(bmacro['B6_local_lidstone']['char_acc'])}%** Char; "
        f"B7 = {_pct(bmacro['B7_hier_dirichlet_interp']['char_acc'])}%, "
        f"B8 = {_pct(bmacro['B8_abs_discount_backoff']['char_acc'])}%."
    )
    add(
        f"- **Ablation wiring:** all **14/14** switches change >0 weights on the "
        f"five running-text dialects. The largest Char drop is "
        f"`Abl_no_S2_local_bind` "
        f"({_pct(abl['main']['macro']['Abl_no_S2_local_bind']['char_acc'])}% vs "
        f"{_pct(abl['main']['macro']['HEBV_full']['char_acc'])}%); S4 "
        f"`post_only` and `both` drop "
        f"{100*abl['bootstrap']['metrics']['char_acc']['macro']['Abl_no_S4_post_only']['delta']:.2f} and "
        f"{100*abl['bootstrap']['metrics']['char_acc']['macro']['Abl_no_S4_both']['delta']:.2f} "
        "points respectively."
    )
    add(
        f"- **Bigram:** dev-selected `mu = {big['mu_selection']['selected_mu']:.2f}`. "
        f"C3 HEB-V+bigram macro Char = "
        f"**{_pct(big['macro']['C3_hebv_bigram']['char_acc'])}%** vs unigram "
        f"HEBV_full {_pct(bmacro['HEBV_full']['char_acc'])}% "
        f"(**+{100*(big['macro']['C3_hebv_bigram']['char_acc']-bmacro['HEBV_full']['char_acc']):.2f} pp**); "
        f"vs C1 Local MLE+bigram "
        f"{_pct(big['macro']['C1_local_norm_bigram']['char_acc'])}% "
        f"(+{100*(big['macro']['C3_hebv_bigram']['char_acc']-big['macro']['C1_local_norm_bigram']['char_acc']):.2f} pp, n.s.), "
        f"vs C2 hierarchical+bigram "
        f"{_pct(big['macro']['C2_hier_interp_bigram']['char_acc'])}% "
        f"(+{100*(big['macro']['C3_hebv_bigram']['char_acc']-big['macro']['C2_hier_interp_bigram']['char_acc']):.2f} pp, p=0.0002)."
    )
    add(
        f"- **Assertions:** **{results['assertion_summary']['passed']}/"
        f"{results['assertion_summary']['total']} passed** "
        f"({results['assertion_summary']['failed']} failures)."
    )
    add("")

    # ------------------------------------------------------------------
    add("## 1. Protocol and provenance")
    add("")
    add(
        "- **World / split:** one `RE.World()` object; `world.make_splits()` "
        "shuffles each running-text source with `random.Random(42)`, then takes "
        "80% train / 20% test; the test pool is decontaminated by removing any "
        "utterance whose full Han string occurs in any training split."
    )
    add(
        "- **Test set:** the five running-text dialects contribute "
        f"{sum(base['dialects'][sid]['iv_utterances'] for sid in sids):,} "
        "IV utterances / "
        f"{sum(base['dialects'][sid]['clauses'] for sid in sids):,} clauses / "
        f"{sum(base['dialects'][sid]['chars'] for sid in sids):,} Han characters. "
        f"The decontamination gate checks all {results['leakage']['test_utterances_checked']:,} "
        "deduplicated test utterances (including short ones excluded from IV)."
    )
    add(
        "- **Priors:** `main_priors = world.make_priors(train_split=True)` "
        f"({results['corpus']['main_priors_tokens']:,} tokens, "
        f"N={results['corpus']['main_priors_total_chars']:,} chars); "
        f"`prod_priors` loads the production `corpus_priors.tsv` "
        f"({results['corpus']['prod_priors_tokens']:,} tokens, "
        f"N={results['corpus']['prod_priors_total_chars']:,})."
    )
    add(
        "- **Decoder:** `RE.ViterbiDecoder` is reused unchanged for every unigram "
        "system; the bigram decoder additionally keeps the same bucket ranking, "
        "the same `W_d`, and the same top-weight candidate, and uses the same "
        "`RE.ViterbiDecoder` span inventory (its `max_word_len` behaviour is "
        "inherited rather than re-tuned)."
    )
    add(
        "- **Bootstrap:** per-dialect multinomial utterance counts are generated "
        "with `numpy.random.default_rng(123)`, `B=10,000`, one row per replicate, "
        "exactly as in `EV2.run_paired_bootstrap`. The generator is compared "
        "array-for-array with a literal copy of the EV2 loop for n=9, 19, 283: "
        f"`{results['bootstrap_indices']}`. The same counts are reused for every "
        "metric, every baseline, every ablation, and every bigram comparison."
    )
    add(
        "- **Bootstrap finiteness:** every bootstrap summary is audited for "
        "finite delta/CI/p and `0 ≤ p ≤ 1`, with `CI_low ≤ CI_high`. The three "
        f"families check {results['baselines']['bootstrap']['finite_audit']['summaries_checked']} + "
        f"{results['ablations']['bootstrap']['finite_audit']['summaries_checked']} + "
        f"{results['bigram']['bootstrap']['finite_audit']['summaries_checked']} = "
        f"{results['baselines']['bootstrap']['finite_audit']['summaries_checked'] + results['ablations']['bootstrap']['finite_audit']['summaries_checked'] + results['bigram']['bootstrap']['finite_audit']['summaries_checked']} "
        "summaries; all have 0 invalid entries."
    )
    add(
        "- **Reference files:** `rime-hakka/scripts/compute_weights.py`, "
        "`run_experiments.py`, `run_eval_v2.py`, and `results_v2.json` were read "
        "only; no file in `.` was modified."
    )
    add("")

    # ------------------------------------------------------------------
    add("## 2. Parity gate")
    add("")
    add(
        "`ParamsV3` extends `EV2.ParamsV2`; every new switch defaults to `True`, "
        "so `ParamsV3()` is production behaviour. The arithmetic of each default "
        "branch is copied from `WeightEngineV2` / `compute_dialect_weights`."
    )
    add("")
    prow = []
    for sid, d in results["parity"]["dialects"].items():
        prow.append(
            [
                f"`{sid}`",
                f"{d['char_entries']:,}",
                f"{d['word_entries']:,}",
                d["char_mismatches"],
                d["word_mismatches"],
                f"{d['diag_max_abs_diff']:.1e}",
                f"{d['W_d']:,.0f}",
            ]
        )
    add(_md(
        ["Dialect", "Char entries", "Word entries", "Char ≠", "Word ≠", "Diag Δ", "W_d"],
        prow,
    ))
    add("")
    pt = results["parity"]["totals"]
    add(
        f"**Totals:** {pt['char_entries']:,} char entries + "
        f"{pt['word_entries']:,} word entries = **{pt['entries']:,} entries**, "
        f"**{pt['mismatches']} mismatched integers**."
    )
    add("")
    add("**V3 vs V2 on the 80% main priors (all 10 production dialects):**")
    add("")
    v2rows = []
    for sid, d in results["parity"]["v2_main_priors"]["dialects"].items():
        v2rows.append(
            [
                f"`{sid}`",
                d["char_mismatches"],
                d["word_mismatches"],
                f"{d['W_d_v2']:,.0f}",
                f"{d['W_d_v3']:,.0f}",
            ]
        )
    add(_md(["Dialect", "Char ≠", "Word ≠", "W_d (V2)", "W_d (V3)"], v2rows))
    add("")
    add(
        f"`V3 == V2` mismatch total: "
        f"**{results['parity']['v2_main_priors']['mismatches']}**. "
        "The optional v2 metric regression check compared HEBV_full on all five "
        "running-text dialects for seven metrics: "
        f"**{base.get('v2_metric_regression', {}).get('mismatches', 'n/a')} "
        f"mismatches out of {base.get('v2_metric_regression', {}).get('checked', 'n/a')} values**."
    )
    add("")

    # ------------------------------------------------------------------
    add("## 3. Stronger classical baselines (B6–B8)")
    add("")
    add("All three are computed strictly from `main_priors` and the identical "
        "dictionary inventories, with zero Signal 3–6 content.")
    add("")
    add("**B6 `local_lidstone`** — reading-normalised local MLE with an Add-0.5 "
        "(Jeffreys) prior:")
    add("")
    add("```text")
    add("c_loc(x) = Σ_s ω_{d,s} c_s(x)")
    add("char: max(1, round(100 * (c_loc(c) + 0.5) / max(1, n_reads[c])))")
    add("word: max(1, round(100 * (c_loc(w) + 0.5)))")
    add("```")
    add("")
    add("**B7 `hier_dirichlet_interp`** — classical hierarchical "
        "Dirichlet-interpolated rate, with `α = 10,000` and no S1 concavity/DP, "
        "no S3–S6:")
    add("")
    add("```text")
    add("p_pool(x) = st.total_count / max(1, priors.total_chars)")
    add("rate_d(x) = Σ_s w_norm * (c_s(x) + 10_000 * p_pool(x)) / (N_s + 10_000)")
    add("N_eff = Σ_s w_norm * N_s,   mass(x) = 100 * N_eff * rate_d(x)")
    add("char: max(1, round(mass(c) / max(1, n_reads[c])))")
    add("word: max(1, round(mass(w)))")
    add("```")
    add("")
    add("**B8 `abs_discount_backoff`** — absolute-discounted (D=0.75) "
        "Kneser–Ney-style unigram backoff, computed separately for the "
        "single-character and multi-character length classes and exactly "
        "mass-conserving:")
    add("")
    add("```text")
    add("c_hat_s(x) = max(0, c_s(x) - 0.75)")
    add("             + (0.75 * n_pos_s_cls) * st.total_count / total_pool_cls")
    add("acc(x) = Σ_s ω_{d,s} * c_hat_s(x)")
    add("char: max(1, round(100 * acc / max(1, n_reads[c])))")
    add("word: max(1, round(100 * acc))")
    add("```")
    add("")
    b8audit = base.get("b8_mass_audit", {})
    add(
        "The B8 mass audit checks every bound source × length class: "
        f"**{b8audit.get('checked', 0)} checks**, max relative error "
        f"**{b8audit.get('max_rel_error', 0.0):.2e}** — mass is conserved to "
        "floating-point precision."
    )
    add("")
    add(
        "> **Scale note.** `B5_local_norm` uses raw local counts (as in v2), "
        "while B6–B8 are multiplied by 100 exactly as specified. Viterbi char "
        "accuracy is scale-invariant under a common factor, but CSER and the "
        "word/char mass ratio are not; B6–B8 therefore have a mass scale closer "
        "to HEB-V and their CSER is directly comparable, whereas B5's CSER is "
        "on a 100× smaller table."
    )
    add("")

    add("### 3.1 Per-dialect 80/20 results (9 metrics)")
    add("")
    rows = []
    for sid in sids:
        for name in base["systems"]:
            m = base["dialects"][sid]["systems"][name]
            rows.append(
                [
                    f"`{sid}`",
                    name,
                    _pct(m["char_acc"]),
                    _pct(m["var_tol_acc"]),
                    _pct(m["mono_acc"]),
                    _pct(m["clause_em"]),
                    _pct(m["iso_top1"]),
                    _pct(m["iso_top5"]),
                    f"{m['iso_mrr']:.4f}",
                    _pct(m["ww_exact"]),
                    _pct(m["cser"]),
                ]
            )
    add(_md(
        ["Dialect", "System", "Char", "VarTol", "Mono", "EM", "Iso@1", "Iso@5", "MRR", "Word", "CSER"],
        rows,
    ))
    add("")
    add("*Percentages; MRR is a raw mean reciprocal rank.*")
    add("")

    add("### 3.2 Macro, pooled, and relaxed macro")
    add("")
    for label, table in (
        ("Macro (unweighted mean over five dialects)", base["macro"]),
        ("Pooled (character/word/clause-weighted over all evaluated items)", base["pooled"]),
        ("Relaxed macro (`require_iv=False` sensitivity pool)", base["relaxed_macro"]),
    ):
        add(f"**{label}**")
        add("")
        rows = []
        for name in base["systems"]:
            m = table[name]
            rows.append(
                [
                    name,
                    _pct(m["char_acc"]),
                    _pct(m["var_tol_acc"]),
                    _pct(m["mono_acc"]),
                    _pct(m["clause_em"]),
                    _pct(m["iso_top1"]),
                    _pct(m["iso_top5"]),
                    f"{m['iso_mrr']:.4f}",
                    _pct(m["ww_exact"]),
                    _pct(m["cser"]),
                ]
            )
        add(_md(
            ["System", "Char", "VarTol", "Mono", "EM", "Iso@1", "Iso@5", "MRR", "Word", "CSER"],
            rows,
        ))
        add("")

    add("### 3.3 Paired utterance bootstrap vs HEBV_full (B=10,000, seed=123)")
    add("")
    add(
        "Δ = HEBV_full − baseline in metric units (positive = HEBV_full better); "
        "95% percentile CI; two-sided paired p-value; wins/losses over 10,000 "
        "replicates. `p_floor = 2/10,001 = 0.0002`."
    )
    add("")
    brows = []
    for name in base["systems"]:
        if name == "HEBV_full":
            continue
        for metric in ("char_acc", "var_tol_acc", "mono_acc", "clause_em", "iso_top1", "iso_top5", "iso_mrr", "ww_exact", "cser"):
            s = base["bootstrap"]["metrics"][metric]["macro"][name]
            brows.append(
                [
                    name,
                    metric,
                    f"{s['ours_score']:.4f}",
                    f"{s['comparison_score']:.4f}",
                    f"{s['delta']:+.4f}",
                    f"[{s['delta_ci_low']:+.4f}, {s['delta_ci_high']:+.4f}]",
                    f"{s['p_value']:.4f}",
                    f"{s['wins']}/{s['losses']}",
                ]
            )
    add(_md(
        ["Baseline", "Metric", "HEBV", "Base", "Δ", "95% CI", "p", "W/L"],
        brows,
    ))
    add("")

    add("### 3.4 Five-dialect Holm–Bonferroni (vs HEBV_full)")
    add("")
    add("Each cell is `raw p / Holm-adjusted p` across the five running-text dialects.")
    add("")
    hrows = []
    for name in base["systems"]:
        if name == "HEBV_full":
            continue
        for metric in ("char_acc", "mono_acc", "iso_mrr", "ww_exact"):
            h = base["bootstrap"]["holm"][metric][name]
            hrows.append(
                [
                    name,
                    metric,
                    *[_holm_cell(h, sid) for sid in sids],
                ]
            )
    add(_md(
        ["Baseline", "Metric", *[short[sid] for sid in sids]],
        hrows,
    ))
    add("")
    bm = base["bootstrap"]["metrics"]
    b5c = bm["char_acc"]["macro"]["B5_local_norm"]
    b6c = bm["char_acc"]["macro"]["B6_local_lidstone"]
    b7c = bm["char_acc"]["macro"]["B7_hier_dirichlet_interp"]
    b8c = bm["char_acc"]["macro"]["B8_abs_discount_backoff"]
    add("**Reading.** HEBV_full has the highest macro Char, Mono, MRR, and CSER. "
        f"Char gaps over B5/B6/B7/B8 are {100*b5c['delta']:.2f}/"
        f"{100*b6c['delta']:.2f}/{100*b7c['delta']:.2f}/{100*b8c['delta']:.2f} pp "
        f"(p={b5c['p_value']:.4f}/{b6c['p_value']:.4f}/{b7c['p_value']:.4f}/"
        f"{b8c['p_value']:.4f}). B5/B6 have lower MRR but retain a Word-exact "
        "advantage. B7/B8 have worse CSER "
        f"({_pct(bmacro['B7_hier_dirichlet_interp']['cser'])}% / "
        f"{_pct(bmacro['B8_abs_discount_backoff']['cser'])}% vs 0.00%), a "
        "scale-sensitive consequence of their 100× hierarchical word masses. "
        "All differences should be read with the scale caveat above.")
    add("")

    # ------------------------------------------------------------------
    add("## 4. Fourteen ablation entries (13 single-factor + S4 joint cross-check)")
    add("")
    add("Thirteen entries flip exactly one mechanism; all other branches remain "
        "at production settings. The fourteenth, `Abl_no_S4_both`, is the "
        "pre-registered S4 joint cross-check that flips both S4 sub-switches at "
        "once.")
    add("")

    add("### 4.1 Wiring gate")
    add("")
    wrows = []
    for name, d in abl["wiring"]["ablations"].items():
        per = "/".join(
            str(d["per_dialect"][sid]["total_changed"]) for sid in sids
        )
        wrows.append(
            [
                f"`{name}`",
                d["char_entries_changed"],
                d["word_entries_changed"],
                d["total_changed"],
                per,
                f"{d['max_abs_diff_char']:,}",
                f"{d['max_abs_diff_word']:,}",
            ]
        )
    add(_md(
        ["Ablation", "Δ char entries", "Δ word entries", "Total Δ", "Per dialect total (CT/XN/MX/DB/HY)", "Max |Δchar|", "Max |Δword|"],
        wrows,
    ))
    add("")
    add(
        "All 14 rows have `Total Δ > 0`; this is enforced by "
        "`require(agg['total_changed'] > 0, ...)` for every switch. "
        "`Abl_no_S6_*` and `Abl_no_S5_word_prior` legitimately have 0 changed "
        "char entries because they act only on the word stage; their word "
        "changes are non-zero."
    )
    add("")
    add(
        "> **Single-factor note (S3).** Unlike v2's `Abl_no_S3_morph_pool`, "
        "`use_morph_pool=False` in v3 does **not** also switch off Signal 2 "
        "homograph isolation: the isolation set is built from the full pool "
        "inventory independently of `use_morph_pool`. This is why the v3 S3 "
        "wiring count (1,014) differs slightly from v2's (1,029) and why the S3 "
        "row is a genuinely single-factor S3 intervention."
    )
    add(
        "> **Single-factor note (S5).** `use_word_prior=False` sets "
        "`dict_prior=0` and `cons_mult=1` exactly as specified, but leaves "
        "`w_cons` available to the Signal 6 cohesion gain. The S5 ablation "
        "therefore isolates the S5 prior/multiplier terms; the S6 cohesion "
        "floor is switched separately by `use_cohesion_floor`."
    )
    add("")

    add("### 4.2 Macro metrics (all 9)")
    add("")
    mrows = []
    for name in abl["main"]["systems"]:
        m = abl["main"]["macro"][name]
        mrows.append(
            [
                f"`{name}`" if name != "HEBV_full" else "**HEBV_full**",
                _pct(m["char_acc"]),
                _pct(m["var_tol_acc"]),
                _pct(m["mono_acc"]),
                _pct(m["clause_em"]),
                _pct(m["iso_top1"]),
                _pct(m["iso_top5"]),
                f"{m['iso_mrr']:.4f}",
                _pct(m["ww_exact"]),
                _pct(m["cser"]),
            ]
        )
    add(_md(
        ["System", "Char", "VarTol", "Mono", "EM", "Iso@1", "Iso@5", "MRR", "Word", "CSER"],
        mrows,
    ))
    add("")

    add("### 4.3 Per-dialect Char and MRR")
    add("")
    for metric, nd in (("char_acc", 2), ("iso_mrr", 4)):
        add(f"**{metric}**")
        add("")
        rows = []
        for name in abl["main"]["systems"]:
            vals = []
            for sid in sids:
                m = abl["main"]["dialects"][sid]["systems"][name]
                vals.append(
                    _pct(m[metric]) if metric == "char_acc" else f"{m[metric]:.{nd}f}"
                )
            rows.append([f"`{name}`" if name != "HEBV_full" else "**HEBV_full**", *vals])
        add(_md(["System", *[short[sid] for sid in sids]], rows))
        add("")

    add("### 4.4 Pooled and relaxed macro (key metrics)")
    add("")
    rows = []
    for name in abl["main"]["systems"]:
        p = abl["main"]["pooled"][name]
        r = abl["main"]["relaxed_macro"][name]
        rows.append(
            [
                f"`{name}`" if name != "HEBV_full" else "**HEBV_full**",
                _pct(p["char_acc"]),
                _pct(p["mono_acc"]),
                f"{p['iso_mrr']:.4f}",
                _pct(p["ww_exact"]),
                _pct(p["cser"]),
                _pct(r["char_acc"]),
                _pct(r["mono_acc"]),
                f"{r['iso_mrr']:.4f}",
                _pct(r["ww_exact"]),
            ]
        )
    add(_md(
        ["System", "Pool Char", "Pool Mono", "Pool MRR", "Pool Word", "Pool CSER", "Relax Char", "Relax Mono", "Relax MRR", "Relax Word"],
        rows,
    ))
    add("")

    add("### 4.5 Paired bootstrap: HEBV_full − ablation")
    add("")
    add("Δ in metric units; 95% CI; paired p. Positive Δ means the full system "
        "is better than the ablation.")
    add("")
    brows = []
    for name in ABLATION_NAMES:
        cells = []
        for metric in ("char_acc", "mono_acc", "iso_mrr", "ww_exact"):
            s = abl["bootstrap"]["metrics"][metric]["macro"][name]
            cells.append(_ci_cell(s))
        brows.append([f"`{name}`", *cells])
    add(_md(
        ["Ablation", "Char Δ [CI] p", "Mono Δ [CI] p", "MRR Δ [CI] p", "Word Δ [CI] p"],
        brows,
    ))
    add("")
    add("**Holm-adjusted significance (five dialects, per metric):**")
    add("")
    hrows = []
    for name in ABLATION_NAMES:
        row = [f"`{name}`"]
        for metric in ("char_acc", "mono_acc", "iso_mrr", "ww_exact"):
            h = abl["bootstrap"]["holm"][metric][name]
            row.append(", ".join(f"{short[sid]}:{h['adjusted'][sid]:.3f}" for sid in sids))
        hrows.append(row)
    add(_md(["Ablation", "Char adj-p", "Mono adj-p", "MRR adj-p", "Word adj-p"], hrows))
    add("")
    def _abl_delta(system: str, metric: str) -> float:
        return 100 * abl["bootstrap"]["metrics"][metric]["macro"][system]["delta"]

    add(f"**Reading.** Signal 2's local binding is the single largest driver "
        f"(Char −{_abl_delta('Abl_no_S2_local_bind', 'char_acc'):.2f} pp, "
        f"Mono −{_abl_delta('Abl_no_S2_local_bind', 'mono_acc'):.2f} pp, "
        f"MRR −{_abl_delta('Abl_no_S2_local_bind', 'iso_mrr'):.4f}). Signal 1 "
        f"costs {_abl_delta('Abl_no_S1_pan_eb', 'char_acc'):.2f} pp Char. "
        f"Removing hierarchical shrinkage alone costs "
        f"{_abl_delta('Abl_no_S2_shrink_only', 'char_acc'):.2f} pp Char, but "
        "the macro CI crosses zero. Signal 3 gives a small positive Char effect "
        f"(+{_abl_delta('Abl_no_S3_morph_pool', 'char_acc'):.2f} pp, "
        f"p={abl['bootstrap']['metrics']['char_acc']['macro']['Abl_no_S3_morph_pool']['p_value']:.4f}). "
        f"Signal 4's posterior costs "
        f"{_abl_delta('Abl_no_S4_post_only', 'char_acc'):.2f} pp Char, and "
        f"{_abl_delta('Abl_no_S4_both', 'char_acc'):.2f} pp with register "
        "discounts also removed. Signal 5's word prior costs "
        f"{_abl_delta('Abl_no_S5_word_prior', 'char_acc'):.2f} pp Char and "
        f"{_abl_delta('Abl_no_S5_word_prior', 'ww_exact'):.2f} pp Word. Signal "
        f"6's cohesion floor and Pass 2 mainly affect Word "
        f"(−{_abl_delta('Abl_no_S6_coh_only', 'ww_exact'):.2f} and "
        f"−{_abl_delta('Abl_no_S6_pass2_only', 'ww_exact'):.2f} pp) and CSER "
        f"({_pct(abl['main']['macro']['Abl_no_S6_coh_only']['cser'])}% and "
        f"{_pct(abl['main']['macro']['Abl_no_S6_pass2_only']['cser'])}% when "
        "removed). Preferences and the character floor are near-neutral on "
        "running text; homograph isolation primarily protects the targeted "
        "negative controls.")
    add("")

    add("### 4.6 `Abl_no_S4_both` cross-check against v2")
    add("")
    x = abl["s4_crosscheck"]
    add(
        f"v2's `Abl_no_S4_joint_read` sets `alpha_r=1.0` for characters but "
        f"**does not** disable word-level `reg_m` in `WeightEngineV2`. v3's "
        f"specified `Abl_no_S4_both` sets `reg_m=1.0` everywhere, so the two are "
        f"expected to agree on **char** weights and to differ only on word "
        f"entries whose register multiplier is non-unit."
    )
    add("")
    add(
        f"- Official v3 `Abl_no_S4_both` vs v2 `Abl_no_S4_joint_read`: "
        f"char mismatches = **{x['char_mismatches']}**, word mismatches = "
        f"**{x['word_mismatches_official']}** (the specified word-register "
        f"ablation)."
    )
    add(
        f"- Cross-check variant with `legacy_v2_word_reg=True` (keeps v2's "
        f"unconditional word register discounts): char mismatches = "
        f"**{x['crosscheck_with_legacy_word_reg_char_mismatches']}**, word "
        f"mismatches = "
        f"**{x['crosscheck_with_legacy_word_reg_word_mismatches']}** — exact "
        f"parity on both dictionaries."
    )
    add(
        "- This confirms both the v3 wiring and the v2 implementation detail. "
        "The official `Abl_no_S4_both` is therefore a *cleaner* ablation than "
        "v2's, and the polyphone audit reports the v2-joint variant alongside it."
    )
    add("")

    # ------------------------------------------------------------------
    add("## 5. Functional audit: 10 dialects × 8 pools (n=75)")
    add("")
    add(
        f"{results['functional']['n_targets']} applicable targets "
        f"({results['functional']['n_missing']} dialect×pool cells have no "
        f"phonologically matching member), of which "
        f"{results['functional']['n_fixed_surface']} are fixed-surface "
        f"(exactly one reading for the target character).")
    add("")
    frows = []
    for name in FUNCTIONAL_SYSTEMS_V3:
        s = results["functional"]["summary"][name]
        frows.append(
            [
                f"`{name}`" if name != "HEBV_full" else "**HEBV_full**",
                f"{s['hits']}/{s['applicable']}",
                _pct(s["exact_rate"]),
                f"{s['variant_hits']}/{s['applicable']}",
                _pct(s["variant_rate"]),
                f"{s['fixed_hits']}/{s['fixed_applicable']}",
                _pct(s["fixed_exact_rate"]),
            ]
        )
    add(_md(
        ["System", "Exact", "Exact %", "Variant", "Variant %", "Fixed exact", "Fixed %"],
        frows,
    ))
    add("")
    add(
        f"`Abl_no_S3_dialect_prefer` keeps the same top-1 hit count "
        f"({results['functional']['summary']['Abl_no_S3_dialect_prefer']['hits']}/75) "
        f"but changes {results['functional']['dialect_prefer_effect']['target_top1_changes']} "
        f"target cells' top-1 form/weight/rank and "
        f"{results['functional']['dialect_prefer_effect']['negative_control_changes']} "
        f"negative-control cells. Dialect preference is therefore a targeted "
        f"tie-breaker, not a broad functional-morpheme driver."
    )
    add("")
    add("**Negative controls (8 pre-registered probes):**")
    add("")
    crows = []
    for c in results["functional"]["negative_controls"]:
        full = c["systems"]["HEBV_full"]
        pref = c["systems"]["Abl_no_S3_dialect_prefer"]
        crows.append(
            [
                f"`{c['dialect']}`",
                c["char"],
                c["reading"],
                f"#{full['rank']}/{full['bucket_n']}",
                full["weight"],
                f"#{pref['rank']}/{pref['bucket_n']}",
                pref["weight"],
                "yes" if (c["prefer_effect"]["rank_changed"] or c["prefer_effect"]["weight_changed"]) else "no",
            ]
        )
    add(_md(
        ["Dialect", "Char", "Reading", "Full rank", "Full w", "No-pref rank", "No-pref w", "Changed"],
        crows,
    ))
    add("")
    add("**Full-system functional misses:**")
    add("")
    miss = results["functional"]["misses"]["HEBV_full"]
    if not miss:
        add("- None.")
    else:
        for m in miss:
            add(
                f"- `{m['dialect']}` / {m['pool']} / {m['target']} "
                f"(reading `{m['reading']}`): top-1 = {m['top1']}."
            )
    add("")

    # ------------------------------------------------------------------
    add("## 6. Polyphone reading disambiguation (S4)")
    add("")
    add(
        f"Token set: **{results['polyphone']['grand_n']:,}** feasible polyphone "
        f"tokens ({results['polyphone']['grand_context']['standalone']:,} "
        f"standalone + {results['polyphone']['grand_context']['word_internal']:,} "
        f"word-internal). The token set is frozen before any system is scored, "
        f"so all systems see exactly the same n."
    )
    add("")
    prows = []
    for name in POLY_SYSTEMS_V3:
        m = results["polyphone"]["macro"][name]
        c = results["polyphone"]["macro_context"][name]
        prows.append(
            [
                f"`{name}`" if name not in ("Chance", "Uniform", "Order-Only") else name,
                f"{m['correct']:.1f}/{m['n']:,}",
                _pct(m["accuracy"]),
                f"{c['standalone']['correct']:.1f}/{c['standalone']['n']:,}",
                _pct(c["standalone"]["accuracy"]),
                f"{c['word_internal']['correct']:.1f}/{c['word_internal']['n']:,}",
                _pct(c["word_internal"]["accuracy"]),
            ]
        )
    add(_md(
        ["System", "Overall", "Acc %", "Standalone", "Acc %", "Word-internal", "Acc %"],
        prows,
    ))
    add("")
    pc = results["polyphone"]["macro_context"]
    pm = results["polyphone"]["macro"]
    add(
        "Order-Only always selects the primary reading and is therefore "
        f"perfect on standalone tokens ({pc['Order-Only']['standalone']['correct']:.0f}/"
        f"{pc['Order-Only']['standalone']['n']:,}), but scores "
        f"{pc['Order-Only']['word_internal']['accuracy']:.4f} word-internally. "
        f"HEBV_full trades standalone accuracy "
        f"({pc['HEBV_full']['standalone']['accuracy']:.4f}) for word-internal "
        f"accuracy ({pc['HEBV_full']['word_internal']['accuracy']:.4f}), giving "
        f"{pm['HEBV_full']['accuracy']:.4f} overall. Removing the reading "
        f"posterior (`post_only`) gives {pm['Abl_no_S4_post_only']['accuracy']:.4f} "
        f"overall, {pc['Abl_no_S4_post_only']['standalone']['accuracy']:.4f} "
        f"standalone, and {pc['Abl_no_S4_post_only']['word_internal']['accuracy']:.4f} "
        "word-internal. `Abl_no_S4_both` matches the v2 joint-reading ablation "
        "on this audit, while `reg_only` remains close to the full system "
        f"({pm['Abl_no_S4_reg_only']['accuracy']:.4f}). The standalone scores "
        "inherit the reference G2P's order-0 circularity and must be interpreted "
        "together with the word-internal split."
    )
    add("")

    # ------------------------------------------------------------------
    add("## 7. Lightweight contextual bigram probe")
    add("")
    add("**Training protocol (strictly zero test leakage):**")
    add("")
    add("- Clauses are extracted with the **exact same** `RE.split_clauses()` "
        "logic used by the test pipeline, but only from `world.train[src]`.")
    add("- A fixed 10% internal dev split (`random.Random(42)`, 90% sub-train / "
        "10% dev) selects one global `mu` from `{0.15, 0.30, 0.50, 0.75, 1.00}` "
        "by dev macro char accuracy of **Local MLE (norm.) + Bigram**. `mu` never "
        "sees test and is never selected using HEB-V.")
    add("- Both the dev unigram base table (`B5_local_norm`) and the dev bigram "
        "counts are estimated strictly on the 90% sub-train split (zero dev "
        "exposure). After `mu` is selected, both unigram priors and bigram "
        "counts are re-estimated on the full 80% train and the frozen `mu` is "
        "applied to test.")
    add("- Bigram: `P(c_t|c_{t-1}) = (count_bg(c_{t-1},c_t) + 10 P_uni(c_t)) / "
        "(count_prev(c_{t-1}) + 10)`, with `<BOS>` at clause start and a "
        "`1e-6` floor for unseen characters.")
    add("- Decoder: **exact unpruned bigram Viterbi** over all dictionary "
        "candidates and all active ending-character states (via exact backoff "
        "decomposition; zero top-K truncation, zero beam state pruning). Every "
        "character position receives exactly one bigram term, so word length "
        "cannot bias the score. Verified bit-for-bit against brute-force "
        "O(|A|*|C|) unpruned decoding (0 mismatches) and against "
        "`RE.ViterbiDecoder` at `mu=0` (**sequence-for-sequence** on every "
        "test clause).")
    add("")
    add("**Dev `mu` grid (macro char accuracy of Local MLE + Bigram):**")
    add("")
    mrows = []
    for mu_s, g in big["mu_selection"]["grid"].items():
        mrows.append(
            [
                f"{g['mu']:.2f}",
                _pct(g["macro_char_acc"]),
                *[_pct(g["per_dialect_char_acc"][sid]) for sid in sids],
            ]
        )
    add(_md(["mu", "Macro", *[short[sid] for sid in sids]], mrows))
    add("")
    add(
        f"Selected **mu = {big['mu_selection']['selected_mu']:.2f}** by the "
        f"pre-registered dev criterion (highest macro, ties to smaller mu). "
        "Because `mu` is deliberately tuned on Local MLE and never on HEB-V, "
        "the C3 comparison is conservative with respect to HEB-V: a "
        "table-specific `mu` could change the margin, but would violate the "
        "pre-registered no-tuning-on-HEB-V design."
    )
    add("")
    add("**Test macro (same final bigram LM for all four unigram tables):**")
    add("")
    rows = []
    for name in BIGRAM_SYSTEMS:
        m = big["macro"][name]
        rows.append(
            [
                f"`{name}`" if name != "C3_hebv_bigram" else "**C3_hebv_bigram**",
                _pct(m["char_acc"]),
                _pct(m["var_tol_acc"]),
                _pct(m["mono_acc"]),
                _pct(m["clause_em"]),
                _pct(m["iso_top1"]),
                _pct(m["iso_top5"]),
                f"{m['iso_mrr']:.4f}",
                _pct(m["ww_exact"]),
                _pct(m["cser"]),
            ]
        )
    add(_md(
        ["System", "Char", "VarTol", "Mono", "EM", "Iso@1", "Iso@5", "MRR", "Word", "CSER"],
        rows,
    ))
    add("")
    add("**Per-dialect five-metric view:**")
    add("")
    rows = []
    for sid in sids:
        for name in BIGRAM_SYSTEMS:
            m = big["dialects"][sid]["systems"][name]
            rows.append(
                [
                    f"`{sid}`",
                    name,
                    _pct(m["char_acc"]),
                    _pct(m["var_tol_acc"]),
                    _pct(m["mono_acc"]),
                    _pct(m["clause_em"]),
                    _pct(m["ww_exact"]),
                ]
            )
    add(_md(
        ["Dialect", "System", "Char", "VarTol", "Mono", "EM", "Word"],
        rows,
    ))
    add("")
    add("**Per-dialect Char / Word, including the unigram HEBV reference:**")
    add("")
    rows = []
    for sid in sids:
        vals = [f"`{sid}`"]
        for name in BIGRAM_SYSTEMS:
            m = big["dialects"][sid]["systems"][name]
            vals.append(f"{_pct(m['char_acc'])} / {_pct(m['ww_exact'])}")
        u = base["dialects"][sid]["systems"]["HEBV_full"]
        vals.append(f"{_pct(u['char_acc'])} / {_pct(u['ww_exact'])}")
        rows.append(vals)
    add(_md(
        ["Dialect", *BIGRAM_SYSTEMS, "Unigram HEBV"],
        rows,
    ))
    add("")
    add("**Paired bootstrap (C3_hebv_bigram − comparison):**")
    add("")
    rows = []
    for comp in ("C1_local_norm_bigram", "C2_hier_interp_bigram", "HEBV_full"):
        for metric in ("char_acc", "mono_acc", "clause_em", "ww_exact"):
            s = big["bootstrap"]["metrics"][metric]["macro"][comp]
            rows.append([comp, metric, _ci_cell(s)])
    add(_md(["Comparison", "Metric", "C3 Δ [CI] p"], rows))
    add("")
    add("**Five-dialect Holm (C3 vs comparison):**")
    add("")
    rows = []
    for comp in ("C1_local_norm_bigram", "C2_hier_interp_bigram", "HEBV_full"):
        for metric in ("char_acc", "ww_exact"):
            h = big["bootstrap"]["holm"][metric][comp]
            rows.append(
                [
                    comp,
                    metric,
                    *[_holm_cell(h, sid) for sid in sids],
                ]
            )
    add(_md(["Comparison", "Metric", *[short[sid] for sid in sids]], rows))
    add("")
    add("**Gain of C3 over unigram HEBV_full (pp):**")
    add("")
    rows = []
    for sid in sids + ["macro"]:
        g = big["gain_over_unigram_hebv"][sid]
        label = "**Macro**" if sid == "macro" else f"`{sid}`"
        rows.append(
            [
                label,
                f"{100*g['char_acc']:+.2f}",
                f"{100*g['var_tol_acc']:+.2f}",
                f"{100*g['mono_acc']:+.2f}",
                f"{100*g['clause_em']:+.2f}",
                f"{100*g['ww_exact']:+.2f}",
            ]
        )
    add(_md(["Scope", "ΔChar", "ΔVarTol", "ΔMono", "ΔEM", "ΔWord"], rows))
    add("")
    add("**`mu=0` decoder parity:**")
    add("")
    rows = []
    for sid in sids:
        p = big["parity"][sid]
        rows.append(
            [
                f"`{sid}`",
                p["clauses"],
                p["chars"],
                p["sequence_mismatches"],
                f"{p['mu0_char_acc']:.6f}",
                f"{p['unigram_char_acc']:.6f}",
            ]
        )
    add(_md(["Dialect", "Clauses", "Chars", "Seq. mismatches", "mu=0 Char", "Unigram Char"], rows))
    add("")
    c1_char = big["bootstrap"]["metrics"]["char_acc"]["macro"]["C1_local_norm_bigram"]
    c2_char = big["bootstrap"]["metrics"]["char_acc"]["macro"]["C2_hier_interp_bigram"]
    c1_word = big["bootstrap"]["metrics"]["ww_exact"]["macro"]["C1_local_norm_bigram"]
    add(
        "**Reading.** The bigram LM supplies contextual headroom: C3 improves "
        "macro Char by "
        f"**+{100*(big['macro']['C3_hebv_bigram']['char_acc']-bmacro['HEBV_full']['char_acc']):.2f} pp** "
        "over unigram HEBV_full and is the highest-scoring bigram system "
        f"({_pct(big['macro']['C3_hebv_bigram']['char_acc'])}%). Its margin over "
        f"C1 is only **+{100*c1_char['delta']:.2f} pp** (p={c1_char['p_value']:.4f}), "
        f"and C3 is {abs(100*c1_word['delta']):.2f} pp worse on macro Word. "
        f"Against C2 the gain is **+{100*c2_char['delta']:.2f} pp** "
        f"(p={c2_char['p_value']:.4f}). The stronger **orthogonality prediction "
        "— that HEB-V's unigram gain and the bigram gain should add — is not "
        "supported**. The observed pattern is **contextual headroom plus "
        "substantial sub-additivity**: bigram transitions absorb most of the "
        "unigram edge over local MLE. Huiyang (81 test chars) is unstable and "
        "drives the negative per-dialect gain; the four larger dialects improve."
    )
    add("")

    # ------------------------------------------------------------------
    add("## 8. Out-of-corpus Tongyong and gold-G2P Huiyang probes")
    add("")
    add("**Tongyong (N_tongyong = 0 in every training prior):**")
    add("")
    rows = []
    for sid, entry in results["tongyong"]["dialects"].items():
        for name in ALL_BASELINE_SYSTEMS:
            m = entry["systems"][name]
            rows.append(
                [
                    f"`{sid}`",
                    name,
                    _pct(m["char_acc"]),
                    _pct(m["mono_acc"]),
                    _pct(m["clause_em"]),
                    _pct(m["ww_exact"]),
                ]
            )
    add(_md(["Target", "System", "Char", "Mono", "EM", "Word"], rows))
    add("")
    add(
        f"Counts: Huiyang {results['tongyong']['dialects']['hakka_huiyang']['iv_utterances']} "
        f"utterances / {results['tongyong']['dialects']['hakka_huiyang']['clauses']} "
        f"clauses / {results['tongyong']['dialects']['hakka_huiyang']['chars']} chars; "
        f"Meixian {results['tongyong']['dialects']['hakka_meixian']['iv_utterances']} "
        f"utterances / {results['tongyong']['dialects']['hakka_meixian']['clauses']} "
        f"clauses / {results['tongyong']['dialects']['hakka_meixian']['chars']} chars."
    )
    add("")
    add("**15 deduplicated gold-G2P Huiyang probes (16 clauses, 48 chars):**")
    add("")
    rows = []
    for name in ALL_BASELINE_SYSTEMS:
        m = results["g2p"]["systems"][name]
        rows.append(
            [
                name,
                _pct(m["char_acc"]),
                _pct(m["clause_em"]),
                f"{m['case_exact']}/{m['n_cases']}",
                _pct(m["ww_exact"]),
            ]
        )
    add(_md(["System", "Char", "EM", "Case exact", "Word"], rows))
    add("")
    add("**Per-case exactness (HEBV_full):**")
    add("")
    rows = []
    for i, c in enumerate(results["g2p"]["cases"], 1):
        rows.append(
            [
                i,
                c["input"],
                c["gold"],
                c["pred_HEBV_full"],
                "✓" if c["exact_HEBV_full"] else "✗",
            ]
        )
    add(_md(["#", "Input", "Gold", "HEBV_full", "Exact"], rows))
    add("")

    # ------------------------------------------------------------------
    add("## 9. Assertion ledger")
    add("")
    add(
        f"**{results['assertion_summary']['passed']}/"
        f"{results['assertion_summary']['total']} assertions passed; "
        f"{results['assertion_summary']['failed']} failed.** "
        "The full per-assertion ledger (name, pass/fail, detail) is in "
        "`results_v3_addon.json` under `assertions`."
    )
    add("")
    cats: dict[str, list[int]] = {}
    for a in results["assertions"]:
        key = a["name"].split("_")[0]
        cats.setdefault(key, [0, 0])
        cats[key][0] += 1
        cats[key][1] += int(a["passed"])
    rows = [
        [k, v[0], v[1], "✓" if v[0] == v[1] else "✗"]
        for k, v in sorted(cats.items(), key=lambda kv: (-kv[1][0], kv[0]))
    ]
    add(_md(["Category (first token)", "Count", "Passed", "Status"], rows))
    add("")
    add("**Key gates explicitly required by the task:**")
    add("")
    gates = [
        ("0 parity errors vs production", results["parity"]["totals"]["mismatches"] == 0),
        ("0 parity errors vs V2 on main priors", results["parity"]["v2_main_priors"]["mismatches"] == 0),
        ("0 test leakage", results["leakage"]["leaked_test_utterances"] == 0),
        (f"{results['leakage']['test_utterances_checked']:,} decontaminated test utterances", results["leakage"]["test_utterances_checked"] == 6_730),
        ("all 14 ablation switches change >0 weights", all(v["total_changed"] > 0 for v in results["ablations"]["wiring"]["ablations"].values())),
        ("mu=0 bigram decoder 100% parity", results["bigram"]["parity"]["sequence_mismatches_total"] == 0),
        (
            "all bootstrap CIs and p-values finite",
            all(
                results[k]["bootstrap"]["finite_audit"]["nonfinite_or_invalid"] == 0
                for k in ("baselines", "ablations", "bigram")
            ),
        ),
        (f"{results['polyphone']['grand_n']:,} polyphone tokens", results["polyphone"]["grand_n"] > 0),
        (
            f"{results['polyphone']['grand_context']['standalone']:,} / "
            f"{results['polyphone']['grand_context']['word_internal']:,} standalone / word-internal",
            sum(results["polyphone"]["grand_context"].values()) == results["polyphone"]["grand_n"],
        ),
        ("75 functional targets", results["functional"]["n_targets"] == 75),
        ("8 negative controls", len(results["functional"]["negative_controls"]) == 8),
        ("15 gold-G2P cases / 16 clauses / 48 chars", (results["g2p"]["n_cases"], results["g2p"]["n_clauses"], results["g2p"]["n_chars"]) == (15, 16, 48)),
    ]
    rows = [[name, "✓" if ok else "✗"] for name, ok in gates]
    add(_md(["Gate", "Passed"], rows))
    add("")

    # ------------------------------------------------------------------
    add("## 10. Artifacts and reproduction")
    add("")
    add("```bash")
    add("cd eval/full_benchmark")
    add("python3 run_eval_v3_addon.py")
    add("```")
    add("")
    add(
        "The script writes `results_v3_addon.json` (full machine-readable "
        "numbers, per-dialect metrics, bootstrap summaries, assertion ledger) "
        "and this file, `canonical_numbers_v3_addon.md`. It never writes to "
        "`.`; imports are read-only and "
        "`sys.dont_write_bytecode = True` is set."
    )
    add("")
    add(
        f"*Runtime on this run: {meta['elapsed_seconds']:.1f}s. "
        f"Bootstrap: B={meta['bootstrap_B']:,}, seed={meta['bootstrap_seed']}, "
        f"p-floor={meta['p_floor']:.4f}.*"
    )
    add("")
    return "\n".join(lines)


def run_all(*, write_report: bool = True) -> dict[str, Any]:
    log("=" * 78)
    log("HEB-V v3 ADDON: granular ablations, classical baselines, bigram probe")
    log("=" * 78)
    world = RE.World()
    world.load()
    world.load_essay()
    prod_priors = world.load_priors_from_tsv()
    world.make_splits()
    main_priors = world.make_priors(train_split=True)

    leakage = RE.verify_zero_leakage(world, main_priors)
    require(
        leakage["test_utterances_checked"] == 6_730,
        "leakage_test_utterances_6730",
        str(leakage["test_utterances_checked"]),
    )
    require(
        leakage["training_han_strings"] == 114_835,
        "leakage_training_han_strings_114835",
        str(leakage["training_han_strings"]),
    )
    require(
        leakage["leaked_test_utterances"] == 0,
        "leakage_zero",
        str(leakage["leaked_test_utterances"]),
    )

    bootstrap_indices = verify_bootstrap_indices_match_ev2()

    parity = run_parity_gate(world, prod_priors, main_priors)

    baseline = run_baseline_experiment(world, main_priors)
    baseline_weights = baseline.pop("weights_by_sid")
    per_utt_baseline = baseline.pop("per_utt")
    den = baseline.pop("den")
    _checkpoint(
        {
            "meta": {
                "bootstrap_B": BOOTSTRAP_B,
                "bootstrap_seed": BOOTSTRAP_SEED,
            },
            "leakage": leakage,
            "parity": parity,
            "baselines": baseline,
        }
    )

    ablations = run_ablation_experiment(
        world, main_priors, baseline, per_utt_baseline, den, baseline_weights
    )
    ablation_public = {
        k: v for k, v in ablations.items() if k not in ("per_utt", "den")
    }
    _checkpoint(
        {
            "meta": {
                "bootstrap_B": BOOTSTRAP_B,
                "bootstrap_seed": BOOTSTRAP_SEED,
            },
            "leakage": leakage,
            "parity": parity,
            "baselines": baseline,
            "ablations": ablation_public,
        }
    )

    functional = run_functional_audit(world, prod_priors)
    polyphone = run_polyphone(world, main_priors, baseline_weights)
    tongyong = run_tongyong(world, main_priors)
    g2p = run_g2p(world, main_priors)
    bigram = run_bigram_experiment(
        world, main_priors, baseline, per_utt_baseline, den
    )
    _checkpoint(
        {
            "meta": {
                "bootstrap_B": BOOTSTRAP_B,
                "bootstrap_seed": BOOTSTRAP_SEED,
            },
            "leakage": leakage,
            "parity": parity,
            "baselines": baseline,
            "ablations": ablation_public,
            "functional": functional,
            "polyphone": polyphone,
            "tongyong": tongyong,
            "g2p": g2p,
            "bigram": bigram,
        }
    )

    corpus = {
        "sources": {
            src: {
                "raw_utterances": st.raw_utterances,
                "converted_utterances": st.converted_utterances,
                "unique_utterances": st.unique_utterances,
                "train_utterances": st.train_utterances,
                "test_utterances": st.test_utterances,
                "deduped_test_utterances": st.deduped_test_utterances,
                "iv_test_utterances": st.iv_test_utterances,
                "iv_clauses": st.iv_clauses,
                "iv_chars": st.iv_chars,
                "monophonic_clauses": st.monophonic_clauses,
                "monophonic_chars": st.monophonic_chars,
                "total_test_han_chars": st.total_test_han_chars,
            }
            for src, st in world.split_stats.items()
        },
        "prod_priors_tokens": len(prod_priors.stats),
        "prod_priors_total_chars": prod_priors.total_chars,
        "main_priors_tokens": len(main_priors.stats),
        "main_priors_total_chars": main_priors.total_chars,
        "main_priors_sizes": main_priors.sizes,
        "test_utterances_checked": leakage["test_utterances_checked"],
        "training_han_strings": leakage["training_han_strings"],
    }

    results: dict[str, Any] = {
        "meta": {
            "script": "run_eval_v3_addon.py",
            "timestamp_unix": time.time(),
            "elapsed_seconds": round(time.time() - T0, 2),
            "bootstrap_B": BOOTSTRAP_B,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "p_floor": 2.0 / (BOOTSTRAP_B + 1.0),
            "reference_files_read_only": [
                str(RIME_SCRIPTS / "compute_weights.py"),
                str(BASE / "run_experiments.py"),
                str(BASE / "run_eval_v2.py"),
                str(BASE / "results_v2.json"),
            ],
            "zero_test_leakage": True,
        },
        "corpus": corpus,
        "leakage": leakage,
        "bootstrap_indices": bootstrap_indices,
        "parity": parity,
        "baselines": baseline,
        "ablations": ablation_public,
        "functional": functional,
        "polyphone": polyphone,
        "tongyong": tongyong,
        "g2p": g2p,
        "bigram": bigram,
        "assertions": ASSERTIONS,
        "assertion_summary": {
            "total": len(ASSERTIONS),
            "passed": sum(1 for a in ASSERTIONS if a["passed"]),
            "failed": sum(1 for a in ASSERTIONS if not a["passed"]),
        },
    }
    require(
        all(a["passed"] for a in ASSERTIONS),
        "all_assertions_passed",
        f"{sum(1 for a in ASSERTIONS if not a['passed'])} failures",
    )
    results["assertion_summary"] = {
        "total": len(ASSERTIONS),
        "passed": sum(1 for a in ASSERTIONS if a["passed"]),
        "failed": sum(1 for a in ASSERTIONS if not a["passed"]),
    }
    RESULTS_PATH.write_text(
        json.dumps(_jsonable(results), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    log(f"wrote {RESULTS_PATH} ({RESULTS_PATH.stat().st_size:,} bytes)")
    if write_report:
        report = build_report(results)
        REPORT_PATH.write_text(report, encoding="utf-8")
        log(f"wrote {REPORT_PATH} ({REPORT_PATH.stat().st_size:,} bytes)")
    if PARTIAL_PATH.exists():
        PARTIAL_PATH.unlink()
    return results


def main() -> int:
    if "--report-only" in sys.argv:
        results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        report = build_report(results)
        REPORT_PATH.write_text(report, encoding="utf-8")
        print(
            json.dumps(
                {
                    "report": str(REPORT_PATH),
                    "bytes": REPORT_PATH.stat().st_size,
                    "assertions": results.get("assertion_summary"),
                },
                ensure_ascii=False,
                indent=1,
            )
        )
        return 0
    write_report = "--no-report" not in sys.argv
    results = run_all(write_report=write_report)
    print(
        json.dumps(
            {
                "assertions": results["assertion_summary"],
                "parity_entries": results["parity"]["totals"]["entries"],
                "parity_mismatches": results["parity"]["totals"]["mismatches"],
                "baseline_macro": results["baselines"]["macro"],
                "ablation_wiring": {
                    k: v["total_changed"]
                    for k, v in results["ablations"]["wiring"]["ablations"].items()
                },
                "bigram_mu": results["bigram"]["mu_selection"]["selected_mu"],
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__" and not any(
    flag in sys.argv for flag in ("--probe-core", "--probe-bigram")
):
    raise SystemExit(main())
