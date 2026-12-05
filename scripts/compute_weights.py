#!/usr/bin/env python3
"""Multi-Signal Hierarchical Empirical-Bayes Weighting Engine (HEB-V) for rime-hakka.

Computes calibrated integer weights in ``[1, 8_000_000]`` for Rime ``.dict.yaml``
entries (`script_translator` with ``use_preset_vocabulary: false``).

Six orthogonal linguistic signals:
  1. Concave-weighted Pan-Hakka spoken corpus rate (frequency-smoothed PPM
     × equal-part Gries 1 - DP_norm dispersion across 9 corpora).
  2. Single-step Dirichlet-inspired hierarchical dialect shrinkage (each bound
     local source shrinks directly toward the Pan-Hakka prior with strength κ_d,
     plus phonologically guarded cross-dialect homograph isolation).
  3. Reading-guarded cross-orthography morpheme pooling (reunifies orthographic
     variants of the same closed-class Hakka morpheme: 𠊎/倕/崖/涯, 你/㚢/爾/汝/攸,
     佢/渠, 唔/毋, 冇/無, 個/嘅 — plus vernacular anchors 係, 食 — strictly
     guarded by authentic phonological reflexes and within-pool match rank).
  4. Square-root-compressed character-reading allocation P(r | c, d) from
     spoken-anchored word-table alignments + register metadata + lexicographic
     primary-reading prior (zero hardcoded per-dialect reading overrides).
  5. Structural lexicon priors (CC0 4,159 core Traditional literacy set +
     within-dialect word productivity + cross-variety consensus).
  6. Two-pass Rime Viterbi length calibration (anchors genuine spoken compounds
     and pan-Hakka words cleanly above the compositional split threshold
     Π w(c_i) / W_d^(L-1), while keeping literary/proverb/secondary readings
     from hijacking everyday input).
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# Verified character token counts per source in `data/corpus_priors.tsv`
SOURCE_CORPUS_SIZES: dict[str, int] = {
    "changting": 221_357,
    "xingning": 47_522,
    "meixian": 57_913,
    "dabu": 11_224,
    "wuhua": 8_119,
    "huiyang": 2_214,
    "tongyong": 621,
    "hakkadict": 228_123,
    "hkilang": 75_972,
}
SOURCE_NAMES: tuple[str, ...] = tuple(SOURCE_CORPUS_SIZES.keys())
TOTAL_CORPUS_CHARS: int = sum(SOURCE_CORPUS_SIZES.values())
SQRT_N_WEIGHTS: dict[str, float] = {s: math.sqrt(n) for s, n in SOURCE_CORPUS_SIZES.items()}
SUM_SQRT_N: float = sum(SQRT_N_WEIGHTS.values())

# Empirical Bayes hyperparameters
ALPHA_SOURCE_SHRINK: float = 15_000.0  # Stabilizes tiny sources (tongyong=621, huiyang=2214)
KAPPA_DIALECT_PRIOR: float = 10_000.0  # Single-step conjugate Dirichlet concentration vs Pan-Hakka prior
DISPERSION_FLOOR: float = 0.35         # Floor η in η + (1 - η)(1 - DP_norm)

# Signal 4 (character-reading Dirichlet posterior) hyperparameters
WORD_ALIGN_DICT_EPS: float = 0.15      # Weak smoothing floor for unattested dictionary compounds
WORD_ALIGN_LOG_SLOPE: float = 1.50     # Spoken log1p(PPM) weight in word alignment
PRIOR_BETA_PRIMARY: float = 2.00       # Dirichlet prior for primary char-table reading (ord = 0)
PRIOR_BETA_SECONDARY: float = 0.30     # Base Dirichlet prior for secondary readings (ord > 0)
FUNC_BOOST_BASE: float = 100.0         # Reading-guarded functional evidence anchor

# Zipf scaling exponents
ZIPF_CHAR_EXP: float = 0.94
ZIPF_WORD_EXP: float = 0.90

# Calibrated integer range for Rime int32 table.bin
MIN_WEIGHT: int = 1
MAX_CHAR_WEIGHT: int = 5_000_000
MAX_WORD_WEIGHT: int = 8_000_000


# Reading-guarded closed-class Hakka functional morpheme pools.
# Each pool specifies:
#   - members: orthographic forms whose corpus mass is pooled
#   - reading_re: regex matching ONLY the authentic functional reading(s)
#   - canonical_bonus: relative preference by form within the same reading bucket
#   - floor_ppm: minimum spoken PPM anchor for the primary functional exponent
@dataclass(frozen=True)
class MorphemePool:
    name: str
    members: tuple[str, ...]
    reading_re: re.Pattern[str]
    canonical_bonus: dict[str, float]
    floor_ppm: float
    dialect_prefer: dict[str, tuple[str, ...]] = field(default_factory=dict)


# Multi-orthography pools eligible for cross-dialect homograph isolation:
# if a target dialect attests ZERO readings of a member character matching the
# pool's phonological reflex (e.g., Huiyang/HK `渠 ki2`, HK/Bao'an `倕 sui2`,
# Huiyang/HK/Bao'an `攸 iu2`, Huiyang/HK/Changting/Xingning `無 vu2`),
# cross-dialect Pan-Hakka pronoun/functional mass is blocked from leaking into
# that character's unrelated lexical reading.
MULTI_ORTHOGRAPHY_POOLS: frozenset[str] = frozenset(
    {"1SG", "2SG", "3SG", "NEG", "EXIST_NEG", "POSSESSIVE"}
)

# Reading-guarded orthographic variant pools + two single-orthography colloquial
# anchors (COPULA `係`, CORE_EAT `食`).
# Phonological hygiene:
#   - 2SG includes `li` for n-/l- merged Hong Kong N.T. (`你 li3`) & Bao'an (`你 li1`)
#   - EXIST_NEG retains strictly colloquial bilabial m- reflexes (`mo/moo/mau/meu`),
#     excluding literary labiodental `vu` (wen stratum).
FUNCTIONAL_POOLS: tuple[MorphemePool, ...] = (
    MorphemePool(
        name="1SG",
        members=("𠊎", "倕", "涯", "崖"),
        reading_re=re.compile(r"^(ngai|nga)[1235]?$"),
        canonical_bonus={"𠊎": 1.35, "倕": 1.05, "涯": 0.45, "崖": 0.40},
        floor_ppm=6_000.0,
        dialect_prefer={
            "changting": ("𠊎", "倕"),
            "wuhua": ("𠊎", "崖"),
        },
    ),
    MorphemePool(
        name="2SG",
        members=("你", "㚢", "爾", "汝", "攸"),
        reading_re=re.compile(r"^(ngi|ni|li|n|hen)[1235]?$"),
        canonical_bonus={"你": 1.25, "㚢": 1.15, "爾": 0.65, "汝": 0.55, "攸": 0.45},
        floor_ppm=3_500.0,
        dialect_prefer={"meixian": ("㚢",)},
    ),
    MorphemePool(
        name="3SG",
        members=("佢", "渠"),
        reading_re=re.compile(r"^(gi|gia|gie|ge)[1235]?$"),
        canonical_bonus={"佢": 1.30, "渠": 0.45},
        floor_ppm=5_200.0,
        dialect_prefer={"changting": ("渠", "佢")},
    ),
    MorphemePool(
        name="NEG",
        members=("唔", "毋"),
        reading_re=re.compile(r"^(m|ng|ung)[1235]?$"),
        canonical_bonus={"唔": 1.35, "毋": 0.35},
        floor_ppm=8_000.0,
    ),
    MorphemePool(
        name="EXIST_NEG",
        members=("冇", "無"),
        reading_re=re.compile(r"^(mo|moo|mau|meu)[1235]?$"),
        canonical_bonus={"冇": 1.15, "無": 1.10},
        floor_ppm=3_000.0,
    ),
    MorphemePool(
        name="POSSESSIVE",
        members=("個", "嘅"),
        reading_re=re.compile(r"^(ge|gei|gai|go)[356]?$"),
        canonical_bonus={"個": 1.30, "嘅": 0.90},
        floor_ppm=4_800.0,
    ),
    MorphemePool(
        name="COPULA",
        members=("係",),
        reading_re=re.compile(r"^(he|hei|shii|sii|si)[56]?$"),
        canonical_bonus={"係": 1.25},
        floor_ppm=4_500.0,
    ),
    MorphemePool(
        name="CORE_EAT",
        members=("食",),
        reading_re=re.compile(r"^(sid|shid|shii|sed)[5678]?$"),
        canonical_bonus={"食": 1.15},
        floor_ppm=3_600.0,
    ),
)

# Register / entry-type multipliers
ENTRY_TYPE_MULT: dict[str, float] = {
    "詞": 1.00,
    "熟語": 0.58,
    "諺語": 0.16,
    "歇後語": 0.14,
}


@dataclass(frozen=True)
class CorpusStats:
    token: str
    length: int
    total_count: int
    source_df: int
    disp: float
    counts: dict[str, int]
    pan_ppm: float


@dataclass
class CharRecord:
    char: str
    code: str            # Rime-encoded H++ (`'iu` -> `iiu`)
    raw_pron: str        # Original H++
    order_idx: int = 0
    source: str = ""
    note: str = ""
    from_word_recovery: bool = False


@dataclass
class WordRecord:
    word: str
    code: str            # Space-separated Rime-encoded H++ syllables
    raw_pron: str
    hanzi_len: int
    entry_type: str = "詞"
    source: str = ""
    note: str = ""


def _compute_pan_ppm(counts: dict[str, int], total_count: int, disp: float) -> float:
    """Concave-weighted Pan-Hakka PPM with sqrt(N_s) source weights."""
    if total_count <= 0:
        return 0.0
    p_pool = total_count / TOTAL_CORPUS_CHARS
    weighted_p = 0.0
    for s in SOURCE_NAMES:
        n_s = SOURCE_CORPUS_SIZES[s]
        c_s = counts.get(s, 0)
        p_hat = (c_s + ALPHA_SOURCE_SHRINK * p_pool) / (n_s + ALPHA_SOURCE_SHRINK)
        weighted_p += SQRT_N_WEIGHTS[s] * p_hat
    mean_ppm = 1_000_000.0 * (weighted_p / SUM_SQRT_N)
    # Dispersion bonus rewards genuine Pan-Hakka items over single-book quirks
    return mean_ppm * (DISPERSION_FLOOR + (1.0 - DISPERSION_FLOOR) * max(0.0, min(1.0, disp)))


def load_corpus_priors(path: Path | None) -> dict[str, CorpusStats]:
    """Load pure statistical token counts from `data/corpus_priors.tsv`."""
    if path is None or not path.exists():
        return {}
    priors: dict[str, CorpusStats] = {}
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            tok = row["token"]
            total = int(row["total_count"])
            df = int(row["source_df"])
            disp = float(row["disp_1_minus_dp"])
            counts = {s: int(row[s]) for s in SOURCE_NAMES}
            pan_ppm = _compute_pan_ppm(counts, total, disp)
            priors[tok] = CorpusStats(
                token=tok,
                length=int(row["len"]),
                total_count=total,
                source_df=df,
                disp=disp,
                counts=counts,
                pan_ppm=pan_ppm,
            )
    return priors


def load_common_chars(path: Path | None) -> set[str]:
    """Load CC0 4,159 common Traditional Hanzi core literacy set."""
    if path is None or not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def dialect_smoothed_ppm(
    token: str,
    priors: dict[str, CorpusStats],
    corpus_weights: dict[str, float],
    *,
    isolate_homograph: bool = False,
) -> float:
    """Single-step conjugate Dirichlet-Multinomial PPM per bound source.

    When ``isolate_homograph=True`` (for cross-dialect functional-variant
    characters that lack any matching functional reading in the target dialect),
    the Pan-Hakka prior is masked to 0 so external pronoun/functional mass does
    not leak into an unrelated lexical reading (e.g., Huiyang/HK ``渠 ki2``,
    HK/Bao'an ``倕 sui2``, Huiyang/HK/Bao'an ``攸 iu2``, literary ``無 vu2``).
    """
    st = priors.get(token)
    if st is None or st.total_count <= 0:
        return 0.0
    pan = 0.0 if isolate_homograph else st.pan_ppm
    if not corpus_weights:
        return pan

    total_w = sum(
        w for src, w in corpus_weights.items() if src in SOURCE_CORPUS_SIZES and w > 0
    )
    if total_w <= 0:
        return pan

    acc = 0.0
    for src, w in corpus_weights.items():
        if src not in SOURCE_CORPUS_SIZES or w <= 0:
            continue
        nw = w / total_w
        n_s = SOURCE_CORPUS_SIZES[src]
        c_s = st.counts.get(src, 0)
        acc += nw * ((1_000_000.0 * c_s + KAPPA_DIALECT_PRIOR * pan) / (n_s + KAPPA_DIALECT_PRIOR))
    return acc


def _note_register_multiplier(note: str, is_word: bool = False) -> float:
    """Penalize secondary/literary/loan/doubt readings without deleting them."""
    if not note:
        return 1.0
    m = 1.0
    if "存疑" in note:
        m *= 0.25
    if "又讀" in note:
        m *= 0.38 if is_word else 0.35
    if "書面" in note:
        m *= 0.45 if is_word else 0.55
    if "同音借字" in note:
        m *= 0.55 if is_word else 0.45
    if "合音" in note:
        m *= 0.85
    if "本音：" in note:
        # Actual sandhi/assimilated pronunciation recorded in primary column
        m *= 0.95
    return m


def _extract_hanzi_chars(text: str) -> list[str]:
    return [
        ch for ch in text
        if ("\u3400" <= ch <= "\u4dbf")
        or ("\u4e00" <= ch <= "\u9fff")
        or ("\uf900" <= ch <= "\ufaff")
        or (0x20000 <= ord(ch) <= 0x323AF)
    ]


def compute_dialect_weights(
    *,
    dialect_slug: str,
    corpus_weights: dict[str, float],
    char_records: list[CharRecord],
    word_records: list[WordRecord],
    priors: dict[str, CorpusStats],
    common_chars: set[str],
    global_char_consensus: dict[str, int],
    global_word_consensus: dict[str, int],
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int], dict[str, float]]:
    """Compute calibrated `(char, code) -> weight` and `(word, code) -> weight`.

    Returns `(char_weights, word_weights, diagnostics)`.
    """
    # Group character records by Hanzi form first so homograph isolation can
    # inspect each character's full attested reading inventory in dialect `d`.
    by_char: dict[str, list[CharRecord]] = defaultdict(list)
    for cr in char_records:
        by_char[cr.char].append(cr)

    char_to_pools: dict[str, list[MorphemePool]] = defaultdict(list)
    for pool in FUNCTIONAL_POOLS:
        for m in pool.members:
            char_to_pools[m].append(pool)

    # Identify hetero-morphemic cross-dialect homographs in dialect `d`:
    # characters belonging to a multi-orthography variant pool whose attested
    # readings in `d` NEVER match that pool's phonological reflex regex.
    isolated_homographs: set[str] = set()
    for ch, plist in char_to_pools.items():
        multi_plist = [p for p in plist if p.name in MULTI_ORTHOGRAPHY_POOLS]
        if not multi_plist or ch not in by_char:
            continue
        if not any(p.reading_re.match(cr.code) for p in multi_plist for cr in by_char[ch]):
            isolated_homographs.add(ch)

    # --- Step 1: Collect within-dialect word-level character-reading evidence ---
    # Weight each word occurrence by weak dictionary smoothing ε_dict plus
    # empirical spoken log-frequency so unattested entries never drown out
    # primary standalone readings.
    word_char_reading_mass: dict[str, Counter[str]] = defaultdict(Counter)
    word_char_deg: Counter[str] = Counter()
    word_ppm_cache: dict[str, float] = {}

    for wr in word_records:
        w = wr.word
        if w not in word_ppm_cache:
            word_ppm_cache[w] = dialect_smoothed_ppm(w, priors, corpus_weights)
        w_ppm = word_ppm_cache[w]
        reg_m = _note_register_multiplier(wr.note, is_word=True)
        type_m = ENTRY_TYPE_MULT.get(wr.entry_type, 0.50)
        w_ev = (WORD_ALIGN_DICT_EPS + WORD_ALIGN_LOG_SLOPE * math.log1p(w_ppm)) * reg_m * type_m

        han = _extract_hanzi_chars(w)
        syls = wr.code.split()
        if len(han) == len(syls) and "合音" not in wr.note:
            for ch, syl in zip(han, syls):
                word_char_reading_mass[ch][syl] += w_ev
                word_char_deg[ch] += 1
        else:
            for ch in han:
                word_char_deg[ch] += 1

    # --- Step 2: Precompute pooled PPM for closed-class functional morphemes ---
    pool_ppm_by_name: dict[str, float] = {}
    for pool in FUNCTIONAL_POOLS:
        pooled = sum(dialect_smoothed_ppm(m, priors, corpus_weights) for m in pool.members)
        pool_ppm_by_name[pool.name] = max(pooled, pool.floor_ppm)

    # --- Step 3: Compute Character Base Mass M_d(c) & Joint Posterior P(r | c, d) ---
    char_weights: dict[tuple[str, str], int] = {}

    for ch, recs in by_char.items():
        # 3a. Raw spoken Hakka rate (with homograph isolation if applicable)
        c_ppm = dialect_smoothed_ppm(
            ch, priors, corpus_weights, isolate_homograph=(ch in isolated_homographs)
        )
        c_cons = max(1, global_char_consensus.get(ch, 1))
        c_deg = word_char_deg.get(ch, 0)
        is_common = ch in common_chars

        spoken_score = 320.0 * (c_ppm ** ZIPF_CHAR_EXP) if c_ppm > 0 else 0.0

        # Structural floor from literacy + dictionary attestation + word productivity
        cons_factor = 1.0 + 0.35 * math.log(c_cons)
        deg_term = 380.0 * (math.log1p(c_deg) ** 1.65)
        if is_common:
            literacy_floor = (1_800.0 + deg_term) * cons_factor
        elif c_deg > 0:
            # Dialect-specific vernacular char attested in words (e.g. 𢯭, 嫽, 燶)
            literacy_floor = (220.0 + 1.15 * deg_term) * cons_factor
        elif c_cons >= 5:
            # Widely attested across Hakka char tables even if not in common_chars
            literacy_floor = 65.0 * cons_factor
        else:
            # Rare / archaic / Kangxi dictionary character
            literacy_floor = 4.0 + 2.5 * c_cons

        base_char_mass = max(spoken_score, literacy_floor)

        # 3b. Square-root-compressed reading allocation P(r | c, d)
        ev_map = word_char_reading_mass.get(ch, Counter())
        comp_ev_map = {r: math.sqrt(v) for r, v in ev_map.items() if v > 0.0}
        total_comp_ev = sum(comp_ev_map.values())

        pool_match_seen: Counter[str] = Counter()
        reading_scores: list[tuple[CharRecord, float, float]] = []
        raw_post_sum = 0.0

        for cr in recs:
            reg_m = _note_register_multiplier(cr.note, is_word=False)
            if cr.from_word_recovery:
                reg_m *= 0.92
            word_ev = comp_ev_map.get(cr.code, 0.0)

            # Dirichlet prior favors primary char-table entry order when spoken
            # compound evidence does not strongly contradict it
            prior_beta = (
                PRIOR_BETA_PRIMARY
                if cr.order_idx == 0
                else (PRIOR_BETA_SECONDARY / (1.0 + 0.35 * cr.order_idx))
            )

            # Check reading-guarded functional morpheme pool match
            func_floor = 0.0
            func_ev_boost = 0.0
            for pool in char_to_pools.get(ch, ()):
                if pool.reading_re.match(cr.code):
                    mrank = pool_match_seen[pool.name]
                    pool_match_seen[pool.name] += 1
                    bonus = pool.canonical_bonus.get(ch, 1.0)
                    pref = pool.dialect_prefer.get(dialect_slug)
                    if pref:
                        if ch == pref[0]:
                            bonus = max(bonus, 1.40)
                        elif ch in pref:
                            bonus = max(bonus, 1.15)
                    pooled_ppm = pool_ppm_by_name[pool.name] * bonus
                    func_floor = max(func_floor, 320.0 * (pooled_ppm ** ZIPF_CHAR_EXP))
                    # Decay strictly by match rank WITHIN the functional pool so
                    # an unrelated non-functional ord=0 reading (e.g., HK 食 ci5)
                    # never penalizes the authentic functional reading (食 sid8).
                    match_decay = 1.0 if mrank == 0 else (0.35 / mrank)
                    func_ev_boost = max(
                        func_ev_boost,
                        (FUNC_BOOST_BASE + 1.5 * total_comp_ev) * match_decay,
                    )

            alpha_r = (word_ev + func_ev_boost + prior_beta) * reg_m
            raw_post_sum += alpha_r
            reading_scores.append((cr, alpha_r, func_floor))

        for cr, alpha_r, func_floor in reading_scores:
            p_r = alpha_r / raw_post_sum if raw_post_sum > 0 else (1.0 / len(recs))
            effective_char_mass = max(base_char_mass, func_floor)
            joint_mass = effective_char_mass * p_r
            w_int = max(MIN_WEIGHT, min(MAX_CHAR_WEIGHT, int(round(joint_mass))))
            key = (cr.char, cr.code)
            if key not in char_weights or w_int > char_weights[key]:
                char_weights[key] = w_int

    # --- Step 4: Two-pass Viterbi-calibrated Multi-Character Word Weighting ---
    total_char_mass = float(sum(char_weights.values()))
    est_total_mass = max(total_char_mass * 1.65, 20_000_000.0)

    def _score_words(total_mass: float) -> dict[tuple[str, str], int]:
        weights: dict[tuple[str, str], int] = {}
        for wr in word_records:
            w = wr.word
            w_ppm = word_ppm_cache.get(w, 0.0)
            w_cons = max(1, global_word_consensus.get(w, 1))
            type_m = ENTRY_TYPE_MULT.get(wr.entry_type, 0.50)
            reg_m = _note_register_multiplier(wr.note, is_word=True)
            is_literary = "書面" in wr.note
            is_alt = "又讀" in wr.note
            is_proverb = wr.entry_type in ("諺語", "歇後語")

            # 4a. Empirical spoken Hakka word mass
            cons_mult = 1.0 + 0.50 * math.log(w_cons)
            if w_ppm > 0:
                spoken_w = 950.0 * (w_ppm ** ZIPF_WORD_EXP) * cons_mult
            else:
                spoken_w = 0.0

            # 4b. Rime Viterbi compositional split threshold:
            #   w_split(w) = Π w_char(c_i, r_i) / W_d^(L - 1)
            han = _extract_hanzi_chars(w)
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

            # 4c. Structural lexical cohesion prior
            len_decay = 1.0 / (1.0 + 0.35 * max(0, L - 2))
            if is_proverb:
                dict_prior = 18.0 * cons_mult * len_decay
            elif is_literary:
                dict_prior = 22.0 * cons_mult * len_decay
            else:
                dict_prior = (110.0 * (w_cons ** 0.85)) * len_decay

            # 4d. Cohesion-calibrated Viterbi floor
            cohesion_floor = 0.0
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

            if is_proverb:
                final_score = min(final_score, 800.0)
            elif is_literary and w_ppm < 1.0:
                final_score = min(final_score, 1_500.0)

            w_int = max(MIN_WEIGHT, min(MAX_WORD_WEIGHT, int(round(final_score))))
            key = (wr.word, wr.code)
            if key not in weights or w_int > weights[key]:
                weights[key] = w_int
        return weights

    # Pass 1 -> actual total mass W_d -> Pass 2 self-consistent recalibration
    pass1_words = _score_words(est_total_mass)
    actual_total_mass = max(total_char_mass + float(sum(pass1_words.values())), 10_000_000.0)
    word_weights = _score_words(actual_total_mass)
    final_total_mass = total_char_mass + float(sum(word_weights.values()))

    diag = {
        "char_entries": float(len(char_weights)),
        "word_entries": float(len(word_weights)),
        "total_char_mass": total_char_mass,
        "total_word_mass": float(sum(word_weights.values())),
        "final_total_mass": final_total_mass,
        "word_mass_share": float(sum(word_weights.values())) / max(1.0, final_total_mass),
    }
    return char_weights, word_weights, diag
