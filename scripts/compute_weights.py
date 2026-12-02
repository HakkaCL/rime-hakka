#!/usr/bin/env python3
"""Multi-Signal Hierarchical Empirical-Bayes Weighting Engine for rime-hakka.

Computes calibrated integer weights in ``[1, 8_000_000]`` for Rime ``.dict.yaml``
entries (`script_translator` with ``use_preset_vocabulary: false``).

Six orthogonal linguistic signals:
  1. Variance-stabilized Pan-Hakka spoken corpus rate (Empirical Bayes smoothed
     concave-weighted PPM × Gries's 1 - DP_norm dispersion across 9 corpora).
  2. Dialect-specific hierarchical posterior (shrinks dialect-local corpus rate
     toward the Pan-Hakka prior proportional to effective sample size N_d).
  3. Reading-guarded cross-orthography morpheme pooling (reunifies orthographic
     variants of the same closed-class Hakka morpheme: 𠊎/倕/崖/涯, 你/爾/汝/攸,
     佢/渠, 唔/毋, 冇/無, 個/嘅 — strictly guarded by reading regex).
  4. Joint character-reading Dirichlet posterior P(r | c, d) from word-table
     frequency-weighted syllable alignments + register metadata + overrides.
  5. Structural lexicon priors (CC0 4,159 core Traditional literacy set +
     within-dialect word productivity + 9-dialect cross-variety consensus).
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
    "meixian": 57_899,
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
ALPHA_LOCAL_SHRINK: float = 8_000.0    # Local dialect posterior smoothing
KAPPA_DIALECT_PRIOR: float = 35_000.0  # Weight of Pan-Hakka prior vs dialect-local corpus

# Calibrated integer range for Rime int32 table.bin
MIN_WEIGHT: int = 1
MAX_CHAR_WEIGHT: int = 5_000_000
MAX_WORD_WEIGHT: int = 8_000_000

# Standalone primary reading overrides (aligned with `to-hakka` for Huiyang)
HUIYANG_STANDALONE_OVERRIDES: dict[str, str] = {
    "的": "did7",
    "分": "fun1",
    "發": "fad7",
    "知": "zi1",
    "坐": "co1",
    "會": "voi5",
    "重": "cung5",
    "還": "han2",
}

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


# Reading-guarded orthographic variant pools: ONLY true orthographic variants of
# the SAME single closed-class Hakka morpheme are pooled here (never distinct
# morphemes). Single-orthography core words (係, 食, 行, 轉, 過, 添, 曉...) use
# their own empirical corpus frequency directly.
FUNCTIONAL_POOLS: tuple[MorphemePool, ...] = (
    MorphemePool(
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
    MorphemePool(
        name="2SG",
        members=("你", "爾", "汝", "攸"),
        reading_re=re.compile(r"^(ngi|ni|n|hen)[1235]?$"),
        canonical_bonus={"你": 1.25, "爾": 0.65, "汝": 0.55, "攸": 0.45},
        floor_ppm=3_500.0,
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
        reading_re=re.compile(r"^(mo|moo|mau|meu|vu)[1235]?$"),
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
    """Variance-stabilized Pan-Hakka PPM with concave sqrt(N_s) source weights."""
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
    return mean_ppm * (0.35 + 0.65 * max(0.0, min(1.0, disp)))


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
) -> float:
    """Hierarchical Empirical-Bayes PPM blending dialect-local rate with Pan-Hakka prior."""
    st = priors.get(token)
    if st is None:
        return 0.0
    pan = st.pan_ppm
    if not corpus_weights:
        return pan

    total_w = sum(corpus_weights.values())
    if total_w <= 0:
        return pan

    p_pool = st.total_count / TOTAL_CORPUS_CHARS
    eff_n = 0.0
    loc_ppm_acc = 0.0
    for src, w in corpus_weights.items():
        if src not in SOURCE_CORPUS_SIZES or w <= 0:
            continue
        nw = w / total_w
        n_s = SOURCE_CORPUS_SIZES[src]
        c_s = st.counts.get(src, 0)
        p_loc = (c_s + ALPHA_LOCAL_SHRINK * p_pool) / (n_s + ALPHA_LOCAL_SHRINK)
        loc_ppm_acc += nw * (1_000_000.0 * p_loc)
        eff_n += nw * n_s

    lam = eff_n / (eff_n + KAPPA_DIALECT_PRIOR)
    return lam * loc_ppm_acc + (1.0 - lam) * pan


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
    # --- Step 1: Collect within-dialect word-level character-reading evidence ---
    # Weight each word occurrence by its empirical corpus frequency so high-freq
    # everyday compounds dominate over rare literary entries when disambiguating
    # polyphones (e.g. 食 sid8 vs ci5, 會 voi5 vs fui5).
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
        # Evidence contribution of this word to its constituent (char, syl) pairs
        w_ev = (1.0 + 1.8 * math.log1p(w_ppm)) * reg_m * type_m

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
    char_to_pools: dict[str, list[MorphemePool]] = defaultdict(list)
    for pool in FUNCTIONAL_POOLS:
        pooled = sum(dialect_smoothed_ppm(m, priors, corpus_weights) for m in pool.members)
        pool_ppm_by_name[pool.name] = max(pooled, pool.floor_ppm)
        for m in pool.members:
            char_to_pools[m].append(pool)

    # --- Step 3: Compute Character Base Mass M_d(c) & Joint Posterior P(r | c, d) ---
    by_char: dict[str, list[CharRecord]] = defaultdict(list)
    for cr in char_records:
        by_char[cr.char].append(cr)

    char_weights: dict[tuple[str, str], int] = {}

    for ch, recs in by_char.items():
        # 3a. Raw spoken Hakka rate
        c_ppm = dialect_smoothed_ppm(ch, priors, corpus_weights)
        c_cons = max(1, global_char_consensus.get(ch, 1))
        c_deg = word_char_deg.get(ch, 0)
        is_common = ch in common_chars

        # Base unigram scale:
        #   - Spoken Hakka corpus rate drives everyday spoken characters (~200 to ~3,500,000)
        #   - Core literacy (CC0 common_chars) + lexical productivity + cross-dialect
        #     consensus smoothly ranks modern/written characters absent from spoken samples
        #     (e.g. 的/他/們/電/網) well above Kangxi dead characters [1..18], while
        #     staying strictly below high-frequency spoken Hakka homophones.
        if c_ppm > 0:
            # Concave-slightly-sublinear Zipf scaling preserves realistic dynamic range
            # for Rime Viterbi without letting the #1 char saturate int32.
            spoken_score = 320.0 * (c_ppm ** 0.94)
        else:
            spoken_score = 0.0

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

        base_char_mass = max(spoken_score + 0.45 * literacy_floor, literacy_floor)

        # 3b. Reading distribution P(r | c, d) across all readings of `ch`
        ev_map = word_char_reading_mass.get(ch, Counter())
        reading_scores: list[tuple[CharRecord, float, float]] = []
        raw_post_sum = 0.0

        for cr in recs:
            reg_m = _note_register_multiplier(cr.note, is_word=False)
            if cr.from_word_recovery:
                reg_m *= 0.92
            word_ev = ev_map.get(cr.code, 0.0)

            # Dirichlet prior favors primary char-table entry order when word_ev == 0
            prior_beta = 0.85 if cr.order_idx == 0 else (0.28 / (1.0 + 0.35 * cr.order_idx))

            # Huiyang curated standalone primary reading override (matches `to-hakka`)
            override_boost = 0.0
            if dialect_slug == "huiyang" and HUIYANG_STANDALONE_OVERRIDES.get(ch) == cr.code:
                override_boost = max(25.0, 2.5 * sum(ev_map.values()))

            # Check reading-guarded functional morpheme pool match
            func_floor = 0.0
            func_ev_boost = 0.0
            for pool in char_to_pools.get(ch, ()):
                if pool.reading_re.match(cr.code):
                    bonus = pool.canonical_bonus.get(ch, 1.0)
                    # Dialect-specific orthographic preference (e.g. 渠 in Changting, 倕 in Meixian)
                    pref = pool.dialect_prefer.get(dialect_slug)
                    if pref:
                        if ch == pref[0]:
                            bonus = max(bonus, 1.40)
                        elif ch in pref:
                            bonus = max(bonus, 1.15)
                    pooled_ppm = pool_ppm_by_name[pool.name] * bonus
                    func_floor = max(func_floor, 320.0 * (pooled_ppm ** 0.94))
                    # Weight functional evidence by entry order so primary tone dominates
                    order_decay = 1.0 if cr.order_idx == 0 else (0.35 / cr.order_idx)
                    func_ev_boost = max(func_ev_boost, (18.0 + 0.8 * sum(ev_map.values())) * order_decay)

            alpha_r = (word_ev + override_boost + func_ev_boost) * reg_m + prior_beta * reg_m
            raw_post_sum += alpha_r
            reading_scores.append((cr, alpha_r, func_floor))

        for cr, alpha_r, func_floor in reading_scores:
            p_r = alpha_r / raw_post_sum if raw_post_sum > 0 else (1.0 / len(recs))
            # Apply functional morpheme floor BEFORE multiplying by P(r | c, d) so
            # polytonic functional characters (e.g. Changting 個 ge3/ge5/ge6, Huiyang
            # 轉 zon3/zon5, Wuhua 哩 li3/li1) cleanly rank their primary tone #1
            # instead of emitting identical weights across all tones.
            effective_char_mass = max(base_char_mass, func_floor)
            joint_mass = effective_char_mass * p_r
            w_int = max(MIN_WEIGHT, min(MAX_CHAR_WEIGHT, int(round(joint_mass))))
            key = (cr.char, cr.code)
            if key not in char_weights or w_int > char_weights[key]:
                char_weights[key] = w_int

    # --- Step 4: Two-pass Viterbi-calibrated Multi-Character Word Weighting ---
    # Pass 1 estimate of total unigram mass W_d (chars + initial word mass)
    total_char_mass = float(sum(char_weights.values()))
    # Typical Rime dict with both chars & words has ~35-55% total mass in words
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

            # 4a. Empirical spoken Hakka word mass (scaled consistently with chars)
            # Consensus across 9 independent dialect word tables strongly validates
            # pan-Hakka core vocabulary (食飯, 日頭, 屋下, 唔係, 細人, 講話).
            cons_mult = 1.0 + 0.50 * math.log(w_cons)
            if w_ppm > 0:
                # Word PPM is naturally ~5-20x smaller than top char PPM because
                # there are ~100k word types vs ~4k active chars.
                spoken_w = 950.0 * (w_ppm ** 0.90) * cons_mult
            else:
                spoken_w = 0.0

            # 4b. Compute Rime Viterbi compositional split threshold:
            #   w_split(w) = Π w_char(c_i, r_i) / W_d^(L - 1)
            han = _extract_hanzi_chars(w)
            syls = wr.code.split()
            L = max(2, len(han))
            log_prod = 0.0
            for idx, ch in enumerate(han):
                syl = syls[idx] if idx < len(syls) else ""
                cw = char_weights.get((ch, syl))
                if cw is None:
                    # Fallback to max reading weight of `ch` in this dialect
                    cands = [char_weights[(ch, cr.code)] for cr in by_char.get(ch, ()) if (ch, cr.code) in char_weights]
                    cw = max(cands) if cands else 200
                log_prod += math.log(max(1.0, float(cw)))
            log_split = log_prod - (L - 1) * math.log(total_mass)
            # Guard against extreme overflow/underflow for very long proverbs
            split_threshold = math.exp(max(-10.0, min(14.0, log_split)))

            # 4c. Structural lexical cohesion prior (when word is attested in dict
            #     even if corpus count == 0 in small corpora)
            # Shorter colloquial compounds (L=2,3) have higher baseline probability
            # than long phrases or literary hapaxes.
            len_decay = 1.0 / (1.0 + 0.35 * max(0, L - 2))
            if is_proverb:
                # Keep proverbs searchable when typed fully, never hijacking prefixes
                dict_prior = 18.0 * cons_mult * len_decay
            elif is_literary:
                dict_prior = 22.0 * cons_mult * len_decay
            else:
                dict_prior = (110.0 * (w_cons ** 0.85)) * len_decay

            # 4d. Cohesion-calibrated Viterbi floor:
            # If the word is a genuine colloquial compound (`詞`/`熟語`, non-`書面`,
            # non-`又讀`) with either spoken corpus evidence OR multi-dialect
            # consensus >= 2, ensure it beats compositional split cleanly!
            cohesion_floor = 0.0
            if not is_proverb and not is_literary and not is_alt:
                if w_ppm >= 1.0 or w_cons >= 2:
                    # PMI-style cohesion bonus: stronger spoken/consensus -> stronger lock
                    cohesion_gain = 1.8 + 0.65 * math.log1p(w_ppm) + 0.55 * math.log(w_cons)
                    cohesion_floor = split_threshold * cohesion_gain
                elif wr.entry_type == "詞" and L <= 4:
                    # Ordinary single-dialect colloquial compound: gently clear split
                    cohesion_floor = split_threshold * 1.15
            elif is_literary and w_ppm >= 5.0 and not is_alt:
                # High-frequency modern standard terms tagged `書面` in Baoan (e.g. 中國, 學校)
                cohesion_floor = split_threshold * (1.2 + 0.35 * math.log1p(w_ppm))

            raw_score = max(spoken_w + 0.30 * dict_prior, dict_prior, cohesion_floor)
            final_score = raw_score * type_m * reg_m

            # Cap literary/proverb/alt words so they never eclipse top spoken words
            if is_proverb:
                final_score = min(final_score, 800.0)
            elif is_literary and w_ppm < 1.0:
                final_score = min(final_score, 1_500.0)

            w_int = max(MIN_WEIGHT, min(MAX_WORD_WEIGHT, int(round(final_score))))
            key = (wr.word, wr.code)
            if key not in weights or w_int > weights[key]:
                weights[key] = w_int
        return weights

    # Pass 1 -> compute actual total mass W_d -> Pass 2 self-consistent recalibration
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
