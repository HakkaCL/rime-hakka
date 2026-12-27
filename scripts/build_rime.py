#!/usr/bin/env python3
"""Generate all HakkaCL/rime-hakka `.dict.yaml`, `.schema.yaml`, and Plum recipes.

Reads upstream open-source data directly from sibling repositories without
duplicating source TSVs:
  - ../Hakka-Char-Tables/data/<slug>/*.tsv
  - ../Hakka-Word-Tables/data/<slug>/*.tsv
  - ../to-hakka/data/{huiyang_chars.tsv,huiyang_words.tsv}
  - data/corpus_priors.tsv (anonymized integer token frequencies)
  - data/common_chars.txt  (CC0 4,159 common Traditional Hanzi)

Key guarantees:
  1. Glottal `'iu` -> `iiu` in `.dict.yaml`, with `derive/^iiu([0-8]?)$/iu$1/`
     AFTER `i -> y` so typing `iiu` yields only `'iu` while typing `iu` yields
     both `iu` and `'iu`.
  2. Canonical 1-8 H++ tone notation preserved everywhere.
  3. Comprehensive folk typing compatibility via verified `speller/algebra`
     (zero `ng -> nk` corruption, zero syllabic `v -> w` corruption).
  4. Strictly Traditional Chinese dictionaries (zero `簡`-only char rows, zero
     `框式` frames, zero `□` placeholders, zero simplified output switches).
  5. Built-in Mandarin reverse lookup (`luna_pinyin`, trigger prefix `` ` ``).
  6. Multi-signal Hierarchical Empirical-Bayes + Viterbi-calibrated weights.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

# Allow importing compute_weights whether invoked from repo root or scripts/
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compute_weights import (  # noqa: E402
    CharRecord,
    WordRecord,
    FUNCTIONAL_POOLS,
    compute_dialect_weights,
    load_common_chars,
    load_corpus_priors,
)

HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")

# Canonical Hakka 1SG character (`𠊎`) fallback per dialect when the source
# character table lacks the glyph; readings come from the dialect configuration.
CANONICAL_1SG_BY_SLUG: dict[str, str] = {
    "huiyang": "ngai2",
    "meixian": "ngai2",
    "changting": "ngai1",
    "xingning": "ngai2",
    "wuhua": "ngai2",
    "dabu-baihou": "ngai2",
    "shenzhen-baoan": "ngai2",
    "hongkong-newterritories": "ngai2",
    "huidong-daling": "ngai2",
    "huiyang-danshui": "ngai2",
}

# Wuhua progressive coda assimilation on suffix `哩` produces mi/ni/ngi/bi/di/gi
# inside compounds; when recovering standalone `哩` for Wuhua's char table, keep
# only its true citation / sandhi-l reading (`li3`, `li1`).
WUHUA_LI_ALLOWED: frozenset[str] = frozenset({"li3", "li1"})
FUNCTIONAL_POOL_CHARS: frozenset[str] = frozenset(
    ch for pool in FUNCTIONAL_POOLS for ch in pool.members
)


def encode_rime_syllable(raw_syl: str) -> str:
    """Convert raw H++ syllable to Rime dict encoding (strip `*` sandhi, `'iu` -> `iiu`)."""
    s = raw_syl.strip().split("*", 1)[0]
    if s.startswith("'iu"):
        return "iiu" + s[3:]
    if "'" in s:
        raise ValueError(f"Unexpected non-'iu glottal syllable: {raw_syl!r}")
    return s


def encode_rime_pron(raw_pron: str) -> str:
    return " ".join(encode_rime_syllable(t) for t in raw_pron.split() if t)


def extract_hanzi(text: str) -> list[str]:
    return HANZI_RE.findall(text)


def load_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def build_global_consensus(
    char_tables_dir: Path,
    word_tables_dir: Path,
) -> tuple[dict[str, int], dict[str, int], set[str]]:
    """Compute cross-dialect attestation counts and strict Traditional char union."""
    char_dialects: dict[str, set[str]] = defaultdict(set)
    word_dialects: dict[str, set[str]] = defaultdict(set)
    all_trad_chars: set[str] = {"𠊎"}

    for p in sorted((char_tables_dir / "data").glob("*/*.tsv")):
        slug = p.parent.name
        rows = load_tsv(p)
        if not rows:
            continue
        ck = next(iter(rows[0].keys()))
        for r in rows:
            if r.get("字形") in ("繁", "通"):
                ch = r[ck].strip()
                if len(ch) == 1:
                    char_dialects[ch].add(slug)
                    all_trad_chars.add(ch)

    for p in sorted((word_tables_dir / "data").glob("*/*.tsv")):
        slug = p.parent.name
        rows = load_tsv(p)
        if not rows:
            continue
        wk = next(iter(rows[0].keys()))
        for r in rows:
            if r.get("類型") == "框式":
                continue
            w = r[wk].strip()
            if not w or "□" in w or "…" in w:
                continue
            word_dialects[w].add(slug)

    return (
        {ch: len(ds) for ch, ds in char_dialects.items()},
        {w: len(ds) for w, ds in word_dialects.items()},
        all_trad_chars,
    )


def load_huiyang_records(
    to_hakka_dir: Path,
    char_tables_dir: Path,
    word_tables_dir: Path,
) -> tuple[list[CharRecord], list[WordRecord]]:
    """Load Standard Huiyang (`to-hakka`) filtered strictly to Traditional chars."""
    # Build exact Traditional `(char, pron)` allowlist from Huiyang's upstream
    # char tables (HK + Huiyang-1987 + Huiyang-Danshui + Huidong-Daling, ONLY
    # `繁`/`通` rows) so dual-status chars like 种/体/宁 never leak simplified
    # readings (`種`/`體`/`寧`) into Standard Huiyang.
    trad_char_allow: set[str] = {"𠊎"}
    simp_only_pairs: set[tuple[str, str]] = set()
    trad_pairs: set[tuple[str, str]] = {("𠊎", "ngai2")}
    for rel in (
        "hongkong-newterritories/香港新界.tsv",
        "huiyang-1987/惠陽1987.tsv",
        "huiyang-danshui/惠陽淡水.tsv",
        "huidong-daling/惠東大嶺.tsv",
    ):
        p = char_tables_dir / "data" / rel
        if not p.exists():
            continue
        rows = load_tsv(p)
        if not rows:
            continue
        ck = next(iter(rows[0].keys()))
        for r in rows:
            ch = r[ck].strip()
            kp = r.get("客拼", "").strip()
            form = r.get("字形", "").strip()
            if len(ch) != 1 or not kp:
                continue
            # Normalize `'iu` -> `eu` to match Standard Huiyang (`to-hakka`)
            norm_p = ("eu" + kp[3:]) if kp.startswith("'iu") else kp
            if form in ("繁", "通"):
                trad_char_allow.add(ch)
                trad_pairs.add((ch, norm_p))
                # Also allow n-restored form (`l-` -> `n-`)
                if norm_p.startswith("l"):
                    trad_pairs.add((ch, "n" + norm_p[1:]))
            elif form == "簡":
                simp_only_pairs.add((ch, norm_p))
                if norm_p.startswith("l"):
                    simp_only_pairs.add((ch, "n" + norm_p[1:]))
    simp_only_pairs -= trad_pairs

    # Look up HKILANG word entry_type metadata so idioms/proverbs are tagged properly
    hk_word_types: dict[str, str] = {}
    hk_wp = word_tables_dir / "data/hongkong-newterritories/香港新界.tsv"
    if hk_wp.exists():
        for r in load_tsv(hk_wp):
            w = r.get("#詞", "").strip()
            if w and w not in hk_word_types:
                hk_word_types[w] = r.get("類型", "詞").strip() or "詞"

    # Load Traditional words from to-hakka
    word_records: list[WordRecord] = []
    word_chars: set[str] = set()
    wpath = to_hakka_dir / "data/huiyang_words.tsv"
    for line in wpath.read_text(encoding="utf-8").splitlines():
        if not line or "\t" not in line:
            continue
        w, prons_str = line.split("\t", 1)
        w = w.strip()
        if not w or "□" in w or "…" in w:
            continue
        han = extract_hanzi(w)
        if len(han) < 2:
            continue
        word_chars.update(han)
        etype = hk_word_types.get(w, "詞")
        if etype == "框式":
            continue
        for idx, raw_p in enumerate(p.strip() for p in prons_str.split("|") if p.strip()):
            code = encode_rime_pron(raw_p)
            note = "又讀" if idx > 0 else ""
            word_records.append(
                WordRecord(
                    word=w,
                    code=code,
                    raw_pron=raw_p,
                    hanzi_len=len(han),
                    entry_type=etype,
                    source="to-hakka標準惠陽",
                    note=note,
                )
            )

    # Also allow genuine Traditional word chars (excluding simplified-only pairs)
    trad_char_allow |= word_chars

    char_records: list[CharRecord] = []
    seen_char_codes: set[tuple[str, str]] = set()
    cpath = to_hakka_dir / "data/huiyang_chars.tsv"
    for line in cpath.read_text(encoding="utf-8").splitlines():
        if not line or "\t" not in line:
            continue
        ch, prons_str = line.split("\t", 1)
        ch = ch.strip()
        if len(ch) != 1 or ch not in trad_char_allow:
            continue
        kept_idx = 0
        for raw_p in (p.strip() for p in prons_str.split("|") if p.strip()):
            if (ch, raw_p) in simp_only_pairs:
                continue
            code = encode_rime_syllable(raw_p)
            if (ch, code) in seen_char_codes:
                continue
            seen_char_codes.add((ch, code))
            char_records.append(
                CharRecord(
                    char=ch,
                    code=code,
                    raw_pron=raw_p,
                    order_idx=kept_idx,
                    source="to-hakka標準惠陽",
                    note="",
                )
            )
            kept_idx += 1

    return char_records, word_records


def load_core_dialect_records(
    slug: str,
    char_rel: str,
    word_rel: str,
    char_tables_dir: Path,
    word_tables_dir: Path,
) -> tuple[list[CharRecord], list[WordRecord]]:
    """Load one curated core dialect strictly in Traditional Chinese.

    Also recovers Traditional characters attested in that dialect's own word
    table (e.g. Wuhua `哩`, Xingning `個`/`嫲`, Changting `係`, Huidong `魚`,
    or valid Traditional homographs like `松`/`谷`/`床`) so single-char input
    never has holes for characters present in the dialect's own words.
    """
    char_path = char_tables_dir / "data" / char_rel
    word_path = word_tables_dir / "data" / word_rel

    raw_char_rows = load_tsv(char_path)
    ck = next(iter(raw_char_rows[0].keys()))

    char_records: list[CharRecord] = []
    seen_char_codes: set[tuple[str, str]] = set()
    char_order: Counter[str] = Counter()
    # Keep track of `簡`-tagged rows ONLY in case a genuine Traditional homograph
    # (like 松/谷/里/只/姜/床/伙/划) appears in Traditional Hakka-Word-Tables
    simp_tagged_fallback: dict[str, list[dict[str, str]]] = defaultdict(list)

    for r in raw_char_rows:
        ch = r[ck].strip()
        kp = r.get("客拼", "").strip()
        form = r.get("字形", "").strip()
        if len(ch) != 1 or not kp or ch == "□":
            continue
        if form in ("繁", "通"):
            code = encode_rime_syllable(kp)
            if (ch, code) in seen_char_codes:
                continue
            seen_char_codes.add((ch, code))
            idx = char_order[ch]
            char_order[ch] += 1
            char_records.append(
                CharRecord(
                    char=ch,
                    code=code,
                    raw_pron=kp,
                    order_idx=idx,
                    source=r.get("來源", "").strip(),
                    note=r.get("註釋", "").strip(),
                )
            )
        elif form == "簡":
            simp_tagged_fallback[ch].append(r)

    present_chars: set[str] = {cr.char for cr in char_records}

    # Load Traditional words (excluding `框式` and `□` placeholders)
    word_records: list[WordRecord] = []
    seen_word_codes: set[tuple[str, str]] = set()
    word_aligned_counts: dict[str, Counter[str]] = defaultdict(Counter)

    raw_word_rows = load_tsv(word_path)
    wk = next(iter(raw_word_rows[0].keys()))

    for r in raw_word_rows:
        etype = r.get("類型", "詞").strip() or "詞"
        if etype == "框式":
            continue
        w = r[wk].strip()
        kp = r.get("客拼", "").strip()
        note = r.get("註釋", "").strip()
        source = r.get("來源", "").strip()
        if not w or not kp or "□" in w or "…" in w:
            continue
        han = extract_hanzi(w)
        if len(han) < 2:
            continue
        code = encode_rime_pron(kp)
        if (w, code) in seen_word_codes:
            continue
        seen_word_codes.add((w, code))
        word_records.append(
            WordRecord(
                word=w,
                code=code,
                raw_pron=kp,
                hanzi_len=len(han),
                entry_type=etype,
                source=source,
                note=note,
            )
        )
        # Collect aligned readings for missing-char recovery (skip 合音, 同音借字 & 輕聲變讀 0 調)
        syls = code.split()
        if len(han) == len(syls) and "合音" not in note and "同音借字" not in note:
            for ch, syl in zip(han, syls):
                if syl.endswith("0"):
                    continue
                if (ch, syl) not in seen_char_codes:
                    word_aligned_counts[ch][syl] += 1

    # Recover Traditional characters and additional closed-class readings attested
    # in this dialect's own word table. Existing functional characters require
    # two aligned word attestations for a new reading; wholly missing characters
    # keep the original single-attestation recovery rule. Other existing chars
    # retain the original inventory behavior pending per-entry linguistic review.
    for ch, syl_counts in sorted(word_aligned_counts.items()):
        is_new_char = ch not in present_chars
        if not is_new_char and ch not in FUNCTIONAL_POOL_CHARS:
            continue
        # Special guard: Wuhua suffix `哩` undergoes progressive coda assimilation
        # (mi/ni/ngi/bi/di/gi); keep only base `li3`/`li1` as standalone readings.
        if slug == "wuhua" and ch == "哩":
            if is_new_char:
                for syl in ("li3", "li1"):
                    if (ch, syl) not in seen_char_codes:
                        seen_char_codes.add((ch, syl))
                        char_records.append(
                            CharRecord(
                                char=ch,
                                code=syl,
                                raw_pron=syl,
                                order_idx=char_order[ch],
                                source="詞表補全（本音）",
                                note="",
                                from_word_recovery=True,
                            )
                        )
                        char_order[ch] += 1
                present_chars.add(ch)
            continue

        # Prefer aligned readings that are ALSO supported by the word table
        # (and corroborated by `simp_tagged_fallback` if this is a Traditional homograph
        # like 松/谷/里/只/姜/床/伙/划).
        fallback_syls = {
            encode_rime_syllable(fr["客拼"].strip())
            for fr in simp_tagged_fallback.get(ch, ())
            if fr.get("客拼", "").strip()
        }
        chosen: list[str] = []
        min_count = 1 if is_new_char else 2
        for syl, cnt in syl_counts.most_common():
            if (ch, syl) in seen_char_codes:
                continue
            if syl in fallback_syls or cnt >= min_count:
                # Filter noisy one-off assimilated tokens if we have a dominant reading
                if chosen and cnt == 1 and syl_counts[chosen[0]] >= 4 and syl not in fallback_syls:
                    continue
                chosen.append(syl)
        for syl in chosen:
            if (ch, syl) not in seen_char_codes:
                seen_char_codes.add((ch, syl))
                char_records.append(
                    CharRecord(
                        char=ch,
                        code=syl,
                        raw_pron=syl,
                        order_idx=char_order[ch],
                        source="詞表對位補全",
                        note="",
                        from_word_recovery=True,
                    )
                )
                char_order[ch] += 1
        if chosen:
            present_chars.add(ch)

    # Ensure canonical Hakka 1SG glyph `𠊎` remains typable when absent from
    # the source table, using the dialect's configured 1SG reading.
    if "𠊎" not in present_chars and slug in CANONICAL_1SG_BY_SLUG:
        syl = CANONICAL_1SG_BY_SLUG[slug]
        if ( "𠊎", syl) not in seen_char_codes:
            seen_char_codes.add(("𠊎", syl))
            char_records.append(
                CharRecord(
                    char="𠊎",
                    code=syl,
                    raw_pron=syl,
                    order_idx=0,
                    source="客語正字補全",
                    note="",
                )
            )
            present_chars.add("𠊎")

    return char_records, word_records


def build_algebra_lines(dialect: dict[str, Any]) -> list[tuple[str, str]]:
    """Build verified ordered Rime `speller/algebra` rules for `dialect`.

    Returns list of `(rule, comment)` tuples. Order strictly follows the
    phonological audit to prevent `ng -> nk`, `iiu -> yiu`, `v3 -> w3`, and
    coda-before-zero-initial ordering bugs.
    """
    feat = dialect["features"]
    tones = set(dialect["tones"])
    has_checked = "7" in tones or "8" in tones
    rules: list[tuple[str, str]] = []

    # 1. Meixian [ə] -> Guangdong em/en/eb/ed (must precede coda conversion)
    if feat.get("has_meixian_iim"):
        rules.append(
            ("derive/^([zcs])ii([mnbd])([0-8]?)$/$1e$2$3/", "相容梅縣廣東客拼 em/en/eb/ed")
        )

    # 2. Meixian Guangdong pinyin ji/qi/xi habit (precedes apical ii->i)
    if feat.get("has_meixian_jqx"):
        rules.append(("derive/^zi(?!i)/ji/", "相容梅縣廣東客拼 ji/qi/xi"))
        rules.append(("derive/^ci(?!i)/qi/", ""))
        rules.append(("derive/^si(?!i)/xi/", ""))

    # 2b. Meixian Guangdong pinyin syllabic nasal ng -> n (anchored to protect ngai/ngin/-ng)
    if feat.get("has_meixian_ng_to_n"):
        rules.append(
            ("derive/^ng([0-8]?)$/n$1/", "相容梅縣廣東客拼成音節鼻音 ng 寫作 n")
        )

    # 3. Apical vowel ii -> i (covers z/c/s/zh/ch/sh/rh before rh->r)
    if feat.get("has_apical_ii"):
        if feat.get("has_rh"):
            rules.append(
                ("derive/^([zcs]h?|rh)ii([0-8]?)$/$1i$2/", "相容舌尖元音 ii 簡寫作 i")
            )
        elif feat.get("has_zh_ch_sh"):
            rules.append(
                ("derive/^([zcs]h?)ii([0-8]?)$/$1i$2/", "相容舌尖元音 ii 簡寫作 i")
            )
        else:
            rules.append(
                ("derive/^([zcs])ii([0-8]?)$/$1i$2/", "相容舌尖元音 ii 簡寫作 i")
            )

    # 4. Dialect-specific vowel & sibilant mergers
    if feat.get("has_oo"):
        rules.append(("derive/oo/o/", "相容長汀 oo 簡寫作 o"))
    if feat.get("has_ee"):
        rules.append(("derive/ee/e/", "相容大埔百侯 ee 簡寫作 e"))
    if feat.get("has_zh_ch_sh"):
        rules.append(("derive/^([zcs])h/$1/", "相容 zh/ch/sh 簡寫作 z/c/s"))
    if feat.get("has_rh"):
        rules.append(("derive/^rh/r/", "相容 rh 簡寫作 r"))

    # 5. Zero-initial y-/w- habits (precedes checked-coda conversion and iiu->iu)
    rules.append(("derive/^i([aeo])/y$1/", "相容齊齒零聲母 y- 拼寫（如 ia→ya, ie→ye, ien→yen）"))
    rules.append(("derive/^iu([a-z])/yu$1/", "iu 帶韻尾時去 i：iun→yun, iung→yung, iud→yud, iug→yug, iui→yui"))
    rules.append(("derive/^iu([0-8]?)$/yiu$1/", "單獨 iu 保留 i：iu→yiu"))
    rules.append(("derive/^i([bdgmn])/yi$1/", "相容齊齒零聲母 yi- 拼寫（如 id→yid, in→yin）"))
    rules.append(("derive/^i([0-8]?)$/yi$1/", ""))
    rules.append(("derive/^u([aeio])/w$1/", "相容合口零聲母 w- 拼寫（如 ua→wa, ui→wi）"))
    rules.append(("derive/^u([bdgmn])/wu$1/", "相容合口零聲母 wu- 拼寫（如 un→wun, ud→wud）"))
    rules.append(("derive/^u([0-8]?)$/wu$1/", ""))

    # 6. Folk v- -> w- (vowel-guarded so syllabic v stays untouched)
    if feat.get("enable_v_to_w"):
        rules.append(("derive/^v([aeiou])/w$1/", "相容民間以 w 代 v"))

    # 7. Glottal 'iu encoded as iiu -> also match typing iu (follows i->y)
    if feat.get("has_iiu"):
        rules.append(("derive/^iiu([0-8]?)$/iu$1/", "喉塞音 iiu（'iu）相容打 iu 出候選"))

    # 8. Checked-tone codas -b/-d/-g -> -p/-t/-k (vowel-guarded g preserves -ng)
    if has_checked:
        rules.append(("derive/b([0-8]?)$/p$1/", "相容入聲尾 -b/-d/-g 寫作 -p/-t/-k"))
        rules.append(("derive/d([0-8]?)$/t$1/", ""))
        rules.append(("derive/([aeiou])g([0-8]?)$/$1k$2/", ""))

    # 9. Strip tone digits for clean toneless typing (digits 1-9 stay dedicated
    #    to Rime candidate selection; `.dict.yaml` keeps full 1-8 H++ tones for
    #    `spelling_hints` and Mandarin reverse lookup) + initial abbreviations
    rules.append(("xform/[0-8]$//", "略去聲調輸入（詞典保留 1–8 調供候選標調與反查，數字鍵 1–9 專用於選詞）"))
    rules.append(("abbrev/^(ng|[zcs]h).+$/$1/", "雙字母聲母簡拼（ng, zh, ch, sh）"))
    rules.append(("abbrev/^([a-z]).+$/$1/", "首字母簡拼"))

    return rules


def render_schema_yaml(dialect: dict[str, Any], version: str) -> str:
    """Render a clean, idiomatic Rime `.schema.yaml` with Mandarin reverse lookup."""
    schema_id = dialect["id"]
    name = dialect["name"]
    desc = re.sub(r"([，。、；：（）「」])\s+", r"\1", dialect["description"])
    algebra_lines = build_algebra_lines(dialect)

    lines: list[str] = [
        "# Rime schema",
        "# encoding: utf-8",
        "",
        "schema:",
        f"  schema_id: {schema_id}",
        f"  name: {name}",
        f'  version: "{version}"',
        "  author:",
        "    - 客家話計算語言學工作組 HakkaCL <https://github.com/HakkaCL>",
        "  description: |",
        f"    {desc}",
        "  dependencies:",
        "    - luna_pinyin",
        "",
        "switches:",
        "  - name: ascii_mode",
        "    reset: 0",
        "    states: [ 中文, 西文 ]",
        "  - name: full_shape",
        "    states: [ 半角, 全角 ]",
        "  - name: ascii_punct",
        "    states: [ 。，, ．， ]",
        "  - options: [ noop, variants_hk, trad_tw ]",
        "    reset: 0",
        "    states: [ 原生繁體, 香港繁體, 臺灣繁體 ]",
        "",
        "engine:",
        "  processors:",
        "    - ascii_composer",
        "    - recognizer",
        "    - key_binder",
        "    - speller",
        "    - punctuator",
        "    - selector",
        "    - navigator",
        "    - express_editor",
        "  segmentors:",
        "    - ascii_segmentor",
        "    - matcher",
        "    - abc_segmentor",
        "    - punct_segmentor",
        "    - fallback_segmentor",
        "  translators:",
        "    - punct_translator",
        "    - script_translator",
        "    - reverse_lookup_translator",
        "  filters:",
        "    - simplifier@variants_hk",
        "    - simplifier@trad_tw",
        "    - uniquifier",
        "",
        "speller:",
        "  alphabet: zyxwvutsrqponmlkjihgfedcba",
        '  delimiter: " \'"',
        "  algebra:",
    ]

    if dialect["features"].get("has_nl_distinction"):
        lines.append(
            f"    # 泥來混同（單向 n- → l- 懶音，預設關閉；取消下行註釋或在 {schema_id}.custom.yaml 啟用後重新部署）"
        )
        lines.append("    # - derive/^n([aeiou])/l$1/")

    for rule, comment in algebra_lines:
        if comment:
            lines.append(f"    - {rule}  # {comment}")
        else:
            lines.append(f"    - {rule}")

    if not dialect["features"].get("enable_v_to_w"):
        lines.append(
            f"    # 如需將 v 併入 w，可在 {schema_id}.custom.yaml 透過 speller/algebra/+ 加入 - derive/^v([aeiou])/w$1/"
        )

    lines.extend(
        [
            "",
            "translator:",
            f"  dictionary: {schema_id}",
            "  spelling_hints: 8",
            "",
            "reverse_lookup:",
            "  dictionary: luna_pinyin",
            '  prefix: "`"',
            "  suffix: \"'\"",
            "  tips: 〔普通話反查〕",
            "  preedit_format:",
            "    - xform/([nl])v/$1ü/",
            "    - xform/([nl])ue/$1üe/",
            "    - xform/([jqxy])v/$1u/",
            "  comment_format:",
            "    - xform/^/[/ ",
            "    - xform/$/]/",
            "",
            "variants_hk:",
            "  option_name: variants_hk",
            "  opencc_config: t2hk.json",
            "",
            "trad_tw:",
            "  option_name: trad_tw",
            "  opencc_config: t2tw.json",
            "",
            "punctuator:",
            "  import_preset: default",
            "",
            "key_binder:",
            "  import_preset: default",
            "",
            "recognizer:",
            "  import_preset: default",
            "  patterns:",
            "    reverse_lookup: \"^`[a-z']*'?$\"",
            "",
        ]
    )
    # Clean trailing space on `xform/^/[/`
    return "\n".join(line.replace("xform/^/[/ ", "xform/^/[/") for line in lines)


def render_dict_yaml(
    dialect: dict[str, Any],
    version: str,
    char_weights: dict[tuple[str, str], int],
    word_weights: dict[tuple[str, str], int],
) -> str:
    """Render a strictly Traditional Rime `.dict.yaml` sorted cleanly by weight."""
    schema_id = dialect["id"]
    name = dialect["name"]

    header = [
        "# Rime dictionary",
        "# encoding: utf-8",
        f"# {name}（H++ 1–8 調，全繁體）",
        "# https://github.com/HakkaCL/rime-hakka",
        "",
        "---",
        f"name: {schema_id}",
        f'version: "{version}"',
        "sort: by_weight",
        "use_preset_vocabulary: false",
        "columns:",
        "  - text",
        "  - code",
        "  - weight",
        "...",
        "",
    ]

    # Single characters first (sorted by weight desc, code asc, char asc)
    char_rows = sorted(
        char_weights.items(),
        key=lambda kv: (-kv[1], kv[0][1], kv[0][0]),
    )
    word_rows = sorted(
        word_weights.items(),
        key=lambda kv: (-kv[1], kv[0][1], kv[0][0]),
    )

    body = ["# 單字"]
    for (ch, code), w in char_rows:
        body.append(f"{ch}\t{code}\t{w}")

    body.append("")
    body.append("# 詞彙")
    for (word, code), w in word_rows:
        body.append(f"{word}\t{code}\t{w}")

    body.append("")
    return "\n".join(header + body)


def render_plum_recipes(dialects: list[dict[str, Any]], out_dir: Path) -> None:
    """Generate Plum-compliant root `recipe.yaml` + `recipes/*.recipe.yaml`.

    Follows rime/plum `scripts/recipe.sh` strictly:
      - `install_files:` at top level (column 0)
      - `description:` directly under `recipe:` (sibling of `Rx:` and `args:`)
      - `Rx:` matches relative recipe path (e.g. `recipes/huiyang`) for sub-recipes
    """
    all_ids = [d["id"] for d in dialects]

    def _recipe_yaml(rx: str, desc: str, schema_ids: list[str]) -> str:
        files = []
        for sid in schema_ids:
            files.append(f"{sid}.schema.yaml")
            files.append(f"{sid}.dict.yaml")
        file_block = "\n  ".join(files)
        return "\n".join(
            [
                "# encoding: utf-8",
                "---",
                "recipe:",
                f"  Rx: {rx}",
                "  args:",
                "  description: >-",
                f"    {desc}",
                "install_files: >-",
                f"  {file_block}",
                "",
            ]
        )

    # Root recipe installs the default Standard Huiyang schema only
    (out_dir / "recipe.yaml").write_text(
        _recipe_yaml(
            "HakkaCL/rime-hakka",
            "客家話 Rime 輸入方案（預設標準惠陽腔；全繁體、H++ 1–8 調、支援普通話反查）",
            ["hakka_huiyang"],
        ),
        encoding="utf-8",
        newline="\n",
    )

    recipes_dir = out_dir / "recipes"
    recipes_dir.mkdir(parents=True, exist_ok=True)

    (recipes_dir / "all.recipe.yaml").write_text(
        _recipe_yaml(
            "recipes/all",
            "客家話全部方言點 Rime 輸入方案（含全部十個方言點）",
            all_ids,
        ),
        encoding="utf-8",
        newline="\n",
    )

    for d in dialects:
        short_key = d["id"].removeprefix("hakka_")
        (recipes_dir / f"{short_key}.recipe.yaml").write_text(
            _recipe_yaml(
                f"recipes/{short_key}",
                f"{d['name']} Rime 輸入方案（全繁體、H++ 1–8 調、支援普通話反查）",
                [d["id"]],
            ),
            encoding="utf-8",
            newline="\n",
        )

    # Optional unidirectional n- -> l- lazy-sound patch file + Plum patch recipe
    (out_dir / "hakka_nl_fuzzy.yaml").write_text(
        "\n".join(
            [
                "# encoding: utf-8",
                "# 客家話泥來混同（單向 n- → l- 懶音）補丁",
                "# 僅將泥母 n- 併入來母 l-，不影響 ng-（如 𠊎 ngai、人 ngin）與成音節鼻音 n。",
                "",
                "patch:",
                '  "speller/algebra/+":',
                "    - derive/^n([aeiou])/l$1/",
                "    - abbrev/^l.+$/l/",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )

    (recipes_dir / "nl_fuzzy.recipe.yaml").write_text(
        "\n".join(
            [
                "# encoding: utf-8",
                "---",
                "recipe:",
                "  Rx: recipes/nl_fuzzy",
                "  args:",
                "    - schema=hakka_huiyang",
                "  description: >-",
                "    啟用泥來混同（單向 n- → l- 懶音，預設應用於標準惠陽腔）",
                "",
                "install_files: >-",
                "  hakka_nl_fuzzy.yaml",
                "",
                "patch_files:",
                "  ${schema:-hakka_huiyang}.custom.yaml:",
                "    - patch/+:",
                "        __include: hakka_nl_fuzzy:/patch",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )


def build_all(
    *,
    presets_path: Path,
    char_tables_dir: Path,
    word_tables_dir: Path,
    to_hakka_dir: Path,
    priors_path: Path,
    common_chars_path: Path,
    out_dir: Path,
    only_ids: set[str] | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(presets_path.read_text(encoding="utf-8"))
    version = str(cfg.get("repo_version", "0.1.0"))
    dialects: list[dict[str, Any]] = cfg["dialects"]

    priors = load_corpus_priors(priors_path)
    common_chars = load_common_chars(common_chars_path)
    global_char_cons, global_word_cons, _ = build_global_consensus(
        char_tables_dir, word_tables_dir
    )

    summary: dict[str, Any] = {
        "version": version,
        "corpus_priors_loaded": len(priors),
        "common_chars_loaded": len(common_chars),
        "dialects": {},
    }

    for d in dialects:
        sid = d["id"]
        if only_ids and sid not in only_ids:
            continue

        if d["source_mode"] == "to_hakka_huiyang":
            char_recs, word_recs = load_huiyang_records(
                to_hakka_dir, char_tables_dir, word_tables_dir
            )
        else:
            char_recs, word_recs = load_core_dialect_records(
                d["slug"],
                d["char_table"],
                d["word_table"],
                char_tables_dir,
                word_tables_dir,
            )

        char_weights, word_weights, diag = compute_dialect_weights(
            dialect_slug=d["slug"],
            corpus_weights=d.get("corpus_weights", {}),
            char_records=char_recs,
            word_records=word_recs,
            priors=priors,
            common_chars=common_chars,
            global_char_consensus=global_char_cons,
            global_word_consensus=global_word_cons,
        )

        schema_text = render_schema_yaml(d, version)
        dict_text = render_dict_yaml(d, version, char_weights, word_weights)

        (out_dir / f"{sid}.schema.yaml").write_text(schema_text, encoding="utf-8", newline="\n")
        (out_dir / f"{sid}.dict.yaml").write_text(dict_text, encoding="utf-8", newline="\n")

        summary["dialects"][sid] = {
            "name": d["name"],
            "slug": d["slug"],
            "tier": d["tier"],
            "tones": "".join(d["tones"]),
            "char_entries": len(char_weights),
            "unique_chars": len({ch for ch, _ in char_weights}),
            "word_entries": len(word_weights),
            "unique_words": len({w for w, _ in word_weights}),
            "word_mass_share": round(diag["word_mass_share"], 4),
            "dict_kb": round((out_dir / f"{sid}.dict.yaml").stat().st_size / 1024, 1),
        }

    if not only_ids:
        render_plum_recipes(dialects, out_dir)

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--presets", type=Path, default=REPO_ROOT / "presets/dialects.yaml")
    ap.add_argument("--char-tables", type=Path, default=REPO_ROOT.parent / "Hakka-Char-Tables")
    ap.add_argument("--word-tables", type=Path, default=REPO_ROOT.parent / "Hakka-Word-Tables")
    ap.add_argument("--to-hakka", type=Path, default=REPO_ROOT.parent / "to-hakka")
    ap.add_argument("--priors", type=Path, default=REPO_ROOT / "data/corpus_priors.tsv")
    ap.add_argument("--common-chars", type=Path, default=REPO_ROOT / "data/common_chars.txt")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT)
    ap.add_argument("--only", type=str, default="", help="Comma-separated schema IDs to build")
    args = ap.parse_args()

    only_ids = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    summary = build_all(
        presets_path=args.presets,
        char_tables_dir=args.char_tables,
        word_tables_dir=args.word_tables,
        to_hakka_dir=args.to_hakka,
        priors_path=args.priors,
        common_chars_path=args.common_chars,
        out_dir=args.out_dir,
        only_ids=only_ids,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
