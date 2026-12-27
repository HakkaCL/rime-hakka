"""Unified Layer-1 standard TSV loader for all ten Hakka dialects.

All ten dialects share the exact same headed TSV schema:
  - Character table (10 cols): `#字 字形 UCODE 客拼 聲母 韻母 聲調 音標 來源 註釋`
  - Word table (7 cols):       `#詞 客拼 音標 字數 類型 來源 註釋`

Nine single-point fieldwork dialects live under `Hakka-Char-Tables/data/` and
`Hakka-Word-Tables/data/`; Standard Huiyang (phonologically standardized, not
raw single-point fieldwork) lives under `to-hakka/data/standard/`.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from compute_weights import CharRecord, FUNCTIONAL_POOLS, WordRecord  # noqa: E402

HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")

FRAG_DIALECTS: frozenset[str] = frozenset(
    {
        "hakka_huiyang",
        "hakka_meixian",
        "hakka_changting",
        "hakka_xingning",
        "hakka_wuhua",
        "hakka_dabu",
    }
)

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


def resolve_dialect_paths(
    dialect: dict[str, Any],
    char_tables_dir: Path,
    word_tables_dir: Path,
    to_hakka_dir: Path,
) -> tuple[Path, Path]:
    """Resolve `(char_tsv_path, word_tsv_path)` from `presets/dialects.yaml`."""
    mode = dialect.get("source_mode", "core_tables")
    if mode == "to_hakka_standard":
        base = to_hakka_dir / "data"
        return base / dialect["char_table"], base / dialect["word_table"]
    if mode == "core_tables":
        return (
            char_tables_dir / "data" / dialect["char_table"],
            word_tables_dir / "data" / dialect["word_table"],
        )
    raise ValueError(f"Unsupported source_mode {mode!r} for dialect {dialect.get('id')!r}")


def load_fieldwork_word_set(
    dialect: dict[str, Any],
    word_tables_dir: Path,
    to_hakka_dir: Path,
    *,
    char_tables_dir: Path | None = None,
) -> set[str]:
    """Load Layer-1 word surfaces using the unified headed 7-column TSV schema."""
    ct_dir = char_tables_dir or (word_tables_dir.parent / "Hakka-Char-Tables")
    _char_path, word_path = resolve_dialect_paths(dialect, ct_dir, word_tables_dir, to_hakka_dir)
    words: set[str] = set()
    with word_path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            w = (row.get("詞條") or row.get("詞彙") or next(iter(row.values()))).strip()
            if w:
                words.add(w)
    return words


def build_global_consensus(
    dialects: list[dict[str, Any]],
    char_tables_dir: Path,
    word_tables_dir: Path,
    to_hakka_dir: Path,
) -> tuple[dict[str, int], dict[str, int], set[str]]:
    """Compute cross-dialect attestation counts and strict Traditional char union."""
    char_dialects: dict[str, set[str]] = defaultdict(set)
    word_dialects: dict[str, set[str]] = defaultdict(set)
    all_trad_chars: set[str] = {"𠊎"}

    # Include all 9 fieldwork tables (plus any standard table in presets)
    seen_char_paths: set[Path] = set()
    seen_word_paths: set[Path] = set()
    for p in sorted((char_tables_dir / "data").glob("*/*.tsv")):
        seen_char_paths.add(p.resolve())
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
        seen_word_paths.add(p.resolve())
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

    for d in dialects:
        cp, wp = resolve_dialect_paths(d, char_tables_dir, word_tables_dir, to_hakka_dir)
        slug = d["slug"]
        if cp.exists() and cp.resolve() not in seen_char_paths:
            seen_char_paths.add(cp.resolve())
            rows = load_tsv(cp)
            if rows:
                ck = next(iter(rows[0].keys()))
                for r in rows:
                    if r.get("字形") in ("繁", "通"):
                        ch = r[ck].strip()
                        if len(ch) == 1:
                            char_dialects[ch].add(slug)
                            all_trad_chars.add(ch)
        if wp.exists() and wp.resolve() not in seen_word_paths:
            seen_word_paths.add(wp.resolve())
            rows = load_tsv(wp)
            if rows:
                wk = next(iter(rows[0].keys()))
                for r in rows:
                    if r.get("類型") == "框式":
                        continue
                    w = r[wk].strip()
                    if w and "□" not in w and "…" not in w:
                        word_dialects[w].add(slug)

    return (
        {ch: len(ds) for ch, ds in char_dialects.items()},
        {w: len(ds) for w, ds in word_dialects.items()},
        all_trad_chars,
    )


def load_standard_dialect_records(
    dialect: dict[str, Any],
    char_path: Path,
    word_path: Path,
) -> tuple[list[CharRecord], list[WordRecord]]:
    """Unified loader for any dialect in standard headed 10-col/7-col TSV format.

    Enforces strictly Traditional Chinese (`繁`/`通`), excludes `框式` frames
    and `□`/`…` placeholders, recovers Traditional characters attested in the
    dialect's own words (with Wuhua `哩` assimilation guard), and guarantees
    canonical 1SG `𠊎` coverage.
    """
    slug = dialect["slug"]
    is_standard_derived = dialect.get("source_mode") == "to_hakka_standard"

    raw_char_rows = load_tsv(char_path)
    ck = next(iter(raw_char_rows[0].keys()))

    char_records: list[CharRecord] = []
    seen_char_codes: set[tuple[str, str]] = set()
    char_order: Counter[str] = Counter()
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
        if is_standard_derived:
            continue
        syls = code.split()
        if len(han) == len(syls) and "合音" not in note and "同音借字" not in note:
            for ch, syl in zip(han, syls):
                if syl.endswith("0"):
                    continue
                if (ch, syl) not in seen_char_codes:
                    word_aligned_counts[ch][syl] += 1

    # Standard-derived Huiyang already carries exact `繁`/`通`/`簡` tags for
    # every word-attested character, so skip word-aligned recovery to preserve
    # 100.00% set parity with v0.2.6.
    if not is_standard_derived:
        for ch, syl_counts in sorted(word_aligned_counts.items()):
            is_new_char = ch not in present_chars
            if not is_new_char and ch not in FUNCTIONAL_POOL_CHARS:
                continue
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
                    if (
                        chosen
                        and cnt == 1
                        and syl_counts[chosen[0]] >= 4
                        and syl not in fallback_syls
                    ):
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

    if "𠊎" not in present_chars and slug in CANONICAL_1SG_BY_SLUG:
        syl = CANONICAL_1SG_BY_SLUG[slug]
        if ("𠊎", syl) not in seen_char_codes:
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
