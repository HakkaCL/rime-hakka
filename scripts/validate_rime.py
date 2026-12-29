#!/usr/bin/env python3
"""Comprehensive QA & regression validator for HakkaCL/rime-hakka.

Validates:
  1. YAML syntax & required Rime schema fields (dependencies, reverse_lookup,
     no `simplifier`, H++ 1-8 alphabet, `iiu -> iu` ordering).
  2. `.dict.yaml` structural integrity: 3 TAB columns, zero duplicate `(text, code)`,
     zero glottal `'` in codes, zero `□`/`……` placeholders, strictly Traditional
     character audit (zero mainland simplified-only leaks).
  3. Phonological validity of every unique syllable via `pyhakka.validate_syllable`
     (when `pyhakka` is installed).
  4. Full Rime `Projection::Apply` algebra simulation on every unique syllable:
     - 0 invalid `-nk` keys (`ng` protection)
     - 0 invalid `w1/w3/w5` keys from Dabu syllabic `v`
     - `iiu1` -> `iu1` & `iu` (compatible) while `iiu1` != `yiu1`
     - `ib7` -> `yip7` (`zero_initial` before `coda`)
     - Meixian `ziib7` -> `zep7` AND `zii1` -> `zi1` WITHOUT leaking into `ji1`
     - Xingning/Dabu `rhii` -> `ri`
  5. Linguistic ranking assertions (Top-1/Top-3 native Hakka priority & Viterbi
     phrase cohesion checks).
  6. Plum `recipe.yaml` and `recipes/*.recipe.yaml` file existence verification.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from compiler.gram import audit_gram_binary  # noqa: E402
from compiler.panlex import (  # noqa: E402
    load_colloquial_readings,
    load_variant_borrow,
    load_wenbai_rules,
)
from compiler.upstream import (  # noqa: E402
    FRAG_DIALECTS,
    load_fieldwork_word_set,
    resolve_dialect_paths,
)

# Unambiguous mainland-only simplified characters (excluding classical Traditional
# homographs with independent Kangxi/Guangyun readings like 种 cung1 and 机 gi1).
STRICT_SIMP_ONLY: frozenset[str] = frozenset(
    "国华语东车马风龙门见贝长鸟鱼们这为发时会对说经过来进还没样点关开头实现问题学义电场动产务应当该认识书记写读话请让给无"
)

FRAG_CANARY_WORDS: tuple[str, ...] = ("去看電", "係兩", "用下好", "落屎窖")
ALLOWED_OPENCC_CONFIGS: dict[str, str] = {
    "variants_hk": "t2hk.json",
    "trad_tw": "t2tw.json",
}
ALLOWED_RECIPE_TOML_KEYS: frozenset[str] = frozenset({"recipe", "install", "params", "steps"})


def load_upstream_fieldwork_words(repo_root: Path, dialect: dict[str, Any]) -> set[str]:
    """Load Layer-1 word surfaces via the unified headed 7-column TSV loader."""
    return load_fieldwork_word_set(
        dialect,
        repo_root.parent / "Hakka-Word-Tables",
        repo_root.parent / "to-hakka",
        char_tables_dir=repo_root.parent / "Hakka-Char-Tables",
    )


def parse_rime_rule(rule: str) -> tuple[str, str, str]:
    """Parse a Rime algebra rule `op/pattern/replacement/` into Python regex."""
    m = re.match(r"^(xform|derive|abbrev|erase)/(.*)/(.*)/$", rule)
    if not m:
        raise ValueError(f"Unsupported Rime algebra rule syntax: {rule!r}")
    op, pat, repl = m.groups()
    # Convert Perl $1/$2 backrefs to Python \1/\2
    py_repl = re.sub(r"\$(\d+)", r"\\\1", repl)
    return op, pat, py_repl


def simulate_algebra(syllables: set[str], algebra: list[str]) -> dict[str, set[str]]:
    """Simulate Rime `Projection::Apply` sequentially on each syllable."""
    compiled = [(op, re.compile(pat), repl) for op, pat, repl in (parse_rime_rule(r) for r in algebra)]
    out: dict[str, set[str]] = {}
    for syl in syllables:
        keys: set[str] = {syl}
        for op, regex, repl in compiled:
            next_keys = set(keys) if op in ("derive", "abbrev") else set()
            for k in keys:
                if op == "erase":
                    if not regex.search(k):
                        next_keys.add(k)
                else:
                    if regex.search(k):
                        nk = regex.sub(repl, k)
                        if nk:
                            next_keys.add(nk)
                    elif op == "xform":
                        next_keys.add(k)
            keys = next_keys
        out[syl] = keys
    return out


def load_dict_entries(dict_path: Path) -> tuple[dict[str, Any], list[tuple[str, str, int]]]:
    text = dict_path.read_text(encoding="utf-8")
    m = re.search(r"^---\n(.*?)\n\.\.\.\n", text, flags=re.S | re.M)
    if not m:
        raise ValueError(f"{dict_path.name}: missing YAML frontmatter `--- ...`")
    meta = yaml.safe_load(m.group(1))
    body = text[m.end() :]
    entries: list[tuple[str, str, int]] = []
    for lineno, line in enumerate(body.splitlines(), start=1):
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(f"{dict_path.name} body line {lineno}: expected 3 TAB fields, got {len(parts)}: {line!r}")
        word, code, w_str = parts
        w = int(w_str)
        if not (1 <= w <= 100_000_000):
            raise ValueError(f"{dict_path.name} body line {lineno}: weight out of range: {w}")
        entries.append((word, code, w))
    return meta, entries


def validate_repo(
    repo_root: Path,
    check_pyhakka: bool = True,
    strict_upstream: bool = False,
    audit_grams: bool = False,
) -> list[str]:
    errors: list[str] = []
    cfg = yaml.safe_load((repo_root / "presets/dialects.yaml").read_text(encoding="utf-8"))
    dialects: list[dict[str, Any]] = cfg["dialects"]

    word_tables_dir = repo_root.parent / "Hakka-Word-Tables" / "data"
    to_hakka_words = repo_root.parent / "to-hakka" / "data" / "standard" / "惠陽標準_words.tsv"
    has_upstream = word_tables_dir.is_dir() and to_hakka_words.is_file()
    if strict_upstream and not has_upstream:
        errors.append(
            f"--strict-upstream requested, but sibling upstream repos missing "
            f"(word_tables={word_tables_dir}, to_hakka_standard={to_hakka_words})"
        )

    pyhakka_mod = None
    if check_pyhakka:
        try:
            import pyhakka  # type: ignore[import-not-found]
            pyhakka_mod = pyhakka
        except ImportError:
            pyhakka_mod = None

    for d in dialects:
        sid = d["id"]
        slug = d["slug"]
        schema_path = repo_root / f"{sid}.schema.yaml"
        dict_path = repo_root / f"{sid}.dict.yaml"
        common_path = repo_root / f"{sid}_common.dict.yaml"
        gram_path = repo_root / f"{sid}.gram"

        if not schema_path.exists():
            errors.append(f"Missing schema: {schema_path.name}")
            continue
        if not dict_path.exists():
            errors.append(f"Missing dict: {dict_path.name}")
            continue
        if not common_path.exists():
            errors.append(f"Missing common supplement dict: {common_path.name}")
            continue
        if not gram_path.exists():
            errors.append(f"Missing binary grammar: {gram_path.name}")
            continue
        if gram_path.read_bytes()[:17] != b"Rime::Grammar/1.0":
            errors.append(f"{sid}: invalid Rime::Grammar/1.0 header in {gram_path.name}")
        elif audit_grams:
            ga = audit_gram_binary(gram_path)
            if ga["entries"] <= 0:
                errors.append(f"{sid}: empty .gram binary {gram_path.name}")
            if ga["rear_alive"] <= 0:
                errors.append(f"{sid}: no reachable rear ($) entries in {gram_path.name}")
            print(
                f"  [GRAM] {sid:16s} | entries={ga['entries']:7,d} | "
                f"L3_alive={ga['l3_alive']:6,d}/{ga['l3_total']:6,d} ({ga['l3_alive_pct']:5.1f}%) | "
                f"rear_alive={ga['rear_alive']:5,d}/{ga['rear_total']:5,d} ({ga['rear_alive_pct']:5.1f}%)"
            )

        schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))

        # 1. Schema structural checks
        if schema.get("schema", {}).get("schema_id") != sid:
            errors.append(f"{sid}: schema_id mismatch")
        deps = schema.get("schema", {}).get("dependencies", [])
        if "luna_pinyin" not in deps:
            errors.append(f"{sid}: missing luna_pinyin dependency for reverse lookup")
        if schema.get("reverse_lookup", {}).get("dictionary") != "luna_pinyin":
            errors.append(f"{sid}: reverse_lookup must use luna_pinyin")
        filters: list[Any] = schema.get("engine", {}).get("filters", [])
        if "simplifier" in schema or any(f == "simplifier" for f in filters):
            errors.append(f"{sid}: bare `simplifier` found — repo must stay strictly Traditional (no t2s)")
        simplifier_filters = [
            f for f in filters if isinstance(f, str) and f.startswith("simplifier@")
        ]
        for sf in simplifier_filters:
            key = sf.split("@", 1)[1]
            if key not in ALLOWED_OPENCC_CONFIGS:
                errors.append(f"{sid}: disallowed OpenCC filter {sf!r} (allowed: {sorted(ALLOWED_OPENCC_CONFIGS)})")
        for key, expected_cfg in ALLOWED_OPENCC_CONFIGS.items():
            tok = f"simplifier@{key}"
            if tok not in filters:
                errors.append(f"{sid}: missing required filter {tok!r}")
            elif "uniquifier" in filters and filters.index(tok) > filters.index("uniquifier"):
                errors.append(f"{sid}: {tok!r} must run before `uniquifier`")
            block = schema.get(key)
            if not isinstance(block, dict):
                errors.append(f"{sid}: missing top-level OpenCC block `{key}:`")
            else:
                if block.get("option_name") != key:
                    errors.append(f"{sid}: `{key}.option_name` must equal {key!r}")
                if block.get("opencc_config") != expected_cfg:
                    errors.append(f"{sid}: `{key}.opencc_config` must equal {expected_cfg!r}")
        switches = schema.get("switches") or []
        has_variant_switch = any(
            isinstance(sw, dict)
            and sw.get("options") == ["noop", "variants_hk", "trad_tw"]
            and sw.get("reset") == 0
            for sw in switches
        )
        if not has_variant_switch:
            errors.append(
                f"{sid}: missing default-off switch `options: [noop, variants_hk, trad_tw]` with `reset: 0`"
            )

        alphabet = str(schema.get("speller", {}).get("alphabet", ""))
        if alphabet != "zyxwvutsrqponmlkjihgfedcba":
            errors.append(f"{sid}: speller.alphabet must be pure a-z (keep 1-9 for selection), got {alphabet!r}")

        algebra: list[str] = schema.get("speller", {}).get("algebra", [])
        if "xform/[0-8]$//" not in algebra:
            errors.append(f"{sid}: missing toneless rule `xform/[0-8]$//`")
        if schema.get("grammar", {}).get("language") != sid:
            errors.append(f"{sid}: schema grammar.language must equal {sid!r}")
        if schema.get("translator", {}).get("contextual_suggestions") is not True:
            errors.append(f"{sid}: translator.contextual_suggestions must be true")

        # 2. Dict structural checks (4-layer: core + _common + optional _frag)
        meta, core_entries = load_dict_entries(dict_path)
        has_frag = sid in FRAG_DIALECTS
        frag_path = repo_root / f"{sid}_frag.dict.yaml"
        expected_imports = [f"{sid}_common"] + ([f"{sid}_frag"] if has_frag else [])
        if meta.get("name") != sid:
            errors.append(f"{sid}: dict name mismatch: {meta.get('name')}")
        if meta.get("use_preset_vocabulary") is not False:
            errors.append(f"{sid}: use_preset_vocabulary must be false")
        if meta.get("sort") != "by_weight":
            errors.append(f"{sid}: dict sort must be by_weight")
        if (meta.get("import_tables") or []) != expected_imports:
            errors.append(
                f"{sid}: dict import_tables {meta.get('import_tables')} != expected {expected_imports}"
            )

        comm_meta, comm_entries = load_dict_entries(common_path)
        if comm_meta.get("name") != f"{sid}_common":
            errors.append(f"{sid}: common dict name mismatch: {comm_meta.get('name')}")
        if comm_meta.get("use_preset_vocabulary") is not False:
            errors.append(f"{sid}_common: use_preset_vocabulary must be false")

        frag_entries: list[tuple[str, str, int]] = []
        if has_frag:
            if not frag_path.exists():
                errors.append(f"{sid}: missing expected fragment dict: {frag_path.name}")
            else:
                frag_meta, frag_entries = load_dict_entries(frag_path)
                if frag_meta.get("name") != f"{sid}_frag":
                    errors.append(f"{sid}: frag dict name mismatch: {frag_meta.get('name')}")
                if frag_meta.get("use_preset_vocabulary") is not False:
                    errors.append(f"{sid}_frag: use_preset_vocabulary must be false")
        elif frag_path.exists():
            errors.append(f"{sid}: unexpected fragment dict on zero-corpus dialect: {frag_path.name}")

        # Always-on canary check: auto-mined fragments must never leak into core.
        core_word_set = {w for w, _c, _wt in core_entries if len(w) > 1}
        canary_leaks = [cw for cw in FRAG_CANARY_WORDS if cw in core_word_set]
        if canary_leaks:
            errors.append(f"{sid}: auto-mined canary word(s) leaked into core dict: {canary_leaks}")

        # Optional/strict Layer-1 fieldwork purity audit against sibling upstream repos.
        purity_label = "skip"
        if has_upstream:
            fw_words = load_upstream_fieldwork_words(repo_root, d)
            non_fw = sorted(w for w in core_word_set if w not in fw_words)
            if non_fw:
                errors.append(
                    f"{sid}: {len(non_fw)} non-fieldwork word(s) leaked into core dict: {non_fw[:10]}"
                )
                purity_label = f"FAIL({len(non_fw)})"
            else:
                purity_label = "pure"

        entries = core_entries + comm_entries + frag_entries

        seen_pairs: set[tuple[str, str]] = set()
        unique_syls: set[str] = set()
        by_code: dict[str, list[tuple[str, int]]] = defaultdict(list)
        by_toneless: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
        total_w = 0

        for word, code, w in entries:
            total_w += w
            if (word, code) in seen_pairs:
                errors.append(f"{sid}: duplicate entry ({word}, {code})")
            seen_pairs.add((word, code))
            if "'" in code:
                errors.append(f"{sid}: raw glottal `'` leaked into dict code: {word}\t{code}")
            if "□" in word or "…" in word:
                errors.append(f"{sid}: placeholder char leaked into dict word: {word}")
            bad_simp = [c for c in word if c in STRICT_SIMP_ONLY]
            if bad_simp:
                errors.append(f"{sid}: mainland simplified char(s) {bad_simp} in {word!r}")
            for syl in code.split():
                unique_syls.add(syl)
                if not re.fullmatch(r"[a-z]+[0-8]", syl):
                    errors.append(f"{sid}: malformed syllable {syl!r} in {word!r}")
            by_code[code].append((word, w))
            by_toneless[re.sub(r"[0-8]", "", code)].append((word, code, w))

        if not (99_900_000 <= total_w <= 100_100_000):
            errors.append(f"{sid}: total combined dict weight {total_w:,} drifted from librime W=1e8")

        # 3. PyHakka phonological validation
        if pyhakka_mod is not None:
            invalid_syls = []
            for syl in sorted(unique_syls):
                raw_syl = ("'iu" + syl[3:]) if syl.startswith("iiu") else syl
                vr = pyhakka_mod.validate_syllable(
                    raw_syl, scheme=pyhakka_mod.DEFAULT_SCHEME, dialect=slug
                )
                if not vr.valid:
                    invalid_syls.append((syl, vr.errors))
            if invalid_syls:
                errors.append(f"{sid}: pyhakka invalid syllables: {invalid_syls[:5]}")

        # 4. Algebra simulation & regression assertions
        derived = simulate_algebra(unique_syls, algebra)
        digit_leaks = [
            (s, k)
            for s, ks in derived.items()
            for k in ks
            if re.search(r"\d", k)
        ]
        if digit_leaks:
            errors.append(f"{sid}: unconverted tone digits in derived keys: {digit_leaks[:5]}")

        bad_nk = [
            (s, k)
            for s, ks in derived.items()
            for k in ks
            if re.search(r"nk$", k)
        ]
        if bad_nk:
            errors.append(f"{sid}: CRITICAL ng->nk corruption: {bad_nk[:5]}")

        if slug == "dabu-baihou":
            bad_w = [
                (s, k)
                for s in ("v1", "v3", "v5")
                if s in derived
                for k in derived[s]
                if k.startswith("w")
            ]
            if bad_w:
                errors.append(f"{sid}: syllabic v corrupted to w: {bad_w}")

        if d["features"].get("has_iiu"):
            for iiu_syl in ("iiu1", "iiu3", "iiu5"):
                if iiu_syl in derived:
                    ks = derived[iiu_syl]
                    if "iiu" not in ks:
                        errors.append(f"{sid}: canonical iiu lost for {iiu_syl}: {ks}")
                    if "iu" not in ks:
                        errors.append(f"{sid}: {iiu_syl} failed to derive iu: {ks}")
                    if "yiu" in ks:
                        errors.append(f"{sid}: order bug — {iiu_syl} leaked into yiu: {ks}")

        if slug == "huiyang" and "id7" in derived:
            if not {"id", "yid", "yit", "it"}.issubset(derived["id7"]):
                errors.append(f"{sid}: zero-initial before coda failed on id7: {derived['id7']}")

        # Zero-initial y- spelling contract: bare iu keeps the i (yiu), while
        # iu + coda drops it (yun/yung/yud/yug/yui).  ia/ie/io drop the i.
        for base, expected, forbidden in (
            ("iu", "yiu", "yu"),
            ("iun", "yun", "yiun"),
            ("iung", "yung", "yiung"),
            ("iud", "yud", "yiud"),
            ("iug", "yug", "yiug"),
            ("iui", "yui", "yiui"),
            ("ia", "ya", "yia"),
            ("iang", "yang", "yiang"),
            ("ien", "yen", "yien"),
            ("ie", "ye", "yie"),
            ("io", "yo", "yio"),
        ):
            for tone in ("1", "2", "3", "5", "6", "7", "8"):
                syl = f"{base}{tone}"
                if syl not in derived:
                    continue
                keys = derived[syl]
                if expected not in keys:
                    errors.append(f"{sid}: {syl} failed to derive {expected}: {keys}")
                if forbidden in keys:
                    errors.append(f"{sid}: {syl} must not derive {forbidden}: {keys}")

        if slug == "meixian":
            if "ziib7" in derived and not {"ziib", "zeb", "zep", "ziip"}.issubset(derived["ziib7"]):
                errors.append(f"{sid}: Meixian iib->eb->ep failed on ziib7: {derived['ziib7']}")
            if "zii1" in derived:
                if "zi" not in derived["zii1"]:
                    errors.append(f"{sid}: Meixian zii1 failed to derive zi: {derived['zii1']}")
                if "ji" in derived["zii1"]:
                    errors.append(f"{sid}: Meixian order bug — zii1 leaked into ji: {derived['zii1']}")
            if "zi1" in derived and "ji" not in derived["zi1"]:
                errors.append(f"{sid}: Meixian zi1 failed to derive ji: {derived['zi1']}")
            if "ng2" in derived and not {"ng", "n"}.issubset(derived["ng2"]):
                errors.append(f"{sid}: Meixian ng2 failed to derive ng/n: {derived['ng2']}")
            if "ngai2" in derived and "nai" in derived["ngai2"]:
                errors.append(f"{sid}: Meixian ng->n over-matched ngai2: {derived['ngai2']}")

        if slug in ("xingning", "dabu-baihou"):
            rhii_syls = [s for s in unique_syls if s.startswith("rhii")]
            for s in rhii_syls:
                if "ri" not in derived[s]:
                    errors.append(f"{sid}: {s} failed to derive ri: {derived[s]}")

        # 5. Native Hakka ranking sanity checks
        for tl_k in by_toneless:
            by_toneless[tl_k].sort(key=lambda x: -x[2])

        if by_toneless.get("ngai"):
            top_ngai = by_toneless["ngai"][0][0]
            if top_ngai != "𠊎":
                errors.append(f"{sid}: expected `𠊎` #1 for `ngai`, got {top_ngai!r}")

        if slug == "meixian":
            texts = {e[0] for e in entries}
            for wrong in ("倕", "攸"):
                if wrong in texts:
                    errors.append(f"{sid}: superseded OCR glyph {wrong!r} remains in dictionary")
            for q in ("ng", "ngi"):
                got = by_toneless.get(q, [("", 0, 0)])[0][0]
                if got != "㚢":
                    errors.append(f"{sid}: expected `㚢` #1 for {q!r}, got {got!r}")

        if slug == "xingning":
            if not any(e[0] == "𠊎" and e[1] == "ngai2" for e in entries):
                errors.append(f"{sid}: missing human-verified `𠊎 ngai2`")
            # 2026-12-05 用戶校對：`倕` 全部係 OCR 誤識（ŋai²→𠊎、nia¹→⿰亻惹、他→佢）；
            # nia¹ 領屬格合音正字 ⿰亻惹 未有 Unicode 碼位，字表按同音字表借字形收錄。
            if any(e[0] == "倕" for e in entries):
                errors.append(f"{sid}: superseded OCR glyph `倕` remains in dictionary")
            if not any(e[1] == "nia1" for e in entries):
                errors.append(f"{sid}: missing distinct possessive contraction reading `nia1`")

        if slug in ("changting", "wuhua"):
            # 2026-12-05 復核原書頁圖：第一人稱實為 `𠊎` (U+2028E)，原誤識為 `倕` 已全數修正。
            if any(e[0] == "倕" for e in entries):
                errors.append(f"{sid}: superseded OCR glyph `倕` remains in dictionary")

        if sid == "hakka_dabu":
            for q, exp in (("voi", "會"), ("der", "仔"), ("lie", "咧"), ("e", "个")):
                got = by_toneless.get(q, [("", "", 0)])[0][0]
                if got != exp:
                    errors.append(f"{sid}: expected {exp!r} #1 for {q!r}, got {got!r}")

        if sid == "hakka_huiyang":
            checks = [("he", "係"), ("m", "唔"), ("gi", "佢"), ("sid", "食"), ("ngin", "人")]
            for q, exp in checks:
                got = by_toneless[q][0][0]
                if got != exp:
                    errors.append(f"{sid}: expected {exp!r} #1 for {q!r}, got {got!r}")
            # Viterbi phrase check on 食飯 and 日頭
            for phrase, pcode in (("食飯", "sid8 fan5"), ("日頭", "ngid7 teu2"), ("唔係", "m1 he5")):
                pw = next((w for t, w in by_code.get(pcode, []) if t == phrase), 0)
                cws = [
                    next((w for t, w in by_code.get(sc, []) if t == ch), 0)
                    for ch, sc in zip(phrase, pcode.split())
                ]
                if not (pw and all(cws)):
                    errors.append(f"{sid}: missing phrase or char for Viterbi check {phrase}")
                else:
                    if math.log(pw / total_w) <= sum(math.log(c / total_w) for c in cws):
                        errors.append(f"{sid}: Viterbi split beat whole phrase for {phrase}")

        print(
            f"[OK] {sid:16s} | core={len(core_entries):6,d} common={len(comm_entries):6,d} "
            f"frag={len(frag_entries):6,d} | syls={len(unique_syls):4d} | "
            f"avg_keys={sum(len(v) for v in derived.values()) / max(1, len(derived)):.2f} | "
            f"L1={purity_label}"
        )

    # 6. Plum recipe validation (strictly matches rime/plum `scripts/recipe.sh` + Plum 2.0 `recipe.toml`)
    recipe_files = [repo_root / "recipe.yaml", *sorted((repo_root / "recipes").glob("*.recipe.yaml"))]
    for rf in recipe_files:
        if not rf.exists():
            errors.append(f"Missing recipe: {rf}")
            continue
        raw_txt = rf.read_text(encoding="utf-8")
        if not re.search(r"^install_files:", raw_txt, flags=re.M):
            errors.append(f"{rf.name}: `install_files:` must be a top-level (column 0) key for Plum")
        doc = yaml.safe_load(raw_txt)
        rx_val = str(doc.get("recipe", {}).get("Rx", ""))
        if rf.parent.name == "recipes":
            expected_rx = f"recipes/{rf.name.removesuffix('.recipe.yaml')}"
            if rx_val != expected_rx:
                errors.append(f"{rf.name}: Plum Rx mismatch: got {rx_val!r}, expected {expected_rx!r}")
        install_files = str(doc.get("install_files", "")).split()
        if not install_files:
            errors.append(f"{rf.name}: empty install_files")
        if rf.name == "recipe.yaml" and install_files != [
            "hakka_huiyang.schema.yaml",
            "hakka_huiyang.dict.yaml",
            "hakka_huiyang_common.dict.yaml",
            "hakka_huiyang_frag.dict.yaml",
            "hakka_huiyang.gram",
        ]:
            errors.append(
                f"recipe.yaml: default install must only include hakka_huiyang v{cfg.get('repo_version')} files, got {install_files!r}"
            )
        install_set = set(install_files)
        for f in install_files:
            fp = repo_root / f
            if not fp.exists():
                errors.append(f"{rf.name}: referenced file does not exist: {f}")
                continue
            if f.endswith(".dict.yaml"):
                dmeta, _ = load_dict_entries(fp)
                for imp in dmeta.get("import_tables") or []:
                    imp_file = f"{imp}.dict.yaml"
                    if imp_file not in install_set:
                        errors.append(
                            f"{rf.name}: {f} imports `{imp}` but {imp_file} is missing from install_files"
                        )

    # Validate all Plum 2.0 `.recipe.toml` manifests (root + recipes/*.recipe.toml)
    all_ids = [d["id"] for d in dialects]
    expected_toml_paths = [
        repo_root / "recipe.toml",
        repo_root / "recipes" / "all.recipe.toml",
        repo_root / "recipes" / "nl_fuzzy.recipe.toml",
        *[repo_root / "recipes" / f"{sid.removeprefix('hakka_')}.recipe.toml" for sid in all_ids],
    ]
    for rtp in expected_toml_paths:
        if not rtp.exists():
            errors.append(f"Missing Plum 2.0 recipe: {rtp.relative_to(repo_root)}")
            continue
        rtoml = tomllib.loads(rtp.read_text(encoding="utf-8"))
        unknown_keys = set(rtoml.keys()) - ALLOWED_RECIPE_TOML_KEYS
        if unknown_keys:
            errors.append(f"{rtp.name}: unknown top-level TOML key(s): {sorted(unknown_keys)}")
        rec_meta = rtoml.get("recipe", {})
        if not rec_meta.get("id"):
            errors.append(f"{rtp.name}: missing recipe.id")
        src_files = list(rtoml.get("install", {}).get("source") or [])
        asset_files = list(rtoml.get("install", {}).get("assets") or [])
        if not src_files:
            errors.append(f"{rtp.name}: install.source is empty")
        src_set = set(src_files)
        for f in src_files + asset_files:
            if not (repo_root / f).exists():
                errors.append(f"{rtp.name}: referenced file does not exist: {f}")
        for f in src_files:
            fp = repo_root / f
            if f.endswith(".dict.yaml") and fp.exists():
                dmeta, _ = load_dict_entries(fp)
                for imp in dmeta.get("import_tables") or []:
                    imp_file = f"{imp}.dict.yaml"
                    if imp_file not in src_set:
                        errors.append(
                            f"{rtp.name}: {f} imports `{imp}` but {imp_file} is missing from install.source"
                        )
        steps = list(rtoml.get("steps") or [])
        if rtp.name == "recipe.toml":
            if rec_meta.get("id") != "hakka":
                errors.append(f"recipe.toml: recipe.id must be 'hakka', got {rec_meta.get('id')!r}")
            if not any(s.get("add") == ["hakka_huiyang"] for s in steps if isinstance(s, dict)):
                errors.append("recipe.toml: missing [[steps]] add = ['hakka_huiyang']")
        elif rtp.name == "all.recipe.toml":
            if not any(s.get("add") == all_ids for s in steps if isinstance(s, dict)):
                errors.append("all.recipe.toml: missing [[steps]] add with all 10 schema IDs")
        elif rtp.name == "nl_fuzzy.recipe.toml":
            if "schema" not in (rtoml.get("params") or {}):
                errors.append("nl_fuzzy.recipe.toml: missing [params.schema]")
            if not any("patch" in s for s in steps if isinstance(s, dict)):
                errors.append("nl_fuzzy.recipe.toml: missing [[steps]] patch entry")
        else:
            expected_sid = f"hakka_{rtp.name.removesuffix('.recipe.toml')}"
            if not any(s.get("add") == [expected_sid] for s in steps if isinstance(s, dict)):
                errors.append(f"{rtp.name}: missing [[steps]] add = [{expected_sid!r}]")

    # 7. Optional unidirectional n- -> l- lazy-sound patch validation
    nl_patch_path = repo_root / "hakka_nl_fuzzy.yaml"
    nl_recipe_path = repo_root / "recipes" / "nl_fuzzy.recipe.yaml"
    if not nl_patch_path.exists():
        errors.append("Missing hakka_nl_fuzzy.yaml")
    if not nl_recipe_path.exists():
        errors.append("Missing recipes/nl_fuzzy.recipe.yaml")
    else:
        nl_recipe_raw = nl_recipe_path.read_text(encoding="utf-8")
        if not re.search(r"^patch_files:", nl_recipe_raw, flags=re.M):
            errors.append("nl_fuzzy.recipe.yaml: missing top-level `patch_files:`")
        if "$1" in nl_recipe_raw:
            errors.append("nl_fuzzy.recipe.yaml: raw `$1` in patch_files would be stripped by Plum bash heredoc")

    if nl_patch_path.exists():
        nl_doc = yaml.safe_load(nl_patch_path.read_text(encoding="utf-8"))
        nl_rules = list(nl_doc.get("patch", {}).get("speller/algebra/+", []))
        if not nl_rules:
            errors.append("hakka_nl_fuzzy.yaml: empty patch['speller/algebra/+']")
        else:
            hy_schema = yaml.safe_load((repo_root / "hakka_huiyang.schema.yaml").read_text(encoding="utf-8"))
            hy_algebra = list(hy_schema["speller"]["algebra"])
            test_syls = {"na1", "nam2", "nan2", "ni3", "nab8", "la1", "lam2", "loi2", "ngai2", "ngin2", "ng2"}
            base_sim = simulate_algebra(test_syls, hy_algebra)
            nl_sim = simulate_algebra(test_syls, hy_algebra + nl_rules)
            # Default OFF: n- must NOT merge into l-
            if "la" in base_sim["na1"] or "lam" in base_sim["nam2"] or "li" in base_sim["ni3"]:
                errors.append("hakka_huiyang: n->l must be OFF by default")
            # Patched ON: unidirectional n- -> l- (including -b->-p and l abbrev)
            for syl, want in (("na1", "la"), ("nam2", "lam"), ("nan2", "lan"), ("ni3", "li"), ("nab8", "lap"), ("ni3", "l")):
                if want not in nl_sim[syl]:
                    errors.append(f"hakka_nl_fuzzy: expected {syl} -> {want}, got {sorted(nl_sim[syl])}")
            # Strictly unidirectional: l- must NOT derive n-
            for syl, forbid in (("la1", "na"), ("lam2", "nam"), ("loi2", "noi")):
                if forbid in nl_sim[syl]:
                    errors.append(f"hakka_nl_fuzzy: unidirectional rule leaked {syl} -> {forbid}")
            # Zero ng- leakage
            for syl in ("ngai2", "ngin2", "ng2"):
                if any(k.startswith("l") for k in nl_sim[syl]):
                    errors.append(f"hakka_nl_fuzzy: ng- leaked into l- for {syl}: {sorted(nl_sim[syl])}")
            # Also verify uncommenting at top of algebra gives identical full-syllable keys
            top_sim = simulate_algebra(test_syls, ["derive/^n([aeiou])/l$1/"] + hy_algebra)
            if top_sim != nl_sim:
                errors.append(f"hakka_nl_fuzzy: top vs append mismatch: top={top_sim} append={nl_sim}")

    # 8. Layer-2 upstream tables validation (variant_borrow.tsv, wenbai_literary.tsv, colloquial_readings.tsv)
    valid_sids = {d["id"] for d in dialects}
    dialect_by_id = {d["id"]: d for d in dialects}
    core_tless_by_sid: dict[str, dict[str, set[str]]] = {}
    present_pairs_by_sid: dict[str, set[tuple[str, str]]] = {}
    for sid in valid_sids:
        dp = repo_root / f"{sid}.dict.yaml"
        mp = repo_root / f"{sid}_common.dict.yaml"
        if not dp.exists():
            continue
        _meta, c_entries = load_dict_entries(dp)
        tmap: dict[str, set[str]] = defaultdict(set)
        pairs_set: set[tuple[str, str]] = set()
        for w, code, _wt in c_entries:
            pairs_set.add((w, code))
            if len(w) == 1:
                tmap[w].add(re.sub(r"[0-8]$", "", code))
        if mp.exists():
            _mmeta, m_entries = load_dict_entries(mp)
            for w, code, _wt in m_entries:
                pairs_set.add((w, code))
        core_tless_by_sid[sid] = tmap
        present_pairs_by_sid[sid] = pairs_set

    vb_path = repo_root / "upstream" / "variant_borrow.tsv"
    if not vb_path.exists():
        errors.append("Missing upstream/variant_borrow.tsv")
    else:
        try:
            pairs = load_variant_borrow(vb_path)
            seen_vb: set[tuple[str, str]] = set()
            if not pairs:
                errors.append("upstream/variant_borrow.tsv is empty")
            for var_ch, src_ch, _kind, _note in pairs:
                if var_ch == src_ch:
                    errors.append(f"upstream/variant_borrow.tsv: self-mapping {var_ch!r}")
                if var_ch in STRICT_SIMP_ONLY or src_ch in STRICT_SIMP_ONLY:
                    errors.append(
                        f"upstream/variant_borrow.tsv: simplified-only char in pair {var_ch}<-{src_ch}"
                    )
                if (var_ch, src_ch) in seen_vb:
                    errors.append(f"upstream/variant_borrow.tsv: duplicate pair {var_ch}<-{src_ch}")
                seen_vb.add((var_ch, src_ch))
        except ValueError as exc:
            errors.append(f"upstream/variant_borrow.tsv parse error: {exc}")

    wb_path = repo_root / "upstream" / "wenbai_literary.tsv"
    if not wb_path.exists():
        errors.append("Missing upstream/wenbai_literary.tsv")
    else:
        try:
            rules = load_wenbai_rules(wb_path)
            if not rules:
                errors.append("upstream/wenbai_literary.tsv is empty")
            for r in rules:
                if r.dialect_id not in valid_sids:
                    errors.append(f"upstream/wenbai_literary.tsv: unknown dialect {r.dialect_id!r}")
                    continue
                tmap = core_tless_by_sid.get(r.dialect_id)
                if not tmap:
                    continue
                tset = tmap.get(r.char, set())
                has_bai = any(tl in r.bai_prefixes for tl in tset)
                has_wen = any(tl in r.wen_prefixes for tl in tset)
                if len(tset) < 2 or not has_bai or not has_wen:
                    errors.append(
                        f"upstream/wenbai_literary.tsv: rule {r.dialect_id}:{r.char} "
                        f"({r.bai_prefixes}->{r.wen_prefixes}) violates dialect-closed guard "
                        f"(core={sorted(tset)})"
                    )
        except ValueError as exc:
            errors.append(f"upstream/wenbai_literary.tsv parse error: {exc}")

    col_path = repo_root / "upstream" / "colloquial_readings.tsv"
    if not col_path.exists():
        errors.append("Missing upstream/colloquial_readings.tsv")
    else:
        banned_ocr = {
            "hakka_meixian": {"倕", "攸"},
            "hakka_xingning": {"倕"},
            "hakka_changting": {"倕"},
            "hakka_wuhua": {"倕"},
        }
        try:
            col_items = load_colloquial_readings(col_path)
            if not col_items:
                errors.append("upstream/colloquial_readings.tsv is empty")
            for r in col_items:
                if r.dialect_id not in valid_sids:
                    errors.append(
                        f"upstream/colloquial_readings.tsv: unknown dialect {r.dialect_id!r}"
                    )
                    continue
                if r.char in STRICT_SIMP_ONLY:
                    errors.append(
                        f"upstream/colloquial_readings.tsv: simplified-only char {r.char!r} in {r.dialect_id}"
                    )
                if r.char in banned_ocr.get(r.dialect_id, set()):
                    errors.append(
                        f"upstream/colloquial_readings.tsv: banned OCR glyph {r.char!r} in {r.dialect_id}"
                    )
                d_info = dialect_by_id[r.dialect_id]
                allowed_t = {str(t) for t in d_info["tones"]} | {"0"}
                if r.code[-1] not in allowed_t:
                    errors.append(
                        f"upstream/colloquial_readings.tsv: tone {r.code[-1]!r} disallowed for "
                        f"{r.dialect_id}:{r.char} {r.code} (allowed={sorted(allowed_t)})"
                    )
                if pyhakka_mod is not None:
                    vr = pyhakka_mod.validate_syllable(
                        r.code, scheme=pyhakka_mod.DEFAULT_SCHEME, dialect=d_info["slug"]
                    )
                    if not vr.valid:
                        errors.append(
                            f"upstream/colloquial_readings.tsv: pyhakka invalid "
                            f"{r.dialect_id}:{r.char} {r.code}: {vr.errors}"
                        )
                present = present_pairs_by_sid.get(r.dialect_id)
                if present is not None and (r.char, r.code) not in present:
                    errors.append(
                        f"upstream/colloquial_readings.tsv: missing from compiled dict "
                        f"{r.dialect_id}:{r.char} {r.code}"
                    )
        except ValueError as exc:
            errors.append(f"upstream/colloquial_readings.tsv parse error: {exc}")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--no-pyhakka", action="store_true", help="Skip pyhakka syllable check")
    ap.add_argument(
        "--strict-upstream",
        action="store_true",
        help="Fail if sibling Layer-1 upstream repos are absent when auditing core fieldwork purity",
    )
    ap.add_argument(
        "--audit-grams",
        action="store_true",
        help="Run full Darts-clone trie roundtrip and reachability audit on all 10 .gram files",
    )
    args = ap.parse_args()

    errs = validate_repo(
        args.repo_root,
        check_pyhakka=not args.no_pyhakka,
        strict_upstream=args.strict_upstream,
        audit_grams=args.audit_grams,
    )
    if errs:
        print(f"\nVALIDATION FAILED ({len(errs)} error(s)):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("\nALL VALIDATIONS PASSED (0 errors).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
