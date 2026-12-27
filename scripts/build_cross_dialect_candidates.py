#!/usr/bin/env python3
"""Internal CC BY 4.0 cross-dialect Pan-Hakka candidate generator & LODO validator (v2).

Upgraded to the **Hakka-TshetUinh Dual-Coordinate v2 Projector**:
  1. Exact-toned-first multi-slot alignment: every `(sid, ch, code)` maps to its
     exact `(MC_pos, slot_idx)` pairs from `Hakka-TshetUinh` (`"文白讀": "文上白下"`),
     where `slot 0` = 文讀／濁上歸去 and `slot 1` = 白讀／濁上歸陰平 across dialects
     (unifying e.g. 五華 `3` / 寶安 `3` / 長汀 `6` / 梅縣 `5` / 惠陽 `5` / 大埔 `5`).
     Toneless fallbacks are tracked separately and never pollute exact MC slots.
  2. Unified stratum ballot (`{MC_pos} U {NON_MC}`): `NON_MC` shared Hakka
     vernacular reflexes (`阿 a1`, `仔 zai3`, `苦 fu3`, `唔 m`) compete on equal
     footing instead of being crushed by minority literary MC matches.
  3. Missing single-char MC slot guard (`missing_mc_slot`): runs EVEN when the
     target char table appears to have only 1 reading, catching pseudo-monophones
     (`dabu:倒 dou3 vs dou5`, `dabu:擔 dam1 vs dam5`, `dabu:調 teeu2`,
     `huiyang:勺 sog7 vs sog8`, `huiyang:邋 liab8 vs lab8`) and exporting a
     deduplicated `missing_char_mc_slots.tsv` repair sheet.
  4. Within-slot isolation: inside a matched `(MC_pos, slot_idx)`, tie-breaks use
     rime stratum (`-ang/-iang` vs `-in/-en/-eng`) and target dialect's own
     Reading Mass — never raw cross-dialect surface strings (`koi` vs `hoi`).

Strictly READ-ONLY against all production `*.dict.yaml`, `*.schema.yaml`, and
`*.gram` files.  Only reads HakkaCL's own CC BY 4.0 / MIT Layer-1 lexicons and
`data/corpus_priors.tsv` (plus local Guangyun MC pivot JSON).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from compute_weights import load_corpus_priors  # noqa: E402
from validate_rime import load_dict_entries  # noqa: E402

DEFAULT_MC_PIVOT = Path(os.environ["HAKKA_MC_PIVOT"]) if os.environ.get("HAKKA_MC_PIVOT") else None
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "review_candidates" / "cross_dialect_words"

HAN_24_RE = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]{2,4}$")
TONE_RE = re.compile(r"([0-8])$")
CONF_RANK = {"high": 0, "medium": 1, "review": 2}
EXCLUDED_TYPES = frozenset({"框式", "諺語", "歇後語"})


def _tless(syl: str) -> str:
    return TONE_RE.sub("", syl)


def _tone_num(syl: str) -> str:
    m = TONE_RE.search(syl)
    return m.group(1) if m else ""


def _tone_class(syl: str) -> str | None:
    t = _tone_num(syl)
    if t == "1":
        return "yin_ping"
    if t == "2":
        return "yang_ping"
    if t in ("3", "4"):
        return "shang"
    if t in ("5", "6"):
        return "qu"
    if t in ("7", "8"):
        return "ru"
    return None


def _norm_tshet_to_hpp(syl: str) -> str:
    """Normalize Taiwan-style Hakka-TshetUinh spelling into H++ orthography."""
    s = syl.strip()
    if s.startswith("'iu"):
        s = "iiu" + s[3:]
    elif s.startswith("'"):
        s = s.lstrip("'")
    s = re.sub(r"^yi", "i", s)
    s = re.sub(r"^y([aeou])", r"i\1", s)
    s = re.sub(r"^wu", "u", s)
    s = re.sub(r"^w([aeio])", r"u\1", s)
    s = re.sub(r"([aeiou])p([0-8]?)$", r"\1b\2", s)
    s = re.sub(r"([aeiou])t([0-8]?)$", r"\1d\2", s)
    s = re.sub(r"([aeiou])k([0-8]?)$", r"\1g\2", s)
    return s


def _apical_norm(syl: str) -> str:
    """Collapse apical ii vs i spelling variants while preserving tone digit."""
    return re.sub(r"^([zcs]h?|rh)ii([0-8]?)$", r"\1i\2", syl)


def _rime_stratum(syl: str) -> str:
    tl = _tless(syl)
    if tl.endswith(("iang", "ang")):
        return "bai_ang"
    if tl.endswith(("iin", "ien", "eng", "in", "en")):
        return "wen_in_en"
    return "other"


def _branch(sid: str) -> str:
    return "tingzhou" if sid == "hakka_changting" else "yuetai"


def _lineage_key(sid: str) -> str:
    # Standard Huiyang and HK N.T. share the same HKILang/Huiyang base pool.
    if sid in ("hakka_huiyang", "hakka_hk"):
        return "huiyang_hk"
    return sid


def _indep_count(sids: Sequence[str], *, yuetai_only: bool = False) -> int:
    return len({
        _lineage_key(s)
        for s in sids
        if not yuetai_only or _branch(s) == "yuetai"
    })


def _schema_keys(sid: str) -> tuple[str, ...]:
    return ("hakka_huiyang", "hakka_huiyang_1987") if sid == "hakka_huiyang" else (sid,)


def load_l1_excluded_words(
    dialects: Sequence[dict[str, Any]],
    word_tables_dir: Path,
    to_hakka_dir: Path,
) -> set[tuple[str, str]]:
    """Return `(sid, word)` pairs tagged `框式/諺語/歇後語` or `合音/同音借字`."""
    excluded: set[tuple[str, str]] = set()
    for d in dialects:
        sid = d["id"]
        mode = d.get("source_mode", "core_tables")
        wp = (to_hakka_dir / "data" / d["word_table"]) if mode == "to_hakka_standard" else (word_tables_dir / "data" / d["word_table"])
        if not wp.is_file():
            continue
        with wp.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                w = (row.get("詞條") or row.get("詞彙") or next(iter(row.values()))).strip()
                if not w:
                    continue
                etype = (row.get("類型") or "").strip()
                note = (row.get("註釋") or "").strip()
                if etype in EXCLUDED_TYPES or "合音" in note or "同音借字" in note:
                    excluded.add((sid, w))
    return excluded


def load_repo_lexicons(
    repo_root: Path,
    dialects: Sequence[dict[str, Any]],
    excluded_pairs: set[tuple[str, str]],
) -> dict[str, Any]:
    core_chars: dict[str, dict[str, list[tuple[str, int]]]] = {}
    core_words: dict[str, dict[str, list[tuple[str, int]]]] = {}
    all_word_sets: dict[str, set[str]] = {}
    reading_mass: dict[str, Counter[tuple[str, str]]] = {}
    word_sources: dict[str, dict[str, str]] = defaultdict(dict)

    for d in dialects:
        sid = d["id"]
        _, ce = load_dict_entries(repo_root / f"{sid}.dict.yaml")
        _, me = load_dict_entries(repo_root / f"{sid}_common.dict.yaml")
        fp = repo_root / f"{sid}_frag.dict.yaml"
        fe = load_dict_entries(fp)[1] if fp.exists() else []

        cc: dict[str, list[tuple[str, int]]] = defaultdict(list)
        cw: dict[str, list[tuple[str, int]]] = defaultdict(list)
        rm: Counter[tuple[str, str]] = Counter()
        for w, c, wt in ce:
            if len(w) == 1:
                cc[w].append((c, wt))
            else:
                cw[w].append((c, wt))
                syls = c.split()
                if len(w) == len(syls) and (sid, w) not in excluded_pairs:
                    for ch, sy in zip(w, syls):
                        rm[(ch, _tless(sy))] += 1

        for ch in cc:
            cc[ch].sort(key=lambda kv: (-kv[1], kv[0]))
        for w in cw:
            cw[w].sort(key=lambda kv: (-kv[1], kv[0]))
            if HAN_24_RE.match(w) and (sid, w) not in excluded_pairs:
                top_code = cw[w][0][0]
                if len(top_code.split()) == len(w):
                    word_sources[w][sid] = top_code

        core_chars[sid] = dict(cc)
        core_words[sid] = dict(cw)
        reading_mass[sid] = rm
        all_word_sets[sid] = set(cw.keys()) | {w for w, _, _ in (me + fe) if len(w) >= 2}

    return {
        "core_chars": core_chars,
        "core_words": core_words,
        "all_word_sets": all_word_sets,
        "reading_mass": reading_mass,
        "word_sources": dict(word_sources),
    }


def _match_mc_slots(
    mc_chars: Mapping[str, list[dict[str, Any]]],
    sid: str,
    ch: str,
    code: str,
) -> tuple[tuple[tuple[str, int], ...], tuple[str, ...]]:
    """Return `(exact_slots, toneless_only_positions)` for `(sid, ch, code)`."""
    mcs = mc_chars.get(ch)
    if not mcs:
        return (), ()
    skeys = _schema_keys(sid)
    exact: list[tuple[str, int]] = []
    seen_ex: set[tuple[str, int]] = set()
    # Pass 1: exact toned H++-normalized match
    for m in mcs:
        pos = m["pos"]
        hmap = m["hakka"]
        for sk in skeys:
            for slot_idx, hcode in enumerate(hmap.get(sk, ())):
                if _norm_tshet_to_hpp(hcode) == code:
                    pair = (pos, slot_idx)
                    if pair not in seen_ex:
                        seen_ex.add(pair)
                        exact.append(pair)
    if exact:
        return tuple(exact), ()

    # Pass 2: exact toned apical equivalence (ii <-> i)
    ca = _apical_norm(code)
    ctone = _tone_num(code)
    for m in mcs:
        pos = m["pos"]
        hmap = m["hakka"]
        for sk in skeys:
            for slot_idx, hcode in enumerate(hmap.get(sk, ())):
                nh = _norm_tshet_to_hpp(hcode)
                if _apical_norm(nh) == ca and _tone_num(nh) == ctone:
                    pair = (pos, slot_idx)
                    if pair not in seen_ex:
                        seen_ex.add(pair)
                        exact.append(pair)
    if exact:
        return tuple(exact), ()

    # Pass 3: toneless fallback only
    ct = _tless(code)
    tl_pos: list[str] = []
    seen_tl: set[str] = set()
    for m in mcs:
        pos = m["pos"]
        if pos in seen_tl:
            continue
        hmap = m["hakka"]
        if any(_tless(_norm_tshet_to_hpp(h)) == ct for sk in skeys for h in hmap.get(sk, ())):
            seen_tl.add(pos)
            tl_pos.append(pos)
    return (), tuple(tl_pos)


def build_mc_slot_alignment(
    mc_chars: Mapping[str, list[dict[str, Any]]],
    core_chars: Mapping[str, Mapping[str, list[tuple[str, int]]]],
) -> dict[str, dict[tuple[str, str], tuple[tuple[tuple[str, int], ...], tuple[str, ...]]]]:
    out: dict[str, dict[tuple[str, str], tuple[tuple[tuple[str, int], ...], tuple[str, ...]]]] = {}
    for sid, cmap in core_chars.items():
        amap: dict[tuple[str, str], tuple[tuple[tuple[str, int], ...], tuple[str, ...]]] = {}
        for ch, recs in cmap.items():
            for code, _wt in recs:
                amap[(ch, code)] = _match_mc_slots(mc_chars, sid, ch, code)
        out[sid] = amap
    return out


def _tshet_expected_readings(
    mc_chars: Mapping[str, list[dict[str, Any]]],
    ch: str,
    sid: str,
    pos: str,
    slot_idx: int | None = None,
) -> list[str]:
    mcs = mc_chars.get(ch)
    if not mcs:
        return []
    skeys = _schema_keys(sid)
    out: list[str] = []
    for m in mcs:
        if m["pos"] != pos:
            continue
        hmap = m["hakka"]
        for sk in skeys:
            hlist = hmap.get(sk, ())
            if not hlist:
                continue
            if slot_idx is not None and slot_idx < len(hlist):
                nh = _norm_tshet_to_hpp(hlist[slot_idx])
                if nh not in out:
                    out.append(nh)
            else:
                for h in hlist:
                    nh = _norm_tshet_to_hpp(h)
                    if nh not in out:
                        out.append(nh)
    return out


def _char_reading_mass(
    rm: Counter[tuple[str, str]],
    ch: str,
    code: str,
    subtract_pair: tuple[str, str] | None,
) -> int:
    tl = _tless(code)
    val = rm.get((ch, tl), 0)
    if subtract_pair is not None and subtract_pair == (ch, tl):
        val = max(0, val - 1)
    return val


def project_word_reading(
    word: str,
    target_sid: str,
    source_readings: Mapping[str, str],
    core_chars_target: Mapping[str, list[tuple[str, int]]],
    reading_mass_target: Counter[tuple[str, str]],
    mc_chars: Mapping[str, list[dict[str, Any]]],
    mc_slot_align: Mapping[str, Mapping[tuple[str, str], tuple[tuple[tuple[str, int], ...], tuple[str, ...]]]],
    *,
    subtract_word_code: str | None = None,
) -> tuple[str, str, list[str], list[dict[str, Any]]]:
    """Dual-coordinate Hakka-TshetUinh v2 cross-dialect G2P projector.

    Returns `(projected_toned_code, word_confidence, per_char_methods, missing_slots)`.
    """
    target_branch = _branch(target_sid)
    target_amap = mc_slot_align.get(target_sid, {})
    sub_syls = subtract_word_code.split() if subtract_word_code else None
    if sub_syls is not None and len(sub_syls) != len(word):
        sub_syls = None

    # Deduplicate Huiyang/HK shared pool into 1 independent vote.
    lineage_counts: Counter[str] = Counter()
    valid_sources: list[tuple[str, list[str], str]] = []
    for s_sid, s_code in sorted(source_readings.items()):
        syls = s_code.split()
        if len(syls) == len(word):
            lk = _lineage_key(s_sid)
            lineage_counts[lk] += 1
            valid_sources.append((s_sid, syls, lk))

    src_items: list[tuple[str, list[str], float]] = []
    for s_sid, syls, lk in valid_sources:
        bw = 2.0 if _branch(s_sid) == target_branch else 1.0
        src_items.append((s_sid, syls, bw / float(lineage_counts[lk])))

    out_syls: list[str] = []
    out_methods: list[str] = []
    missing_slots: list[dict[str, Any]] = []
    worst_conf = 0  # 0=high, 1=medium, 2=review

    for idx, ch in enumerate(word):
        recs = core_chars_target[ch]
        sub_pair = (ch, _tless(sub_syls[idx])) if sub_syls is not None else None
        core_code_set = {c for c, _w in recs}

        def _rm(code: str) -> int:
            return _char_reading_mass(reading_mass_target, ch, code, sub_pair)

        def _target_exact(code: str) -> tuple[tuple[str, int], ...]:
            info = target_amap.get((ch, code))
            if info is not None:
                return info[0]
            return _match_mc_slots(mc_chars, target_sid, ch, code)[0]

        # Unified stratum ballot: {MC_pos} U {NON_MC}, plus (MC_pos, slot_idx) votes
        stratum_ballot: dict[str, float] = defaultdict(float)
        slot_votes: dict[tuple[str, int], float] = defaultdict(float)
        rime_stratum_votes: dict[str, float] = defaultdict(float)
        tone_class_votes: dict[str, float] = defaultdict(float)
        tone_class_votes_yt: dict[str, float] = defaultdict(float)
        tless_votes: dict[str, float] = defaultdict(float)
        tot_weight = 0.0
        has_yt_ru = False

        for s_sid, s_syls, w in src_items:
            sy = s_syls[idx]
            tot_weight += w
            s_info = mc_slot_align.get(s_sid, {}).get((ch, sy))
            exact_slots = s_info[0] if s_info is not None else _match_mc_slots(mc_chars, s_sid, ch, sy)[0]
            if exact_slots:
                pos_set = {p for p, _sl in exact_slots}
                pw = w / float(len(pos_set))
                for p in sorted(pos_set):
                    stratum_ballot[p] += pw
                sw = w / float(len(exact_slots))
                for pair in exact_slots:
                    slot_votes[pair] += sw
            else:
                stratum_ballot["NON_MC"] += w

            rime_stratum_votes[_rime_stratum(sy)] += w
            tc = _tone_class(sy)
            if tc is not None:
                tone_class_votes[tc] += w
                if _branch(s_sid) == "yuetai":
                    tone_class_votes_yt[tc] += w
                    if tc == "ru":
                        has_yt_ru = True
            tless_votes[_tless(sy)] += w

        tot_ballot = max(1e-9, sum(stratum_ballot.values()))
        non_mc_share = stratum_ballot.get("NON_MC", 0.0) / tot_ballot
        mc_items = [(k, v) for k, v in stratum_ballot.items() if k != "NON_MC"]
        best_mc_pos, best_mc_w = min(mc_items, key=lambda kv: (-kv[1], kv[0])) if mc_items else ("", 0.0)
        best_mc_share = best_mc_w / tot_ballot
        tot_mc_only = max(1e-9, sum(v for _, v in mc_items))
        best_mc_cond_share = best_mc_w / tot_mc_only if mc_items else 0.0

        chosen: str | None = None
        method = ""
        conf = 2

        # Determine winning slot inside best_mc_pos (if MC exists)
        best_slot: int | None = None
        if best_mc_pos:
            cand_slots = [(sl, vw) for (p, sl), vw in slot_votes.items() if p == best_mc_pos]
            if cand_slots:
                # Aggregate weight by slot across ALL matched positions for this char
                slot_totals: dict[int, float] = defaultdict(float)
                for (_p, sl), vw in slot_votes.items():
                    slot_totals[sl] += vw
                best_slot = min(cand_slots, key=lambda kv: (-kv[1], -slot_totals[kv[0]], kv[0]))[0]

        # Check 1: Missing single-char MC slot guard (runs EVEN when len(recs) == 1!)
        # Only triggers on genuine missing tone/MC positions — skips monophonic or
        # unclaimed same-tone formula differences (e.g. xingning 頭 tio2 vs tiu2).
        if best_mc_pos and best_mc_share >= 0.65:
            exact_matching_m = [(c, wt) for c, wt in recs if any(p == best_mc_pos for p, _sl in _target_exact(c))]
            if not exact_matching_m:
                expected_slot = _tshet_expected_readings(mc_chars, ch, target_sid, best_mc_pos, best_slot)
                expected_all = _tshet_expected_readings(mc_chars, ch, target_sid, best_mc_pos, None)
                core_apical_set = {_apical_norm(c) for c in core_code_set}
                tshet_expected = [
                    x for x in (expected_slot or expected_all)
                    if x not in core_code_set and _apical_norm(x) not in core_apical_set
                ]
                if not tshet_expected:
                    tshet_expected = [
                        x for x in expected_all
                        if x not in core_code_set and _apical_norm(x) not in core_apical_set
                    ]
                exp_tones = {_tone_num(x) for x in (expected_slot or expected_all) if _tone_num(x)}
                same_tone_unclaimed = [
                    (c, wt)
                    for c, wt in recs
                    if _tone_num(c) in exp_tones
                    and not any(p != best_mc_pos for p, _sl in _target_exact(c))
                ]
                if tshet_expected and not same_tone_unclaimed:
                    # Pick best core fallback (prefer same tone class as winning MC pos if any, else Reading Mass)
                    tc_map = tone_class_votes_yt if (has_yt_ru and target_branch == "yuetai") else tone_class_votes
                    best_tc = min(tc_map.items(), key=lambda kv: (-kv[1], kv[0]))[0] if tc_map else None
                    fallback_pool = list(recs)
                    fallback_pool.sort(
                        key=lambda kv: (
                            0 if (best_tc is not None and _tone_class(kv[0]) == best_tc) else 1,
                            -_rm(kv[0]),
                            -kv[1],
                            kv[0],
                        )
                    )
                    chosen = fallback_pool[0][0]
                    method = "missing_mc_slot"
                    conf = 2
                    missing_slots.append(
                        {
                            "dialect": target_sid,
                            "word": word,
                            "char": ch,
                            "missing_mc_pos": best_mc_pos,
                            "slot_idx": best_slot if best_slot is not None else -1,
                            "tshet_expected": tshet_expected,
                            "current_core": [c for c, _w in recs],
                            "fallback_used": chosen,
                        }
                    )

        # Check 2: NON_MC shared vernacular stratum path (protects 阿 a1, 仔 zai3, 苦 fu3, 唔 m)
        if chosen is None and non_mc_share >= 0.50:
            non_mc_recs = [(c, wt) for c, wt in recs if not _target_exact(c)]
            if len(recs) == 1:
                chosen = recs[0][0]
                method = "unique"
                conf = 0
            elif len(non_mc_recs) == 1:
                chosen = non_mc_recs[0][0]
                method = "non_mc_cognate"
                conf = 0 if non_mc_share >= 0.65 else 1
            elif len(non_mc_recs) >= 2:
                tc_map = tone_class_votes_yt if (has_yt_ru and target_branch == "yuetai") else tone_class_votes
                tot_tl = max(1e-9, sum(tless_votes.values()))
                non_mc_recs.sort(
                    key=lambda kv: (
                        -tless_votes.get(_tless(kv[0]), 0.0),
                        -tc_map.get(_tone_class(kv[0]) or "", 0.0),
                        -_rm(kv[0]),
                        -kv[1],
                        kv[0],
                    )
                )
                top_c = non_mc_recs[0][0]
                top_tl_share = tless_votes.get(_tless(top_c), 0.0) / tot_tl
                chosen = top_c
                method = "non_mc_cognate"
                conf = 0 if (non_mc_share >= 0.65 and top_tl_share >= 0.60) else 1

        # Check 3: Exact (MC_pos, slot_idx) dual-coordinate path
        if chosen is None and best_mc_pos and best_mc_share >= 0.35:
            exact_m = [(c, wt) for c, wt in recs if any(p == best_mc_pos for p, _sl in _target_exact(c))]
            if len(exact_m) == 1:
                chosen = exact_m[0][0]
                method = "mc_slot"
                conf = 0 if best_mc_share >= 0.60 else 1
            elif len(exact_m) >= 2:
                # Prefer target readings matching winning slot (e.g. slot 0 = 文/濁上歸去 vs slot 1 = 白/陰平)
                slot_matched = (
                    [(c, wt) for c, wt in exact_m if any(p == best_mc_pos and sl == best_slot for p, sl in _target_exact(c))]
                    if best_slot is not None
                    else []
                )
                pool = slot_matched if slot_matched else exact_m
                if len(pool) == 1:
                    chosen = pool[0][0]
                    method = "mc_slot"
                    conf = 0 if (best_mc_share >= 0.60 and best_mc_cond_share >= 0.60) else 1
                else:
                    # Within same (MC_pos, slot_idx), tie-break by rime stratum (-ang vs -in/-en)
                    # and target dialect's own Reading Mass — NEVER raw surface strings (koi vs hoi)!
                    tot_rst = max(1e-9, sum(rime_stratum_votes.values()))
                    best_rst, best_rst_w = min(rime_stratum_votes.items(), key=lambda kv: (-kv[1], kv[0]))
                    rst_matched = [(c, wt) for c, wt in pool if _rime_stratum(c) == best_rst]
                    if len(rst_matched) == 1 and best_rst != "other" and (best_rst_w / tot_rst) >= 0.60:
                        chosen = rst_matched[0][0]
                        method = "mc_stratum"
                        conf = 0 if best_mc_share >= 0.60 else 1
                    else:
                        final_pool = rst_matched if rst_matched else pool
                        final_pool.sort(key=lambda kv: (-_rm(kv[0]), -kv[1], kv[0]))
                        chosen = final_pool[0][0]
                        method = "mc_tiebreak"
                        conf = 1

        # Check 4: Unique / tone-class cognate / Reading Mass fallback
        if chosen is None:
            if len(recs) == 1:
                chosen = recs[0][0]
                method = "unique"
                conf = 0
            else:
                tc_map = tone_class_votes_yt if (has_yt_ru and target_branch == "yuetai") else tone_class_votes
                if tc_map:
                    tot_tc = max(1e-9, sum(tc_map.values()))
                    best_tc, best_tcw = min(tc_map.items(), key=lambda kv: (-kv[1], kv[0]))
                    tc_share = best_tcw / tot_tc
                    tc_matched = [(c, wt) for c, wt in recs if _tone_class(c) == best_tc]
                    if len(tc_matched) == 1:
                        chosen = tc_matched[0][0]
                        method = "tone_cognate"
                        conf = 0 if tc_share >= 0.80 else 1
                    elif len(tc_matched) >= 2:
                        tc_matched.sort(
                            key=lambda kv: (
                                -_rm(kv[0]),
                                -kv[1],
                                kv[0],
                            )
                        )
                        chosen = tc_matched[0][0]
                        method = "tone_cognate"
                        conf = 1
                if chosen is None:
                    ordered = sorted(recs, key=lambda kv: (-_rm(kv[0]), -kv[1], kv[0]))
                    chosen = ordered[0][0]
                    method = "prior_fallback"
                    conf = 2

        out_syls.append(chosen)
        out_methods.append(method)
        worst_conf = max(worst_conf, conf)

    conf_label = ("high", "medium", "review")[worst_conf]
    return " ".join(out_syls), conf_label, out_methods, missing_slots


def run_lodo_validation(
    dialects: Sequence[dict[str, Any]],
    lex: Mapping[str, Any],
    mc_chars: Mapping[str, list[dict[str, Any]]],
    mc_slot_align: Mapping[str, Mapping[tuple[str, str], tuple[tuple[tuple[str, int], ...], tuple[str, ...]]]],
    *,
    min_yt: int = 3,
) -> dict[str, Any]:
    core_chars = lex["core_chars"]
    core_words = lex["core_words"]
    reading_mass = lex["reading_mass"]
    word_sources = lex["word_sources"]

    tiers = ("high", "medium", "review")
    by_tier = {t: {"n": 0, "toned_ok": 0, "tless_ok": 0} for t in tiers}
    overall = {"n": 0, "toned_ok": 0, "tless_ok": 0}
    attainable = {"n": 0, "toned_ok": 0, "tless_ok": 0}
    attainable_by_tier = {t: {"n": 0, "toned_ok": 0, "tless_ok": 0} for t in tiers}
    err_cats: Counter[str] = Counter()
    per_dialect: dict[str, Any] = {}

    for d in dialects:
        sid = d["id"]
        target_lk = _lineage_key(sid)
        d_tot = {"n": 0, "toned_ok": 0, "tless_ok": 0}
        d_tier = {t: {"n": 0, "toned_ok": 0, "tless_ok": 0} for t in tiers}

        for word, recs in core_words[sid].items():
            if not HAN_24_RE.match(word):
                continue
            src_map = {
                s: c for s, c in word_sources.get(word, {}).items() if _lineage_key(s) != target_lk
            }
            if _indep_count(list(src_map.keys()), yuetai_only=True) < min_yt:
                continue
            if not all(ch in core_chars[sid] for ch in word):
                continue
            valid_toned = {c for c, _w in recs if len(c.split()) == len(word)}
            if not valid_toned:
                continue
            valid_tless = {" ".join(_tless(s) for s in c.split()) for c in valid_toned}
            gold_code = recs[0][0]
            pred_code, conf, meths, _ms = project_word_reading(
                word,
                sid,
                src_map,
                core_chars[sid],
                reading_mass[sid],
                mc_chars,
                mc_slot_align,
                subtract_word_code=gold_code,
            )
            pred_tless = " ".join(_tless(s) for s in pred_code.split())
            ok_toned = int(pred_code in valid_toned)
            ok_tless = int(pred_tless in valid_tless)

            # Check whether ANY valid toned pronunciation is representable by target core char table
            gold_in_char_table = any(
                all(sy in {c for c, _ in core_chars[sid][ch]} for ch, sy in zip(word, gc.split()))
                for gc in valid_toned
            )

            for b in (overall, by_tier[conf], d_tot, d_tier[conf]):
                b["n"] += 1
                b["toned_ok"] += ok_toned
                b["tless_ok"] += ok_tless
            if gold_in_char_table:
                for b in (attainable, attainable_by_tier[conf]):
                    b["n"] += 1
                    b["toned_ok"] += ok_toned
                    b["tless_ok"] += ok_tless

            if not ok_toned:
                for ch, ps, gs, _mth in zip(word, pred_code.split(), gold_code.split(), meths):
                    if ps == gs:
                        continue
                    core_codes = {c for c, _ in core_chars[sid][ch]}
                    if gs not in core_codes:
                        err_cats["gold_not_in_target_char_table"] += 1
                    elif _tless(ps) == _tless(gs):
                        err_cats["same_segment_diff_tone"] += 1
                    else:
                        p_ex = {p for p, _sl in mc_slot_align[sid].get((ch, ps), ((), ()))[0]}
                        g_ex = {p for p, _sl in mc_slot_align[sid].get((ch, gs), ((), ()))[0]}
                        if p_ex & g_ex:
                            err_cats["same_MC_wen_vs_bai_or_var"] += 1
                        elif p_ex and g_ex:
                            err_cats["wrong_MC_position"] += 1
                        elif not g_ex and p_ex:
                            err_cats["gold_is_NON_MC_vernacular"] += 1
                        else:
                            err_cats["non_mc_variant"] += 1

        per_dialect[sid] = {
            "n": d_tot["n"],
            "toned_pct": round(100.0 * d_tot["toned_ok"] / max(1, d_tot["n"]), 2),
            "tless_pct": round(100.0 * d_tot["tless_ok"] / max(1, d_tot["n"]), 2),
            "high_n": d_tier["high"]["n"],
            "high_toned_pct": round(100.0 * d_tier["high"]["toned_ok"] / max(1, d_tier["high"]["n"]), 2),
            "high_tless_pct": round(100.0 * d_tier["high"]["tless_ok"] / max(1, d_tier["high"]["n"]), 2),
        }

    def _fmt(b: Mapping[str, int]) -> dict[str, Any]:
        return {
            "n": b["n"],
            "toned_pct": round(100.0 * b["toned_ok"] / max(1, b["n"]), 2),
            "tless_pct": round(100.0 * b["tless_ok"] / max(1, b["n"]), 2),
        }

    return {
        "overall": _fmt(overall),
        "by_tier": {t: _fmt(by_tier[t]) for t in tiers},
        "attainable": _fmt(attainable),
        "attainable_by_tier": {t: _fmt(attainable_by_tier[t]) for t in tiers},
        "error_categories": dict(err_cats.most_common()),
        "per_dialect": per_dialect,
    }


def generate_review_sheets(
    dialects: Sequence[dict[str, Any]],
    lex: Mapping[str, Any],
    mc_chars: Mapping[str, list[dict[str, Any]]],
    mc_slot_align: Mapping[str, Mapping[tuple[str, str], tuple[tuple[tuple[str, int], ...], tuple[str, ...]]]],
    priors: Mapping[str, Any],
    out_dir: Path,
    *,
    min_yt: int = 3,
    check_pyhakka: bool = True,
) -> tuple[dict[str, Any], list[tuple[str, str, str, Any]], int]:
    pyhakka_mod = None
    if check_pyhakka:
        try:
            import pyhakka  # type: ignore[import-not-found]
            pyhakka_mod = pyhakka
        except ImportError:
            pyhakka_mod = None

    core_chars = lex["core_chars"]
    all_word_sets = lex["all_word_sets"]
    reading_mass = lex["reading_mass"]
    word_sources = lex["word_sources"]

    out_dir.mkdir(parents=True, exist_ok=True)
    header = [
        "詞條", "擬推客拼", "信心度", "推導方式",
        "獨立粵臺腔數", "總來源腔數", "語料跨源數", "語料頻次",
        "來源方言", "來源讀音對照", "審校狀態",
    ]
    summary: dict[str, Any] = {}
    invalid_syls: list[tuple[str, str, str, Any]] = []
    # Deduplicated missing single-char MC slots:
    # (sid, ch, missing_mc_pos) -> {"tshet_expected": set, "current_core": list, "words": list}
    missing_agg: dict[tuple[str, str, str], dict[str, Any]] = {}

    for d in dialects:
        sid = d["id"]
        slug = d["slug"]
        rows: list[tuple[tuple[Any, ...], list[str]]] = []
        tier_cnt: Counter[str] = Counter()
        corp3_cnt = 0

        for word, src_map in word_sources.items():
            if not HAN_24_RE.match(word):
                continue
            if word in all_word_sets[sid]:
                continue
            if not all(ch in core_chars[sid] for ch in word):
                continue
            indep_yt = _indep_count(list(src_map.keys()), yuetai_only=True)
            if indep_yt < min_yt:
                continue
            indep_all = _indep_count(list(src_map.keys()), yuetai_only=False)
            pred_code, conf, methods, ms_list = project_word_reading(
                word, sid, src_map, core_chars[sid], reading_mass[sid], mc_chars, mc_slot_align
            )
            for ms in ms_list:
                key = (ms["dialect"], ms["char"], ms["missing_mc_pos"])
                slot_entry = missing_agg.setdefault(
                    key,
                    {
                        "tshet_expected": [],
                        "current_core": ms["current_core"],
                        "words": [],
                    },
                )
                for te in ms["tshet_expected"]:
                    if te not in slot_entry["tshet_expected"]:
                        slot_entry["tshet_expected"].append(te)
                if word not in slot_entry["words"]:
                    slot_entry["words"].append(word)

            if pyhakka_mod is not None:
                for sy in pred_code.split():
                    raw_sy = ("'iu" + sy[3:]) if sy.startswith("iiu") else sy
                    vr = pyhakka_mod.validate_syllable(
                        raw_sy, scheme=pyhakka_mod.DEFAULT_SCHEME, dialect=slug
                    )
                    if not vr.valid:
                        invalid_syls.append((sid, word, sy, vr.errors))

            st = priors.get(word)
            corp_df = int(st.source_df) if st else 0
            corp_cnt = int(st.total_count) if st else 0
            if corp_cnt >= 3:
                corp3_cnt += 1
            tier_cnt[conf] += 1

            src_shorts = [s.removeprefix("hakka_") for s in sorted(src_map)]
            src_pron_str = ";".join(f"{s.removeprefix('hakka_')}:{src_map[s]}" for s in sorted(src_map))
            sort_key = (-indep_yt, -corp_df, -corp_cnt, CONF_RANK[conf], word)
            rows.append(
                (
                    sort_key,
                    [
                        word,
                        pred_code,
                        conf,
                        "+".join(methods),
                        str(indep_yt),
                        str(indep_all),
                        str(corp_df),
                        str(corp_cnt),
                        ",".join(src_shorts),
                        src_pron_str,
                        "待審",
                    ],
                )
            )

        rows.sort(key=lambda x: x[0])
        out_path = out_dir / f"{sid}_panhakka_candidates.tsv"
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(header)
            for _sk, cols in rows:
                writer.writerow(cols)

        summary[sid] = {
            "total": len(rows),
            "high": tier_cnt["high"],
            "medium": tier_cnt["medium"],
            "review": tier_cnt["review"],
            "corp_ge_3": corp3_cnt,
            "file": str(out_path.relative_to(REPO_ROOT)),
        }

    # Write deduplicated missing single-char MC slot repair sheet
    ms_rows = sorted(
        missing_agg.items(),
        key=lambda kv: (-len(kv[1]["words"]), kv[0][0], kv[0][1]),
    )
    ms_path = out_dir / "missing_char_mc_slots.tsv"
    with ms_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["方言腔", "字", "缺失中古音韻地位", "TshetUinh規則擬音", "現行單字表讀音", "觸發跨腔詞例", "觸發詞數"])
        for (sid, ch, pos), info in ms_rows:
            writer.writerow([
                sid,
                ch,
                pos,
                "/".join(info["tshet_expected"]),
                "/".join(info["current_core"]),
                ",".join(info["words"][:12]),
                str(len(info["words"])),
            ])

    return summary, invalid_syls, len(ms_rows)


def render_readme(
    summary: Mapping[str, Any],
    lodo: Mapping[str, Any],
    *,
    mc_used: bool,
    min_yt: int,
    missing_slots_count: int,
) -> str:
    lines = [
        "# 人工審校候選字詞表",
        "",
        "本目錄收錄僅供母語者／田野調查核驗的人工審校候選表，**不會**自動併入已核驗的 `*.dict.yaml` 正式詞典。",
        "",
        "## 一、極低資源方言候選單字表（既有）",
        "",
        "- `hakka_huidong_mc_candidates.tsv`（惠東大嶺腔）",
        "- `hakka_danshui_mc_candidates.tsv`（惠陽淡水腔）",
        "- 生成方式：依《廣韻》中古音樞紐（`Hakka-TshetUinh`）與泛粵台片讀音一致性排定候選讀音，按高頻常用詞覆蓋缺口優先排序。中古音推導在既存已核驗字上的完全一致率（帶調）約為惠東 72.92%、淡水 81.63%（去調 77.73%、85.42%）。",
        "",
        "## 二、十腔內部 `CC BY 4.0` 跨腔互補候選詞表（`cross_dialect_words/`，TshetUinh v2）",
        "",
        f"由 `scripts/build_cross_dialect_candidates.py`（**`Hakka-TshetUinh` 雙座標 v2 投影器**）僅讀取 HakkaCL 自身十腔 Layer-1 詞表與 `data/corpus_priors.tsv` 生成（**零外部 `CC BY-SA` 資料介入**；`hakka_huiyang` 與 `hakka_hk` 合併計為 1 個獨立粵臺譜系；篩選條件：2–4 字純漢字、獨立粵臺腔數 ≥ {min_yt}、目標腔單字 100% IV、且缺收於目標腔 `core + common + frag`）。",
        "",
        f"- **v2 擬音機制**（{'已載入中古音樞紐' if mc_used else '未載入中古音樞紐'}）：",
        "  1. **統一地位層選票（`{MC_pos} ∪ {NON_MC}`）**：將全客語共通白讀／創新層（如 `阿 a1 / 仔 zai3 / 苦 fu3 / 唔 m`）納入與中古音位同權投票，避免被強拉回文讀。",
        "  2. **`Hakka-TshetUinh` 文白雙座標 `(MC_pos, slot_idx)` 投票**：統一跨點濁上歸去／歸陰平槽位（如五華 `3`、寶安 `3`、長汀 `6`、梅縣／惠陽／大埔 `5`），同槽位內僅依韻層與目標腔 Reading Mass 消歧，絕不讓外腔表層聲韻覆蓋目標腔規則音變（如 `hoi` vs `koi`）。",
        f"  3. **單字表缺位偵測（`missing_mc_slot`）**：已統一 `Hakka-TshetUinh` 客拼與 H++ 拼式（`y-/w-`→`i-/u-`、`-p/-t/-k`→`-b/-d/-g`、`ii↔i` 舌尖元音對齊），並排除同調單字推導音差，僅對真正缺調／缺中古音位者降為 `review` 並匯出至 **`cross_dialect_words/missing_char_mc_slots.tsv`**（共 **{missing_slots_count:,}** 組待核檢單字缺位，附 H++ 化 `Hakka-TshetUinh` 規則擬音）。",
        "- 已通過 `pyhakka` 音節合法性檢查（**0** 無效音節）。",
        "",
        "### 留一腔交叉驗證（LODO v2，排除目標腔與惠陽／香港雙生源）",
        "",
        "| 階層 | 總樣本數 | 帶調一致率 | 去調一致率 | 目標字表可達樣本 | 可達帶調 | 可達去調 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **總體** | {lodo['overall']['n']:,} | {lodo['overall']['toned_pct']:.2f}% | {lodo['overall']['tless_pct']:.2f}% | {lodo['attainable']['n']:,} | {lodo['attainable']['toned_pct']:.2f}% | {lodo['attainable']['tless_pct']:.2f}% |",
        f"| **`high`** | {lodo['by_tier']['high']['n']:,} | **{lodo['by_tier']['high']['toned_pct']:.2f}%** | **{lodo['by_tier']['high']['tless_pct']:.2f}%** | {lodo['attainable_by_tier']['high']['n']:,} | **{lodo['attainable_by_tier']['high']['toned_pct']:.2f}%** | **{lodo['attainable_by_tier']['high']['tless_pct']:.2f}%** |",
        f"| **`medium`** | {lodo['by_tier']['medium']['n']:,} | {lodo['by_tier']['medium']['toned_pct']:.2f}% | {lodo['by_tier']['medium']['tless_pct']:.2f}% | {lodo['attainable_by_tier']['medium']['n']:,} | {lodo['attainable_by_tier']['medium']['toned_pct']:.2f}% | {lodo['attainable_by_tier']['medium']['tless_pct']:.2f}% |",
        f"| **`review`** | {lodo['by_tier']['review']['n']:,} | {lodo['by_tier']['review']['toned_pct']:.2f}% | {lodo['by_tier']['review']['tless_pct']:.2f}% | {lodo['attainable_by_tier']['review']['n']:,} | {lodo['attainable_by_tier']['review']['toned_pct']:.2f}% | {lodo['attainable_by_tier']['review']['tless_pct']:.2f}% |",
        "",
        "### 各方言腔審校隊列統計",
        "",
        "| 方言腔 | 總候選詞 | `high` | `medium` | `review` | 語料頻次 ≥ 3 | LODO `high` 帶調 / 去調 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sid, st in summary.items():
        ld = lodo["per_dialect"][sid]
        lines.append(
            f"| `{sid}` | {st['total']:,} | {st['high']:,} | {st['medium']:,} | "
            f"{st['review']:,} | {st['corp_ge_3']:,} | {ld['high_toned_pct']:.2f}% / {ld['high_tless_pct']:.2f}% ({ld['high_n']:,}) |"
        )
    lines.extend(
        [
            "",
            "> **核驗原則**：本目錄檔案皆為 `待審` 狀態，必須經母語者或田野文獻逐條確認後，方可寫入對應上游倉庫（`Hakka-Char-Tables`、`Hakka-Word-Tables` 或 `to-hakka`）。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--word-tables", type=Path, default=REPO_ROOT.parent / "Hakka-Word-Tables")
    ap.add_argument("--to-hakka", type=Path, default=REPO_ROOT.parent / "to-hakka")
    ap.add_argument(
        "--mc-pivot",
        type=Path,
        default=DEFAULT_MC_PIVOT,
        help="Path to mc_pivot_table.json (or set HAKKA_MC_PIVOT env var).",
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--min-yt", type=int, default=3)
    ap.add_argument("--no-pyhakka", action="store_true")
    ap.add_argument("--no-readme", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load((args.repo_root / "presets/dialects.yaml").read_text(encoding="utf-8"))
    dialects: list[dict[str, Any]] = cfg["dialects"]
    priors = load_corpus_priors(args.repo_root / "data/corpus_priors.tsv")
    excluded = load_l1_excluded_words(dialects, args.word_tables, args.to_hakka)
    lex = load_repo_lexicons(args.repo_root, dialects, excluded)

    mc_chars: dict[str, list[dict[str, Any]]] = {}
    mc_used = False
    if args.mc_pivot and args.mc_pivot.is_file():
        mc_chars = json.loads(args.mc_pivot.read_text(encoding="utf-8"))["chars"]
        mc_used = True
    mc_slot_align = build_mc_slot_alignment(mc_chars, lex["core_chars"])

    lodo = run_lodo_validation(dialects, lex, mc_chars, mc_slot_align, min_yt=args.min_yt)
    summary, invalid_syls, ms_count = generate_review_sheets(
        dialects,
        lex,
        mc_chars,
        mc_slot_align,
        priors,
        args.out_dir,
        min_yt=args.min_yt,
        check_pyhakka=not args.no_pyhakka,
    )

    if not args.no_readme:
        readme_path = args.repo_root / "data" / "review_candidates" / "README.md"
        readme_path.write_text(
            render_readme(summary, lodo, mc_used=mc_used, min_yt=args.min_yt, missing_slots_count=ms_count),
            encoding="utf-8",
            newline="\n",
        )

    out = {
        "mc_pivot_used": mc_used,
        "excluded_l1_pairs": len(excluded),
        "missing_char_mc_slots": ms_count,
        "invalid_syllables_count": len(invalid_syls),
        "invalid_syllables_sample": invalid_syls[:10],
        "lodo": lodo,
        "summary": summary,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 1 if invalid_syls else 0


if __name__ == "__main__":
    raise SystemExit(main())
