"""Weight calibration helpers for HakkaCL/rime-hakka.

Includes:
  - Gries' D_P dispersion computation & dispersion-gated single-char damping
    (`All9_eta0.50`, verified on `hakka_hk` v0.2.6).
  - Exact multi-layer rescaling to `librime`'s hardcoded `W = 1e8` scale
    (`rime/librime/src/rime/dict/dictionary.cc:214`).
  - Public-mode wrapper delegating to `scripts/compute_weights.py` (HEB-V).
  - Full-mode Step-2 Middle-Chinese-pivoted TypeDuck prior builder, multi-char
    Reading Mass calibration, and unattested inventory discounting.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from compute_weights import (  # noqa: E402
    CharRecord,
    CorpusStats,
    FUNCTIONAL_POOLS,
    WordRecord,
    compute_dialect_weights,
)

LIBRIME_TARGET_WEIGHT = 100_000_000

INVENTORY_SOURCES: frozenset[str] = frozenset({"hakkadict", "hkilang"})
CONTINUOUS_SOURCES: tuple[str, ...] = (
    "changting",
    "xingning",
    "meixian",
    "dabu",
    "wuhua",
    "huiyang",
    "tongyong",
)
BRANCH_GROUP: dict[str, str] = {
    "changting": "tingzhou",
    "xingning": "yuetai",
    "meixian": "yuetai",
    "dabu": "yuetai",
    "wuhua": "yuetai",
    "huiyang": "yuetai",
    "tongyong": "yuetai",
}
SID_TO_SOURCE: dict[str, str] = {
    "hakka_changting": "changting",
    "hakka_xingning": "xingning",
    "hakka_meixian": "meixian",
    "hakka_dabu": "dabu",
    "hakka_wuhua": "wuhua",
    "hakka_huiyang": "huiyang",
    "hakka_hk": "hkilang",
    "hakka_baoan": "hakkadict",
}
TYPEDUCK_DIVERGENT_FUNC_CHARS: frozenset[str] = frozenset(
    {
        "的", "是", "不", "沒", "他", "她", "們", "這", "那",
        "喺", "啲", "咗", "嘅", "咩", "咁", "唔", "冇", "佢", "係", "個",
    }
)

_JYUT_TONE_RE = re.compile(r"[1-6]$")
_HAKKA_TONE_RE = re.compile(r"[0-8]$")
_HAN_SEQ_RE = re.compile(r"[\u3400-\u9fff\U00020000-\U0002fa1f]+")


def _tless(syl: str) -> str:
    return _HAKKA_TONE_RE.sub("", syl)


def _yue_tless(syl: str) -> str:
    return _JYUT_TONE_RE.sub("", syl)


def _yue_vowel_relax(syl: str) -> str:
    return syl.replace("aa", "a")


def _is_secondary_note(note: str) -> bool:
    return any(tok in note for tok in ("又讀", "又音", "另讀", "或讀", "異讀", "舊讀"))


def _clampi(val: float, lo: int, hi: int) -> int:
    if val <= lo:
        return lo
    if val >= hi:
        return hi
    return int(round(val))


def gries_dp(counts: Iterable[float]) -> float:
    """Compute normalized Gries' dispersion `1 - D_P` in `[0, 1]`."""
    vals = [float(c) for c in counts if c > 0]
    if not vals:
        return 0.0
    total = sum(vals)
    if total <= 0.0:
        return 0.0
    n = len(vals)
    if n <= 1:
        return 0.0
    expected = 1.0 / n
    dp = 0.5 * sum(abs((v / total) - expected) for v in vals)
    return max(0.0, min(1.0, 1.0 - dp))


def apply_dispersion_damping(
    priors: Mapping[str, CorpusStats],
    *,
    scope: str = "all9",
    eta: float = 0.50,
    share_thresh: float = 0.75,
    inventory_sources: frozenset[str] = INVENTORY_SOURCES,
) -> tuple[dict[str, CorpusStats], dict[str, Any]]:
    """Damp single-character counts dominated by a single corpus source.

    Matches the verified `All9_eta0.50` formulation adopted for `hakka_hk`:
    when a single-character token has `max_share > share_thresh`, multiply all
    per-source counts by `max(0.05, min(1.0, D_P)) ** eta`.
    """
    if scope == "none" or eta <= 0.0:
        return dict(priors), {"n_damped": 0, "by_dom_src": {}}

    n_damped = 0
    by_dom: Counter[str] = Counter()
    out: dict[str, CorpusStats] = {}

    for tok, st in priors.items():
        new_counts = dict(st.counts)
        if st.length == 1 and new_counts:
            tot = max(1.0, float(sum(new_counts.values())))
            dom_src, dom_cnt = max(new_counts.items(), key=lambda kv: kv[1])
            max_share = dom_cnt / tot
            inv_share = sum(new_counts.get(s, 0) for s in inventory_sources) / tot
            if scope == "all9":
                trigger = max_share > share_thresh
            elif scope == "inv_only":
                trigger = dom_src in inventory_sources and inv_share > share_thresh
            else:
                raise ValueError(f"Unsupported damping scope: {scope!r}")

            if trigger:
                dp = max(0.05, min(1.0, float(st.disp)))
                mult = dp ** eta
                changed = False
                for s, c in new_counts.items():
                    if c > 0:
                        nc = max(1, int(round(c * mult)))
                        if nc != c:
                            changed = True
                        new_counts[s] = nc
                if changed:
                    n_damped += 1
                    by_dom[dom_src] += 1

        tot_new = sum(new_counts.values())
        if tot_new <= 0:
            continue
        df = sum(1 for c in new_counts.values() if c > 0)
        disp = gries_dp(new_counts.values())
        out[tok] = CorpusStats(
            token=tok,
            length=st.length,
            total_count=tot_new,
            source_df=df,
            disp=disp,
            counts=new_counts,
            pan_ppm=st.pan_ppm,
        )

    return out, {"n_damped": n_damped, "by_dom_src": dict(by_dom.most_common())}


def rescale_weights_to_librime(
    char_weights: Mapping[tuple[str, str], int],
    word_weights: Mapping[tuple[str, str], int],
    common_weights: Mapping[tuple[str, str], int] | None = None,
    frag_weights: Mapping[tuple[str, str], int] | None = None,
    *,
    target_total: int = LIBRIME_TARGET_WEIGHT,
) -> tuple[
    dict[tuple[str, str], int],
    dict[tuple[str, str], int],
    dict[tuple[str, str], int],
    dict[tuple[str, str], int],
]:
    """Scale combined four-layer dictionary mass uniformly to `target_total` (1e8)."""
    comm = common_weights or {}
    frag = frag_weights or {}
    tot = (
        sum(char_weights.values())
        + sum(word_weights.values())
        + sum(comm.values())
        + sum(frag.values())
    )
    if tot <= 0:
        raise ValueError("Cannot rescale empty weight tables")
    scale = float(target_total) / float(tot)

    def _apply(tbl: Mapping[tuple[str, str], int]) -> dict[tuple[str, str], int]:
        return {k: max(1, int(round(v * scale))) for k, v in tbl.items()}

    return _apply(char_weights), _apply(word_weights), _apply(comm), _apply(frag)


def compute_public_weights(
    *,
    dialect_slug: str,
    corpus_weights: Mapping[str, float],
    char_records: list[CharRecord],
    word_records: list[WordRecord],
    priors: dict[str, CorpusStats],
    common_chars: set[str],
    global_char_consensus: dict[str, int],
    global_word_consensus: dict[str, int],
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int], dict[str, Any]]:
    """Compute public-mode HEB-V weights without requiring private corpora."""
    return compute_dialect_weights(
        dialect_slug=dialect_slug,
        corpus_weights=dict(corpus_weights),
        char_records=char_records,
        word_records=word_records,
        priors=priors,
        common_chars=common_chars,
        global_char_consensus=global_char_consensus,
        global_word_consensus=global_word_consensus,
    )


@dataclass
class Step2Resources:
    """Middle-Chinese pivot + TypeDuck Cantonese background resources for `--mode full`."""

    mc_chars: dict[str, list[dict[str, Any]]]
    td_char_pct: dict[str, dict[str, float]]
    td_word_readings: dict[str, str]
    td_essay: dict[str, int]
    td_char_total: float
    td_word_total: float
    mc_yue_share: dict[str, dict[str, float]]
    dialect_mc_align: dict[str, dict[tuple[str, str], str]]
    source_mc_attested: dict[str, dict[str, set[str]]]


def _compute_mc_yue_shares(
    mc_chars: Mapping[str, list[dict[str, Any]]],
    td_char_pct: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for ch, mcs in mc_chars.items():
        td = td_char_pct.get(ch)
        if not td:
            continue
        pos_mass: dict[str, float] = {m["pos"]: 0.0 for m in mcs}
        for y, pct in td.items():
            if pct <= 0.0:
                continue
            exact = [m["pos"] for m in mcs if m["yue"] == y]
            if exact:
                share = pct / len(exact)
                for p in exact:
                    pos_mass[p] += share
                continue
            yt = _yue_tless(y)
            tless = [m["pos"] for m in mcs if _yue_tless(m["yue"]) == yt]
            if tless:
                share = pct / len(tless)
                for p in tless:
                    pos_mass[p] += share
                continue
            yr = _yue_vowel_relax(yt)
            relax = [m["pos"] for m in mcs if _yue_vowel_relax(_yue_tless(m["yue"])) == yr]
            if relax:
                share = pct / len(relax)
                for p in relax:
                    pos_mass[p] += share
        tot = sum(pos_mass.values())
        if tot > 0.0:
            out[ch] = {p: v / tot for p, v in pos_mass.items()}
    return out


def align_hakka_char_reading(
    ch: str,
    code: str,
    sid: str,
    mc_chars: Mapping[str, list[dict[str, Any]]],
) -> str:
    """Align a Hakka `(char, code)` entry to a Guangyun MC position or `'NON_MC'`."""
    mcs = mc_chars.get(ch)
    if not mcs:
        return "NON_MC"
    schema_keys = ("hakka_huiyang", "hakka_huiyang_1987") if sid == "hakka_huiyang" else (sid,)
    for m in mcs:
        for sk in schema_keys:
            if code in m["hakka"].get(sk, ()):
                return m["pos"]
    ct = _tless(code)
    for m in mcs:
        for sk in schema_keys:
            if any(_tless(x) == ct for x in m["hakka"].get(sk, ())):
                return m["pos"]
    return "NON_MC"


def load_step2_resources(
    mc_pivot_path: Path,
    td_dict_path: Path,
    td_essay_path: Path,
    dialect_char_records: Mapping[str, Sequence[CharRecord]],
) -> Step2Resources:
    """Load MC pivot JSON, TypeDuck `jyut6ping3.dict.yaml`, and `essay.txt`."""
    mc_raw = json.loads(mc_pivot_path.read_text(encoding="utf-8"))
    mc_chars: dict[str, list[dict[str, Any]]] = mc_raw["chars"]

    td_char_pct: dict[str, dict[str, float]] = defaultdict(dict)
    td_word_readings: dict[str, str] = {}
    with td_dict_path.open(encoding="utf-8") as fh:
        in_body = False
        for line in fh:
            s = line.strip()
            if s == "...":
                in_body = True
                continue
            if not in_body or not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                continue
            text, code = parts[0], parts[1]
            pct = 100.0
            if len(parts) >= 3 and parts[2].endswith("%"):
                try:
                    pct = float(parts[2][:-1])
                except ValueError:
                    pct = 0.0
            if len(text) == 1:
                if pct > td_char_pct[text].get(code, -1.0):
                    td_char_pct[text][code] = pct
            elif text not in td_word_readings:
                td_word_readings[text] = code

    td_essay: dict[str, int] = {}
    char_tot = 0.0
    word_tot = 0.0
    with td_essay_path.open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            tok = parts[0]
            try:
                freq = int(parts[1])
            except ValueError:
                continue
            if freq <= 0:
                continue
            td_essay[tok] = freq
            if len(tok) == 1:
                char_tot += freq
            else:
                word_tot += freq

    mc_yue_share = _compute_mc_yue_shares(mc_chars, td_char_pct)

    dialect_mc_align: dict[str, dict[tuple[str, str], str]] = {}
    for sid, cr in dialect_char_records.items():
        dialect_mc_align[sid] = {
            (r.char, r.code): align_hakka_char_reading(r.char, r.code, sid, mc_chars)
            for r in cr
        }

    source_mc_attested: dict[str, dict[str, set[str]]] = {}
    for sid, src in SID_TO_SOURCE.items():
        if sid not in dialect_mc_align:
            continue
        smap: dict[str, set[str]] = defaultdict(set)
        for (ch, _code), mpos in dialect_mc_align[sid].items():
            smap[ch].add(mpos)
        source_mc_attested[src] = dict(smap)

    return Step2Resources(
        mc_chars=mc_chars,
        td_char_pct=dict(td_char_pct),
        td_word_readings=td_word_readings,
        td_essay=td_essay,
        td_char_total=max(1.0, char_tot),
        td_word_total=max(1.0, word_tot),
        mc_yue_share=mc_yue_share,
        dialect_mc_align=dialect_mc_align,
        source_mc_attested=source_mc_attested,
    )


def build_step2_prior(
    *,
    sid: str,
    dialect_slug: str,
    corpus_weights: Mapping[str, float],
    char_records: Sequence[CharRecord],
    word_records: Sequence[WordRecord],
    priors: Mapping[str, CorpusStats],
    source_sizes: Mapping[str, int],
    res: Step2Resources,
    kappa_cont: float = 2_000.0,
    w_same_branch: float = 1.0,
    w_other_branch: float = 0.25,
    w_inventory: float = 0.15,
    w_typeduck_char: float = 0.25,
    w_typeduck_word: float = 0.35,
    mc_yue_alpha: float = 4.0,
    use_mc_cognate_guard: bool = True,
    use_func_floor: bool = True,
    scale: float = 100.0,
    extra_words: Mapping[tuple[str, str], int] | None = None,
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int]]:
    """Build diachronic MC-aligned + TypeDuck-augmented Empirical Bayes prior weights."""
    my_src = SID_TO_SOURCE.get(sid)
    my_branch = BRANCH_GROUP.get(my_src or "", "yuetai")
    amap = res.dialect_mc_align.get(sid, {})
    active_sources = tuple(s for s, ns in source_sizes.items() if ns > 0)

    inv_den = sum(source_sizes.get(s, 0) for s in INVENTORY_SOURCES if s in source_sizes)
    cont_sources_weights: list[tuple[str, float, int]] = []
    for s in active_sources:
        ns = source_sizes.get(s, 0)
        if ns <= 0 or s in INVENTORY_SOURCES:
            continue
        bw = w_same_branch if BRANCH_GROUP.get(s, "yuetai") == my_branch else w_other_branch
        cont_sources_weights.append((s, bw, ns))
    cont_den_all = max(1.0, sum(bw * ns for _, bw, ns in cont_sources_weights))

    loc_cont_sources: list[tuple[str, float]] = []
    loc_inv_sources: list[tuple[str, float]] = []
    for s, w in corpus_weights.items():
        if source_sizes.get(s, 0) > 0:
            if s in INVENTORY_SOURCES:
                loc_inv_sources.append((s, w))
            else:
                loc_cont_sources.append((s, w))

    by_char: dict[str, list[CharRecord]] = defaultdict(list)
    for r in char_records:
        by_char[r.char].append(r)

    word_read_cnt: Counter[tuple[str, str]] = Counter()
    for wr_rec in word_records:
        syls = wr_rec.code.split()
        if len(syls) != len(wr_rec.word) or "合音" in wr_rec.note or _is_secondary_note(wr_rec.note):
            continue
        for wch, wsy in zip(wr_rec.word, syls):
            word_read_cnt[(wch, _tless(wsy))] += 1

    char_read_prob: dict[tuple[str, str], float] = {}
    for ch, recs in by_char.items():
        yue_shares = res.mc_yue_share.get(ch)
        matched_pos_mass = 0.0
        best_mc_word_cnt = 0
        if yue_shares:
            for r in recs:
                mpos = amap.get((ch, r.code), "NON_MC")
                if mpos != "NON_MC":
                    pm = yue_shares.get(mpos, 0.0)
                    matched_pos_mass = max(matched_pos_mass, pm)
                    if pm >= 0.90:
                        best_mc_word_cnt = max(best_mc_word_cnt, word_read_cnt.get((ch, _tless(r.code)), 0))
        pos_counts: Counter[str] = Counter(amap.get((ch, r.code), "NON_MC") for r in recs)

        pool_match_seen: Counter[str] = Counter()
        scores: list[tuple[str, float]] = []
        for r in recs:
            mpos = amap.get((ch, r.code), "NON_MC")
            ord_ev = 3.0 if r.order_idx == 0 else 0.45 / (1.0 + 0.5 * r.order_idx)
            reg_mult = 0.35 if _is_secondary_note(r.note) else (0.55 if "書面" in r.note else 1.0)
            sc = ord_ev * reg_mult
            if yue_shares and matched_pos_mass >= 0.95 and best_mc_word_cnt >= 2:
                p_mc = yue_shares.get(mpos, 0.0) if mpos != "NON_MC" else 0.0
                wcnt_r = word_read_cnt.get((ch, _tless(r.code)), 0)
                if p_mc < 0.01 and wcnt_r <= 0.05 * best_mc_word_cnt:
                    sc = 0.001 * ord_ev * reg_mult
            elif mc_yue_alpha > 0.0 and yue_shares and matched_pos_mass >= 0.50:
                p_mc = yue_shares.get(mpos, 0.0) if mpos != "NON_MC" else 0.0
                if p_mc >= 0.05:
                    sc = (ord_ev + mc_yue_alpha * (p_mc / max(1, pos_counts[mpos]))) * reg_mult

            if use_func_floor:
                for pool in FUNCTIONAL_POOLS:
                    if ch in pool.members and pool.reading_re.match(r.code):
                        mk = pool_match_seen[pool.name]
                        pool_match_seen[pool.name] += 1
                        decay = 1.0 if mk == 0 else 0.35 / mk
                        sc = max(sc, 35.0 * decay * reg_mult)
            scores.append((r.code, max(1e-6, sc)))

        z = max(1e-9, sum(sc for _, sc in scores))
        for code, sc in scores:
            char_read_prob[(ch, code)] = max(char_read_prob.get((ch, code), 0.0), sc / z)

    def td_rate(tok: str, is_char: bool) -> float:
        freq = res.td_essay.get(tok, 0)
        if freq <= 0:
            return 0.0
        if is_char:
            mult = 0.05 if tok in TYPEDUCK_DIVERGENT_FUNC_CHARS else 1.0
            return mult * (freq / res.td_char_total) * 1e6
        return (freq / res.td_word_total) * 1e6

    def is_cognate_compatible(src: str, ch: str, target_mpos: str) -> bool:
        if not use_mc_cognate_guard or target_mpos == "NON_MC":
            return True
        src_map = res.source_mc_attested.get(src)
        if src_map is None:
            return True
        src_positions = src_map.get(ch)
        if not src_positions:
            return True
        return target_mpos in src_positions

    def token_rate(tok: str, is_char: bool, target_mpos: str = "NON_MC") -> float:
        st = priors.get(tok)
        c_bg = 0.0
        c_den = 0.0
        for s, bw, ns in cont_sources_weights:
            if is_char and not is_cognate_compatible(s, tok, target_mpos):
                continue
            c_den += bw * ns
            if st is not None:
                c_bg += bw * st.counts.get(s, 0)
        r_cont_bg = (c_bg / max(1.0, c_den if c_den > 0 else cont_den_all)) * 1e6

        i_bg = 0.0
        i_den = 0.0
        for s in INVENTORY_SOURCES:
            ns = source_sizes.get(s, 0)
            if ns <= 0:
                continue
            if is_char and not is_cognate_compatible(s, tok, target_mpos):
                continue
            i_den += ns
            if st is not None:
                i_bg += st.counts.get(s, 0)
        r_inv_bg = (i_bg / max(1.0, i_den if i_den > 0 else inv_den)) * 1e6

        w_td = w_typeduck_char if is_char else w_typeduck_word
        r_td = td_rate(tok, is_char) if w_td > 0.0 else 0.0
        r_bg = (r_cont_bg + w_inventory * r_inv_bg + w_td * r_td) / (1.0 + w_inventory + w_td)

        if not loc_cont_sources and not loc_inv_sources:
            return r_bg
        w_sum = 0.0
        acc = 0.0
        for s, w in loc_cont_sources:
            ns = source_sizes[s]
            c = st.counts.get(s, 0) if st is not None else 0
            acc += w * (1e6 * c + kappa_cont * r_bg) / (ns + kappa_cont)
            w_sum += w
        for s, w in loc_inv_sources:
            w_eff = w * (0.35 if loc_cont_sources else 1.0)
            ns = source_sizes[s]
            c = st.counts.get(s, 0) if st is not None else 0
            if is_char and not is_cognate_compatible(s, tok, target_mpos):
                c = 0
            acc += w_eff * (1e6 * c + kappa_cont * r_bg) / (ns + kappa_cont)
            w_sum += w_eff
        return acc / max(1e-9, w_sum)

    n_eff = sum(
        w * source_sizes[s]
        for s, w in corpus_weights.items()
        if s in source_sizes and s not in INVENTORY_SOURCES
    )
    if n_eff < 5_000:
        n_eff = max(n_eff, 10_000.0)

    pool_floor_rate: dict[str, float] = {}
    if use_func_floor:
        for pool in FUNCTIONAL_POOLS:
            pooled_r = sum(token_rate(ch, True, "NON_MC") for ch in pool.members)
            pool_floor_rate[pool.name] = max(pooled_r, float(pool.floor_ppm))

    cw_out: dict[tuple[str, str], int] = {}
    for r in char_records:
        mpos = amap.get((r.char, r.code), "NON_MC")
        rate = token_rate(r.char, True, mpos)
        if use_func_floor:
            for pool in FUNCTIONAL_POOLS:
                if r.char in pool.members and pool.reading_re.match(r.code):
                    boost = float(pool.canonical_bonus.get(r.char, 1.0))
                    pref = pool.dialect_prefer.get(dialect_slug)
                    if pref:
                        if r.char == pref[0]:
                            boost = max(boost, 1.40)
                        elif len(pref) > 1 and r.char == pref[1]:
                            boost = max(boost, 1.15)
                    rate = max(rate, pool_floor_rate[pool.name] * boost)
        p_r = char_read_prob.get((r.char, r.code), 1.0)
        mass = scale * (n_eff * rate / 1e6 + 0.5) * p_r
        key = (r.char, r.code)
        w_int = _clampi(mass, 1, 5_000_000)
        if w_int > cw_out.get(key, 0):
            cw_out[key] = w_int

    ww_out: dict[tuple[str, str], int] = {}
    for r in word_records:
        rate = token_rate(r.word, False)
        mass = scale * (n_eff * rate / 1e6 + 0.5)
        if _is_secondary_note(r.note):
            mass *= 0.4
        elif "書面" in r.note:
            mass *= 0.5
        if r.entry_type in ("諺語", "歇後語"):
            mass *= 0.15
        key = (r.word, r.code)
        w_int = _clampi(mass, 1, 8_000_000)
        if w_int > ww_out.get(key, 0):
            ww_out[key] = w_int

    if extra_words:
        for (word, code), cnt in extra_words.items():
            if (word, code) not in ww_out:
                td_r = td_rate(word, False) if w_typeduck_word > 0 else 0.0
                base_c = cnt + (n_eff * (w_typeduck_word * td_r / (1.0 + w_typeduck_word)) / 1e6)
                ww_out[(word, code)] = _clampi(scale * (base_c + 0.5), 1, 8_000_000)

    return cw_out, ww_out


def collect_continuous_speech_words(utts_by_src: Mapping[str, Sequence[str]]) -> set[str]:
    """Collect all 2- and 3-char contiguous Han spans attested in continuous Hakka corpora."""
    attested: set[str] = set()
    for utts in utts_by_src.values():
        for u in utts:
            for seg in _HAN_SEQ_RE.findall(u):
                length = len(seg)
                for n in (2, 3):
                    for i in range(length - n + 1):
                        attested.add(seg[i : i + n])
    return attested


def apply_reading_mass_calibration(
    char_records: Sequence[CharRecord],
    word_records: Sequence[WordRecord],
    char_weights: Mapping[tuple[str, str], int],
    word_weights: Mapping[tuple[str, str], int],
    amap: Mapping[tuple[str, str], str],
    mc_yue_share: Mapping[str, Mapping[str, float]],
    *,
    rm_alpha: float = 4.0,
    rm_deduct: bool = True,
    soft_living_func: bool = True,
    use_func_floor: bool = True,
) -> dict[tuple[str, str], int]:
    """Re-allocate per-character reading proportions `P_d(r | c)` via Reading Mass `M(r, c)`.

    Preserves total character mass `W(c)` identically while suppressing dead archaic
    head-readings and protecting independently productive colloquial readings.
    """
    word_read_cnt: Counter[tuple[str, str]] = Counter()
    word_read_mass: dict[tuple[str, str], float] = defaultdict(float)
    for wr_rec in word_records:
        syls = wr_rec.code.split()
        if len(syls) != len(wr_rec.word) or "合音" in wr_rec.note or _is_secondary_note(wr_rec.note):
            continue
        w_wt = float(word_weights.get((wr_rec.word, wr_rec.code), 1.0))
        contrib = 1.0 + 0.5 * math.log1p(max(0.0, w_wt / 50.0))
        for wch, wsy in zip(wr_rec.word, syls):
            key = (wch, _tless(wsy))
            word_read_cnt[key] += 1
            word_read_mass[key] += contrib

    by_char: dict[str, list[CharRecord]] = defaultdict(list)
    for r in char_records:
        by_char[r.char].append(r)

    new_cw = dict(char_weights)
    for ch, recs in by_char.items():
        if len(recs) < 2:
            continue
        tot_mass = float(sum(new_cw.get((ch, r.code), 1) for r in recs))
        if tot_mass <= len(recs):
            continue
        masses = [word_read_mass.get((ch, _tless(r.code)), 0.0) for r in recs]
        cnts = [word_read_cnt.get((ch, _tless(r.code)), 0) for r in recs]
        max_m = max(masses)
        tot_m = sum(masses)
        if max_m < 2.0:
            continue

        yue_shares = mc_yue_share.get(ch)
        matched_pos_mass = 0.0
        best_mc_word_cnt = 0
        if yue_shares:
            for r, cnt in zip(recs, cnts):
                mpos = amap.get((ch, r.code), "NON_MC")
                if mpos != "NON_MC":
                    pm = yue_shares.get(mpos, 0.0)
                    matched_pos_mass = max(matched_pos_mass, pm)
                    if pm >= 0.90:
                        best_mc_word_cnt = max(best_mc_word_cnt, cnt)
        pos_counts: Counter[str] = Counter(amap.get((ch, r.code), "NON_MC") for r in recs)

        scores: list[tuple[str, float]] = []
        pool_match_seen: Counter[str] = Counter()
        has_func_pool = False
        for r, m_r, cnt_r in zip(recs, masses, cnts):
            mpos = amap.get((ch, r.code), "NON_MC")
            ord_ev = 2.0 if r.order_idx == 0 else 0.70 / (1.0 + 0.4 * r.order_idx)
            reg_mult = 0.35 if _is_secondary_note(r.note) else (0.55 if "書面" in r.note else 1.0)
            p_mass = (m_r + 0.25) / (tot_m + 0.25 * len(recs))
            sc = (ord_ev + rm_alpha * p_mass) * reg_mult

            if rm_deduct and max_m >= 5.0:
                t_r = math.log10((m_r + 0.05) / (max_m + 0.05))
                if t_r <= -1.0:
                    sc *= 10.0 ** max(-2.5, t_r)

            if yue_shares and matched_pos_mass >= 0.95 and best_mc_word_cnt >= 2:
                p_mc = yue_shares.get(mpos, 0.0) if mpos != "NON_MC" else 0.0
                if p_mc < 0.01 and cnt_r <= 0.05 * best_mc_word_cnt:
                    sc = 0.001 * ord_ev * reg_mult
            elif yue_shares and matched_pos_mass >= 0.50:
                p_mc = yue_shares.get(mpos, 0.0) if mpos != "NON_MC" else 0.0
                if p_mc >= 0.05:
                    sc += (2.5 * (p_mc / max(1, pos_counts[mpos]))) * reg_mult

            if use_func_floor:
                for pool in FUNCTIONAL_POOLS:
                    if ch in pool.members and pool.reading_re.match(r.code):
                        has_func_pool = True
                        mk = pool_match_seen[pool.name]
                        pool_match_seen[pool.name] += 1
                        decay = 1.0 if mk == 0 else 0.35 / mk
                        sc = max(sc, 35.0 * decay * reg_mult)
            scores.append((r.code, max(1e-6, sc)))

        if soft_living_func and has_func_pool:
            max_sc = max(s for _, s in scores)
            adj_scores: list[tuple[str, float]] = []
            for (code, sc), m_r, cnt_r in zip(scores, masses, cnts):
                p_mass = m_r / max(1e-9, tot_m)
                if cnt_r >= 5 and p_mass >= 0.25 and sc < 0.35 * max_sc:
                    sc = max(sc, max_sc * p_mass)
                adj_scores.append((code, sc))
            scores = adj_scores

        z = max(1e-9, sum(s for _, s in scores))
        for code, sc in scores:
            new_cw[(ch, code)] = max(1, int(round(tot_mass * (sc / z))))

    return new_cw


def discount_unattested_inventory_words(
    word_weights: Mapping[tuple[str, str], int],
    speech_words: set[str],
    td_essay: Mapping[str, int],
    *,
    discount_mult: float = 0.05,
    min_td_freq: int = 3_000,
) -> dict[tuple[str, str], int]:
    """Discount unattested archaic/literary dictionary entries prior to PanLex calibration."""
    return {
        (w, c): (
            max(1, int(round(wt * discount_mult)))
            if (w not in speech_words and td_essay.get(w, 0) < min_td_freq)
            else wt
        )
        for (w, c), wt in word_weights.items()
    }


@dataclass
class FullPipelineHooks:
    """Optional external calibration hooks supplied in `--mode full`."""

    dispersion_damping_dialects: dict[str, tuple[str, float]] | None = None
    reading_mass_alpha: float = 4.0
    unattested_discount_mult: float = 0.05
    min_td_freq: int = 3_000


def apply_reading_mass_discount(
    word_weights: Mapping[tuple[str, str], int],
    attested_speech_words: set[str],
    *,
    discount_mult: float = 0.05,
) -> dict[tuple[str, str], int]:
    """Simple helper discounting words absent from `attested_speech_words`."""
    return {
        (w, code): wt if w in attested_speech_words else max(1, int(round(wt * discount_mult)))
        for (w, code), wt in word_weights.items()
    }


def log_prob_weight(weight: int, total_weight: int = LIBRIME_TARGET_WEIGHT) -> float:
    return math.log(max(1.0, float(weight))) - math.log(max(1.0, float(total_weight)))
