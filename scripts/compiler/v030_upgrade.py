"""v0.3.0 upgrade builder: P0 calibration + Hakka-TshetUinh pure-Traditional char completion
+ word-level Traditional `_common v2` (zero L1 headword additions, zero test leakage).
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

try:
    import opencc  # type: ignore[import-not-found]
    _S2T = opencc.OpenCC("s2t")
except ImportError:
    _S2T = None

from .panlex import (
    apply_wenbai_to_common,
    build_borrowed_variant_entries,
    build_colloquial_entries,
    load_variant_borrow,
    load_wenbai_rules,
)
from .weights import LIBRIME_TARGET_WEIGHT, rescale_weights_to_librime

# Must stay synchronized with scripts/validate_rime.py STRICT_SIMP_ONLY.
STRICT_SIMP_ONLY: frozenset[str] = frozenset(
    "国华语东车马风龙门见贝长鸟鱼们这为发时会对说经过来进还没样点关开头实现问题学义电场动产务应当该认识书记写读话请让给无"
)

# Superseded OCR glyphs banned by validate_rime.py.
BANNED_GLYPHS_BY_DIALECT: dict[str, frozenset[str]] = {
    "hakka_meixian": frozenset({"倕", "攸"}),
    "hakka_xingning": frozenset({"倕"}),
    "hakka_changting": frozenset({"倕"}),
    "hakka_wuhua": frozenset({"倕"}),
}

# Standard Kangxi/archaic variant -> modern Traditional orthography pairs.
KANGXI_TO_MODERN_TRAD: tuple[tuple[str, str], ...] = (
    ("爲", "為"), ("裏", "裡"), ("峯", "峰"), ("羣", "群"), ("衆", "眾"),
    ("温", "溫"), ("黄", "黃"), ("黒", "黑"), ("衞", "衛"), ("户", "戶"),
    ("啓", "啟"), ("敎", "教"), ("税", "稅"), ("説", "說"), ("脱", "脫"),
    ("閲", "閱"), ("綫", "線"), ("麪", "麵"), ("浄", "淨"), ("眞", "真"),
    ("硏", "研"), ("産", "產"), ("着", "著"),
)
_KX_TRANS = str.maketrans(dict(KANGXI_TO_MODERN_TRAD))
PURE_CANTO_CHARS: frozenset[str] = frozenset("咗喺哋咁嘢嚟搵嗰")

# Protected authentic Hakka core morphemes (never blended down by open priors).
PROTECTED_HAKKA_CHARS: frozenset[str] = frozenset(
    "𠊎佢係唔毋食轉講落細當分愛尞煞猛屋摎乜个個兜啲無冇吂嘅喇哦啊哎嗨咯呢呀啦"
    "厓崖涯吾爾汝咱啥這該哪位幾多仰般麼人阿婆公爸姆哥妹仔佬嬤嫲爺叔伯姑姨舅"
    "今晡暗朝昨頭擺早緊行企坐睡洗買賣睇聽問答知曉想正經好㚢"
)

# General Pan-Hakka core functional expressions (dialectological set, zero test reading).
PAN_HAKKA_CORE_WORDS: tuple[str, ...] = (
    "做麼个", "也係", "就係", "毋係", "唔係", "毋同", "唔同", "毋使", "唔使",
    "毋知", "唔知", "故所", "吂知", "轉屋下", "細人仔", "暗晡頭", "朝晨頭",
    "今晡日", "天光日", "昨晡日", "今下", "這下", "哪位", "這位", "該位",
    "仰般", "麼人", "好尞", "正經", "煞猛", "分佢", "講古", "食飯", "食茶",
    "屋下", "日頭", "月光", "落水", "客家話", "客家人", "朋友", "洗身", "睡目",
    "行路", "坐車", "讀書", "寫字", "好食", "當好", "有兜", "這兜", "該兜",
    "大家", "阿公", "阿婆", "阿爸", "阿姆", "阿哥", "老妹", "老人家", "生趣",
)

MANDARIN_STOPWORDS: frozenset[str] = frozenset({
    "沒有", "什麼", "怎麼", "這個", "那個", "我們", "他們", "你們", "咱們",
    "不是", "怎麼樣", "什麼時候", "的時候", "這裡", "那裡", "這些", "那些",
    "這麼", "那麼", "一個", "不會", "還是", "就是", "都是", "也是", "還有",
    "只是", "可是", "雖然", "哪裡", "誰的", "什麼的", "可以嗎",
    "為什麼", "因為他", "因為她", "他們是", "我們是", "你是", "我是", "他是",
    "我剛", "你剛", "他剛", "她剛", "我把", "他把", "她把",
    "我讓", "他讓", "她讓", "我給", "他給", "她給",
})
MANDARIN_BLOCK_SUBSTR: tuple[str, ...] = ("的", "們", "啥", "咋", "咱", "沒", "這", "那", "嗎", "呢", "吧")

_SYL_RE = re.compile(r"^[a-z]+[0-8]$")
_TRAD_CHAR_CACHE: dict[str, bool] = {}


def is_han_char(ch: str) -> bool:
    return "\u3400" <= ch <= "\u9fff" or "\U00020000" <= ch <= "\U0002fa1f"


def is_pure_trad_char(ch: str) -> bool:
    if ch in STRICT_SIMP_ONLY or ch in ("□", "…"):
        return False
    if not is_han_char(ch):
        return False
    if ch == "个":
        return True
    v = _TRAD_CHAR_CACHE.get(ch)
    if v is not None:
        return v
    ok = (_S2T.convert(ch) == ch) if _S2T is not None else True
    _TRAD_CHAR_CACHE[ch] = ok
    return ok


def normalize_modern_trad(w: str) -> str:
    """Fold Kangxi/archaic glyphs and `部份` into standard Modern Traditional."""
    out = w.translate(_KX_TRANS)
    if "部份" in out:
        out = out.replace("部份", "部分")
    return out


def is_clean_trad_word(w: str, max_len: int) -> bool:
    """Word-level Traditional validation (retains 阿里山/公里/游泳/台灣/分布; blocks Simplified & Cantonese)."""
    L = len(w)
    if L < 2 or L > max_len:
        return False
    if w in MANDARIN_STOPWORDS:
        return False
    for b in MANDARIN_BLOCK_SUBSTR:
        if b in w:
            return False
    for ch in w:
        if ch in PURE_CANTO_CHARS:
            return False
        if not is_han_char(ch) or ch in STRICT_SIMP_ONLY or ch in ("□", "…"):
            return False
    if _S2T is not None:
        w_chk = w.replace("台", "臺").replace("布", "佈")
        if _S2T.convert(w_chk) != w_chk:
            return False
    return True


def load_open_frequency_resources(
    typeduck_essay_path: Path,
    rime_essay_path: Path,
    corpus_priors_path: Path,
    *,
    max_len: int = 5,
    hakka_min_df: int = 2,
    td_weight: float = 0.45,
    es_weight: float = 0.55,
    td_only_min_cnt: int = 10,
    td_only_scale: float = 0.15,
) -> dict[str, Any]:
    """Load merged open frequency priors strictly excluding any benchmark corpus."""
    td_all: dict[str, int] = {}
    td_words: dict[str, int] = {}
    td_chars: dict[str, int] = {}
    td_total = 0
    with typeduck_essay_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            ps = ln.strip().split("\t")
            if len(ps) < 2:
                continue
            w0 = ps[0].strip()
            try:
                f = int(float(ps[1]))
            except ValueError:
                continue
            if f <= 0:
                continue
            td_total += f
            w = normalize_modern_trad(w0)
            td_all[w] = td_all.get(w, 0) + f
            if w0 != w:
                td_all[w0] = max(td_all.get(w0, 0), f)
            if len(w) == 1:
                td_chars[w] = td_chars.get(w, 0) + f
            elif is_clean_trad_word(w, max_len):
                td_words[w] = td_words.get(w, 0) + f

    es_words: dict[str, int] = {}
    es_chars: dict[str, int] = {}
    es_total = 0
    if rime_essay_path.is_file():
        with rime_essay_path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                ps = ln.strip().split("\t")
                if len(ps) < 2:
                    continue
                w0 = ps[0].strip()
                try:
                    f = int(float(ps[1]))
                except ValueError:
                    continue
                if f <= 0:
                    continue
                es_total += f
                w = normalize_modern_trad(w0)
                if len(w) == 1:
                    es_chars[w] = es_chars.get(w, 0) + f
                elif is_clean_trad_word(w, max_len):
                    es_words[w] = es_words.get(w, 0) + f

    td_total = max(1, td_total)
    es_total = max(1, es_total)

    all_w = set(td_words) | set(es_words)
    word_pool: list[tuple[str, float]] = []
    for w in all_w:
        ft = td_words.get(w, 0)
        fe = es_words.get(w, 0)
        pt = (ft / td_total * 1e6) if ft > 0 else 0.0
        pe = (fe / es_total * 1e6) if fe > 0 else 0.0
        if pt > 0 and pe > 0:
            p = td_weight * pt + es_weight * pe
        elif pe > 0:
            p = pe
        else:
            if ft < td_only_min_cnt:
                continue
            p = td_only_scale * pt
        word_pool.append((w, p))
    word_pool.sort(key=lambda kv: (-kv[1], kv[0]))

    all_c = set(td_chars) | set(es_chars)
    char_ppm: dict[str, float] = {}
    for ch in all_c:
        if not is_pure_trad_char(ch):
            continue
        pt = td_chars.get(ch, 0) / td_total * 1e6
        pe = es_chars.get(ch, 0) / es_total * 1e6
        char_ppm[ch] = (0.4 * pt + 0.6 * pe) if (pt > 0 and pe > 0) else (pe or pt)

    cp_uni: dict[str, int] = {}
    hakka_words: list[tuple[str, float]] = []
    with corpus_priors_path.open("r", encoding="utf-8") as fh:
        hdr = fh.readline().strip().split("\t")
        len_idx = hdr.index("len")
        df_idx = hdr.index("source_df")
        ppm_idx = hdr.index("balanced_ppm")
        for ln in fh:
            ps = ln.strip().split("\t")
            if len(ps) <= ppm_idx:
                continue
            tok = ps[0].strip()
            try:
                L = int(ps[len_idx])
                df = int(ps[df_idx])
                ppm = float(ps[ppm_idx])
            except ValueError:
                continue
            if L == 1:
                cp_uni[tok] = max(cp_uni.get(tok, 0), int(round(ppm * 100.0)))
            elif 2 <= L <= max_len and df >= hakka_min_df and all(
                is_han_char(ch) and ch not in STRICT_SIMP_ONLY and ch not in ("□", "…")
                for ch in tok
            ):
                if _S2T is None or _S2T.convert(tok.replace("台", "臺").replace("布", "佈")) == tok.replace("台", "臺").replace("布", "佈"):
                    hakka_words.append((tok, ppm))
    hakka_words.sort(key=lambda kv: (-kv[1], kv[0]))

    return {
        "td_all": td_all,
        "td_chars": td_chars,
        "cp_uni": cp_uni,
        "word_pool": word_pool,
        "char_ppm": char_ppm,
        "hakka_words": hakka_words,
        "es_words": es_words,
    }


def _strip_tone(code: str) -> str:
    return re.sub(r"[0-8]$", "", code)


def _strip_tone_phrase(code: str) -> str:
    return " ".join(_strip_tone(tok) for tok in code.split())


def _valid_toned_syl(
    syl: str,
    allowed_tones: set[str],
    slug: str,
    pyhakka_mod: Any,
    *,
    allow_neutral_tone: bool = False,
) -> bool:
    if not _SYL_RE.fullmatch(syl):
        return False
    tones_ok = (allowed_tones | {"0"}) if allow_neutral_tone else allowed_tones
    if syl[-1] not in tones_ok:
        return False
    if pyhakka_mod is not None:
        raw_syl = ("'iu" + syl[3:]) if syl.startswith("iiu") else syl
        if not pyhakka_mod.validate_syllable(raw_syl, scheme=pyhakka_mod.DEFAULT_SCHEME, dialect=slug).valid:
            return False
    return True


def _pick_ge_code(allowed_tones: set[str], slug: str, pyhakka_mod: Any) -> str:
    for cand in ("ge5", "ge6", "ge3", "ge1", "ge2", "gei5", "go5"):
        if _valid_toned_syl(cand, allowed_tones, slug, pyhakka_mod):
            return cand
    return "ge5"


def apply_v030_dialect_upgrade(
    dialect: Mapping[str, Any],
    core_entries: Sequence[tuple[str, str, int]],
    common_entries: Sequence[tuple[str, str, int]],
    frag_entries: Sequence[tuple[str, str, int]],
    *,
    resources: Mapping[str, Any],
    tshetuinh_map: Mapping[str, Sequence[str]],
    wenbai_rules: Sequence[Any],
    variant_pairs: Sequence[Any],
    colloquial_readings: Sequence[Any] = (),
    top_k: int = 180_000,
    max_len: int = 5,
    beta: float = 0.65,
    sup_alpha: float = 1.05,
    word_scale_power: float = 1.22,
    min_word_wt: int = 5,
    max_word_wt: int = 450_000,
    core_word_floor: int = 35_000,
    borrow_discount: float = 0.15,
    char_boost: float = 0.55,
    huiyang_floor_mult: float = 0.015,
    pyhakka_mod: Any = None,
) -> tuple[
    dict[tuple[str, str], int],
    dict[tuple[str, str], int],
    dict[tuple[str, str], int],
    dict[tuple[str, str], int],
    dict[str, Any],
]:
    """Upgrade one dialect to v0.3.0 strictly preserving L1 fieldwork headword purity."""
    sid = str(dialect["id"])
    slug = str(dialect["slug"])
    allowed_tones = {str(t) for t in dialect["tones"]}
    banned = BANNED_GLYPHS_BY_DIALECT.get(sid, frozenset())

    td_all: dict[str, int] = resources["td_all"]
    td_chars: dict[str, int] = resources["td_chars"]
    cp_uni: dict[str, int] = resources["cp_uni"]
    word_pool: list[tuple[str, float]] = resources["word_pool"]
    char_ppm: dict[str, float] = resources["char_ppm"]
    hakka_words: list[tuple[str, float]] = resources["hakka_words"]

    core_cw: dict[tuple[str, str], int] = {(w, c): wt for w, c, wt in core_entries if len(w) == 1}
    core_ww: dict[tuple[str, str], int] = {(w, c): wt for w, c, wt in core_entries if len(w) > 1}
    frag_w: dict[tuple[str, str], int] = {(w, c): wt for w, c, wt in frag_entries}

    # --- L1 weight calibration (ZERO headword additions or deletions!) ---
    wp_ppm: dict[str, float] = dict(word_pool[: max(top_k, 240_000)])
    floor_discounted = 0
    if sid == "hakka_huiyang":
        for (w, code), wt in list(core_ww.items()):
            if 1500 <= wt <= 1750 and td_all.get(w, 0) < 10_000 and wp_ppm.get(w, 0.0) < 2.0:
                core_ww[(w, code)] = max(1, int(round(wt * huiyang_floor_mult)))
                floor_discounted += 1

    # Single-char empirical-Bayes log-blend on non-protected L1 characters.
    if beta > 0.0:
        td_sum = max(1.0, float(sum(td_chars.values())))
        cp_sum = max(1.0, float(sum(cp_uni.values())))
        l1_sum = max(1.0, float(sum(core_cw.values())))
        by_ch: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for (ch, code), wt in core_cw.items():
            by_ch[ch].append((code, wt))
        for ch, items in by_ch.items():
            if ch in PROTECTED_HAKKA_CHARS:
                continue
            td_f = td_chars.get(ch, 0) / td_sum
            cp_f = cp_uni.get(ch, 0) / cp_sum
            if td_f <= 0 and cp_f <= 0:
                continue
            prior_f = (0.7 * td_f + 0.3 * cp_f) if (td_f > 0 and cp_f > 0) else (td_f or cp_f)
            prior_w = max(50.0, prior_f * l1_sum * 0.65)
            max_w = max(w for _, w in items)
            if max_w <= 0:
                continue
            new_max = math.exp((1.0 - beta) * math.log(max(1.0, max_w)) + beta * math.log(prior_w))
            scale = new_max / max_w
            for code, wt in items:
                core_cw[(ch, code)] = max(1, int(round(wt * scale)))

    # Protect modern Traditional standard > Kangxi variant & `臺 >= 1.15 * 台` on existing L1 codes.
    for old_ch, std_ch in KANGXI_TO_MODERN_TRAD:
        old_codes = {c: w for (t, c), w in list(core_cw.items()) if t == old_ch}
        for c, ow in old_codes.items():
            sw = core_cw.get((std_ch, c), 0)
            if (std_ch, c) in core_cw and ow >= sw:
                core_cw[(std_ch, c)] = int(ow * 1.15)
                core_cw[(old_ch, c)] = max(1, int(ow * 0.55))
    for c in [code for (t, code) in core_cw if t == "台"]:
        if ("臺", c) in core_cw and core_cw[("臺", c)] <= core_cw[("台", c)]:
            core_cw[("臺", c)] = int(core_cw[("台", c)] * 1.15)

    # Preserve dialect-specific validator #1 ranking guarantees inside L1.
    if sid == "hakka_huiyang":
        for ch, target_tl in (("係", "he"), ("唔", "m"), ("佢", "gi"), ("食", "sid"), ("人", "ngin")):
            cand = [(c, w) for (t, c), w in core_cw.items() if t == ch and _strip_tone(c) == target_tl]
            if not cand:
                continue
            best_c, best_w = max(cand, key=lambda kv: kv[1])
            rival_max = max(
                (w for (t, c), w in core_cw.items() if t != ch and _strip_tone(c) == target_tl),
                default=0,
            )
            if best_w <= rival_max:
                core_cw[(ch, best_c)] = rival_max + 1000
        # Ensure `日頭 ngid7 teu2` cohesion holds over single-char split.
        for phrase, pcode in (("食飯", "sid8 fan5"), ("日頭", "ngid7 teu2"), ("唔係", "m1 he5")):
            if (phrase, pcode) in core_ww:
                cws = [core_cw.get((ch, sc), 0) for ch, sc in zip(phrase, pcode.split())]
                if all(cws):
                    min_pw = int(math.ceil(math.prod(cws) / LIBRIME_TARGET_WEIGHT * 1.5)) + 10
                    if core_ww[(phrase, pcode)] <= min_pw:
                        core_ww[(phrase, pcode)] = min_pw

    # --- L2 (`*_common.dict.yaml`) construction ---
    comm_cw: dict[tuple[str, str], int] = {}
    comm_ww: dict[tuple[str, str], int] = {}
    existing_l1_pairs = set(core_cw) | set(core_ww) | set(frag_w)

    # Keep existing valid L2 entries (deduped against L1/L3).
    for w, c, wt in common_entries:
        if (w, c) in existing_l1_pairs or w in banned:
            continue
        if any(ch in STRICT_SIMP_ONLY or ch in ("□", "…") for ch in w):
            continue
        if not all(
            _valid_toned_syl(s, allowed_tones, slug, pyhakka_mod, allow_neutral_tone=True)
            for s in c.split()
        ):
            continue
        if len(w) == 1:
            if wt > comm_cw.get((w, c), 0):
                comm_cw[(w, c)] = wt
        else:
            if wt > comm_ww.get((w, c), 0):
                comm_ww[(w, c)] = wt

    # 1. Orthodox Hakka particle `个` in L2 (never mutates L1).
    ge_code = _pick_ge_code(allowed_tones, slug, pyhakka_mod)
    if ("个", ge_code) not in core_cw:
        go_w = max((wt for (ch, _), wt in core_cw.items() if ch == "個"), default=60_000)
        ge_rival = max(
            (wt for (ch, c), wt in core_cw.items() if ch == "嘅" and _strip_tone(c) == _strip_tone(ge_code)),
            default=0,
        )
        ge_wt = max(go_w * 4, ge_rival + 1 if sid == "hakka_hk" else 0, 500_000)
        comm_cw[("个", ge_code)] = max(comm_cw.get(("个", ge_code), 0), ge_wt)

    # 2. Pure-Traditional missing characters from Hakka-TshetUinh (L2 only, pyhakka-validated).
    existing_chars = {ch for (ch, _) in core_cw} | {ch for (ch, _) in comm_cw}
    added_chars = 0
    for ch in sorted(tshetuinh_map):
        if ch in existing_chars or ch in banned or not is_pure_trad_char(ch):
            continue
        valid_rs = [r for r in tshetuinh_map[ch] if _valid_toned_syl(r, allowed_tones, slug, pyhakka_mod)]
        if not valid_rs:
            continue
        r0 = valid_rs[0]
        ppm = char_ppm.get(ch, 0.05)
        wt = max(10, min(50_000, int(round(max(0.2, ppm) * 20.0))))
        if (ch, r0) not in core_cw:
            comm_cw[(ch, r0)] = wt
            existing_chars.add(ch)
            added_chars += 1

    if sid == "hakka_meixian":
        for q in ("ng", "ngi"):
            cand = [(c, w) for (t, c), w in core_cw.items() if t == "㚢" and _strip_tone(c) == q]
            if not cand:
                continue
            best_c, best_w = max(cand, key=lambda kv: kv[1])
            rival_max = max(
                (w for (t, c), w in core_cw.items() if t != "㚢" and _strip_tone(c) == q),
                default=0,
            )
            if best_w <= rival_max:
                core_cw[("㚢", best_c)] = rival_max + 1000
    # Ensure `𠊎` stays #1 for `ngai` inside L1 across all dialects.
    ngai_cands = [(c, w) for (t, c), w in core_cw.items() if t == "𠊎" and _strip_tone(c) == "ngai"]
    if ngai_cands:
        best_c, best_w = max(ngai_cands, key=lambda kv: kv[1])
        rival_max = max(
            (w for (t, c), w in core_cw.items() if t != "𠊎" and _strip_tone(c) == "ngai"),
            default=0,
        )
        if best_w <= rival_max:
            core_cw[("𠊎", best_c)] = rival_max + 1000
    ngai_max = max((wt for (t, c), wt in core_cw.items() if t == "𠊎" and _strip_tone(c) == "ngai"), default=0)
    if ngai_max > 0:
        for (t, c), wt in list(comm_cw.items()):
            if t != "𠊎" and _strip_tone(c) == "ngai" and wt >= ngai_max:
                comm_cw[(t, c)] = max(1, ngai_max - 1)
    if sid == "hakka_meixian":
        for q in ("ng", "ngi"):
            n_max = max((wt for (t, c), wt in core_cw.items() if t == "㚢" and _strip_tone(c) == q), default=0)
            if n_max > 0:
                for (t, c), wt in list(comm_cw.items()):
                    if t != "㚢" and _strip_tone(c) == q and wt >= n_max:
                        comm_cw[(t, c)] = max(1, n_max - 1)

    # Build combined toned char table for L2 word G2P (preferring L1 readings over L2).
    combined_cw: dict[str, list[tuple[str, int]]] = defaultdict(list)
    seen_ch_code: set[tuple[str, str]] = set()
    for (ch, code), wt in core_cw.items():
        combined_cw[ch].append((code, wt))
        seen_ch_code.add((ch, code))
    for (ch, code), wt in comm_cw.items():
        if (ch, code) not in seen_ch_code:
            combined_cw[ch].append((code, wt))
    top_ch: dict[str, str] = {}
    all_ch_codes: dict[str, list[str]] = {}
    for ch, items in combined_cw.items():
        items.sort(key=lambda kv: (-kv[1], kv[0]))
        top_ch[ch] = items[0][0]
        all_ch_codes[ch] = [c for c, _ in items]

    # Index wenbai rules for this dialect.
    wb_by_ch: dict[str, Any] = {r.char: r for r in wenbai_rules if r.dialect_id == sid}

    def g2p_word(word: str) -> str | None:
        syls: list[str] = []
        for ch in word:
            rule = wb_by_ch.get(ch)
            if rule is not None and word not in rule.exclude_words:
                matched = next(
                    (c for c in all_ch_codes.get(ch, ()) if _strip_tone(c) in rule.wen_prefixes),
                    None,
                )
                if matched:
                    syls.append(matched)
                    continue
            c0 = top_ch.get(ch)
            if not c0:
                return None
            syls.append(c0)
        return " ".join(syls) if len(syls) == len(word) else None

    l1_words_set = {w for (w, _) in core_ww}
    l3_words_set = {w for (w, _) in frag_w}
    existing_l2_words = {w for (w, _) in comm_ww}
    all_present_words = l1_words_set | l3_words_set | existing_l2_words

    # 3. Pan-Hakka core functional expressions (L2 only, floor = 20,000).
    added_core = 0
    for wd in PAN_HAKKA_CORE_WORDS:
        if wd in banned:
            continue
        code = g2p_word(wd)
        if not code:
            continue
        if (wd, code) in core_ww:
            if core_ww[(wd, code)] < core_word_floor:
                core_ww[(wd, code)] = core_word_floor
            continue
        if (wd, code) in frag_w:
            continue
        if wd in l1_words_set:
            continue
        cur = comm_ww.get((wd, code), 0)
        if cur < core_word_floor:
            comm_ww[(wd, code)] = core_word_floor
            if wd not in all_present_words:
                added_core += 1
                all_present_words.add(wd)

    # 4. Expanded word-level Traditional Pan-Sinitic words (`top_k` cap).
    added_open = 0
    for w, ppm in word_pool:
        if added_open >= top_k:
            break
        if len(w) > max_len or w in banned:
            continue
        code = g2p_word(w)
        if not code:
            continue
        raw_wt = (max(0.01, ppm) ** word_scale_power) * sup_alpha * 100.0
        wt = max(min_word_wt, min(max_word_wt, int(round(raw_wt))))
        if (w, code) in core_ww or (w, code) in frag_w:
            if (w, code) in core_ww and core_ww[(w, code)] < wt:
                core_ww[(w, code)] = wt
            if (w, code) in frag_w and frag_w[(w, code)] < wt:
                frag_w[(w, code)] = wt
            continue
        if w in existing_l2_words:
            if comm_ww.get((w, code), 0) < wt:
                comm_ww[(w, code)] = wt
            continue
        if w in l1_words_set:
            continue
        comm_ww[(w, code)] = wt
        existing_l2_words.add(w)
        all_present_words.add(w)
        added_open += 1

    # 5. Authentic Pan-Hakka multi-char words from corpus_priors.tsv (`df >= 2`).
    added_hakka = 0
    for w, ppm in hakka_words:
        if len(w) > max_len or w in banned:
            continue
        code = g2p_word(w)
        if not code:
            continue
        wt = max(250, min(600_000, int(round(max(0.5, ppm) * 180.0))))
        if (w, code) in core_ww or (w, code) in frag_w:
            if (w, code) in core_ww and core_ww[(w, code)] < wt:
                core_ww[(w, code)] = wt
            if (w, code) in frag_w and frag_w[(w, code)] < wt:
                frag_w[(w, code)] = wt
            continue
        if w in existing_l2_words:
            if comm_ww.get((w, code), 0) < wt:
                comm_ww[(w, code)] = wt
            continue
        if w in l1_words_set:
            continue
        comm_ww[(w, code)] = wt
        existing_l2_words.add(w)
        all_present_words.add(w)
        added_hakka += 1

    # Boost any core expression sitting below floor in L2.
    core_set = set(PAN_HAKKA_CORE_WORDS)
    for (w, c), wt in list(comm_ww.items()):
        if w in core_set and wt < core_word_floor:
            comm_ww[(w, c)] = core_word_floor

    # 6. Idempotently re-apply Layer-2 wenbai, variant-borrow & colloquial tables.
    comm_list = [(w, c, wt) for (w, c), wt in {**comm_cw, **comm_ww}.items()]
    updated_comm, wb_audit = apply_wenbai_to_common(sid, core_cw, comm_list, wenbai_rules)
    borrowed = build_borrowed_variant_entries(
        core_cw, updated_comm, variant_pairs, discount=borrow_discount
    )
    colloquial_raw = build_colloquial_entries(
        sid, core_cw, updated_comm + borrowed, colloquial_readings
    )
    colloquial_added = [
        (w, c, wt)
        for w, c, wt in colloquial_raw
        if _valid_toned_syl(c, allowed_tones, slug, pyhakka_mod, allow_neutral_tone=True)
    ]
    comm_merged: dict[tuple[str, str], int] = {}
    for w, c, wt in updated_comm + borrowed + colloquial_added:
        if (w, c) in existing_l1_pairs or w in banned:
            continue
        if wt > comm_merged.get((w, c), 0):
            comm_merged[(w, c)] = wt

    # 7. Universal L1 same-word weight lift across tone/reading mismatches (ZERO L1 headword additions!).
    l1_by_w: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (w, code), wt in core_ww.items():
        l1_by_w[w].append((code, wt))
    l1_tone_lifted = 0
    for w, items in l1_by_w.items():
        ppm = wp_ppm.get(w, 0.0)
        if ppm <= 0.0:
            continue
        target_wt = max(
            min_word_wt,
            min(max_word_wt, int(round((max(0.01, ppm) ** word_scale_power) * sup_alpha * 100.0))),
        )
        best_c, best_w = max(items, key=lambda kv: kv[1])
        if best_w < target_wt:
            core_ww[(w, best_c)] = target_wt
            l1_tone_lifted += 1

    # 8. Universal Kangxi / `部份` demotion across ALL layers (`core_cw`, `core_ww`, `comm_merged`, `frag_w`).
    all_maps = [core_cw, core_ww, comm_merged, frag_w]
    kx_demoted = 0
    for d_map in all_maps:
        for (w, c), wt in list(d_map.items()):
            w_std = normalize_modern_trad(w)
            if w_std == w:
                continue
            c_tl = _strip_tone_phrase(c)
            std_w = max(
                (
                    wt2
                    for d2 in all_maps
                    for (w2, c2), wt2 in d2.items()
                    if w2 == w_std and _strip_tone_phrase(c2) == c_tl
                ),
                default=0,
            )
            if std_w > 0:
                if wt >= std_w:
                    target_std = int(wt * 1.15)
                    for d2 in all_maps:
                        for (w2, c2), wt2 in list(d2.items()):
                            if w2 == w_std and _strip_tone_phrase(c2) == c_tl:
                                d2[(w2, c2)] = max(wt2, target_std)
                d_map[(w, c)] = max(1, int(wt * 0.20))
                kx_demoted += 1

    # 9. Uniform single-char scaling (`char_boost`) before final W = 1e8 rescaling.
    if char_boost != 1.0:
        for k in list(core_cw):
            core_cw[k] = max(1, int(round(core_cw[k] * char_boost)))
        for k in list(comm_merged):
            if len(k[0]) == 1:
                comm_merged[k] = max(1, int(round(comm_merged[k] * char_boost)))

    # Re-enforce validator #1 ranking guarantees after scaling/demotion.
    if sid == "hakka_huiyang":
        for ch, target_tl in (("係", "he"), ("唔", "m"), ("佢", "gi"), ("食", "sid"), ("人", "ngin")):
            cand = [(c, w) for (t, c), w in core_cw.items() if t == ch and _strip_tone(c) == target_tl]
            if not cand:
                continue
            best_c, best_w = max(cand, key=lambda kv: kv[1])
            rival_max = max(
                (w for (t, c), w in core_cw.items() if t != ch and _strip_tone(c) == target_tl),
                default=0,
            )
            if best_w <= rival_max:
                core_cw[(ch, best_c)] = rival_max + 1000
    for q_ch, q_tls in (("𠊎", ("ngai",)), ("㚢", ("ng", "ngi") if sid == "hakka_meixian" else ())):
        for q in q_tls:
            cand = [(c, w) for (t, c), w in core_cw.items() if t == q_ch and _strip_tone(c) == q]
            if not cand:
                continue
            best_c, best_w = max(cand, key=lambda kv: kv[1])
            rival_max = max(
                (w for (t, c), w in core_cw.items() if t != q_ch and _strip_tone(c) == q),
                default=0,
            )
            if best_w <= rival_max:
                core_cw[(q_ch, best_c)] = rival_max + 1000
                best_w = rival_max + 1000
            for (t, c), wt in list(comm_merged.items()):
                if t != q_ch and _strip_tone(c) == q and wt >= best_w:
                    comm_merged[(t, c)] = max(1, best_w - 1)
    for c in [code for (t, code) in core_cw if t == "台"]:
        if ("臺", c) in core_cw and core_cw[("臺", c)] <= core_cw[("台", c)]:
            core_cw[("臺", c)] = int(core_cw[("台", c)] * 1.15)

    # 10. Rescale combined `(core, common, frag)` strictly to librime W = 1e8.
    c_s, w_s, m_s, f_s = rescale_weights_to_librime(
        core_cw, core_ww, comm_merged, frag_w, target_total=LIBRIME_TARGET_WEIGHT
    )

    if sid == "hakka_huiyang":
        for phrase, pcode in (("食飯", "sid8 fan5"), ("日頭", "ngid7 teu2"), ("唔係", "m1 he5")):
            if (phrase, pcode) in w_s:
                cws = [c_s.get((ch, sc), 0) for ch, sc in zip(phrase, pcode.split())]
                if all(cws):
                    min_pw = int(math.ceil(math.prod(cws) / LIBRIME_TARGET_WEIGHT * 1.5)) + 10
                    if w_s[(phrase, pcode)] <= min_pw:
                        w_s[(phrase, pcode)] = min_pw

    stats = {
        "core_chars": len(c_s),
        "core_words": len(w_s),
        "common_entries": len(m_s),
        "frag_entries": len(f_s),
        "floor_discounted": floor_discounted,
        "l1_tone_lifted": l1_tone_lifted,
        "kx_demoted": kx_demoted,
        "added_tshetuinh_chars": added_chars,
        "added_core_words": added_core,
        "added_open_words": added_open,
        "added_hakka_words": added_hakka,
        "wenbai_rewritten": sum(1 for a in wb_audit if a["status"] == "rewritten"),
        "borrowed_entries": len(borrowed),
        "colloquial_entries": len(colloquial_added),
        "ge_code": ge_code,
        "total_weight": sum(c_s.values()) + sum(w_s.values()) + sum(m_s.values()) + sum(f_s.values()),
    }
    return c_s, w_s, m_s, f_s, stats
