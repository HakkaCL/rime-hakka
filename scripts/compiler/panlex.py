"""MC-Pivot modern-word supplement (`*_common.dict.yaml`) & Layer-2 refinement helpers.

Includes:
  - Dialect orthographic variant bridge (`build_dialect_char_normalizer`,
    `normalize_word_for_dialect`).
  - Anti-Cantonese-exclusive & anti-Mandarin-hijack filters.
  - 3-stage Middle-Chinese + tone-class Hakka G2P (`g2p_char_with_mc_pivot`) and
    full `build_pansinitic_supplement` / `merge_supplement_weights`.
  - Layer-2 Traditional variant borrowing (`load_variant_borrow`,
    `build_borrowed_variant_entries`) and dialect-closed literary reading
    refinement (`WenbaiRule`, `load_wenbai_rules`, `apply_wenbai_to_common`).
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .upstream import CharRecord, HANZI_RE, WordRecord
from .weights import Step2Resources

_JYUT_TONE_RE = re.compile(r"([1-6])$")
_HAKKA_TONE_RE = re.compile(r"([0-8])$")
_JYUT_RU_CODA_RE = re.compile(r"[ptk][136]$")


def _tless(syl: str) -> str:
    return _HAKKA_TONE_RE.sub("", syl)


def _yue_tless(syl: str) -> str:
    return _JYUT_TONE_RE.sub("", syl)


def _yue_relax(syl: str) -> str:
    s = _yue_tless(syl).replace("aa", "a")
    if s.endswith("ou"):
        s = s[:-2] + "o"
    return s


def _yue_tone_class(syl: str) -> str | None:
    if _JYUT_RU_CODA_RE.search(syl):
        return "ru"
    m = _JYUT_TONE_RE.search(syl)
    if not m:
        return None
    t = m.group(1)
    if t == "1":
        return "yin_ping"
    if t == "4":
        return "yang_ping"
    if t in ("2", "5"):
        return "shang"
    if t in ("3", "6"):
        return "qu"
    return None


def _hakka_tone_class(code: str) -> str | None:
    m = re.search(r"([1-8])$", code)
    if not m:
        return None
    t = m.group(1)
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


def _is_secondary_note(note: str) -> bool:
    return any(tok in note for tok in ("又讀", "又音", "另讀", "或讀", "異讀", "舊讀"))


def _clampi(val: float, lo: int, hi: int) -> int:
    if val <= lo:
        return lo
    if val >= hi:
        return hi
    return int(round(val))


def tless_phrase(code: str) -> str:
    """Strip H++ tone digits from every syllable in a multi-syllable code."""
    return " ".join(_tless(s) for s in code.split())


# ---------------------------------------------------------------------------
# 1. Orthographic Variant Bridge
# ---------------------------------------------------------------------------
UNCONDITIONAL_CHAR_MAP: dict[str, str] = {
    "吿": "告",
    "靑": "青",
    "敎": "教",
    "眞": "真",
    "説": "說",
    "啓": "啟",
    "衞": "衛",
    "温": "溫",
    "黄": "黃",
    "户": "戶",
    "録": "錄",
    "絶": "絕",
    "緑": "綠",
    "卽": "即",
    "旣": "既",
}

FALLBACK_VARIANT_PAIRS: tuple[tuple[str, str], ...] = (
    ("為", "爲"), ("爲", "為"), ("裡", "裏"), ("裏", "裡"),
    ("眾", "衆"), ("衆", "眾"), ("群", "羣"), ("羣", "群"),
    ("峰", "峯"), ("峯", "峰"), ("啟", "啓"), ("啓", "啟"),
    ("台", "臺"), ("臺", "台"), ("沉", "沈"), ("注", "註"),
    ("註", "注"), ("著", "着"), ("着", "著"), ("麵", "麪"),
    ("線", "綫"), ("體", "躰"), ("煙", "菸"), ("才", "纔"),
    ("匯", "彙"), ("佔", "占"), ("夠", "够"), ("說", "説"),
    ("真", "眞"), ("教", "敎"), ("衛", "衞"), ("溫", "温"),
    ("黃", "黄"), ("戶", "户"), ("錄", "録"), ("絕", "絶"),
    ("綠", "緑"), ("即", "卽"), ("既", "旣"), ("間", "閒"),
)

PREFER_IF_PRESENT: tuple[tuple[str, str], ...] = (("裡", "裏"),)

MC_CHAR_ALIAS: dict[str, str] = {
    "間": "閒", "為": "爲", "裡": "裏", "眾": "衆", "群": "羣",
    "峰": "峯", "台": "臺", "告": "告", "吿": "告", "啟": "啓",
    "著": "著", "着": "著",
}


def build_dialect_char_normalizer(by_char: Mapping[str, Sequence[Any]]) -> dict[str, str]:
    """Build `char -> dialect_char` map normalizing external Traditional variants."""
    cmap: dict[str, str] = {}
    for src, dst in UNCONDITIONAL_CHAR_MAP.items():
        if dst in by_char:
            cmap[src] = dst
        elif src in by_char:
            cmap[src] = src
    for src, dst in PREFER_IF_PRESENT:
        if dst in by_char:
            cmap[src] = dst
    for src, dst in FALLBACK_VARIANT_PAIRS:
        if src not in by_char and src not in cmap and dst in by_char:
            cmap[src] = dst
    return cmap


def normalize_word_for_dialect(word: str, cmap: Mapping[str, str]) -> str:
    if not any(ch in cmap for ch in word):
        return word
    return "".join(cmap.get(ch, ch) for ch in word)


# ---------------------------------------------------------------------------
# 2. Anti-Cantonese-Exclusive & Anti-Mandarin-Hijack Filters
# ---------------------------------------------------------------------------
CANTONESE_ONLY_SINGLE: frozenset[str] = frozenset(
    {
        "喺", "啲", "哋", "咗", "嘅", "咩", "咁", "嚟", "睇", "咪",
        "嘢", "畀", "諗", "乜", "嗰", "啱", "嘥", "嬲", "冧", "搵",
        "攞", "冇", "佢", "唔", "仲", "呢", "吓", "喎", "㗎", "喇",
        "囉", "啫", "啩", "噃", "呀", "吖", "啊", "啦", "嘛",
    }
)

CANTONESE_ONLY_WORDS: frozenset[str] = frozenset(
    {
        "屋企", "邊度", "點解", "點知", "點樣", "幾時", "幾多", "淨係",
        "唔使", "唔該", "入面", "出面", "上面", "下面", "琴日", "聽日",
        "尋日", "晏晝", "朝早", "返工", "放工", "返學", "放學", "返屋企",
        "行街", "飲茶", "傾偈", "講嘢", "好似", "幾好", "好耐", "唔緊要",
        "冇計", "冇問題", "有排", "差唔多", "得閒", "唔得閒", "鍾意",
        "本港", "港人", "港府", "港幣", "港股", "港鐵", "港大", "港元",
        "港島", "特區", "特首", "泛民", "建制", "立法會", "區議會", "警隊",
    }
)

MANDARIN_STRICT_FUNC_CHARS: frozenset[str] = frozenset(
    {"的", "們", "什", "怎", "嗎", "呢", "吧", "啦", "咱", "俺", "啥", "哪", "誰", "這", "那"}
)

MANDARIN_SYNTAX_BLOCK_WORDS: frozenset[str] = frozenset(
    {
        "我是", "你是", "他是", "她是", "它是", "我們", "你們", "他們", "她們", "它們",
        "我也", "我都", "我就", "我會", "我要", "我想", "我說", "我看", "我去", "我來",
        "你說", "你看", "你要", "你想", "你會", "你去", "你來",
        "他說", "他看", "他要", "他想", "他會", "他去", "他來", "他也", "他都", "他就",
        "她說", "她看", "她要", "她想", "她會", "她去", "她來", "她也", "她都", "她就",
        "不是", "不會", "不能", "不要", "不知", "不知道", "不想", "不懂", "不用", "不行",
        "不好", "不敢", "不對", "不到", "不見", "不夠", "不肯", "不去", "不來", "不給",
        "不管", "不讓", "不配", "不準", "不算", "不許", "不怕", "不愛", "不吃", "不看",
        "不說", "不做", "不買", "不賣", "不問", "不聽", "不走", "不回", "不找", "不帶",
        "不放", "不開", "不關", "不打", "不拿", "不寫", "不讀", "不學", "不玩", "不睡",
        "不得", "不了", "不曾", "不大", "不多", "不少", "不久", "不高", "不小", "不遠",
        "沒有", "沒事", "沒用", "沒辦法", "沒人", "沒錢", "沒錯", "沒關係", "沒問題",
        "沒什麼", "沒想到", "沒法", "沒空", "沒去", "沒來", "沒看", "沒說",
        "沒吃", "沒做", "沒見", "沒聽", "沒買", "沒到", "沒開", "沒完", "沒了", "沒好",
        "也是", "都是", "就是", "還是", "只是", "正是", "或是", "既是", "便是", "算是",
        "更是", "總是", "真是", "說是", "很是", "卻是", "實是", "乃是", "確是", "本是",
        "是否", "是的", "是個", "是一", "是要", "是為", "是因", "是從", "是在", "是有",
        "是不是", "也就是", "應該是", "可能是", "其實是", "主要是", "特別是", "尤其是",
        "吃飯", "吃菜", "吃肉", "吃麵", "吃藥", "吃虧", "吃驚", "吃力", "吃苦", "吃香",
        "好吃", "難吃", "愛吃", "想吃", "去吃", "來吃", "吃了", "吃過", "吃不",
        "去了", "來了", "說了", "看了", "做了", "到了", "好了", "成了", "死了", "走了",
        "過了", "給了", "用了", "拿了", "買了", "開了", "關了", "打了", "寫了", "問了",
        "忘了", "哭了", "笑了", "累了", "餓了", "飽了", "醉了", "醒了", "病了", "痛了",
        "少了", "多了", "大了", "小了", "老了", "快了", "慢了", "晚了", "早了", "久了",
        "有了", "夠了", "對了", "錯了", "懂了", "算了", "罷了", "壞了", "破了",
        "太了", "極了", "得了", "不得了",
        "很好", "很多", "很大", "很小", "很長", "很短", "很高", "很低", "很快", "很慢",
        "很遠", "很近", "很忙", "很累", "很貴", "很便宜", "很重要", "很方便", "很容易",
        "很簡單", "很清楚", "很奇怪", "很開心", "很漂亮", "很厲害", "很不錯", "很不",
        "呵呵", "哈哈", "嘿嘿", "嘻嘻", "哇塞", "臥槽", "題主", "知乎", "樓主", "沙發",
    }
)

PAN_SINITIC_ALLOW_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "其他", "他人", "他鄉", "他日", "他國", "他處", "利他", "排他", "無他",
        "淹沒", "沉沒", "沈沒", "沒收", "出沒", "埋沒", "湮沒", "隱沒", "覆沒", "吞沒", "磨沒",
        "口吃",
    }
)

RIME_ESSAY_GLUE_CHARS: frozenset[str] = frozenset(
    "的了是在有和與就都也還把被讓給對從向往到去來着著過們這那我你他她它什怎嗎呢吧啊呀哦哈呵嗯喔哪誰其所某各每該此乎哉矣焉不沒無非未勿別莫又再更最很太真極挺蠻越並卻而但因若如雖既則即便乃之於以爲為一二三四五六七八九十兩幾多少些個種條件位名次年月日分秒點號樓層頁吃喝拿看說聽走做打買賣問找帶放開關寫讀玩睡坐站跑哭笑"
)


def is_clean_typeduck_pansinitic(
    raw_word: str,
    norm_word: str,
    *,
    allow_mandarin_pronoun_verbs: bool = False,
) -> bool:
    """Filter TypeDuck 2..3-char words to clean Pan-Sinitic compounds."""
    if not raw_word or not norm_word:
        return False
    if raw_word in CANTONESE_ONLY_WORDS or norm_word in CANTONESE_ONLY_WORDS:
        return False
    if raw_word in PAN_SINITIC_ALLOW_EXCEPTIONS or norm_word in PAN_SINITIC_ALLOW_EXCEPTIONS:
        return True
    if any(ch in CANTONESE_ONLY_SINGLE for ch in raw_word):
        return False
    if any(ch in MANDARIN_STRICT_FUNC_CHARS for ch in raw_word):
        return False
    if any(ch in ("他", "她", "它", "沒", "吃") for ch in raw_word):
        return False
    if raw_word in MANDARIN_SYNTAX_BLOCK_WORDS or norm_word in MANDARIN_SYNTAX_BLOCK_WORDS:
        return False
    if norm_word.endswith("了") and norm_word not in ("爲了", "為了", "除了", "明了", "明瞭"):
        return False
    if not allow_mandarin_pronoun_verbs:
        if norm_word[0] in ("我", "你") and norm_word not in ("我國", "我軍", "我方", "我輩", "你我"):
            return False
        if "是" in norm_word and norm_word not in (
            "但是", "可是", "於是", "是非", "是故", "自是", "凡是", "如是", "若非"
        ):
            return False
    return True


def is_clean_rime_essay_content_word(raw_word: str, norm_word: str) -> bool:
    """Strict filter for uncurated `rime-essay`-only modern 2-char content words."""
    if len(norm_word) != 2:
        return False
    if raw_word in CANTONESE_ONLY_WORDS or norm_word in CANTONESE_ONLY_WORDS:
        return False
    if raw_word in MANDARIN_SYNTAX_BLOCK_WORDS or norm_word in MANDARIN_SYNTAX_BLOCK_WORDS:
        return False
    if any(ch in CANTONESE_ONLY_SINGLE for ch in raw_word):
        return False
    if any(ch in RIME_ESSAY_GLUE_CHARS for ch in raw_word) or any(
        ch in RIME_ESSAY_GLUE_CHARS for ch in norm_word
    ):
        return False
    return True


# ---------------------------------------------------------------------------
# 3. Three-Stage MC-Pivot G2P & Pan-Sinitic Supplement Builder
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PanLexConfig:
    """Frozen production config for anti-hijack Pan-Sinitic modern words."""

    td_min_freq: int = 3_000
    td_max_len: int = 3
    td_top_k: int = 25_000
    use_rime_essay: bool = True
    rime_min_freq: int = 5_000
    rime_top_k: int = 6_000
    sup_alpha: float = 0.03
    rime_discount: float = 0.45
    native_cap_ratio: float = 0.70
    split_boost: float = 1.08
    split_boost_min_ppm: float = 180.0
    colloquial_cap_ppm: float = 180.0
    colloquial_cap_ratio: float = 0.20
    native_cap_min_ppm: float = 15.0
    native_cap_exclude_extra: bool = True


PROD_PANLEX_CFG = PanLexConfig()


@dataclass
class SupplementResult:
    entries: dict[tuple[str, str], int]
    raw_ppm: dict[tuple[str, str], float]
    source_tag: dict[tuple[str, str], str]
    g2p_stats: dict[str, int]
    n_td: int
    n_rime: int
    n_capped_native: int


def load_mc_pivot(path: Path) -> dict[str, Any]:
    """Load precomputed Middle Chinese pivot JSON table (when running `--mode full`)."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_frequency_essay(path: Path, *, min_freq: int = 1_000) -> dict[str, int]:
    """Load a tab-separated `<word>\\t<freq>` essay table (e.g. TypeDuck or Rime)."""
    out: dict[str, int] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw or "\t" not in raw:
            continue
        tok, freq_s = raw.split("\t", 1)
        try:
            freq = int(freq_s.strip())
        except ValueError:
            continue
        if freq >= min_freq and tok:
            out[tok] = freq
    return out


def g2p_char_with_mc_pivot(
    ch_orig: str,
    ch_dial: str,
    yue_syl: str | None,
    recs: Sequence[CharRecord],
    sid: str,
    res: Step2Resources,
    prior_char_w: Mapping[tuple[str, str], int],
) -> tuple[str, str]:
    """Disambiguate Hakka reading for `ch_dial` via 3-stage MC-Pivot + Tone-Class G2P."""
    if len(recs) == 1:
        return recs[0].code, "unique"

    amap = res.dialect_mc_align.get(sid, {})
    schema_keys = ("hakka_huiyang", "hakka_huiyang_1987") if sid == "hakka_huiyang" else (sid,)

    def _rank_key(r: CharRecord, regular_codes: set[str] | None = None) -> tuple[int, int, int, int]:
        reg_pen = 0 if (regular_codes and r.code in regular_codes) else 1
        sec_pen = 1 if _is_secondary_note(r.note) else 0
        pw = prior_char_w.get((ch_dial, r.code), 1)
        return (reg_pen, sec_pen, -pw, r.order_idx)

    if yue_syl:
        mcs = res.mc_chars.get(ch_orig) or res.mc_chars.get(ch_dial)
        if not mcs:
            alias = MC_CHAR_ALIAS.get(ch_orig) or MC_CHAR_ALIAS.get(ch_dial)
            if alias:
                mcs = res.mc_chars.get(alias)

        if mcs:
            matched_m = [m for m in mcs if m["yue"] == yue_syl]
            method = "mc_exact"
            if not matched_m:
                ym = _JYUT_TONE_RE.search(yue_syl)
                yt_num = ym.group(1) if ym else ""
                yr = _yue_relax(yue_syl)
                matched_m = [
                    m
                    for m in mcs
                    if _yue_relax(m["yue"]) == yr
                    and ((_JYUT_TONE_RE.search(m["yue"]).group(1) if _JYUT_TONE_RE.search(m["yue"]) else "") == yt_num)
                ]
                method = "mc_relax"
            if not matched_m:
                yt = _yue_tless(yue_syl)
                matched_m = [m for m in mcs if _yue_tless(m["yue"]) == yt]
                method = "mc_relax"

            if matched_m:
                pos_set = {m["pos"] for m in matched_m}
                aligned = [r for r in recs if amap.get((ch_dial, r.code), "NON_MC") in pos_set]
                if aligned:
                    reg_codes: set[str] = set()
                    for m in matched_m:
                        for sk in schema_keys:
                            hlist = m["hakka"].get(sk, ())
                            if hlist:
                                reg_codes.add(hlist[0])
                    aligned.sort(key=lambda r: _rank_key(r, reg_codes))
                    return aligned[0].code, method

        ytc = _yue_tone_class(yue_syl)
        if ytc is not None:
            tone_matched = [r for r in recs if _hakka_tone_class(r.code) == ytc]
            if not tone_matched and ytc in ("yin_ping", "yang_ping"):
                tone_matched = [
                    r for r in recs if _hakka_tone_class(r.code) in ("yin_ping", "yang_ping")
                ]
            if tone_matched:
                tone_matched.sort(key=lambda r: _rank_key(r, None))
                return tone_matched[0].code, "tone_class"

    ordered = sorted(
        recs,
        key=lambda r: (
            1 if _is_secondary_note(r.note) else 0,
            0 if amap.get((ch_dial, r.code), "NON_MC") != "NON_MC" else 1,
            -prior_char_w.get((ch_dial, r.code), 1),
            r.order_idx,
        ),
    )
    return ordered[0].code, "prior_fallback"


def build_pansinitic_supplement(
    *,
    sid: str,
    char_records: Sequence[CharRecord],
    word_records: Sequence[WordRecord],
    char_weights: Mapping[tuple[str, str], int],
    word_weights: Mapping[tuple[str, str], int],
    res: Step2Resources,
    cfg: PanLexConfig = PROD_PANLEX_CFG,
    existing_extra: Mapping[tuple[str, str], int] | None = None,
    rime_essay_path: Path | None = None,
) -> SupplementResult:
    """Generate dialect-adapted, MC-pivot-disambiguated Pan-Sinitic modern words."""
    by_char: dict[str, list[CharRecord]] = defaultdict(list)
    for r in char_records:
        by_char[r.char].append(r)

    cmap = build_dialect_char_normalizer(by_char)
    native_dict_words = {r.word for r in word_records}
    existing_words = set(native_dict_words)
    if existing_extra:
        for w, _c in existing_extra:
            existing_words.add(w)

    w_d = max(1.0, float(sum(char_weights.values()) + sum(word_weights.values())))
    min_nat_wt = cfg.native_cap_min_ppm * (w_d / 1e6)
    native_max_by_tless: dict[str, int] = defaultdict(int)
    for (w, c), wt in word_weights.items():
        if cfg.native_cap_exclude_extra and w not in native_dict_words:
            continue
        if min_nat_wt > 0.0 and wt < min_nat_wt:
            continue
        tl = tless_phrase(c)
        if wt > native_max_by_tless[tl]:
            native_max_by_tless[tl] = wt

    w_char_tot = float(sum(char_weights.values()))
    ppm_unit = max(1.0, w_char_tot / 1e6)

    char_max_w: dict[str, int] = defaultdict(int)
    syl_top1_w: dict[str, int] = defaultdict(int)
    for (ch, c), wt in char_weights.items():
        if wt > char_max_w[ch]:
            char_max_w[ch] = wt
        tl = _tless(c)
        if wt > syl_top1_w[tl]:
            syl_top1_w[tl] = wt

    td_total = max(1.0, float(res.td_word_total))
    td_cands: list[tuple[int, str, str]] = []
    seen_norm = set(existing_words)

    for raw_w, freq in res.td_essay.items():
        length = len(raw_w)
        if length < 2 or length > cfg.td_max_len or freq < cfg.td_min_freq:
            continue
        if raw_w not in res.td_word_readings:
            continue
        norm_w = normalize_word_for_dialect(raw_w, cmap)
        if norm_w in seen_norm:
            continue
        if not is_clean_typeduck_pansinitic(raw_w, norm_w):
            continue
        if any(ch not in by_char for ch in norm_w):
            continue
        td_cands.append((freq, raw_w, norm_w))

    td_cands.sort(reverse=True)
    g2p_stats: dict[str, int] = defaultdict(int)
    entries: dict[tuple[str, str], int] = {}
    raw_ppm: dict[tuple[str, str], float] = {}
    source_tag: dict[tuple[str, str], str] = {}
    n_td = 0
    n_rime = 0
    n_capped = 0

    def _calibrate_weight(norm_w: str, code: str, ext_ppm: float, discount: float = 1.0) -> int:
        nonlocal n_capped
        eff_ppm = ext_ppm if ext_ppm <= 100.0 else (100.0 + (ext_ppm - 100.0) ** 0.85)
        w = cfg.sup_alpha * discount * eff_ppm * ppm_unit
        tless_syls = [_tless(s) for s in code.split()]
        if len(tless_syls) == 2:
            top1_split = (syl_top1_w.get(tless_syls[0], 1) * syl_top1_w.get(tless_syls[1], 1)) / w_d
            if cfg.split_boost > 0.0 and ext_ppm >= cfg.split_boost_min_ppm:
                own_split = (char_max_w.get(norm_w[0], 1) * char_max_w.get(norm_w[1], 1)) / w_d
                w = max(w, max(own_split, top1_split) * cfg.split_boost)
            if cfg.colloquial_cap_ppm > 0.0 and ext_ppm < cfg.colloquial_cap_ppm and top1_split > 0.0:
                w = min(w, cfg.colloquial_cap_ratio * top1_split)
        nat_max = native_max_by_tless.get(" ".join(tless_syls), 0)
        if nat_max > 0:
            cap = cfg.native_cap_ratio * nat_max
            if w > cap:
                w = cap
                n_capped += 1
        return _clampi(w, 1, 2_000_000)

    for freq, raw_w, norm_w in td_cands[: cfg.td_top_k]:
        if norm_w in seen_norm:
            continue
        yue_syls = res.td_word_readings[raw_w].split()
        if len(yue_syls) != len(norm_w):
            continue
        hakka_syls: list[str] = []
        for ch_o, ch_d, ys in zip(raw_w, norm_w, yue_syls):
            code, mth = g2p_char_with_mc_pivot(ch_o, ch_d, ys, by_char[ch_d], sid, res, char_weights)
            hakka_syls.append(code)
            g2p_stats[mth] += 1
        code_str = " ".join(hakka_syls)
        ext_ppm = (freq / td_total) * 1e6
        wt = _calibrate_weight(norm_w, code_str, ext_ppm, discount=1.0)
        entries[(norm_w, code_str)] = wt
        raw_ppm[(norm_w, code_str)] = ext_ppm
        source_tag[(norm_w, code_str)] = "typeduck"
        seen_norm.add(norm_w)
        n_td += 1

    if cfg.use_rime_essay and rime_essay_path is not None and rime_essay_path.is_file():
        re_map = {
            w: fq
            for w, fq in load_frequency_essay(rime_essay_path, min_freq=cfg.rime_min_freq).items()
            if 2 <= len(w) <= 3 and all(HANZI_RE.match(c) for c in w)
        }
        re_total = max(1.0, float(sum(re_map.values())) * 2.5)
        re_cands: list[tuple[int, str, str]] = []
        for raw_w, freq in re_map.items():
            norm_w = normalize_word_for_dialect(raw_w, cmap)
            if norm_w in seen_norm or not is_clean_rime_essay_content_word(raw_w, norm_w):
                continue
            if any(ch not in by_char for ch in norm_w):
                continue
            re_cands.append((freq, raw_w, norm_w))
        re_cands.sort(reverse=True)

        for freq, raw_w, norm_w in re_cands[: cfg.rime_top_k]:
            if norm_w in seen_norm:
                continue
            yue_str = res.td_word_readings.get(raw_w) or res.td_word_readings.get(norm_w)
            yue_syls_opt: list[str | None] = (
                yue_str.split() if (yue_str and len(yue_str.split()) == len(norm_w)) else [None] * len(norm_w)
            )
            hakka_syls = []
            for ch_o, ch_d, ys in zip(raw_w, norm_w, yue_syls_opt):
                code, mth = g2p_char_with_mc_pivot(ch_o, ch_d, ys, by_char[ch_d], sid, res, char_weights)
                hakka_syls.append(code)
                g2p_stats[mth] += 1
            code_str = " ".join(hakka_syls)
            ext_ppm = (freq / re_total) * 1e6
            wt = _calibrate_weight(norm_w, code_str, ext_ppm, discount=cfg.rime_discount)
            entries[(norm_w, code_str)] = wt
            raw_ppm[(norm_w, code_str)] = ext_ppm
            source_tag[(norm_w, code_str)] = "rime_essay"
            seen_norm.add(norm_w)
            n_rime += 1

    return SupplementResult(
        entries=entries,
        raw_ppm=raw_ppm,
        source_tag=source_tag,
        g2p_stats=dict(g2p_stats),
        n_td=n_td,
        n_rime=n_rime,
        n_capped_native=n_capped,
    )


def merge_supplement_weights(
    word_weights: Mapping[tuple[str, str], int],
    sup: SupplementResult,
) -> dict[tuple[str, str], int]:
    """Non-destructively overlay supplemented Pan-Sinitic words onto `word_weights`."""
    ww = dict(word_weights)
    for key, wt in sup.entries.items():
        if key not in ww:
            ww[key] = wt
    return ww


def cap_modern_word_weight(
    *,
    word: str,
    code: str,
    raw_ppm: float,
    char_weights: Mapping[tuple[str, str], int],
    total_mass: int,
    cfg: PanLexConfig = PROD_PANLEX_CFG,
) -> int:
    """Compute anti-hijack integer weight for one modern Pan-Sinitic word."""
    base_w = max(1.0, total_mass * (raw_ppm * 1e-6) * cfg.sup_alpha)
    syls = code.split()
    if len(word) != len(syls):
        return max(1, int(round(base_w)))

    char_prod_log = 0.0
    for ch, syl in zip(word, syls):
        cw = char_weights.get((ch, syl), 1)
        char_prod_log += math.log(max(1.0, float(cw)) / max(1.0, float(total_mass)))
    split_equiv = total_mass * math.exp(char_prod_log)

    if raw_ppm >= cfg.split_boost_min_ppm:
        target = max(base_w, split_equiv * cfg.split_boost)
    elif raw_ppm < cfg.colloquial_cap_ppm:
        target = min(base_w, max(1.0, split_equiv * cfg.colloquial_cap_ratio))
    else:
        target = base_w
    return max(1, int(round(target)))


def filter_existing_common_entries(
    entries: Sequence[tuple[str, str, int]],
    allowed_chars: set[str],
    allowed_borrowed_chars: set[str] | None = None,
    allowed_colloquial_pairs: set[tuple[str, str]] | None = None,
) -> list[tuple[str, str, int]]:
    """Keep closed-vocabulary Traditional supplement entries and allowed borrowed/colloquial chars."""
    borrowed = allowed_borrowed_chars or set()
    colloquial = allowed_colloquial_pairs or set()
    return [
        (w, c, wt)
        for w, c, wt in entries
        if (len(w) > 1 and all(ch in allowed_chars for ch in w))
        or (len(w) == 1 and (w in borrowed or (w, c) in colloquial))
    ]


# ---------------------------------------------------------------------------
# 4. Layer-2 Traditional Variant Borrowing & Dialect-Closed Wenbai Refinement
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WenbaiRule:
    """Dialect-closed literary reading refinement rule for `*_common.dict.yaml`."""

    char: str
    dialect_id: str
    bai_prefixes: tuple[str, ...]
    wen_prefixes: tuple[str, ...]
    exclude_words: frozenset[str]
    note: str = ""


def load_variant_borrow(path: Path) -> list[tuple[str, str, str, str]]:
    """Load `upstream/variant_borrow.tsv` -> `(variant_char, source_char, kind, note)`."""
    pairs: list[tuple[str, str, str, str]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = raw.split("\t")
        if len(parts) < 2:
            raise ValueError(f"{path.name}:{lineno}: expected >=2 TAB columns, got {raw!r}")
        var_ch = parts[0].strip()
        src_ch = parts[1].strip()
        kind = parts[2].strip() if len(parts) >= 3 else ""
        note = parts[3].strip() if len(parts) >= 4 else ""
        if len(var_ch) != 1 or len(src_ch) != 1:
            raise ValueError(f"{path.name}:{lineno}: variant and source must be single chars: {raw!r}")
        pairs.append((var_ch, src_ch, kind, note))
    return pairs


def build_borrowed_variant_entries(
    core_char_weights: Mapping[tuple[str, str], int],
    existing_common_entries: Sequence[tuple[str, str, int]],
    variant_pairs: Sequence[tuple[str, str, str, str]],
    *,
    discount: float = 0.15,
) -> list[tuple[str, str, int]]:
    """Borrow Traditional-to-Traditional single-char variants absent from core dicts.

    Strict guards:
      - Never borrows a character already attested in the dialect's Layer-1 core table.
      - Never creates duplicate `(text, code)` entries already in `*_common.dict.yaml`.
      - Applies `discount` (`0.15`) so the borrowed variant strictly ranks below the
        native source character in single-syllable lookup.
    """
    core_chars = {ch for (ch, _code) in core_char_weights}
    by_src: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (ch, code), wt in core_char_weights.items():
        by_src[ch].append((code, int(wt)))
    occupied = {(w, c) for w, c, _wt in existing_common_entries}

    borrowed: list[tuple[str, str, int]] = []
    for var_ch, src_ch, _kind, _note in variant_pairs:
        if var_ch in core_chars or src_ch not in by_src:
            continue
        for code, src_wt in sorted(by_src[src_ch], key=lambda kv: (-kv[1], kv[0])):
            key = (var_ch, code)
            if key in occupied:
                continue
            occupied.add(key)
            borrowed.append((var_ch, code, max(1, int(round(src_wt * discount)))))
    return borrowed


def load_wenbai_rules(path: Path) -> list[WenbaiRule]:
    """Load `upstream/wenbai_literary.tsv` dialect-closed refinement rules."""
    rules: list[WenbaiRule] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = raw.split("\t")
        if len(parts) < 4:
            raise ValueError(f"{path.name}:{lineno}: expected >=4 TAB columns, got {raw!r}")
        ch = parts[0].strip()
        did = parts[1].strip()
        bai = tuple(x.strip() for x in parts[2].split(",") if x.strip())
        wen = tuple(x.strip() for x in parts[3].split(",") if x.strip())
        excl = frozenset(x.strip() for x in (parts[4].split(",") if len(parts) >= 5 else ()) if x.strip())
        note = parts[5].strip() if len(parts) >= 6 else ""
        if len(ch) != 1 or not did or not bai or not wen:
            raise ValueError(f"{path.name}:{lineno}: malformed wenbai rule: {raw!r}")
        rules.append(
            WenbaiRule(
                char=ch,
                dialect_id=did,
                bai_prefixes=bai,
                wen_prefixes=wen,
                exclude_words=excl,
                note=note,
            )
        )
    return rules


def apply_wenbai_to_common(
    dialect_id: str,
    core_char_weights: Mapping[tuple[str, str], int],
    common_entries: Sequence[tuple[str, str, int]],
    rules: Sequence[WenbaiRule],
) -> tuple[list[tuple[str, str, int]], list[dict[str, Any]]]:
    """Refine literary readings in `*_common.dict.yaml` under strict dialect-closed guards.

    A rule fires ONLY if:
      1. `rule.dialect_id == dialect_id`.
      2. The target dialect's Layer-1 core single-char table attests >=2 distinct
         toneless readings for `rule.char`, containing at least one matching
         `rule.bai_prefixes` and at least one matching `rule.wen_prefixes`.
      3. The target `*_common.dict.yaml` word is aligned (`len(word) == len(syls) >= 2`),
         is not in `rule.exclude_words`, and the rewritten `(word, new_code)` key
         does not collide with any existing entry (`occupied_keys`).
    """
    active_rules = [r for r in rules if r.dialect_id == dialect_id]
    if not active_rules:
        return list(common_entries), []

    core_by_char: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (ch, code), wt in core_char_weights.items():
        core_by_char[ch].append((code, int(wt)))

    # Validate dialect-closed guard and select canonical toned wen code per char
    validated: dict[str, list[tuple[WenbaiRule, str]]] = defaultdict(list)
    audit: list[dict[str, Any]] = []
    for r in active_rules:
        recs = core_by_char.get(r.char, [])
        tless_set = {_tless(c) for c, _w in recs}
        has_bai = any(tl in r.bai_prefixes for tl in tless_set)
        wen_cands = [(c, w) for c, w in recs if _tless(c) in r.wen_prefixes]
        if len(tless_set) < 2 or not has_bai or not wen_cands:
            audit.append(
                {
                    "status": "skipped_dialect_guard",
                    "dialect": dialect_id,
                    "char": r.char,
                    "tless_readings": sorted(tless_set),
                }
            )
            continue
        wen_cands.sort(key=lambda kv: (-kv[1], kv[0]))
        validated[r.char].append((r, wen_cands[0][0]))

    if not validated:
        return list(common_entries), audit

    occupied_keys: set[tuple[str, str]] = {(w, c) for w, c, _wt in common_entries}
    out_entries: list[tuple[str, str, int]] = []
    for word, code, wt in common_entries:
        syls = code.split()
        if len(word) < 2 or len(word) != len(syls):
            out_entries.append((word, code, wt))
            continue
        new_syls = list(syls)
        changed_rules: list[tuple[str, str, str]] = []
        for idx, (ch, syl) in enumerate(zip(word, syls)):
            if ch not in validated:
                continue
            tl = _tless(syl)
            for r, wen_code in validated[ch]:
                if word in r.exclude_words:
                    continue
                if tl in r.bai_prefixes and syl != wen_code:
                    new_syls[idx] = wen_code
                    changed_rules.append((ch, syl, wen_code))
                    break
        if not changed_rules:
            out_entries.append((word, code, wt))
            continue

        new_code = " ".join(new_syls)
        if (word, new_code) in occupied_keys:
            out_entries.append((word, code, wt))
            audit.append(
                {
                    "status": "skipped_collision",
                    "dialect": dialect_id,
                    "word": word,
                    "old_code": code,
                    "new_code": new_code,
                }
            )
            continue

        occupied_keys.discard((word, code))
        occupied_keys.add((word, new_code))
        out_entries.append((word, new_code, wt))
        audit.append(
            {
                "status": "rewritten",
                "dialect": dialect_id,
                "word": word,
                "old_code": code,
                "new_code": new_code,
                "changes": changed_rules,
            }
        )

    return out_entries, audit


@dataclass(frozen=True)
class ColloquialReading:
    """Layer-2 colloquial high-frequency functional reading or sentence-final particle."""

    dialect_id: str
    char: str
    code: str
    tier: str
    weight: int
    note: str = ""


_COLLOQUIAL_CODE_RE = re.compile(r"^[a-z]+[0-8]$")
_HUIYANG_PROTECTED_TOP1: tuple[tuple[str, str], ...] = (
    ("係", "he"),
    ("唔", "m"),
    ("佢", "gi"),
    ("食", "sid"),
    ("人", "ngin"),
)


def load_colloquial_readings(path: Path) -> list[ColloquialReading]:
    """Load `upstream/colloquial_readings.tsv` (6 TAB columns; `note` optional)."""
    items: list[ColloquialReading] = []
    seen: set[tuple[str, str, str]] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = raw.split("\t")
        if len(parts) < 5:
            raise ValueError(f"{path.name}:{lineno}: expected >=5 TAB columns, got {raw!r}")
        did = parts[0].strip()
        ch = parts[1].strip()
        code = parts[2].strip()
        tier = parts[3].strip()
        wt_s = parts[4].strip()
        note = parts[5].strip() if len(parts) >= 6 else ""
        if not did or len(ch) != 1:
            raise ValueError(f"{path.name}:{lineno}: invalid dialect/char: {raw!r}")
        if not _COLLOQUIAL_CODE_RE.fullmatch(code):
            raise ValueError(f"{path.name}:{lineno}: malformed H++ code {code!r}: {raw!r}")
        if tier not in ("core", "particle"):
            raise ValueError(f"{path.name}:{lineno}: tier must be 'core' or 'particle', got {tier!r}")
        try:
            wt = int(wt_s)
        except ValueError as exc:
            raise ValueError(f"{path.name}:{lineno}: non-integer weight {wt_s!r}") from exc
        if not (1 <= wt <= 1_000_000):
            raise ValueError(f"{path.name}:{lineno}: weight out of range [1, 1_000_000]: {wt}")
        key = (did, ch, code)
        if key in seen:
            raise ValueError(f"{path.name}:{lineno}: duplicate colloquial entry {key}")
        seen.add(key)
        items.append(
            ColloquialReading(
                dialect_id=did,
                char=ch,
                code=code,
                tier=tier,
                weight=wt,
                note=note,
            )
        )
    return items


def build_colloquial_entries(
    dialect_id: str,
    core_char_weights: Mapping[tuple[str, str], int],
    existing_common_entries: Sequence[tuple[str, str, int]],
    entries: Sequence[ColloquialReading],
) -> list[tuple[str, str, int]]:
    """Build non-duplicate Layer-2 colloquial entries with L1 #1 ranking safety clamps."""
    active = [r for r in entries if r.dialect_id == dialect_id]
    if not active:
        return []

    occupied: set[tuple[str, str]] = set(core_char_weights) | {
        (w, c) for w, c, _wt in existing_common_entries
    }
    core_max_by_char_tl: dict[tuple[str, str], int] = defaultdict(int)
    for (ch, code), wt in core_char_weights.items():
        tl = _tless(code)
        if wt > core_max_by_char_tl[(ch, tl)]:
            core_max_by_char_tl[(ch, tl)] = int(wt)

    added: list[tuple[str, str, int]] = []
    for r in active:
        key = (r.char, r.code)
        if key in occupied:
            continue
        wt = int(r.weight)
        tl = _tless(r.code)

        # Safety clamps: never let Layer-2 colloquial readings outrank protected L1 #1 chars.
        if tl == "m" and r.char != "唔":
            cap_w = core_max_by_char_tl.get(("唔", "m"), 0)
            if cap_w > 0:
                wt = min(wt, max(1, int(cap_w * 0.50)))
        if dialect_id == "hakka_meixian" and tl in ("ng", "ngi") and r.char != "㚢":
            cap_w = core_max_by_char_tl.get(("㚢", tl), 0)
            if cap_w > 0:
                wt = min(wt, max(1, int(cap_w * 0.50)))
        if tl == "ngai" and r.char != "𠊎":
            cap_w = core_max_by_char_tl.get(("𠊎", "ngai"), 0)
            if cap_w > 0:
                wt = min(wt, max(1, int(cap_w * 0.50)))
        if dialect_id == "hakka_huiyang":
            for prot_ch, prot_tl in _HUIYANG_PROTECTED_TOP1:
                if tl == prot_tl and r.char != prot_ch:
                    cap_w = core_max_by_char_tl.get((prot_ch, prot_tl), 0)
                    if cap_w > 0:
                        wt = min(wt, max(1, int(cap_w * 0.50)))
        if r.char == "个":
            cap_w = core_max_by_char_tl.get(("個", tl), 0)
            if cap_w > 0:
                wt = min(wt, max(1, int(cap_w * 0.85)))

        occupied.add(key)
        added.append((r.char, r.code, max(1, wt)))
    return added
