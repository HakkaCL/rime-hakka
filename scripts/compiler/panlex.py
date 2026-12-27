"""MC-Pivot modern-word supplement (`*_common.dict.yaml`) configuration & helpers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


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


def cap_modern_word_weight(
    *,
    word: str,
    code: str,
    raw_ppm: float,
    char_weights: Mapping[tuple[str, str], int],
    total_mass: int,
    cfg: PanLexConfig = PROD_PANLEX_CFG,
) -> int:
    """Compute anti-hijack integer weight for one modern Pan-Sinitic word.

    Ensures medium/rare modern words stay below colloquial character-split cost
    while allowing high-frequency core terms (`>= split_boost_min_ppm`, e.g. 其實)
    to win cleanly in isolated lookup.
    """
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
) -> list[tuple[str, str, int]]:
    """Keep only closed-vocabulary Traditional supplement entries."""
    return [
        (w, c, wt)
        for w, c, wt in entries
        if len(w) > 1 and all(ch in allowed_chars for ch in w)
    ]
