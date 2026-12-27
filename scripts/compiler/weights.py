"""Weight calibration helpers for HakkaCL/rime-hakka.

Includes:
  - Gries' D_P dispersion computation & dispersion-gated single-char damping
    (`All9_eta0.50`, verified on `hakka_hk` v0.2.6).
  - Exact multi-layer rescaling to `librime`'s hardcoded `W = 1e8` scale
    (`rime/librime/src/rime/dict/dictionary.cc:214`).
  - Public-mode wrapper delegating to `scripts/compute_weights.py` (HEB-V).
  - Full-mode unigram/phrase/reading-mass calibration hooks for local corpora.
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from compute_weights import (  # noqa: E402
    CharRecord,
    CorpusStats,
    WordRecord,
    compute_dialect_weights,
)

LIBRIME_TARGET_WEIGHT = 100_000_000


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
    inventory_sources: frozenset[str] = frozenset({"hakkadict", "hkilang"}),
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
    """Discount unattested written/archaic words in zero-corpus large inventories."""
    out: dict[tuple[str, str], int] = {}
    for (w, code), wt in word_weights.items():
        if w in attested_speech_words:
            out[(w, code)] = wt
        else:
            out[(w, code)] = max(1, int(round(wt * discount_mult)))
    return out


def log_prob_weight(weight: int, total_weight: int = LIBRIME_TARGET_WEIGHT) -> float:
    return math.log(max(1.0, float(weight))) - math.log(max(1.0, float(total_weight)))
