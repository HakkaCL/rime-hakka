"""Corpus phrase/fragment mining and strict core/frag provenance separation."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable, Sequence

from .upstream import CharRecord, HANZI_RE, WordRecord


def mine_training_phrases(
    char_records: Sequence[CharRecord],
    word_records: Sequence[WordRecord],
    utterances: Iterable[str],
    *,
    min_count_2: int = 2,
    min_count_3: int = 3,
    min_pmi: float = -1e9,
    max_len: int = 3,
) -> dict[tuple[str, str], int]:
    """Mine frequent multi-char corpus n-grams not already in Layer-1 fieldwork words.

    Returns `{(surface, toned_code): corpus_count}`. Multi-char spans are aligned
    using primary character readings when a span is absent from fieldwork words.
    """
    existing_words = {r.word for r in word_records}
    char_primary: dict[str, str] = {}
    for r in sorted(char_records, key=lambda x: x.order_idx):
        char_primary.setdefault(r.char, r.code)

    char_cnt: Counter[str] = Counter()
    ngram_cnt: Counter[str] = Counter()
    total_chars = 0

    for utt in utterances:
        han = "".join(HANZI_RE.findall(utt))
        if not han:
            continue
        n = len(han)
        total_chars += n
        for ch in han:
            char_cnt[ch] += 1
        for L in range(2, min(max_len, n) + 1):
            for i in range(n - L + 1):
                ngram_cnt[han[i : i + L]] += 1

    if total_chars <= 0:
        return {}

    mined: dict[tuple[str, str], int] = {}
    for span, cnt in ngram_cnt.items():
        if span in existing_words:
            continue
        L = len(span)
        if L == 2 and cnt < min_count_2:
            continue
        if L >= 3 and cnt < min_count_3:
            continue
        if any(ch not in char_primary for ch in span):
            continue
        # Pointwise mutual information screen (optional when min_pmi > -1e8)
        if min_pmi > -1e8:
            p_span = cnt / max(1, total_chars)
            p_ind = 1.0
            for ch in span:
                p_ind *= max(1.0, char_cnt[ch]) / max(1, total_chars)
            pmi = math.log(max(1e-12, p_span)) - math.log(max(1e-12, p_ind))
            if pmi < min_pmi:
                continue
        code = " ".join(char_primary[ch] for ch in span)
        mined[(span, code)] = cnt
    return mined


def split_core_and_frag(
    entries: Iterable[tuple[str, str, int]],
    fieldwork_words: set[str],
) -> tuple[list[tuple[str, str, int]], list[tuple[str, str, int]], list[tuple[str, str, int]]]:
    """Partition `(text, code, weight)` entries into `(chars, core_words, frag_words)`."""
    chars: list[tuple[str, str, int]] = []
    core_words: list[tuple[str, str, int]] = []
    frag_words: list[tuple[str, str, int]] = []
    for text, code, weight in entries:
        if len(text) == 1:
            chars.append((text, code, weight))
        elif text in fieldwork_words:
            core_words.append((text, code, weight))
        else:
            frag_words.append((text, code, weight))
    return chars, core_words, frag_words
