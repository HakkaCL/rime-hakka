"""Three-Tier Hierarchical Pitman-Yor Language Model (3-Tier HPYLM) & `.gram` exporter.

Self-contained MIT implementation covering:
  - Tier 2 (Local dialect continuous clauses)
  - Tier 1 (Cross-dialect Pan-Hakka clauses, branch-weighted)
  - Tier 0 (Orthography-normalized Southern Sinitic background n-grams)
  - Explicit `<EOS>` clause-final modeling compiled into official
    `Rime::Grammar/1.0` rear `$` entries via `scripts/compiler/gram.py`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .gram import build_gram_from_tsv
from .upstream import HANZI_RE

BOS = "<BOS>"
EOS = "<EOS>"
BOS2 = (BOS, BOS)

YUE_TO_HAKKA_CHAR_MAP_YUETAI: dict[str, str] = {
    "嘅": "個",
    "喺": "佇",
    "啲": "滴",
    "咗": "啊",
    "我": "𠊎",
}
YUE_TO_HAKKA_CHAR_MAP_TINGZHOU: dict[str, str] = {
    "嘅": "個",
    "佢": "渠",
    "喺": "在",
    "啲": "滴",
    "咗": "嘞",
    "我": "𠊎",
}
YUE_TO_HAKKA_PHRASE_MAP: dict[str, str] = {
    "屋企": "屋下",
}


class NGramCounts:
    """Unigram, bigram, and trigram count container with optional `<BOS>`/`<EOS>`."""

    def __init__(self) -> None:
        self.uni: dict[str, float] = defaultdict(float)
        self.uni_total: float = 0.0
        self.bg: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.bg_tot: dict[str, float] = defaultdict(float)
        self.bg_types: dict[str, int] = {}
        self.tg: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.tg_tot: dict[tuple[str, str], float] = defaultdict(float)
        self.tg_types: dict[tuple[str, str], int] = {}
        self.cont_in: dict[str, int] = {}
        self.cont_total: int = 1
        self.n_clauses: float = 0.0

    def add_clause(
        self,
        clause: str,
        weight: float = 1.0,
        *,
        add_bos: bool = True,
        add_eos: bool = True,
        reverse: bool = False,
    ) -> None:
        n = len(clause)
        if n == 0 or weight <= 0.0:
            return
        seq = clause[::-1] if reverse else clause
        if add_bos:
            self.n_clauses += weight
            p2, p1 = BOS, BOS
            for ch in seq:
                self.uni[ch] += weight
                self.uni_total += weight
                self.bg[p1][ch] += weight
                self.bg_tot[p1] += weight
                self.tg[(p2, p1)][ch] += weight
                self.tg_tot[(p2, p1)] += weight
                p2, p1 = p1, ch
            if add_eos:
                self.uni[EOS] += weight
                self.uni_total += weight
                self.bg[p1][EOS] += weight
                self.bg_tot[p1] += weight
                self.tg[(p2, p1)][EOS] += weight
                self.tg_tot[(p2, p1)] += weight
        else:
            for ch in seq:
                self.uni[ch] += weight
                self.uni_total += weight
            for i in range(1, n):
                p1, ch = seq[i - 1], seq[i]
                self.bg[p1][ch] += weight
                self.bg_tot[p1] += weight
                if i >= 2:
                    p2 = seq[i - 2]
                    self.tg[(p2, p1)][ch] += weight
                    self.tg_tot[(p2, p1)] += weight

    def finalize(self) -> None:
        self.bg_types = {h: len(d) for h, d in self.bg.items()}
        self.tg_types = {h: len(d) for h, d in self.tg.items()}
        cont: dict[str, int] = defaultdict(int)
        tot_pairs = 0
        for _h, d in self.bg.items():
            for c in d:
                cont[c] += 1
                tot_pairs += 1
        self.cont_in = dict(cont)
        self.cont_total = max(1, tot_pairs)


def build_typeduck_ngrams(
    td_essay: Mapping[str, int],
    branch: str,
    ortho_map: Mapping[str, str],
    *,
    reverse: bool = False,
    compression_exp: float = 0.70,
    min_freq: int = 50,
    rime_essay: Mapping[str, int] | None = None,
    rime_weight: float = 0.35,
) -> NGramCounts:
    """Extract orthography-normalized forward or backward char n-grams from TypeDuck essay."""
    ng = NGramCounts()
    cmap = YUE_TO_HAKKA_CHAR_MAP_TINGZHOU if branch == "tingzhou" else YUE_TO_HAKKA_CHAR_MAP_YUETAI

    for raw_tok, freq in td_essay.items():
        if freq < min_freq or len(raw_tok) < 2:
            continue
        if not all(HANZI_RE.match(ch) for ch in raw_tok):
            continue
        tok = "".join(ortho_map.get(ch, ch) for ch in raw_tok)
        w = (freq / 100.0) ** compression_exp
        ng.add_clause(tok, weight=w, add_bos=False, add_eos=False, reverse=reverse)

        proj = tok
        for src_p, dst_p in YUE_TO_HAKKA_PHRASE_MAP.items():
            if src_p in proj:
                proj = proj.replace(src_p, dst_p)
        proj = "".join(cmap.get(ch, ch) for ch in proj)
        if proj != tok:
            ng.add_clause(proj, weight=0.65 * w, add_bos=False, add_eos=False, reverse=reverse)

    if rime_essay:
        for raw_w, freq in rime_essay.items():
            if len(raw_w) != 2 or freq < 2_000:
                continue
            norm_w = "".join(ortho_map.get(ch, ch) for ch in raw_w)
            w = rime_weight * ((freq / 100.0) ** compression_exp)
            ng.add_clause(norm_w, weight=w, add_bos=False, add_eos=False, reverse=reverse)

    ng.finalize()
    return ng


@dataclass(frozen=True)
class HPYLMParams:
    """Frozen production hyperparameters for Three-Tier HPYLM."""

    order: int = 3
    d2_bg: float = 0.75
    theta2_bg: float = 1.5
    d2_tg: float = 0.75
    theta2_tg: float = 1.0
    d1_bg: float = 0.75
    theta1_bg: float = 3.0
    d1_tg: float = 0.75
    theta1_tg: float = 2.0
    d0_bg: float = 0.75
    theta0_bg: float = 5.0
    d0_tg: float = 0.75
    theta0_tg: float = 5.0
    alpha_pan_bg: float = 0.70
    alpha_pan_tg: float = 0.60
    alpha_td_bg: float = 0.35
    alpha_td_tg: float = 0.30
    use_pan: bool = True
    use_typeduck: bool = True
    use_eos: bool = True
    w_same_branch: float = 1.0
    w_other_branch: float = 0.25
    w_inventory: float = 0.05


class ThreeTierHPYLM:
    """Three-Tier Hierarchical Pitman-Yor LM with explicit `<EOS>` boundary modeling."""

    def __init__(
        self,
        local_ng: NGramCounts,
        pan_ng: NGramCounts,
        td_ng: NGramCounts,
        base_uni_probs: dict[str, float],
        params: HPYLMParams = HPYLMParams(),
    ) -> None:
        self.local = local_ng
        self.pan = pan_ng
        self.td = td_ng
        self.params = params
        self.base_uni = base_uni_probs
        self.uni_floor = 1e-6

        self._p0_uni_cache: dict[str, float] = {}
        self._p1_uni_cache: dict[str, float] = {}
        self._p2_uni_cache: dict[str, float] = {}

        self._lam2_bg = {
            h: (params.theta2_bg + params.d2_bg * local_ng.bg_types[h]) / (tot + params.theta2_bg)
            for h, tot in local_ng.bg_tot.items()
        }
        self._lam1_bg = {
            h: (params.theta1_bg + params.d1_bg * pan_ng.bg_types[h]) / (tot + params.theta1_bg)
            for h, tot in pan_ng.bg_tot.items()
        }
        self._lam0_bg = {
            h: (params.theta0_bg + params.d0_bg * td_ng.bg_types[h]) / (tot + params.theta0_bg)
            for h, tot in td_ng.bg_tot.items()
        }
        self._lam2_tg = {
            h: (params.theta2_tg + params.d2_tg * local_ng.tg_types[h]) / (tot + params.theta2_tg)
            for h, tot in local_ng.tg_tot.items()
        }
        self._lam1_tg = {
            h: (params.theta1_tg + params.d1_tg * pan_ng.tg_types[h]) / (tot + params.theta1_tg)
            for h, tot in pan_ng.tg_tot.items()
        }
        self._lam0_tg = {
            h: (params.theta0_tg + params.d0_tg * td_ng.tg_types[h]) / (tot + params.theta0_tg)
            for h, tot in td_ng.tg_tot.items()
        }

        self._bg_cache: dict[tuple[str, str], float] = {}
        self._tg_cache: dict[tuple[str, str, str], float] = {}

    def p0_uni(self, c: str) -> float:
        v = self._p0_uni_cache.get(c)
        if v is not None:
            return v
        p_cal = self.base_uni.get(c, self.uni_floor)
        if c == EOS or not self.params.use_typeduck or self.td.cont_total <= 0:
            self._p0_uni_cache[c] = p_cal
            return p_cal
        p_kn = self.td.cont_in.get(c, 0) / self.td.cont_total
        v = max(self.uni_floor, 0.70 * p_cal + 0.30 * p_kn)
        self._p0_uni_cache[c] = v
        return v

    def p1_uni(self, c: str) -> float:
        v = self._p1_uni_cache.get(c)
        if v is not None:
            return v
        p0 = self.p0_uni(c)
        if not self.params.use_pan or self.pan.cont_total <= 0:
            self._p1_uni_cache[c] = p0
            return p0
        p_kn = self.pan.cont_in.get(c, 0) / self.pan.cont_total
        w = self.pan.cont_total / (self.pan.cont_total + 500.0)
        v = max(self.uni_floor, w * (0.65 * p_kn + 0.35 * p0) + (1.0 - w) * p0)
        self._p1_uni_cache[c] = v
        return v

    def p2_uni(self, c: str) -> float:
        v = self._p2_uni_cache.get(c)
        if v is not None:
            return v
        p_parent = self.p1_uni(c)
        tot = self.local.cont_total
        if tot <= 1:
            self._p2_uni_cache[c] = p_parent
            return p_parent
        p_kn = self.local.cont_in.get(c, 0) / tot
        w = tot / (tot + 3_000.0)
        v = max(self.uni_floor, w * p_kn + (1.0 - w) * p_parent)
        self._p2_uni_cache[c] = v
        return v

    def p0_bg(self, p1: str, c: str) -> float:
        if c == EOS or not self.params.use_typeduck:
            return self.p0_uni(c)
        tot = self.td.bg_tot.get(p1, 0.0)
        if tot <= 0.0:
            return self.p0_uni(c)
        cnt = self.td.bg[p1].get(c, 0.0)
        disc = max(0.0, cnt - self.params.d0_bg)
        return (disc / (tot + self.params.theta0_bg)) + self._lam0_bg[p1] * self.p0_uni(c)

    def p1_bg(self, p1: str, c: str) -> float:
        if not self.params.use_pan:
            return self.p0_bg(p1, c)
        if c != EOS and self.params.use_typeduck:
            p_bo = self.params.alpha_td_bg * self.p0_bg(p1, c) + (1.0 - self.params.alpha_td_bg) * self.p1_uni(c)
        else:
            p_bo = self.p1_uni(c)
        tot = self.pan.bg_tot.get(p1, 0.0)
        if tot <= 0.0:
            return p_bo
        cnt = self.pan.bg[p1].get(c, 0.0)
        disc = max(0.0, cnt - self.params.d1_bg)
        return (disc / (tot + self.params.theta1_bg)) + self._lam1_bg[p1] * p_bo

    def p2_bg(self, p1: str, c: str) -> float:
        has_parent = self.params.use_pan or (self.params.use_typeduck and c != EOS)
        if has_parent:
            p_par = self.p1_bg(p1, c) if self.params.use_pan else self.p0_bg(p1, c)
            p_bo = self.params.alpha_pan_bg * p_par + (1.0 - self.params.alpha_pan_bg) * self.p2_uni(c)
        else:
            p_bo = self.p2_uni(c)
        tot = self.local.bg_tot.get(p1, 0.0)
        if tot <= 0.0:
            return p_bo
        cnt = self.local.bg[p1].get(c, 0.0)
        disc = max(0.0, cnt - self.params.d2_bg)
        return (disc / (tot + self.params.theta2_bg)) + self._lam2_bg[p1] * p_bo

    def logp_bg(self, p1: str, c: str) -> float:
        key = (p1, c)
        v = self._bg_cache.get(key)
        if v is None:
            v = math.log(max(1e-12, self.p2_bg(p1, c)))
            self._bg_cache[key] = v
        return v

    def p0_tg(self, p2: str, p1: str, c: str) -> float:
        if c == EOS or not self.params.use_typeduck:
            return self.p0_bg(p1, c)
        h = (p2, p1)
        tot = self.td.tg_tot.get(h, 0.0)
        if tot <= 0.0:
            return self.p0_bg(p1, c)
        cnt = self.td.tg[h].get(c, 0.0)
        disc = max(0.0, cnt - self.params.d0_tg)
        return (disc / (tot + self.params.theta0_tg)) + self._lam0_tg[h] * self.p0_bg(p1, c)

    def p1_tg(self, p2: str, p1: str, c: str) -> float:
        if not self.params.use_pan:
            return self.p0_tg(p2, p1, c)
        h = (p2, p1)
        if c != EOS and self.params.use_typeduck:
            p_bo = self.params.alpha_td_tg * self.p0_tg(p2, p1, c) + (1.0 - self.params.alpha_td_tg) * self.p1_bg(p1, c)
        else:
            p_bo = self.p1_bg(p1, c)
        tot = self.pan.tg_tot.get(h, 0.0)
        if tot <= 0.0:
            return p_bo
        cnt = self.pan.tg[h].get(c, 0.0)
        disc = max(0.0, cnt - self.params.d1_tg)
        return (disc / (tot + self.params.theta1_tg)) + self._lam1_tg[h] * p_bo

    def p2_tg(self, p2: str, p1: str, c: str) -> float:
        if self.params.order <= 2:
            return self.p2_bg(p1, c)
        h = (p2, p1)
        has_parent = self.params.use_pan or (self.params.use_typeduck and c != EOS)
        if has_parent:
            p_par = self.p1_tg(p2, p1, c) if self.params.use_pan else self.p0_tg(p2, p1, c)
            p_bo = self.params.alpha_pan_tg * p_par + (1.0 - self.params.alpha_pan_tg) * self.p2_bg(p1, c)
        else:
            p_bo = self.p2_bg(p1, c)
        tot = self.local.tg_tot.get(h, 0.0)
        if tot <= 0.0:
            return p_bo
        cnt = self.local.tg[h].get(c, 0.0)
        disc = max(0.0, cnt - self.params.d2_tg)
        return (disc / (tot + self.params.theta2_tg)) + self._lam2_tg[h] * p_bo

    def logp_tg(self, p2: str, p1: str, c: str) -> float:
        if self.params.order <= 2:
            return self.logp_bg(p1, c)
        key = (p2, p1, c)
        v = self._tg_cache.get(key)
        if v is None:
            v = math.log(max(1e-12, self.p2_tg(p2, p1, c)))
            self._tg_cache[key] = v
        return v

    def score_sequence(self, seq: Sequence[str], *, eos_weight: float = 1.0) -> float:
        """Exact LM log-probability of character sequence `seq` (+ optional `<EOS>`)."""
        p2, p1 = BOS, BOS
        tot = 0.0
        if self.params.order <= 2:
            for ch in seq:
                tot += self.logp_bg(p1, ch)
                p1 = ch
            if self.params.use_eos and eos_weight > 0.0:
                tot += eos_weight * self.logp_bg(p1, EOS)
        else:
            for ch in seq:
                tot += self.logp_tg(p2, p1, ch)
                p2, p1 = p1, ch
            if self.params.use_eos and eos_weight > 0.0:
                tot += eos_weight * self.logp_tg(p2, p1, EOS)
        return tot


def build_three_tier_hpylm(
    local_clauses: Iterable[str],
    pan_weighted_clauses: Iterable[tuple[str, float]],
    td_ng: NGramCounts,
    char_weights: Mapping[tuple[str, str], int],
    *,
    params: HPYLMParams = HPYLMParams(),
    reverse: bool = False,
    inventory_clauses: Iterable[str] = (),
) -> ThreeTierHPYLM:
    """Build one forward or backward `ThreeTierHPYLM` from pure Han clause iterables."""
    char_mass: dict[str, float] = defaultdict(float)
    for (ch, _code), w in char_weights.items():
        if w > char_mass[ch]:
            char_mass[ch] = float(w)
    tot_cm = max(1.0, sum(char_mass.values()))

    local_ng = NGramCounts()
    for raw in local_clauses:
        cl = "".join(HANZI_RE.findall(raw))
        if cl:
            local_ng.add_clause(cl, weight=1.0, add_bos=True, add_eos=params.use_eos, reverse=reverse)
    local_ng.finalize()

    pan_ng = NGramCounts()
    if params.use_pan:
        for raw, bw in pan_weighted_clauses:
            cl = "".join(HANZI_RE.findall(raw))
            if cl and bw > 0.0:
                pan_ng.add_clause(cl, weight=bw, add_bos=True, add_eos=params.use_eos, reverse=reverse)
        if params.w_inventory > 0.0:
            for raw in inventory_clauses:
                cl = "".join(HANZI_RE.findall(raw))
                if len(cl) >= 2:
                    pan_ng.add_clause(cl, weight=params.w_inventory, add_bos=False, add_eos=False, reverse=reverse)
    pan_ng.finalize()

    n_cl = local_ng.n_clauses + pan_ng.n_clauses
    n_tok = local_ng.uni_total + pan_ng.uni_total
    p_eos = (n_cl / n_tok) if (params.use_eos and n_tok > 0 and n_cl > 0) else 0.14
    p_eos = min(0.30, max(0.03, p_eos))
    char_scale = (1.0 - p_eos) if params.use_eos else 1.0
    base_uni = {ch: max(1e-6, char_scale * (m / tot_cm)) for ch, m in char_mass.items()}
    if params.use_eos:
        base_uni[EOS] = p_eos

    return ThreeTierHPYLM(local_ng, pan_ng, td_ng, base_uni, params=params)


def export_hpylm_to_gram(
    lm: ThreeTierHPYLM,
    out_gram_path: Path,
    tools_dir: Path,
    *,
    alpha_bg: float = 1.0,
    alpha_tg: float = 1.15,
    alpha_eos: float = 1.2,
    min_pmi_bg: float = 0.25,
    min_pmi_tg_lift: float = 0.25,
    min_pmi_eos: float = 0.15,
    max_bg: int = 160_000,
    max_tg: int = 120_000,
) -> dict[str, Any]:
    """Compile a `ThreeTierHPYLM` into an official `Rime::Grammar/1.0` `.gram` binary."""
    out_gram_path.parent.mkdir(parents=True, exist_ok=True)
    tsv_path = out_gram_path.with_suffix(".gram.tsv")

    bg_keys: set[tuple[str, str]] = set()
    for ng in (lm.local, lm.pan, lm.td):
        for p1, d in ng.bg.items():
            if p1 == BOS:
                continue
            for c in d:
                if c != EOS and len(p1) == 1 and len(c) == 1:
                    bg_keys.add((p1, c))

    bg_entries: list[tuple[float, str, float]] = []
    bg_pmi_map: dict[tuple[str, str], float] = {}
    for p1, c in bg_keys:
        p_cond = lm.p2_bg(p1, c)
        p_uni = max(1e-6, lm.p2_uni(c))
        pmi = math.log(max(1e-12, p_cond)) - math.log(p_uni)
        if pmi > min_pmi_bg:
            bg_pmi_map[(p1, c)] = pmi
            ev = (
                lm.local.bg[p1].get(c, 0.0) * 5.0
                + lm.pan.bg[p1].get(c, 0.0) * 2.0
                + lm.td.bg[p1].get(c, 0.0) * 0.25
            )
            prio = pmi * math.log1p(max(0.5, ev))
            bg_entries.append((prio, p1 + c, math.exp(min(18.0, alpha_bg * pmi))))
    bg_entries.sort(key=lambda x: -x[0])
    bg_entries = bg_entries[:max_bg]

    tg_keys: set[tuple[str, str, str]] = set()
    for ng in (lm.local, lm.pan, lm.td):
        for (p2, p1), d in ng.tg.items():
            if p2 == BOS or p1 == BOS:
                continue
            for c in d:
                if c != EOS and len(p2) == 1 and len(p1) == 1 and len(c) == 1:
                    tg_keys.add((p2, p1, c))

    tg_entries: list[tuple[float, str, float]] = []
    for p2, p1, c in tg_keys:
        p_cond = lm.p2_tg(p2, p1, c)
        p_uni = max(1e-6, lm.p2_uni(c))
        pmi3 = math.log(max(1e-12, p_cond)) - math.log(p_uni)
        pmi2 = bg_pmi_map.get((p1, c), 0.0)
        if pmi3 > max(min_pmi_bg + 0.2, pmi2 + min_pmi_tg_lift):
            ev = (
                lm.local.tg[(p2, p1)].get(c, 0.0) * 5.0
                + lm.pan.tg[(p2, p1)].get(c, 0.0) * 2.0
                + lm.td.tg[(p2, p1)].get(c, 0.0) * 0.25
            )
            prio = (pmi3 - pmi2) * math.log1p(max(0.5, ev))
            log_v = max(alpha_tg * pmi3, alpha_bg * pmi2 + 0.15)
            tg_entries.append((prio, p2 + p1 + c, math.exp(min(18.0, log_v))))
    tg_entries.sort(key=lambda x: -x[0])
    tg_entries = tg_entries[:max_tg]

    eos_entries: list[tuple[str, float]] = []
    p_eos_uni = max(1e-6, lm.p2_uni(EOS))
    eos_c1: set[str] = set()
    for ng in (lm.local, lm.pan):
        for p1, d in ng.bg.items():
            if p1 != BOS and EOS in d and len(p1) == 1:
                eos_c1.add(p1)
    for c1 in eos_c1:
        pmi_e = math.log(max(1e-12, lm.p2_bg(c1, EOS))) - math.log(p_eos_uni)
        if pmi_e > min_pmi_eos:
            eos_entries.append((c1 + "$", math.exp(min(15.0, alpha_eos * pmi_e))))
    eos_c2: set[tuple[str, str]] = set()
    for ng in (lm.local, lm.pan):
        for (p2, p1), d in ng.tg.items():
            if p2 != BOS and p1 != BOS and EOS in d and len(p2) == 1 and len(p1) == 1:
                eos_c2.add((p2, p1))
    for p2, p1 in eos_c2:
        pmi_e2 = math.log(max(1e-12, lm.p2_tg(p2, p1, EOS))) - math.log(p_eos_uni)
        if pmi_e2 > min_pmi_eos + 0.25:
            eos_entries.append((p2 + p1 + "$", math.exp(min(15.0, alpha_eos * pmi_e2))))

    with tsv_path.open("w", encoding="utf-8", newline="\n") as f:
        for _pr, k, v in bg_entries:
            f.write(f"{k}\t{v:.4f}\n")
        for _pr, k, v in tg_entries:
            f.write(f"{k}\t{v:.4f}\n")
        for k, v in eos_entries:
            f.write(f"{k}\t{v:.4f}\n")

    try:
        build_gram_from_tsv(tsv_path, out_gram_path, tools_dir)
    finally:
        tsv_path.unlink(missing_ok=True)

    return {
        "path": str(out_gram_path),
        "n_bg": len(bg_entries),
        "n_tg": len(tg_entries),
        "n_eos": len(eos_entries),
        "size_bytes": out_gram_path.stat().st_size,
    }
