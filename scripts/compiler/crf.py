"""Prior-regularized Multi-Task Lattice CRF (MT-LCRF) compiler engine.

Self-contained MIT implementation of:
  - Latent-segmentation Lattice CRF (`log Z_gold - log Z_all`) with optional
    Hamming softmax-margin regularization (Gimpel & Smith 2010).
  - Multi-Task isolated single-syllable negative log-likelihood term weighted by
    `gamma_iso`, jointly optimizing continuous Viterbi accuracy and isolated
    single-syllable MRR / Top-1 ranking.
  - Exact central finite-difference gradient verification gate.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

_TONE_RE = re.compile(r"[0-8]$")


def _tless(syl: str) -> str:
    return _TONE_RE.sub("", syl)


def _toneless_code(code: str) -> str:
    return " ".join(_tless(s) for s in code.split())


def _clampi(val: float, lo: int, hi: int) -> int:
    if val <= lo:
        return lo
    if val >= hi:
        return hi
    return int(round(val))


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


@dataclass
class LatticeCRFData:
    """Pre-indexed lattice structure for exact, fast L-BFGS-B optimization."""

    n_entries: int
    entry_keys: list[tuple[str, str]]  # (text, toneless_key)
    entry_is_word: np.ndarray  # bool[n_entries]
    entry_bucket: np.ndarray  # int32[n_entries]
    entry_mass_mult: np.ndarray  # float64[n_entries], exact toned-entry mass multiplier
    theta_prior: np.ndarray  # float64[n_entries]
    bucket_entries: list[np.ndarray]  # list of int32 entry index arrays per bucket
    # Each clause = (n, weight, all_spans, gold_spans)
    #   all_spans  = list of (i, j, bucket_id, gold_entry_id_or_-1, span_len)
    #   gold_spans = list of (i, j, entry_id)
    clauses: list[
        tuple[
            int,
            float,
            list[tuple[int, int, int, int, int]],
            list[tuple[int, int, int]],
        ]
    ]
    # Tone-level reconstruction maps
    char_map: list[tuple[tuple[str, str], int, float]]  # ((ch, code), entry_id, ratio)
    word_map: list[tuple[tuple[str, str], int, float]]  # ((w, code), entry_id, ratio)
    unaligned_words: dict[tuple[str, str], int]
    skipped_clauses: int


@dataclass
class MultiTaskLatticeData:
    """Lattice CRF dataset augmented with aggregated gold single-char counts."""

    base: LatticeCRFData
    iso_eids: np.ndarray  # int32[K]
    iso_bids: np.ndarray  # int32[K]
    iso_counts: np.ndarray  # float64[K]
    iso_bucket_counts: dict[int, float]


def prepare_lattice_crf_data(
    char_weights: Mapping[tuple[str, str], int],
    word_weights: Mapping[tuple[str, str], int],
    clauses_seq: Sequence[tuple[str, Sequence[str]]],
    *,
    extra_words: Mapping[tuple[str, str], int] | None = None,
    init_extra_mode: str = "cohesion",
    cross_clauses: Sequence[tuple[str, Sequence[str]]] | None = None,
    cross_budget: float = 0.0,
) -> LatticeCRFData:
    """Build exact toneless-bucket indexing and pre-compiled training lattices.

    Each element of `clauses_seq` (and optional `cross_clauses`) is a
    `(clause_text, toned_or_toneless_syllables)` pair where `len(text) == len(syllables)`.
    """
    cw = dict(char_weights)
    ww = dict(word_weights)

    base_w = max(1.0, float(sum(cw.values()) + sum(ww.values())))
    char_best_by_tk: dict[tuple[str, str], int] = {}
    for (ch, code), w in cw.items():
        tk = (ch, _tless(code))
        if w > char_best_by_tk.get(tk, 0):
            char_best_by_tk[tk] = int(w)

    if extra_words:
        for (word, code), raw_cnt in extra_words.items():
            if (word, code) in ww:
                continue
            if init_extra_mode == "cohesion":
                syls = code.split()
                log_prod = 0.0
                for ch, sy in zip(word, syls):
                    w_c = char_best_by_tk.get((ch, _tless(sy)), 100)
                    log_prod += math.log(max(1, w_c))
                log_split = log_prod - (len(word) - 1) * math.log(base_w)
                log_split = max(-10.0, min(14.0, log_split))
                init_w = math.exp(log_split) * (1.1 + 0.25 * math.log1p(raw_cnt))
                ww[(word, code)] = _clampi(init_w, 10, 8_000_000)
            else:
                ww[(word, code)] = max(10, int(raw_cnt * 100))

    entry_id_of: dict[tuple[str, str], int] = {}
    entry_keys: list[tuple[str, str]] = []
    entry_is_word_list: list[bool] = []
    entry_max_w: list[int] = []
    entry_toned_list: list[list[tuple[bool, tuple[str, str], int]]] = []
    unaligned_words: dict[tuple[str, str], int] = {}

    def register(is_word: bool, text: str, toned_code: str, w: int) -> None:
        tk = (text, _toneless_code(toned_code))
        eid = entry_id_of.get(tk)
        if eid is None:
            eid = len(entry_keys)
            entry_id_of[tk] = eid
            entry_keys.append(tk)
            entry_is_word_list.append(is_word)
            entry_max_w.append(w)
            entry_toned_list.append([(is_word, (text, toned_code), w)])
        else:
            if w > entry_max_w[eid]:
                entry_max_w[eid] = w
            entry_toned_list[eid].append((is_word, (text, toned_code), w))

    for (ch, code), w in sorted(cw.items()):
        register(False, ch, code, max(1, int(w)))
    for (word, code), w in sorted(ww.items()):
        if len(word) != len(code.split()):
            unaligned_words[(word, code)] = max(1, int(w))
            continue
        register(True, word, code, max(1, int(w)))

    n_entries = len(entry_keys)
    bucket_id_of: dict[str, int] = {}
    bucket_lists: list[list[int]] = []
    entry_bucket = np.empty(n_entries, dtype=np.int32)
    for eid, (_text, tkey) in enumerate(entry_keys):
        bid = bucket_id_of.get(tkey)
        if bid is None:
            bid = len(bucket_lists)
            bucket_id_of[tkey] = bid
            bucket_lists.append([])
        bucket_lists[bid].append(eid)
        entry_bucket[eid] = bid

    bucket_entries = [np.array(lst, dtype=np.int32) for lst in bucket_lists]
    theta_prior = np.log(np.array(entry_max_w, dtype=np.float64)) if n_entries else np.empty(0, dtype=np.float64)

    entry_mass_mult = np.zeros(n_entries, dtype=np.float64)
    char_map: list[tuple[tuple[str, str], int, float]] = []
    word_map: list[tuple[tuple[str, str], int, float]] = []
    for eid in range(n_entries):
        max_w = float(max(1, entry_max_w[eid]))
        mult = 0.0
        for is_word, orig_key, w in entry_toned_list[eid]:
            ratio = float(w) / max_w
            mult += ratio
            if is_word:
                word_map.append((orig_key, eid, ratio))
            else:
                char_map.append((orig_key, eid, ratio))
        entry_mass_mult[eid] = mult

    max_wlen = 1
    for is_w, (text, _tk) in zip(entry_is_word_list, entry_keys):
        if is_w and len(text) > max_wlen:
            max_wlen = len(text)
    max_wlen = min(max_wlen, 15)

    clauses: list[
        tuple[
            int,
            float,
            list[tuple[int, int, int, int, int]],
            list[tuple[int, int, int]],
        ]
    ] = []
    skipped = 0

    def compile_clauses(items: Sequence[tuple[str, Sequence[str]]], weight: float) -> None:
        nonlocal skipped
        for text, syls in items:
            n = len(text)
            if n == 0 or n != len(syls):
                skipped += 1
                continue
            ts = [_tless(s) for s in syls]
            all_spans: list[tuple[int, int, int, int, int]] = []
            gold_spans: list[tuple[int, int, int]] = []
            for i in range(n):
                code = ts[i]
                end = min(n, i + max_wlen)
                for j in range(i + 1, end + 1):
                    if j > i + 1:
                        code = code + " " + ts[j - 1]
                    bid = bucket_id_of.get(code)
                    if bid is None:
                        continue
                    sub = text[i:j]
                    geid = entry_id_of.get((sub, code), -1)
                    all_spans.append((i, j, bid, geid, j - i))
                    if geid >= 0:
                        gold_spans.append((i, j, geid))
            reach = [False] * (n + 1)
            reach[0] = True
            for i, j, _geid in gold_spans:
                if reach[i]:
                    reach[j] = True
            if not reach[n]:
                skipped += 1
                continue
            clauses.append((n, weight, all_spans, gold_spans))

    compile_clauses(clauses_seq, 1.0)
    if cross_clauses and cross_budget > 0.0:
        n_before = len(clauses)
        compile_clauses(cross_clauses, 1.0)
        n_cross = len(clauses) - n_before
        if n_cross > 0:
            cw_each = min(0.25, cross_budget / float(n_cross))
            for idx in range(n_before, len(clauses)):
                n_c, _, a_sp, g_sp = clauses[idx]
                clauses[idx] = (n_c, cw_each, a_sp, g_sp)

    return LatticeCRFData(
        n_entries=n_entries,
        entry_keys=entry_keys,
        entry_is_word=np.array(entry_is_word_list, dtype=bool),
        entry_bucket=entry_bucket,
        entry_mass_mult=entry_mass_mult,
        theta_prior=theta_prior,
        bucket_entries=bucket_entries,
        clauses=clauses,
        char_map=char_map,
        word_map=word_map,
        unaligned_words=unaligned_words,
        skipped_clauses=skipped,
    )


def lattice_crf_loss_and_grad(
    theta: np.ndarray,
    data: LatticeCRFData,
    *,
    lam: float = 1.0,
    lam_word: float | None = None,
    margin: float = 0.0,
    unaligned_mass: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Compute exact Lattice CRF objective `J(theta)` and gradient `dJ/dtheta`."""
    n_entries = data.n_entries
    if n_entries == 0:
        return 0.0, np.zeros(0, dtype=np.float64)

    max_t = float(np.max(theta))
    shifted_exp = data.entry_mass_mult * np.exp(theta - max_t)
    unaligned_scaled = unaligned_mass * math.exp(-max_t) if unaligned_mass > 0 else 0.0
    w_scaled = float(np.sum(shifted_exp)) + unaligned_scaled
    log_w = max_t + math.log(w_scaled)
    p_global = shifted_exp / w_scaled

    n_buckets = len(data.bucket_entries)
    bucket_lse = np.empty(n_buckets, dtype=np.float64)
    for bid, eids in enumerate(data.bucket_entries):
        if len(eids) == 1:
            bucket_lse[bid] = theta[eids[0]]
        else:
            vals = theta[eids]
            m = float(np.max(vals))
            bucket_lse[bid] = m + math.log(float(np.sum(np.exp(vals - m))))

    b_lse_list = bucket_lse.tolist()
    theta_list = theta.tolist()

    gamma_gold = np.zeros(n_entries, dtype=np.float64)
    gamma_bucket = np.zeros(n_buckets, dtype=np.float64)
    gamma_bucket_margin_all = np.zeros(n_buckets, dtype=np.float64) if margin > 0 else None
    gamma_gold_in_all = np.zeros(n_entries, dtype=np.float64) if margin > 0 else None

    total_nll = 0.0
    total_exp_len_gold = 0.0
    total_exp_len_all = 0.0
    use_margin = margin > 0.0

    for n, cw_i, all_spans, gold_spans in data.clauses:
        alpha_g = [-math.inf] * (n + 1)
        alpha_g[0] = 0.0
        for i, j, geid in gold_spans:
            ai = alpha_g[i]
            if ai > -math.inf:
                alpha_g[j] = _logaddexp(alpha_g[j], ai + theta_list[geid] - log_w)
        log_z_g = alpha_g[n]

        beta_g = [-math.inf] * (n + 1)
        beta_g[n] = 0.0
        for i, j, geid in reversed(gold_spans):
            bj = beta_g[j]
            if bj > -math.inf:
                beta_g[i] = _logaddexp(beta_g[i], bj + theta_list[geid] - log_w)

        for i, j, geid in gold_spans:
            post = cw_i * math.exp(alpha_g[i] + theta_list[geid] - log_w + beta_g[j] - log_z_g)
            gamma_gold[geid] += post
            total_exp_len_gold += post

        if not use_margin:
            alpha_a = [-math.inf] * (n + 1)
            alpha_a[0] = 0.0
            for i, j, bid, _geid, _len in all_spans:
                ai = alpha_a[i]
                if ai > -math.inf:
                    alpha_a[j] = _logaddexp(alpha_a[j], ai + b_lse_list[bid] - log_w)
            log_z_a = alpha_a[n]

            beta_a = [-math.inf] * (n + 1)
            beta_a[n] = 0.0
            for i, j, bid, _geid, _len in reversed(all_spans):
                bj = beta_a[j]
                if bj > -math.inf:
                    beta_a[i] = _logaddexp(beta_a[i], bj + b_lse_list[bid] - log_w)

            for i, j, bid, _geid, _len in all_spans:
                post = cw_i * math.exp(alpha_a[i] + b_lse_list[bid] - log_w + beta_a[j] - log_z_a)
                gamma_bucket[bid] += post
                total_exp_len_all += post
        else:
            edge_scores: list[float] = []
            edge_g_share: list[float] = []
            for _i, _j, bid, geid, span_len in all_spans:
                m_l = margin * span_len
                bl = b_lse_list[bid]
                if geid < 0:
                    edge_scores.append(m_l + bl - log_w)
                    edge_g_share.append(0.0)
                else:
                    p_g_in_b = math.exp(theta_list[geid] - bl)
                    if p_g_in_b >= 1.0 - 1e-15:
                        edge_scores.append(theta_list[geid] - log_w)
                        edge_g_share.append(1.0)
                    else:
                        em = math.exp(m_l)
                        denom_ratio = p_g_in_b + em * (1.0 - p_g_in_b)
                        edge_scores.append(bl + math.log(denom_ratio) - log_w)
                        edge_g_share.append(p_g_in_b / denom_ratio)

            alpha_a = [-math.inf] * (n + 1)
            alpha_a[0] = 0.0
            for idx, (i, j, _bid, _geid, _len) in enumerate(all_spans):
                ai = alpha_a[i]
                if ai > -math.inf:
                    alpha_a[j] = _logaddexp(alpha_a[j], ai + edge_scores[idx])
            log_z_a = alpha_a[n]

            beta_a = [-math.inf] * (n + 1)
            beta_a[n] = 0.0
            for idx in range(len(all_spans) - 1, -1, -1):
                i, j, _bid, _geid, _len = all_spans[idx]
                bj = beta_a[j]
                if bj > -math.inf:
                    beta_a[i] = _logaddexp(beta_a[i], bj + edge_scores[idx])

            for idx, (i, j, bid, geid, _len) in enumerate(all_spans):
                post = cw_i * math.exp(alpha_a[i] + edge_scores[idx] + beta_a[j] - log_z_a)
                total_exp_len_all += post
                if geid < 0:
                    gamma_bucket[bid] += post
                else:
                    g_sh = edge_g_share[idx]
                    if g_sh >= 1.0 - 1e-15:
                        gamma_gold_in_all[geid] += post  # type: ignore[index]
                    else:
                        p_g = math.exp(theta_list[geid] - b_lse_list[bid])
                        mult = post * (1.0 - g_sh) / max(1e-15, 1.0 - p_g)
                        gamma_bucket_margin_all[bid] += mult  # type: ignore[index]
                        gamma_gold_in_all[geid] += post * g_sh - mult * p_g  # type: ignore[index]

        total_nll += cw_i * (log_z_a - log_z_g)

    grad = -gamma_gold.copy()
    if not use_margin:
        for bid, eids in enumerate(data.bucket_entries):
            gb = gamma_bucket[bid]
            if gb == 0.0:
                continue
            if len(eids) == 1:
                grad[eids[0]] += gb
            else:
                grad[eids] += gb * np.exp(theta[eids] - bucket_lse[bid])
    else:
        total_b = gamma_bucket + gamma_bucket_margin_all  # type: ignore[operator]
        for bid, eids in enumerate(data.bucket_entries):
            gb = total_b[bid]
            if gb == 0.0:
                continue
            if len(eids) == 1:
                grad[eids[0]] += gb
            else:
                grad[eids] += gb * np.exp(theta[eids] - bucket_lse[bid])
        grad += gamma_gold_in_all  # type: ignore[operator]

    grad += (total_exp_len_gold - total_exp_len_all) * p_global

    diff = theta - data.theta_prior
    if lam_word is None or lam_word == lam:
        reg_loss = 0.5 * lam * float(np.dot(diff, diff))
        grad += lam * diff
    else:
        lam_vec = np.where(data.entry_is_word, lam_word, lam)
        reg_loss = 0.5 * float(np.sum(lam_vec * diff * diff))
        grad += lam_vec * diff

    return total_nll + reg_loss, grad


def _reconstruct_weights(
    data: LatticeCRFData,
    theta_opt: np.ndarray,
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int]]:
    cw_out: dict[tuple[str, str], int] = {}
    ww_out: dict[tuple[str, str], int] = dict(data.unaligned_words)
    exp_opt = np.exp(theta_opt)
    for key, eid, ratio in data.char_map:
        cw_out[key] = _clampi(float(exp_opt[eid]) * ratio, 1, 5_000_000)
    for key, eid, ratio in data.word_map:
        ww_out[key] = _clampi(float(exp_opt[eid]) * ratio, 1, 8_000_000)
    return cw_out, ww_out


def fit_lattice_crf(
    char_weights: Mapping[tuple[str, str], int],
    word_weights: Mapping[tuple[str, str], int],
    clauses_seq: Sequence[tuple[str, Sequence[str]]],
    *,
    lam: float = 2.0,
    lam_word: float | None = None,
    margin: float = 0.0,
    maxiter: int = 60,
    extra_words: Mapping[tuple[str, str], int] | None = None,
    init_extra_mode: str = "cohesion",
    cross_clauses: Sequence[tuple[str, Sequence[str]]] | None = None,
    cross_budget: float = 0.0,
    data: LatticeCRFData | None = None,
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int], dict[str, Any]]:
    """Fit Prior-Regularized Lattice CRF via L-BFGS-B."""
    t0 = time.time()
    if data is None:
        data = prepare_lattice_crf_data(
            char_weights,
            word_weights,
            clauses_seq,
            extra_words=extra_words,
            init_extra_mode=init_extra_mode,
            cross_clauses=cross_clauses,
            cross_budget=cross_budget,
        )
    unaligned_mass = float(sum(data.unaligned_words.values()))
    theta0 = data.theta_prior.copy()
    lo = np.zeros(data.n_entries, dtype=np.float64)
    hi = np.where(data.entry_is_word, math.log(8_000_000.0), math.log(5_000_000.0))
    bounds = list(zip(lo.tolist(), hi.tolist()))

    def obj(th: np.ndarray) -> tuple[float, np.ndarray]:
        return lattice_crf_loss_and_grad(
            th,
            data,
            lam=lam,
            lam_word=lam_word,
            margin=margin,
            unaligned_mass=unaligned_mass,
        )

    f0, _ = obj(theta0)
    res = minimize(
        obj,
        theta0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-8, "gtol": 1e-4},
    )
    cw_out, ww_out = _reconstruct_weights(data, res.x)
    delta = res.x - theta0
    info = {
        "n_entries": data.n_entries,
        "n_clauses": len(data.clauses),
        "skipped_clauses": data.skipped_clauses,
        "f0": float(f0),
        "f_opt": float(res.fun),
        "nit": int(res.nit),
        "success": bool(res.success),
        "max_abs_delta": float(np.max(np.abs(delta))) if len(delta) else 0.0,
        "l2_delta": float(np.linalg.norm(delta)),
        "elapsed_s": round(time.time() - t0, 2),
        "W_d": float(sum(cw_out.values()) + sum(ww_out.values())),
    }
    return cw_out, ww_out, info


def prepare_multitask_lattice_data(
    char_weights: Mapping[tuple[str, str], int],
    word_weights: Mapping[tuple[str, str], int],
    clauses_seq: Sequence[tuple[str, Sequence[str]]],
    *,
    extra_words: Mapping[tuple[str, str], int] | None = None,
    init_extra_mode: str = "cohesion",
) -> MultiTaskLatticeData:
    """Build Multi-Task Lattice CRF data adding gold single-char counts."""
    base = prepare_lattice_crf_data(
        char_weights,
        word_weights,
        clauses_seq,
        extra_words=extra_words,
        init_extra_mode=init_extra_mode,
    )
    pair_cnt: Counter[tuple[int, int]] = Counter()
    b_cnt: dict[int, float] = defaultdict(float)
    for _n, cw_i, all_spans, _gold_spans in base.clauses:
        for _i, _j, bid, geid, span_len in all_spans:
            if span_len == 1 and geid >= 0:
                pair_cnt[(geid, bid)] += cw_i
                b_cnt[bid] += cw_i

    if pair_cnt:
        items = sorted(pair_cnt.items())
        iso_eids = np.array([k[0] for k, _ in items], dtype=np.int32)
        iso_bids = np.array([k[1] for k, _ in items], dtype=np.int32)
        iso_counts = np.array([v for _, v in items], dtype=np.float64)
    else:
        iso_eids = np.empty(0, dtype=np.int32)
        iso_bids = np.empty(0, dtype=np.int32)
        iso_counts = np.empty(0, dtype=np.float64)

    return MultiTaskLatticeData(
        base=base,
        iso_eids=iso_eids,
        iso_bids=iso_bids,
        iso_counts=iso_counts,
        iso_bucket_counts=dict(b_cnt),
    )


def multitask_crf_loss_and_grad(
    theta: np.ndarray,
    mt_data: MultiTaskLatticeData,
    *,
    lam: float = 3.0,
    gamma_iso: float = 0.15,
    margin: float = 0.0,
    unaligned_mass: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Compute exact Multi-Task Lattice CRF objective and gradient:

        J(theta) = NLL_lattice(theta)
                 + gamma_iso * NLL_isolated_char(theta)
                 + 0.5 * lam * ||theta - theta_prior||_2^2
    """
    loss, grad = lattice_crf_loss_and_grad(
        theta,
        mt_data.base,
        lam=lam,
        margin=margin,
        unaligned_mass=unaligned_mass,
    )
    if gamma_iso <= 0.0 or len(mt_data.iso_eids) == 0:
        return loss, grad

    bucket_entries = mt_data.base.bucket_entries
    iso_lse: dict[int, float] = {}
    for bid, cb in mt_data.iso_bucket_counts.items():
        eids = bucket_entries[bid]
        if len(eids) == 1:
            iso_lse[bid] = float(theta[eids[0]])
            grad[eids[0]] += gamma_iso * cb
        else:
            vals = theta[eids]
            m = float(np.max(vals))
            ex = np.exp(vals - m)
            s = float(np.sum(ex))
            iso_lse[bid] = m + math.log(s)
            grad[eids] += (gamma_iso * cb / s) * ex

    iso_nll = 0.0
    for eid, bid, cnt in zip(
        mt_data.iso_eids.tolist(),
        mt_data.iso_bids.tolist(),
        mt_data.iso_counts.tolist(),
    ):
        iso_nll += cnt * (iso_lse[bid] - float(theta[eid]))
        grad[eid] -= gamma_iso * cnt

    return loss + gamma_iso * iso_nll, grad


def fit_multitask_lattice_crf(
    char_weights: Mapping[tuple[str, str], int],
    word_weights: Mapping[tuple[str, str], int],
    clauses_seq: Sequence[tuple[str, Sequence[str]]],
    *,
    lam: float = 3.0,
    gamma_iso: float = 0.15,
    margin: float = 0.0,
    maxiter: int = 80,
    extra_words: Mapping[tuple[str, str], int] | None = None,
    mt_data: MultiTaskLatticeData | None = None,
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int], dict[str, Any]]:
    """Fit Multi-Task Prior-Regularized Lattice CRF via L-BFGS-B."""
    t0 = time.time()
    if mt_data is None:
        mt_data = prepare_multitask_lattice_data(
            char_weights,
            word_weights,
            clauses_seq,
            extra_words=extra_words,
        )
    data = mt_data.base
    unaligned_mass = float(sum(data.unaligned_words.values()))
    theta0 = data.theta_prior.copy()

    lo = np.zeros(data.n_entries, dtype=np.float64)
    hi = np.where(data.entry_is_word, math.log(8_000_000.0), math.log(5_000_000.0))
    bounds = list(zip(lo.tolist(), hi.tolist()))

    def obj(th: np.ndarray) -> tuple[float, np.ndarray]:
        return multitask_crf_loss_and_grad(
            th,
            mt_data,
            lam=lam,
            gamma_iso=gamma_iso,
            margin=margin,
            unaligned_mass=unaligned_mass,
        )

    f0, _ = obj(theta0)
    res_opt = minimize(
        obj,
        theta0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-8, "gtol": 1e-4},
    )
    cw_out, ww_out = _reconstruct_weights(data, res_opt.x)
    info = {
        "n_entries": data.n_entries,
        "n_clauses": len(data.clauses),
        "skipped_clauses": data.skipped_clauses,
        "f0": float(f0),
        "f_opt": float(res_opt.fun),
        "nit": int(res_opt.nit),
        "success": bool(res_opt.success),
        "elapsed_s": round(time.time() - t0, 2),
        "W_d": float(sum(cw_out.values()) + sum(ww_out.values())),
    }
    return cw_out, ww_out, info


def verify_multitask_gradient(
    mt_data: MultiTaskLatticeData,
    *,
    lam: float = 2.0,
    gamma_iso: float = 0.25,
    margin: float = 0.0,
    eps: float = 1e-5,
    n_check: int = 15,
    seed: int = 19,
) -> dict[str, float]:
    """Verify analytic Multi-Task Lattice CRF gradient via central finite differences."""
    rng = np.random.default_rng(seed)
    theta = mt_data.base.theta_prior + rng.normal(0.0, 0.2, size=mt_data.base.n_entries)
    unaligned_mass = float(sum(mt_data.base.unaligned_words.values()))

    touched: set[int] = set(mt_data.iso_eids.tolist())
    for _n, _cw_i, all_sp, gold_sp in mt_data.base.clauses:
        for _i, _j, bid, _geid, _len in all_sp:
            for eid in mt_data.base.bucket_entries[bid]:
                touched.add(int(eid))
        for _i, _j, geid in gold_sp:
            touched.add(int(geid))
    check_ids = sorted(touched)[:n_check]

    _f0, g_ana = multitask_crf_loss_and_grad(
        theta,
        mt_data,
        lam=lam,
        gamma_iso=gamma_iso,
        margin=margin,
        unaligned_mass=unaligned_mass,
    )
    max_rel = 0.0
    max_abs = 0.0
    for eid in check_ids:
        tp = theta.copy()
        tm = theta.copy()
        tp[eid] += eps
        tm[eid] -= eps
        fp, _ = multitask_crf_loss_and_grad(
            tp,
            mt_data,
            lam=lam,
            gamma_iso=gamma_iso,
            margin=margin,
            unaligned_mass=unaligned_mass,
        )
        fm, _ = multitask_crf_loss_and_grad(
            tm,
            mt_data,
            lam=lam,
            gamma_iso=gamma_iso,
            margin=margin,
            unaligned_mass=unaligned_mass,
        )
        g_num = (fp - fm) / (2.0 * eps)
        err = abs(g_num - float(g_ana[eid]))
        rel = err / max(1.0, abs(g_num), abs(float(g_ana[eid])))
        max_abs = max(max_abs, err)
        max_rel = max(max_rel, rel)
    return {"max_abs_err": max_abs, "max_rel_err": max_rel}
