# Evaluation and Reproducibility Suite (`eval/`)

This directory contains the two-tier reproducible evaluation artifacts accompanying the HEB-V paper (*Zero-Mandarin-Prior Weight Calibration for Multi-Dialect Hakka Input Methods*).

## Files

| File | Description |
|---|---|
| `public_audit.py` | **Tier 1 (zero external corpora)**: runnable directly from a fresh clone of `rime-hakka`; verifies all 10 production dictionaries (207,140 entries), 75 functional regression targets, 8 negative-control probes, and 15 gold-G2P Standard Huiyang probes via exact Rime unigram Viterbi decoding. |
| `huiyang_gold_probes.json` | Complete inputs, toned/toneless syllable sequences, and gold Traditional Han strings for the 15 hand-verified Standard Huiyang diagnostic probes (16 clauses, 48 characters). |
| `results_canonical.json` | Complete machine-readable canonical numbers backing every table and figure in the paper (80/20 zero-leakage baselines, 13 single-factor ablations + joint S4 check, $B=10{,}000$ paired bootstrap CIs & Holm–Bonferroni $p$-values, exact unpruned contextual bigram comparison, LOSO, out-of-corpus Tongyong, functional regression, polyphones, fixed-point convergence, hyperparameter sweeps, and environment provenance). |
| `full_benchmark/` | **Tier 2 (full 80/20 pipeline)**: portable evaluation scripts (`run_experiments.py`, `run_eval_v2.py`, `run_eval_v3_addon.py`) reproducing all zero-leakage 80/20 splits, baselines, single-factor ablations, exact unpruned bigram experiments, and bootstrap statistics when local upstream lexicons, Hakka corpora, and `essay.txt` are available. |
| `full_benchmark/plot_diagnostic_panels.py` | Rebuilds Figure 2 from `results_canonical.json`; requires Matplotlib and writes `paper/acl/figures/diagnostic_panels.pdf` by default. |

## Tier 1: Instant Repo-Only Verification (No External Data Required)

From the repository root:

```bash
python3 scripts/validate_rime.py
python3 eval/public_audit.py
```

`eval/public_audit.py` requires only Python 3.10+ and PyYAML, runs in ~3 seconds, and asserts exact agreement with `results_canonical.json` across:

1. All 10 production `.dict.yaml` entry counts (60,331 character + 146,809 word = 207,140 entries) and exact mass $W_d^{(2)}$;
2. The 10-dialect × 8-pool functional regression suite (74/75 exact Top-1, 43/43 single-reading);
3. All 8 negative-control safety probes (0/8 top-3 intrusions, exact ranks #18–#95);
4. All 15 gold-G2P Standard Huiyang probes on the 100%-prior production dictionary (89.58% char, 81.25% clause EM, 12/15 exact cases, 79.17% Iso@1; under the 80%-train priors reported in the paper, `eval/results_canonical.json` records 87.50% char, 75.00% clause EM, 11/15 exact cases).

## Tier 2: Full Zero-Leakage 80/20 + Exact Unpruned Bigram Benchmark

Because several source dialect reference books are in-copyright, their raw example sentences are not redistributed in this repository (only aggregate counts restricted to openly licensed Hanzi allowlists appear in `data/corpus_priors.tsv`). Researchers who hold local copies of the upstream workspace (`Hagngi-Data`, `Hakka-Char-Tables`, `Hakka-Word-Tables`, `to-hakka`) and official Rime `essay.txt` can reproduce every table end-to-end.

### Path Configuration

`eval/full_benchmark/run_experiments.py` resolves external paths via environment variables with automatic fallbacks:

- `HAKKA_PROJECTS_DIR`: parent directory containing `rime-hakka`, `Hagngi-Data`, `Hakka-Char-Tables`, `Hakka-Word-Tables`, and `to-hakka` (defaults to three levels above `eval/full_benchmark/run_experiments.py`).
- `HAKKA_ESSAY_PATH`: explicit path to official Rime `essay.txt`. If unset, the script checks `$HAKKA_PROJECTS_DIR/rime-essay/essay.txt`, `$HAKKA_PROJECTS_DIR/Hagngi-Data/_scratch/rime-paper/essay.txt`, and `eval/full_benchmark/essay.txt` in order.
- `HAKKA_EVAL_OUT_DIR`: directory for generated JSON/Markdown reports (defaults to `eval/full_benchmark/`; set to a temporary directory to keep the git worktree clean).

### Commands

```bash
export HAKKA_PROJECTS_DIR=/path/to/parent-directory
export HAKKA_ESSAY_PATH=/path/to/essay.txt           # optional if placed in fallback location
export HAKKA_EVAL_OUT_DIR=/tmp/hebv-eval-out         # optional: keep repo worktree clean

# Smoke check (~8s): verifies 857,448 corpus cells, 207,140 production weights, and 0 test leakage
python3 eval/full_benchmark/run_eval_v2.py --smoke

# Full Tier 2 run (68 + 196 = 264 automated assertions)
python3 eval/full_benchmark/run_eval_v2.py
python3 eval/full_benchmark/run_eval_v3_addon.py
```

### Verified Reference Environment & Upstream Commits

Both Tier 1 and Tier 2 pipelines were verified end-to-end under the following pinned environment (also recorded in `eval/results_canonical.json` under `protocol.environment`):

- **Runtime**: Python `3.12.7`, PyYAML `6.0.1`, NumPy `1.26.4`
- **Upstream repository commits**:
  - `rime-hakka` base: `bf47086`
  - `Hagngi-Data`: `e83d933`
  - `Hakka-Char-Tables`: `a5e105d`
  - `Hakka-Word-Tables`: `0fb272f`
  - `to-hakka`: `8dc5014`
- **Verified assertion counts**:
  - `run_eval_v2.py`: **68/68** assertions passed.
  - `run_eval_v3_addon.py`: **196/196** assertions passed, including 0/219 mismatches against brute-force $O(|A|\cdot|C|)$ unpruned bigram Viterbi and 0/10,244 sequence mismatches at $\mu=0$.

### Fixed Protocol Constants

- **80/20 utterance split**: `seed=42` with cross-source verbatim Han-string decontamination (6,720 test utterances vs. 114,844 training strings, 0 overlaps).
- **Internal development split** (hyperparameters and bigram weight $\mu$): 10% carved strictly from the 80% training splits (`seed=42`); for bigram $\mu$ selection, **both** the dev unigram base table (`B5_local_norm`) and dev bigram counts are estimated strictly on the remaining 90% sub-train split (zero dev exposure).
- **Bigram decoder**: exact unpruned bigram Viterbi over all dictionary candidates and all active ending-character states via exact backoff decomposition (zero top-$K$ truncation, zero beam state pruning); beam-pruning sensitivity across $(25,25)$, $(50,50)$, and exact $(\infty,\infty)$ is also logged in `results_canonical.json` ($\le 0.01$ pp max drift).
- **Paired utterance-level bootstrap**: $B = 10{,}000$, `seed=123`, floor $p = 2/(B+1) \approx 0.0002$, with five-dialect Holm–Bonferroni family correction.
