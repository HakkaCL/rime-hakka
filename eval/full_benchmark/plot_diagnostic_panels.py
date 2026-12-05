#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DIALECTS = (
    ("hakka_huiyang", "HY", "huiyang"),
    ("hakka_dabu", "DB", "dabu"),
    ("hakka_xingning", "XN", "xingning"),
    ("hakka_meixian", "MX", "meixian"),
    ("hakka_changting", "CT", "changting"),
)


def build_figure(results: dict) -> plt.Figure:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
    })
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(13.6, 5.4),
        gridspec_kw={"width_ratios": (1.0, 1.32)},
        constrained_layout=True,
    )

    baselines = results["baselines_v3"]
    ablations = results["single_factor_ablations"]["main"]
    labels = []
    full_gains = []
    post_gains = []
    markers = []
    for sid, short, source in DIALECTS:
        base = baselines["dialects"][sid]["systems"]["B5_local_norm"]["char_acc"]
        full = baselines["dialects"][sid]["systems"]["HEBV_full"]["char_acc"]
        post = ablations["dialects"][sid]["systems"]["Abl_no_S4_post_only"]["char_acc"]
        train_n = results["corpus"]["leakage"]["source_sizes"][source]["N_s_train"]
        labels.append(f"{short}\n({train_n / 1000:.1f}k)" if train_n < 100_000 else f"{short}\n({train_n / 1000:.0f}k)")
        full_gains.append(100 * (full - base))
        post_gains.append(100 * (post - base))
        p = baselines["bootstrap"]["metrics"]["char_acc"][sid]["B5_local_norm"]["p_value"]
        markers.append("‡" if p <= 0.001 else ("*" if p < 0.05 else ""))
    base = baselines["macro"]["B5_local_norm"]["char_acc"]
    labels.append("Macro\n(5-dial.)")
    full_gains.append(100 * (baselines["macro"]["HEBV_full"]["char_acc"] - base))
    post_gains.append(100 * (ablations["macro"]["Abl_no_S4_post_only"]["char_acc"] - base))
    p = baselines["bootstrap"]["metrics"]["char_acc"]["macro"]["B5_local_norm"]["p_value"]
    markers.append("‡" if p <= 0.001 else ("*" if p < 0.05 else ""))

    x = np.arange(len(labels))
    width = 0.36
    left.bar(x - width / 2, post_gains, width, color="#b8bec7", label="$-$S4$_{post}$ vs. Local MLE")
    left.bar(x + width / 2, full_gains, width, color="#3478a7", label="HEB-V (Full) vs. Local MLE")
    left.axhline(0, color="#333333", linewidth=0.8)
    for i, (value, marker) in enumerate(zip(full_gains, markers)):
        y = value + (0.16 if value >= 0 else -0.34)
        left.text(i + width / 2, y, f"{value:+.2f}{marker}", ha="center", fontsize=7.5)
    left.set_xticks(x, labels)
    left.set_ylabel("Δ character accuracy vs. Local MLE (norm.), pp")
    left.set_title("(a) Resource-regime calibration")
    left.set_ylim(min(post_gains + full_gains) - 1.0, max(post_gains + full_gains) + 1.2)
    left.grid(axis="y", color="#dddddd", linewidth=0.5)
    left.set_axisbelow(True)
    left.legend(loc="upper left", fontsize=7.3, frameon=False)
    left.text(0.99, 0.02, r"* raw $p<0.05$;  ‡ raw $p\leq0.001$", transform=left.transAxes, ha="right", fontsize=7)
    left.spines[["top", "right"]].set_visible(False)

    controls = results["functional_regression"]["negative_controls"]
    system_specs = (
        ("Unguarded_pool", "Unguarded pooling", "#c64b4b", "x"),
        ("B7_hier_dirichlet_interp", "Hier. interpolation B7", "#d08331", "^"),
        ("B5_local_norm", "Local MLE (norm.)", "#795a9a", "s"),
        ("HEBV_full", "HEB-V (Full)", "#2472a4", "o"),
    )
    counts = {}
    for name, _, _, _ in system_specs:
        counts[name] = sum(c["systems"][name]["rank"] <= 3 for c in controls)
    ylabels = []
    for i, control in enumerate(controls):
        dial = control["dialect"].removeprefix("hakka_").upper()
        description = {
            ("渠", "ki"): "canal",
            ("毋", "vu"): "literary neg",
            ("食", "ci"): "archaic eat",
            ("汝", "i"): "literary",
        }[(control["char"], control["reading"])]
        ylabels.append(f"{dial} {control['reading']} ({description})")
        for j, (name, label, color, marker) in enumerate(system_specs):
            entry = control["systems"][name]
            rank = entry["rank"]
            bucket_n = entry["bucket_n"]
            depth = 100 * (rank - 1) / max(1, bucket_n - 1)
            y = len(controls) - 1 - i + (1.5 - j) * 0.17
            right.scatter(depth, y, s=28, color=color, marker=marker, zorder=3)
            right.text(depth + 1.3, y, f"#{rank}", va="center", fontsize=6.2, color=color)
    for j, (name, label, color, marker) in enumerate(system_specs):
        right.scatter([], [], s=34, color=color, marker=marker, label=f"{label} ({counts[name]}/8 top-3)")
    right.set_yticks(range(len(controls)), ylabels[::-1])
    right.set_xlim(-3, 105)
    right.set_ylim(-0.8, len(controls) - 0.2)
    right.set_xlabel("Candidate rank depth in bucket (%; higher is safer)")
    right.set_title("(b) Negative-control safety")
    right.grid(axis="x", color="#dddddd", linewidth=0.5)
    right.set_axisbelow(True)
    right.legend(loc="lower right", fontsize=7.0, frameon=False)
    right.spines[["top", "right"]].set_visible(False)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "eval/results_canonical.json")
    parser.add_argument("--output", type=Path, default=ROOT / "paper/acl/figures/diagnostic_panels.pdf")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    fig = build_figure(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, format="pdf", bbox_inches="tight")
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.preview, dpi=180, bbox_inches="tight")
    print(json.dumps({
        "output": str(args.output),
        "preview": str(args.preview) if args.preview else None,
        "negative_controls": len(results["functional_regression"]["negative_controls"]),
    }, indent=2))


if __name__ == "__main__":
    main()
