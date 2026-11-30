"""Figures for the final report and blog: H2 ablation, H3 SAEs, and AML per-pattern recall.

Each figure is drawn from a CSV table the analysis already wrote, and each writes a CSV of exactly the
plotted numbers next to it (the table view). Styling (ink, grid, categorical slots) is shared with
``analysis.plots``.

* ``h2_ablation``: per model group, the test-F1 drop of each concept when its top-5 val-selected units
  are mean-ablated (own), the mean drop of the *other* concepts under the same ablation (off-target),
  and the concept's drop under random 5-unit ablations. ``*`` marks concepts where both pre-registered
  tests (A: vs random, B: specificity) are significant after BH-FDR.
* ``h3_sae``: per model group, test AUROC of the best neuron, the best SAE latent (k = 8) and the linear
  probe on all neurons, with the best single degree statistic as a grey tick.
* ``aml_pattern_recall``: test recall per laundering pattern and rung (val-tuned threshold), mean ± sd
  over seeds.

Usage::

    python -m amlinterp.analysis.final_figures --out runs/analysis/final_figures
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from amlinterp.analysis.plots import AXIS, CONCEPT_LABELS, GRID, INK, INK2, MUTED, RUNG_COLORS, RUNG_LABELS, SURFACE  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
"""Categorical slots 1-3 (blue, orange, aqua), the same steps as ``plots.RUNG_COLORS``."""
GROUP_LABELS = {"R0 L6": "R0 GIN", "R1 L6": "R1 +reverse", "R2 L6": "R2 +ports", "R3 L6": "R3 +ego IDs (6 layers)",
                "R3 L7": "R3 +ego IDs (7 layers)"}
PATTERNS = ("FAN-IN", "FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", "BIPARTITE", "STACK", "RANDOM", "none")


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write(rows: list[dict], path: Path) -> None:
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _style(ax, ygrid: bool = True) -> None:
    ax.set_facecolor(SURFACE)
    if ygrid:
        ax.grid(True, axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.tick_params(labelsize=7, colors=INK2, length=0)
    for side, sp in ax.spines.items():
        sp.set_visible(side in ("left", "bottom"))
        sp.set_color(AXIS)
        sp.set_linewidth(0.6)


def _save(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), facecolor=SURFACE)
    fig.savefig(path.with_suffix(".pdf"), facecolor=SURFACE)
    plt.close(fig)


def h2_ablation(summary_csv: Path, stats_csv: Path, path: Path, k: int = 5) -> list[dict]:
    """Grouped bars of own / off-target / random-set F1 drops per concept, one panel per model group."""
    summ = {(r["rung"], r["layers"], r["concept"]): r for r in _read(summary_csv)}
    stats = {(r["rung"], r["layers"], r["concept"], r["k"], r["test"]): r for r in _read(stats_csv)}
    groups = sorted({(r, l) for r, l, _ in summ})
    concepts = [c for c in CONCEPT_LABELS if any(c == key[2] for key in summ)]
    rows = []
    fig, axes = plt.subplots(len(groups), 1, figsize=(9.2, 1.75 * len(groups)), dpi=200, sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(len(concepts))
    w = 0.26
    for ax, (rung, layers) in zip(axes, groups):
        _style(ax)
        own, off, rnd, sig = [], [], [], []
        for c in concepts:
            s = summ[(rung, layers, c)]
            a = stats[(rung, layers, c, str(k), "A_vs_random")]
            b = stats[(rung, layers, c, str(k), "B_specificity")]
            o = float(s[f"delta_top{k}_own"])
            own.append(o)
            off.append(float(s[f"delta_top{k}_offtarget"]))
            rnd.append(o - float(a["mean_diff"]))
            sig.append(a["significant"] == "True" and b["significant"] == "True")
            rows.append({"group": f"{rung} L{layers}", "concept": c, "own_drop": round(own[-1], 3),
                         "offtarget_drop": round(off[-1], 3), "random_set_drop": round(rnd[-1], 3),
                         "A_and_B_significant": sig[-1]})
        for i, (vals, lab) in enumerate(((own, f"own concept (top-{k} units)"), (off, "other concepts (same ablation)"),
                                         (rnd, f"own concept (random {k} units)"))):
            ax.bar(x + (i - 1) * w, vals, w * 0.92, color=SERIES[i], label=lab, zorder=2)
        for xi, (o, sg) in enumerate(zip(own, sig)):
            if sg:
                ax.text(xi - w, max(o, 0) + 1.0, "*", ha="center", va="bottom", fontsize=9, color=INK)
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
        ax.set_ylim(-3, 64)
        ax.set_title(GROUP_LABELS.get(f"{rung} L{layers}", f"{rung} L{layers}"), fontsize=8, color=INK, loc="left", pad=2)
        ax.set_ylabel("F1 drop (pts)", fontsize=7, color=INK2)
    axes[-1].set_xticks(x, [CONCEPT_LABELS[c] for c in concepts])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"H2: mean-ablating a concept's top-{k} units (chosen on val) drops that concept's test F1\n"
                 "mean of 10 seeds; * = both pre-registered tests significant (BH-FDR q = 0.05)",
                 fontsize=8.5, color=INK, x=0.01, ha="left", y=0.995)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.955), frameon=False, fontsize=7,
               labelcolor=INK2, ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.962))
    _save(fig, path)
    _write(rows, path)
    return rows


def h3_sae(table_csv: Path, path: Path, k: int = 8) -> list[dict]:
    """Dot plot of test AUROC (neuron / best SAE latent / probe) per concept, one panel per model group."""
    table = _read(table_csv)
    groups = list(dict.fromkeys(r["group"] for r in table))
    concepts = [c for c in CONCEPT_LABELS if any(r["concept"] == c for r in table)]
    by = {(r["group"], r["concept"]): r for r in table}
    rows = []
    fig, axes = plt.subplots(len(groups), 1, figsize=(9.2, 1.75 * len(groups)), dpi=200, sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(len(concepts))
    pools = (("neuron", "best single neuron"), (f"sae_k{k}", f"best single SAE latent (k = {k})"),
             ("probe_hidden", "linear probe on all neurons"))
    for ax, g in zip(axes, groups):
        _style(ax)
        for xi, c in enumerate(concepts):
            r = by[(g, c)]
            ax.plot([xi - 0.32, xi + 0.32], [float(r["degree_stat_mean"])] * 2, color=MUTED, linewidth=1.4,
                    solid_capstyle="round", zorder=1)
            rows.append({"group": g, "concept": c, "degree_stat": r["degree_stat_mean"],
                         **{p: r[f"{p}_mean"] for p, _ in pools}})
        for i, (p, lab) in enumerate(pools):
            vals = [float(by[(g, c)][f"{p}_mean"]) for c in concepts]
            ax.scatter(x + (i - 1) * 0.18, vals, s=22, color=SERIES[i], edgecolors=SURFACE, linewidths=1.0,
                       label=lab, zorder=3)
        ax.set_ylim(0.48, 1.02)
        ax.set_title(GROUP_LABELS.get(g, g), fontsize=8, color=INK, loc="left", pad=2)
        ax.set_ylabel("test AUROC", fontsize=7, color=INK2)
    axes[-1].set_xticks(x, [CONCEPT_LABELS[c] for c in concepts])
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=1.4))
    labels.append("best degree statistic")
    fig.suptitle("H3: the best SAE latent never beats the best neuron (units chosen on val, scored on test; "
                 "mean of 10 seeds)", fontsize=8.5, color=INK, x=0.01, ha="left", y=0.995)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.97), frameon=False, fontsize=7,
               labelcolor=INK2, ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    _save(fig, path)
    _write(rows, path)
    return rows


def aml_pattern_recall(table_csv: Path, path: Path) -> list[dict]:
    """Grouped bars of test recall per laundering pattern, one bar per rung, sd as a thin whisker."""
    table = {r["group"]: r for r in _read(table_csv)}
    pats = [p for p in PATTERNS if p in table]
    rungs = [r for r in RUNG_COLORS if f"{r}_mean" in table[pats[0]]]
    rows = []
    fig, ax = plt.subplots(figsize=(9.2, 3.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    x = np.arange(len(pats))
    w = 0.8 / len(rungs)
    for i, rung in enumerate(rungs):
        m = np.array([float(table[p][f"{rung}_mean"]) for p in pats])
        sd = np.array([float(table[p][f"{rung}_sd"]) for p in pats])
        xs = x + (i - (len(rungs) - 1) / 2) * w
        ax.bar(xs, m, w * 0.9, color=RUNG_COLORS[rung], label=RUNG_LABELS[rung], zorder=2)
        ax.errorbar(xs, m, yerr=sd, fmt="none", ecolor=INK2, elinewidth=0.7, capsize=0, zorder=3)
        rows += [{"pattern": p, "rung": rung, "recall_mean": mm, "recall_sd": ss} for p, mm, ss in zip(pats, m, sd)]
    ticks = [f"{p.lower()}\n{table[p]['n_tx']} tx" + (f" ({table[p]['n_attempts']})" if table[p]["n_attempts"] else "")
             for p in pats]
    ax.set_xticks(x, ticks)
    ax.set_ylim(0, 100)
    ax.set_ylabel("test recall (%)", fontsize=7.5, color=INK2)
    ax.legend(loc="upper right", frameon=False, fontsize=7, labelcolor=INK2, ncol=4)
    fig.suptitle("AML HI-Small: recall per laundering pattern (val-tuned threshold; mean ± sd over seeds; "
                 "tx (attempts) in the test split)", fontsize=8.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, path)
    _write(rows, path)
    return rows


def main() -> None:
    """CLI entry point; see the module docstring."""
    p = argparse.ArgumentParser(description="Final-report figures (H2, H3, AML per-pattern recall).")
    a = Path("runs/analysis")
    p.add_argument("--out", type=Path, default=a / "final_figures")
    p.add_argument("--ablation-summary", type=Path, default=a / "ablation_synth_10seeds_summary.csv")
    p.add_argument("--ablation-stats", type=Path, default=a / "ablation_synth_stats_10seeds.csv")
    p.add_argument("--sae-table", type=Path, default=a / "sae_synth_table_auroc.csv")
    p.add_argument("--recall-table", type=Path, default=a / "pattern_recall_table_5seeds_val_tuned.csv")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    h2_ablation(args.ablation_summary, args.ablation_stats, args.out / "h2_ablation")
    h3_sae(args.sae_table, args.out / "h3_sae")
    aml_pattern_recall(args.recall_table, args.out / "aml_pattern_recall")
    print(f"wrote {args.out}/{{h2_ablation,h3_sae,aml_pattern_recall}}.{{png,pdf,csv}}")


if __name__ == "__main__":
    main()
