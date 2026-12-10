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
* ``untrained_vs_trained``: best-neuron test AUROC per rung and concept for randomly initialized models
  (left) and trained models (right), on the synthetic benchmark, Ethereum and AMLworld. It separates the
  detectors the architecture provides for free from the ones training learns.
* ``real_h2``: real-data mean ablation, the test-F1 drop of a concept's top-5 units in excess of random
  5-unit sets, per rung and concept; ``*`` = significant after BH-FDR.
* ``unit_maps``: single-unit ablation on the real data: how the damage is spread over units, and whether
  a random 5-unit set's damage is that of the worst single unit inside it.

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


REAL_CONCEPTS = {
    "eth": ["deg_in", "deg_out", "fan_in", "fan_out", "C2", "C3", "phishing"],
    "aml": ["dst_deg_in", "src_deg_out", "dst_fan_in", "src_fan_out", "C2", "C3", "laundering"],
}
REAL_LABELS = {"dst_deg_in": "deg-in (dst)", "src_deg_out": "deg-out (src)", "dst_fan_in": "fan-in (dst)",
               "src_fan_out": "fan-out (src)", "phishing": "label: phishing", "laundering": "label: laundering"}
PATTERN_LABELS = {p: p.lower() for p in PATTERNS}
RUNGS = ("R0", "R1", "R2", "R3")


def _label(c: str) -> str:
    return REAL_LABELS.get(c, CONCEPT_LABELS.get(c, PATTERN_LABELS.get(c, c)))


def _heat(ax, values: np.ndarray, cols: list[str], cmap: str, vmin: float, vmax: float, fmt: str = "{:.2f}",
          stars: np.ndarray | None = None):
    """Rung x concept heatmap with every cell labeled (so the figure reads without the color scale)."""
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), [_label(c) for c in cols], rotation=40, ha="right", fontsize=6.5, color=INK2)
    ax.set_yticks(range(len(RUNGS)), [RUNG_LABELS[r] for r in RUNGS], fontsize=6.5, color=INK2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    mid = (vmin + vmax) / 2
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isnan(v):
                continue
            dark = (v > vmin + 0.7 * (vmax - vmin)) if cmap == "Blues" else abs(v - mid) > 0.6 * (vmax - mid)
            txt = fmt.format(v) + ("*" if stars is not None and stars[i, j] else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6, color=SURFACE if dark else INK)
    return im


def untrained_vs_trained(synth_csv: Path, real_csv: Path, path: Path) -> list[dict]:
    """Best-neuron test AUROC, random initialization vs trained, for the three datasets (rung x concept)."""
    synth = _read(synth_csv)
    real = [r for r in _read(real_csv) if r["group"] == "struct"]
    panels = [("Synthetic, 6 layers", 10, list(CONCEPT_LABELS), {(r["rung"], r["concept"]): r for r in synth}),
              ("Ethereum, 2 layers", 5, REAL_CONCEPTS["eth"],
               {(r["rung"], r["concept"]): r for r in real if r["dataset"] == "eth"}),
              ("AMLworld HI-Small, 2 layers", 5, REAL_CONCEPTS["aml"],
               {(r["rung"], r["concept"]): r for r in real if r["dataset"] == "aml"})]
    rows = []
    fig, axes = plt.subplots(3, 2, figsize=(9.2, 7.0), dpi=200, gridspec_kw={"hspace": 0.75, "wspace": 0.06})
    fig.subplots_adjust(top=0.9, bottom=0.08, left=0.1, right=0.9)
    fig.patch.set_facecolor(SURFACE)
    for (title, n_seeds, cols, by), pair in zip(panels, axes):
        for k, (key, name) in enumerate((("untrained", f"{title}: random initialization (3 inits)"),
                                         ("trained", f"trained ({n_seeds} seeds)"))):
            vals = np.array([[float(by[(r, c)][key]) if (r, c) in by else np.nan for c in cols] for r in RUNGS])
            im = _heat(pair[k], vals, cols, "Blues", 0.5, 1.0)
            pair[k].set_title(name, fontsize=7.5, color=INK, loc="left", pad=3)
            if k:
                pair[k].set_yticks([])
            rows += [{"dataset": title.split(",")[0], "state": key, "rung": r, "concept": c, "auroc": vals[i, j]}
                     for i, r in enumerate(RUNGS) for j, c in enumerate(cols)]
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("test AUROC of the best single neuron (chosen on val)", fontsize=6.5, color=INK2)
    cb.ax.tick_params(labelsize=6, colors=INK2, length=0)
    fig.suptitle("Degree and fan detectors come with the architecture; cycle and pattern detectors are learned\n"
                 "(the same rule scores untrained and trained models; 0.5 = chance)",
                 fontsize=8.5, color=INK, x=0.01, ha="left", y=0.985)
    _save(fig, path)
    _write(rows, path)
    return rows


def real_h2(tests_csv: Path, path: Path) -> list[dict]:
    """Excess test-F1 drop of each concept's top-5 units over random 5-unit sets (rung x concept), real data."""
    tests = {(r["dataset"], r["rung"], r["concept"]): r for r in _read(tests_csv)}
    panels = [("Ethereum: structural concepts (5 seeds)", "eth", [f"struct:{c}" for c in REAL_CONCEPTS["eth"]]),
              ("AMLworld: structural concepts (5 seeds)", "aml", [f"struct:{c}" for c in REAL_CONCEPTS["aml"]]),
              ("AMLworld: laundering patterns, within laundering (5 seeds)", "aml",
               [f"pattern:{p}" for p in PATTERNS if p != "none"])]
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.6), dpi=200, gridspec_kw={"width_ratios": [7, 7, 8], "wspace": 0.12})
    fig.subplots_adjust(top=0.8, bottom=0.27, left=0.09, right=0.92)
    fig.patch.set_facecolor(SURFACE)
    for ax, (title, ds, keys) in zip(axes, panels):
        vals = np.array([[float(tests[(ds, r, k)]["excess_delta_f1"]) if (ds, r, k) in tests else np.nan for k in keys]
                         for r in RUNGS])
        sig = np.array([[(ds, r, k) in tests and float(tests[(ds, r, k)]["q"]) < 0.05 for k in keys] for r in RUNGS])
        im = _heat(ax, vals, [k.split(":", 1)[1] for k in keys], "RdBu_r", -40, 40, fmt="{:.0f}", stars=sig)
        ax.set_title(title, fontsize=7.2, color=INK, loc="left", pad=3)
        if ax is not axes[0]:
            ax.set_yticks([])
        rows += [{"dataset": ds, "rung": r, "concept": k, "excess_delta_f1": round(vals[i, j], 3), "q_below_0.05": bool(sig[i, j])}
                 for i, r in enumerate(RUNGS) for j, k in enumerate(keys)]
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("excess F1 drop (pts)", fontsize=6.5, color=INK2)
    cb.ax.tick_params(labelsize=6, colors=INK2, length=0)
    fig.suptitle("Real data, H2: test-F1 drop from mean-ablating a concept's top-5 units, minus the drop from random "
                 "5-unit sets\n* = one-sided t-test over seeds significant after BH-FDR (q < 0.05); "
                 "Ethereum seeds 4-5 were added after the pre-registered 3-seed test",
                 fontsize=8, color=INK, x=0.01, ha="left", y=0.98)
    _save(fig, path)
    _write(rows, path)
    return rows


def unit_maps(maps_dir: Path, real_dir: Path, path: Path) -> list[dict]:
    """Single-unit ablation: sorted damage curves (left) and random-set damage vs worst single unit (right)."""
    import json
    runs: dict[str, dict] = {}
    for f in sorted(Path(maps_dir).glob("*_h[0-9].json")):
        m = json.loads(f.read_text())
        r = runs.setdefault(m["run_id"], {"dataset": "eth" if m["dataset"] == "eth" else "aml", "rung": m["rung"], "single": {}})
        r["single"] |= {f"h{m['layer']}:{u}": d for u, d in enumerate(m["delta_f1"])}
        r["clean"] = m["clean_test"]["f1"]
    names = {"aml": "AMLworld", "eth": "Ethereum"}
    colors = {"aml": SERIES[0], "eth": SERIES[1]}
    rows = []
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.2), dpi=200, gridspec_kw={"wspace": 0.25})
    fig.patch.set_facecolor(SURFACE)
    _style(a)
    _style(b)
    b.grid(True, axis="x", color=GRID, linewidth=0.6, zorder=0)
    for run_id, r in sorted(runs.items()):
        if r["rung"] == "R0":
            continue
        frac = 100 * np.sort(np.array(list(r["single"].values())))[::-1][:20] / r["clean"]
        a.plot(np.arange(1, len(frac) + 1), frac, color=colors[r["dataset"]], linewidth=1.0, alpha=0.55, zorder=2)
        real = Path(real_dir) / f"{run_id}.json"
        if real.exists():
            for st in json.loads(real.read_text())["ablation"]["random"]:
                worst = max(r["single"][u] for u in st["units"])
                b.scatter(worst, st["delta_f1"], s=9, color=colors[r["dataset"]], alpha=0.6, linewidths=0, zorder=3)
                rows.append({"run_id": run_id, "dataset": r["dataset"], "rung": r["rung"], "units": " ".join(st["units"]),
                             "set_delta_f1": st["delta_f1"], "worst_single_delta_f1": worst})
    a.set_xlabel("units, ranked by the damage of ablating them alone", fontsize=7, color=INK2)
    a.set_ylabel("test-F1 drop (% of the clean F1)", fontsize=7, color=INK2)
    a.set_xticks([1, 5, 10, 15, 20])
    a.set_title("A few units carry each model (R1-R3, every seed; 128 units each)", fontsize=7.5, color=INK, loc="left")
    lim = max(max(x["set_delta_f1"] for x in rows), max(x["worst_single_delta_f1"] for x in rows)) + 3
    b.plot([-5, lim], [-5, lim], color=MUTED, linewidth=1.0, zorder=1)
    b.set_xlim(-5, lim)
    b.set_ylim(-8, lim)
    b.set_xlabel("F1 drop of the worst single unit in the set (pts)", fontsize=7, color=INK2)
    b.set_ylabel("F1 drop of the random 5-unit set (pts)", fontsize=7, color=INK2)
    b.set_title("A random set hurts as much as its worst unit (grey: y = x)", fontsize=7.5, color=INK, loc="left")
    handles = [plt.Line2D([], [], color=colors[d], linewidth=1.5) for d in ("aml", "eth")]
    fig.legend(handles, [names["aml"], names["eth"]], loc="upper right", frameon=False, fontsize=7, labelcolor=INK2, ncol=2)
    fig.suptitle("Single-unit mean ablation on the real data (test F1 at the val-tuned threshold)",
                 fontsize=8.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, path)
    _write(rows, path)
    return rows


def main() -> None:
    """CLI entry point; see the module docstring."""
    p = argparse.ArgumentParser(description="Final-report figures (see the module docstring).")
    a = Path("runs/analysis")
    p.add_argument("--out", type=Path, default=a / "final_figures")
    p.add_argument("--ablation-summary", type=Path, default=a / "ablation_synth_10seeds_summary.csv")
    p.add_argument("--ablation-stats", type=Path, default=a / "ablation_synth_stats_10seeds.csv")
    p.add_argument("--sae-table", type=Path, default=a / "sae_synth_table_auroc.csv")
    p.add_argument("--recall-table", type=Path, default=a / "pattern_recall_table_5seeds_val_tuned.csv")
    p.add_argument("--untrained-synth", type=Path, default=a / "untrained_synth_table" / "untrained_synth.csv")
    p.add_argument("--untrained-real", type=Path, default=a / "real_tables_untrained" / "trained_vs_untrained.csv")
    p.add_argument("--real-h2", type=Path, default=a / "real_tables_eth5" / "real_tests_h2.csv")
    p.add_argument("--unit-maps", type=Path, default=a / "unit_maps")
    p.add_argument("--real-dir", type=Path, default=a / "real")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    h2_ablation(args.ablation_summary, args.ablation_stats, args.out / "h2_ablation")
    h3_sae(args.sae_table, args.out / "h3_sae")
    aml_pattern_recall(args.recall_table, args.out / "aml_pattern_recall")
    untrained_vs_trained(args.untrained_synth, args.untrained_real, args.out / "untrained_vs_trained")
    real_h2(args.real_h2, args.out / "real_h2")
    unit_maps(args.unit_maps, args.real_dir, args.out / "unit_maps")
    print(f"wrote {args.out}/{{h2_ablation,h3_sae,aml_pattern_recall,untrained_vs_trained,real_h2,unit_maps}}.{{png,pdf,csv}}")


if __name__ == "__main__":
    main()
