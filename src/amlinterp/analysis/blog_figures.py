"""Simplified figures for the Medium post: one idea per figure, written for readers new to graph ML.

The report figures (``analysis.final_figures``, ``analysis.plots``) show every rung, seed group and test.
These versions keep only what a sentence in the post needs, and read from the CSVs those modules wrote:

* ``ladder_diagram``: what one account can see at each rung (a schematic, no data).
* ``untrained_vs_trained``: per concept, the best neuron of a randomly initialized vs a trained model, at
  the rung where theory says the concept becomes detectable (synthetic and real data).
* ``ablation_r3``: synthetic R3, test-F1 drop of a concept when its top-5 neurons or 5 random neurons are
  mean-ablated.
* ``sae_r3``: synthetic R3, best single neuron vs best single SAE latent per concept.
* ``unit_concentration``: real data, how much test F1 each of a model's most important units carries.

It also copies three report figures that are already simple (dissection heatmap, layer heatmap, AML
recall per pattern), so ``docs/blog/figures`` holds every figure of the post under its number.

Usage::

    python -m amlinterp.analysis.blog_figures --out docs/blog/figures
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch  # noqa: E402

from amlinterp.analysis.final_figures import REAL_LABELS, SERIES, _read, _style  # noqa: E402
from amlinterp.analysis.plots import AXIS, CONCEPT_LABELS, GRID, INK, INK2, MUTED, SURFACE, UNLOCKED_AT  # noqa: E402

NAMES = {**CONCEPT_LABELS, **REAL_LABELS, "C2": "2-cycle", "C3": "3-cycle", "C4": "4-cycle", "C5": "5-cycle",
         "C6": "6-cycle", "scatter_gather": "scatter-gather", "biclique": "biclique", "deg_in": "in-degree",
         "deg_out": "out-degree", "fan_in": "fan-in", "fan_out": "fan-out", "phishing": "phishing label",
         "laundering": "laundering label", "src_deg_out": "out-degree", "src_fan_out": "fan-out",
         "dst_deg_in": "in-degree", "dst_fan_in": "fan-in"}


def _save(fig, path: Path) -> None:
    fig.savefig(path, facecolor=SURFACE, dpi=200)
    plt.close(fig)


def ladder_diagram(path: Path) -> None:
    """Four copies of one small neighborhood; blue arrows are the messages account v receives at that rung."""
    pos = {"v": (0.0, 0.0), "a": (-1.0, 0.85), "b": (1.0, 0.85), "c": (-1.0, -0.85), "d": (1.0, -0.85)}
    edges = [("a", "v", 0.2), ("a", "v", -0.2), ("c", "v", 0.0), ("v", "b", 0.0), ("v", "d", 0.0), ("b", "a", 0.0)]
    panels = [("R0: GIN", "hears who pays it", {0, 1, 2}),
              ("R1: + reverse messages", "also hears who it pays", {0, 1, 2, 3, 4}),
              ("R2: + port numbers", "sees that a paid twice", {0, 1, 2, 3, 4}),
              ("R3: + ego ID", "notices the loop v→b→a→v", {0, 1, 2, 3, 4})]
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.7))
    fig.patch.set_facecolor(SURFACE)
    for k, (ax, (title, sub, live)) in enumerate(zip(axes, panels)):
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.axis("off")
        for i, (u, w, rad) in enumerate(edges):
            loop = k == 3 and i in (0, 3, 5)
            color = SERIES[1] if loop else (SERIES[0] if i in live else GRID)
            ax.add_patch(FancyArrowPatch(pos[u], pos[w], connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                         mutation_scale=10, linewidth=1.8, color=color, shrinkA=12, shrinkB=12))
        for n, (x, y) in pos.items():
            marked = k == 3 and n == "v"
            ax.add_patch(Circle((x, y), 0.21, facecolor=SERIES[1] if marked else SURFACE, edgecolor=INK, linewidth=1.2))
            ax.text(x, y, n, ha="center", va="center", fontsize=9, color=SURFACE if marked else INK)
        if k == 2:
            ax.text(-0.95, 0.3, "port 1", fontsize=7, color=INK2, ha="center")
            ax.text(-0.95, -0.3, "port 2", fontsize=7, color=INK2, ha="center")
        ax.set_title(f"{title}\n{sub}", fontsize=8, color=INK, loc="center")
    fig.tight_layout()
    _save(fig, path)


def untrained_vs_trained(synth_csv: Path, real_csv: Path, path: Path) -> None:
    """Dumbbells: untrained (grey) and trained (blue) best-neuron AUROC per concept, at the rung that unlocks it."""
    synth = {(r["rung"], r["concept"]): r for r in _read(synth_csv)}
    real = {(r["dataset"], r["rung"], r["concept"]): r for r in _read(real_csv) if r["group"] == "struct"}
    groups = [("Synthetic graphs", [(c, synth[(UNLOCKED_AT[c], c)]) for c in UNLOCKED_AT]),
              ("Ethereum", [(c, real[("eth", r, c)]) for c, r in
                            (("deg_out", "R1"), ("fan_out", "R1"), ("C2", "R3"), ("phishing", "R3"))]),
              ("AMLworld", [(c, real[("aml", r, c)]) for c, r in
                            (("src_deg_out", "R1"), ("src_fan_out", "R1"), ("C2", "R3"), ("C3", "R3"), ("laundering", "R3"))])]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [11, 4, 5], "wspace": 0.08}, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (title, items) in zip(axes, groups):
        _style(ax)
        for x, (c, r) in enumerate(items):
            u, t = float(r["untrained"]), float(r["trained"])
            ax.plot([x, x], [u, t], color=AXIS, linewidth=1.5, zorder=1)
            ax.scatter([x], [u], s=36, color=MUTED, zorder=2, label="random initialization" if x == 0 else None)
            ax.scatter([x], [t], s=36, color=SERIES[0], zorder=3, label="trained" if x == 0 else None)
        ax.set_xticks(range(len(items)), [NAMES[c] for c, _ in items], rotation=40, ha="right", fontsize=7)
        ax.set_xlim(-0.6, len(items) - 0.4)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
    axes[0].set_ylim(0.45, 1.03)
    axes[0].set_ylabel("how well the best neuron\ndetects it (AUROC)", fontsize=7, color=INK2)
    axes[0].legend(loc="lower left", frameon=False, fontsize=7, labelcolor=INK2)
    fig.suptitle("Degree detectors are there before training; cycle and pattern detectors are learned",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.27)
    _save(fig, path)


def ablation_r3(h2_csv: Path, path: Path) -> None:
    """Synthetic R3 (6 layers): F1 drop of each concept for its own top-5 neurons vs 5 random neurons."""
    rows = [r for r in _read(h2_csv) if r["group"] == "R3 L6"]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.2, 2.9))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.bar(x - 0.2, [float(r["own_drop"]) for r in rows], 0.38, color=SERIES[0], label="its 5 best neurons", zorder=2)
    ax.bar(x + 0.2, [float(r["random_set_drop"]) for r in rows], 0.38, color=MUTED, label="5 random neurons", zorder=2)
    ax.set_xticks(x, [NAMES[r["concept"]] for r in rows], fontsize=7)
    ax.set_ylabel("drop in test F1 (points)", fontsize=7, color=INK2)
    ax.legend(loc="upper left", frameon=False, fontsize=7, labelcolor=INK2)
    ax.set_title("Switching off a pattern's best neurons breaks that pattern; random neurons barely matter (R3, 10 seeds)",
                 fontsize=8.5, color=INK, loc="left")
    fig.tight_layout()
    _save(fig, path)


def sae_r3(h3_csv: Path, path: Path) -> None:
    """Synthetic R3 (6 layers): AUROC of the best single neuron vs the best single SAE latent."""
    rows = [r for r in _read(h3_csv) if r["group"] == "R3 L6"]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.2, 2.9))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.scatter(x, [float(r["neuron"]) for r in rows], s=40, color=SERIES[0], label="best neuron", zorder=3)
    ax.scatter(x, [float(r["sae_k8"]) for r in rows], s=40, color=SERIES[1], label="best SAE latent", zorder=3)
    ax.set_xticks(x, [NAMES[r["concept"]] for r in rows], fontsize=7)
    ax.set_ylim(0.6, 1.03)
    ax.set_ylabel("detection AUROC (test)", fontsize=7, color=INK2)
    ax.legend(loc="lower left", frameon=False, fontsize=7, labelcolor=INK2)
    ax.set_title("A sparse autoencoder's best latent never beats the best plain neuron (R3, 10 seeds)",
                 fontsize=8.5, color=INK, loc="left")
    fig.tight_layout()
    _save(fig, path)


def unit_concentration(maps_dir: Path, path: Path, top: int = 10) -> None:
    """Real data: share of the clean test F1 lost when each of a model's top units is ablated alone (R1-R3)."""
    runs: dict[str, dict] = {}
    for f in sorted(Path(maps_dir).glob("*_h[0-9].json")):
        m = json.loads(f.read_text())
        if m["rung"] == "R0":
            continue
        r = runs.setdefault(m["run_id"], {"ds": "eth" if m["dataset"] == "eth" else "aml", "d": []})
        r["d"] += m["delta_f1"]
        r["clean"] = m["clean_test"]["f1"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    colors, names = {"aml": SERIES[0], "eth": SERIES[1]}, {"aml": "AMLworld", "eth": "Ethereum"}
    for ds in ("aml", "eth"):
        curves = np.array([100 * np.sort(r["d"])[::-1][:top] / r["clean"] for r in runs.values() if r["ds"] == ds])
        ax.plot(np.arange(1, top + 1), curves.mean(0), color=colors[ds], linewidth=2, marker="o", markersize=4,
                label=f"{names[ds]} (mean of {len(curves)} models)")
    ax.set_xticks(range(1, top + 1))
    ax.set_xlabel("neurons, from most to least important", fontsize=7, color=INK2)
    ax.set_ylabel("test F1 lost when this one\nneuron is switched off (%)", fontsize=7, color=INK2)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK2)
    ax.set_title("A handful of neurons carry each real-data model", fontsize=8.5, color=INK, loc="left")
    fig.tight_layout()
    _save(fig, path)


def main() -> None:
    """CLI entry point; see the module docstring."""
    p = argparse.ArgumentParser(description="Simplified figures for the Medium post.")
    a = Path("runs/analysis")
    p.add_argument("--out", type=Path, default=Path("docs/blog/figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ladder_diagram(args.out / "fig01_ladder.png")
    untrained_vs_trained(a / "untrained_synth_table/untrained_synth.csv",
                         a / "real_tables_untrained/trained_vs_untrained.csv", args.out / "fig04_untrained_vs_trained.png")
    ablation_r3(a / "final_figures/h2_ablation.csv", args.out / "fig05_ablation.png")
    sae_r3(a / "final_figures/h3_sae.csv", args.out / "fig06_sae.png")
    unit_concentration(a / "unit_maps", args.out / "fig08_few_neurons.png")
    # Three report figures are already single-panel and simple enough; copy them under their post numbers.
    for src, dst in (("figures_10seeds/coverage_auroc.png", "fig02_dissection.png"),
                     ("figures_10seeds/layers_R3_auroc.png", "fig03_layers.png"),
                     ("final_figures/aml_pattern_recall.png", "fig07_aml_patterns.png")):
        shutil.copyfile(a / src, args.out / dst)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
