"""Why do SAE latents lose to single neurons? An exploratory feature-splitting check (after H3).

The pre-registered H3 test (``analysis.sae``) found the best single SAE latent below the best neuron
for every concept. The hypothesis tested here, *after* seeing that result (so it is exploratory, not
pre-registered), is **feature splitting**: a TopK SAE breaks a graded quantity such as in-degree into
several latents that each fire on a band of values, so no single latent covers the whole concept
``deg_in > 3`` while one neuron, which grows with in-degree, does. Two checks per run:

1. **Is the information kept, only split?** A logistic probe on *all* SAE latents of h1..hL
   (``probe_sae``) is compared with the best single latent and with the probe on the neurons
   (``probe_hidden``, from ``analysis.sae``). If the probe on latents matches the probe on neurons, the
   SAE kept the concept but spread it across latents.
2. **Do latents tile the degree range?** In the layer of the best ``deg_in`` latent, the most
   degree-dependent active latents (largest range of firing rate across in-degree values) are listed
   with the in-degree at which each fires most. Splitting predicts several latents with *different*
   preferred degrees; a single "high in-degree" latent would contradict it.

The SAEs are refit with the arguments of the H3 run (``analysis.sae.fit_layer_saes`` seeds each layer
deterministically); the selected best latents are compared with the stored H3 result as a check.

Usage::

    python -m amlinterp.analysis.sae_splitting --run runs/synth_R3_L6_h64_s1 --out runs/analysis/sae_splitting
    python -m amlinterp.analysis.sae_splitting --summarize runs/analysis/sae_splitting/*.json \\
        --out runs/analysis/sae_splitting_table --figure-run synth_R3_L6_h64_s1
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from amlinterp.analysis.dissection import stack_units  # noqa: E402
from amlinterp.analysis.plots import AXIS, CMAP, GRID, INK, INK2, SURFACE  # noqa: E402
from amlinterp.analysis.sae import _zscore, fit_layer_saes, load_run_acts, probe, select_and_eval  # noqa: E402

DEGREE_BINS = 11
"""In-degree values 0..9 and a last bin for 10 or more (the synthetic graphs have mean in-degree 3)."""
CONCEPT = "deg_in"
THRESHOLD = 3
"""``deg_in`` is ``in-degree > 3`` (Egressy App. D.2)."""


def tuning(latents_val: np.ndarray, latents_test: np.ndarray, indeg_test: np.ndarray, n: int = 12,
           min_active: float = 0.01) -> dict:
    """Firing rate of the ``n`` most degree-dependent latents in each in-degree bin (test split).

    A latent counts if it is active on at least ``min_active`` of the validation nodes; its degree
    dependence is the range (max - min) of its firing rate across bins.

    Returns:
        ``latents`` (indices, sorted by preferred bin), ``preferred_bin``, ``fire_rate`` ((bins, n) list),
        ``bin_count`` and ``n_distinct_preferred``.
    """
    bins = np.minimum(indeg_test, DEGREE_BINS - 1)
    count = np.bincount(bins, minlength=DEGREE_BINS)
    on = latents_test > 0
    fire = np.stack([on[bins == b].mean(0) if count[b] else np.zeros(on.shape[1]) for b in range(DEGREE_BINS)])
    active = (latents_val > 0).mean(0) >= min_active
    spread = np.where(active, fire.max(0) - fire.min(0), -1.0)
    sel = np.argsort(-spread)[:n]
    sel = sel[spread[sel] > 0]
    pref = fire[:, sel].argmax(0)
    order = np.argsort(pref, kind="stable")
    sel, pref = sel[order], pref[order]
    return {"latents": sel.tolist(), "preferred_bin": pref.tolist(),
            "fire_rate": np.round(fire[:, sel], 4).tolist(), "bin_count": count.tolist(),
            "n_distinct_preferred": int(len(set(pref.tolist())))}


def splitting_run(run_dir: Path, sae_json: Path, k: int = 8, n_tuning: int = 12) -> dict:
    """Both checks for one run; ``sae_json`` is the run's H3 result (``analysis.sae``), whose settings are reused."""
    run_dir = Path(run_dir)
    h3 = json.loads(Path(sae_json).read_text())
    proto = h3["protocol"]
    cfg, raw, layers, labels, y = load_run_acts(run_dir)
    lat, _ = fit_layer_saes(raw, layers, k, proto["expansion"], proto["steps"], proto["seed"],
                            splits=("train", "val", "test"))
    ltr, _, _ = stack_units(lat["train"])
    lv, names, _ = stack_units(lat["val"])
    lt, _, _ = stack_units(lat["test"])
    best = dict(zip(labels, select_and_eval(lv, lt, y["val"], y["test"], names)))
    stored = h3["pools"][f"sae_k{k}"]
    x_tr, x_te = _zscore(ltr, lt)
    probe_sae = dict(zip(labels, probe(x_tr, y["train"].astype(int), x_te, y["test"].astype(int))))

    g = torch.load(Path(cfg["data_dir"]) / "test.pt", weights_only=False)
    indeg = np.bincount(g.edge_index[1].numpy(), minlength=g.num_nodes)
    layer = best[CONCEPT]["unit"].split(":")[0]
    tune = tuning(lat["val"][layer], lat["test"][layer], indeg, n_tuning)
    nl, nj = h3["pools"]["neuron"][CONCEPT]["unit"].split(":")
    bins = np.minimum(indeg, DEGREE_BINS - 1)
    neuron_act = raw["test"][nl][:, int(nj)]
    neuron_curve = [float(neuron_act[bins == b].mean()) if (bins == b).any() else None for b in range(DEGREE_BINS)]

    return {
        "run_id": cfg["run_id"], "rung": cfg["rung"], "num_layers": cfg["num_layers"], "seed": cfg["seed"],
        "labels": labels, "k": k, "exploratory": True,
        "check_same_best_latent": {c: best[c]["unit"] == stored[c]["unit"] for c in labels},
        "auroc_test": {c: {"neuron": h3["pools"]["neuron"][c]["auroc_test"], "sae_best": best[c]["auroc_test"],
                           "probe_sae": probe_sae[c]["auroc_test"],
                           "probe_hidden": h3["pools"]["probe_hidden"][c]["auroc_test"]} for c in labels},
        "tuning": {"concept": CONCEPT, "threshold": THRESHOLD, "layer": layer, **tune,
                   "neuron": f"{nl}:{nj}", "neuron_sign": h3["pools"]["neuron"][CONCEPT]["sign"],
                   "neuron_mean_by_bin": neuron_curve},
    }


# --------------------------------------------------------------------------- across runs


def summarize(results: list[dict]) -> tuple[list[dict], str]:
    """Group x concept table of neuron / best latent / probe on latents / probe on neurons (test AUROC)."""
    groups: dict[str, list[dict]] = {}
    for r in results:
        groups.setdefault(f"{r['rung']} L{r['num_layers']}", []).append(r)
    rows, md = [], []
    md.append(f"Exploratory (post hoc): test AUROC, k = {results[0]['k']}; mean over seeds. "
              "probe_sae = logistic probe on all SAE latents of h1..hL.\n")
    for grp, runs in sorted(groups.items()):
        same = np.mean([v for r in runs for v in r["check_same_best_latent"].values()])
        ndist = [r["tuning"]["n_distinct_preferred"] for r in runs]
        md += [f"\n**{grp}** ({len(runs)} seeds; refit picks the stored best latent in {100 * same:.0f}% of cases; "
               f"deg-in tuning: {np.mean(ndist):.1f} distinct preferred in-degrees among the top "
               f"{len(runs[0]['tuning']['latents'])} latents)\n",
               "| Concept | neuron | best SAE latent | probe on SAE latents | probe on neurons |", "|---|---|---|---|---|"]
        for c in runs[0]["labels"]:
            vals = {p: np.array([r["auroc_test"][c][p] for r in runs]) for p in ("neuron", "sae_best", "probe_sae",
                                                                                  "probe_hidden")}
            rows.append({"group": grp, "concept": c, **{f"{p}_mean": round(float(v.mean()), 4) for p, v in vals.items()},
                         **{f"{p}_sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0 for p, v in vals.items()}})
            md.append(f"| {c} | " + " | ".join(f"{v.mean():.3f}" for v in vals.values()) + " |")
    return rows, "\n".join(md)


def plot_tuning(result: dict, path: Path) -> None:
    """Left: the best deg-in neuron's mean activation per in-degree. Right: firing rate of the most
    degree-dependent SAE latents of one layer, sorted by preferred in-degree (feature splitting shows as blocks)."""
    t = result["tuning"]
    labels = [str(b) for b in range(DEGREE_BINS - 1)] + [f"{DEGREE_BINS - 1}+"]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(9.2, 3.4), dpi=200, gridspec_kw={"width_ratios": [1, 1.5]})
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(DEGREE_BINS)
    curve = np.array([np.nan if v is None else v for v in t["neuron_mean_by_bin"]]) * t["neuron_sign"]
    a0.set_facecolor(SURFACE)
    a0.axvspan(THRESHOLD + 0.5, DEGREE_BINS - 0.5, color=GRID, alpha=0.6, linewidth=0, zorder=0)
    a0.plot(x, curve, color="#2a78d6", linewidth=2, marker="o", markersize=4.5, zorder=2)
    a0.set_xticks(x, labels)
    a0.set_xlabel("in-degree", fontsize=7.5, color=INK2)
    a0.set_ylabel("mean activation (sign as selected)", fontsize=7.5, color=INK2)
    a0.set_title(f"Best deg-in neuron ({t['neuron']})", fontsize=8.5, color=INK, loc="left")
    a0.text(THRESHOLD + 0.7, np.nanmin(curve), "deg-in > 3", fontsize=7, color=INK2, va="bottom")
    a0.grid(True, axis="y", color=GRID, linewidth=0.6)
    a0.tick_params(labelsize=7, colors=INK2, length=0)
    for side, sp in a0.spines.items():
        sp.set_visible(side in ("left", "bottom"))
        sp.set_color(AXIS)
        sp.set_linewidth(0.6)
    fire = np.array(t["fire_rate"])                       # (bins, n)
    im = a1.imshow(fire.T, aspect="auto", cmap=CMAP, vmin=0, vmax=1)
    a1.axvline(THRESHOLD + 0.5, color=INK, linewidth=0.8, linestyle=(0, (3, 2)))
    a1.set_xticks(x, labels)
    a1.set_yticks(range(len(t["latents"])), [f"{t['layer']}:{j}" for j in t["latents"]])
    a1.set_xlabel("in-degree", fontsize=7.5, color=INK2)
    a1.set_title(f"Most degree-dependent SAE latents in {t['layer']} (k = {result['k']}): firing rate",
                 fontsize=8.5, color=INK, loc="left")
    a1.tick_params(labelsize=6.5, colors=INK2, length=0)
    for sp in a1.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=a1, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=6.5, colors=INK2, length=0)
    cb.outline.set_visible(False)
    fig.suptitle(f"{result['run_id']}: one neuron grows with in-degree; SAE latents cut it at "
                 "different in-degrees (test split; exploratory)", fontsize=8.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), facecolor=SURFACE)
    fig.savefig(path.with_suffix(".pdf"), facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    """CLI entry point; see the module docstring."""
    p = argparse.ArgumentParser(description="Exploratory feature-splitting check for the H3 SAEs.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="runs/<run_id> (needs its H3 result in --sae-dir)")
    src.add_argument("--summarize", type=Path, nargs="+", help="per-run .json files")
    p.add_argument("--out", type=Path, required=True, help="output directory (per run) or prefix (summary)")
    p.add_argument("--sae-dir", type=Path, default=Path("runs/analysis/sae_synth"))
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--figure-run", nargs="*", default=["synth_R3_L6_h64_s1"], help="run IDs to draw tuning figures for")
    args = p.parse_args()
    if args.run:
        try:  # concurrent array tasks on NFS (see analysis/ablation.py)
            args.out.mkdir(parents=True, exist_ok=True)
        except FileExistsError:
            if not args.out.is_dir():
                raise
        res = splitting_run(args.run, args.sae_dir / f"{args.run.name}.json", args.k)
        path = args.out / f"{res['run_id']}.json"
        path.write_text(json.dumps(res, indent=2))
        print(f"wrote {path}; same best latent as H3: {sum(res['check_same_best_latent'].values())}/11")
        return
    results = [json.loads(f.read_text()) for f in args.summarize]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows, md = summarize(results)
    with open(f"{args.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    Path(f"{args.out}.md").write_text(md + "\n")
    print(md)
    for r in results:
        if r["run_id"] in args.figure_run:
            plot_tuning(r, Path(f"{args.out}_tuning_{r['run_id']}"))


if __name__ == "__main__":
    main()
