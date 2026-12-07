"""Single-unit ablation maps on the real datasets (exploratory, 2026-12-05).

The H2 ablations in ``analysis.real`` showed that some *random* 5-unit sets wipe out test F1. This
module asks which single units do that, and what they encode. For one trained run and one GNN layer
it mean-ablates every node-state unit on its own (train means from the ``analysis.real`` run, the
same seeded test pass and validation-tuned threshold, so the deltas are comparable with H2) and records

* ``delta_f1`` and ``delta_pr_auc`` on test (clean minus ablated);
* the unit's signed **validation** AUROC for every concept of ``analysis.real`` (structural concepts
  and the label on all items; on AML also the pattern types within laundering). On AML a node unit
  appears twice in the item state ``[h(u) || h(v)]``; the better of its two copies is kept.

``--summarize`` asks, per run: how concentrated is the damage (the share of the summed positive
delta carried by the top unit), does a unit's causal weight track how well it detects a concept
(Spearman correlation of delta F1 with its best concept AUROC and with its label AUROC), and does a
random 5-unit set's H2 delta follow the worst single unit inside it?

Usage::

    python -m amlinterp.analysis.unit_maps --run runs/amlhis_R3_L2_h64_s1 --layer 1 --out runs/analysis/unit_maps
    python -m amlinterp.analysis.unit_maps --summarize runs/analysis/unit_maps/*.json --out runs/analysis/unit_maps_table
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from amlinterp.analysis.ablation import mean_ablation
from amlinterp.analysis.hooks import load_run
from amlinterp.analysis.real import PATTERN_TYPES, _concept_sets, auroc_fast, collect

REAL_DIR = Path("runs/analysis/real")


def unit_concept_auroc(acts: np.ndarray, y: np.ndarray, hidden: int) -> np.ndarray:
    """(hidden, M) signed AUROC per node unit; for an edge state (2 * hidden columns) the better copy wins."""
    a = auroc_fast(acts, y)
    s = np.maximum(a, 1 - a)
    if acts.shape[1] == 2 * hidden:
        s = np.fmax(s[:hidden], s[hidden:])
    return s


def unit_map(run_dir: Path, layer: int, out_dir: Path, real_dir: Path = REAL_DIR, seed: int = 0) -> dict:
    """Single-unit ablation map of one layer of one run; resumable through a partial file."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg, task, model = load_run(run_dir, "cpu")
    name = f"{cfg['run_id']}_h{layer}"
    partial_path, final_path = out_dir / f"{name}.partial.json", out_dir / f"{name}.json"
    stage1 = json.loads((Path(real_dir) / f"{cfg['run_id']}.stage1.json").read_text())
    means = torch.load(Path(real_dir) / f"{cfg['run_id']}.means.pt", weights_only=False)
    thr = float(next(iter(json.loads((run_dir / "thresholds.json").read_text()).values())))
    hidden = cfg["hidden"]
    part = json.loads(partial_path.read_text()) if partial_path.exists() else {}

    if "val_auroc" not in part:
        C = torch.load(Path(cfg["data_dir"]) / "concepts.pt", weights_only=False)
        val = collect(model, task, "val", seed)
        sets = _concept_sets(cfg, {"val": val}, C)["val"]
        acts = val["acts"][f"h{layer}"]
        part["concepts"] = list(C["names"]) + [stage1["concepts"][-1]]
        part["val_auroc"] = unit_concept_auroc(acts, sets["struct"], hidden).round(4).tolist()
        if "pattern" in sets:
            part["patterns"] = list(PATTERN_TYPES)
            part["val_auroc_pattern"] = unit_concept_auroc(acts[sets["pos"]], sets["pattern"], hidden).round(4).tolist()
        part["unit_mean"] = means[layer].tolist()
        part["deltas"] = {}
        partial_path.write_text(json.dumps(part))

    clean = stage1["clean_test"]
    for u in range(hidden):
        if str(u) in part["deltas"]:
            continue
        r = collect(model, task, "test", seed, intervention=mean_ablation([(layer, u)], means), acts=False)
        m = task.metrics(r["y"][:, None], r["prob"][:, None], np.array([thr]))
        part["deltas"][str(u)] = [round(clean["f1"] - m["mean_f1"], 3), round(clean["pr_auc"] - m["mean_pr_auc"], 3)]
        partial_path.write_text(json.dumps(part))
        print(f"h{layer}:{u} dF1 {part['deltas'][str(u)][0]} dPR-AUC {part['deltas'][str(u)][1]}", flush=True)

    out = {"run_id": cfg["run_id"], "dataset": cfg["dataset"], "rung": cfg["rung"], "seed": cfg["seed"], "layer": layer,
           "num_layers": cfg["num_layers"],
           "hidden": hidden, "threshold": thr, "clean_test": clean,
           "protocol": {"means": "train split (analysis.real)", "eval_seed": seed, "selection": "none (every unit)"},
           **{k: v for k, v in part.items() if k != "deltas"},
           "delta_f1": [part["deltas"][str(u)][0] for u in range(hidden)],
           "delta_pr_auc": [part["deltas"][str(u)][1] for u in range(hidden)]}
    final_path.write_text(json.dumps(out, indent=1))
    return out


def summarize(maps: list[dict], real_dir: Path = REAL_DIR) -> list[dict]:
    """One row per run: concentration of single-unit damage, its link to concept AUROC, and to H2 random sets."""
    by_run: dict[str, list[dict]] = {}
    for m in maps:
        by_run.setdefault(m["run_id"], []).append(m)
    rows = []
    for run_id, ms in sorted(by_run.items()):
        ms = sorted(ms, key=lambda m: m["layer"])
        d = np.concatenate([m["delta_f1"] for m in ms])
        best_auc = np.concatenate([np.nanmax(np.array(m["val_auroc"])[:, :-1], 1) for m in ms])
        label_auc = np.concatenate([np.array(m["val_auroc"])[:, -1] for m in ms])
        units = [(m["layer"], u) for m in ms for u in range(m["hidden"])]
        top = int(np.argmax(d))
        concepts = ms[0]["concepts"]
        top_m = ms[[m["layer"] for m in ms].index(units[top][0])]
        top_auc = np.array(top_m["val_auroc"])[units[top][1]]
        pos = np.clip(d, 0, None)
        row = {"run_id": run_id, "dataset": ms[0]["dataset"], "rung": ms[0]["rung"], "seed": ms[0]["seed"],
               "layers": len(ms), "clean_f1": ms[0]["clean_test"]["f1"],
               "max_delta_f1": round(float(d.max()), 2), "top_unit": f"h{units[top][0]}:{units[top][1]}",
               "top_unit_best_concept": concepts[int(np.nanargmax(top_auc))],
               "top_unit_best_auroc": round(float(np.nanmax(top_auc)), 3),
               "units_delta_gt5": int((d > 5).sum()), "top_share": round(float(pos.max() / pos.sum()), 3) if pos.sum() else None,
               "rho_best_concept": round(float(stats.spearmanr(d, best_auc).statistic), 3),
               "rho_label": round(float(stats.spearmanr(d, label_auc).statistic), 3)}
        real = Path(real_dir) / f"{run_id}.json"
        if real.exists() and len(ms) == ms[0].get("num_layers", len(ms)):
            single = {f"h{l}:{u}": v for (l, u), v in zip(units, d)}
            sets = json.loads(real.read_text())["ablation"]["random"]
            worst = [max(single.get(u, np.nan) for u in s["units"]) for s in sets]
            if not np.isnan(worst).any():
                row["rho_randomset_vs_worst_single"] = round(float(stats.spearmanr([s["delta_f1"] for s in sets], worst).statistic), 3)
        rows.append(row)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path)
    p.add_argument("--layer", type=int)
    p.add_argument("--summarize", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.run:
        unit_map(a.run, a.layer, a.out)
    if a.summarize:
        maps = [json.loads(f.read_text()) for f in a.summarize if not f.name.endswith(".partial.json")]
        rows = summarize(maps)
        a.out.mkdir(parents=True, exist_ok=True)
        with open(a.out / "unit_maps_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
        print(open(a.out / "unit_maps_summary.csv").read())


if __name__ == "__main__":
    main()
