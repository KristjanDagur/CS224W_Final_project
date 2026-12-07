"""Untrained control for the synthetic H1 dissection (exploratory, 2026-12-06).

On the real data an untrained model already has the degree and fan detectors of its rung
(``analysis.real --untrained``). This module asks the same of the synthetic ladder: each rung's
6-layer architecture (the config of its seed-1 run) is scored at a random initialization (torch seed
``init``), with the trained runs' extraction protocol (``analysis.hooks``: exact ego IDs, full
neighborhood) and two scores per concept over the neurons of h1..hL:

* ``neuron``: best unit by signed AUROC on validation, scored on test (``analysis.sae.select_and_eval``,
  the same rule as the trained runs' neuron pool in ``runs/analysis/sae_synth``);
* ``coverage_auroc``: the best unit's signed AUROC on test itself (in-sample, as in the dissection
  tables' ``gnn_mean`` AUROC).

Usage::

    python -m amlinterp.analysis.untrained_synth --run runs/synth_R3_L6_h64_s1 --init 1 --out runs/analysis/untrained_synth
    python -m amlinterp.analysis.untrained_synth --summarize runs/analysis/untrained_synth/*.json \\
        --trained runs/analysis/sae_synth --out runs/analysis/untrained_synth_table
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from amlinterp.analysis.dissection import stack_units, unit_scores
from amlinterp.analysis.hooks import extract, load_run
from amlinterp.analysis.sae import select_and_eval
from amlinterp.train import build_model

RUNGS = ("R0", "R1", "R2", "R3")


def untrained_run(run_dir: Path, init: int, out_dir: Path) -> dict:
    """Score one rung's architecture at random initialization ``init``; writes ``<run_id>_init<init>.json``."""
    cfg, task, _ = load_run(Path(run_dir), "cpu")
    torch.manual_seed(init)
    model = build_model(cfg, task).eval()
    data = {s: extract(model, task, s, "cpu", seed=0) for s in ("val", "test")}
    layers = [k for k in data["test"]["acts"] if k.startswith("h") and k != "h0"]
    acts = {s: stack_units({l: data[s]["acts"][l] for l in layers}) for s in data}
    y = {s: data[s]["y"].float().numpy().reshape(len(data[s]["ids"]), -1) > 0.5 for s in data}
    names = list(task.label_names)
    neuron = select_and_eval(acts["val"][0], acts["test"][0], y["val"], y["test"], acts["test"][1])
    cov = np.nanmax(unit_scores(acts["test"][0], y["test"])["auroc"], axis=0)
    out = {"run_id": f"{cfg['run_id']}_init{init}", "rung": cfg["rung"], "num_layers": cfg["num_layers"], "init": init,
           "protocol": {"ego_mode": cfg["ego_mode"], "layers": layers, "select": "val, signed AUROC", "evaluate": "test"},
           "labels": names, "neuron": dict(zip(names, neuron)),
           "coverage_auroc": {c: round(float(v), 4) for c, v in zip(names, cov)}}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"{out['run_id']}.json").write_text(json.dumps(out, indent=1))
    return out


def summarize(untrained: list[dict], trained_dir: Path, num_layers: int = 6) -> list[dict]:
    """Rows per rung and concept: untrained (over inits) vs trained (over seeds) val-to-test neuron AUROC."""
    trained = [json.loads(p.read_text()) for p in sorted(Path(trained_dir).glob(f"synth_R?_L{num_layers}_h64_s*.json"))]
    rows = []
    labels = untrained[0]["labels"]
    for rung in RUNGS:
        u = [r for r in untrained if r["rung"] == rung]
        t = [r for r in trained if r["rung"] == rung]
        for c in labels:
            uv = np.array([r["neuron"][c]["auroc_test"] for r in u])
            tv = np.array([r["pools"]["neuron"][c]["auroc_test"] for r in t])
            rows.append({"rung": rung, "concept": c, "n_untrained": len(uv), "untrained": round(float(uv.mean()), 4),
                         "untrained_sd": round(float(uv.std(ddof=1)), 4) if len(uv) > 1 else 0.0,
                         "n_trained": len(tv), "trained": round(float(tv.mean()), 4) if len(tv) else None,
                         "trained_sd": round(float(tv.std(ddof=1)), 4) if len(tv) > 1 else 0.0,
                         "gain": round(float(tv.mean() - uv.mean()), 4) if len(tv) else None})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path)
    p.add_argument("--init", type=int)
    p.add_argument("--summarize", type=Path, nargs="+")
    p.add_argument("--trained", type=Path, default=Path("runs/analysis/sae_synth"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.run:
        untrained_run(a.run, a.init, a.out)
    if a.summarize:
        rows = summarize([json.loads(f.read_text()) for f in a.summarize], a.trained)
        a.out.mkdir(parents=True, exist_ok=True)
        with open(a.out / "untrained_synth.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        labels = list(dict.fromkeys(r["concept"] for r in rows))
        lines = ["| Concept | " + " | ".join(RUNGS) + " |", "|---|" + "---|" * len(RUNGS)]
        for c in labels:
            cells = [next(f"{r['untrained']:.3f} → {r['trained']:.3f}" for r in rows if r["rung"] == g and r["concept"] == c)
                     for g in RUNGS]
            lines.append(f"| {c} | " + " | ".join(cells) + " |")
        text = "Best-neuron test AUROC (val-selected), untrained (mean over inits) → trained (mean over seeds)\n\n" + "\n".join(lines) + "\n"
        (a.out / "untrained_synth.md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
