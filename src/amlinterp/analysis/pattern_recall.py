"""Per-pattern recall on AMLworld: which laundering patterns does each rung catch?

AMLworld's ``*_Patterns.txt`` assigns 62% of the laundering transactions to one of 8 typed attempts
(fan-in, fan-out, gather-scatter, scatter-gather, cycle, bipartite, stack, random). For one trained AML
run this module scores every test transaction and reports, per group:

* each **pattern type** (its test transactions);
* **cycles split by length**, as stated in the attempt header ("Max N hops"). With 2 layers an ego
  model can close cycles of length <= L + 1 = 3 through the target edge (AGENTS.md fact 3), so
  ``CYCLE<=3`` and ``CYCLE>3`` are reported separately;
* **none**, laundering transactions outside every attempt;
* **all laundering**.

The table entry is **recall**, the fraction of the group's laundering transactions that are flagged. It
is given at threshold 0.5 (IBM's argmax) and at the run's validation-tuned threshold. Precision is not
defined per pattern, because false positives carry no pattern type, so the run's overall precision and
F1 are reported once. **95% CIs resample attempts** (all test transactions of a drawn attempt enter
together; AGENTS.md fact 6). ``none`` has no attempts and is resampled per transaction.

Evaluation uses neighbor sampling (IBM protocol), so a fresh pass differs slightly from the stored
``metrics.json``. The pass is seeded, and its overall F1 is reported next to the stored value as a check.

Usage::

    python -m amlinterp.analysis.pattern_recall --run runs/amlhis_R3_L2_h64_s1 --out runs/analysis/pattern_recall
    python -m amlinterp.analysis.pattern_recall --summarize runs/analysis/pattern_recall/*.json \\
        --out runs/analysis/pattern_recall_table
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from amlinterp.analysis.hooks import load_run
from amlinterp.train import seed_everything

SHORT_CYCLE_MAX_HOPS = 3
"""Longest cycle a 2-layer ego model can close through the target edge (L + 1)."""


@torch.no_grad()
def predict_with_ids(model, task, split: str = "test", device: str = "cpu", seed: int = 0):
    """Global edge ids, labels and P(laundering) for every scored edge of a split (seeded sampling)."""
    model.eval()
    seed_everything(seed)
    ids, ys, probs = [], [], []
    for batch in task.loader(split, shuffle=False):
        logits, y, _hidden, e_ids = task.forward(model, batch, device, return_hidden=True)
        ids.append(e_ids.cpu())
        ys.append(y.cpu())
        probs.append(task.probs(logits)[:, 0].cpu())
    return torch.cat(ids).numpy(), torch.cat(ys).numpy(), torch.cat(probs).numpy()


def group_masks(attempt_id: np.ndarray, pattern_type: np.ndarray, type_names: list[str],
                attempt_hops: dict[int, int], y: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks (over the scored edges) of the laundering transactions in each reported group."""
    pos = y == 1
    masks = {name: pos & (pattern_type == i) for i, name in enumerate(type_names)}
    is_cycle = pattern_type == type_names.index("CYCLE")
    hops = np.array([attempt_hops.get(int(a), -1) for a in attempt_id])
    masks[f"CYCLE<={SHORT_CYCLE_MAX_HOPS}"] = pos & is_cycle & (hops >= 0) & (hops <= SHORT_CYCLE_MAX_HOPS)
    masks[f"CYCLE>{SHORT_CYCLE_MAX_HOPS}"] = pos & is_cycle & (hops > SHORT_CYCLE_MAX_HOPS)
    masks["none"] = pos & (attempt_id < 0)
    masks["all laundering"] = pos
    return masks


def recall_with_ci(flagged: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Recall of ``flagged`` (bools for one group's positives) with a group-bootstrap 95% CI.

    ``groups`` gives each positive's resampling unit (attempt id, or a unique id per transaction).
    """
    n = len(flagged)
    if n == 0:
        return {"n": 0, "n_groups": 0, "recall": None, "ci95": [None, None]}
    uniq, inv = np.unique(groups, return_inverse=True)
    hits = np.bincount(inv, weights=flagged.astype(float), minlength=len(uniq))
    sizes = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = hits[draws].sum(1) / sizes[draws].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": int(n), "n_groups": int(len(uniq)), "recall": float(flagged.mean()),
            "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def pattern_recall(y: np.ndarray, prob: np.ndarray, attempt_id: np.ndarray, pattern_type: np.ndarray,
                   type_names: list[str], attempt_hops: dict[int, int], thresholds: dict[str, float],
                   n_boot: int = 1000, seed: int = 0) -> dict:
    """Recall per group at each named threshold, plus overall precision/recall/F1 (see the module docstring)."""
    masks = group_masks(attempt_id, pattern_type, type_names, attempt_hops, y)
    out = {}
    for thr_name, thr in thresholds.items():
        flag = prob > thr
        tp, fp, fn = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum()), int((~flag & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        groups = {}
        for name, m in masks.items():
            unit = np.where(attempt_id[m] >= 0, attempt_id[m], -1 - np.flatnonzero(m))  # 'none': one unit per edge
            groups[name] = recall_with_ci(flag[m], unit, n_boot, seed)
        out[thr_name] = {"threshold": float(thr), "precision": prec, "recall": rec,
                         "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "groups": groups}
    return out


def recall_run(run_dir: Path, device: str = "cpu", n_boot: int = 1000, seed: int = 0) -> dict:
    """Score one AML run's test split and compute per-pattern recall. Returns a JSON-ready dict."""
    run_dir = Path(run_dir)
    cfg, task, model = load_run(run_dir, device)
    ids, y, prob = predict_with_ids(model, task, "test", device, seed)
    pat = torch.load(Path(cfg["data_dir"]) / "patterns.pt", weights_only=False)
    attempt_id = pat["attempt_id"].numpy()[ids]
    pattern_type = pat["pattern_type"].numpy()[ids]
    hops = {int(a["attempt_id"]): int(a["param"]) for a in pat["attempts"] if a["type"] == "CYCLE"}
    tuned = json.loads((run_dir / "thresholds.json").read_text())["laundering"]
    res = pattern_recall(y, prob, attempt_id, pattern_type, list(pat["type_names"]), hops,
                         {"at_0.5": 0.5, "val_tuned": tuned}, n_boot, seed)
    stored = json.loads((run_dir / "metrics.json").read_text())
    return {
        "run_id": cfg["run_id"], "rung": cfg["rung"], "seed": cfg["seed"], "n_scored_test": int(len(ids)),
        "protocol": {"ego_mode": cfg["ego_mode"], "eval_seed": seed, "n_boot": n_boot,
                     "short_cycle_max_hops": SHORT_CYCLE_MAX_HOPS},
        "check": {"f1_this_pass_at_0.5": round(100 * res["at_0.5"]["f1"], 2),
                  "f1_stored_at_0.5": round(stored["test"]["mean_f1"], 2)},
        "results": res,
    }


GROUP_ORDER = ("FAN-IN", "FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", f"CYCLE<={SHORT_CYCLE_MAX_HOPS}",
               f"CYCLE>{SHORT_CYCLE_MAX_HOPS}", "BIPARTITE", "STACK", "RANDOM", "none", "all laundering")


def summarize(results: list[dict], thr_name: str = "val_tuned") -> tuple[list[dict], str]:
    """Rung x group recall table (mean ± sd over seeds, in %), as CSV rows and Markdown."""
    by_rung: dict[str, list[dict]] = {}
    for r in results:
        by_rung.setdefault(r["rung"], []).append(r)
    rungs = sorted(by_rung)
    rows, md = [], []
    md.append(f"Test recall (%) per laundering pattern, threshold: {thr_name}; mean ± sd over seeds "
              f"({', '.join(f'{k}: {len(v)}' for k, v in sorted(by_rung.items()))}).\n")
    n_info = by_rung[rungs[0]][0]["results"][thr_name]["groups"]
    md.append("| Pattern | n tx (attempts) | " + " | ".join(rungs) + " |")
    md.append("|---|---|" + "---|" * len(rungs))
    for g in GROUP_ORDER:
        info = n_info.get(g)
        if info is None or info["n"] == 0:
            continue
        n_att = info["n_groups"]
        if g == "all laundering":  # its units are the attempts plus one unit per 'none' transaction
            n_att -= n_info["none"]["n"]
        cells, row = [], {"group": g, "n_tx": info["n"], "n_attempts": n_att if g != "none" else None}
        for rung in rungs:
            v = np.array([100 * r["results"][thr_name]["groups"][g]["recall"] for r in by_rung[rung]])
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            cells.append(f"{v.mean():.1f} ± {sd:.1f}")
            row[f"{rung}_mean"], row[f"{rung}_sd"] = round(float(v.mean()), 2), round(float(sd), 2)
        rows.append(row)
        att = f" ({n_att})" if g != "none" else ""
        md.append(f"| {g} | {info['n']}{att} | " + " | ".join(cells) + " |")
    return rows, "\n".join(md)


def main() -> None:
    """CLI entry point; see the module docstring."""
    p = argparse.ArgumentParser(description="Per-pattern recall of trained AML runs.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="runs/<run_id> of an AML run")
    src.add_argument("--summarize", type=Path, nargs="+", help="per-run .json files to merge into a table")
    p.add_argument("--out", type=Path, required=True, help="output directory (per run) or table prefix")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.run:
        try:  # concurrent array tasks; see analysis/ablation.py
            args.out.mkdir(parents=True, exist_ok=True)
        except FileExistsError:
            if not args.out.is_dir():
                raise
        res = recall_run(args.run, args.device, args.n_boot, args.seed)
        path = args.out / f"{res['run_id']}.json"
        path.write_text(json.dumps(res, indent=2))
        print(f"wrote {path}; check: {res['check']}")
        return
    results = [json.loads(f.read_text()) for f in args.summarize]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for thr_name in ("val_tuned", "at_0.5"):
        rows, md = summarize(results, thr_name)
        with open(f"{args.out}_{thr_name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        Path(f"{args.out}_{thr_name}.md").write_text(md + "\n")
        print(md, "\n")


if __name__ == "__main__":
    main()
