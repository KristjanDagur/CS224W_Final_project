"""Diagnostic (exploratory, 2026-12-04): is ETH R0's val/test gap caused by per-split z-norm?

IBM's loader (which we reproduce, AGENTS.md fact 7 bug 1) z-normalizes each split's edge features
with that split's own mean/std. ETH spans ~3.5 years, so the timestamp column's statistics move a
lot between the train, val and test snapshots. This script re-scores trained checkpoints on val and
test twice: as trained (per-split statistics) and with every split normalized by the *train*
snapshot's statistics. Nothing is retrained and nothing is tuned; the threshold is 0.5.

    python scripts/eth_norm_check.py runs/eth_R0_L2_h64_s1 runs/eth_R2_L2_h64_s1 ...
"""

import json
import sys
from pathlib import Path

import torch

from amlinterp.data.transforms import FWD, REV
from amlinterp.train import build_model, make_task, predict

COLS = ["timestamp", "amount", "in_port", "out_port"]


def raw_attr(g: dict, split: str, ports: bool) -> torch.Tensor:
    """Un-normalized edge features of one split's snapshot, in the column order the task uses."""
    end = g["n_edges"][split]
    cols = [g["edge_time"][:end], g["amount"][:end]]
    attr = torch.stack(cols, 1).float()
    return torch.cat([attr, g["ports"][:end].float()], 1) if ports else attr


def set_attr(graph, attr: torch.Tensor, ports: bool) -> None:
    """Replace a snapshot's forward (and reverse) edge features, swapping the port columns on reverse edges."""
    graph[FWD].edge_attr = attr
    if REV in graph.edge_types:
        rev = attr.clone()
        if ports:
            rev[:, [-2, -1]] = rev[:, [-1, -2]]
        graph[REV].edge_attr = rev


def main(run_dirs: list[str]) -> None:
    out = {}
    g = None
    for run_dir in map(Path, run_dirs):
        cfg = json.loads((run_dir / "config.json").read_text())
        cfg["num_workers"] = 4
        task = make_task(cfg)
        if g is None:
            g = torch.load(Path(cfg["data_dir"]) / "graph.pt", weights_only=False)
        model = build_model(cfg, task)
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
        raw = {s: raw_attr(g, s, cfg["ports"]) for s in ("train", "val", "test")}
        if not out:  # how far each column's statistics move between snapshots (same for every run)
            print("per-snapshot raw statistics (mean / sd):")
            for s, a in raw.items():
                print(f"  {s:5s} " + "  ".join(f"{c}={a[:, i].mean():.4g}/{a[:, i].std():.4g}"
                                              for i, c in enumerate(COLS[: a.shape[1]])))
        res = {}
        for mode in ("per_split", "train_stats"):
            if mode == "train_stats":
                mu, sd = raw["train"].mean(0, keepdim=True), raw["train"].std(0, keepdim=True)
                sd = torch.where(sd == 0, torch.ones_like(sd), sd)
                for s in ("val", "test"):
                    set_attr(task.graphs[s], (raw[s] - mu) / sd, cfg["ports"])
            for s in ("val", "test"):
                y, prob, _ = predict(model, task, task.loader(s, shuffle=False), "cpu")
                m = task.metrics(y, prob)
                res[f"{mode}/{s}"] = {"f1": round(m["mean_f1"], 2), "pr_auc": round(m["mean_pr_auc"], 2),
                                      "flagged": int((prob[:, 0] > 0.5).sum())}
        out[run_dir.name] = res
        print(run_dir.name, json.dumps(res), flush=True)
    dest = Path("runs/analysis/eth_norm_check.json")
    dest.write_text(json.dumps(out, indent=2))
    print("wrote", dest)


if __name__ == "__main__":
    main(sys.argv[1:])
