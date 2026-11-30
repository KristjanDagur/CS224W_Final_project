"""TopK sparse autoencoders on GNN hidden states (H3): do SAE latents detect concepts single neurons miss?

**H3** (proposal): where no single neuron detects a provably detectable pattern, sparse-autoencoder
latents recover it. For one trained synthetic run this module

1. fits a **TopK SAE** (Gao et al. 2024) to every GNN layer ``h1..hL`` on the *training* split's
   activations. The SAE keeps the ``k`` largest pre-activations of ``n_latents = expansion * d``
   latents (then ReLU), decodes linearly, and adds the AuxK loss so dead latents get a gradient;
2. scores three **unit pools** as concept detectors with the same rule: the neurons of h1..hL, the SAE
   latents of h1..hL (one pool per ``k``), and, as context, single degree statistics. Each pool's best
   unit per concept is **selected on validation** by signed AUROC (the H2 selection rule) and
   **evaluated on test**. Held-out evaluation matters here: a pool of 3,072 latents has a much higher
   in-sample max than 384 neurons by chance alone;
3. fits two **linear probes** per concept as ceilings: logistic regression on all of h1..hL
   (decodability from the model) and on the degree statistics (what degree alone gives).

Before the SAE, each layer is centered with the training-split mean and divided by one global scale
(the training RMS norm per dimension), as in Gao et al.; per-dimension z-scoring is avoided because ego
models have near-constant units (train sd ~1e-7) that it would blow up on test. The probes use
per-dimension z-scores with the sd floored at 1e-3 of the layer's mean sd.
The SAE's quality is reported as the fraction of variance explained (FVE) on test and the fraction of
dead latents (never active on train).

Test AP is computed with the **minority class as positive** (for C5/C6 that is *not* lying on the
cycle), so it is informative for every concept; AUROC is symmetric and needs no such choice.

Usage::

    python -m amlinterp.analysis.sae --run runs/synth_R3_L6_h64_s1 --out runs/analysis/sae_synth
    python -m amlinterp.analysis.sae --summarize runs/analysis/sae_synth/*.json --out runs/analysis/sae_synth_table

The run directory must hold ``activations_{train,val,test}.pt`` (``python -m amlinterp.analysis.hooks``).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import Tensor, nn

from amlinterp.analysis.baselines import degree_features
from amlinterp.analysis.dissection import auroc, stack_units

SPLITS = ("train", "val", "test")
DEFAULT_KS = (4, 8, 16)
PRIMARY_K = 8
"""The pre-specified SAE sparsity for the H3 test (2026-11-27, before any SAE was fitted); 4 and 16 are sensitivity checks."""


# --------------------------------------------------------------------------- the SAE


class TopKSAE(nn.Module):
    """TopK sparse autoencoder (Gao et al. 2024): ``z = ReLU(TopK(W_enc (x - b_pre) + b_enc))``, ``x_hat = W_dec z + b_pre``.

    Decoder columns are kept at unit norm (``normalize_decoder``), and the encoder starts as the
    decoder's transpose.
    """

    def __init__(self, d: int, n_latents: int, k: int):
        super().__init__()
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d))
        self.encoder = nn.Linear(d, n_latents)
        self.decoder = nn.Linear(n_latents, d, bias=False)
        nn.init.zeros_(self.encoder.bias)
        with torch.no_grad():
            self.decoder.weight.normal_()
            self.normalize_decoder()
            self.encoder.weight.copy_(self.decoder.weight.T)

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Rescale every decoder column (one latent's direction) to unit norm."""
        self.decoder.weight /= self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)

    def pre_acts(self, x: Tensor) -> Tensor:
        """Encoder output before the TopK."""
        return self.encoder(x - self.b_pre)

    def encode(self, x: Tensor) -> Tensor:
        """Sparse codes: the ``k`` largest pre-activations of each row (ReLU'd), all others 0."""
        pre = self.pre_acts(x)
        vals, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals.relu())

    def decode(self, z: Tensor) -> Tensor:
        """Reconstruction from codes."""
        return self.decoder(z) + self.b_pre

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Returns ``(x_hat, z)``."""
        z = self.encode(x)
        return self.decode(z), z


def fit_sae(x: Tensor, k: int, expansion: int = 8, steps: int = 3000, batch_size: int = 1024, lr: float = 1e-3,
            aux_coef: float = 1 / 32, dead_after: int = 200, seed: int = 0) -> tuple[TopKSAE, dict]:
    """Fit a TopK SAE to ``x`` (N, d), assumed centered and scaled (``_center_scale``).

    The loss is the reconstruction MSE plus ``aux_coef`` times the AuxK loss: the residual
    ``x - x_hat`` is reconstructed from the top ``d // 2`` pre-activations of the *dead* latents (those
    not active in the last ``dead_after`` steps), so they keep getting gradient (Gao et al. 2024, A.2).

    Returns:
        ``(sae, info)`` with the final training MSE and the number of steps.
    """
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    n, d = x.shape
    sae = TopKSAE(d, expansion * d, k)
    with torch.no_grad():  # start the pre-bias at the data mean (~0 after centering)
        sae.b_pre.copy_(x.mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    last_active = torch.zeros(expansion * d, dtype=torch.long)
    k_aux = d // 2
    for step in range(1, steps + 1):
        xb = x[torch.randint(0, n, (batch_size,), generator=gen)]
        pre = sae.pre_acts(xb)
        vals, idx = pre.topk(k, dim=-1)
        z = torch.zeros_like(pre).scatter_(-1, idx, vals.relu())
        x_hat = sae.decode(z)
        err = xb - x_hat
        loss = err.pow(2).sum(-1).mean()
        last_active[torch.unique(idx[vals > 0])] = step
        dead = (step - last_active) > dead_after
        if dead.any() and aux_coef > 0:
            pre_dead = pre.masked_fill(~dead, float("-inf"))
            kk = min(k_aux, int(dead.sum()))
            v_aux, i_aux = pre_dead.topk(kk, dim=-1)
            z_aux = torch.zeros_like(pre).scatter_(-1, i_aux, v_aux.relu())
            e_hat = sae.decoder(z_aux)
            loss = loss + aux_coef * (err.detach() - e_hat).pow(2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalize_decoder()
    return sae.eval(), {"final_batch_mse": float(err.detach().pow(2).sum(-1).mean()), "steps": steps}


@torch.no_grad()
def sae_quality(sae: TopKSAE, x_train: Tensor, x_test: Tensor) -> dict:
    """Fraction of variance explained on test, dead fraction on train, and mean L0 on test."""
    x_hat, z = sae(x_test)
    fve = 1.0 - float((x_test - x_hat).pow(2).sum() / (x_test - x_test.mean(0)).pow(2).sum())
    alive = (sae.encode(x_train) > 0).any(0)
    return {"fve_test": round(fve, 4), "dead_frac_train": round(1.0 - float(alive.float().mean()), 4),
            "l0_test": round(float((z > 0).sum(-1).float().mean()), 3)}


# --------------------------------------------------------------------------- selection and evaluation


def minority_ap(y: np.ndarray, score: np.ndarray) -> float:
    """AP with the minority class as positive (the score is negated when the minority class is 0)."""
    if y.mean() <= 0.5:
        return float(average_precision_score(y, score))
    return float(average_precision_score(1 - y, -score))


def select_and_eval(val: np.ndarray, test: np.ndarray, y_val: np.ndarray, y_test: np.ndarray,
                    names: list[str]) -> list[dict]:
    """Per concept: best unit by signed AUROC on ``val``, scored on ``test`` with the sign fixed on val.

    Args:
        val, test: (N, K) unit activations of the same units on the two splits.
        y_val, y_test: (N, M) binary concept masks.
        names: K unit names.

    Returns:
        One dict per concept: unit, sign, val AUROC, test AUROC and test minority-class AP.
    """
    a_val = auroc(val.astype(np.float64), y_val)
    signed = np.maximum(a_val, 1.0 - a_val)
    out = []
    for j in range(y_val.shape[1]):
        k = int(np.nanargmax(signed[:, j]))
        sign = 1 if a_val[k, j] >= 0.5 else -1
        s = sign * test[:, k].astype(np.float64)
        out.append({"unit": names[k], "sign": sign, "auroc_val": round(float(signed[k, j]), 4),
                    "auroc_test": round(float(roc_auc_score(y_test[:, j], s)), 4),
                    "ap_test": round(minority_ap(y_test[:, j], s), 4)})
    return out


def probe(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, c: float = 1.0) -> list[dict]:
    """L2 logistic-regression probe per concept, fit on train and scored on test (AUROC, minority AP)."""
    out = []
    for j in range(y_train.shape[1]):
        clf = LogisticRegression(C=c, max_iter=2000).fit(x_train, y_train[:, j])
        s = clf.decision_function(x_test)
        out.append({"auroc_test": round(float(roc_auc_score(y_test[:, j], s)), 4),
                    "ap_test": round(minority_ap(y_test[:, j], s), 4)})
    return out


def _zscore(train: np.ndarray, *others: np.ndarray, floor: float = 1e-3) -> list[np.ndarray]:
    """Per-dimension z-scores with training statistics; sds below ``floor`` x mean sd are raised to it."""
    mu, sd = train.mean(0), train.std(0)
    sd = np.maximum(sd, floor * max(float(sd.mean()), 1e-12))
    return [(a - mu) / sd for a in (train, *others)]


def _center_scale(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Center with the training mean and divide by one scalar so the training data has mean squared entry 1."""
    mu = train.mean(0)
    scale = max(float(np.sqrt(((train - mu) ** 2).mean())), 1e-12)
    return [(a - mu) / scale for a in (train, *others)]


def _load_split(run_dir: Path, split: str) -> dict:
    d = torch.load(run_dir / f"activations_{split}.pt", weights_only=False)
    ids = d["ids"].numpy()
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError(f"{run_dir}/activations_{split}.pt is not in node order")
    return d


def fit_layer_saes(raw: dict[str, dict[str, np.ndarray]], layers: list[str], k: int, expansion: int = 8,
                   steps: int = 3000, seed: int = 0, splits: tuple[str, ...] = ("val", "test")) -> tuple[dict, dict]:
    """Fit one SAE per layer on ``raw["train"][layer]`` and encode the requested splits.

    Layer ``i`` uses seed ``seed + 1000 * i + k``, so refitting with the same arguments gives the same SAEs.

    Returns:
        ``(latents, quality)``: ``latents[split][layer]`` is an (N, n_latents) array; ``quality[layer]``
        holds ``sae_quality`` plus the training info.
    """
    lat: dict[str, dict[str, np.ndarray]] = {s: {} for s in splits}
    quality = {}
    for i, l in enumerate(layers):
        z = dict(zip(SPLITS, _center_scale(raw["train"][l], raw["val"][l], raw["test"][l])))
        xt = {s: torch.from_numpy(z[s]).float() for s in SPLITS}
        sae, info = fit_sae(xt["train"], k, expansion, steps, seed=seed + 1000 * i + k)
        quality[l] = sae_quality(sae, xt["train"], xt["test"]) | info
        with torch.no_grad():
            for s in splits:
                lat[s][l] = sae.encode(xt[s]).numpy()
    return lat, quality


def load_run_acts(run_dir: Path) -> tuple[dict, dict, list[str], list[str], dict]:
    """Config, raw GNN-layer activations ``raw[split][layer]``, layer names, concept names and masks of a run."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    data = {s: _load_split(run_dir, s) for s in SPLITS}
    layers = [k for k in data["test"]["acts"] if k.startswith("h") and k != "h0"]
    labels = data["test"]["meta"]["label_names"]
    y = {s: data[s]["y"].float().numpy().reshape(len(data[s]["ids"]), -1) > 0.5 for s in SPLITS}
    raw = {s: {l: data[s]["acts"][l].float().numpy() for l in layers} for s in SPLITS}
    return cfg, raw, layers, labels, y


def sae_run(run_dir: Path, ks: tuple[int, ...] = DEFAULT_KS, expansion: int = 8, steps: int = 3000,
            seed: int = 0) -> dict:
    """Fit SAEs to one synthetic run's GNN layers and compare latents with neurons (module docstring).

    Returns:
        A JSON-ready dict: run metadata, settings, SAE quality per (k, layer), and per pool and concept
        the selected unit and its test scores.
    """
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    data = {s: _load_split(run_dir, s) for s in SPLITS}
    layers = [k for k in data["test"]["acts"] if k.startswith("h") and k != "h0"]
    labels = data["test"]["meta"]["label_names"]
    y = {s: data[s]["y"].float().numpy().reshape(len(data[s]["ids"]), -1) > 0.5 for s in SPLITS}
    y_int = {s: y[s].astype(int) for s in SPLITS}

    # Neurons are scored on raw activations (per-unit rescaling does not change AUROC).
    raw = {s: {l: data[s]["acts"][l].float().numpy() for l in layers} for s in SPLITS}
    nv, names, _ = stack_units({l: raw["val"][l] for l in layers})
    nt, _, _ = stack_units({l: raw["test"][l] for l in layers})
    pools = {"neuron": select_and_eval(nv, nt, y["val"], y["test"], names)}

    quality, timing = {}, {}
    for k in ks:
        t0 = time.time()
        lat, quality[str(k)] = fit_layer_saes(raw, layers, k, expansion, steps, seed)
        lv, lnames, _ = stack_units(lat["val"])
        lt, _, _ = stack_units(lat["test"])
        pools[f"sae_k{k}"] = select_and_eval(lv, lt, y["val"], y["test"], lnames)
        timing[f"sae_k{k}"] = round(time.time() - t0, 1)

    # Degree statistics of each split graph (synthetic split files hold the edges).
    deg = {}
    for s in SPLITS:
        g = torch.load(Path(cfg["data_dir"]) / f"{s}.pt", weights_only=False)
        f = degree_features(g.edge_index.numpy(), g.num_nodes)
        deg[s] = {name: np.log1p(v.astype(np.float64)) for name, v in f.items()}
    dnames = list(deg["test"])
    dv = np.stack([deg["val"][n] for n in dnames], 1)
    dt = np.stack([deg["test"][n] for n in dnames], 1)
    pools["degree_stat"] = select_and_eval(dv, dt, y["val"], y["test"], dnames)

    t0 = time.time()
    x_tr, x_te = _zscore(np.concatenate([raw["train"][l] for l in layers], 1),
                         np.concatenate([raw["test"][l] for l in layers], 1))
    d_tr, d_te = _zscore(np.stack([deg["train"][n] for n in dnames], 1), dt)
    probes = {"probe_hidden": probe(x_tr, y_int["train"], x_te, y_int["test"]),
              "probe_degree": probe(d_tr, y_int["train"], d_te, y_int["test"])}
    timing["probes"] = round(time.time() - t0, 1)

    return {
        "run_id": cfg["run_id"], "rung": cfg["rung"], "num_layers": cfg["num_layers"], "seed": cfg["seed"],
        "labels": labels, "layers": layers,
        "protocol": {**data["test"]["meta"]["protocol"], "select": "val, signed AUROC", "evaluate": "test",
                     "ks": list(ks), "primary_k": PRIMARY_K, "expansion": expansion, "steps": steps,
                     "seed": seed, "sae_input": "train-centered, one global scale per layer",
                     "probe_input": "per-dim z-score, sd floor 1e-3 x mean sd"},
        "base_rate_test": [round(float(r), 4) for r in y["test"].mean(0)],
        "sae_quality": quality, "timing_s": timing,
        "pools": {name: dict(zip(labels, rows)) for name, rows in (pools | probes).items()},
    }


# --------------------------------------------------------------------------- across runs


POOL_ORDER = ("degree_stat", "neuron", "sae_k4", "sae_k8", "sae_k16", "probe_degree", "probe_hidden")


def _groups(results: list[dict]) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = {}
    for r in results:
        g.setdefault(f"{r['rung']} L{r['num_layers']}", []).append(r)
    return dict(sorted(g.items()))


def run_tests(results: list[dict], metric: str = "auroc_test", k: int = PRIMARY_K, q: float = 0.05) -> list[dict]:
    """Pre-specified H3 test: per group and concept, is the best SAE latent (``k``) better than the best neuron?

    One-sided paired t-test over seeds of ``metric(SAE) - metric(neuron)``, ``H1: mean > 0``; BH-FDR at
    ``q`` over all groups and concepts.
    """
    rows = []
    for grp, runs in _groups(results).items():
        for c in runs[0]["labels"]:
            d = np.array([r["pools"][f"sae_k{k}"][c][metric] - r["pools"]["neuron"][c][metric] for r in runs])
            if len(d) < 2 or np.allclose(d, d[0]):
                t, p = float("nan"), float("nan")
            else:
                res = stats.ttest_1samp(d, 0.0, alternative="greater")
                t, p = float(res.statistic), float(res.pvalue)
            rows.append({"group": grp, "concept": c, "metric": metric, "k": k, "n_seeds": len(d),
                         "neuron": round(float(np.mean([r["pools"]["neuron"][c][metric] for r in runs])), 4),
                         "sae": round(float(np.mean([r["pools"][f"sae_k{k}"][c][metric] for r in runs])), 4),
                         "mean_diff": round(float(d.mean()), 4),
                         "sd_diff": round(float(d.std(ddof=1)), 4) if len(d) > 1 else None, "t": t, "p": p})
    p = np.array([r["p"] for r in rows])
    ok = ~np.isnan(p)
    qv = np.full(len(p), np.nan)
    if ok.any():
        qv[ok] = stats.false_discovery_control(p[ok], method="bh")
    for r, v in zip(rows, qv):
        r["q_bh"] = None if np.isnan(v) else float(f"{v:.3g}")
        r["significant"] = bool(v <= q) if not np.isnan(v) else False
        r["t"] = None if np.isnan(r["t"]) else round(r["t"], 3)
        r["p"] = None if np.isnan(r["p"]) else float(f"{r['p']:.3g}")
    return rows


def summarize(results: list[dict], metric: str = "auroc_test") -> tuple[list[dict], str]:
    """Group x concept x pool table (mean ± sd over seeds) as CSV rows and Markdown, plus SAE quality."""
    rows, md = [], []
    groups = _groups(results)
    pools = [p for p in POOL_ORDER if p in results[0]["pools"]]
    md.append(f"Test {metric.split('_')[0].upper()} per concept; units selected on val; mean ± sd over seeds "
              f"({', '.join(f'{g}: {len(v)}' for g, v in groups.items())}).\n")
    for grp, runs in groups.items():
        md += [f"\n**{grp}**\n", "| Concept | " + " | ".join(pools) + " |", "|---|" + "---|" * len(pools)]
        for c in runs[0]["labels"]:
            cells, row = [], {"group": grp, "concept": c, "metric": metric}
            for pool in pools:
                v = np.array([r["pools"][pool][c][metric] for r in runs])
                sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
                cells.append(f"{v.mean():.3f} ± {sd:.3f}")
                row[f"{pool}_mean"], row[f"{pool}_sd"] = round(float(v.mean()), 4), round(sd, 4)
            rows.append(row)
            md.append(f"| {c} | " + " | ".join(cells) + " |")
    md += ["\n**SAE quality** (mean over seeds and layers): FVE on test / dead-latent fraction on train\n",
           "| Group | " + " | ".join(f"k={k}" for k in results[0]["protocol"]["ks"]) + " |",
           "|---|" + "---|" * len(results[0]["protocol"]["ks"])]
    for grp, runs in groups.items():
        cells = []
        for k in runs[0]["protocol"]["ks"]:
            fve = [q["fve_test"] for r in runs for q in r["sae_quality"][str(k)].values()]
            dead = [q["dead_frac_train"] for r in runs for q in r["sae_quality"][str(k)].values()]
            cells.append(f"{np.mean(fve):.3f} / {np.mean(dead):.3f}")
        md.append(f"| {grp} | " + " | ".join(cells) + " |")
    return rows, "\n".join(md)


def _write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    """CLI entry point; see the module docstring."""
    p = argparse.ArgumentParser(description="TopK SAEs on GNN hidden states vs single neurons (H3).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="runs/<run_id> of a synthetic run with train/val/test activations")
    src.add_argument("--summarize", type=Path, nargs="+", help="per-run .json files to merge into tables and tests")
    p.add_argument("--out", type=Path, required=True, help="output directory (per run) or table prefix")
    p.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    p.add_argument("--expansion", type=int, default=8)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--q", type=float, default=0.05)
    args = p.parse_args()
    if args.run:
        try:  # concurrent array tasks on NFS (see analysis/ablation.py)
            args.out.mkdir(parents=True, exist_ok=True)
        except FileExistsError:
            if not args.out.is_dir():
                raise
        res = sae_run(args.run, tuple(args.ks), args.expansion, args.steps, args.seed)
        path = args.out / f"{res['run_id']}.json"
        path.write_text(json.dumps(res, indent=2))
        print(f"wrote {path}; timing {res['timing_s']}")
        return
    results = [json.loads(f.read_text()) for f in args.summarize]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for metric in ("auroc_test", "ap_test"):
        rows, md = summarize(results, metric)
        tag = metric.split("_")[0]
        _write_csv(rows, Path(f"{args.out}_{tag}.csv"))
        Path(f"{args.out}_{tag}.md").write_text(md + "\n")
        print(md, "\n")
    tests = run_tests(results, "auroc_test", PRIMARY_K, args.q)
    _write_csv(tests, Path(f"{args.out}_tests.csv"))
    n_sig = sum(t["significant"] for t in tests)
    n_def = sum(t["p"] is not None for t in tests)
    lines = [f"H3 test (pre-specified): best SAE latent (k={PRIMARY_K}) vs best neuron, test AUROC, one-sided paired "
             f"t over seeds, BH-FDR q = {args.q} over {n_def} defined tests: {n_sig} significant.", "",
             "| Group | Concept | Neuron | SAE | Mean diff ± sd | t | p | q | Sig. |", "|---|---|---|---|---|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {t['group']} | {t['concept']} | {t['neuron']} | {t['sae']} | {t['mean_diff']} ± {t['sd_diff']} "
                     f"| {t['t']} | {t['p']} | {t['q_bh']} | {'✓' if t['significant'] else ''} |")
    Path(f"{args.out}_tests.md").write_text("\n".join(lines) + "\n")
    print(lines[0])


if __name__ == "__main__":
    main()
