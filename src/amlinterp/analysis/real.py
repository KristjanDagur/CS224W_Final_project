"""H1-H3 on the real datasets: Ethereum phishing (node task) and AMLworld HI-Small (edge task).

The synthetic models are trained on the pattern labels, so finding pattern detectors in them is
expected. The real-data models are trained only on phishing / laundering, which makes the real data
the sharper test: **do the provable structural detectors emerge without supervision, at the rung
where theory says they become computable (H1), does the classifier use them (H2), and do SAEs find
detectors single neurons miss (H3)?** One trained run is analysed per call, with the synthetic
protocol wherever it carries over:

1. **Seeded passes.** The run's own loaders and batch protocol (batch ego IDs, neighbor sampling)
   are used, and the RNG is reseeded before every pass, so every pass samples the same subgraphs.
   The training pass records each node-state unit's mean over all processed nodes (the ablation
   value, AGENTS.md fact 8) and keeps the GNN-layer activations of a fixed random subset of
   ``N_TRAIN`` items (a hash of the item ID) plus every positive item.
2. **Concepts** (``analysis.concepts``): six structural masks per item, enumerated on the split's
   graph for every item, plus the task label. On AML, the pattern types of ``*_Patterns.txt`` are
   added as concepts *within the laundering transactions* (pattern X vs. other laundering), which
   removes the label confound of fact 6; their CIs resample attempts.
3. **Unit pools (H1, H3)**, each scored by one rule: best unit per concept by signed AUROC on
   validation, evaluated on test (AUROC and minority-class AP): the neurons of h1..hL, the latents
   of one TopK SAE per layer (k = 8, 8x expansion, fitted on the training subset; ``analysis.sae``),
   and the item's degree statistics. Logistic probes on all neurons and on the degree statistics are
   the ceilings. On AML an item's layer state is ``[h(u) || h(v)]`` (128 units per layer).
4. **Mean ablation (H2)** of each concept's top ``TOP_K`` distinct node-state units (selected on
   validation; on AML a unit of h(u) or h(v) maps to the same node unit), and of ``N_RANDOM`` random
   sets of ``TOP_K`` units, scored as the change of the test F1 at the run's validation-tuned
   threshold and of the test PR-AUC.

Results are written per run; ``--summarize`` builds the tables and the pre-registered tests.

Usage::

    python -m amlinterp.analysis.real --run runs/eth_R3_L2_h64_s1 --out runs/analysis/real
    python -m amlinterp.analysis.real --summarize runs/analysis/real/*.json --out runs/analysis/real_tables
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
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from amlinterp.analysis.ablation import mean_ablation, random_unit_sets
from amlinterp.analysis.hooks import load_run, protocol
from amlinterp.analysis.sae import PRIMARY_K, _center_scale, _zscore, fit_sae, minority_ap, probe, sae_quality
from amlinterp.train import build_model, seed_everything

TOP_K = 5
N_RANDOM = 20
N_TRAIN = 200_000
SAE_EXPANSION = 8
SAE_STEPS = 3000
MIN_POS = 5
"""A concept is scored on a split only if it has at least this many positives and negatives there."""
PATTERN_TYPES = ("FAN-IN", "FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", "BIPARTITE", "STACK", "RANDOM")


# --------------------------------------------------------------------------- passes


def _hash_keep(ids: np.ndarray, frac: float) -> np.ndarray:
    """Deterministic pseudo-random subset of item IDs (Knuth multiplicative hash), about ``frac`` of them."""
    h = (ids.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)
    return h < np.uint64(int(frac * 2**32))


@torch.no_grad()
def collect(model, task, split: str, seed: int, keep_frac: float | None = None, means: bool = False,
            intervention=None, acts: bool = True) -> dict:
    """One seeded pass over a split.

    Args:
        keep_frac: keep activations only for a hash subset of this fraction plus every positive item
            (``None`` keeps all items).
        means: also return each node-state unit's mean over all processed nodes, per layer.
        intervention: optional ``GINLadder.set_intervention`` function (ablation).
        acts: collect GNN-layer activations (``False`` for ablation passes).

    Returns:
        ``{"y", "prob", "ids"}`` for every scored item, and if ``acts``: ``"acts"`` (layer -> (N_kept, d)),
        ``"kept_ids"``, ``"kept_y"``, ``"kept_random"`` (in the hash subset); with ``means``: ``"means"``.
    """
    model.eval()
    seed_everything(seed)
    sums, counts = {}, {}

    def record(layer, h):
        sums[layer] = sums.get(layer, 0) + h.sum(0).double()
        counts[layer] = counts.get(layer, 0) + h.shape[0]
        return h

    model.set_intervention(record if means else intervention)
    out = {"y": [], "prob": [], "ids": [], "acts": {}, "kept_ids": [], "kept_y": [], "kept_random": []}
    try:
        for batch in task.loader(split, shuffle=False):
            logits, y, hidden, ids = task.forward(model, batch, "cpu", return_hidden=True)
            ids_np, y_np = ids.numpy(), y.numpy()
            out["y"].append(y_np)
            out["prob"].append(task.probs(logits)[:, 0].numpy())
            out["ids"].append(ids_np)
            if not acts:
                continue
            rand = _hash_keep(ids_np, keep_frac) if keep_frac is not None else np.ones(len(ids_np), dtype=bool)
            keep = rand | (y_np == 1)
            for l, h in enumerate(hidden[1:], start=1):
                out["acts"].setdefault(f"h{l}", []).append(h[keep].numpy())
            out["kept_ids"].append(ids_np[keep])
            out["kept_y"].append(y_np[keep])
            out["kept_random"].append(rand[keep])
    finally:
        model.set_intervention(None)
    res = {k: np.concatenate(out[k]) for k in ("y", "prob", "ids")}
    if acts:
        res["acts"] = {l: np.concatenate(v) for l, v in out["acts"].items()}
        res |= {k: np.concatenate(out[k]) for k in ("kept_ids", "kept_y", "kept_random")}
    if means:
        res["means"] = {l: (sums[l] / counts[l]).float() for l in sums}
    return res


def _rows(concept_ids: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Positions of ``ids`` in ``concept_ids``."""
    order = np.argsort(concept_ids)
    pos = order[np.searchsorted(concept_ids[order], ids)]
    if not np.array_equal(concept_ids[pos], ids):
        raise ValueError("scored items missing from concepts.pt")
    return pos


# --------------------------------------------------------------------------- scoring


def auroc_fast(x: np.ndarray, y: np.ndarray, chunk: int = 64) -> np.ndarray:
    """(K, M) AUROC of every column of ``x`` (N, K) for every concept of ``y`` (N, M), ties counted 1/2.

    Uses the rank-sum form, so memory is O(N * chunk). Concepts without positives or negatives get NaN.
    """
    yf = y.astype(np.float64)
    n1 = yf.sum(0)
    n0 = len(y) - n1
    out = np.empty((x.shape[1], y.shape[1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        for s in range(0, x.shape[1], chunk):
            r = rankdata(x[:, s:s + chunk].astype(np.float32), axis=0)
            out[s:s + chunk] = ((yf.T @ r - (n1 * (n1 + 1) / 2)[:, None]) / (n1 * n0)[:, None]).T
    return out


def _group_ci(y: np.ndarray, s: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0) -> list[float]:
    """95% CI of the AUROC of score ``s`` with groups (attempts) resampled with replacement."""
    uniq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv].astype(float)
        yw = y[w > 0]
        if yw.min() == yw.max():
            continue
        vals.append(roc_auc_score(y, s, sample_weight=w))
    return [round(float(v), 4) for v in np.percentile(vals, [2.5, 97.5])] if vals else [None, None]


def best_units(val: dict[str, np.ndarray], test: dict[str, np.ndarray], y_val: np.ndarray, y_test: np.ndarray,
               names: list[str], groups_test: np.ndarray | None = None) -> tuple[dict, dict]:
    """Per concept: the best unit over all layers by signed AUROC on val, scored on test.

    Args:
        val, test: layer -> (N, K) activations of the same units on the two splits.
        y_val, y_test: (N, M) concept masks.
        names: M concept names.
        groups_test: optional attempt IDs of the test items, for a group-bootstrap CI.

    Returns:
        ``(results, signed_val)``: results per concept (``None`` if a split lacks positives or
        negatives); ``signed_val[layer]`` is the (K, M) signed validation AUROC (for unit ranking).
    """
    ok = [min(y_val[:, j].sum(), (~y_val[:, j]).sum(), y_test[:, j].sum(), (~y_test[:, j]).sum()) >= MIN_POS
          for j in range(len(names))]
    signed_val, raw_val = {}, {}
    for layer in val:
        raw_val[layer] = auroc_fast(val[layer], y_val)
        signed_val[layer] = np.maximum(raw_val[layer], 1 - raw_val[layer])
    results = {}
    for j, c in enumerate(names):
        if not ok[j]:
            results[c] = None
            continue
        layer = max(signed_val, key=lambda l: np.nanmax(signed_val[l][:, j]))
        k = int(np.nanargmax(signed_val[layer][:, j]))
        sign = 1 if raw_val[layer][k, j] >= 0.5 else -1
        s = sign * test[layer][:, k].astype(np.float64)
        r = {"unit": f"{layer}:{k}", "sign": sign, "auroc_val": round(float(signed_val[layer][k, j]), 4),
             "auroc_test": round(float(roc_auc_score(y_test[:, j], s)), 4),
             "ap_test": round(minority_ap(y_test[:, j], s), 4), "pos_test": int(y_test[:, j].sum())}
        if groups_test is not None:
            r["auroc_test_ci95"] = _group_ci(y_test[:, j], s, groups_test)
        results[c] = r
    return results, signed_val


def _probes(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, names: list[str]) -> dict:
    """Logistic probe per concept (``analysis.sae.probe``, z-scored inputs); ``None`` where a split is too unbalanced."""
    ok = [j for j in range(len(names)) if min(y_tr[:, j].sum(), (~y_tr[:, j]).sum()) >= MIN_POS
          and min(y_te[:, j].sum(), (~y_te[:, j]).sum()) >= MIN_POS]
    out = {c: None for c in names}
    if ok:
        a, b = _zscore(x_tr, x_te)
        for j, r in zip(ok, probe(a, y_tr[:, ok].astype(int), b, y_te[:, ok].astype(int))):
            out[names[j]] = r
    return out


def _encode(sae, x: np.ndarray, chunk: int = 65536) -> np.ndarray:
    with torch.no_grad():
        return np.concatenate([sae.encode(torch.from_numpy(x[i:i + chunk]).float()).numpy().astype(np.float16)
                               for i in range(0, len(x), chunk)])


# --------------------------------------------------------------------------- one run


def _concept_sets(cfg: dict, data: dict, C: dict) -> dict:
    """Item-level concept masks per split: the structural set (all items) and, on AML, the pattern set (laundering only)."""
    label = "phishing" if cfg["dataset"] == "eth" else "laundering"
    pat = torch.load(Path(cfg["data_dir"]) / "patterns.pt", weights_only=False) if C["kind"] == "edge" else None
    sets = {"names": list(C["names"]) + [label], "degree_names": list(C["degree_names"])}
    for split, d in data.items():
        ids_key = "kept_ids" if split == "train" else "ids"
        ids, y = d[ids_key], d["kept_y" if split == "train" else "y"]
        rows = _rows(C[split]["ids"].numpy(), ids)
        e = {"struct": np.concatenate([C[split]["concepts"].numpy()[rows], (y == 1)[:, None]], 1),
             "degree": C[split]["degree"].numpy()[rows]}
        if pat is not None:
            pos = y == 1
            ptype = pat["pattern_type"].numpy()[ids[pos]]
            e["pos"] = pos
            e["pattern"] = np.stack([ptype == list(pat["type_names"]).index(t) for t in PATTERN_TYPES], 1)
            att = pat["attempt_id"].numpy()[ids[pos]]
            e["groups"] = np.where(att >= 0, att, -1 - np.arange(len(att)))  # 'none': one unit per edge
        sets[split] = e
    return sets


def analyse_run(run_dir: Path, out_dir: Path, seed: int = 0, n_train: int = N_TRAIN, untrained: int | None = None) -> dict:
    """Stage 1 (H1, H3) and stage 2 (H2) for one run; resumable through files in ``out_dir``.

    With ``untrained=i`` the run's architecture is scored at a random initialization (torch seed ``i``)
    instead of its checkpoint, stage 1 only: the control for how much of H1 the architecture gives
    before any training (exploratory, 2026-12-05). The result is named ``<run_id>_init<i>`` and
    carries ``seed = i``.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg, task, model = load_run(run_dir, "cpu")
    name = cfg["run_id"]
    if untrained is not None:
        torch.manual_seed(untrained)
        model = build_model(cfg, task).eval()   # BatchNorm keeps its initial running statistics
        name = f"{name}_init{untrained}"
    stage1_path, means_path = out_dir / f"{name}.stage1.json", out_dir / f"{name}.means.pt"
    partial_path, final_path = out_dir / f"{name}.ablation_partial.json", out_dir / f"{name}.json"
    thr = float(next(iter(json.loads((run_dir / "thresholds.json").read_text()).values())))
    C = torch.load(Path(cfg["data_dir"]) / "concepts.pt", weights_only=False)

    def score(y, prob):
        m = task.metrics(y[:, None], prob[:, None], np.array([thr]))
        return {"f1": round(m["mean_f1"], 3), "pr_auc": round(m["mean_pr_auc"], 3)}

    if not stage1_path.exists():
        t0 = time.time()
        n_items = len(C["train"]["ids"])
        data = {"train": collect(model, task, "train", seed, keep_frac=min(1.0, n_train / n_items), means=True)}
        torch.save(data["train"].pop("means"), means_path)
        data["val"] = collect(model, task, "val", seed)
        data["test"] = collect(model, task, "test", seed)
        timing = {"passes": round(time.time() - t0, 1)}
        sets = _concept_sets(cfg, data, C)
        layers = list(data["test"]["acts"])
        tr_rand = data["train"]["kept_random"]
        acts = {s: data[s]["acts"] for s in ("val", "test")}
        st = {s: sets[s] for s in ("train", "val", "test")}
        names = sets["names"]

        def pools_for(val_acts, test_acts):
            res = {"struct": best_units(val_acts, test_acts, st["val"]["struct"], st["test"]["struct"], names)}
            if "pattern" in st["val"]:
                pv = {l: a[st["val"]["pos"]] for l, a in val_acts.items()}
                pt = {l: a[st["test"]["pos"]] for l, a in test_acts.items()}
                res["pattern"] = best_units(pv, pt, st["val"]["pattern"], st["test"]["pattern"], list(PATTERN_TYPES),
                                            groups_test=st["test"]["groups"])
            return res

        neuron = pools_for(acts["val"], acts["test"])
        pools = {"neuron": {g: r for g, (r, _) in neuron.items()}}
        degree = pools_for({"deg": st["val"]["degree"]}, {"deg": st["test"]["degree"]})
        pools["degree_stat"] = {g: r for g, (r, _) in degree.items()}

        # H3: one TopK SAE per layer, fitted on the random training subset.
        t1, quality, lat_val, lat_test = time.time(), {}, {}, {}
        for i, l in enumerate(layers):
            xtr, xv, xt = _center_scale(data["train"]["acts"][l][tr_rand], acts["val"][l], acts["test"][l])
            sae, info = fit_sae(torch.from_numpy(xtr).float(), PRIMARY_K, SAE_EXPANSION, SAE_STEPS, seed=seed + 1000 * i + PRIMARY_K)
            sub = np.random.default_rng(seed).choice(len(xt), min(len(xt), 100_000), replace=False)
            quality[l] = sae_quality(sae, torch.from_numpy(xtr[:100_000]).float(), torch.from_numpy(xt[sub]).float()) | info
            lat_val[f"sae_{l}"], lat_test[f"sae_{l}"] = _encode(sae, xv), _encode(sae, xt)
            del xtr, xv, xt
        sae_res = pools_for(lat_val, lat_test)
        pools[f"sae_k{PRIMARY_K}"] = {g: r for g, (r, _) in sae_res.items()}
        del lat_val, lat_test
        timing["sae"] = round(time.time() - t1, 1)

        # Probes (ceilings): structural concepts on the random subset, the label on all kept items,
        # patterns on the laundering items.
        t1 = time.time()
        h_tr = np.concatenate([data["train"]["acts"][l] for l in layers], 1)
        h_te = np.concatenate([acts["test"][l] for l in layers], 1)
        tr, te = st["train"], st["test"]
        for pname, (x_tr, x_te) in {"probe_hidden": (h_tr, h_te), "probe_degree": (tr["degree"], te["degree"])}.items():
            pools[pname] = {"struct": _probes(x_tr[tr_rand], tr["struct"][tr_rand, :-1], x_te, te["struct"][:, :-1], names[:-1])
                                      | _probes(x_tr, tr["struct"][:, -1:], x_te, te["struct"][:, -1:], names[-1:])}
            if "pattern" in tr:
                pools[pname]["pattern"] = _probes(x_tr[tr["pos"]], tr["pattern"], x_te[te["pos"]], te["pattern"],
                                                  list(PATTERN_TYPES))
        timing["probes"] = round(time.time() - t1, 1)

        # Ablation targets: top TOP_K distinct node-state units per concept, ranked on val.
        hidden = cfg["hidden"]
        selection = {}
        for g, (_, signed) in neuron.items():
            cn = names if g == "struct" else list(PATTERN_TYPES)
            for j, c in enumerate(cn):
                if pools["neuron"][g][c] is None:
                    continue
                cand = sorted(((float(signed[l][k, j]), int(l[1:]), k % hidden) for l in signed
                               for k in range(signed[l].shape[0]) if np.isfinite(signed[l][k, j])), reverse=True)
                units = []
                for _, layer, unit in cand:
                    if (layer, unit) not in units:
                        units.append((layer, unit))
                    if len(units) == TOP_K:
                        break
                selection[f"{g}:{c}"] = [f"h{l}:{u}" for l, u in units]

        stage1 = {
            "run_id": name, "dataset": cfg["dataset"], "rung": cfg["rung"],
            "seed": cfg["seed"] if untrained is None else untrained, "untrained_init": untrained,
            "num_layers": cfg["num_layers"], "hidden": hidden, "layers": layers,
            "protocol": {**protocol(cfg, task), "eval_seed": seed, "n_train_random": int(tr_rand.sum()),
                         "n_train_kept": int(len(tr_rand)), "select": "val, signed AUROC", "evaluate": "test",
                         "sae": {"k": PRIMARY_K, "expansion": SAE_EXPANSION, "steps": SAE_STEPS,
                                 "input": "train-centered, one global scale per layer"},
                         "threshold": thr, "top_k": TOP_K, "n_random": N_RANDOM,
                         "means": "train split, all processed nodes"},
            "concepts": names, "patterns": list(PATTERN_TYPES) if "pattern" in st["test"] else [],
            "rates_test": {c: round(float(r), 5) for c, r in zip(names, st["test"]["struct"].mean(0))},
            "pattern_counts_test": ({t: int(v) for t, v in zip(PATTERN_TYPES, st["test"]["pattern"].sum(0))}
                                    if "pattern" in st["test"] else {}),
            "clean_test": score(data["test"]["y"], data["test"]["prob"]),
            "sae_quality": quality, "pools": pools, "ablation_units": selection, "timing_s": timing,
        }
        stage1_path.write_text(json.dumps(stage1, indent=1))
        del data, acts, h_tr, h_te
    stage1 = json.loads(stage1_path.read_text())
    if untrained is not None:
        final_path.write_text(json.dumps(stage1, indent=1))
        return stage1

    # Stage 2 (H2): mean ablation on test with the RNG reseeded before every pass.
    means = torch.load(means_path, weights_only=False)
    part = json.loads(partial_path.read_text()) if partial_path.exists() else {}
    rng = np.random.default_rng(seed + 1000 * TOP_K)
    rand_sets = random_unit_sets(cfg["num_layers"], cfg["hidden"], TOP_K, N_RANDOM, rng)
    jobs = {"clean_repeat": None}
    jobs |= {f"concept|{k}": [(int(u.split(":")[0][1:]), int(u.split(":")[1])) for u in v]
             for k, v in stage1["ablation_units"].items()}
    jobs |= {f"random|{i}": s for i, s in enumerate(rand_sets)}
    t0 = time.time()
    for key, units in jobs.items():
        if key in part:
            continue
        fn = None if units is None else mean_ablation(units, means)
        r = collect(model, task, "test", seed, intervention=fn, acts=False)
        part[key] = score(r["y"], r["prob"]) | ({"units": [f"h{l}:{u}" for l, u in units]} if units else {})
        partial_path.write_text(json.dumps(part))
        print(f"[{time.time() - t0:.0f}s] {key} {part[key]['f1']} {part[key]['pr_auc']}", flush=True)
    clean = stage1["clean_test"]
    abl = {"clean_repeat": part["clean_repeat"], "concepts": {}, "random": []}
    for key, r in part.items():
        if key == "clean_repeat":
            continue
        d = {"delta_f1": round(clean["f1"] - r["f1"], 3), "delta_pr_auc": round(clean["pr_auc"] - r["pr_auc"], 3),
             "units": r["units"]}
        if key.startswith("concept|"):
            abl["concepts"][key.split("|", 1)[1]] = d
        else:
            abl["random"].append(d)
    final = stage1 | {"ablation": abl}
    final_path.write_text(json.dumps(final, indent=1))
    return final


# --------------------------------------------------------------------------- across runs

H1_PREDICTIONS = {
    # dataset: [(concept, higher rung, lower rung)], pre-registered 2026-12-04 before any real-data activation was looked at.
    "eth": [("deg_out", "R1", "R0"), ("fan_out", "R1", "R0"), ("fan_in", "R2", "R1"), ("fan_out", "R2", "R1"),
            ("C2", "R3", "R2")],
    "aml": [("src_deg_out", "R1", "R0"), ("src_fan_out", "R1", "R0"), ("dst_fan_in", "R2", "R1"),
            ("src_fan_out", "R2", "R1"), ("C2", "R3", "R2"), ("C3", "R3", "R2")],
}
H1_CONTROLS = {"eth": [("C3", "R3", "R2")]}
"""Concepts that 2 layers cannot compute at any rung (a node-level 3-cycle needs 3 layers): no rise is predicted."""
RUNGS = ("R0", "R1", "R2", "R3")


def _dataset(r: dict) -> str:
    return "eth" if r["dataset"] == "eth" else "aml"


def _entries(results: list[dict]):
    """Yield (dataset, rung, seed, group, concept, pools dict) for every scored concept."""
    for r in results:
        for g in ("struct", "pattern"):
            for pool, by_group in r["pools"].items():
                for c, e in (by_group.get(g) or {}).items():
                    yield _dataset(r), r["rung"], r["seed"], g, c, pool, e


def _bh(p: list[float]) -> list[float]:
    p = np.asarray(p, dtype=float)
    return stats.false_discovery_control(p).tolist() if len(p) else []


def run_tests(results: list[dict]) -> dict:
    """The pre-registered tests: H1 (Welch, one-sided), H2 (one-sample on concept - random), H3 (paired), each BH-corrected."""
    val = {}
    for ds, rung, seed, g, c, pool, e in _entries(results):
        if e is not None and "auroc_test" in e:
            val.setdefault((ds, g, c, pool, rung), {})[seed] = e["auroc_test"]
    h1 = []
    for ds, preds in H1_PREDICTIONS.items():
        for c, hi, lo in preds:
            a, b = val.get((ds, "struct", c, "neuron", hi), {}), val.get((ds, "struct", c, "neuron", lo), {})
            if len(a) >= 2 and len(b) >= 2:
                t = stats.ttest_ind(list(a.values()), list(b.values()), equal_var=False, alternative="greater")
                h1.append({"dataset": ds, "concept": c, "higher": hi, "lower": lo, "mean_hi": np.mean(list(a.values())),
                           "mean_lo": np.mean(list(b.values())), "n": [len(a), len(b)], "p": float(t.pvalue)})
    for row, q in zip(h1, _bh([r["p"] for r in h1])):
        row["q"] = q
    controls = []
    for ds, preds in H1_CONTROLS.items():
        for c, hi, lo in preds:
            a, b = val.get((ds, "struct", c, "neuron", hi), {}), val.get((ds, "struct", c, "neuron", lo), {})
            if len(a) >= 2 and len(b) >= 2:
                t = stats.ttest_ind(list(a.values()), list(b.values()), equal_var=False)
                controls.append({"dataset": ds, "concept": c, "higher": hi, "lower": lo, "mean_hi": np.mean(list(a.values())),
                                 "mean_lo": np.mean(list(b.values())), "p_two_sided": float(t.pvalue)})

    h3 = []
    for (ds, g, c, pool, rung), sae in val.items():
        if pool != f"sae_k{PRIMARY_K}":
            continue
        neu = val.get((ds, g, c, "neuron", rung), {})
        seeds = sorted(set(sae) & set(neu))
        if len(seeds) >= 2:
            d = np.array([sae[s] - neu[s] for s in seeds])
            p = 0.5 if np.allclose(d, 0) else float(stats.ttest_rel([sae[s] for s in seeds], [neu[s] for s in seeds],
                                                                    alternative="greater").pvalue)
            h3.append({"dataset": ds, "group": g, "concept": c, "rung": rung, "n": len(seeds), "mean_sae": float(np.mean([sae[s] for s in seeds])),
                       "mean_neuron": float(np.mean([neu[s] for s in seeds])), "p": p})
    for row, q in zip(h3, _bh([r["p"] for r in h3])):
        row["q"] = q

    h2 = {}
    for r in results:
        if "ablation" not in r:
            continue
        rand = np.mean([x["delta_f1"] for x in r["ablation"]["random"]])
        rand_ap = np.mean([x["delta_pr_auc"] for x in r["ablation"]["random"]])
        for key, d in r["ablation"]["concepts"].items():
            h2.setdefault((_dataset(r), r["rung"], key), []).append((d["delta_f1"] - rand, d["delta_pr_auc"] - rand_ap))
    h2_rows = []
    for (ds, rung, key), v in sorted(h2.items()):
        x = np.array(v)
        if len(x) >= 2:
            p = 0.5 if np.allclose(x[:, 0], 0) else float(stats.ttest_1samp(x[:, 0], 0, alternative="greater").pvalue)
            h2_rows.append({"dataset": ds, "rung": rung, "concept": key, "n": len(x), "excess_delta_f1": float(x[:, 0].mean()),
                            "excess_delta_pr_auc": float(x[:, 1].mean()), "p": p})
    for row, q in zip(h2_rows, _bh([r["p"] for r in h2_rows])):
        row["q"] = q
    return {"h1": h1, "h1_controls": controls, "h2": h2_rows, "h3": h3}


def summarize(results: list[dict]) -> list[dict]:
    """Long table: mean and sd over seeds of test AUROC and AP per dataset, group, concept, pool and rung."""
    acc = {}
    for ds, rung, seed, g, c, pool, e in _entries(results):
        if e is not None:
            acc.setdefault((ds, g, c, pool, rung), []).append((e["auroc_test"], e["ap_test"]))
    rows = []
    for (ds, g, c, pool, rung), v in sorted(acc.items()):
        x = np.array(v)
        rows.append({"dataset": ds, "group": g, "concept": c, "pool": pool, "rung": rung, "n": len(x),
                     "auroc_mean": round(float(x[:, 0].mean()), 4), "auroc_sd": round(float(x[:, 0].std(ddof=1)) if len(x) > 1 else 0.0, 4),
                     "ap_mean": round(float(x[:, 1].mean()), 4), "ap_sd": round(float(x[:, 1].std(ddof=1)) if len(x) > 1 else 0.0, 4)})
    return rows


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _markdown(rows: list[dict], tests: dict) -> str:
    """Rung x concept tables of the neuron, SAE and degree pools, followed by the test results."""
    lines = []
    pools = ("neuron", f"sae_k{PRIMARY_K}", "degree_stat", "probe_hidden", "probe_degree")
    for ds in ("eth", "aml"):
        for g in ("struct", "pattern"):
            sub = [r for r in rows if r["dataset"] == ds and r["group"] == g]
            if not sub:
                continue
            concepts = list(dict.fromkeys(r["concept"] for r in sub))
            lines += [f"### {ds.upper()} {'structural concepts (all items)' if g == 'struct' else 'pattern types (laundering items only)'}: test AUROC, mean ± sd over seeds", "",
                      "| Concept | Pool | " + " | ".join(RUNGS) + " |", "|---|---|" + "---|" * len(RUNGS)]
            for c in concepts:
                for pool in pools:
                    cells = []
                    for rung in RUNGS:
                        m = [r for r in sub if r["concept"] == c and r["pool"] == pool and r["rung"] == rung]
                        cells.append(f"{m[0]['auroc_mean']:.3f} ± {m[0]['auroc_sd']:.3f}" if m else "")
                    if any(cells):
                        lines.append(f"| {c} | {pool} | " + " | ".join(cells) + " |")
            lines.append("")
    lines += ["### H1: predicted rises of the best neuron's test AUROC (Welch, one-sided, BH)", "",
              "| Dataset | Concept | Rungs | Mean (higher) | Mean (lower) | p | q |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['dataset']} | {r['concept']} | {r['lower']}→{r['higher']} | {r['mean_hi']:.3f} | {r['mean_lo']:.3f} | "
              f"{r['p']:.3g} | {r['q']:.3g} |" for r in tests["h1"]]
    lines += ["", "Controls (no rise predicted; two-sided p):", ""]
    lines += [f"- {r['dataset']} {r['concept']} {r['lower']}→{r['higher']}: {r['mean_lo']:.3f} → {r['mean_hi']:.3f}, p = {r['p_two_sided']:.3g}"
              for r in tests["h1_controls"]]
    sig2 = [r for r in tests["h2"] if r["q"] < 0.05]
    lines += ["", f"### H2: top-{TOP_K} mean ablation, excess test-F1 drop over random {TOP_K}-unit sets (one-sided, BH): "
              f"{len(sig2)}/{len(tests['h2'])} significant at q < 0.05", "",
              "| Dataset | Rung | Concept | Seeds | Excess ΔF1 | Excess ΔPR-AUC | p | q |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['dataset']} | {r['rung']} | {r['concept']} | {r['n']} | {r['excess_delta_f1']:.2f} | "
              f"{r['excess_delta_pr_auc']:.2f} | {r['p']:.3g} | {r['q']:.3g} |" for r in tests["h2"]]
    sig3 = [r for r in tests["h3"] if r["q"] < 0.05]
    lines += ["", f"### H3: SAE latent (k = {PRIMARY_K}) vs best neuron, test AUROC (paired, one-sided, BH): "
              f"{len(sig3)}/{len(tests['h3'])} significant at q < 0.05", ""]
    lines += [f"- {r['dataset']} {r['rung']} {r['concept']}: SAE {r['mean_sae']:.3f} vs neuron {r['mean_neuron']:.3f}, q = {r['q']:.3g}"
              for r in sig3]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path)
    p.add_argument("--summarize", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--untrained", type=int, default=None, help="score a random initialization with this torch seed")
    a = p.parse_args()
    if a.run:
        analyse_run(a.run, a.out, a.seed, untrained=a.untrained)
    if a.summarize:
        results = [json.loads(f.read_text()) for f in a.summarize if f.name.count(".") == 1]
        rows, tests = summarize(results), run_tests(results)
        a.out.mkdir(parents=True, exist_ok=True)
        _write_csv(rows, a.out / "real_auroc.csv")
        for k in ("h1", "h1_controls", "h2", "h3"):
            _write_csv(tests[k], a.out / f"real_tests_{k}.csv")
        (a.out / "real_tables.md").write_text(_markdown(rows, tests))
        print((a.out / "real_tables.md").read_text())


if __name__ == "__main__":
    main()
