"""Tests for the TopK SAE analysis (analysis.sae)."""

import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from amlinterp.analysis.sae import TopKSAE, fit_sae, minority_ap, run_tests, sae_quality, sae_run, select_and_eval, summarize


def test_topk_codes_are_sparse_nonnegative_and_decoder_unit_norm():
    sae = TopKSAE(d=8, n_latents=32, k=3)
    z = sae.encode(torch.randn(50, 8))
    assert ((z > 0).sum(-1) <= 3).all() and (z >= 0).all()
    assert torch.allclose(sae.decoder.weight.norm(dim=0), torch.ones(32), atol=1e-5)


def test_fit_sae_recovers_planted_sparse_dictionary():
    """Data = 2 of 24 unit directions per sample; a k=4 SAE should reconstruct it and find each direction."""
    g = torch.Generator().manual_seed(0)
    atoms = torch.randn(24, 16, generator=g)
    atoms /= atoms.norm(dim=1, keepdim=True)
    idx = torch.stack([torch.randperm(24, generator=g)[:2] for _ in range(4000)])
    coef = torch.rand(4000, 2, generator=g) + 0.5
    x = (coef[..., None] * atoms[idx]).sum(1)
    x = (x - x.mean(0)) / x.std(0)
    sae, _ = fit_sae(x, k=4, expansion=4, steps=1500, batch_size=256, lr=3e-3, seed=0)
    q = sae_quality(sae, x, x)
    assert q["fve_test"] > 0.85 and q["l0_test"] <= 4
    # Each planted direction is matched by some decoder column (in z-scored space, so compare after mapping).
    with torch.no_grad():
        z = sae.encode(x)
        member = torch.zeros(4000, 24).scatter_(1, idx, 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):  # dead latents have zero variance
            corr = np.corrcoef(np.concatenate([z.numpy(), member.numpy()], 1).T)[:z.shape[1], z.shape[1]:]
    assert (np.nanmax(corr, axis=0) > 0.7).mean() >= 0.75


def test_select_and_eval_uses_val_selection_and_keeps_sign():
    rng = np.random.default_rng(0)
    n = 400
    y_val = (rng.random((n, 2)) < 0.3)
    y_test = (rng.random((n, 2)) < 0.3)
    def acts(y):
        a = rng.normal(size=(n, 5))
        a[:, 1] += 3 * y[:, 0]        # unit 1 detects concept 0 by being high
        a[:, 3] -= 3 * y[:, 1]        # unit 3 detects concept 1 by being low
        return a
    res = select_and_eval(acts(y_val), acts(y_test), y_val, y_test, [f"u{i}" for i in range(5)])
    assert res[0]["unit"] == "u1" and res[0]["sign"] == 1 and res[0]["auroc_test"] > 0.9
    assert res[1]["unit"] == "u3" and res[1]["sign"] == -1 and res[1]["auroc_test"] > 0.9


def test_minority_ap_flips_majority_concepts():
    y = np.array([1, 1, 1, 0, 1, 0, 1, 1])
    s = np.array([.9, .8, .7, .1, .6, .65, .5, .4])
    assert minority_ap(y, s) == average_precision_score(1 - y, -s)
    assert minority_ap(1 - y, -s) == average_precision_score(1 - y, -s)


def _fake_run(root, seed, rung="R3"):
    """A run directory with train/val/test activations whose h2 unit 0 encodes concept 0."""
    from torch_geometric.data import Data
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)
    run = root / f"synth_{rung}_L2_h8_s{seed}"
    run.mkdir()
    rng = np.random.default_rng(seed)
    n = 300
    for i, split in enumerate(("train", "val", "test")):
        ei = torch.from_numpy(rng.integers(0, n, size=(2, 900)))
        indeg = torch.bincount(ei[1], minlength=n)
        y = torch.stack([(indeg > 3).float(), torch.from_numpy((rng.random(n) < 0.7).astype(np.float32))], 1)
        torch.save(Data(edge_index=ei, num_nodes=n, y=y), data_dir / f"{split}.pt")
        acts = {f"h{l}": torch.randn(n, 8) for l in range(3)}
        acts["h2"][:, 0] += 2 * y[:, 0]
        torch.save({"acts": acts, "y": y, "ids": torch.arange(n), "logits": torch.zeros(n, 2),
                    "meta": {"label_names": ["deg_in", "C6"], "protocol": {"rung": rung, "ego_mode": "exact"}}},
                   run / f"activations_{split}.pt")
    (run / "config.json").write_text(json.dumps({"run_id": run.name, "rung": rung, "num_layers": 2, "seed": seed,
                                                 "data_dir": str(data_dir)}))
    return run


def test_sae_run_end_to_end_and_summary(tmp_path):
    results = [sae_run(_fake_run(tmp_path, s), ks=(2,), expansion=2, steps=60) for s in (1, 2, 3)]
    r = results[0]
    assert set(r["pools"]) == {"neuron", "sae_k2", "degree_stat", "probe_hidden", "probe_degree"}
    assert r["layers"] == ["h1", "h2"] and r["pools"]["neuron"]["deg_in"]["unit"] == "h2:0"
    assert r["pools"]["degree_stat"]["deg_in"]["unit"] == "in_degree"
    assert r["pools"]["degree_stat"]["deg_in"]["auroc_test"] == 1.0
    for res in results:
        res["protocol"]["ks"] = [2]
    rows, md = summarize(results, "auroc_test")
    assert len(rows) == 2 and "R3 L2" in md
    tests = run_tests(results, "auroc_test", k=2)
    assert len(tests) == 2 and all(t["n_seeds"] == 3 for t in tests)
