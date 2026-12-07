"""Real-data H1-H3 analysis (analysis.real) end to end on tiny fake AML and ETH data."""

import json

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from amlinterp.analysis import real
from amlinterp.analysis.concepts import build
from amlinterp.train import build_model, make_task


def test_auroc_fast_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    x = np.round(rng.normal(size=(300, 7)), 1)   # many ties
    y = rng.random((300, 3)) < [0.1, 0.5, 0.9]
    got = real.auroc_fast(x, y, chunk=3)
    want = np.array([[roc_auc_score(y[:, j], x[:, k]) for j in range(3)] for k in range(7)])
    assert np.allclose(got, want)


def _fake_run(tmp_path, data_dir, dataset, rung, readout_seed=0):
    cfg = {"dataset": dataset, "data_dir": str(data_dir), "rung": rung, "seed": 1, "run_id": f"{dataset}_{rung}_L2_h8_s1",
           "hidden": 8, "num_layers": 2, "final_dropout": 0.0, "ego_mode": "batch", "batch_size": 64,
           "eval_batch_size": 64, "num_neighbors": [4, 4], "w_ce": [1.0, 6.0], "num_workers": 0}
    from amlinterp.models.gin import RUNGS
    r = RUNGS[rung]
    cfg |= {"reverse_mp": r.reverse_mp, "ports": r.ports, "ego": r.ego}
    task = make_task(cfg)
    torch.manual_seed(readout_seed)
    model = build_model(cfg, task)
    run_dir = tmp_path / cfg["run_id"]
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps(cfg))
    torch.save(model.state_dict(), run_dir / "best.pt")
    (run_dir / "thresholds.json").write_text(json.dumps({"label": 0.5}))
    return run_dir


@pytest.fixture()
def small(monkeypatch):
    monkeypatch.setattr(real, "SAE_STEPS", 20)
    monkeypatch.setattr(real, "N_RANDOM", 2)
    monkeypatch.setattr(real, "MIN_POS", 2)


def _check(res, n_concepts):
    assert len(res["concepts"]) == n_concepts
    neuron = res["pools"]["neuron"]["struct"]
    assert any(e is not None for e in neuron.values())
    for e in neuron.values():
        if e is not None:
            assert 0 <= e["auroc_test"] <= 1 and e["auroc_val"] >= 0.5
    abl = res["ablation"]
    assert abl["clean_repeat"]["f1"] == res["clean_test"]["f1"]   # seeded passes repeat exactly
    assert len(abl["random"]) == 2 and all(len(d["units"]) <= real.TOP_K for d in abl["concepts"].values())


def test_aml_end_to_end(aml_data_dir, tmp_path, small):
    g = torch.load(aml_data_dir / "graph.pt", weights_only=False)
    y = g["y"].numpy()
    rng = np.random.default_rng(1)
    att = np.where(y == 1, rng.integers(0, 12, len(y)), -1).astype(np.int32)
    att[(y == 1) & (rng.random(len(y)) < 0.2)] = -1                     # some 'none' laundering
    ptype = np.where(att >= 0, att % 4, -1).astype(np.int8)            # FAN-IN .. SCATTER-GATHER
    torch.save({"attempt_id": torch.from_numpy(att), "pattern_type": torch.from_numpy(ptype),
                "type_names": list(real.PATTERN_TYPES), "attempts": []}, aml_data_dir / "patterns.pt")
    summary = build("aml", aml_data_dir)
    assert summary["splits"]["test"]["items"] == 100
    run_dir = _fake_run(tmp_path, aml_data_dir, "amlhis", "R3")
    res = real.analyse_run(run_dir, tmp_path / "out")
    _check(res, 7)
    assert res["patterns"] and "pattern" in res["pools"]["neuron"]
    assert all(int(u.split(":")[1]) < 8 for units in res["ablation_units"].values() for u in units)  # node units
    again = real.analyse_run(run_dir, tmp_path / "out")                   # resumes from the stage files
    assert again["ablation"] == res["ablation"]
    tests = real.run_tests([res])
    assert set(tests) == {"h1", "h1_controls", "h2", "h3"}
    assert real._markdown(real.summarize([res]), tests).startswith("### AML")

    # untrained control: stage 1 only, named and seeded by the init seed
    unt = real.analyse_run(run_dir, tmp_path / "untrained", untrained=3)
    assert unt["run_id"].endswith("_init3") and unt["seed"] == 3 and "ablation" not in unt
    assert unt["pools"]["neuron"]["struct"] != res["pools"]["neuron"]["struct"]

    # single-unit maps reuse the run's means and clean score; deltas line up with the H2 random sets
    from amlinterp.analysis import unit_maps
    maps = [unit_maps.unit_map(run_dir, layer, tmp_path / "maps", real_dir=tmp_path / "out") for layer in (1, 2)]
    assert all(len(m["delta_f1"]) == 8 and np.array(m["val_auroc"]).shape == (8, 7) for m in maps)
    assert np.array(maps[0]["val_auroc_pattern"]).shape == (8, 8)
    row = unit_maps.summarize(maps, real_dir=tmp_path / "out")[0]
    assert row["layers"] == 2 and "rho_randomset_vs_worst_single" in row


def test_eth_end_to_end(tmp_path, small):
    from tests.test_eth import _fake_pickle
    from amlinterp.data.eth import preprocess
    _fake_pickle(tmp_path / "g.pkl", n=3000, m=4000)  # sparse, so the early snapshots are not empty
    preprocess(tmp_path / "g.pkl", tmp_path / "eth")
    build("eth", tmp_path / "eth")
    for rung in ("R0", "R3"):
        res = real.analyse_run(_fake_run(tmp_path, tmp_path / "eth", "eth", rung), tmp_path / "out")
        _check(res, 7)
        assert res["patterns"] == []
