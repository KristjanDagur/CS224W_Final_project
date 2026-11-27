"""Tests for per-pattern recall on AMLworld (analysis.pattern_recall)."""

import numpy as np

from amlinterp.analysis.pattern_recall import group_masks, pattern_recall, recall_with_ci

TYPES = ["FAN-IN", "FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", "BIPARTITE", "STACK", "RANDOM"]


def _toy():
    # 10 edges. Attempts: 0 = FAN-IN (edges 0-2), 1 = CYCLE 2 hops (3-4), 2 = CYCLE 6 hops (5-6).
    # Edge 7 is laundering in no attempt; edges 8-9 are licit.
    attempt = np.array([0, 0, 0, 1, 1, 2, 2, -1, -1, -1])
    ptype = np.array([0, 0, 0, 4, 4, 4, 4, -1, -1, -1])
    y = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    prob = np.array([.9, .9, .1, .8, .8, .2, .2, .9, .9, .1])  # flagged at 0.5: 0,1,3,4,7 (+ edge 8, a false positive)
    return attempt, ptype, y, prob, {1: 2, 2: 6}


def test_group_masks_split_cycles_by_length_and_separate_none():
    attempt, ptype, y, prob, hops = _toy()
    m = group_masks(attempt, ptype, TYPES, hops, y)
    assert m["FAN-IN"].sum() == 3 and m["CYCLE"].sum() == 4
    assert np.flatnonzero(m["CYCLE<=3"]).tolist() == [3, 4] and np.flatnonzero(m["CYCLE>3"]).tolist() == [5, 6]
    assert np.flatnonzero(m["none"]).tolist() == [7] and m["all laundering"].sum() == 8


def test_pattern_recall_values():
    attempt, ptype, y, prob, hops = _toy()
    res = pattern_recall(y, prob, attempt, ptype, TYPES, hops, {"at_0.5": 0.5}, n_boot=200)["at_0.5"]
    g = res["groups"]
    assert g["FAN-IN"]["recall"] == 2 / 3 and g["FAN-IN"]["n_groups"] == 1
    assert g["CYCLE<=3"]["recall"] == 1.0 and g["CYCLE>3"]["recall"] == 0.0 and g["CYCLE"]["recall"] == 0.5
    assert g["none"]["recall"] == 1.0 and g["all laundering"]["recall"] == 5 / 8
    assert g["FAN-OUT"]["n"] == 0 and g["FAN-OUT"]["recall"] is None
    assert abs(res["precision"] - 5 / 6) < 1e-12 and abs(res["recall"] - 5 / 8) < 1e-12


def test_recall_ci_brackets_estimate_and_is_degenerate_for_perfect_detector():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 5)
    flagged = rng.random(200) < 0.6
    r = recall_with_ci(flagged, groups, n_boot=500)
    assert r["ci95"][0] <= r["recall"] <= r["ci95"][1] and r["n_groups"] == 40
    perfect = recall_with_ci(np.ones(200, bool), groups, n_boot=100)
    assert perfect["recall"] == 1.0 and perfect["ci95"] == [1.0, 1.0]


def test_end_to_end_on_tiny_aml_task(tmp_path):
    """predict_with_ids returns aligned global test-edge ids on the fake AML graph used in test_aml_task."""
    import torch

    from amlinterp.analysis.pattern_recall import predict_with_ids
    from amlinterp.data.ports import compute_ports
    from amlinterp.models.gin import RUNGS, GINLadder
    from amlinterp.tasks.aml import AMLTask

    rng = np.random.default_rng(0)
    n, e = 60, 500
    ei = torch.from_numpy(rng.integers(0, n, size=(2, e)))
    t = torch.from_numpy(np.sort(rng.integers(0, 3 * 86400, size=e)))
    g = {"edge_index": ei, "edge_time": t, "amount_received": torch.from_numpy(rng.lognormal(5, 2, e)),
         "receiving_currency": torch.from_numpy(rng.integers(0, 5, e)),
         "payment_format": torch.from_numpy(rng.integers(0, 3, e)),
         "y": torch.from_numpy((rng.random(e) < 0.1).astype(np.int64)), "ports": compute_ports(ei, t.double(), n).int(),
         "split": {"train": torch.arange(0, 300), "val": torch.arange(300, 400), "test": torch.arange(400, 500)},
         "num_nodes": n}
    torch.save(g, tmp_path / "graph.pt")
    cfg = {"data_dir": str(tmp_path), "batch_size": 64, "eval_batch_size": 64, "num_neighbors": [3, 3],
           "w_ce": [1.0, 6.0], "ego_mode": "batch", "num_workers": 0}
    task = AMLTask(cfg, RUNGS["R3"])
    model = GINLadder(task.node_in, task.edge_in, 2, hidden=8, num_layers=2, reverse_mp=True, readout="edge").eval()
    ids, y, prob = predict_with_ids(model, task, "test")
    assert ids.min() >= 400 and ids.max() < 500 and len(np.unique(ids)) == len(ids)
    assert np.array_equal(y, g["y"].numpy()[ids]) and ((prob >= 0) & (prob <= 1)).all()
