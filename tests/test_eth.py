"""Tests for the Ethereum phishing preprocessing (data.eth) and task (tasks.eth)."""

import json
import os
import pickle

import networkx as nx
import numpy as np
import pytest
import torch

from amlinterp.data.eth import SPLITS, load_graph, node_split, preprocess
from amlinterp.models.gin import RUNGS, GINLadder
from amlinterp.tasks.eth import ETHTask


def _fake_pickle(path, n=300, m=1500, seed=0):
    rng = np.random.default_rng(seed)
    g = nx.MultiDiGraph()
    for i in range(n):
        g.add_node(f"0x{i:040x}", isp=int(rng.random() < 0.05))
    for _ in range(m):
        u, v = rng.integers(0, n, 2)
        g.add_edge(f"0x{u:040x}", f"0x{v:040x}", amount=float(rng.lognormal(0, 2)),
                   timestamp=float(1.5e9 + rng.integers(0, 3e7)))
    with open(path, "wb") as f:
        pickle.dump(g, f)
    return g


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_safe_unpickler_loads_graphs_and_refuses_code(tmp_path):
    g = _fake_pickle(tmp_path / "g.pkl")
    assert load_graph(tmp_path / "g.pkl").number_of_edges() == g.number_of_edges()
    with open(tmp_path / "evil.pkl", "wb") as f:
        pickle.dump(_Evil(), f)
    with pytest.raises(pickle.UnpicklingError):
        load_graph(tmp_path / "evil.pkl")


def test_node_split_orders_by_first_transaction_and_snapshots_cover_split():
    src = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    dst = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 0])
    t = np.arange(10.0)                                 # node i first appears at time i - 1 (node 0 at 0)
    split, n_edges, first = node_split(src, dst, t, 11)  # node 10 is isolated
    # first times: nodes 0 and 1 at 0, node i >= 2 at i - 1; 10 nodes with edges -> 6 / 2 / 2
    assert [v.tolist() for v in split.values()] == [[0, 1, 2, 3, 4, 5], [6, 7], [8, 9]]
    assert n_edges == {"train": 5, "val": 7, "test": 10}   # edges up to the last train / val node's first edge
    for name in ("train", "val"):                       # every scored node has an edge in its snapshot
        assert (first[split[name]] <= t[n_edges[name] - 1]).all()
    assert np.isinf(first[10])


def test_preprocess_and_task_end_to_end(tmp_path):
    g = _fake_pickle(tmp_path / "MulDiGraph.pkl")
    stats = preprocess(tmp_path / "MulDiGraph.pkl", tmp_path / "eth")
    assert stats["num_edges"] == g.number_of_edges() and stats["attribute_keys"]["label"] == "isp"
    k = sum(stats["per_split"][s]["nodes"] for s in SPLITS)
    assert abs(stats["per_split"]["train"]["nodes"] / k - 0.65) < 0.01
    graph = torch.load(tmp_path / "eth" / "graph.pt", weights_only=False)
    assert bool((graph["edge_time"][1:] >= graph["edge_time"][:-1]).all())
    assert json.loads((tmp_path / "eth" / "stats.json").read_text())["num_phishing"] == int(graph["y"].sum())
    cfg = {"data_dir": str(tmp_path / "eth"), "batch_size": 64, "eval_batch_size": 64, "num_neighbors": [5, 5],
           "w_ce": [1.0, 6.0], "ego_mode": "batch", "num_workers": 0}
    for rung in ("R0", "R3"):
        task = ETHTask(cfg, RUNGS[rung])
        assert task.graphs["train"]["node", "to", "node"].edge_index.shape[1] == graph["n_edges"]["train"]
        model = GINLadder(task.node_in, task.edge_in, 2, hidden=8, num_layers=2,
                          reverse_mp=RUNGS[rung].reverse_mp, readout="node")
        seen = []
        for batch in task.loader("val", shuffle=False):
            logits, y, hidden, ids = task.forward(model, batch, "cpu", return_hidden=True)
            assert logits.shape == (len(y), 2) and torch.equal(y, graph["y"][ids])
            seen.append(ids)
            task.loss_fn(logits, y).backward()
        assert torch.equal(torch.sort(torch.cat(seen)).values, torch.sort(graph["split"]["val"]).values)
