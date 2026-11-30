"""Preprocess the Ethereum phishing transaction network (Egressy et al., Table 2, "ETH") into cached tensors.

The data is the XBlock / Kaggle "Ethereum Phishing Transaction Network" (Chen et al. 2019): a networkx
``MultiDiGraph`` pickle (``MulDiGraph.pkl``) crawled breadth-first from 1,165 reported phishing accounts,
about 2.9M accounts and 13M transactions (Egressy Table 4). Nodes carry the label ``isp`` (1 = phishing),
edges carry ``amount`` and ``timestamp``. The attribute names are checked on load, not assumed.

Protocol (Egressy App. E.2, with the deviations listed below):

* **Task.** Node classification: is an account phishing?
* **Split.** Accounts are ordered by their first transaction (as sender or receiver) and split
  65/15/20 into train/val/test ("because the illicit accounts are skewed towards the end").
* **Snapshots.** As for AML, each split has its own message-passing graph, a time prefix of the
  edges: train sees every edge up to the first transaction of the last train account, val up to
  that of the last val account, test sees all edges. Every scored account therefore has at least
  one edge in its split's graph. Edges are stable-sorted by time, so the snapshots are prefixes.
* **Edge features** (built in ``tasks.eth``): ``[timestamp, amount]`` (+ ``[in_port, out_port]``).
  Ports are computed once on the full time-sorted graph; snapshots are prefixes, so they are the
  same in every snapshot, which ``preprocess`` checks on the train prefix.

Deviations from Egressy, recorded in ``docs/experiment_log.md``: the paper adds nonce, block number,
gas and gas price from Ethereum ETL, which are not in the Kaggle file, so they are not used here; and
the paper does not report its ETH hyperparameters (see ``configs/eth.yaml``).

**Loading the pickle safely.** Unpickling can run arbitrary code. ``load_graph`` uses an unpickler
that only resolves networkx graph classes, builtin containers/scalars and numpy scalars, and raises on
anything else.

Outputs in ``out_dir``: ``graph.pt`` (edges, times, amounts, ports, node labels, split node indices and
snapshot sizes) and ``stats.json``.

Usage::

    python -m amlinterp.data.eth --raw /scratch/users/$USER/eth/MulDiGraph.pkl --out data/processed/eth
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from amlinterp.data.ports import compute_ports

SPLIT_FRACTIONS = (0.65, 0.15, 0.20)
SPLITS = ("train", "val", "test")
LABEL_KEYS = ("isp", "label", "is_phishing")
AMOUNT_KEYS = ("amount", "value")
TIME_KEYS = ("timestamp", "time")

_ALLOWED = {
    "builtins": {"dict", "list", "set", "frozenset", "tuple", "int", "float", "str", "bytes", "bool", "complex"},
    "collections": {"OrderedDict", "defaultdict"},
    "numpy": {"dtype", "ndarray"},
    "numpy.core.multiarray": {"scalar", "_reconstruct"},
    "numpy._core.multiarray": {"scalar", "_reconstruct"},
}


class _SafeUnpickler(pickle.Unpickler):
    """Unpickler restricted to networkx graph classes, builtin containers/scalars and numpy scalars."""

    def find_class(self, module: str, name: str):
        if module.startswith("networkx.classes.") and name in {"Graph", "DiGraph", "MultiGraph", "MultiDiGraph"}:
            return super().find_class(module, name)
        if name in _ALLOWED.get(module, ()):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from the pickle")


def load_graph(path: Path):
    """Load a networkx graph pickle with ``_SafeUnpickler``."""
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


def _pick_key(attrs: dict, keys: tuple[str, ...], what: str) -> str:
    for k in keys:
        if k in attrs:
            return k
    raise KeyError(f"no {what} attribute among {keys}; found {sorted(attrs)}")


def graph_to_arrays(g) -> dict:
    """Edges (time-sorted, stable), amounts, node labels and node names of a networkx MultiDiGraph."""
    nodes = list(g.nodes)
    index = {u: i for i, u in enumerate(nodes)}
    first_node = g.nodes[nodes[0]]
    label_key = _pick_key(first_node, LABEL_KEYS, "node label")
    y = np.fromiter((int(g.nodes[u].get(label_key, 0)) for u in nodes), dtype=np.int64, count=len(nodes))
    m = g.number_of_edges()
    src, dst = np.empty(m, np.int64), np.empty(m, np.int64)
    amount, t = np.empty(m, np.float64), np.empty(m, np.float64)
    keys = None
    for e, (u, v, attrs) in enumerate(g.edges(data=True)):
        if keys is None:
            keys = (_pick_key(attrs, AMOUNT_KEYS, "edge amount"), _pick_key(attrs, TIME_KEYS, "edge time"))
        src[e], dst[e] = index[u], index[v]
        amount[e], t[e] = float(attrs[keys[0]]), float(attrs[keys[1]])
    order = np.argsort(t, kind="stable")
    return {"src": src[order], "dst": dst[order], "amount": amount[order], "time": t[order], "y": y,
            "nodes": nodes, "keys": {"label": label_key, "amount": keys[0], "time": keys[1]}}


def node_split(src: np.ndarray, dst: np.ndarray, t: np.ndarray, n: int,
               fractions=SPLIT_FRACTIONS) -> tuple[dict[str, np.ndarray], dict[str, int], np.ndarray]:
    """Egressy E.2 node split by first transaction time, and each split's snapshot size.

    Args:
        src, dst, t: time-sorted edges.
        n: number of nodes.

    Returns:
        ``(split, n_edges, first_time)``: node indices per split (in first-transaction order), the number
        of leading edges in each split's graph, and every node's first transaction time (``inf`` if none).
    """
    first = np.full(n, np.inf)
    np.minimum.at(first, src, t)
    np.minimum.at(first, dst, t)
    has_edge = np.isfinite(first)
    order = np.flatnonzero(has_edge)[np.argsort(first[has_edge], kind="stable")]
    k = len(order)
    cut = np.round(np.cumsum(fractions)[:-1] * k).astype(int)
    parts = np.split(order, cut)
    split = dict(zip(SPLITS, parts))
    n_edges = {}
    for name in ("train", "val"):
        last = first[split[name][-1]]
        n_edges[name] = int(np.searchsorted(t, last, side="right"))
    n_edges["test"] = len(t)
    return split, n_edges, first


def preprocess(raw: Path, out_dir: Path) -> dict:
    """Run the full preprocessing and write ``graph.pt`` and ``stats.json``. Returns the stats."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    g = load_graph(raw)
    a = graph_to_arrays(g)
    n = len(a["nodes"])
    del g
    print(f"loaded {n} nodes, {len(a['src'])} edges ({time.time() - t0:.0f}s)", flush=True)
    t_edge = a["time"] - a["time"].min()
    split, n_edges, first = node_split(a["src"], a["dst"], t_edge, n)
    edge_index = torch.from_numpy(np.stack([a["src"], a["dst"]]))
    t_tensor = torch.from_numpy(t_edge)
    ports = compute_ports(edge_index, t_tensor, n).to(torch.int32)
    e = n_edges["train"]
    if not torch.equal(compute_ports(edge_index[:, :e], t_tensor[:e], n).to(torch.int32), ports[:e]):
        raise AssertionError("ports of the train snapshot differ from the full graph's")
    print(f"ports computed and prefix-checked ({time.time() - t0:.0f}s)", flush=True)
    y = torch.from_numpy(a["y"])
    graph = {"edge_index": edge_index, "edge_time": t_tensor, "amount": torch.from_numpy(a["amount"]),
             "ports": ports, "y": y, "num_nodes": n, "split": {k: torch.from_numpy(v) for k, v in split.items()},
             "n_edges": n_edges, "attribute_keys": a["keys"]}
    torch.save(graph, out_dir / "graph.pt")
    stats = summarize(a, t_edge, split, n_edges, ports, n)
    stats["seconds"] = round(time.time() - t0, 1)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def summarize(a: dict, t_edge: np.ndarray, split: dict, n_edges: dict, ports: torch.Tensor, n: int) -> dict:
    """Sizes, phishing counts and ratios per split, snapshot sizes, self-loops, parallel edges and port range."""
    src, dst, y = a["src"], a["dst"], a["y"]
    pair = src * n + dst
    return {
        "num_nodes": n, "num_edges": int(len(src)), "num_phishing": int(y.sum()),
        "isolated_nodes": int(n - sum(len(v) for v in split.values())),
        "attribute_keys": a["keys"],
        "per_split": {k: {"nodes": int(len(v)), "phishing": int(y[v].sum()),
                          "phishing_ratio": round(float(y[v].mean()), 6), "snapshot_edges": n_edges[k]}
                      for k, v in split.items()},
        "time_span_days": round(float(t_edge.max()) / 86400, 1),
        "self_loop_frac": round(float((src == dst).mean()), 4),
        "parallel_edge_frac": round(1 - len(np.unique(pair)) / len(pair), 4),
        "max_in_port": int(ports[:, 0].max()), "max_out_port": int(ports[:, 1].max()),
        "amount_quantiles": [float(q) for q in np.quantile(a["amount"], [0, 0.5, 0.99, 1])],
    }


def main() -> None:
    """CLI entry point; see the module docstring."""
    p = argparse.ArgumentParser(description="Preprocess the Ethereum phishing network into cached tensors.")
    p.add_argument("--raw", type=Path, required=True, help="path to MulDiGraph.pkl")
    p.add_argument("--out", type=Path, default=Path("data/processed/eth"))
    args = p.parse_args()
    print(json.dumps(preprocess(args.raw, args.out), indent=2))


if __name__ == "__main__":
    main()
