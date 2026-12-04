"""Structural concept masks on the real graphs: Ethereum accounts (nodes) and AMLworld transactions (edges).

The synthetic dissection uses the 11 pattern labels as concepts, because the synthetic models are
trained on them. The real-data models are trained only on phishing / laundering, so the concepts
here are **structural facts about each scored item, enumerated on the graph the model sees** (the
split's snapshot or time prefix, AGENTS.md fact 5), for every item whatever its label (fact 6):

* **ETH (node v)**: ``deg_in``/``deg_out`` > 3 (parallel edges counted), ``fan_in``/``fan_out`` > 3
  (distinct counterparties), ``C2`` (v has a counterparty it both sends to and receives from) and
  ``C3`` (v lies on a directed 3-cycle). Thresholds follow Egressy App. D.2.
* **AML (edge u -> v)**: ``src_deg_out``, ``src_fan_out``, ``dst_deg_in``, ``dst_fan_in`` (same
  thresholds, at the endpoint the readout sees), ``C2`` (the reverse edge v -> u exists) and ``C3``
  (some w has v -> w -> u, so u -> v closes a directed 3-cycle).

Each item also gets its **degree statistics** (log1p of in/out degree and fan-in/out; both
endpoints for an edge), the "degree alone" baseline of the analysis.

Cycles are found by enumeration on the distinct-pair graph without self-loops. For a query pair
x -> y the check "is there w with y -> w and w -> x" walks the smaller of out(y) and in(x) and looks
each candidate pair up in the sorted pair keys, so hubs cost no more than their smaller side.

Usage (CPU job; writes ``<data_dir>/concepts.pt``)::

    python -m amlinterp.analysis.concepts --dataset eth --data-dir data/processed/eth
    python -m amlinterp.analysis.concepts --dataset aml --data-dir data/processed/aml_hi_small
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from amlinterp.analysis.baselines import degree_features

SPLITS = ("train", "val", "test")
THRESHOLD = 3
"""A degree or fan concept holds when the count is > 3 (Egressy App. D.2)."""
NODE_CONCEPTS = ["deg_in", "deg_out", "fan_in", "fan_out", "C2", "C3"]
EDGE_CONCEPTS = ["src_deg_out", "src_fan_out", "dst_deg_in", "dst_fan_in", "C2", "C3"]
DEGREE_STATS = ["in_degree", "out_degree", "fan_in", "fan_out"]


class PairGraph:
    """Distinct directed pairs of a multigraph (self-loops dropped) with pair lookup and 3-cycle queries."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, n: int) -> None:
        keys = np.unique(src.astype(np.int64) * n + dst.astype(np.int64))
        a, b = keys // n, keys % n
        keep = a != b
        self.n, self.keys, self.a, self.b = n, keys[keep], a[keep], b[keep]
        self.out_ptr, self.out_idx = self._csr(self.a, self.b)
        self.in_ptr, self.in_idx = self._csr(self.b, self.a)

    def _csr(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(rows, kind="stable")
        ptr = np.zeros(self.n + 1, dtype=np.int64)
        ptr[1:] = np.cumsum(np.bincount(rows, minlength=self.n))
        return ptr, cols[order]

    def has(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Whether each pair a -> b is an edge."""
        if len(self.keys) == 0:
            return np.zeros(len(a), dtype=bool)
        q = a.astype(np.int64) * self.n + b
        pos = np.minimum(np.searchsorted(self.keys, q), len(self.keys) - 1)
        return self.keys[pos] == q

    @staticmethod
    def _expand(ptr: np.ndarray, idx: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """All (query position, neighbor) pairs for the CSR rows ``rows``."""
        counts = ptr[rows + 1] - ptr[rows]
        owner = np.repeat(np.arange(len(rows)), counts)
        start = np.repeat(ptr[rows] - (np.cumsum(counts) - counts), counts)
        return owner, idx[start + np.arange(int(counts.sum()))]

    def closes_3cycle(self, x: np.ndarray, y: np.ndarray, budget: int = 20_000_000) -> np.ndarray:
        """For each query x -> y: is there a w with y -> w and w -> x? (False for x == y.)

        Walks the smaller of out(y) and in(x), in chunks of at most ``budget`` candidate lookups.
        """
        od = self.out_ptr[y + 1] - self.out_ptr[y]
        idg = self.in_ptr[x + 1] - self.in_ptr[x]
        use_out = od <= idg
        cum = np.cumsum(np.minimum(od, idg))
        out = np.zeros(len(x), dtype=bool)
        start = 0
        while start < len(x):
            base = cum[start - 1] if start else 0
            end = max(int(np.searchsorted(cum, base + budget, side="right")), start + 1)
            q = np.arange(start, end)
            qo = q[use_out[q]]
            if len(qo):
                owner, w = self._expand(self.out_ptr, self.out_idx, y[qo])
                out[qo[np.unique(owner[self.has(w, x[qo][owner])])]] = True
            qi = q[~use_out[q]]
            if len(qi):
                owner, w = self._expand(self.in_ptr, self.in_idx, x[qi])
                out[qi[np.unique(owner[self.has(y[qi][owner], w)])]] = True
            start = end
        return out & (x != y)

    def lookup_cost(self, x: np.ndarray, y: np.ndarray) -> int:
        """Number of candidate lookups ``closes_3cycle`` would do for these queries."""
        od = self.out_ptr[y + 1] - self.out_ptr[y]
        idg = self.in_ptr[x + 1] - self.in_ptr[x]
        return int(np.minimum(od, idg).sum())


def node_concepts(src: np.ndarray, dst: np.ndarray, n: int, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """``NODE_CONCEPTS`` masks and log1p degree statistics of ``nodes`` on the graph ``src -> dst``.

    Returns:
        ``(concepts (len(nodes), 6) bool, degree (len(nodes), 4) float32, info)``.
    """
    f = degree_features(np.stack([src, dst]), n)
    pg = PairGraph(src, dst, n)
    in_set = np.zeros(n, dtype=bool)
    in_set[nodes] = True
    m = in_set[pg.a]                                   # distinct out-pairs of the queried nodes
    a, b = pg.a[m], pg.b[m]
    c2, c3 = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    c2[a[pg.has(b, a)]] = True
    cost = pg.lookup_cost(a, b)
    c3[a[pg.closes_3cycle(a, b)]] = True
    cols = [f["in_degree"] > THRESHOLD, f["out_degree"] > THRESHOLD, f["fan_in"] > THRESHOLD,
            f["fan_out"] > THRESHOLD, c2, c3]
    concepts = np.stack([c[nodes] for c in cols], 1)
    degree = np.stack([np.log1p(f[s][nodes].astype(np.float64)) for s in DEGREE_STATS], 1).astype(np.float32)
    return concepts, degree, {"pairs": int(len(pg.keys)), "c3_lookups": cost}


def edge_concepts(src: np.ndarray, dst: np.ndarray, n: int, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """``EDGE_CONCEPTS`` masks and log1p endpoint degree statistics of the edges ``edges`` (indices into src/dst).

    Returns:
        ``(concepts (len(edges), 6) bool, degree (len(edges), 8) float32, info)``; degree columns are
        ``src_*`` then ``dst_*`` of ``DEGREE_STATS``.
    """
    f = degree_features(np.stack([src, dst]), n)
    pg = PairGraph(src, dst, n)
    u, v = src[edges].astype(np.int64), dst[edges].astype(np.int64)
    keys, inv = np.unique(u * n + v, return_inverse=True)  # distinct query pairs
    qu, qv = keys // n, keys % n
    c2 = (pg.has(qv, qu) & (qu != qv))[inv]
    cost = pg.lookup_cost(qu, qv)
    c3 = pg.closes_3cycle(qu, qv)[inv]
    concepts = np.stack([f["out_degree"][u] > THRESHOLD, f["fan_out"][u] > THRESHOLD,
                         f["in_degree"][v] > THRESHOLD, f["fan_in"][v] > THRESHOLD, c2, c3], 1)
    degree = np.stack([np.log1p(f[s][e].astype(np.float64)) for e in (u, v) for s in DEGREE_STATS], 1).astype(np.float32)
    return concepts, degree, {"pairs": int(len(pg.keys)), "query_pairs": int(len(keys)), "c3_lookups": cost}


def build(dataset: str, data_dir: Path) -> dict:
    """Concepts of every scored item of every split; writes ``data_dir/concepts.pt`` and returns its summary."""
    g = torch.load(data_dir / "graph.pt", weights_only=False)
    ei, n = g["edge_index"].numpy(), int(g["num_nodes"])
    out = {"dataset": dataset, "kind": "node" if dataset == "eth" else "edge", "threshold": THRESHOLD}
    if dataset == "eth":
        out["names"], out["degree_names"] = NODE_CONCEPTS, DEGREE_STATS
    else:
        out["names"] = EDGE_CONCEPTS
        out["degree_names"] = [f"{side}_{s}" for side in ("src", "dst") for s in DEGREE_STATS]
    summary = {"dataset": dataset, "names": out["names"], "splits": {}}
    offset = 0
    for split in SPLITS:
        t0 = time.time()
        if dataset == "eth":
            end = int(g["n_edges"][split])
            ids = g["split"][split].numpy()
            c, d, info = node_concepts(ei[0, :end], ei[1, :end], n, ids)
        else:  # AML split edges are the contiguous block [offset, offset + m) of the time-ordered edges
            m = len(g["split"][split])
            ids = np.arange(offset, offset + m)
            if not np.array_equal(np.sort(g["split"][split].numpy()), ids):
                raise ValueError(f"AML split {split} is not the contiguous edge block the task scores")
            end = offset + m
            c, d, info = edge_concepts(ei[0, :end], ei[1, :end], n, ids)
            offset = end
        out[split] = {"ids": torch.from_numpy(ids.astype(np.int64)), "concepts": torch.from_numpy(c),
                      "degree": torch.from_numpy(d)}
        summary["splits"][split] = {"items": int(len(ids)), "graph_edges": int(end), **info,
                                    "rates": {nm: round(float(r), 5) for nm, r in zip(out["names"], c.mean(0))},
                                    "seconds": round(time.time() - t0, 1)}
        print(split, json.dumps(summary["splits"][split]), flush=True)
    out["summary"] = summary
    torch.save(out, data_dir / "concepts.pt")
    (data_dir / "concepts.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", choices=["eth", "aml"], required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    a = p.parse_args()
    build(a.dataset, a.data_dir)


if __name__ == "__main__":
    main()
