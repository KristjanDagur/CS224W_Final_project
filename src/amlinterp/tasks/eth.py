"""Ethereum phishing: is an account phishing? (Egressy et al., Table 2, "ETH"; node classification.)

The protocol mirrors ``tasks.aml`` so the two real datasets differ only where the task does:

* **Snapshots.** Each split's message-passing graph is a time prefix of the edges (``data.eth``);
  the split scores only its own accounts.
* **Features.** Edge features ``[timestamp, amount]`` (+ ``[in_port, out_port]``), z-normalized on
  each split's graph separately, as IBM does for AML (AGENTS.md fact 7, bug 1). Node features are
  ``z_norm(ones)`` = zeros, as in IBM's AML loader (Egressy list "the account address" as the node
  feature, which carries no signal for a GNN).
* **Sampling.** ``NeighborLoader`` seeded with the split's accounts, ``num_neighbors`` per hop for
  every edge type (Egressy F.6 sample 1000 per hop; ``configs/eth.yaml`` says what is used).
* **Ego IDs** (``ego_mode="batch"``): every seed account in the batch is marked, the node-task
  analogue of IBM's ``AddEgoIds``. Seeds are always in their own sampled subgraph, so no seed is
  dropped (unlike the AML edge task).
* **Loss and metric.** Two-class weighted cross-entropy; F1 of the phishing class at 0.5 (argmax),
  plus PR-AUC.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader

from amlinterp.data.eth import SPLITS
from amlinterp.data.transforms import NODE, add_ego_ids, build_ladder_graph, model_inputs
from amlinterp.metrics import minority_f1, pr_auc
from amlinterp.models.gin import Rung
from amlinterp.tasks.aml import z_norm


class ETHTask:
    """Ethereum phishing node classification for one rung; same interface as ``AMLTask``.

    Args:
        cfg: run config. Uses ``data_dir``, ``batch_size``, ``eval_batch_size``, ``num_neighbors``,
            ``w_ce``, ``ego_mode`` and ``num_workers``.
        rung: the ladder rung to build inputs for.
    """

    readout = "node"
    label_names = ["phishing"]

    def __init__(self, cfg: dict, rung: Rung) -> None:
        if cfg["ego_mode"] != "batch":
            raise NotImplementedError("ETH uses batch ego IDs (all seed accounts of a batch are marked)")
        self.rung, self._cfg = rung, cfg
        g = torch.load(Path(cfg["data_dir"]) / "graph.pt", weights_only=False)
        n = g["num_nodes"]
        x = z_norm(torch.ones(n, 1))
        self.graphs: dict[str, HeteroData] = {}
        self.seeds = {s: g["split"][s] for s in SPLITS}
        for split in SPLITS:
            end = g["n_edges"][split]
            attr = torch.stack([g["edge_time"][:end], g["amount"][:end]], 1).float()
            graph = build_ladder_graph(x, g["edge_index"][:, :end], attr, g["edge_time"][:end], rung, n,
                                       ports=g["ports"][:end] if rung.ports else None, edge_transform=z_norm)
            graph[NODE].y = g["y"]
            self.graphs[split] = graph
        self.node_in = 1 + int(rung.ego)
        self.edge_in = self.graphs["train"][self.graphs["train"].edge_types[0]].edge_attr.shape[1]
        self.out_dim = 2
        self.minority = np.array([1])
        self._w_ce = torch.tensor(cfg["w_ce"], dtype=torch.float)
        self.last_batch_info: dict | None = None

    def loader(self, split: str, shuffle: bool) -> NeighborLoader:
        """Neighbor-sampled subgraphs around this split's accounts, on this split's snapshot."""
        g = self.graphs[split]
        return NeighborLoader(
            g,
            num_neighbors={et: list(self._cfg["num_neighbors"]) for et in g.edge_types},
            input_nodes=(NODE, self.seeds[split]),
            batch_size=self._cfg["batch_size"] if split == "train" else self._cfg["eval_batch_size"],
            shuffle=shuffle,
            num_workers=self._cfg.get("num_workers", 0),
        )

    def loss_fn(self, logits: Tensor, y: Tensor) -> Tensor:
        """Class-weighted cross-entropy with weights ``[w_ce1, w_ce2]`` for benign and phishing."""
        return F.cross_entropy(logits, y, weight=self._w_ce.to(logits.device))

    def forward(self, model: nn.Module, batch: HeteroData, device: torch.device, return_hidden: bool = False):
        """Score the seed accounts of a batch (the first ``batch_size`` nodes).

        Returns ``(logits, labels)``; with ``return_hidden``, ``(logits, labels, hidden, ids)`` where
        ``hidden[l]`` is the seeds' state after layer ``l`` and ``ids`` their global node indices.
        """
        n_seed = batch[NODE].batch_size
        self.last_batch_info = {"seeds": n_seed, "scored": n_seed}
        if self.rung.ego:
            batch = add_ego_ids(batch, n_seed)
        batch = batch.to(device)
        target = torch.arange(n_seed, device=device)
        out = model(**model_inputs(batch), target=target, return_hidden=return_hidden)
        y = batch[NODE].y[:n_seed]
        if not return_hidden:
            return out, y
        logits, hidden = out
        return logits, y, [h[:n_seed] for h in hidden], batch[NODE].n_id[:n_seed]

    def probs(self, logits: Tensor) -> Tensor:
        """P(phishing) as an (N, 1) column. Thresholding at 0.5 equals the argmax."""
        return torch.softmax(logits, dim=-1)[:, 1:2]

    def label_matrix(self, y: Tensor) -> Tensor:
        """Labels as an (N, 1) column."""
        return y[:, None]

    def metrics(self, y: np.ndarray, prob: np.ndarray, thresholds: np.ndarray | float = 0.5) -> dict:
        """Phishing-class F1 (%) and PR-AUC (%); ``mean_f1`` is the selection key."""
        f1 = float(minority_f1(y, prob, self.minority, thresholds)[0] * 100)
        ap = float(pr_auc(y, prob, self.minority)[0] * 100)
        return {"mean_f1": f1, "mean_pr_auc": ap, "f1": {"phishing": round(f1, 2)}, "pr_auc": {"phishing": round(ap, 2)}}
