"""ETH smoke test on a CPU node: build the R3 task, time one training step, estimate the epoch time.

Run by ``scripts/slurm/eth_prepare.sbatch`` after preprocessing, before any GPU job is queued, so a
memory or shape problem shows up on a cheap CPU node. CPU timings overestimate GPU epochs.
Extra ``key=value`` arguments override the config (e.g. ``data_dir=...`` for a test dataset).
"""

import resource
import sys
import time

import torch

from pathlib import Path

from amlinterp.train import build_model, load_config, make_task


def main() -> None:
    """Build the R3 task as training does, run one training step and report times and peak memory."""
    cfg = load_config(Path("configs/eth.yaml"), "R3", 1, ["num_workers=0", *sys.argv[1:]])
    t0 = time.time()
    task = make_task(cfg)
    print(f"R3 task built in {time.time() - t0:.0f}s; edge_in={task.edge_in}; seeds per split:",
          {k: len(v) for k, v in task.seeds.items()}, flush=True)
    model = build_model(cfg, task)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loader = task.loader("train", shuffle=True)
    t1 = time.time()
    batch = next(iter(loader))
    t2 = time.time()
    logits, y = task.forward(model, batch, "cpu")
    loss = task.loss_fn(logits, y)
    loss.backward()
    opt.step()
    t3 = time.time()
    n_batches = len(loader)
    print(f"one train batch: sample {t2 - t1:.1f}s, step {t3 - t2:.1f}s, {batch['node'].num_nodes} nodes, "
          f"loss {loss.item():.4f}; {n_batches} batches/epoch -> CPU epoch ~{n_batches * (t3 - t1) / 60:.0f} min")
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")


if __name__ == "__main__":
    main()
