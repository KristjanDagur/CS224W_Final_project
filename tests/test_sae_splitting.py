"""Tests for the exploratory feature-splitting check (analysis.sae_splitting)."""

import json

import numpy as np

from amlinterp.analysis.sae import sae_run
from amlinterp.analysis.sae_splitting import plot_tuning, splitting_run, summarize, tuning
from tests.test_sae import _fake_run


def test_tuning_finds_band_latents_sorted_by_preferred_degree():
    rng = np.random.default_rng(0)
    indeg = rng.integers(0, 12, size=3000)
    lat = np.zeros((3000, 6))
    lat[:, 0] = (indeg == 5) * 1.0                     # band at 5
    lat[:, 1] = (indeg <= 1) * 2.0                     # band at 0-1
    lat[:, 2] = (indeg >= 9) * 1.0                     # band at 9 and 10+
    lat[:, 3] = rng.random(3000) < 0.3                  # degree-independent
    lat[:, 4] = 0.0                                     # dead
    t = tuning(lat, lat, indeg, n=3)
    assert t["latents"] == [1, 0, 2] and t["preferred_bin"][:2] == [0, 5]
    assert t["n_distinct_preferred"] == 3 and sum(t["bin_count"]) == 3000


def test_splitting_run_end_to_end(tmp_path):
    results = []
    for s in (1, 2):
        run = _fake_run(tmp_path, s)
        h3 = sae_run(run, ks=(2,), expansion=2, steps=60)
        (tmp_path / f"{run.name}.json").write_text(json.dumps(h3))
        results.append(splitting_run(run, tmp_path / f"{run.name}.json", k=2, n_tuning=4))
    r = results[0]
    assert all(r["check_same_best_latent"].values())   # refit reproduces the H3 SAEs
    assert set(r["auroc_test"]["deg_in"]) == {"neuron", "sae_best", "probe_sae", "probe_hidden"}
    rows, md = summarize(results)
    assert len(rows) == 2 and "R3 L2" in md
    plot_tuning(r, tmp_path / "fig")
    assert (tmp_path / "fig.png").exists()
