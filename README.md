# What Do Provably Powerful GNNs Learn?

**Interpreting money-laundering detectors on an expressiveness ladder.**
CS224W (Stanford, Autumn 2026) final project, solo, by Kristjan Egilsson. The original proposal is
[`proposal.pdf`](proposal.pdf).

Egressy et al. (AAAI 2024) proved that three small changes let a message-passing GNN detect any
directed pattern (cycles, scatter-gather, bicliques, …) in a directed multigraph, and that these changes
make GNNs much better at flagging money laundering. This project opens up those models. Adding the
changes one at a time gives a ladder of four models, and for each rung we ask whether single neurons
detect the patterns the theory says that rung unlocks (H1), whether the model relies on them (H2), and
whether sparse autoencoders find detectors that single neurons miss (H3). The experiments cover the
synthetic benchmark of Egressy et al. and two real transaction networks (AMLworld and Ethereum).

## Start here

| If you want… | Open |
|---|---|
| the story with figures | the Medium post (link in the course submission) |
| to run the analysis yourself | the Colab: [`notebooks/amlinterp_colab.ipynb`](notebooks/amlinterp_colab.ipynb) ([open in Colab](https://colab.research.google.com/github/KristjanDagur/CS224W_Final_project/blob/main/notebooks/amlinterp_colab.ipynb)). Choose a T4 GPU, then Runtime → Run all; about 20–30 minutes, nothing to edit. It downloads the trained checkpoints and result tables from the GitHub release `v1.0` (`results.tar.gz`). |
| every run, change and number, in order | [`docs/experiment_log.md`](docs/experiment_log.md), append-only, including failed runs and the pre-registrations |
| the code | `src/amlinterp/` (layout below); every module starts with a docstring explaining what it does |

## Findings in one screen

**Reproduction.** The ladder reproduces Egressy et al.:

| Rung | Synthetic, mean F1 over 11 labels (10 seeds) | AMLworld HI-Small, laundering F1 (5 seeds) [paper] | Ethereum, phishing F1 (5 seeds) [paper] |
|---|---|---|---|
| R0 GIN | 55.1 | 34.2 ± 6.6 [28.7 ± 1.1] | 6.2 ± 2.9 [26.9 ± 7.5] |
| R1 + reverse message passing | 78.8 | 52.2 ± 3.9 [46.8 ± 5.0] | 43.5 ± 11.6 [36.9 ± 8.1] |
| R2 + port numbers | 78.9 | 60.2 ± 2.8 [56.9 ± 2.6] | 52.5 ± 9.3 [42.5 ± 7.2] |
| R3 + ego IDs (Multi-GIN) | 97.5 | 57.7 ± 7.6 [57.2 ± 5.0] | 53.1 ± 4.1 [42.9 ± 2.5] |

Minority-class F1 (%) at threshold 0.5 on the test split, mean ± sd over seeds. Only R3 detects cycles,
scatter-gather and bicliques on the synthetic graphs (per-label table in the Colab). Plain GIN collapses on
the Ethereum test split: it flags thousands of benign accounts (see Limitations).

**H1, neuron dissection: supported, with a refinement.** For each concept, the best single neuron
(chosen on validation, scored on test by AUROC) detects it from exactly the rung where it becomes
provably detectable. An untrained control splits this into two kinds:
- *Degree and fan detectors come with the architecture.* Randomly initialized models already have
  them, at the same rungs (synthetic out-degree: AUROC 0.52 at R0 → 1.00 at R1, trained or not).
- *Cycle, scatter-gather and biclique detectors are learned, and only at R3.* Synthetic R3: 0.73–0.86
  untrained → 0.92–1.00 trained. Below R3, training moves them by at most 0.06.
- Real data shows the same split. Reverse message passing unlocks out-degree and fan-out detectors on
  both datasets (pre-registered tests, q < 0.01), ego IDs unlock the 2-cycle detector on AMLworld, and
  training adds cycle, label and laundering-pattern detectors on top of what initialization gives.

**H2, causal mean ablation: supported on synthetic, partly on real data.** Synthetic: ablating a
pattern's top-5 units removes that pattern specifically, far beyond random units (90/220 pre-registered
tests significant, the large effects in R3). Real data: 7/88 significant, all degree-related (5/88 with
the pre-registered 3 Ethereum seeds).
Single-unit maps show that a handful of units, almost always degree detectors, carry each real-data model:
the most damaging single unit removes 23–71% of the clean F1.

**H3, sparse autoencoders: not supported.** The best TopK-SAE latent never beats the best neuron
(0/54 synthetic and 0/88 real-data pre-registered tests). The latents cut graded quantities such as degree
into bands, so no single latent covers a concept, although a probe on all latents recovers it.

All figures are in the results bundle under `results/analysis/final_figures/`; the code that draws them is
`src/amlinterp/analysis/final_figures.py`.

## Background: the ladder

All four models are IBM's GINe (GIN with edge features) with the same hyperparameters, data splits,
epochs, model selection and seeds; each rung adds exactly one change:

| Rung | Adds | What it lets a node see | Newly detectable (theory) |
|---|---|---|---|
| R0 GIN | | messages from the accounts that pay it | in-degree, fan-in |
| R1 + reverse message passing | a second set of convolutions on reversed edges | also the accounts it pays | out-degree, fan-out |
| R2 + port numbers | each edge carries the rank of the counterparty by first contact (in- and out-port) | repeated transactions with one counterparty | exact fan counts |
| R3 + ego IDs | one input bit marking the node (or the endpoints of the transaction) being scored | when a message returns to it | cycles, scatter-gather, bicliques |

Depth limits what R3 can close: with L layers, a node-level k-cycle needs k ≤ L, and an edge-level cycle
through the scored transaction needs k ≤ L + 1. Synthetic models use 6 layers (Egressy et al.), AMLworld and
Ethereum models 2 layers (the IBM benchmark setting).

## Data

- **Synthetic** (Egressy et al. App. D): random circulant directed multigraphs, 8,192 nodes and 24,576 edges
  per split, an independent graph for train, val and test. Patterns are **not planted**: every node is
  labeled by enumerating the patterns that occur by chance, 11 binary labels (in/out-degree > 3,
  fan-in/out > 3, on a directed k-cycle for k = 2..6, scatter-gather sink, biclique sink). One multi-label
  node classification task. Code: `src/amlinterp/data/synthetic.py` (labelers tested against brute force).
- **AMLworld HI-Small** (Altman et al., NeurIPS 2023): 515K accounts, 5M transactions, 0.1% laundering;
  edge classification with IBM's chronological split. The dataset's pattern file names the laundering
  scheme (fan-in, cycle, …) of 62% of the laundering transactions, used here only for analysis.
  Kaggle: `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`. Code: `data/aml.py`, `data/patterns.py`.
- **Ethereum phishing** (Chen et al. 2019; Kaggle XBlock `MulDiGraph.pkl`): 2.97M accounts, 13.6M
  transactions, 1,165 phishing accounts; node classification with Egressy et al.'s split by first
  transaction (65/15/20). Code: `data/eth.py` (loads the pickle with a restricted unpickler).

## Analysis protocol

- **Units and items.** A unit is one of the 64 hidden dimensions of a GNN layer. Activations are recorded
  for every scored node (synthetic, Ethereum) or transaction (AMLworld, where an item's state is
  `[h(u) ‖ h(v)]`).
- **Concepts.** Synthetic: the 11 labels. Real data: structural facts enumerated on each split's graph for
  every item, whatever its label (`analysis/concepts.py`): degree and fan > 3, 2-cycles, 3-cycles; plus the
  task label; plus, on AMLworld, the pattern types compared only among laundering transactions (every
  pattern member is laundering, so this removes the label confound).
- **Selection on validation, scoring on test.** The best unit per concept is chosen by signed AUROC on
  validation and scored on test. Decision thresholds are tuned on validation. Test is never used to choose
  anything.
- **Baselines.** The best single degree statistic; logistic probes on all neurons and on degree statistics
  (ceilings); random-unit ablations; randomly initialized models (untrained control).
- **Statistics.** The synthetic H2 and H3 tests and all real-data H1–H3 tests were pre-registered in
  `docs/experiment_log.md` before the corresponding analysis ran: one-sided t-tests over seeds with Benjamini-Hochberg FDR at q = 0.05. Analyses decided
  afterwards (untrained controls, single-unit maps, Ethereum seeds 4–5) are labeled exploratory there.

## Limitations and deviations

- **The reference implementation is followed exactly**, so the AML numbers are comparable with Table 2,
  including two details a fresh implementation might do differently: edge features are z-normalized per
  split graph (so test statistics include test edges), and seed transactions that the neighbor sampler
  leaves out of their own subgraph are skipped in loss and evaluation.
- **Ethereum is not an exact replication.** The Kaggle file lacks the four transaction fields Egressy et al.
  add (nonce, block number, gas, gas price), and they do not report hyperparameters, so every rung uses the
  AML settings with 100 sampled neighbors per hop (they sample 1,000). Plain GIN scores about 50 F1 on
  validation but 6 on test; re-normalizing with training statistics made it worse, so the per-split
  normalization is not the cause (experiment log, 2026-12-04).
- **Ethereum seeds 4–5** were added after the pre-registered 3-seed tests, and were trained on CPU nodes
  because every FarmShare GPU node was failing jobs on 2026-12-05; only the device differs.
- **Batch ego IDs.** As in IBM's code, every seed item of a batch is marked, not only the one being
  scored; real-data activations therefore depend on the batch, which is recorded with every result.
- **Few seeds on real data** (5 per rung), so small real-data effects are not resolved.

## Repository layout

```
README.md, proposal.pdf
AGENTS.md                 working notes for coding agents (technical facts, cluster gotchas)
requirements.txt          pinned environment (scripts/setup_env.sh builds .venv/)
configs/                  one YAML per dataset: synthetic.yaml, aml_hi_small.yaml, eth.yaml
src/amlinterp/
  data/                   synthetic.py (generator + exact labelers), aml.py, patterns.py, eth.py,
                          ports.py (vectorized port numbering), transforms.py (rung -> input graph, ego IDs)
  models/gin.py           the GIN ladder (adapted from IBM Multi-GNN, Apache-2.0)
  tasks/                  synthetic.py, aml.py, eth.py: loaders, batch step, loss, metrics per dataset
  train.py                one config + rung + seed = one resumable run in runs/<run_id>/
  metrics.py              minority-class F1, PR-AUC, threshold tuning on validation
  analysis/
    hooks.py              activation extraction, with the batch / ego protocol recorded
    dissection.py         unit x concept IoU, AP, AUROC, permutation null, bootstrap CIs (H1, synthetic)
    ablation.py, ablation_stats.py   mean ablation and its pre-registered tests (H2, synthetic)
    sae.py, sae_splitting.py         TopK SAEs (H3, synthetic) and the feature-splitting check
    depth.py              which layer a k-cycle detector first appears in
    pattern_recall.py     AMLworld recall per laundering pattern
    concepts.py, real.py  H1-H3 on AMLworld and Ethereum (+ untrained control)
    unit_maps.py          single-unit ablation maps on the real data
    untrained_synth.py    untrained control on the synthetic benchmark
    plots.py, final_figures.py, blog_figures.py, aml_table.py, baselines.py   figures and tables
scripts/                  setup, cluster settings, Slurm job scripts (scripts/slurm/), task lists (scripts/tasks/)
tests/                    pytest: labelers and concepts vs brute force, ports vs IBM's loop, end-to-end analyses
notebooks/                the final Colab
docs/                     experiment_log.md; blog/ (the Medium post: source, HTML, figures);
                          milestone_report.md (Nov 11); handoff.md (historical note)
data/, runs/, logs/       not committed (datasets, checkpoints, activations)
```

## Reproducing the experiments

Everything ran on Stanford FarmShare with Slurm. `scripts/submit.sh gpu|cpu [sbatch options] <script>` adds
the cluster's partition and GPU flags (`scripts/cluster.sh`; Sherlock is supported as a fallback). On a
single machine, run the `python -m …` commands inside the job scripts directly.

```bash
bash scripts/setup_env.sh && source scripts/activate.sh   # Python 3.12 venv, torch 2.13 + PyG 2.8.1
python -m pytest -q                                       # unit and end-to-end tests
```

| Step | Command (from the repo root) | Writes |
|---|---|---|
| Build datasets | `RAW=data/raw scripts/submit.sh cpu scripts/slurm/prepare_data.sbatch` (synthetic + AMLworld); `bash scripts/submit_eth.sh` (Ethereum, then its 12 training runs) | `data/processed/` |
| Train | `TASKS=scripts/tasks/<list>.txt scripts/submit.sh gpu --array=0-N scripts/slurm/run_tasks.sbatch`, with `synth_final.txt` + `synth_seeds4_10.txt`, `aml_final.txt` + `aml_seeds4_5.txt`, `eth_final.txt` + `eth_seeds4_5.txt` | `runs/<run_id>/` |
| H1 synthetic | `scripts/slurm/dissect_synth.sbatch`, then `analyze_synth.sbatch`; depth: `analyze_depth.sbatch` | `runs/analysis/dissection_synth_*`, `figures_10seeds/` |
| H2 synthetic | `scripts/slurm/ablate_synth.sbatch` (array), then `final_synth_analysis.sbatch` | `runs/analysis/ablation_synth_stats_10seeds.md` |
| H3 synthetic | `scripts/slurm/sae_synth.sbatch`, `sae_splitting.sbatch` (arrays) | `runs/analysis/sae_synth_table_*` |
| AML pattern recall | `bash scripts/submit_pattern_recall.sh` | `runs/analysis/pattern_recall_table_*` |
| Real data H1-H3 | `python -m amlinterp.analysis.concepts --dataset {aml,eth} --data-dir …`, then `scripts/slurm/real_analysis.sbatch` (array over `scripts/tasks/real_runs.txt`), then `python -m amlinterp.analysis.real --summarize runs/analysis/real/*.json --out runs/analysis/real_tables_eth5` | `runs/analysis/real_tables_eth5/` |
| Untrained controls | `scripts/slurm/real_untrained.sbatch`, `scripts/slurm/untrained_synth.sbatch` | `runs/analysis/real_tables_untrained/`, `untrained_synth_table/` |
| Single-unit maps | `scripts/slurm/unit_maps.sbatch` | `runs/analysis/unit_maps_table/` |
| Figures and bundle | `python -m amlinterp.analysis.final_figures`; `bash scripts/make_release.sh` | `runs/analysis/final_figures/`, `release/results.tar.gz` |
| Blog post | `python -m amlinterp.analysis.blog_figures`; `bash scripts/build_blog.sh` | `docs/blog/` |

Each job script's header lists its array size and inputs. Training and the long analyses are resumable, so
a job killed at its time limit continues when resubmitted.

## References

- Egressy et al., *Provably Powerful Graph Neural Networks for Directed Multigraphs*, AAAI 2024. [arXiv:2306.11586](https://arxiv.org/abs/2306.11586)
- Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*, NeurIPS 2023 D&B. [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)
- IBM Multi-GNN code: <https://github.com/IBM/Multi-GNN> (Apache-2.0)
- Chen et al., *Phishing Scams Detection in Ethereum Transaction Network*, ACM TOIT 2020 (the XBlock dataset)
- Bau et al., *Network Dissection*, CVPR 2017; Xuanyuan et al., *Global Concept-Based Interpretability for GNNs via Neuron Analysis*, AAAI 2023
- Gao et al., *Scaling and Evaluating Sparse Autoencoders*, 2024 (TopK SAE)
- Full bibliography: `proposal.pdf`

## License and attribution

The model, AML loader and port-numbering code are adapted from IBM Multi-GNN (Apache-2.0); those files name
their source in a header comment. AMLworld is released under CDLA-Sharing-1.0.
