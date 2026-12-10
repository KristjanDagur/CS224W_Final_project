# What do provably powerful GNNs actually learn?

### Opening up money-laundering detectors, one adaptation at a time

*By Kristjan Egilsson as part of the Stanford CS224W course project.*

Money laundering leaves shapes in a transaction network. A criminal splits a large sum over many accounts and collects it again somewhere else. Money goes around a loop of shell companies and comes back to where it started. Banks look for exactly these shapes, and graph neural networks (GNNs) are a natural tool for finding them, because a GNN reads a network the way the money moves: from account to account.

There is a catch. A standard GNN provably cannot see some of these shapes. Egressy et al. [1] showed this and proposed three small changes to a GNN that fix it. With all three, a GNN can in principle detect any directed pattern, and in practice it gets much better at flagging laundering on IBM's AMLworld benchmark [2].

That result is about what a GNN *can* compute. In this project I asked what the trained network actually *does* compute. When one of those changes makes a pattern detectable, does the model grow a neuron that detects it? Does it use that neuron? And are the detectors hidden in combinations of neurons, where a sparse autoencoder would find them?

Everything here runs in PyTorch Geometric (PyG) [3]. The Colab notebook that goes with this post rebuilds the benchmark, trains models and runs every analysis on one model: [Colab link](https://colab.research.google.com/github/KristjanDagur/CS224W_Final_project/blob/main/notebooks/amlinterp_colab.ipynb). The code, the job scripts and a log of every run are on [GitHub](https://github.com/KristjanDagur/CS224W_Final_project).

## Transactions as a graph

Picture every bank account as a node and every transaction as an arrow from the payer to the payee. Two accounts can trade many times, so there can be many arrows between the same pair. Each arrow carries features: the amount, the currency, the time, the payment type. Graph people call this a *directed multigraph*. Flagging a laundering transaction is then *edge classification*: give each arrow a probability of being illicit.

A GNN computes a vector for every node by passing messages along the edges. In each layer, every node collects the vectors of its neighbors, adds them up, and runs the sum through a small neural network:

```
h_v ← MLP( h_v + Σ over neighbors u of (h_u + e_uv) )
```

Here `h_v` is account v's vector and `e_uv` is the embedding of the edge from u to v. After L layers, a node's vector summarizes everything within L hops of it. To score a transaction u → v, we feed `[h_u, h_v, e_uv]` to a final classifier. This update rule is GIN with edge features (GINE [4]), and it is what IBM's anti-money-laundering models use. In PyG, the whole layer is one line, `GINEConv(mlp, edge_dim=...)`.

The weakness is in that sum. A node only learns *how many* neighbors of each kind it has, never *which* ones. If v pays b, b pays a and a pays v, the money has gone around a loop, but nothing in the sum tells v that the message it receives from a started at v itself. Two accounts that sit in very different neighborhoods can end up with the same vector. This is the expressiveness limit studied by Xu et al. [5], and in a directed graph it bites harder, because messages only flow one way.

## Climbing the ladder

Egressy et al. add three things to the GNN. I added them one at a time, which gives four models that differ in exactly one change each. I'll call them rungs of a ladder:

[FIGURE fig01_ladder.png]
*Figure 1. What account v can see at each rung. Blue arrows are messages that reach v. R0 only hears from accounts that pay v. R1 also hears from accounts v pays. R2 gives each counterparty a number, so v can tell that two payments came from the same account a. R3 marks v itself, so a message that returns to v (the orange loop) can be recognized.*

- **R0, plain GIN.** Messages flow along the arrows, so an account only hears from the accounts that pay it.
- **R1, + reverse message passing.** A second set of message functions runs along the reversed arrows, so an account also hears from the accounts it pays. Now it can count its outgoing payments.
- **R2, + port numbers.** Every account numbers its counterparties in the order it first traded with them, and each edge carries its port number at both ends. Repeated payments from the same counterparty now look different from payments by different accounts.
- **R3, + ego IDs.** The account (or transaction) being scored gets an extra input feature set to 1. When that marker travels around a loop and comes back, the network can notice. This is the change that makes cycles detectable.

Here is the core of the model as it appears in the Colab, with all three changes as switches:

```python
class GINLadder(nn.Module):
    def forward(self, x, edge_index, edge_attr, rev_edge_attr, ablate=None):
        h = self.node_emb(x)              # x includes the ego-ID bit at R3
        e = self.edge_emb(edge_attr)      # edge features include port numbers at R2+
        if self.reverse_mp:
            e_rev = self.edge_emb_rev(rev_edge_attr)
        hidden = []
        for i in range(len(self.convs)):
            m = self.convs[i](h, edge_index, e)                  # messages along the arrows
            if self.reverse_mp:                                  # R1+: messages against them
                m = (m + self.convs_rev[i](h, edge_index.flip(0), e_rev)) / 2
            h = (h + torch.relu(self.norms[i](m))) / 2           # IBM's residual update
            if ablate and i + 1 in ablate:                       # used for the ablations later
                units, values = ablate[i + 1]
                h = h.clone()
                h[:, units] = values
            hidden.append(h)
        return self.decoder(torch.relu(h)), hidden
```

The ego ID needs care. IBM's code marks every transaction in a batch of 8,192 at once, which is fast but means the marker on one transaction can leak into its neighbors' scores. For the synthetic experiments I wanted the exact version, so every node gets its own subgraph with only itself marked. PyG's `k_hop_subgraph` does the work:

```python
def ego_subgraphs(d, hops=6):
    undirected = to_undirected(d.edge_index, num_nodes=d.num_nodes)
    subs = []
    for v in range(d.num_nodes):
        nodes, _, _, _ = k_hop_subgraph(v, hops, undirected, num_nodes=d.num_nodes)
        ei, _, edge_mask = subgraph(nodes, d.edge_index, relabel_nodes=True,
                                    num_nodes=d.num_nodes, return_edge_mask=True)
        subs.append((nodes, ei, edge_mask.nonzero().squeeze(1), int((nodes == v).nonzero())))
    return subs
```

A 6-layer GNN only ever looks 6 hops out in either direction, so a node's output on its 6-hop subgraph is the same as on the whole graph (I checked this in a unit test). Marking the center node of its own subgraph gives exact ego IDs.

## Three datasets

**Synthetic graphs.** To know for sure which patterns exist, I used the benchmark of Egressy et al.: random directed multigraphs with 8,192 nodes and 24,576 edges. Each edge connects a random node to a nearby node on a ring, so short loops appear by chance. Nothing is planted. Every node is labeled by enumerating the patterns it takes part in: in-degree and out-degree above 3, fan-in and fan-out above 3 (distinct counterparties), sitting on a directed cycle of length 2 to 6, being the sink of a scatter-gather, and being the sink of a biclique. That is 11 yes/no labels per node, and one model predicts all of them. Planting patterns would have been easier, but planted patterns tend to have unusual degrees, and then a degree-counting neuron would look like a pattern detector.

**AMLworld HI-Small** [2]. A simulated financial system from IBM with 515K accounts, 5M transactions and about 0.1% laundering. Real bank data with laundering labels is not public, and this is the standard benchmark. I used IBM's preprocessing exactly: a chronological split by day, the same feature normalization and the same neighbor sampling, so the numbers are comparable with the paper. A separate file names the scheme (fan-in, cycle, scatter-gather, …) behind 62% of the laundering transactions. The models never see that file; I only use it to analyze them afterwards.

**Ethereum phishing** [6]. A real Ethereum transaction network with 3M accounts, 13.6M transactions and 1,165 accounts known to be phishing scams. Here the task is node classification: is this account a scammer? I split accounts by the time of their first transaction, as Egressy et al. do.

For the two real datasets the graphs are too big for exact ego subgraphs, so training follows IBM: 2 layers, 100 sampled neighbors per hop, batch ego IDs. In PyG that is a `LinkNeighborLoader` over the split's transactions:

```python
LinkNeighborLoader(
    graph,                                        # HeteroData with 'to' and 'rev_to' edges
    num_neighbors=[100, 100],                     # 2 layers, 100 neighbors each
    edge_label_index=(FWD, graph[FWD].edge_index[:, start:end]),  # FWD = ('node', 'to', 'node')
    edge_label=graph[FWD].y[start:end],
    batch_size=8192, shuffle=True,
)
```

## The ladder works

Before looking inside, I checked that the models behave like the paper's. On the synthetic graphs, minority-class F1 (in %, averaged over 10 seeds) for a few labels, with Egressy et al. in brackets:

```text
            out-degree    fan-out       2-cycle       4-cycle       scatter-gather
R0 GIN      23  [44]      16  [36]      25  [35]      60  [51]      68  [69]
R1 +rev     100 [99]      96  [95]      49  [36]      75  [69]      69  [66]
R2 +ports   99  [98]      100 [99]      47  [39]      76  [69]      68  [68]
R3 +ego     100 [99]      100 [99]      100 [99]      100 [97]      99  [97]
```

Each rung fixes what the theory says it should, and only R3 gets cycles and scatter-gather right. On the real data, F1 of the illicit class on the test split (5 seeds each):

```text
            AMLworld laundering         Ethereum phishing
            ours          [paper]       ours          [paper]
R0 GIN      34.2 ± 6.6    [28.7]        6.2 ± 2.9     [26.9]
R1 +rev     52.2 ± 3.9    [46.8]        43.5 ± 11.6   [36.9]
R2 +ports   60.2 ± 2.8    [56.9]        52.5 ± 9.3    [42.5]
R3 +ego     57.7 ± 7.6    [57.2]        53.1 ± 4.1    [42.9]
```

AMLworld lands close to the paper. On Ethereum, R1 to R3 score higher than reported. My Ethereum file lacks four transaction fields the paper used, and the hyperparameters are carried over from AMLworld, so it is not an exact replication. Plain GIN does well on validation (around 50) but falls apart on test, where it flags thousands of benign accounts. I checked the obvious suspect, the feature normalization, and it was not the cause; I report the number as it came out.

## Looking inside: neuron dissection

To find out whether a neuron detects a pattern, I used the idea behind network dissection [7, 8]: treat each hidden unit as a detector and measure how well its activation separates nodes that have the pattern from nodes that don't. The score is AUROC, the probability that a random node *with* the pattern activates the unit more than a random node *without* it. A coin flip scores 0.5, a perfect detector 1.0, and the score does not depend on how rare the pattern is. A unit can also signal a pattern by staying low, so each unit is scored in its better direction.

With 384 units (6 layers × 64), the best one will look good on any dataset by luck alone. So the best unit is always **chosen on the validation graph and scored on the test graph**, which is an independent random graph. Ranking makes this a few lines of NumPy:

```python
def auroc(acts, y):
    """AUROC of every unit (column of acts) for every label (column of y), via ranks."""
    ranks = rankdata(acts, axis=0)
    pos = y.sum(0)
    neg = len(y) - pos
    return (ranks.T @ y - pos * (pos + 1) / 2) / (pos * neg)
```

There is one more trap. On these graphs, nodes with many neighbors are more likely to sit on a cycle. A unit that just counts neighbors will therefore score above 0.5 on "lies on a 3-cycle" without knowing anything about cycles. To catch this, I compare every unit with the best plain degree count.

[FIGURE fig02_dissection.png]
*Figure 2. The best single neuron for each label (columns) in each rung (rows), chosen on validation and scored on test, averaged over 10 seeds. A black outline marks the rung where the theory says the label becomes detectable.*

The result is about as clean as these things get. Out-degree and fan-out detectors appear at R1, the rung that adds reverse messages. Below R3, the best "cycle" units score 0.71 to 0.90, close to what a degree count gets: they are degree detectors in disguise. At R3, every cycle, scatter-gather and biclique label gets a unit at 0.99 to 1.00. The exception is the 6-cycle, at 0.92.

The 6-cycle has a good reason. Looking at which layer the best unit sits in shows a strict depth rule:

[FIGURE fig03_layers.png]
*Figure 3. The best unit in each layer of the R3 model. A detector for a k-cycle first appears in layer k + 1.*

A 2-cycle detector appears in layer 3, a 3-cycle detector in layer 4, a 5-cycle detector in layer 6. The marker has to travel around the cycle and the result has to land in the node's vector, and that costs one more layer than the cycle is long. A 6-layer model has run out of room for 6-cycles. When I trained R3 with 7 layers instead, 6-cycle F1 went from 78 to 95.

## The twist: most degree detectors come for free

At this point I was ready to write "the model learns a detector for each pattern exactly when theory allows it". Then I ran a control I should have run first: the same dissection on networks that were never trained. A randomly initialized GNN still computes something: it sums its neighbors through random weights. So it is fair to ask how much of Figure 2 is there before any training happens.

[FIGURE fig04_untrained_vs_trained.png]
*Figure 4. The best neuron for each pattern at the rung where it becomes detectable, in randomly initialized models (grey, 3 initializations) and trained models (blue). On the left the synthetic graphs, on the right the two real datasets.*

The degree and fan detectors are already there at initialization. An untrained R1 has an out-degree neuron at 1.00, just like a trained one. This makes sense once you look at the update rule again: summing over neighbors is counting, so some random direction in the sum is bound to track the count. Reverse message passing makes out-degree *available*, and training has nothing left to add.

Cycles are different. An untrained R3 scores 0.73 to 0.86 on them, which is again what degree alone gives. After training, it scores 0.92 to 1.00. Below R3, training barely changes them at all. So the picture has two parts. The architecture decides what is computable, and for simple counts that is enough to produce a detector. For loops, the ego ID makes a detector possible, and training is what finds it.

The real datasets show the same split (right half of Figure 4). On both, reverse message passing brings out-degree and fan-out detectors (AUROC from about 0.6 to nearly 1.0 on Ethereum), and they are there untrained too. Training sharpens the cycle detectors a little (by 0.04 to 0.05 AUROC at R3) and, on AMLworld, the neurons that track the label itself (by 0.07).

## Does the model use these neurons?

A neuron that correlates with a pattern is not necessarily one the model relies on. To test that, I switched neurons off. *Mean ablation* replaces a unit's value with its average over the training set, at every node, and lets the change flow through the rest of the network. The decision thresholds are fixed on validation beforehand. If the model relies on a pattern's top-5 neurons, switching them off should hurt that pattern and nothing else. As a control, I switch off 5 random neurons. The `ablate` argument in the model above does exactly this.

[FIGURE fig05_ablation.png]
*Figure 5. Synthetic R3 model, 10 seeds: drop in a label's test F1 when its 5 best neurons are switched off (blue) or 5 random neurons are (grey).*

In R3, switching off the five best 2-cycle neurons costs 2-cycle F1 about 38 points, and the same holds for 5-cycles. Five random neurons cost a point or less for most labels, and the other labels barely move either. I had fixed the statistical test before running this (one-sided t-tests over seeds, corrected for multiple comparisons), and 90 of the 220 comparisons came out significant. The big, specific effects are all in R3. Below R3 there are no cycle detectors to remove, so ablation does little.

## Do sparse autoencoders find hidden detectors?

In language models, many features are spread over several neurons, and sparse autoencoders (SAEs) pull them apart [9]. An SAE rewrites a layer's 64 numbers as a combination of 512 learned directions, of which only 8 are active for any one node. If my GNNs stored patterns that way, a single SAE direction should detect a pattern better than any single neuron.

[FIGURE fig06_sae.png]
*Figure 6. Synthetic R3 model, 10 seeds: the best neuron and the best SAE latent for each label, both chosen on validation and scored on test.*

They don't. The SAEs reconstruct the layers well, but their best latent is never better than the best neuron, and the SAE came out significantly better in 0 of 54 planned comparisons. A closer look explains why: the SAE cuts a smooth quantity like in-degree into bands ("degree 2 to 3", "degree 4 to 6", …), so no single latent covers the whole "more than 3" label. A linear probe on all latents together recovers the labels. In these small models the neurons already line up with the patterns, and there is nothing for an SAE to untangle.

## Back to real money

Synthetic graphs are trained on the very patterns I test for. The real models only ever saw "laundering or not", which makes them the more honest test. For each scored transaction I computed the same kind of structural facts on the graph the model sees: the sender's out-degree and fan-out, the receiver's in-degree and fan-in, whether the money goes straight back (2-cycle) or comes back through one middle account (3-cycle). With 2 layers, R3 can at most close a 3-cycle through a transaction, so longer loops are out of reach.

AMLworld's scheme file shows what each rung learns to catch:

[FIGURE fig07_aml_patterns.png]
*Figure 7. Share of each laundering scheme's test transactions flagged by each rung (5 seeds; the bars show the spread). The number under each scheme is its test transactions (attempts).*

Reverse messages help most with fan-out and gather-scatter schemes, port numbers with fan-in, and ego IDs add little with 2 layers. Laundering that belongs to no known scheme ("none") is almost never caught, by any rung.

The predictions I wrote down before the analysis held for reverse message passing on both datasets: out-degree and fan-out detectors appear at R1. The ego ID brought a 2-cycle detector on AMLworld (AUROC 0.81 → 0.87). It did not bring a 3-cycle detector, and port numbers did not measurably sharpen the fan-in detectors. A 3-cycle around a single Ethereum account needs 3 layers, so I predicted no change there, and there was none.

Ablation tells a blunter story on real data. Switching off a concept's top neurons hurt more than random neurons in 7 of 88 tests, all of them degree-related. So I went one level finer and switched off every neuron on its own:

[FIGURE fig08_few_neurons.png]
*Figure 8. Real-data models (R1 to R3, all seeds): the share of test F1 lost when a single neuron is switched off, for each model's ten most important neurons.*

A handful of neurons carry each model. On Ethereum, switching off one neuron removes on average 63% of the model's F1; on AMLworld, 30%. That one neuron is most often a degree detector. It also explains a strange result from the ablations: some random sets of 5 neurons wiped out F1 too, and those sets usually contained one such critical neuron.

## What I take away

- **The theory predicts what a GNN can represent, and that is a good guide to where detectors show up.** On synthetic graphs, every pattern got a near-perfect single-neuron detector at the rung where it becomes computable, and a k-cycle detector needs k + 1 layers.
- **Check against an untrained model before calling something learned.** Degree detectors exist at initialization; cycle and pattern detectors are what training adds. Interpretability work outside graphs has made the same point [10].
- **The detectors matter, but on real data the model leans on very few of them**, mostly counts of who pays whom. That says something about AMLworld and Ethereum as much as about the models.
- **Sparse autoencoders found nothing extra here.** That is a useful negative result: in small GNNs like these, single neurons are already a good place to look.

There are limits. The real-data runs have 5 seeds each, so small effects stay unresolved. IBM's batch ego IDs mark a whole batch at once, so real-data activations depend on what else is in the batch (I recorded this with every result). And the Ethereum replication is not exact.

To try it yourself, open the [Colab notebook](https://colab.research.google.com/github/KristjanDagur/CS224W_Final_project/blob/main/notebooks/amlinterp_colab.ipynb), pick a T4 GPU and run all cells (about 20 to 30 minutes). It rebuilds the synthetic graphs, trains two rungs, and repeats the dissection, the untrained control, the ablation and the SAE comparison on one model. The [GitHub repository](https://github.com/KristjanDagur/CS224W_Final_project) has the full pipeline and the experiment log.

*All figures are by the author.*

## References

[1] B. Egressy, L. von Niederhäusern, J. Blanuša, E. Altman, R. Wattenhofer, K. Atasu. Provably Powerful Graph Neural Networks for Directed Multigraphs. AAAI 2024. [arXiv:2306.11586](https://arxiv.org/abs/2306.11586)

[2] E. Altman, J. Blanuša, L. von Niederhäusern, B. Egressy, A. Anghel, K. Atasu. Realistic Synthetic Financial Transactions for Anti-Money Laundering Models. NeurIPS 2023 Datasets and Benchmarks. [arXiv:2306.16424](https://arxiv.org/abs/2306.16424). Code: [IBM Multi-GNN](https://github.com/IBM/Multi-GNN)

[3] M. Fey, J. E. Lenssen. Fast Graph Representation Learning with PyTorch Geometric. ICLR Workshop on Representation Learning on Graphs and Manifolds, 2019.

[4] W. Hu, B. Liu, J. Gomes, M. Zitnik, P. Liang, V. Pande, J. Leskovec. Strategies for Pre-training Graph Neural Networks. ICLR 2020.

[5] K. Xu, W. Hu, J. Leskovec, S. Jegelka. How Powerful are Graph Neural Networks? ICLR 2019.

[6] L. Chen, J. Peng, Y. Liu, J. Li, F. Xie, Z. Zheng. Phishing Scams Detection in Ethereum Transaction Network. ACM Transactions on Internet Technology, 2020.

[7] D. Bau, B. Zhou, A. Khosla, A. Oliva, A. Torralba. Network Dissection: Quantifying Interpretability of Deep Visual Representations. CVPR 2017.

[8] H. Xuanyuan, P. Barbiero, D. Georgiev, L. C. Magister, P. Liò. Global Concept-Based Interpretability for Graph Neural Networks via Neuron Analysis. AAAI 2023.

[9] L. Gao et al. Scaling and Evaluating Sparse Autoencoders. 2024. [arXiv:2406.04093](https://arxiv.org/abs/2406.04093)

[10] J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, B. Kim. Sanity Checks for Saliency Maps. NeurIPS 2018.
