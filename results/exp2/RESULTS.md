# Experiment 2: does a learned graph neural network beat gradient boosting?

> **Correction after ablation (Experiment 2b, below):** the +6.5 pp gain is real, but it comes from the *neural model class*, not from the graph. The same network with no graph at all gains +7.1 pp. Findings 1–2 below are superseded by 2b.

**Question.** In Experiment 1, fixed 1-hop graph aggregates added ~3 percentage points on a single seed, which was not significant. Does a *learned* GNN that looks 2–3 hops into the transaction graph do better, and where?

## Setup

- **One shared world per seed.** 6,000 normal customers plus ~475 injected schemes (~8,500 accounts, ~1.3M transactions over 90 days). Mule networks, scam victims and recruited accounts are connected to real customers in the same graph.
- **Realistic training.** Models learn only what a bank already knows: textbook typologies and naive variants without camouflage (structuring, mule fan-in/out, rapid pass-through). Labels of test schemes are never seen (scheme-level split, transductive graph).
- **Test sets.**
  - `random`: random schemes over the full search space.
  - `adaptive`: the final adaptive-attacker pools from Experiment 1.
  - `netcam`: mule networks with maximal camouflage (2–3 layering hops, 2–4 hubs, ≥70% recruited older accounts, 6–8 links per mule to real customers, everyday cover activity).
  - `app_scam`: a typology never trained on.
- **Models.** All share the same nodes and the same 1% alert budget (threshold = 99th percentile on held-out normal customers).

| Model | Description |
|---|---|
| `gbt_node` | gradient boosting, 15 per-account features |
| `gbt_agg1` | + 13 fixed 1-hop counterparty aggregates (Experiment 1 "graph") |
| `sage2` | learned **directed GraphSAGE**, 2 hops: separate weights for senders and receivers, mean aggregation, 64 hidden units, skip connection to raw features, trained full-batch (PyTorch, 250 epochs) |
| `sage3` | same, 3 hops |

- **5 seeds** (new world, new schemes each time). Mean ± 95% confidence interval (t-distribution). Differences are **paired** by seed, so every model sees the same schemes.

Reproduce: `python -m arena.exp2 --seeds 5` (about 5 minutes on 2 CPUs; needs `torch` and the Experiment 1 artifacts for the adaptive set).

## Results: share of schemes caught at a 1% alert budget

| Test set | gbt_node | gbt_agg1 | **sage2** | sage3 |
|---|---|---|---|---|
| random | 93.5 ± 2.7 | 93.3 ± 2.7 | **95.0 ± 2.6** | 94.5 ± 1.9 |
| **adaptive** | 47.5 ± 0.5 | 47.5 ± 2.7 | **54.1 ± 1.4** | 53.9 ± 1.6 |
| netcam | 100 | 100 | 100 | 100 |
| app_scam (never seen) | 84.4 ± 6.1 | 83.2 ± 6.5 | 86.3 ± 5.9 | **87.0 ± 5.4** |

**Paired gain over `gbt_node` (percentage points, 95% CI):**

| | gbt_agg1 | sage2 | sage3 |
|---|---|---|---|
| adaptive | +0.0 ± 2.6 | **+6.5 ± 1.7** | **+6.4 ± 1.7** |
| app_scam | −1.2 ± 2.1 | +1.9 ± 7.2 | +2.6 ± 6.4 |
| random | −0.2 ± 0.7 | +1.4 ± 3.2 | +1.0 ± 3.3 |

**Adaptive attacks by typology (share caught):**

| Typology | gbt_node | gbt_agg1 | sage2 | sage3 |
|---|---|---|---|---|
| mule fan-in/out | 100% | 100% | 100% | 100% |
| structuring | 24% | 26% | **44%** | 43% |
| rapid pass-through (behind trading companies) | 25% | 23% | 24% | 25% |

## Findings

1. **A learned GNN gives a real, significant gain: +6.5 pp on adaptive attacks** (CI ±1.7, all 5 seeds positive). Fixed 1-hop aggregates give **nothing** (+0.0 ± 2.6). The ~3 pp seen in Experiment 1 on one seed was noise. The structure has to be *learned*; hand-made neighbour averages are not enough.
2. **The gain comes from an unexpected place.** We expected mule networks, but every model already catches 100% of them, even with maximal camouflage. All of the GNN's gain is on **structuring** (24% → 44%). We do not yet know why; testing that is the next ablation.
3. **Two hops are enough.** A third hop adds nothing.
4. **The trading-company blind spot survives every model.** Rapid pass-through behind general trading companies is caught only ~24% of the time by all four models. Graph structure cannot fix it, because these are single accounts whose counterparties are mostly outside the bank. This confirms roadmap item 1 (peer-group baselines) and item 3 (trade signals).
5. **The Experiment 1 headline replicates with tight error bars.** A model trained on known typologies catches only **47.5% ± 0.5%** of adaptive attacks (Experiment 1, one seed: 47–60%).
6. **A caution on metrics.** Node-level average precision (all accounts ranked together) is slightly *lower* for the GNN on the adaptive set (0.94 vs 0.97). The GNN catches more *schemes* within the alert budget but ranks some individual accounts worse. Scheme-level recall at a fixed budget is the metric that matches how a monitoring team works, which is why we use it as the primary one.

## Limitations

- The adaptive pools were evolved against gradient boosting in Experiment 1, not against the GNN. An attacker adapting to the GNN is the next step (self-play with the GNN as blue).
- The GNN is transductive (one graph per seed). Production needs inductive scoring of new accounts, which GraphSAGE supports, but we did not test it here.
- Synthetic data; prevalence of scheme accounts in the graph (~30%) is far higher than in a real bank.


## Experiment 2b: ablation. Why does the neural network gain on structuring?

Same 5 worlds and schemes. Two extra variants of the same DirSAGE network:
- **mlp**: all graph edges removed (a plain neural network on account features)
- **sage_rewired**: a randomly rewired graph (each account keeps its number of counterparties, but who they are is shuffled)

Run: `python -m arena.exp2_ablation --seeds 5` → `ablation.json`, `ablation_summary.json`.

| Model | Adaptive attacks caught | Structuring caught | Paired gain vs boosting |
|---|---|---|---|
| gbt_node (trees) | 47.5% | 24% | — |
| **mlp (no graph)** | **54.6%** | **46%** | **+7.1 ± 1.2 pp** |
| sage_rewired (random graph) | 53.6% | 43% | +6.1 ± 0.8 pp |
| sage_real (real graph) | 54.1% | 44% | +6.5 ± 1.7 pp |

**Graph structure adds nothing measurable.** Real graph, random graph and no graph perform the same within error bars.

**Mechanism: trees learned a shortcut, the neural net generalised.** We split the 240 adaptive structuring schemes (5 seeds) by outcome:

| Outcome | Schemes | Typical cover account | Median payroll share of inflow | Median account age |
|---|---|---|---|---|
| caught by trees | 58 | students, SMEs, salaried expats, HNW | 0.11 | 864 days |
| **caught only by the neural net** | **55** | **48 of 55 high-net-worth customers** | **0.75** | **1,576 days** |
| missed by both | 127 | **127 of 127 general trading companies** | 0.00 | 323 days |

Every structuring example in training came from an account **with no payroll** (`salary_share_in` = 0 in all training cases). Gradient boosting learned "structuring ⇒ no salary". When the adaptive attacker hid structuring behind long-standing, salaried high-net-worth customers, the trees routed those accounts down the "normal" branch. The neural network extrapolates more smoothly and still reacted to repeated cash just below the threshold.

**Takeaways**
1. The honest headline is *"a model class that generalises better beyond its training data catches 7 pp more adaptive attacks"*, not *"graph neural networks win"*. Without the ablation we would have published the wrong claim.
2. Practical fixes: train on varied cover profiles (augment known typologies across personas), or ensemble trees with a neural model.
3. Add a graph only where attacks are relational **and** account features don't already catch them. Here mule networks were already at 100%.
4. The trading-company blind spot is untouched by every model: all 127 schemes missed by everyone hid there.
