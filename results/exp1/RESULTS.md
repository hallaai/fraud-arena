# Experiment 1: adaptive attackers vs graph-aware defenders

**Question.** Experiment 0 plateaued at 100% detection after one round, which looked too good to be true. Does a stronger, more realistic attacker break that plateau? Do graph features help?

## What changed since Experiment 0

**World (synthetic UAE bank, 3,000 customers, ~511k transactions / 90 days)**
- New persona: **general trading companies** (5%). They have high turnover, money in via UAEFTS and out via SWIFT or exchange houses within days. They are legitimate and common in the UAE re-export economy, and they are the natural cover for trade-based money laundering.
- **Ownership rule** for features: a transaction counts towards an account only if that account generated it or it belongs to a scheme. Featurisation is now identical whether an account is simulated alone or inside the full world, which closes the leak found in Experiment 0. Normal customers come from the shared world (70% train, 30% alert-threshold calibration).

**2×2 design**

| | Blue *node* (15 per-account features) | Blue *graph* (+13 counterparty-aggregate features, 1-hop GraphSAGE-style) |
|---|---|---|
| **Red v0**: binary feedback (caught or not); fixed account type; no network tricks | v0/node | v0/graph |
| **Red v1**: sees the detector's risk score and climbs down it; chooses the account type it hides behind; network camouflage (recruited older mules, 1–4 hubs, 0–3 layering hops, links to real customers) | v1/node | v1/graph |

Each arm runs 5 self-play rounds. Red has 24 candidates × 4 generations per typology per round, and every scheme must move ≥ AED 100k. The alert budget is 1% of customers. `app_scam` is a held-out typology that no arm ever trains on. A single seed was used.

Reproduce: `python -m arena.exp1 --red {v0,v1} --blue {node,graph}` per arm, then `python -m arena.exp1_report`. About 15 minutes total on 2 CPUs.

## Results

### Self-play: share of red-evolved schemes caught by that round's blue

| Round | v0/node | v0/graph | v1/node | v1/graph |
|---|---|---|---|---|
| 0 | 5.6% | 5.6% | 6.9% | 6.9% |
| 1 | 100% | 100% | 88.4% | 92.8% |
| 2 | 100% | 91.2% | 72.1% | 72.2% |
| 3 | 100% | 100% | 73.5% | 81.8% |
| 4 | 100% | 100% | 70.8% | 82.6% |
| 5 | 100% | 100% | 80.6% | 71.8% |
| **Mean, rounds 1–5** | **100%** | **98.2%** | **77.1%** | **80.2%** |

Share of laundered **value** that evaded in rounds 1–5 against v1: 11–44% (node), 6–34% (graph).

### Held-out typology (APP scam, never trained on), recall at round 5
v0/node 83% · v0/graph 97% · v1/node 98% · v1/graph 100%

### Cross-evaluation: final defenders vs every final attack pool

| Defender trained against… | v0 attacks | v1 attacks | Held-out APP scam |
|---|---|---|---|
| v0, node features | 100% | **47–53%** | 80% |
| v0, graph features | 100% | 58–60% | 100% |
| v1, node features | 100% | 86–89% | 99% |
| v1, graph features | 93–100% | 78–90% | 100% |

### Where the surviving schemes hide (v1/graph final pool vs final defender)
Every scheme that still evades uses a **general trading company** as cover: rapid pass-through exiting via card or SWIFT, and structuring exiting via exchange house. No surviving scheme uses a mule network.

## Findings

1. **The Experiment 0 plateau was an artefact of a weak attacker and a too-simple world.** With score feedback, a choice of cover persona and network camouflage, 20–30% of attacker schemes keep evading even after 5 rounds of retraining. Against the naive attacker, detection stays near 100%.
2. **Testing only against textbook or naive attacks gives false confidence.** Every defender catches 100% of naive attacks. But a defender hardened only against them catches just **47–60%** of adaptive attacks. Hardening against the adaptive attacker raises that to **78–89%**. *Implication for a bank: a model-validation report that tests on known typologies is not evidence of robustness.*
3. **Stronger adversaries generalise better.** Defenders trained against v1 reach 98–100% on the never-seen APP-scam typology, against 80–97% for v0-trained ones.
4. **Graph features help, but modestly and not where you might expect.** They added about 3 percentage points on average against v1 (single seed: not yet significant). They lifted held-out APP-scam recall for the v0-trained defender from 80% to 100%. Mule networks are already caught at 100% by node features. The residual risk is single-account schemes behind high-turnover businesses, which 1-hop aggregation cannot see.
5. **Residual risk concentrates in trade-based laundering.** This matches the UAE's known exposure. Next detection signals: invoice and trade-document consistency, counterparty-country risk, and peer-group baselines for trading companies (compare each company against similar companies, not against all customers).

## Limitations

- Single seed; we need 5+ seeds with confidence intervals before quoting graph-vs-node differences.
- Red v1 is gradient-free search with score access, a strong *white-box-ish* adversary. Real criminals see only whether accounts get frozen. Results are therefore a pessimistic bound for the defender, which is the right side to err on.
- The graph model is fixed aggregation plus gradient boosting, not a learned GNN.
- The LLM strategist (`arena/llm_strategist.py`) is implemented but was **not** run (no API key in the run environment).
- Victims' features are not recomputed after a scheme (small approximation).
- Synthetic data only. Persona mix and behaviour are plausible but not calibrated to any real bank.
