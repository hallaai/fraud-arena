# Fraud Arena

**Explainable fraud and AML monitoring for the UAE banking system.** · [Project page](https://hallaai.github.io/fraud-arena/)
Red-vs-blue agent self-play, an evidence-ledger investigator, and a transaction foundation model, built entirely on synthetic data.

> The winner in regulated fraud detection is not the model with the highest AUC.
> It is the system that can **prove** why it flagged a transaction.

---

## The problem

Fraud and money-laundering defences in most banks are reactive:

1. **Defence lags by one cycle.** Rules and gradient-boosted models learn only from cases that have already been labelled. A new scheme (an APP scam, a mule network, layering across several banks and exchange houses) succeeds until complaints and chargebacks pile up and an analyst writes a new rule.
2. **Labels are incomplete and late.** Most laundering is never detected, so real-world labels miss a large share of positives. This is why synthetic data with perfect ground truth (e.g. IBM AMLworld) exists.
3. **Investigation is the bottleneck.** Every alert needs context gathering and, when it is warranted, a Suspicious Transaction Report (STR) filed to the UAE Financial Intelligence Unit through goAML. LLMs can draft faster but hallucinate, and an invented fact in a regulatory filing is unacceptable.
4. **Regulators now demand explainability.** In February 2026 the Central Bank of the UAE (CBUAE) issued its Guidance Note on Consumer Protection and the Responsible Adoption and Use of AI/ML by Licensed Financial Institutions. It requires documented governance, transparency, meaningful human oversight and data protection. In parallel, the UAE is phasing out SMS/e-mail OTPs and building a central Anti-Fraud Operations Centre.

## What Fraud Arena does

| Track | Component | Question it answers |
|---|---|---|
| **2. Arena** (core) | Red agents invent and *execute* schemes inside a UAE bank simulator; the blue stack tries to catch them; both learn across rounds. | *Can we catch schemes before they appear in production?* |
| **3. Investigator** | An LLM agent investigates alerts. Every claim must cite a record that a tool call returned, logged in an append-only, replayable **evidence ledger**. A deterministic checker (code, not an LLM) rejects any claim it cannot verify. | *Can we explain every decision in a way an auditor can verify?* |
| **1. Foundation model** | A transformer pre-trained on customer event sequences (masked event modelling). Its embeddings feed fraud, AML and credit heads, and per-event attributions feed the investigator. | *Can one behavioural representation replace hundreds of hand-crafted features?* |

```
 ┌──────────── UAE Bank Simulator (synthetic) ────────────┐
 │ retail · SME · expat remittances · WPS payroll         │
 │ channels: cards (incl. Jaywan) · Aani/IPP · UAEFTS ·   │
 │           SWIFT · exchange houses · virtual-asset ramps │
 └───────────────▲─────────────────────────┬──────────────┘
                 │ actions                  │ events
        ┌────────┴────────┐        ┌────────▼─────────┐
        │   RED agents    │        │   BLUE stack     │
        │ strategist      │◄───────┤ TFM embeddings   │
        │ operator        │ caught?│ GNN on transfers │
        │ mutator         │        │ rules            │
        └─────────────────┘        └────────┬─────────┘
                                            │ alert
                                   ┌────────▼─────────┐
                                   │  Investigator    │
                                   │ tools → ledger → │
                                   │ checker → STR    │
                                   │ draft → analyst  │
                                   └──────────────────┘
```

## Key metrics

- **Novel-attack recall**: share of attacks generated in round *N* that a model trained only on rounds < *N* catches.
- **Time-to-detect**: number of transactions before a scheme is flagged.
- **Money-at-risk intercepted**: share of value stopped before cash-out.
- **Citation validity**: share of investigator claims backed by a verified ledger record (target 100%).
- **Post-checker hallucinations**: target 0.
- **Average precision (AP)** on a temporal split, against an XGBoost baseline.
- **Coverage map**: typology × channel heat-map of blind spots.

## Data

All data is synthetic. No real customer data is ever committed. See [`data/README.md`](data/README.md).

| Dataset | Use |
|---|---|
| IBM AMLworld (HI/LI Small to Large) | Multi-bank laundering graph with perfect labels |
| SAML-D (28 typologies) | Typology classification, explanation evaluation |
| IBM TabFormer | Foundation-model pre-training and sanity checks |
| SynthAML | Realistic alert distribution |
| IBM AMLSim | Base for custom typology generation |

## Repository layout

```
fraud-arena/
├─ sim/            UAE bank simulator: channels, personas, typologies (YAML)
├─ arena/          red agents, blue detectors, self-play loop
├─ tfm/            tokeniser, pre-training, embeddings, probes
├─ graph/          GNN on the transfer graph
├─ investigator/   tools, evidence ledger, deterministic checker, STR drafts
├─ eval/           metrics and reports
├─ demo/           static replay viewer for GitHub Pages
├─ docs/           methodology, model card, CBUAE mapping, safety
└─ data/           download instructions only
```

## Quick start

```bash
git clone https://github.com/<you>/fraud-arena && cd fraud-arena
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                                   # ledger + checker tests
python -m arena.loop --rounds 4 --n-accounts 3000        # Experiment 0 (~1.5 min, CPU)
python -m arena.exp1 --red v1 --blue graph               # one arm of Experiment 1 (~6 min)
python -m arena.exp1_report                              # cross-evaluation of all 4 arms
pip install torch && python -m arena.exp2 --seeds 5      # Experiment 2: learned GNN vs boosting (~5 min)
python -m arena.exp2_ablation --seeds 5                  # Experiment 2b: no-graph / rewired-graph ablation (~5 min)
```

## Project page

The page at https://hallaai.github.io/fraud-arena/ is generated from `results/` and served from the `gh-pages` branch.

After rerunning experiments, refresh it with one command:

```bash
bash site/publish.sh      # rebuilds site/index.html and force-pushes it to gh-pages
```

Under the hood, this runs `python site/build.py` (template + latest results → `site/index.html`) and pushes that file to `gh-pages`. Commit `site/index.html` on `main` too if you want the source and the page to match.

## Safety and responsible use

Red agents act **only** through the simulator API and output structured actions, never social-engineering scripts or real-world instructions. The generated attack corpus is not published. See [`docs/safety.md`](docs/safety.md).

## Under the hood: the ML

### Unit of detection
One **account** over a 90-day window. A scheme counts as caught if **any** of its accounts is alerted.

### Features
**15 node features** (per account, `arena/features.py`):

| Feature | Meaning |
|---|---|
| `n_in`, `n_out` | number of credits / debits |
| `sum_in`, `sum_out` | AED in / out |
| `out_in_ratio` | AED out ÷ AED in |
| `pass_through_24h` | share of outflow that left within 24 h of an inflow |
| `near_threshold_share` | share of credits in [75%, 100%) of the reporting threshold |
| `n_cash_deposits` | cash deposits |
| `risky_exit_share` | share of outflow via exchange houses, VA ramps or SWIFT |
| `distinct_senders`, `distinct_receivers` | unique internal counterparties |
| `new_payee_in_share` | share of credits where the sender added a new payee |
| `max_over_median` | largest transaction ÷ median transaction |
| `account_age_days` | account age |
| `salary_share_in` | share of inflow that is WPS payroll |

**13 graph features** (1-hop, GraphSAGE-style mean/max over counterparties): `nbr_count`, `nbr_young_share` (neighbours ≤ 90 days old), neighbour means of age, pass-through, risky-exit share, out/in ratio, salary share, distinct senders and credits, `nbr_max_pass_through_24h`, `nbr_min_account_age_days`, `two_hop_senders`.

**The same features in plain words, by group:**
- **Volume.** How many credits and debits, for how much, and how much left relative to what came in. A normal customer receives a salary and spends it gradually; a mule receives money and almost all of it leaves.
- **Speed.** The share of money that left within 24 hours of arriving. Pass-through is the classic mule signature.
- **Splitting (structuring).** How many cash deposits, and what share of amounts sit just below the reporting threshold. Five deposits in a row just under the threshold is structuring.
- **Where money goes.** The share that left via exchange houses, virtual-asset ramps or SWIFT abroad.
- **Counterparties.** From how many different people money arrives, to how many it goes, and what share of credits come from senders who just added this account as a new payee. A young account suddenly receiving transfers from a dozen strangers is typical of collecting money from scam victims.
- **Profile.** Account age, the share of inflow that is salary, and how far the largest transfer stands out from normal amounts. A payroll account with years of history looks calm; a fresh account with one huge transfer does not.
- **Graph variant.** The same questions asked about the account's neighbours: how young their accounts are and whether they pass money straight through.

**Ownership rule:** a transaction counts for an account only if that account generated it or it is part of a scheme. This keeps features identical whether an account is simulated alone or in the full world. Without it, labels leaked (see `results/exp1/RESULTS.md`).

### Model
- `HistGradientBoostingClassifier` (scikit-learn): 250 iterations, learning rate 0.08.
- **Training data:** 70% of normal customers plus every attack seen so far (textbook cases in round 0, then each round's red schemes). Attacks are re-weighted to 20% of the normal mass to handle extreme class imbalance.
- **Alert threshold:** the 99th percentile of scores on the other 30% of normal customers, i.e. a fixed **1% alert budget**, how banks actually operate. Strict `>` comparison: score ties at the threshold once inflated recall to 100%.
- **Learned GNN** (Experiment 2): directed GraphSAGE in PyTorch. Separate weights aggregate senders and receivers, 2 or 3 hops, 64 hidden units, skip connection to raw features, full-batch training on the shared transaction graph. Same 1% alert budget.
- **Rules baseline** (Experiment 0): three legacy-style scenarios (structuring, rapid pass-through, young account with many senders).

### Attacker search
Evolutionary search per typology: 24 candidates, 6 elites, 4 generations per round, mutation over the parameter space. Every scheme must move ≥ AED 100k. **v0** gets caught/not-caught feedback only. **v1** also gets the risk score (fitness = −logit(score) when caught) and can pick its cover persona and network camouflage (recruited mules, 1–4 hubs, 0–3 layering hops, links to real customers).

### Metrics
**Primary metric: recall at a fixed alert budget.** Only the top 1% of normal customers by risk score can be alerted, as in a real monitoring team with limited analyst capacity. A scheme is **caught** if at least one of its accounts lands in that top 1%. Recall is the share of schemes caught. Next to it we report **value recall**, the share of laundered AED caught, because missing a large scheme is worse than missing a small one. Separately, we measure recall on a typology the model **never saw** (APP scams) to test generalisation. Precision is fixed by design: the budget sets how many normal customers get alerted (1%), so the comparison between models is purely how many schemes they catch within the same analyst capacity.

| Metric | Definition |
|---|---|
| Red-evolved recall | share of the attacker's final pool (fresh executions) caught by that round's defender |
| Value recall | share of AED value in those schemes that was caught |
| Held-out recall | recall on 60–80 random APP-scam schemes, a typology never trained on |
| Cross-eval | each final defender vs each arm's final attack pool |
| Citation validity | share of investigator claims verified by the checker |
| Permutation importance | drop in average precision when a feature is shuffled (`python -m arena.importance`) |

### What the model actually relies on
Permutation importance for the final v1/graph defender (`results/exp1/feature_importance.json`):

| Feature | AP drop when shuffled |
|---|---|
| `n_out` | **0.250** |
| `salary_share_in` | 0.033 |
| `sum_out` | 0.016 |
| `nbr_count` (graph) | 0.015 |
| `out_in_ratio` | 0.006 |

**Reading:** the defence mostly learned that controlled accounts have *less everyday activity* (fewer debits, less payroll, fewer real counterparties) than genuine customers. That is a realistic mule signal, but also a shortcut risk: an attacker who fakes full everyday activity, or a real bank where dormant-but-legitimate accounts are common, could break it. This is a further reason for peer-group baselines (roadmap item 1) and for testing on real historical cases.

## The story so far, in plain words

**What we built.** A virtual UAE bank on fully synthetic data: 3,000 customers (salaried expats, Emirati retail clients, SMEs, students, high-net-worth clients, general trading companies) and about half a million transactions over three months. Two sides play inside it, round after round. Attacker agents design laundering schemes; the defence tries to catch them. Both learn.

**Experiment 0: the "too good to be true" result.** The defence started from textbook examples, and the attacker beat it about 9 times out of 10. After one round of retraining, the defence caught 100%. That was suspicious. We found two measurement bugs that inflated the score, and the simulated world was too simple.

**Experiment 1: an honest picture.** We made the attacker smarter. It sees how suspicious the model finds a scheme and adapts. It chooses which kind of customer to hide behind, recruits older accounts as mules and hides mule networks. Even after five rounds of retraining, roughly a quarter of its schemes still get through.

**Main findings**
1. **Testing only on known schemes gives false confidence.** A defence checked on known typologies looks perfect. Against the adaptive attacker it catches about half (47–60%). Hardened in the arena, it catches about 80–90%.
2. **Hardening generalises.** The hardened defence also catches APP scams (victims talked into sending money), a scheme it never saw in training: 98–100%.
3. **Residual risk hides behind trading-company cover.** Every scheme that still gets through uses a general trading company's account as cover, where money normally arrives and leaves abroad almost immediately. Mule networks are always caught. This is consistent with the trade-based money-laundering risk highlighted for the UAE: FATF's 2020 mutual evaluation of the UAE named trade-based money laundering among the sophisticated risks it was too early to see mitigated ([FATF executive summary](https://www.fatf-gafi.org/content/dam/fatf-gafi/mer/Executive-Summary-Mutual-Evaluation-Report-UAE-2020.pdf)), and the CBUAE has run a thematic review on trade-based money laundering ([CBUAE thematic review](https://centralbank.ae/media/n5rfrr2c/thematic-on-targeted-financial-sanctions-tfs-and-trade-based-money-laundering-tbml-issued-2022.pdf)). **Caveat: this is partly built into the simulator.** General trading companies are the only legitimate customers whose normal behaviour is high turnover with money leaving quickly, so any fast-moving scheme hides best behind them. The result shows *our detector's* blind spot; it is not independent evidence about the UAE. It is not a claim that trading companies commit fraud or are high-risk customers; they are used here as *cover*.
4. **Explanations can be verified, not just generated.** The investigator agent writes a report in which every sentence must cite a specific ledger record, and plain code (not a neural network) recomputes every number. We injected two false sentences, a fake sanctions wire and a wrong total. Both were rejected automatically.

**Caveats.** Synthetic data, not a real bank. The trading-company finding is partly built into the simulator (see finding 3). Experiment 1's "graph features help" was a single-seed result that Experiment 2 did not confirm. A single run, so differences of a few points are not yet proven. The attacker is stronger than a real one because it sees the model's score, so the results are a pessimistic estimate for the defence, which is the right side to err on.

## Roadmap

| # | Next step | Why | Success looks like |
|---|---|---|---|
| 1 | **Peer-group baselines for trading companies**: compare each company with similar companies (sector, size, corridor), not with all customers | Every surviving scheme hides behind a trading company | Adaptive-attack recall rises well above 80% at the same 1% alert budget |
| 2 | **5+ seeds with confidence intervals** for every arm (done for Experiment 2) | One run cannot prove a 3-point difference | Graph-vs-node and v0-vs-v1 gaps reported with 95% CIs |
| 3 | **Trade signals**: synthetic invoices and shipments, price and quantity consistency, counterparty-country risk | Trade-based laundering is invisible in payments alone | The trading-company blind spot shrinks on the coverage map |
| 4 | **Learned GNN**: done (Experiment 2/2b). The gain came from the neural model class, not the graph. Next: augment training across cover personas, ensemble trees + neural, and self-play with the neural model as defender | Close the shortcut the trees learned | Gain holds when the attacker adapts to the neural defender |
| 5 | **LLM strategist for red**, run head-to-head against the evolutionary search | Test whether language-model planning finds new evasion families | New evasions that evolution did not find, still parameter-only (see `docs/safety.md`) |
| 6 | **Transaction foundation model**: pre-train on event sequences, feed embeddings to blue and per-event attributions to the investigator | Track 1 of the plan; strongest signal in the literature | Higher AP than hand-crafted features; attributions cited in reports |
| 7 | **Bank pilot inside the perimeter**: replay historical cases, measure transfer from synthetic to real | The only proof that matters | Arena-hardened model beats the incumbent on historical cases with an analyst-reviewed sample |

## Latest results

**Experiment 2 + 2b** (learned graph neural network vs gradient boosting, with ablations; 5 seeds, 6,000 customers + ~475 schemes, ~1.3M transactions per seed):
- A directed **GraphSAGE** catches **+6.5 pp more adaptive attacks** than gradient boosting (paired 95% CI ±1.7). **But the ablation shows the graph isn't why:** the same network with *no graph* gains +7.1 ± 1.2 pp, and on a *randomly rewired* graph +6.1 ± 0.8 pp.
- **Mechanism:** every structuring case in training came from an account without payroll, so the trees learned "structuring = no salary". The adaptive attacker hid structuring behind salaried, long-standing high-net-worth customers. The neural net still caught 48 of these; the trees did not. A shortcut, exposed by an adaptive attacker.
- Fixed neighbour averages add nothing (+0.0 ± 2.6). Mule networks are caught 100% by every model, even with maximal camouflage.
- **The trading-company blind spot survives everything:** all 127 structuring schemes missed by every model hid behind general trading companies.
- Replication: models trained on known typologies catch **47.5% ± 0.5%** of adaptive attacks.

Details: [`results/exp2/RESULTS.md`](results/exp2/RESULTS.md).

**Experiment 1** (adaptive attackers vs graph-aware defenders, synthetic UAE bank, 3,000 customers, 511k transactions):
- An adaptive attacker that sees risk scores, chooses its cover account type and camouflages mule networks keeps **20–30%** of schemes undetected even after 5 rounds of retraining. A naive attacker is caught ~100% of the time.
- A defender hardened only against known or naive typologies catches just **47–60%** of adaptive attacks. Hardened against the adaptive attacker, it catches **78–89%**, and **98–100%** of a never-seen typology (APP scams).
- **Every surviving scheme uses a general trading company's account as cover.** Partly by construction (they are the simulator's only high-turnover legitimate customers), but consistent with the trade-based laundering risk FATF highlighted for the UAE. Not a claim that trading companies commit fraud.

Details: [`results/exp1/RESULTS.md`](results/exp1/RESULTS.md). Earlier baseline: [`results/exp0/RESULTS.md`](results/exp0/RESULTS.md).

## Status

Research prototype. It is not a production system, not affiliated with any bank or regulator, and not legal or compliance advice.

## References

See [`docs/related-work.md`](docs/related-work.md).

## License

Apache-2.0
