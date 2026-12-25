# Experiment 0: red-vs-blue self-play on a synthetic UAE bank

> Numbers below come from commit `de642ff`. The simulator has since gained general trading companies and the feature ownership rule (Experiment 1), so re-running today gives different numbers.

**Setup.** 3,000 synthetic customers over 90 days (474k transactions): salaried expats with WPS payroll and exchange-house remittances, Emirati retail, SME owners, students and high-net-worth clients across six fictional banks and seven emirates. Channels: cards, Aani (IPP), UAEFTS, SWIFT, exchange houses, cash deposits and virtual-asset ramps. The structuring threshold (AED 55,000) is illustrative.

- **Red v0:** evolutionary search over scheme parameters (24 candidates × 3 generations per typology per round). It may add *cover activity* (normal salary, card spend and P2P on controlled accounts). Every scheme must move ≥ AED 100k.
- **Blue v0:** gradient-boosted trees on 15 account-level behavioural features. The alert budget is 1% of fresh normal customers.
- **Rules baseline:** three static legacy-style scenarios.
- **Held-out typology:** `app_scam`, which neither red nor blue ever trains on.

Reproduce: `python -m arena.loop --rounds 4 --n-accounts 3000 --out results/exp0` (about 1.5 minutes on 2 CPUs).

## Results

| Round | Red-evolved schemes caught (ML) | Rules | Random schemes (ML) | Held-out APP scam (ML) | Held-out (rules) |
|---|---|---|---|---|---|
| 0 | **11.4%** | 54.3% | 46.7% | 41.7% | 20.0% |
| 1 | 100% | 55.6% | 100% | 98.3% | 13.3% |
| 2 | 100% | 61.1% | 98.9% | 100% | 21.7% |
| 3 | 100% | 46.5% | 100% | 100% | 21.7% |
| 4 | 100% | 50.0% | 100% | 100% | 13.3% |

Round 0, by typology (ML catches): structuring 8%, mule fan-in/out 17%, rapid pass-through 13%.

## What we learned

1. **A model trained on textbook cases has large blind spots.** Within 3 generations, red found variants the ML detector missed 89% of the time, mostly by adding cover activity, using older accounts and spreading timing. The static rules caught about half of the same schemes because they key on different signals. Takeaway: ML and rules fail on *different* schemes, so keep both and measure them separately.
2. **One round of self-play closes the gap in this world.** After training on red's evasions, blue caught 100% of new red schemes and stayed there for 4 rounds.
3. **The gain transfers to an unseen typology.** Recall on held-out APP scams rose from 42% to 98–100% even though no APP-scam example was ever trained on. Hardening against adversarial mules generalises to other mule-based schemes.
4. **The evidence ledger works as designed.** In `example_investigation.json`, the investigator produced 4 claims, each re-derived from cited records. Two injected hallucinations (a fake sanctions wire, a wrong total) were rejected automatically. The hash chain detects tampering (see tests).

## Honest limitations (what must be true before anyone believes this)

- **The world is too easy after round 1.** A 100% plateau means red v0 is too weak or the simulator is too separable, not that fraud is solved. Next steps: a stronger red (LLM strategist, more generations, multi-account camouflage), richer normal behaviour (businesses with cash-heavy profiles, seasonal remittances around Ramadan and Eid), and label noise.
- Features are computed per account in isolation. Graph features across mule networks (GNN) are not used yet.
- Synthetic only. Transfer to real data must be measured on historical cases inside a bank's perimeter.
- Bugs we fixed during the run, logged for transparency: (a) score ties at the alert threshold counted as catches (`>=` became `>`); (b) normal and scheme accounts were featurised through different pipelines, which leaked labels. Both inflated recall to 100% in early drafts.
