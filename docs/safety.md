# Safety and responsible use

Fraud Arena trains detectors by letting simulated attackers probe them. The attack side is dual-use, so it is constrained by design:

1. **Closed world.** Red agents act only through the simulator API (`sim.uae_sim.execute_attack`). They change numeric parameters of a handful of textbook typologies that are already public in FATF and supervisory typology reports.
2. **No instructions or language.** Red agents output parameter dictionaries, never text aimed at people: no scam scripts, messages, or step-by-step guidance. An optional LLM strategist (`arena/llm_strategist.py`) is limited to JSON parameter objects validated against fixed bounds. Free text is discarded.
3. **Attack corpora are not published.** Evolved attack pools and trained models are written to `/tmp/fraud_arena_artifacts/`, outside the repository. Results report aggregate metrics only.
4. **Synthetic data only.** No real customer, bank, or transaction data is in this repository. Banks are fictional. Thresholds and limits are illustrative and do not describe any institution's controls.
5. **Human decision.** Investigator output is a draft for analyst review. Filing decisions (STRs to the UAE FIU via goAML) remain with humans, in line with the CBUAE requirement for meaningful human oversight.

Bank pilots must run inside the institution's perimeter, under its model-risk and data-protection governance.
