# Related work

## Agents that simulate fraud

- **ScamAgents** (CAMLIS 2025): autonomous multi-turn LLM agent that generates realistic scam-call scripts and evades guardrails by decomposing tasks. https://arxiv.org/abs/2508.06457
- **MultiAgentFraudBench**: 28 online-fraud scenarios on the OASIS social simulator; studies collusion between LLM agents. https://arxiv.org/abs/2511.06448
- **Anatomy of Conversational Scams**: ScamBot vs VictimBot multi-turn red-teaming. https://arxiv.org/abs/2601.03134
- **AMLNet**: knowledge-based multi-agent generator and detector for laundering transactions (~1.09M transactions). https://arxiv.org/abs/2509.11595

**Gap:** these works study dialogue, or generate a dataset once. None closes the loop *attacker agent → transaction trail in a core-banking simulator → detection stack → feedback to attacker* with a generalisation metric on unseen schemes.

## Investigator agents

- **Co-Investigator AI**: agentic SAR drafting with planning, typology detection, external intelligence, a privacy guard and Agent-as-a-Judge validation; human in the loop. https://arxiv.org/abs/2509.08380
- **ELMI**: evidence-ledger multi-agent investigation; the investigator may cite only records a tool call returned, and a deterministic checker verifies each claim. https://www.preprints.org/manuscript/202610.1948
- **FAA Framework**: orchestrator, coding agent and detective agent for credit-card fraud investigations. https://arxiv.org/abs/2506.11635
- **Agentic AML typology classification** (ICLR 2026): two-stage LLM pipeline for Integration / Layering / Structuring under auditability constraints. https://iclr.cc/virtual/2026/10016512
- **SAGE**: LLM agents that build and refine tabular fraud models. https://arxiv.org/abs/2606.08146

## Transaction foundation models

- **PRAGMA** (Revolut): masked-modelling transformer on 24B banking events; linear probes on embeddings are strong. https://arxiv.org/abs/2604.08649
- **NVIDIA Build Your Own Transaction Foundation Model**: open example on IBM TabFormer; embeddings plus XGBoost lift AP by roughly 50% over a strong baseline. https://developer.nvidia.com/blog/build-your-own-transaction-foundation-model-for-financial-intelligence/
- Industry overview (Stripe, Nubank, Visa, Mastercard, Adyen): https://blogs.nvidia.com/blog/financial-institutions-transaction-foundation-models/

## Datasets

- IBM AMLworld: https://arxiv.org/abs/2306.16424 · https://github.com/IBM/AML-Data
- SAML-D: https://eprints.bournemouth.ac.uk/40982/
- SynthAML: https://doi.org/10.1038/s41597-023-02569-2
- IBM TabFormer: https://github.com/IBM/TabFormer
- IBM AMLSim: https://github.com/IBM/AMLSim

## UAE regulatory context

- CBUAE Guidance Note on responsible AI/ML (Feb 2026): https://www.centralbank.ae/media/mykn5fue/cbuae-issues-guidance-note-to-protect-consumers-and-ensure-responsible-use-of-artificial-intelligence-in-the-financial-sector-en.pdf
- CBUAE anti-fraud measures and Anti-Fraud Operations Centre: https://gulfnews.com/business/banking/uae-banks-ordered-to-tighten-anti-fraud-security-beyond-otps-1.500548327
