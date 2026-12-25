"""Build the static GitHub Pages site: python site/build.py  ->  site/index.html"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from arena.red import textbook
from investigator.investigate import investigate
from investigator.ledger import check_claim
from sim.uae_sim import SimConfig, World, execute_attack

ROOT = Path(__file__).resolve().parent.parent


def demo_case():
    w = World(SimConfig(n_accounts=0), pd.DataFrame(columns=["account_id", "persona", "bank", "emirate",
                                                               "account_age_days", "is_mule"]))
    rng = np.random.default_rng(3)
    for _ in range(50):
        w.new_account(rng, "salaried_expat")
    spec = textbook("rapid_pass_through") | {"cover_persona": "general_trading_co"}
    acc = execute_attack(w, spec, 1, rng)[0]
    report, led = investigate(w.frame(), w.accounts, acc, 55_000)
    report["claims"] += [  # deliberate hallucinations, to show the checker at work
        {"text": "The customer also wired AED 2,000,000 to a sanctioned entity.", "cites": ["tx:999999999"],
         "assert": {"op": "sum", "field": "amount_aed", "value": 2e6}},
        {"text": "Total inbound was AED 1.00.", "cites": report["claims"][1]["cites"],
         "assert": {"op": "sum", "field": "amount_aed", "value": 1.0}}]
    claims = []
    for c in report["claims"]:
        ok, why = check_claim(led, c)
        claims.append({"text": c["text"], "cites": c["cites"], "ok": ok, "why": why})
    records = {r["record_id"]: {k: v for k, v in r.items() if k != "owner"} for e in led.entries for r in e["records"]}
    chain = [{"seq": e["seq"], "tool": e["tool"], "hash": e["hash"][:16], "prev": e["prev"][:16]} for e in led.entries]
    return {"account_id": int(acc), "claims": claims, "records": records, "chain": chain, "chain_ok": led.verify_chain()}


def main():
    res = ROOT / "results" / "exp1"
    data = {"case": demo_case(),
            "logs": {a: json.loads((res / f"log_{a}.json").read_text()) for a in ["v0_node", "v0_graph", "v1_node", "v1_graph"]},
            "cross": json.loads((res / "cross_eval.json").read_text()),
            "importance": json.loads((res / "feature_importance.json").read_text()),
            "exp2": json.loads((ROOT / "results" / "exp2" / "summary.json").read_text()),
            "ablation": json.loads((ROOT / "results" / "exp2" / "ablation_summary.json").read_text())}
    html = (ROOT / "site" / "template.html").read_text().replace("__DATA__", json.dumps(data, default=str))
    (ROOT / "site" / "index.html").write_text(html)
    print("wrote site/index.html", len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
