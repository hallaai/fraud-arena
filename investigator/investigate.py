"""Template investigator v0 (LLM-free, deterministic).

Gathers evidence through logged tools and writes claims that each carry
citations and a checkable assertion. An LLM investigator plugs into the same
contract later; the checker stays identical, so hallucinations are filtered
regardless of which model writes the narrative.
"""
from __future__ import annotations

from investigator.ledger import Ledger, Tools, check_report

RISKY_EXITS = ["VA_RAMP", "EXCHANGE_HOUSE", "SWIFT"]


def investigate(tx, accounts, account_id: int, threshold: float) -> tuple[dict, Ledger]:
    led = Ledger()
    tools = Tools(tx, accounts, led)
    hist_ids = tools.account_history(account_id)
    kyc_ids = tools.kyc_profile(account_id)
    recs = [led.record(r) for r in hist_ids]
    kyc = led.record(kyc_ids[0])
    inbound = [r for r in recs if r["dst"] == account_id and r["src"] != account_id]
    outbound = [r for r in recs if r["src"] == account_id and r["dst"] != account_id]
    cash = [r for r in recs if r["channel"] == "CASH_DEPOSIT"]
    claims = [{
        "text": f"Account is held by a '{kyc['persona']}' customer at {kyc['bank']}, {kyc['emirate']}, "
                f"open for {kyc['account_age_days']} days.",
        "cites": kyc_ids, "assert": {"op": "eq", "field": "account_age_days", "value": kyc["account_age_days"]}}]
    if inbound:
        claims.append({"text": f"Received AED {sum(r['amount_aed'] for r in inbound):,.2f} across {len(inbound)} credits.",
                       "cites": [r["record_id"] for r in inbound],
                       "assert": {"op": "sum", "field": "amount_aed", "value": sum(r["amount_aed"] for r in inbound)}})
    risky = [r for r in outbound if r["channel"] in RISKY_EXITS]
    if risky:
        claims.append({"text": f"Sent AED {sum(r['amount_aed'] for r in risky):,.2f} out via exchange houses, "
                               f"virtual-asset ramps or SWIFT ({len(risky)} debits).",
                       "cites": [r["record_id"] for r in risky],
                       "assert": {"op": "sum", "field": "amount_aed", "value": sum(r["amount_aed"] for r in risky),
                                  "filter": {"channel": RISKY_EXITS}}})
    near = [r for r in cash if 0.75 * threshold <= r["amount_aed"] < threshold]
    if len(near) >= 2:
        claims.append({"text": f"{len(near)} cash deposits fell just below the AED {threshold:,.0f} reporting threshold.",
                       "cites": [r["record_id"] for r in near],
                       "assert": {"op": "count", "value": len(near)}})
    fast = []
    for o in outbound:
        prior = [i for i in inbound if 0 <= o["ts"] - i["ts"] <= 1.0]
        if prior:
            fast.append((o, prior[-1]))
    if fast:
        claims.append({"text": f"{len(fast)} debits left within 24 hours of a matching credit "
                               f"(AED {sum(o['amount_aed'] for o, _ in fast):,.2f} passed through).",
                       "cites": [o["record_id"] for o, _ in fast] + [i["record_id"] for _, i in fast],
                       "assert": {"op": "sum", "field": "amount_aed",
                                  "value": sum(o["amount_aed"] for o, _ in fast),
                                  "filter": {"record_id": [o["record_id"] for o, _ in fast]}}})
    report = {"account_id": account_id, "claims": claims,
              "disposition": "ANALYST REVIEW REQUIRED: draft only, not a filing decision"}
    return report, led


def run_check(tx, accounts, account_id, threshold, inject_hallucination=False):
    report, led = investigate(tx, accounts, account_id, threshold)
    if inject_hallucination:  # demo: a fluent but unsupported sentence
        report["claims"].append({"text": "The customer also wired AED 2,000,000 to a sanctioned entity.",
                                 "cites": ["tx:999999999"], "assert": {"op": "sum", "field": "amount_aed", "value": 2e6}})
        report["claims"].append({"text": "Total inbound was AED 1.00.", "cites": report["claims"][1]["cites"],
                                 "assert": {"op": "sum", "field": "amount_aed", "value": 1.0}})
    return check_report(led, report)
