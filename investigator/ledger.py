"""Evidence ledger and deterministic checker.

Design rule: an investigator (LLM or template) may only cite records that a
tool call returned. Every tool result is appended to a hash-chained,
replayable ledger. The checker is plain code: it re-derives every numeric
assertion from the cited records and rejects any claim it cannot verify.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Ledger:
    entries: list = field(default_factory=list)  # each: {seq, tool, args, records, prev, hash}

    def append(self, tool: str, args: dict, records: list[dict]) -> list[str]:
        prev = self.entries[-1]["hash"] if self.entries else "genesis"
        seq = len(self.entries)
        body = json.dumps({"seq": seq, "tool": tool, "args": args, "records": records, "prev": prev},
                          sort_keys=True, default=str)
        h = hashlib.sha256(body.encode()).hexdigest()
        self.entries.append({"seq": seq, "tool": tool, "args": args, "records": records, "prev": prev, "hash": h})
        return [r["record_id"] for r in records]

    def record(self, rid: str) -> dict | None:
        for e in self.entries:
            for r in e["records"]:
                if r["record_id"] == rid:
                    return r
        return None

    def verify_chain(self) -> bool:
        prev = "genesis"
        for e in self.entries:
            body = json.dumps({k: e[k] for k in ("seq", "tool", "args", "records", "prev")}, sort_keys=True, default=str)
            if e["prev"] != prev or hashlib.sha256(body.encode()).hexdigest() != e["hash"]:
                return False
            prev = e["hash"]
        return True


class Tools:
    """Read-only tools over the transaction store. Every call is logged."""

    def __init__(self, tx: pd.DataFrame, accounts: pd.DataFrame, ledger: Ledger):
        self.tx, self.accounts, self.ledger = tx, accounts, ledger

    def _rec(self, r: dict) -> dict:
        return {"record_id": f"tx:{int(r['tx_id'])}", **{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}}

    def account_history(self, account_id: int) -> list[str]:
        rows = self.tx[(self.tx.src == account_id) | (self.tx.dst == account_id)].sort_values("ts")
        recs = [self._rec(r) for r in rows.drop(columns=["label", "scheme_id", "typology"]).to_dict("records")]
        return self.ledger.append("account_history", {"account_id": account_id}, recs)

    def kyc_profile(self, account_id: int) -> list[str]:
        r = self.accounts.set_index("account_id").loc[account_id].drop(labels=["is_mule"]).to_dict()
        rec = {"record_id": f"kyc:{account_id}", "account_id": account_id,
               **{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}}
        return self.ledger.append("kyc_profile", {"account_id": account_id}, [rec])


# --- claims ---------------------------------------------------------------
# A claim = natural-language text + cited record ids + a machine-checkable assertion.
# Supported assertions: sum / count / max of a field over cited records,
# optionally with a filter, or equality of a field on a single record.

def _apply(records, flt):
    out = records
    for k, v in (flt or {}).items():
        if isinstance(v, list):
            out = [r for r in out if r.get(k) in v]
        else:
            out = [r for r in out if r.get(k) == v]
    return out


def check_claim(ledger: Ledger, claim: dict, tol: float = 0.01) -> tuple[bool, str]:
    cites = claim.get("cites", [])
    if not cites:
        return False, "no citations"
    recs = [ledger.record(c) for c in cites]
    if any(r is None for r in recs):
        return False, "cites a record that no tool returned"
    a = claim["assert"]
    recs = _apply(recs, a.get("filter"))
    op = a["op"]
    if op == "count":
        got = len(recs)
    elif op in ("sum", "max", "min"):
        vals = [float(r[a["field"]]) for r in recs]
        if not vals:
            return False, "filter matched nothing"
        got = {"sum": sum, "max": max, "min": min}[op](vals)
    elif op == "eq":
        if len(recs) != 1:
            return False, "eq needs exactly one record"
        got = recs[0][a["field"]]
        return (got == a["value"]), f"{a['field']}={got}"
    else:
        return False, f"unknown op {op}"
    ok = abs(got - a["value"]) <= max(tol * abs(a["value"]), 0.01)
    return ok, f"{op}={got:.2f} vs claimed {a['value']:.2f}"


def check_report(ledger: Ledger, report: dict) -> dict:
    results = [(c, *check_claim(ledger, c)) for c in report["claims"]]
    kept = [c for c, ok, _ in results if ok]
    return {"chain_ok": ledger.verify_chain(),
            "n_claims": len(results), "n_verified": len(kept),
            "citation_validity": len(kept) / max(len(results), 1),
            "rejected": [{"text": c["text"], "why": why} for c, ok, why in results if not ok],
            "verified_report": {**report, "claims": kept}}
