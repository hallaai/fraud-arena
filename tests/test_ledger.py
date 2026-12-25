import numpy as np

from investigator.investigate import run_check
from investigator.ledger import Ledger, check_claim
from sim.uae_sim import SimConfig, World, execute_attack
from arena.red import textbook
import pandas as pd


def _world_with_scheme(typology):
    cfg = SimConfig(n_accounts=0)
    accounts = pd.DataFrame(columns=["account_id", "persona", "bank", "emirate", "account_age_days", "is_mule"])
    w = World(cfg, accounts)
    rng = np.random.default_rng(0)
    for _ in range(50):
        w.new_account(rng, persona="salaried_expat")
    accs = execute_attack(w, textbook(typology), 1, rng)
    return w, accs


def test_ledger_chain_and_tamper():
    led = Ledger()
    led.append("t", {}, [{"record_id": "tx:1", "amount_aed": 10.0}])
    led.append("t", {}, [{"record_id": "tx:2", "amount_aed": 5.0}])
    assert led.verify_chain()
    led.entries[0]["records"][0]["amount_aed"] = 999.0
    assert not led.verify_chain()


def test_uncited_and_wrong_claims_rejected():
    led = Ledger()
    led.append("t", {}, [{"record_id": "tx:1", "amount_aed": 10.0}])
    assert not check_claim(led, {"text": "x", "cites": [], "assert": {"op": "count", "value": 1}})[0]
    assert not check_claim(led, {"text": "x", "cites": ["tx:9"], "assert": {"op": "count", "value": 1}})[0]
    assert not check_claim(led, {"text": "x", "cites": ["tx:1"], "assert": {"op": "sum", "field": "amount_aed", "value": 11}})[0]
    assert check_claim(led, {"text": "x", "cites": ["tx:1"], "assert": {"op": "sum", "field": "amount_aed", "value": 10}})[0]


def test_structuring_report_fully_verified_and_hallucinations_filtered():
    w, accs = _world_with_scheme("structuring")
    res = run_check(w.frame(), w.accounts, accs[0], w.cfg.reporting_threshold_aed, inject_hallucination=True)
    assert res["chain_ok"]
    texts = [c["text"] for c in res["verified_report"]["claims"]]
    assert any("below the AED" in t for t in texts)
    assert len(res["rejected"]) == 2
    assert all("sanctioned" not in t and "AED 1.00" not in t for t in texts)
