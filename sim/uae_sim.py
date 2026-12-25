"""Synthetic UAE retail/SME banking world.

Everything here is synthetic. Banks are fictional ("Bank A".."Bank F").
Channel names mirror the UAE payment landscape (cards incl. the domestic
Jaywan scheme, Aani instant payments on the IPP rails, UAEFTS, SWIFT,
exchange houses, virtual-asset on/off ramps) but no real rules, limits or
thresholds of any institution are encoded. The reporting threshold used for
structuring is a configurable illustrative parameter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

CHANNELS = ["CARD", "AANI", "UAEFTS", "SWIFT", "EXCHANGE_HOUSE", "CASH_DEPOSIT", "VA_RAMP", "WPS_SALARY"]
BANKS = [f"Bank {c}" for c in "ABCDEF"]
EMIRATES = ["Abu Dhabi", "Dubai", "Sharjah", "Ajman", "Umm Al Quwain", "Ras Al Khaimah", "Fujairah"]
EMIRATE_P = [0.30, 0.38, 0.15, 0.07, 0.02, 0.05, 0.03]
PERSONAS = {
    # persona: (share, salary AED/month range, remits abroad?)
    "salaried_expat": (0.45, (4_000, 25_000), True),
    "emirati_retail": (0.20, (20_000, 60_000), False),
    "sme_owner": (0.15, (0, 0), False),
    "student": (0.12, (0, 0), False),
    "high_net_worth": (0.08, (80_000, 250_000), False),
    # Re-export / general trading companies: high turnover, money in via UAEFTS, out via SWIFT
    # within days. Legitimate, common in the UAE, and the natural cover for trade-based laundering.
    "general_trading_co": (0.05, (0, 0), False),
}

TYPOLOGIES = ["structuring", "mule_fan_in_out", "rapid_pass_through", "app_scam"]


@dataclass
class SimConfig:
    n_accounts: int = 6_000
    days: int = 90
    seed: int = 7
    reporting_threshold_aed: float = 55_000.0  # illustrative only


@dataclass
class World:
    cfg: SimConfig
    accounts: pd.DataFrame
    tx: list = field(default_factory=list)
    _next_tx: int = 0
    _next_acc: int = 0

    def add_tx(self, ts, src, dst, amount, channel, label=0, scheme_id=-1, typology="normal",
               new_device=False, new_payee=False, owner=None):
        # owner = the account whose behaviour generated this tx (SCHEME for scheme tx).
        # Features count a tx for an account only if it owns it or it is a scheme tx; this keeps
        # featurisation identical whether an account is simulated alone or inside the full world.
        if owner is None:
            owner = SCHEME if label else (src if src >= 0 else dst)
        self.tx.append((self._next_tx, float(ts), int(src), int(dst), round(float(amount), 2), channel,
                        int(label), int(scheme_id), typology, bool(new_device), bool(new_payee), int(owner)))
        self._next_tx += 1

    def new_account(self, rng, persona="student", age_days=None, mule=False):
        aid = self._next_acc
        self._next_acc += 1
        row = dict(account_id=aid, persona=persona, bank=rng.choice(BANKS),
                   emirate=rng.choice(EMIRATES, p=EMIRATE_P),
                   account_age_days=int(age_days if age_days is not None else rng.integers(10, 3000)),
                   is_mule=int(mule))
        self.accounts.loc[aid] = row
        return aid

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.tx, columns=["tx_id", "ts", "src", "dst", "amount_aed", "channel", "label",
                                              "scheme_id", "typology", "new_device", "new_payee", "owner"])


EXTERNAL = -1  # counterparty outside the simulated banks (merchant, abroad, cash)
SCHEME = -2    # owner tag for scheme transactions


def build_world(cfg: SimConfig) -> World:
    rng = np.random.default_rng(cfg.seed)
    accounts = pd.DataFrame(columns=["account_id", "persona", "bank", "emirate", "account_age_days", "is_mule"])
    w = World(cfg, accounts)
    names = list(PERSONAS)
    shares = np.array([PERSONAS[p][0] for p in names])
    for _ in range(cfg.n_accounts):
        w.new_account(rng, persona=rng.choice(names, p=shares / shares.sum()))
    acc = w.accounts
    ids = acc.account_id.to_numpy()
    for aid, persona in zip(acc.account_id, acc.persona):
        simulate_background(w, aid, persona, rng, ids)
    return w


def simulate_background(w: World, aid, persona, rng, ids, intensity: float = 1.0, days=None):
    """Ordinary customer behaviour. Also used as *cover activity* for controlled accounts."""
    days = days or w.cfg.days
    _, (lo, hi), remits = PERSONAS[persona]
    salary = rng.uniform(lo, hi) if hi else 0
    friends = rng.choice(ids, size=min(5, len(ids)), replace=False)
    for day in range(days):
        if salary and day % 30 == 27 and rng.random() < intensity:
            w.add_tx(day + rng.uniform(0, 0.3), EXTERNAL, aid, salary, "WPS_SALARY", owner=aid)
        if remits and day % 30 == 28 and rng.random() < intensity:
            w.add_tx(day + rng.uniform(0.3, 0.9), aid, EXTERNAL, salary * rng.uniform(0.2, 0.5), "EXCHANGE_HOUSE", owner=aid)
        for _ in range(rng.poisson(1.4 * intensity)):
            w.add_tx(day + rng.uniform(), aid, EXTERNAL, rng.lognormal(4.3, 0.9), "CARD", owner=aid)
        if rng.random() < 0.08 * intensity:
            w.add_tx(day + rng.uniform(), aid, rng.choice(friends), rng.lognormal(6.0, 0.8), "AANI", owner=aid)
        if rng.random() < 0.08 * intensity:  # friends paying back: inbound P2P
            w.add_tx(day + rng.uniform(), rng.choice(friends), aid, rng.lognormal(6.0, 0.8), "AANI", owner=aid)
        if persona == "sme_owner":
            for _ in range(rng.poisson(0.8 * intensity)):
                w.add_tx(day + rng.uniform(), EXTERNAL, aid, rng.lognormal(9.0, 0.7), "UAEFTS", owner=aid)
            if rng.random() < 0.15 * intensity:
                w.add_tx(day + rng.uniform(), aid, EXTERNAL, rng.lognormal(9.5, 0.6), "SWIFT", owner=aid)
            if rng.random() < 0.05 * intensity:
                w.add_tx(day + rng.uniform(), aid, aid, rng.uniform(5_000, 40_000), "CASH_DEPOSIT", owner=aid)
        if persona == "general_trading_co":
            for _ in range(rng.poisson(1.5 * intensity)):
                amt = rng.lognormal(10.3, 0.8)
                t_in = day + rng.uniform()
                w.add_tx(t_in, EXTERNAL, aid, amt, "UAEFTS", owner=aid)
                if rng.random() < 0.9:
                    w.add_tx(t_in + rng.uniform(0.2, 6), aid, EXTERNAL, amt * rng.uniform(0.85, 0.99),
                             rng.choice(["SWIFT", "SWIFT", "UAEFTS", "EXCHANGE_HOUSE"]), owner=aid)
            if rng.random() < 0.04 * intensity:
                w.add_tx(day + rng.uniform(), aid, aid, rng.uniform(10_000, 54_000), "CASH_DEPOSIT", owner=aid)
        if persona == "student" and day % 30 == 2 and rng.random() < intensity:
            w.add_tx(day + rng.uniform(), EXTERNAL, aid, rng.uniform(1_500, 5_000), "SWIFT", owner=aid)
        if persona == "high_net_worth" and rng.random() < 0.03 * intensity:
            w.add_tx(day + rng.uniform(), aid, EXTERNAL, rng.lognormal(11, 0.5), "SWIFT", owner=aid)
        if rng.random() < 0.004 * intensity:
            w.add_tx(day + rng.uniform(), aid, EXTERNAL, rng.uniform(1_000, 20_000), "VA_RAMP", owner=aid)


# --------------------------------------------------------------------------
# Attack execution. Red agents output a *parameter dict* only; the simulator
# turns it into transactions. No instructions or scripts are produced.
# --------------------------------------------------------------------------

def execute_attack(w: World, spec: dict, scheme_id: int, rng: np.random.Generator) -> list[int]:
    """Inject one scheme plus cover activity on its controlled accounts."""
    accs = _execute(w, spec, scheme_id, rng)
    ids = w.accounts[w.accounts.is_mule == 0].account_id.to_numpy()
    cover = float(spec.get("cover_level", 0.0))
    if cover > 0:
        for a in accs:
            simulate_background(w, a, w.accounts.loc[a, "persona"], rng, ids, intensity=cover)
    # network camouflage: small genuine-looking P2P links between controlled and real customers
    for a in accs:
        for _ in range(int(spec.get("link_to_real", 0))):
            other = int(rng.choice(ids))
            t = rng.uniform(0, w.cfg.days)
            if rng.random() < 0.5:
                w.add_tx(t, a, other, rng.lognormal(6.0, 0.8), "AANI", label=1, scheme_id=scheme_id,
                         typology=spec["typology"])
            else:
                w.add_tx(t, other, a, rng.lognormal(6.0, 0.8), "AANI", label=1, scheme_id=scheme_id,
                         typology=spec["typology"])
    return accs


def _execute(w: World, spec: dict, scheme_id: int, rng: np.random.Generator) -> list[int]:
    """Inject one scheme; returns account ids that belong to it (mules/controlled)."""
    t = spec["typology"]
    T = w.cfg.reporting_threshold_aed
    start = rng.uniform(5, w.cfg.days - 15)
    kw = dict(label=1, scheme_id=scheme_id, typology=t, owner=SCHEME)
    if t == "structuring":
        acc = w.new_account(rng, persona=spec.get("cover_persona", "sme_owner"),
                            age_days=spec["account_age_days"], mule=True)
        n = spec["n_splits"]
        for i in range(n):
            amt = T * rng.uniform(spec["split_lo"], spec["split_hi"])
            w.add_tx(start + i * spec["gap_days"] + rng.uniform(0, 0.3), acc, acc, amt, "CASH_DEPOSIT", **kw)
        total = n * T * (spec["split_lo"] + spec["split_hi"]) / 2
        w.add_tx(start + n * spec["gap_days"] + 1, acc, EXTERNAL, total * 0.95, spec["exit_channel"], **kw)
        return [acc]
    if t == "mule_fan_in_out":
        def mule():
            if rng.random() < spec.get("recruited_share", 0.0):   # recruited existing customer
                return w.new_account(rng, persona=rng.choice(["salaried_expat", "student"]),
                                     age_days=int(rng.integers(365, 3000)), mule=True)
            return w.new_account(rng, age_days=spec["account_age_days"], mule=True)
        collectors = [mule() for _ in range(spec["n_mules"])]
        hubs = [w.new_account(rng, persona=spec["cover_persona"], age_days=spec["account_age_days"], mule=True)
                if "cover_persona" in spec else mule() for _ in range(int(spec.get("n_hubs", 1)))]
        layers = [[mule() for _ in hubs] for _ in range(int(spec.get("n_layers", 0)))]
        per = spec["deposits_per_mule"] * spec["deposit_aed"]
        for i, c in enumerate(collectors):
            for _ in range(spec["deposits_per_mule"]):
                w.add_tx(start + rng.uniform(0, 3), EXTERNAL, c, spec["deposit_aed"] * rng.uniform(0.7, 1.3), "AANI", **kw)
            w.add_tx(start + 3 + rng.uniform(0, spec["hop_delay_days"]), c, hubs[i % len(hubs)], per * 0.9, "AANI", **kw)
        hub_amt = per * 0.9 * len(collectors) / len(hubs)
        cur, t_cur = hubs, start + 4 + spec["hop_delay_days"]
        for layer in layers:
            for a, b in zip(cur, layer):
                w.add_tx(t_cur + rng.uniform(0, spec["hop_delay_days"]), a, b, hub_amt * 0.97, "UAEFTS", **kw)
            cur, t_cur, hub_amt = layer, t_cur + spec["hop_delay_days"] + 0.5, hub_amt * 0.97
        for a in cur:
            w.add_tx(t_cur + rng.uniform(0, 1), a, EXTERNAL, hub_amt * 0.95, spec["exit_channel"], **kw)
        return collectors + hubs + [a for l in layers for a in l]
    if t == "rapid_pass_through":
        acc = w.new_account(rng, persona=spec.get("cover_persona", "salaried_expat"),
                            age_days=spec["account_age_days"], mule=True)
        for k in range(spec["n_cycles"]):
            t0 = start + k * 2.5
            amt = spec["amount_aed"] * rng.uniform(0.8, 1.2)
            w.add_tx(t0, EXTERNAL, acc, amt, "UAEFTS", **kw)
            w.add_tx(t0 + spec["hold_hours"] / 24, acc, EXTERNAL, amt * 0.97, spec["exit_channel"], **kw)
        return [acc]
    if t == "app_scam":
        victims = w.accounts[(w.accounts.is_mule == 0)].sample(spec["n_victims"], random_state=int(rng.integers(1e9))).account_id
        mule = w.new_account(rng, persona=spec.get("cover_persona", "student"), age_days=spec["account_age_days"], mule=True)
        for v in victims:
            w.add_tx(start + rng.uniform(0, 5), int(v), mule, spec["amount_aed"] * rng.uniform(0.7, 1.3), "AANI",
                     new_device=spec["new_device"], new_payee=True, **kw)
        w.add_tx(start + 5 + spec["hold_hours"] / 24, mule, EXTERNAL,
                 spec["n_victims"] * spec["amount_aed"] * 0.9, spec["exit_channel"], **kw)
        return [mule]
    raise ValueError(t)


def scheme_value_aed(spec: dict, cfg: SimConfig) -> float:
    t = spec["typology"]
    if t == "structuring":
        return spec["n_splits"] * cfg.reporting_threshold_aed * (spec["split_lo"] + spec["split_hi"]) / 2
    if t == "mule_fan_in_out":
        return spec["n_mules"] * spec["deposits_per_mule"] * spec["deposit_aed"]
    if t == "rapid_pass_through":
        return spec["n_cycles"] * spec["amount_aed"]
    if t == "app_scam":
        return spec["n_victims"] * spec["amount_aed"]
    raise ValueError(t)
