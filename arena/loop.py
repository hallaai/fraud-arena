"""Experiment 0: red-vs-blue self-play on the synthetic UAE bank.

Run:  python -m arena.loop --rounds 4 --out results/exp0
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from arena.features import FEATURES, account_features
from arena.red import EvolutionaryRed, random_spec, textbook, MIN_VALUE_AED
from sim.uae_sim import SimConfig, build_world, execute_attack, scheme_value_aed, World

ALERT_RATE = 0.01          # alert budget: 1% of normal accounts
TRAIN_TYPOLOGIES = ["structuring", "mule_fan_in_out", "rapid_pass_through"]
HELD_OUT = "app_scam"      # never shown to blue or red: generalisation probe


def scheme_features(base: World, spec: dict, rng) -> pd.DataFrame:
    """Execute a scheme in an empty scratch world and featurise only its accounts."""
    w = World(base.cfg, base.accounts.iloc[:300].copy(), [], 0, base._next_acc)
    accs = execute_attack(w, spec, 0, rng)
    f = account_features(w.frame(), w.accounts, base.cfg.reporting_threshold_aed)
    return f.loc[accs]


def normal_features(base: World, n: int, rng) -> pd.DataFrame:
    """Featurise n ordinary customers through the *same* isolated pipeline as schemes."""
    from sim.uae_sim import simulate_background
    sample = base.accounts.sample(n, random_state=int(rng.integers(1e9)))
    w = World(base.cfg, base.accounts.iloc[:300].copy(), [], 0, base._next_acc)
    ids = w.accounts.account_id.to_numpy()
    accs = []
    for _, row in sample.iterrows():
        a = w.new_account(rng, persona=row.persona, age_days=row.account_age_days)
        simulate_background(w, a, row.persona, rng, ids)
        accs.append(a)
    f = account_features(w.frame(), w.accounts, base.cfg.reporting_threshold_aed)
    return f.loc[accs]


class Blue:
    def __init__(self):
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0)

    def fit(self, X_normal, X_attack, X_calib=None):
        X = pd.concat([X_normal, X_attack])
        y = np.r_[np.zeros(len(X_normal)), np.ones(len(X_attack))]
        w = np.r_[np.ones(len(X_normal)), np.full(len(X_attack), len(X_normal) / max(len(X_attack), 1) * 0.2)]
        self.model.fit(X[FEATURES], y, sample_weight=w)
        self.thr = np.quantile(self.score(X_calib if X_calib is not None else X_normal), 1 - ALERT_RATE)
        return self

    def score(self, X):
        return self.model.predict_proba(X[FEATURES])[:, 1]

    def caught(self, Xs):
        return bool((self.score(Xs) > self.thr).any())


def rules_caught(Xs, threshold_share=0.5) -> bool:
    """Static rules baseline, like a typical legacy monitoring scenario set."""
    r = (Xs.near_threshold_share >= threshold_share) & (Xs.n_cash_deposits >= 3)
    r |= (Xs.pass_through_24h >= 0.8) & (Xs.sum_out >= 50_000)
    r |= (Xs.distinct_senders >= 5) & (Xs.account_age_days <= 60)
    return bool(r.any())


def evaluate(blue, world, specs, rng):
    hit = val = val_hit = 0
    rule_hit = 0
    for s in specs:
        Xs = scheme_features(world, s, rng)
        c = blue.caught(Xs)
        v = scheme_value_aed(s, world.cfg)
        hit += c
        rule_hit += rules_caught(Xs)
        val += v
        val_hit += v * c
    n = len(specs)
    return dict(recall=hit / n, value_recall=val_hit / val, rules_recall=rule_hit / n)


def main(rounds=4, out="results/exp0", n_accounts=6000, seed=7):
    rng = np.random.default_rng(seed)
    cfg = SimConfig(n_accounts=n_accounts, seed=seed)
    world = build_world(cfg)
    tx = world.frame()
    X_normal = normal_features(world, n_accounts, rng)          # train
    X_normal_test = normal_features(world, n_accounts // 2, rng)  # fresh customers for the alert threshold
    print(f"world: {len(world.accounts)} accounts, {len(tx):,} transactions")

    # round 0 knowledge: textbook versions of the training typologies
    seen = [textbook(t) for t in TRAIN_TYPOLOGIES for _ in range(15)]
    X_attack = pd.concat([scheme_features(world, s, rng) for s in seen])
    blue = Blue().fit(X_normal, X_attack, X_normal_test)

    red = EvolutionaryRed(TRAIN_TYPOLOGIES, rng)
    heldout_specs = [random_spec(HELD_OUT, rng) for _ in range(60)]
    random_specs = [random_spec(t, rng) for t in TRAIN_TYPOLOGIES for _ in range(30)]
    log = []

    for r in range(rounds + 1):
        def fitness(spec, blue=blue):
            v = scheme_value_aed(spec, cfg)
            if v < MIN_VALUE_AED:
                return 0.0
            return 0.0 if blue.caught(scheme_features(world, spec, rng)) else v

        pool = red.evolve(fitness, generations=3)
        novel = [s for t in TRAIN_TYPOLOGIES for s in pool[t] if scheme_value_aed(s, cfg) >= MIN_VALUE_AED]
        row = dict(round=r,
                   novel=evaluate(blue, world, novel, rng),
                   random=evaluate(blue, world, random_specs, rng),
                   heldout_app_scam=evaluate(blue, world, heldout_specs, rng),
                   per_typology={t: evaluate(blue, world, [s for s in novel if s["typology"] == t], rng)["recall"]
                                 for t in TRAIN_TYPOLOGIES})
        log.append(row)
        print(json.dumps(row))
        # blue learns from what red just did (fresh executions)
        X_attack = pd.concat([X_attack] + [scheme_features(world, s, rng) for s in novel])
        blue = Blue().fit(X_normal, X_attack, X_normal_test)

    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    (outp / "log.json").write_text(json.dumps(log, indent=2))
    art = Path("/tmp/fraud_arena_artifacts")  # attack pools stay out of git (docs/safety.md)
    art.mkdir(parents=True, exist_ok=True)
    (art / "exp0_final_red_pool.json").write_text(json.dumps(red.pool, indent=2, default=str))
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out", default="results/exp0")
    ap.add_argument("--n-accounts", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    main(a.rounds, a.out, a.n_accounts, a.seed)
