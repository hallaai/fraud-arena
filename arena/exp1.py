"""Experiment 1: stronger red (score-guided + network camouflage) vs graph-aware blue.

2x2 design:
    red  v0 = Experiment-0 attacker: binary feedback (caught / not caught), no network camouflage
    red  v1 = adaptive attacker: sees the detector's risk score and climbs down it, and can use
              recruited older mules, extra hubs, layering hops and links to real customers
    blue node  = gradient boosting on 15 per-account features
    blue graph = node features + 1-hop GraphSAGE-style aggregation of counterparties (13 features)

Run one arm:   python -m arena.exp1 --red v1 --blue graph --out results/exp1
Then:          python -m arena.exp1_report --out results/exp1
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from arena.features import GRAPH_FEATURES, NODE_FEATURES, account_features, graph_features
from arena.red import MIN_VALUE_AED, EvolutionaryRed, random_spec, textbook
from sim.uae_sim import SimConfig, World, build_world, execute_attack, scheme_value_aed

ALERT_RATE = 0.01
TRAIN_TYPOLOGIES = ["structuring", "mule_fan_in_out", "rapid_pass_through"]
HELD_OUT = "app_scam"
ARTIFACTS = Path("/tmp/fraud_arena_artifacts")  # attack pools + models: kept out of git on purpose


class Env:
    def __init__(self, n_accounts: int, seed: int):
        self.cfg = SimConfig(n_accounts=n_accounts, seed=seed)
        self.world = build_world(self.cfg)
        tx = self.world.frame()
        ids = self.world.accounts.account_id.astype(int).to_numpy()
        self.X0 = account_features(tx, self.world.accounts, self.cfg.reporting_threshold_aed)
        self.G0 = graph_features(tx, self.X0, ids)
        self.normal = self.X0.join(self.G0)
        rng = np.random.default_rng(seed + 1)
        perm = rng.permutation(len(ids))
        cut = int(0.7 * len(ids))
        self.train_ids, self.calib_ids = ids[perm[:cut]], ids[perm[cut:]]
        self.n_tx = len(tx)

    def scheme(self, spec: dict, rng) -> pd.DataFrame:
        base = self.world
        w = World(self.cfg, base.accounts.copy(), [], 0, base._next_acc)
        accs = execute_attack(w, spec, 0, rng)
        txs = w.frame()
        Xs = account_features(txs, w.accounts, self.cfg.reporting_threshold_aed, only=accs)
        Gs = graph_features(txs, pd.concat([self.X0, Xs]), accs)
        return Xs.join(Gs)


class Blue:
    def __init__(self, mode: str):
        self.cols = NODE_FEATURES + (GRAPH_FEATURES if mode == "graph" else [])
        self.model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, random_state=0)

    def fit(self, env: Env, X_attack: pd.DataFrame):
        Xn = env.normal.loc[env.train_ids]
        X = pd.concat([Xn, X_attack])
        y = np.r_[np.zeros(len(Xn)), np.ones(len(X_attack))]
        w = np.r_[np.ones(len(Xn)), np.full(len(X_attack), 0.2 * len(Xn) / max(len(X_attack), 1))]
        self.model.fit(X[self.cols], y, sample_weight=w)
        self.thr = float(np.quantile(self.score(env.normal.loc[env.calib_ids]), 1 - ALERT_RATE))
        return self

    def score(self, X):
        return self.model.predict_proba(X[self.cols])[:, 1]

    def max_score(self, Xs) -> float:
        return float(self.score(Xs).max())

    def caught(self, Xs) -> bool:
        return self.max_score(Xs) > self.thr


def evaluate(blue: Blue, env: Env, specs, rng) -> dict:
    hit = val = val_hit = 0.0
    for s in specs:
        c = blue.caught(env.scheme(s, rng))
        v = scheme_value_aed(s, env.cfg)
        hit += c
        val += v
        val_hit += v * c
    return {"recall": hit / max(len(specs), 1), "value_recall": val_hit / max(val, 1)}


def run_arm(red_mode: str, blue_mode: str, rounds: int, n_accounts: int, seed: int, out: Path):
    rng = np.random.default_rng(seed)
    env = Env(n_accounts, seed)
    print(f"[{red_mode}/{blue_mode}] world: {n_accounts} customers, {env.n_tx:,} tx", flush=True)
    X_attack = pd.concat([env.scheme(textbook(t), rng) for t in TRAIN_TYPOLOGIES for _ in range(15)])
    blue = Blue(blue_mode).fit(env, X_attack)
    red = EvolutionaryRed(TRAIN_TYPOLOGIES, rng, pop=24, elite=6, network=(red_mode == "v1"))

    # shared, fixed probe sets (full search space) so every arm is measured on the same schemes
    prng = np.random.default_rng(12345)
    heldout = [random_spec(HELD_OUT, prng) for _ in range(60)]
    randoms = [random_spec(t, prng) for t in TRAIN_TYPOLOGIES for _ in range(30)]

    def logit(p):
        p = min(max(p, 1e-9), 1 - 1e-9)
        return float(np.log(p / (1 - p)))

    log = []
    for r in range(rounds + 1):
        def fitness(spec, blue=blue):
            v = scheme_value_aed(spec, env.cfg)
            if v < MIN_VALUE_AED:
                return -1e12
            s = blue.max_score(env.scheme(spec, rng))
            if s <= blue.thr:
                return v
            # v0 only learns caught / not caught; v1 also sees how far it is from the threshold
            return -1e6 if red_mode == "v0" else -100.0 - logit(s)

        pool = red.evolve(fitness, generations=4)
        novel = [s for t in TRAIN_TYPOLOGIES for s in pool[t] if scheme_value_aed(s, env.cfg) >= MIN_VALUE_AED]
        row = {"round": r, "red_evolved": evaluate(blue, env, novel, rng),
               "random_full_space": evaluate(blue, env, randoms, rng),
               "heldout_app_scam": evaluate(blue, env, heldout, rng),
               "per_typology": {t: evaluate(blue, env, [s for s in novel if s["typology"] == t], rng)["recall"]
                                for t in TRAIN_TYPOLOGIES}}
        log.append(row)
        print(f"[{red_mode}/{blue_mode}] " + json.dumps(row), flush=True)
        X_attack = pd.concat([X_attack] + [env.scheme(s, rng) for s in novel])
        blue = Blue(blue_mode).fit(env, X_attack)

    out.mkdir(parents=True, exist_ok=True)
    (out / f"log_{red_mode}_{blue_mode}.json").write_text(json.dumps(log, indent=2))
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS / f"arm_{red_mode}_{blue_mode}.pkl", "wb") as f:
        pickle.dump({"blue": blue, "pool": red.pool}, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--red", choices=["v0", "v1"], required=True)
    ap.add_argument("--blue", choices=["node", "graph"], required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--n-accounts", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/exp1")
    a = ap.parse_args()
    run_arm(a.red, a.blue, a.rounds, a.n_accounts, a.seed, Path(a.out))
