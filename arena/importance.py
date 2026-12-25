"""Permutation importance of the final v1/graph defender (Experiment 1).

Eval set: held-out normal customers (calibration split) + fresh executions of the
final adaptive attack pool. Metric: average precision drop when a feature is shuffled.
Run: python -m arena.importance  ->  results/exp1/feature_importance.json
"""
import json
import pickle
from pathlib import Path

import __main__
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from arena.exp1 import ARTIFACTS, Blue, Env
from sim.uae_sim import scheme_value_aed

__main__.Blue = Blue


def main(n_accounts=3000, seed=7):
    env = Env(n_accounts, seed)
    arm = pickle.load(open(ARTIFACTS / "arm_v1_graph.pkl", "rb"))
    blue, rng = arm["blue"], np.random.default_rng(11)
    attacks = [env.scheme(s, rng) for pool in arm["pool"].values() for s in pool if scheme_value_aed(s, env.cfg) >= 1e5]
    Xa = pd.concat(attacks)
    Xn = env.normal.loc[env.calib_ids]
    X = pd.concat([Xn, Xa])[blue.cols]
    y = np.r_[np.zeros(len(Xn)), np.ones(len(Xa))]
    r = permutation_importance(blue.model, X, y, scoring="average_precision", n_repeats=5, random_state=0, n_jobs=1)
    imp = sorted(zip(blue.cols, r.importances_mean, r.importances_std), key=lambda t: -t[1])
    out = [{"feature": f, "ap_drop": round(float(m), 4), "std": round(float(s), 4)} for f, m, s in imp]
    Path("results/exp1/feature_importance.json").write_text(json.dumps(out, indent=2))
    for o in out[:12]:
        print(o)


if __name__ == "__main__":
    main()
