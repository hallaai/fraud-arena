"""Experiment 2b: why does GraphSAGE gain on structuring? Ablations.

Same 5 worlds and schemes as Experiment 2. Models:
    gbt_node     gradient boosting on 15 account features (reference)
    mlp          the same DirSAGE network with the graph removed (no edges): model class only
    sage_rewired DirSAGE on a randomly rewired graph (each account keeps its number of
                 counterparties, but who they are is shuffled): degree kept, structure destroyed
    sage_real    DirSAGE on the real graph (= sage2 in Experiment 2)

If mlp ~ sage_real, the gain is the neural model class, not the graph.
Also logs, for every adaptive structuring scheme, which models caught it and its parameters.

Run: python -m arena.exp2_ablation --seeds 5  ->  results/exp2/ablation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from arena.exp2 import TRAIN_T, build, evaluate, train_gbt, train_sage
from arena.features import NODE_FEATURES

ALERT = 0.01


def rewire(edges: pd.DataFrame, rng) -> pd.DataFrame:
    e = edges.copy()
    e.iloc[:, 1] = rng.permutation(e.iloc[:, 1].to_numpy())
    return e[e.iloc[:, 0] != e.iloc[:, 1]].drop_duplicates()


def caught_flags(D, score, set_name):
    thr = np.quantile(score.loc[D["split"]["calib_norm"]], 1 - ALERT)
    return [bool(score.loc[a].max() > thr) for n, _, a in D["schemes"] if n == set_name]


def run_seed(seed, n_accounts):
    D = build(seed, n_accounts)
    pos_ids = [x for n, _, a in D["schemes"] if n == "train" for x in a]
    train_idx = np.r_[D["split"]["train_norm"], pos_ids]
    y = np.r_[np.zeros(len(D["split"]["train_norm"])), np.ones(len(pos_ids))]
    scores = {"gbt_node": train_gbt(D, NODE_FEATURES, train_idx, y)}
    empty = D["in_e"].iloc[0:0]
    scores["mlp"] = train_sage({**D, "in_e": empty, "out_e": D["out_e"].iloc[0:0]}, 2, seed, train_idx, y)
    rng = np.random.default_rng(seed + 999)
    scores["sage_rewired"] = train_sage({**D, "in_e": rewire(D["in_e"], rng), "out_e": rewire(D["out_e"], rng)}, 2, seed, train_idx, y)
    scores["sage_real"] = train_sage(D, 2, seed, train_idx, y)
    res = {m: evaluate(D, s) for m, s in scores.items()}
    # per-scheme detail for adaptive structuring + the features the models saw
    adaptive = [(s, a) for n, s, a in D["schemes"] if n == "adaptive"]
    flags = {m: caught_flags(D, s, "adaptive") for m, s in scores.items()}
    detail = []
    for i, (s, a) in enumerate(adaptive):
        if s["typology"] != "structuring":
            continue
        f = D["F"].loc[a[0], NODE_FEATURES].to_dict()
        detail.append({"seed": seed, **{f"caught_{m}": flags[m][i] for m in scores},
                       **{k: s.get(k) for k in ["n_splits", "split_lo", "split_hi", "gap_days", "cover_level",
                                                 "cover_persona", "account_age_days", "link_to_real", "exit_channel"]},
                       **{f"f_{k}": float(v) for k, v in f.items()}})
    # training-set feature ranges for structuring (what the models were taught)
    tr = [a[0] for n, s, a in D["schemes"] if n == "train" and s["typology"] == "structuring"]
    train_struct = D["F"].loc[tr, NODE_FEATURES].describe().loc[["min", "50%", "max"]].to_dict()
    print(f"seed {seed}: " + " | ".join(f"{m}: adaptive={r['adaptive']['recall']:.3f} structuring={r['adaptive']['per_typology']['structuring']:.2f}"
                                      for m, r in res.items()), flush=True)
    return {"seed": seed, "results": res, "detail": detail, "train_structuring_ranges": train_struct}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-accounts", type=int, default=6000)
    a = ap.parse_args()
    torch.set_num_threads(2)
    runs = [run_seed(100 + s, a.n_accounts) for s in range(a.seeds)]
    Path("results/exp2").mkdir(parents=True, exist_ok=True)
    Path("results/exp2/ablation.json").write_text(json.dumps(runs, indent=1, default=str))
