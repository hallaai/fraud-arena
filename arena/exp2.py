"""Experiment 2: does a learned graph neural network beat gradient boosting?

All schemes are injected into ONE shared synthetic UAE bank, so mule networks,
victims and recruited accounts are genuinely connected to real customers.
Scheme-level split: the model never sees the labels of test schemes.
Training uses only known, naive typologies (no camouflage); tests are camouflaged or adaptive.

Models (same nodes, same 1% alert budget):
    gbt_node   gradient boosting, 15 per-account features
    gbt_agg1   + 13 fixed 1-hop counterparty aggregates (Experiment 1 'graph')
    sage2      learned directed GraphSAGE, 2 hops (separate weights for senders/receivers)
    sage3      same, 3 hops

Test sets (per seed):
    random      random schemes over the full search space (3 training typologies)
    adaptive    the final adaptive (v1) attacker pools from Experiment 1, evolved against boosting
    netcam      mule networks with maximal camouflage: layering, several hubs, recruited
                older accounts, links to real customers, everyday cover activity
    app_scam    held-out typology, never in training

Run: python -m arena.exp2 --seeds 5   ->  results/exp2/
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import __main__
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from arena.exp1 import ARTIFACTS, Blue
from arena.features import GRAPH_FEATURES, NODE_FEATURES, account_features, graph_features
from arena.red import MIN_VALUE_AED, naive, random_spec, textbook, _fix
from sim.uae_sim import SCHEME, SimConfig, build_world, execute_attack, scheme_value_aed

__main__.Blue = Blue  # Experiment-1 pools were pickled from `python -m arena.exp1`
TRAIN_T = ["structuring", "mule_fan_in_out", "rapid_pass_through"]
ALERT = 0.01
LOG_COLS = ["n_in", "n_out", "sum_in", "sum_out", "n_cash_deposits", "distinct_senders", "distinct_receivers",
            "max_over_median", "account_age_days"]


def netcam_spec(rng) -> dict:
    s = random_spec("mule_fan_in_out", rng)
    s.update(n_layers=int(rng.integers(2, 4)), n_hubs=int(rng.integers(2, 5)), recruited_share=float(rng.uniform(.7, 1)),
             link_to_real=int(rng.integers(6, 9)), cover_level=float(rng.uniform(.8, 1)), n_mules=int(rng.integers(6, 13)))
    return _fix(s)


def adaptive_pool() -> list[dict]:
    specs = []
    for arm in ["v1_node", "v1_graph"]:
        p = ARTIFACTS / f"arm_{arm}.pkl"
        if p.exists():
            specs += [s for pool in pickle.load(open(p, "rb"))["pool"].values() for s in pool]
    return specs


def build(seed: int, n_accounts: int):
    rng = np.random.default_rng(seed)
    cfg = SimConfig(n_accounts=n_accounts, seed=seed)
    w = build_world(cfg)
    normal_ids = w.accounts.account_id.astype(int).to_numpy()
    # Training = what a bank already knows: textbook typologies and naive variants without camouflage.
    sets = {"train": [textbook(t) for t in TRAIN_T for _ in range(10)] + [naive(random_spec(t, rng)) for t in TRAIN_T for _ in range(50)],
            "random": [random_spec(t, rng) for t in TRAIN_T for _ in range(30)],
            "adaptive": adaptive_pool(),
            "netcam": [netcam_spec(rng) for _ in range(60)],
            "app_scam": [random_spec("app_scam", rng) for _ in range(60)]}
    schemes = []  # (set, spec, accounts)
    sid = 0
    for name, specs in sets.items():
        for s in specs:
            if scheme_value_aed(s, cfg) < MIN_VALUE_AED:
                continue
            schemes.append((name, s, execute_attack(w, s, sid, rng)))
            sid += 1
    tx = w.frame()
    ids = w.accounts.account_id.astype(int).to_numpy()
    X = account_features(tx, w.accounts, cfg.reporting_threshold_aed)
    G = graph_features(tx, X, ids)
    F = X.join(G)
    # directed edges under the ownership rule
    it = tx[(tx.src >= 0) & (tx.dst >= 0) & (tx.src != tx.dst)]
    out_e = it[(it.owner == it.src) | (it.owner == SCHEME)][["src", "dst"]].drop_duplicates()   # src -> dst seen by src
    in_e = it[(it.owner == it.dst) | (it.owner == SCHEME)][["dst", "src"]].drop_duplicates()    # dst <- src seen by dst
    perm = rng.permutation(normal_ids)
    n = len(perm)
    split = {"train_norm": perm[: int(.6 * n)], "calib_norm": perm[int(.6 * n): int(.8 * n)], "test_norm": perm[int(.8 * n):]}
    return dict(cfg=cfg, F=F, out_e=out_e, in_e=in_e, schemes=schemes, split=split, n_tx=len(tx))


# ---------------- learned GNN ----------------
class DirSAGE(nn.Module):
    def __init__(self, d_in, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        dims = [d_in] + [hidden] * layers
        self.self_l = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.in_l = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(dims[:-1], dims[1:]))
        self.out_l = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(dims[:-1], dims[1:]))
        self.head = nn.Sequential(nn.Linear(hidden + d_in, 32), nn.ReLU(), nn.Linear(32, 1))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, A_in, A_out):
        h = x
        for s, i, o in zip(self.self_l, self.in_l, self.out_l):
            h = self.drop(torch.relu(s(h) + i(torch.sparse.mm(A_in, h)) + o(torch.sparse.mm(A_out, h))))
        return self.head(torch.cat([h, x], 1)).squeeze(1)   # skip connection keeps raw node signal


def mean_adj(edges: pd.DataFrame, index: pd.Index) -> torch.Tensor:
    pos = pd.Series(np.arange(len(index)), index=index)
    e = edges[edges.iloc[:, 0].isin(index) & edges.iloc[:, 1].isin(index)]
    r, c = pos[e.iloc[:, 0]].to_numpy(), pos[e.iloc[:, 1]].to_numpy()
    deg = np.bincount(r, minlength=len(index)).astype(np.float32)
    v = 1.0 / np.maximum(deg[r], 1)
    return torch.sparse_coo_tensor(np.vstack([r, c]), v.astype(np.float32), (len(index), len(index))).coalesce()


def prep_x(F: pd.DataFrame, cols, fit_idx):
    X = F[cols].copy()
    for c in LOG_COLS:
        if c in X:
            X[c] = np.log1p(X[c].clip(lower=0))
    mu, sd = X.loc[fit_idx].mean(), X.loc[fit_idx].std().replace(0, 1)
    return ((X - mu) / sd).clip(-8, 8).fillna(0)


def train_sage(D, layers, seed, train_idx, y_train, epochs=250):
    torch.manual_seed(seed)
    F = D["F"]
    X = torch.tensor(prep_x(F, NODE_FEATURES, D["split"]["train_norm"]).to_numpy(np.float32))
    A_in, A_out = mean_adj(D["in_e"], F.index), mean_adj(D["out_e"], F.index)
    pos = pd.Series(np.arange(len(F)), index=F.index)
    ti = torch.tensor(pos[train_idx].to_numpy())
    yt = torch.tensor(y_train, dtype=torch.float32)
    m = DirSAGE(X.shape[1], layers=layers)
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=1e-4)
    pw = torch.tensor((yt == 0).sum() / max((yt == 1).sum(), 1) * 0.2)
    loss_f = nn.BCEWithLogitsLoss(pos_weight=pw)
    for _ in range(epochs):
        m.train()
        opt.zero_grad()
        loss = loss_f(m(X, A_in, A_out)[ti], yt)
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        return pd.Series(m(X, A_in, A_out).numpy(), index=F.index)


def train_gbt(D, cols, train_idx, y_train):
    F = D["F"]
    w = np.where(y_train == 1, 0.2 * (y_train == 0).sum() / max((y_train == 1).sum(), 1), 1.0)
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, random_state=0).fit(F.loc[train_idx, cols], y_train, sample_weight=w)
    return pd.Series(m.predict_proba(F[cols])[:, 1], index=F.index)


def evaluate(D, score: pd.Series) -> dict:
    thr = np.quantile(score.loc[D["split"]["calib_norm"]], 1 - ALERT)
    out = {}
    for name in ["random", "adaptive", "netcam", "app_scam"]:
        sch = [(s, a) for n, s, a in D["schemes"] if n == name]
        if not sch:
            continue
        caught = np.array([score.loc[a].max() > thr for _, a in sch])
        val = np.array([scheme_value_aed(s, D["cfg"]) for s, _ in sch])
        acc = [x for _, a in sch for x in a]
        neg = D["split"]["test_norm"]
        ap = average_precision_score(np.r_[np.ones(len(acc)), np.zeros(len(neg))],
                                     np.r_[score.loc[acc].to_numpy(), score.loc[neg].to_numpy()])
        per_t = {}
        for t in sorted({s["typology"] for s, _ in sch}):
            mask = np.array([s["typology"] == t for s, _ in sch])
            per_t[t] = float(caught[mask].mean())
        out[name] = {"recall": float(caught.mean()), "value_recall": float((caught * val).sum() / val.sum()),
                     "ap": float(ap), "n": int(len(sch)), "per_typology": per_t}
    return out


def run_seed(seed, n_accounts):
    t0 = time.time()
    D = build(seed, n_accounts)
    train_sch = [a for n, _, a in D["schemes"] if n == "train"]
    pos_ids = [x for a in train_sch for x in a]
    train_idx = np.r_[D["split"]["train_norm"], pos_ids]
    y = np.r_[np.zeros(len(D["split"]["train_norm"])), np.ones(len(pos_ids))]
    res = {"seed": seed, "n_tx": D["n_tx"], "n_nodes": len(D["F"]), "n_schemes": len(D["schemes"])}
    res["gbt_node"] = evaluate(D, train_gbt(D, NODE_FEATURES, train_idx, y))
    res["gbt_agg1"] = evaluate(D, train_gbt(D, NODE_FEATURES + GRAPH_FEATURES, train_idx, y))
    res["sage2"] = evaluate(D, train_sage(D, 2, seed, train_idx, y))
    res["sage3"] = evaluate(D, train_sage(D, 3, seed, train_idx, y))
    print(f"seed {seed}: {res['n_nodes']} nodes, {res['n_tx']:,} tx, {res['n_schemes']} schemes, {time.time() - t0:.0f}s | " +
          " | ".join(f"{m}: " + " ".join(f"{k}={v['recall']:.2f}" for k, v in res[m].items()) for m in ["gbt_node", "gbt_agg1", "sage2", "sage3"]),
          flush=True)
    return res


def summarise(runs):
    models = ["gbt_node", "gbt_agg1", "sage2", "sage3"]
    tcrit = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}
    summ = {}
    for m in models:
        summ[m] = {}
        for ts in runs[0][m]:
            for metric in ["recall", "value_recall", "ap"]:
                v = np.array([r[m][ts][metric] for r in runs])
                ci = tcrit.get(len(v) - 1, 2.0) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
                summ[m].setdefault(ts, {})[metric] = {"mean": float(v.mean()), "ci95": float(ci)}
            typs = runs[0][m][ts]["per_typology"]
            summ[m][ts]["per_typology"] = {t: float(np.mean([r[m][ts]["per_typology"][t] for r in runs])) for t in typs}
    # paired differences vs gbt_node (same seed, same schemes)
    diffs = {}
    for m in models[1:]:
        for ts in runs[0][m]:
            d = np.array([r[m][ts]["recall"] - r["gbt_node"][ts]["recall"] for r in runs])
            ci = tcrit.get(len(d) - 1, 2.0) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
            diffs.setdefault(m, {})[ts] = {"mean": float(d.mean()), "ci95": float(ci)}
    return summ, diffs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-accounts", type=int, default=3000)
    ap.add_argument("--out", default="results/exp2")
    a = ap.parse_args()
    torch.set_num_threads(2)
    runs = [run_seed(100 + s, a.n_accounts) for s in range(a.seeds)]
    summ, diffs = summarise(runs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs.json").write_text(json.dumps(runs, indent=2))
    (out / "summary.json").write_text(json.dumps({"summary": summ, "paired_diff_vs_gbt_node": diffs}, indent=2))
    print(json.dumps(diffs, indent=1))
