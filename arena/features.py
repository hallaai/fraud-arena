"""Behavioural features for the blue stack.

Node features: per-account behaviour (v0).
Graph features: 1-hop GraphSAGE-style mean/max aggregation of counterparties'
node features. A learned GNN (PyG) is the next step; fixed aggregation +
gradient boosting is the honest, cheap baseline for it.

Ownership rule: a transaction counts towards an account if that account
generated it (its own background behaviour) or if it is a scheme transaction.
This makes featurisation identical for an account simulated alone or inside
the full world, which removes the leak found in Experiment 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sim.uae_sim import SCHEME

NODE_FEATURES = [
    "n_in", "n_out", "sum_in", "sum_out", "out_in_ratio", "pass_through_24h",
    "near_threshold_share", "n_cash_deposits", "risky_exit_share", "distinct_senders",
    "distinct_receivers", "new_payee_in_share", "max_over_median", "account_age_days",
    "salary_share_in",
]
FEATURES = NODE_FEATURES  # backward compatibility
_AGG = ["account_age_days", "pass_through_24h", "risky_exit_share", "out_in_ratio", "salary_share_in",
        "distinct_senders", "n_in"]
GRAPH_FEATURES = (["nbr_count", "nbr_young_share"] + [f"nbr_mean_{c}" for c in _AGG] +
                  ["nbr_max_pass_through_24h", "nbr_min_account_age_days", "two_hop_senders"])


def _counted(tx: pd.DataFrame, side: str) -> pd.DataFrame:
    return tx[(tx[side] >= 0) & ((tx.owner == tx[side]) | (tx.owner == SCHEME))]


def account_features(tx: pd.DataFrame, accounts: pd.DataFrame, threshold: float, only=None) -> pd.DataFrame:
    cash_all = tx[tx.channel == "CASH_DEPOSIT"]
    inc_all = _counted(tx, "dst")
    out_all = _counted(tx, "src")
    inc = inc_all.rename(columns={"dst": "acc"})
    cash = cash_all.rename(columns={"dst": "acc"})
    inc = pd.concat([inc[inc.channel != "CASH_DEPOSIT"], cash[(cash.owner == cash.acc) | (cash.owner == SCHEME)]])
    out = out_all[out_all.channel != "CASH_DEPOSIT"].rename(columns={"src": "acc"})

    idx = pd.Index(only if only is not None else accounts.account_id.astype(int), name="acc")
    f = pd.DataFrame(index=idx)
    g_in, g_out = inc.groupby("acc"), out.groupby("acc")
    f["n_in"] = g_in.size()
    f["n_out"] = g_out.size()
    f["sum_in"] = g_in.amount_aed.sum()
    f["sum_out"] = g_out.amount_aed.sum()
    f = f.fillna(0)
    f["out_in_ratio"] = f.sum_out / (f.sum_in + 1)
    f["near_threshold_share"] = inc.assign(n=inc.amount_aed.between(0.75 * threshold, threshold)).groupby("acc").n.mean()
    f["n_cash_deposits"] = inc[inc.channel == "CASH_DEPOSIT"].groupby("acc").size()
    risky = out.channel.isin(["VA_RAMP", "EXCHANGE_HOUSE", "SWIFT"])
    f["risky_exit_share"] = out.assign(r=risky * out.amount_aed).groupby("acc").r.sum() / (f.sum_out + 1)
    f["distinct_senders"] = inc[inc.src >= 0].groupby("acc").src.nunique()
    f["distinct_receivers"] = out[out.dst >= 0].groupby("acc").dst.nunique()
    f["new_payee_in_share"] = inc.groupby("acc").new_payee.mean()
    med = pd.concat([inc[["acc", "amount_aed"]], out[["acc", "amount_aed"]]]).groupby("acc").amount_aed
    f["max_over_median"] = med.max() / (med.median() + 1)
    f["account_age_days"] = accounts.set_index("account_id").account_age_days.astype(float).reindex(idx)
    f["salary_share_in"] = inc.assign(s=(inc.channel == "WPS_SALARY") * inc.amount_aed).groupby("acc").s.sum() / (f.sum_in + 1)
    a = inc[["acc", "ts", "amount_aed"]].sort_values("ts")
    b = out[["acc", "ts", "amount_aed"]].sort_values("ts").rename(columns={"amount_aed": "out_amt", "ts": "ts_out"})
    m = pd.merge_asof(b, a.rename(columns={"ts": "ts_in"}), left_on="ts_out", right_on="ts_in", by="acc",
                      direction="backward", tolerance=1.0)
    f["pass_through_24h"] = m.dropna(subset=["ts_in"]).groupby("acc").out_amt.sum() / (f.sum_out + 1)
    return f[NODE_FEATURES].fillna(0).astype(float)


def edges(tx: pd.DataFrame) -> pd.DataFrame:
    """Undirected account-account edges, each listed once per endpoint that counts it."""
    internal = tx[(tx.src >= 0) & (tx.dst >= 0) & (tx.src != tx.dst)]
    a = internal[(internal.owner == internal.src) | (internal.owner == SCHEME)][["src", "dst"]]
    b = internal[(internal.owner == internal.dst) | (internal.owner == SCHEME)][["dst", "src"]]
    e = pd.concat([a.set_axis(["acc", "nbr"], axis=1), b.set_axis(["acc", "nbr"], axis=1)]).drop_duplicates()
    senders = pd.concat([internal[(internal.owner == internal.dst) | (internal.owner == SCHEME)][["dst", "src"]]
                         .set_axis(["acc", "nbr"], axis=1)]).drop_duplicates()
    return e, senders


def graph_features(tx: pd.DataFrame, node_X: pd.DataFrame, accounts_of_interest) -> pd.DataFrame:
    e, senders = edges(tx)
    e = e[e.acc.isin(accounts_of_interest) & e.nbr.isin(node_X.index)]
    nx = node_X[_AGG].copy()
    nx["young"] = (nx.account_age_days <= 90).astype(float)
    j = e.join(nx, on="nbr")
    g = j.groupby("acc")
    out = pd.DataFrame(index=pd.Index(accounts_of_interest, name="acc"))
    out["nbr_count"] = g.size()
    out["nbr_young_share"] = g.young.mean()
    for c in _AGG:
        out[f"nbr_mean_{c}"] = g[c].mean()
    out["nbr_max_pass_through_24h"] = g.pass_through_24h.max()
    out["nbr_min_account_age_days"] = g.account_age_days.min()
    s = senders[senders.acc.isin(accounts_of_interest) & senders.nbr.isin(node_X.index)].join(nx[["distinct_senders"]], on="nbr")
    out["two_hop_senders"] = s.groupby("acc").distinct_senders.sum()
    out = out.fillna(0)
    out.loc[out.nbr_count == 0, "nbr_min_account_age_days"] = -1
    return out[GRAPH_FEATURES].astype(float)
