"""Account-level behavioural features (the 'blue' input)."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "n_in", "n_out", "sum_in", "sum_out", "out_in_ratio", "pass_through_24h",
    "near_threshold_share", "n_cash_deposits", "risky_exit_share", "distinct_senders",
    "distinct_receivers", "new_payee_in_share", "max_over_median", "account_age_days",
    "salary_share_in",
]


def account_features(tx: pd.DataFrame, accounts: pd.DataFrame, threshold: float) -> pd.DataFrame:
    tx = tx.copy()
    cash = tx[tx.channel == "CASH_DEPOSIT"]
    inc = pd.concat([tx[(tx.dst >= 0) & (tx.channel != "CASH_DEPOSIT")].rename(columns={"dst": "acc"}),
                     cash.rename(columns={"dst": "acc"})])
    out = tx[(tx.src >= 0) & (tx.channel != "CASH_DEPOSIT")].rename(columns={"src": "acc"})

    f = pd.DataFrame(index=accounts.account_id.astype(int))
    g_in, g_out = inc.groupby("acc"), out.groupby("acc")
    f["n_in"] = g_in.size()
    f["n_out"] = g_out.size()
    f["sum_in"] = g_in.amount_aed.sum()
    f["sum_out"] = g_out.amount_aed.sum()
    f = f.fillna(0)
    f["out_in_ratio"] = f.sum_out / (f.sum_in + 1)
    f["near_threshold_share"] = inc.assign(n=inc.amount_aed.between(0.75 * threshold, threshold))\
        .groupby("acc").n.mean()
    f["n_cash_deposits"] = cash.groupby("dst").size()
    risky = out.channel.isin(["VA_RAMP", "EXCHANGE_HOUSE", "SWIFT"])
    f["risky_exit_share"] = out.assign(r=risky * out.amount_aed).groupby("acc").r.sum() / (f.sum_out + 1)
    f["distinct_senders"] = inc[inc.src >= 0].groupby("acc").src.nunique()
    f["distinct_receivers"] = out[out.dst >= 0].groupby("acc").dst.nunique()
    f["new_payee_in_share"] = inc.groupby("acc").new_payee.mean()
    med = pd.concat([inc[["acc", "amount_aed"]], out[["acc", "amount_aed"]]]).groupby("acc").amount_aed
    f["max_over_median"] = med.max() / (med.median() + 1)
    f["account_age_days"] = accounts.set_index("account_id").account_age_days.astype(float)
    f["salary_share_in"] = inc.assign(s=(inc.channel == "WPS_SALARY") * inc.amount_aed)\
        .groupby("acc").s.sum() / (f.sum_in + 1)

    # money that leaves within 24h of arriving (vectorised per account via merge_asof)
    a = inc[["acc", "ts", "amount_aed"]].sort_values("ts")
    b = out[["acc", "ts", "amount_aed"]].sort_values("ts").rename(columns={"amount_aed": "out_amt", "ts": "ts_out"})
    m = pd.merge_asof(b, a.rename(columns={"ts": "ts_in"}), left_on="ts_out", right_on="ts_in", by="acc",
                      direction="backward", tolerance=1.0)
    f["pass_through_24h"] = m.dropna(subset=["ts_in"]).groupby("acc").out_amt.sum() / (f.sum_out + 1)
    return f[FEATURES].fillna(0).astype(float)
