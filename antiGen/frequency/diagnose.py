"""Clade-level check of a frequency fit against the data (NOTES s203).

Clades are the genotypes whose subtree holds >= `min_frac` of all placed sequences; each
genotype belongs to its deepest such ancestor (the root's clade is "other"). Observed and
predicted clade shares are compared per quarter, with predicted shares weighted by each
week's sample count, so both are averages over the same sequences.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def clade_assignment(parent, n_tips, min_frac=0.02):
    G = len(parent)
    sub = n_tips.astype(float).copy()
    for g in range(G - 1, 0, -1):
        sub[parent[g]] += sub[g]
    total = sub[0]
    is_clade = sub >= min_frac * total
    is_clade[0] = True
    clade = np.zeros(G, dtype=np.int64)
    for g in range(1, G):
        clade[g] = g if is_clade[g] else clade[parent[g]]
    return clade, np.flatnonzero(is_clade)


def quarterly_table(LX, counts, n_week, clade, clades, origin, min_n=50):
    """LX (T, G) log shares; counts (G, T) sparse. Rows: quarter x clade."""
    T = LX.shape[0]
    X = np.exp(LX)
    weeks = pd.to_datetime(origin) + pd.to_timedelta(7 * np.arange(T), unit="D")
    q = weeks.to_period("Q")
    idx = {c: i for i, c in enumerate(clades)}
    col = np.array([idx[c] for c in clade])
    K = len(clades)
    pred_w = np.zeros((T, K))
    np.add.at(pred_w, (slice(None), col), X) if False else None
    for k in range(K):
        pred_w[:, k] = X[:, col == k].sum(1)
    C = counts.tocsr()
    obs_w = np.zeros((T, K))
    Cc = C.tocoo()
    np.add.at(obs_w, (Cc.col, col[Cc.row]), Cc.data)
    rows = []
    for quarter in pd.unique(q):
        m = np.asarray(q == quarter)
        n = n_week[:T][m].sum()
        if n < min_n:
            continue
        obs = obs_w[m].sum(0) / n
        pred = (pred_w[m] * n_week[:T][m, None]).sum(0) / n
        for k in range(K):
            rows.append((str(quarter), int(clades[k]), int(n), obs[k], pred[k]))
    return pd.DataFrame(rows, columns=["quarter", "clade", "n", "obs", "pred"])


def summary(tab):
    """Mean absolute error and correlation of clade shares across quarters."""
    err = (tab.obs - tab.pred).abs()
    per_q = tab.assign(err=err).groupby("quarter").err.sum() / 2  # total variation distance
    return {"mean_TV": float(per_q.mean()), "median_TV": float(per_q.median()),
            "max_TV": float(per_q.max()), "corr": float(np.corrcoef(tab.obs, tab.pred)[0, 1])}
