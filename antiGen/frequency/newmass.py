"""The calibrated clock for new-genotype mass (NOTES s220, s221).

pi(t), the share of sequences t weeks after a cutoff whose HA1 is absent from the 52-week
window, follows a clock pi(t) = 1 - exp(-lam (t + 0.5 + delta)). lam and delta are fitted by
binomial maximum likelihood to observed new-genotype shares at past monthly cutoffs, not
to the forecast score. `calibrated_clock` is leak-free: at cutoff week c it pools only
cutoffs c' with c' + H <= c, i.e. whose H following weeks had been observed by c.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize


def ha1_class_counts(S_ha1, C):
    """(n_classes, T) csc weekly counts per distinct HA1, from genotype counts C (G, T)."""
    _, cls = np.unique(S_ha1, axis=0, return_inverse=True)
    cls = np.asarray(cls).ravel()
    P = sp.csr_matrix((np.ones(len(cls)), (cls, np.arange(len(cls)))), shape=(cls.max() + 1, len(cls)))
    return (P @ sp.csr_matrix(C)).tocsc()


def new_share_curve(Kc, c, W=52, H=52):
    """(new (H,), n (H,)): sequences in weeks c..c+H-1 whose HA1 class had no sequence in
    [c - W, c), and all sequences, from class counts Kc (n_classes, T)."""
    win = np.asarray(Kc[:, c - W:c].sum(1)).ravel() > 0
    after = Kc[:, c:c + H]
    return np.asarray(after[~win].sum(0)).ravel().astype(float), np.asarray(after.sum(0)).ravel().astype(float)


def clock_share(lam, delta, H=52):
    t = np.arange(H) + 0.5
    return 1.0 - np.exp(-lam * (t + delta))


def fit_clock(curves, H=52):
    """Pooled binomial MLE of (lam per week, delta weeks) over a list of (new, n) curves."""
    t = np.arange(H) + 0.5

    def nll(x):
        lam, delta = np.exp(x[0]), x[1]
        p = np.clip(1 - np.exp(-lam * (t + delta)), 1e-12, 1 - 1e-12)
        return -sum((new * np.log(p) + (n - new) * np.log(1 - p)).sum() for new, n in curves)
    r = minimize(nll, [np.log(0.02), 4.0], bounds=[(np.log(1e-4), 0.0), (0.0, 52.0)], method="L-BFGS-B")
    return float(np.exp(r.x[0])), float(r.x[1])


def monthly_cutoffs(origin, T, first=dt.date(2014, 1, 1), W=52):
    """Week indices of the first of each month from `first`, with a full window before."""
    out, d = [], first
    while True:
        c = (d - origin).days // 7
        if c >= T:
            return out
        if c - W >= 0:
            out.append(c)
        d = dt.date(d.year + d.month // 12, d.month % 12 + 1, 1)


def calibrated_clock(Kc, origin, c, W=52, H=52, min_seqs=500):
    """Leak-free (lam, delta, n_cutoffs) for a forecast at cutoff week c."""
    T = Kc.shape[1]
    curves = []
    for c2 in monthly_cutoffs(origin, T, W=W):
        if c2 + H > c:
            break
        new, n = new_share_curve(Kc, c2, W, H)
        if n.sum() >= min_seqs:
            curves.append((new, n))
    if not curves:
        raise ValueError("no closed calibration cutoff before this cutoff")
    lam, delta = fit_clock(curves, H)
    return lam, delta, len(curves)
