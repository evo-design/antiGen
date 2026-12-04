"""Season-ahead forecasts of genotype composition and their scoring (NOTES s202, s208).

Seasons run Oct 1 - Apr 1. With data through cutoff c = Apr 1 of year y+1 (the end of
season i), forecast season i+1 = [Oct 1 y+1, Apr 1 y+2). Forecasts and targets are
distributions over genotypes; they are compared by the earth mover's distance with HA1
amino-acid Hamming distance as ground metric (Huddleston 2020), over pooled HA1 haplotypes.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import torch

from . import pools as fp

HA1_LEN = 329


def season_weeks(gd, start_year):
    """[first, last) week indices of the season Oct 1 start_year - Apr 1 start_year+1."""
    return gd.week_of(dt.date(start_year, 10, 1)), gd.week_of(dt.date(start_year + 1, 4, 1))


def observed(gd, w0, w1):
    """(genotype ids, counts) of the placed sequences in weeks [w0, w1)."""
    y = np.asarray(gd.counts[:, max(w0, 0):w1].sum(1)).ravel()
    ids = np.flatnonzero(y)
    return ids, y[ids].astype(float)


class HA1:
    """HA1 haplotypes of every genotype, for the EMD ground metric."""

    def __init__(self, gd):
        self.M = fp.site_matrix(gd.parent, gd.pos, gd.to, gd.root_seq, np.arange(HA1_LEN))

    def pooled(self, ids, w):
        """Pool genotypes with identical HA1: (haplotypes (H, 329), weights (H,) summing to 1)."""
        hap, inv = np.unique(self.M[ids], axis=0, return_inverse=True)
        out = np.zeros(len(hap))
        np.add.at(out, inv.ravel(), w)
        return hap, out / out.sum()


def emd(H1, w1, H2, w2, device="cuda"):
    """Exact EMD between two weighted haplotype sets under Hamming distance ('X' skipped)."""
    import ot
    a = torch.as_tensor(H1, device=device)
    b = torch.as_tensor(H2, device=device)
    X = ord("X")
    D = torch.zeros(len(a), len(b), device=device, dtype=torch.float64)
    for s in range(a.shape[1]):
        ca, cb = a[:, s][:, None], b[:, s][None, :]
        D += ((ca != cb) & (ca != X) & (cb != X)).double()
    return float(ot.emd2(w1, w2, D.cpu().numpy(), numItermax=10_000_000))


def prune(ids, w, mass=0.999):
    """Keep the highest-weight entries holding `mass` of the total."""
    o = np.argsort(-w)
    cs = np.cumsum(w[o]) / w.sum()
    k = int(np.searchsorted(cs, mass)) + 1
    return ids[o[:k]], w[o[:k]]


@torch.no_grad()
def mlr_forecast(model, gd, target, weights=None):
    """Season distribution from a fitted MLR: shares at the target weeks (relative to the
    model's t0), averaged with per-week weights (default uniform)."""
    w0, w1 = target
    weeks = torch.arange(w0 - model.inp.t0, w1 - model.inp.t0, dtype=torch.float64, device=model.dev)
    ls = model.log_shares(weeks)
    wt = torch.ones(len(weeks), dtype=torch.float64, device=model.dev) if weights is None else \
        torch.as_tensor(weights, dtype=torch.float64, device=model.dev)
    p = (torch.exp(ls) * (wt / wt.sum())[:, None]).sum(0).cpu().numpy()
    return model.inp.gids, p


def climatology(gd, target, years_back=3):
    """Per-week weights for the target season: mean weekly sequence counts over the same
    season weeks of the previous `years_back` seasons (no target-season information)."""
    w0, w1 = target
    L = w1 - w0
    acc = np.zeros(L)
    for k in range(1, years_back + 1):
        a = w0 - 52 * k
        seg = gd.n_week[max(a, 0):max(a, 0) + L]
        acc[:len(seg)] += seg
    return np.maximum(acc, 1e-9)


# ---- regional targets and forecasts (NOTES s209) ----

def regional_observed(Cr, w0, w1):
    """Per region: (genotype ids, counts) of sequences in weeks [w0, w1)."""
    out = []
    for M in Cr:
        y = np.asarray(M[:, max(w0, 0):w1].sum(1)).ravel()
        ids = np.flatnonzero(y)
        out.append((ids, y[ids].astype(float)))
    return out


def regions_with_data(obs, pi, min_n=20):
    """Indices of regions with pi > 0 and at least min_n observed sequences."""
    return [r for r, (ids, w) in enumerate(obs) if pi[r] > 0 and w.sum() >= min_n]


def mix(per_region, pi, used):
    """pi-weighted mixture of per-region genotype distributions over the regions `used`
    (pi renormalised over them). per_region: list of (ids, weights), normalised within each
    region. Returns (ids, weights summing to 1)."""
    if not used:
        return np.array([], int), np.array([])
    pu = np.array([pi[r] for r in used])
    pu = pu / pu.sum()
    ids = np.concatenate([per_region[r][0] for r in used])
    w = np.concatenate([p * per_region[r][1] / per_region[r][1].sum() for p, r in zip(pu, used)])
    u, inv = np.unique(ids, return_inverse=True)
    acc = np.zeros(len(u))
    np.add.at(acc, inv, w)
    return u, acc


def regional_climatology(Cr, target, years_back=3):
    """(R, L) per-week weights per region for the target weeks: mean weekly counts of that
    region over the same weeks of the previous `years_back` years."""
    w0, w1 = target
    L = w1 - w0
    acc = np.zeros((len(Cr), L))
    for r, M in enumerate(Cr):
        nw = np.asarray(M.sum(0)).ravel()
        for k in range(1, years_back + 1):
            a = w0 - 52 * k
            seg = nw[max(a, 0):max(a, 0) + L]
            acc[r, :len(seg)] += seg
    return acc + 1e-9


@torch.no_grad()
def regional_forecast(model, target, clim, cutoff=None, s=1.0):
    """Per region: (ids, season distribution) from a RegionalMLR, each region's weekly
    shares averaged with its own climatological weights clim (R, L). With `cutoff` (a week
    in the source grid) and s < 1, fitness beyond the cutoff is scaled by s (s = 0: the
    composition at the cutoff, held fixed)."""
    w0, w1 = target
    weeks = torch.arange(w0 - model.inp.t0, w1 - model.inp.t0, dtype=torch.float64, device=model.dev)
    if cutoff is not None:
        cr = cutoff - model.inp.t0
        weeks = cr + s * (weeks - cr)
    out = []
    for r in range(model.R):
        e = model.alpha + model.delta[r]
        ls = e[None, :] + model.fitness()[None, :] * (weeks[:, None] / model.time_scale)
        ls = ls - torch.logsumexp(ls, 1, keepdim=True)
        wt = torch.as_tensor(clim[r], dtype=torch.float64, device=model.dev)
        p = (torch.exp(ls) * (wt / wt.sum())[:, None]).sum(0).cpu().numpy()
        out.append((model.inp.gids, p))
    return out


def season_target(gd, month, y):
    """The forecast set-up of a cutoff (NOTES s209):
      month 4:  cutoff Apr 1 y, target season Oct 1 y - Apr 1 y+1 (NH), targets global, NH
      month 10: cutoff Oct 1 y, target season Apr 1 y+1 - Oct 1 y+1 (SH), targets global, SH
    Returns (cutoff week, (w0, w1), season label, target names), or None when the target
    season is not complete in the data."""
    if month == 4:
        c = gd.week_of(dt.date(y, 4, 1))
        tgt = (gd.week_of(dt.date(y, 10, 1)), gd.week_of(dt.date(y + 1, 4, 1)))
        out = (c, tgt, f"NH {y}-{y + 1}", ("global", "NH"))
    elif month == 10:
        c = gd.week_of(dt.date(y, 10, 1))
        tgt = (gd.week_of(dt.date(y + 1, 4, 1)), gd.week_of(dt.date(y + 1, 10, 1)))
        out = (c, tgt, f"SH {y + 1}", ("global", "SH"))
    else:
        raise ValueError(month)
    return None if tgt[1] > gd.T else out
