"""Susceptible pools and the cross-immunity landscape for the SIR counts model (NOTES s207).

A pool is a haplotype on a set of escape sites. Genotypes in one pool share susceptibles
exactly. Immunity against pool p is

    h_p(t) = kappa * sum_q K_pq C_q(t),   C_q(t) = sum_{u<t} exp(-omega (t-u)) c_q(u),
    K_pq = exp(-d_pq),  d_pq = sum_s w_s [hap_p,s != hap_q,s],

with c_q(u) a pool's share of prevalence. Literature mode fixes the site set and sets
w_s = 1/D for every site; learned mode puts a free w_s >= 0 on every candidate site and a
lasso on w (the escape analogue of the fitness coefficients).

Site sets are 1-based HA1 numbers (H3 numbering) from Huddleston's flu-forecasting
distance maps (config/distance_maps/h3n2/ha/{luksza,wolf,koel}.json). The antiGen-data
H3N2 build is HA1+HA2 with no signal peptide, so HA1 site n is index n - 1.
"""
from __future__ import annotations

import numpy as np
import torch

LUKSZA = [50, 53, 54, 121, 122, 124, 126, 131, 133, 135, 137, 142, 143, 144, 145, 146, 155,
          156, 157, 158, 159, 160, 163, 164, 172, 173, 174, 186, 188, 189, 190, 192, 193, 196,
          197, 201, 207, 213, 217, 226, 227, 242, 244, 248, 275, 276, 278, 299, 307]
WOLF = [44, 45, 46, 47, 48, 50, 51, 53, 54, 57, 59, 62, 63, 67, 75, 78, 80, 81, 82, 83, 86,
        87, 88, 91, 92, 94, 96, 102, 103, 109, 117, 121, 122, 124, 126, 128, 129, 130, 131, 132,
        133, 135, 137, 138, 140, 142, 143, 144, 145, 146, 150, 152, 155, 156, 157, 158, 159, 163,
        165, 167, 168, 170, 171, 172, 173, 174, 175, 176, 177, 179, 182, 186, 187, 188, 189, 190,
        192, 193, 194, 196, 197, 198, 201, 203, 207, 208, 209, 212, 213, 214, 215, 216, 217, 218,
        219, 226, 227, 228, 229, 230, 238, 240, 242, 244, 246, 247, 248, 260, 261, 262, 265, 273,
        275, 276, 278, 279, 280, 294, 297, 299, 300, 304, 305, 307, 308, 309, 310, 311, 312]
KOEL = [145, 155, 156, 158, 159, 189, 193]
SITE_SETS = {"luksza": LUKSZA, "wolf": WOLF, "koel": KOEL}


def ha1_index(sites):
    """1-based HA1 numbers -> 0-based indices in the HA1+HA2 frame."""
    return np.asarray(sites, dtype=np.int64) - 1


def site_matrix(parent, pos, to, root_seq, sites=None):
    """(G, S) uint8 amino acids (as byte codes) of every genotype at `sites` (all if None).

    Genotype ids satisfy parent < child, so one forward pass copies the parent's row and
    applies the genotype's own mutation.
    """
    L = len(root_seq)
    sites = np.arange(L) if sites is None else np.asarray(sites)
    col = -np.ones(L, dtype=np.int64)
    col[sites] = np.arange(len(sites))
    root = np.frombuffer(root_seq.encode(), dtype=np.uint8)
    M = np.empty((len(parent), len(sites)), dtype=np.uint8)
    M[0] = root[sites]
    for g in range(1, len(parent)):
        M[g] = M[parent[g]]
        c = col[pos[g]]
        if c >= 0:
            M[g, c] = ord(to[g])
    return M


def candidate_sites(full, counts, week_season, min_minor=0.01, exclude=()):
    """Sites where the non-majority amino acids reach >= min_minor of a season's sequences.

    full: (G, L) site_matrix over all sites; counts: (G, T) sparse; week_season: (T,) season
    index per week (-1 = none). A site that never reaches it cannot carry an identifiable
    escape weight.
    """
    C = counts.tocoo()
    seas = week_season[C.col]
    ok = seas >= 0
    n_seas = int(week_season.max()) + 1
    GS = np.zeros((full.shape[0], n_seas))
    np.add.at(GS, (C.row[ok], seas[ok]), C.data[ok])
    keep = GS.sum(1) > 0
    Gk, W = full[keep], GS[keep]                     # genotypes with sequences
    tot = W.sum(0)
    out = []
    for s in range(full.shape[1]):
        if s in set(exclude):
            continue
        aas = np.unique(Gk[:, s])
        if len(aas) < 2:
            continue
        share = np.stack([W[Gk[:, s] == a].sum(0) for a in aas])  # (A, seasons)
        minor = 1 - share.max(0) / np.maximum(tot, 1)
        if (minor[tot >= 50] >= min_minor).any():
            out.append(s)
    return np.asarray(out, dtype=np.int64)


class Pools:
    """Haplotypes on a site set, with their one-hot encoding for the weighted distance."""

    def __init__(self, hap_matrix):
        uniq, pool_of = np.unique(hap_matrix, axis=0, return_inverse=True)
        self.hap = uniq                                  # (P, S)
        self.pool_of = pool_of.ravel().astype(np.int64)  # (G,)
        self.P, self.S = uniq.shape
        cols, site_of = [], []
        for s in range(self.S):
            for a in np.unique(uniq[:, s]):
                cols.append(uniq[:, s] == a)
                site_of.append(s)
        self.onehot = np.stack(cols, 1).astype(np.float64)  # (P, sum_s A_s)
        self.site_of_col = np.asarray(site_of, dtype=np.int64)

    def distance(self, w, device="cpu"):
        """d_pq = sum_s w_s [hap_p,s != hap_q,s] for a (S,) weight tensor, as one matmul."""
        O = torch.as_tensor(self.onehot, device=device, dtype=w.dtype)
        wc = w[torch.as_tensor(self.site_of_col, device=device)]
        return w.sum() - (O * wc) @ O.T

    def hamming(self):
        return (self.hap[:, None, :] != self.hap[None, :, :]).sum(-1)


def smoothed_shares(pool_of, counts, P, bw=4.0, floor=1e-9):
    """(P, T) pool shares of the weekly sequences, Gaussian-smoothed over weeks (bandwidth
    bw), numerator and denominator smoothed separately so sparse weeks borrow neighbours."""
    C = counts.tocoo()
    T = counts.shape[1]
    Y = np.zeros((P, T))
    np.add.at(Y, (pool_of[C.row], C.col), C.data)
    half = int(4 * bw)
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / bw) ** 2)
    num = np.stack([np.convolve(row, k, mode="same") for row in Y])
    den = num.sum(0)
    x = num / np.maximum(den, floor)
    # weeks with nothing nearby: carry the last informative composition forward
    empty = den < 1e-6
    for t in np.flatnonzero(empty):
        x[:, t] = x[:, t - 1] if t > 0 else 1.0 / P
    return x


def decayed_cumulative(x, omega):
    """C(t) = sum_{u<t} exp(-omega (t-u)) x(u), along the last axis."""
    C = np.zeros_like(x)
    e = np.exp(-omega)
    for t in range(1, x.shape[-1]):
        C[..., t] = e * (C[..., t - 1] + x[..., t - 1])
    return C
