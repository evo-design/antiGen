"""Stochastic multi-strain simulator for the SIR counts model (NOTES s207).

Effective infections per genotype follow a birth-death process with daily tau-leaping:
births ~ Poisson(gamma R I dt), recoveries ~ Binomial(I, 1 - exp(-gamma dt)), with

    log R_g(t) = a(t) + eta_g - h_pool(g)(t),
    h_p(t) = kappa sum_q exp(-d_pq) C_q(t),  C_q(t+1) = exp(-omega) (C_q(t) + x_q(t)),

x_q the week's prevalence share of pool q, d_pq = sum_s w_s [p_s != q_s] over the true
escape sites, and a(t) a seasonal term plus density regulation of the total towards I_star.
Each birth mutates with probability u: (site, aa) drawn from a fixed Dirichlet q restricted
to aa != the parent's. A mutation that repeats an existing child's (site, aa) from the same
parent joins that child (the parsimony merge the real tree makes). Weekly samples are
Poisson(psi_t Ibar_g), psi_t = n_t / sum Ibar, Ibar the week's integral of I.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp

from . import pools as fp
from .data import AA20
from .sir import SIRInputs


def simulate_sir(L=60, T_burn=104, T=312, I_star=1e4, gamma=2.0, u_mut=2e-3, n_base=150,
                 seed=0, n_escape=8, w_escape=1.0, kappa=5e-4, omega=1.0 / 208,
                 frac_ben=0.05, ben=(0.03, 0.01), frac_del=0.3, dele=-0.05, season_amp=0.03,
                 reg=0.1, q_conc=0.3, substeps=7, immunity=True):
    rng = np.random.default_rng(seed)
    A = 20
    root = rng.integers(0, A, L)
    q = rng.dirichlet(np.full(L * A, q_conc)).reshape(L, A)
    beta = np.zeros((L, A))
    uu = rng.random((L, A))
    nb = uu < frac_ben
    beta[nb] = rng.normal(*ben, size=nb.sum())
    beta[(uu >= frac_ben) & (uu < frac_ben + frac_del)] = dele
    beta[np.arange(L), root] = 0.0
    esc = np.sort(rng.choice(L, n_escape, replace=False))
    w_true = np.zeros(L)
    w_true[esc] = w_escape

    seqs, par, mut, born, eta = [root.copy()], [-1], [None], [0], [0.0]
    pool_key = {tuple(root[esc]): 0}
    pool_hap = [root[esc].copy()]
    pool = [0]
    kids = {}
    I = np.zeros(1, np.int64)
    I[0] = int(I_star)
    C = np.zeros(1)
    Wtot = T_burn + T
    ys = {}
    a_true = np.zeros(Wtot)
    Ibar_hist = []
    n_week = np.zeros(Wtot, np.int64)
    dt = 1.0 / substeps
    pdie = min(1.0, gamma * dt)  # tau-leap: E[births - deaths] = gamma (R - 1) I dt

    def immunity_of(pools_idx):
        if not immunity:
            return np.zeros(len(pools_idx))
        H = np.asarray(pool_hap)
        src = np.flatnonzero(C > 1e-9 * max(C.max(), 1e-300))
        d = (H[pools_idx][:, None, :] != H[src][None, :, :]).astype(float) @ w_true[esc]
        return kappa * (np.exp(-d) * C[src][None, :]).sum(1)

    for t in range(Wtot):
        G = len(seqs)
        h_pool = immunity_of(np.arange(len(pool_hap)))
        eta_a = np.asarray(eta)
        pool_a = np.asarray(pool)
        alive = np.flatnonzero(I > 0)
        tot = I[alive].sum()
        mean_rel = (I[alive] * np.exp(eta_a[alive] - h_pool[pool_a[alive]])).sum() / max(tot, 1)
        a_t = season_amp * math.cos(2 * math.pi * t / 52) - math.log(max(mean_rel, 1e-300)) \
            + reg * math.log(I_star / max(tot, 1))
        a_true[t] = a_t
        Ibar = np.zeros(len(seqs))
        for _ in range(substeps):
            alive = np.flatnonzero(I > 0)
            if len(alive) == 0:
                break
            R = np.exp(a_t + eta_a[alive] - h_pool[pool_a[alive]])
            births = rng.poisson(gamma * R * I[alive] * dt)
            deaths = rng.binomial(I[alive], pdie)
            nm = rng.binomial(births, u_mut)
            I[alive] += births - nm - deaths
            for gi in np.flatnonzero(nm):
                g = int(alive[gi])
                for _ in range(int(nm[gi])):
                    s0 = seqs[g]
                    while True:
                        j = rng.choice(L * A, p=q.ravel())
                        site, aa = divmod(int(j), A)
                        if aa != s0[site]:
                            break
                    key = (g, site, aa)
                    h = kids.get(key)
                    if h is None:
                        h = len(seqs)
                        kids[key] = h
                        s1 = s0.copy()
                        s1[site] = aa
                        seqs.append(s1)
                        par.append(g)
                        mut.append((site, aa))
                        born.append(t)
                        eta.append(float(beta[np.arange(L), s1].sum()))
                        pk = tuple(s1[esc])
                        if pk not in pool_key:
                            pool_key[pk] = len(pool_hap)
                            pool_hap.append(s1[esc].copy())
                            C = np.append(C, 0.0)
                            h_pool = np.append(h_pool, immunity_of(np.array([pool_key[pk]])))
                        pool.append(pool_key[pk])
                        I = np.append(I, 0)
                        Ibar = np.append(Ibar, 0.0)
                        eta_a = np.asarray(eta)
                        pool_a = np.asarray(pool)
                    I[h] += 1
            I = np.maximum(I, 0)
            Ibar[: len(I)] += I * dt
        Ibar_hist.append(Ibar)
        # landscape update with the week's prevalence shares
        x = np.zeros(len(pool_hap))
        np.add.at(x, np.asarray(pool)[: len(Ibar)], Ibar)
        x /= max(x.sum(), 1e-300)
        C = math.exp(-omega) * (C + x)
        # sampling
        nt = rng.poisson(n_base * (1 + 0.5 * math.cos(2 * math.pi * t / 52)))
        psi = nt / max(Ibar.sum(), 1e-300)
        y = rng.poisson(psi * Ibar)
        for g in np.flatnonzero(y):
            ys[(int(g), t)] = int(y[g])
        n_week[t] = y.sum()

    Gall = len(seqs)
    Ibar_all = np.zeros((Gall, Wtot))
    for t, v in enumerate(Ibar_hist):
        Ibar_all[: len(v), t] = v
    sampled = {g for g, _ in ys}
    keep = set()
    for g in sampled:
        while g >= 0 and g not in keep:
            keep.add(g)
            g = par[g]
    keep = np.array(sorted(keep))
    remap = -np.ones(Gall, np.int64)
    remap[keep] = np.arange(len(keep))
    Gn = len(keep)
    parent = np.array([remap[par[g]] if par[g] >= 0 else -1 for g in keep])
    rows, cols, vals = zip(*[(remap[g], t, y) for (g, t), y in ys.items()])
    counts_all = sp.csr_matrix((vals, (rows, cols)), shape=(Gn, Wtot))
    # features (site, aa) != root
    fi, fr, fc = {}, [], []
    S = np.stack([seqs[g] for g in keep])
    for i in range(Gn):
        for site in np.flatnonzero(S[i] != root):
            j = fi.setdefault((int(site), int(S[i, site])), len(fi))
            fr.append(i)
            fc.append(j)
    X = sp.csr_matrix((np.ones(len(fr)), (fr, fc)), shape=(Gn, len(fi)))
    names = [None] * len(fi)
    for k, j in fi.items():
        names[j] = k
    logq = np.zeros(Gn)
    for i, g in enumerate(keep[1:], start=1):
        site, aa = mut[g]
        logq[i] = math.log(q[site, aa] / (1.0 - q[np.arange(L), seqs[par[g]]].sum()))
    # U = first sampled week in the subtree (+1: the end of that week), model weeks
    first = np.full(Gn, np.inf)
    for (g, t), _ in ys.items():
        first[remap[g]] = min(first[remap[g]], t - T_burn + 1.0)
    for i in range(Gn - 1, 0, -1):
        first[parent[i]] = min(first[parent[i]], first[i])
    truth = dict(b=np.array([beta[s, a] for s, a in names]), esc=esc, w=w_true, kappa=kappa,
                 omega=omega, a=a_true[T_burn:], mu_eff=gamma * u_mut, born=np.array(born)[keep] - T_burn,
                 Ibar=Ibar_all[keep][:, T_burn:], eta=np.array(eta)[keep], n_created=Gall,
                 seqs=S, root=root, q=q, L=L)
    return dict(parent=parent, U=first, counts_all=counts_all, T_burn=T_burn, X=X, logq=logq,
                names=names, seqs=S, truth=truth)


def sim_inputs(sim, sites, omega=None, smooth_bw=4.0):
    """SIRInputs from a simulation, with pools on `sites` (0-based)."""
    T0 = sim["T_burn"]
    omega = sim["truth"]["omega"] if omega is None else omega
    P = fp.Pools(sim["seqs"][:, np.asarray(sites)])
    x = fp.smoothed_shares(P.pool_of, sim["counts_all"], P.P, bw=smooth_bw)
    Cl = fp.decayed_cumulative(x, omega)
    counts = sim["counts_all"][:, T0:].tocsr()
    return SIRInputs(parent=sim["parent"], U=sim["U"], counts=counts,
                     n_week=np.asarray(counts.sum(0)).ravel().astype(float), X=sim["X"],
                     logq=sim["logq"], pools=P, C_land=Cl[:, T0:], x_land=x[:, T0:],
                     feature_names=sim["names"], site_names=[str(s) for s in sites],
                     x_pre=x[:, :T0], omega=omega)
