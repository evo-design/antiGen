"""Stochastic establishment, deterministic growth, with a soft established/transient split
(NOTES s204).

Generative model, weekly steps of G generations, N_e copies, fitness f_g = X_g beta per
generation, mean fitness fbar(t):

  * introductions of g's mutation from its parent pi arrive at rate
        lambda_g(k) = theta xbar_pi(k) q_g   per week,   theta = mu N_e G,
    q_g antiGen's probability of the mutation from the parent's sequence;
  * each introduction is one copy of a Galton-Watson lineage with Poisson offspring of mean
    e^{s}, s = f_g - fbar. It establishes with probability p_est(s) (1 - p = exp(-e^s p);
    0 for s <= 0), otherwise it is transient (dies out);
  * established: its share follows x(t) = W / (N_e p_est) * exp(G sum (f_g - fbar)),
    W ~ Exp(1) (the conditioned-on-survival limit, E[size | survival] = 1 / p_est);
  * transient: the GW conditioned on extinction is GW with Poisson offspring of mean
    m = e^s (1 - p_est) < 1; its expected size from one copy is m^{G (t - k + 1)}, and it
    is given the same W ~ Exp(1) mixing (moment-matched: right mean, and the clustering of
    samples a lucky large lineage produces);
  * sampling: y_g(t) ~ Poisson(n_t x_g(t)).

Given (class, start week k), integrating W against the Poisson counts is exact:
    p(y | class, k) = Gamma(Y + 1) exp(B) / (1 + A)^{Y + 1},
A the expected total samples per unit W and B = sum_t y_t log(n_t x_t / W). Per genotype

    p(y_g) = sum_k lambda_g(k) S_g(k) [p_est p(y | est, k) + (1 - p_est) p(y | tr, k)],

S_g(k) = exp(-sum_{r<k} lambda_g(r) p_obs(r)) the probability that no earlier introduction
was also sampled. Emergence time and class are summed out, never maximised (so nothing can
collapse), and P(transient | y_g) is the transient share of that sum.

Fitting is EM-like: the population log-normaliser Lambda(t) (so fbar) and the parents'
expected shares xbar(t) are recomputed from the posteriors between short Adam phases on the
marginal likelihood (in which they are held fixed).
"""
from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
import torch

_F64 = torch.float64


@dataclasses.dataclass
class Inputs:
    parent: np.ndarray     # (G,) -1 at the root (genotype 0)
    X: "scipy.sparse"      # (G, F) features: (site, aa) differences from the root
    counts: "scipy.sparse"  # (G, T)
    n_week: np.ndarray     # (T,)
    logq: np.ndarray       # (G,) log q of each genotype's mutation from its parent
    G: float = 2.0         # generations per week
    feature_names: list = None
    bb_week: np.ndarray = None  # (G,) week of each genotype's earliest dated tree node; nan if none
    bb_slack: float = 26.0      # weeks of slack on the time-tree bounds (dating error)


def _revlogcumsumexp(x):
    return torch.logcumsumexp(x.flip(-1), -1).flip(-1)


def _exclusive_cumsum(x):
    return torch.cumsum(x, -1) - x


def p_establish(s, iters=12):
    """Survival probability of Poisson(e^s) GW from one copy; 0 for s <= 0.

    Newton's iterations run without gradients; one differentiable Newton step from the
    converged root then carries the implicit-function derivative dp/ds, at a twelfth of the
    memory of differentiating every iteration (H3N2 ran out of memory -- NOTES s206).
    """
    pos = s > 1e-9

    def step(p, lam):
        g = p - 1 + torch.exp(-lam * p)
        gp = 1 - lam * torch.exp(-lam * p)
        return p - g / torch.where(gp.abs() < 1e-12, torch.full_like(gp, 1e-12), gp)

    with torch.no_grad():
        lam0 = torch.exp(s.clamp(max=5.0))
        p = torch.where(pos, (2 * (lam0 - 1) / lam0 ** 2).clamp(1e-12, 0.999), torch.zeros_like(s))
        for _ in range(iters):
            p = torch.where(pos, step(p, lam0).clamp(1e-12, 0.9999), p)
    lam = torch.exp(s.clamp(max=5.0))
    p = torch.where(pos, step(p, lam).clamp(1e-12, 0.9999), torch.zeros_like(s))
    return torch.where(pos, p, torch.zeros_like(s))


class _MultilinearPGF:
    """Exact transient-branch likelihood by a backward pgf recursion (NOTES s204).

    One copy at the start of week t has a generating function F_t over its future samples,
        F_t = phi_t^{G}( e^{-q_t} prod_{i observed in t} (1 + q_t z_i) * F_{t+1} ),
        phi_t(x) = exp(m_t (x - 1)),   F_T = 1,
    with one degree-1 marker z_i per sample (q_t = n_t / N_e the per-copy sampling rate).
    The coefficient of prod_i z_i in F_k is p(sample pattern | transient start at k) times
    prod_t y_t! -- the same Poisson normalisation the established branch leaves out.
    Series are multilinear in the markers, so 2^Y coefficients; genotypes are grouped by Y.
    """

    def __init__(self, gids, obs_weeks, Y, device):
        self.g = torch.as_tensor(gids, device=device)
        self.Y = Y
        self.S = 1 << Y
        self.weeks = torch.as_tensor(obs_weeks, device=device)  # (B, Y)
        I, J, K = [], [], []
        for a in range(self.S):
            for b in range(self.S):
                if a & b == 0:
                    I.append(a); J.append(b); K.append(a | b)
        self.I = torch.as_tensor(I, device=device)
        self.J = torch.as_tensor(J, device=device)
        self.K = torch.as_tensor(K, device=device)
        self.bits = [(torch.as_tensor([c for c in range(self.S) if c >> i & 1], device=device),
                      torch.as_tensor([c ^ (1 << i) for c in range(self.S) if c >> i & 1], device=device))
                     for i in range(Y)]

    def mult(self, x, y):
        return torch.zeros_like(x).index_add(1, self.K, x[:, self.I] * y[:, self.J])

    def phi(self, x, m):
        a = x[:, :1]
        n = x.clone()
        n[:, 0] = 0
        out = torch.zeros_like(x)
        out[:, 0] = 1
        term = out
        mn = m[:, None] * n
        for j in range(1, self.Y + 1):
            term = self.mult(term, mn) / j
            out = out + term
        return torch.exp(m[:, None] * (a - 1)) * out

    def loglik(self, logm, q, Gw):
        """logm (G, T) per-generation log offspring mean; q (T,). Returns (B, T) log p."""
        return self.run(torch.exp(logm[self.g]), q, self.weeks, Gw)

    def run(self, m, q, weeks, Gw):
        """m (B, T) offspring means; q (T,) or (B, T); weeks (B, Y). Returns (B, T) log p."""
        T = m.shape[1]
        B = m.shape[0]
        qq = q if q.dim() == 2 else q[None, :].expand(B, -1)
        F = torch.zeros(B, self.S, dtype=_F64, device=m.device)
        F[:, 0] = 1
        out = []
        for t in range(T - 1, -1, -1):
            qt = qq[:, t][:, None]
            x = torch.exp(-qt) * F
            for i, (dst, src) in enumerate(self.bits):
                hit = (weeks[:, i] == t).to(_F64)[:, None]
                x = x.index_add(1, dst, hit * qt * x[:, src])
            for _ in range(int(Gw)):
                x = self.phi(x, m[:, t])
            F = x
            out.append(F[:, -1])
        P = torch.stack(out[::-1], 1)
        return torch.log(P.clamp(min=1e-300))


def _no_sample_prob(logm, q, Gw):
    """u_k = P(a transient lineage from one copy at week k leaves no sample), (G, T)."""
    G, T = logm.shape
    m = torch.exp(logm)
    u = torch.ones(G, dtype=_F64, device=m.device)
    out = []
    qq = q if q.dim() == 2 else q[None, :].expand(G, -1)
    for t in range(T - 1, -1, -1):
        x = torch.exp(-qq[:, t]) * u
        for _ in range(int(Gw)):
            x = torch.exp(m[:, t] * (x - 1))
        u = x
        out.append(u)
    return torch.stack(out[::-1], 1)


class _GridTransient:
    """Exact lineage likelihoods for genotypes with many samples, by a backward filter on a
    copy-number grid (NOTES s206).

    One copy at the start of week k; each week G generations of branching, then
    y_t ~ Poisson(q_t n) samples (q_t = n_t / N_e(t)); emission (q n)^y e^{-q n}, i.e. Poisson
    times y!, the convention the pgf and the deterministic branch share.

      transient   Poisson offspring of mean m = e^s (1 - p_est) (conditioned on extinction;
                  e^s for s <= 0) -- bank indexed by log m.
      established Poisson offspring of mean e^s conditioned on survival (Doob h-transform,
                  h(n) = 1 - q^n, q = 1 - p_est(s)) while s > 0; unconditioned where the
                  lineage has been overtaken (s <= 0) -- bank indexed by s.
    Kernels are mean-preserving on the grid (dynamics.cic_kernels); each week's step is a
    batched matmul over chunks of rows.
    """

    CACHE_DIR = None  # unused since the banks are built vectorised; kept for old scripts

    def __init__(self, gids, Ydense, device, top=1e5, n_int=64, n_log=160, dm=0.002, lo=-0.5,
                 s_lo=-0.3, s_hi=0.16):
        from . import dynamics as dy
        self.g = torch.as_tensor(gids, device=device)
        self.grid = dy.CountGrid(top=top, n_int=n_int, n_log=n_log)
        self.nodes = self.grid.n.to(device)
        self.y = Ydense[self.g]                                  # (B, T)
        self.dev, self.dm, self.lo = device, dm, lo
        self.s_lo, self.s_hi = s_lo, s_hi
        self.banks = {}

    def bank(self, mode, Gw):
        from . import dynamics as dy
        if mode not in self.banks:
            nodes = self.grid.n.numpy()
            if mode == "tr":
                lm = torch.arange(int(round(-self.lo / self.dm)) + 1, dtype=_F64) * self.dm + self.lo
                self.banks[mode] = dy.cic_kernels(nodes, lm, gens=int(Gw), device=self.dev)
            else:
                sv = torch.arange(int(round((self.s_hi - self.s_lo) / self.dm)) + 1, dtype=_F64) * self.dm + self.s_lo
                pos = sv > 0.002
                K = dy.cic_kernels(nodes, sv, gens=int(Gw), device=self.dev)
                pe = p_establish(sv[pos].to(self.dev))
                Kh = dy.cic_kernels(nodes, sv[pos], gens=int(Gw), h_q=1 - pe, device=self.dev)
                K[pos.to(self.dev)] = Kh
                self.banks[mode] = K
        return self.banks[mode]

    def loglik(self, x_rows, q_rows, y_rows, Gw, mode="tr", chunk=2048):
        """x_rows: (R, T) log m (mode "tr") or s (mode "est"); q_rows, y_rows (R, T).
        Returns (R, T): log p(y | lineage of this class starting at week k)."""
        bank = self.bank(mode, Gw)
        lo = self.lo if mode == "tr" else self.s_lo
        hi = 0.0 if mode == "tr" else self.s_hi
        R, T = x_rows.shape
        M = len(self.nodes)
        out = torch.empty(R, T, dtype=_F64, device=self.dev)
        for a in range(0, R, chunk):
            b = min(R, a + chunk)
            xx, qq, yy = x_rows[a:b], q_rows[a:b], y_rows[a:b]
            idx = ((torch.nan_to_num(xx, nan=0.0).clamp(lo, hi) - lo) / self.dm).round().long()
            beta = torch.ones(b - a, M, dtype=_F64, device=self.dev)
            lsc = torch.zeros(b - a, dtype=_F64, device=self.dev)
            for t in range(T - 1, -1, -1):
                lam = qq[:, t, None] * self.nodes[None, :]
                e = torch.exp(torch.xlogy(yy[:, t, None], lam) - lam)
                v = (e * beta)[:, :, None]
                beta = torch.bmm(bank[idx[:, t]], v)[:, :, 0]
                c = beta.max(1).values.clamp(min=1e-300)
                beta = beta / c[:, None]
                lsc = lsc + torch.log(c)
                out[a:b, t] = torch.log(beta[:, 1].clamp(min=1e-300)) + lsc
        return out


class EstablishmentModel(torch.nn.Module):
    def __init__(self, inp: Inputs, device="cuda", log_Ne=math.log(1e4), log_mu=math.log(1e-3),
                 y_exact=4, ne_rw2_sd=0.02, masked_sites=()):
        super().__init__()
        self.dev = device
        self.inp = inp
        Gn, T = inp.counts.shape
        self.Gn, self.T = Gn, T
        Xc = inp.X.tocoo()
        self.X = torch.sparse_coo_tensor(np.vstack([Xc.row, Xc.col]), Xc.data.astype(np.float64),
                                         size=Xc.shape, device=device).coalesce()
        C = inp.counts.tocoo()
        self.obs_g = torch.as_tensor(C.row, device=device)
        self.obs_t = torch.as_tensor(C.col, device=device)
        self.obs_y = torch.as_tensor(C.data.astype(np.float64), device=device)
        Y = np.asarray(inp.counts.sum(1)).ravel().astype(np.float64)
        self.Y = torch.as_tensor(Y, device=device)
        self.n = torch.as_tensor(inp.n_week.astype(np.float64), device=device)
        self.logn = torch.log(self.n.clamp(min=1e-300))
        self.logq = torch.as_tensor(inp.logq, dtype=_F64, device=device)
        self.parent = torch.as_tensor(inp.parent, device=device)
        # U_g: the first week with a sequence anywhere in g's subtree; g must start by then.
        Cs = inp.counts.tocsr()
        first = np.full(Gn, np.inf)
        nz = np.flatnonzero(np.diff(Cs.indptr) > 0)
        for i in nz:
            first[i] = Cs.indices[Cs.indptr[i]:Cs.indptr[i + 1]].min()
        for g in range(Gn - 1, 0, -1):
            first[inp.parent[g]] = min(first[inp.parent[g]], first[g])
        if np.isinf(first[1:]).any():
            raise ValueError("every genotype must have a sequence in its subtree")
        k = torch.arange(T, device=device)
        upper = first.copy()
        lower = np.zeros(Gn)
        if inp.bb_week is not None:
            # Time-tree bounds: g's mutation sits on the branch into g's earliest dated node,
            # so it emerged no earlier than its nearest dated ancestor's node and no later than
            # its own (or its first sample). Without them a genotype first seen in 2023 could
            # be drawn to start in 2008, in the unsampled years, and the children term chained
            # whole subtrees back to the root (NOTES s206).
            bb = np.asarray(inp.bb_week, dtype=float)
            anc = np.full(Gn, np.nan)
            for g in range(1, Gn):
                p = inp.parent[g]
                anc[g] = bb[p] if not np.isnan(bb[p]) else anc[p]
            lower = np.where(np.isnan(anc), 0.0, np.maximum(anc - inp.bb_slack, 0.0))
            # Only the lower bound is used: an upper bound at g's own dated node forced years
            # of unobserved existence before the first sample, which the NB emission punishes
            # heavily (complete ll -7M to -17M against -2.7M without it; NOTES s206).
            up_tt = upper if not getattr(inp, "bb_upper", False) else np.where(
                np.isnan(bb), upper, np.minimum(upper, bb + inp.bb_slack))
            # A bound is used only where it is consistent with the genotype's own first sample:
            # parsimony can place an old sequence under a younger dated node (homoplasy,
            # reversion), and TreeTime's dates have error. Inconsistent bounds are dropped.
            ok_lo = lower <= upper
            lower = np.where(ok_lo, lower, 0.0)
            upper = np.where(up_tt >= lower, up_tt, upper)
            self.n_time_bounds = int(ok_lo.sum() - np.isnan(anc).sum())
            self.n_time_bounds_dropped = int((~ok_lo).sum())
        self.k_lower = lower
        self.kmask = ((k[None, :] <= torch.as_tensor(upper, device=device)[:, None])
                      & (k[None, :] >= torch.as_tensor(lower, device=device)[:, None]))  # (G, T)
        self.kmask[0] = False
        # a_g: the count-weighted mean sampling week; for an unsampled genotype, the first
        # sampled week in its subtree. Where the data pin a lineage's size (lam_live).
        tw = np.zeros(Gn)
        np.add.at(tw, C.row, C.data * C.col)
        Ysum = np.asarray(inp.counts.sum(1)).ravel()
        anchor = np.where(Ysum > 0, tw / np.maximum(Ysum, 1), first)
        self.anchor = torch.as_tensor(anchor, dtype=_F64, device=device)
        # Exact transient likelihood (pgf) for genotypes with 1..y_exact samples, by Y.
        self.pgf = []
        for yv in range(1, y_exact + 1):
            gids = [g for g in range(1, Gn) if Y[g] == yv]
            if not gids:
                continue
            weeks = []
            for g in gids:
                row = Cs.getrow(g)
                w = np.repeat(row.indices, row.data.astype(int))
                weeks.append(np.sort(w))
            self.pgf.append(_MultilinearPGF(gids, np.array(weeks), yv, device))
        self.y_exact = y_exact
        big = [g for g in range(1, Gn) if Y[g] > y_exact]
        if big:
            Cd = torch.zeros(Gn, T, dtype=_F64, device=device)
            Cd.index_put_((self.obs_g, self.obs_t), self.obs_y, accumulate=True)
            # finer bins (2%) than the default: coarse bins over-diffuse large lineages (s206)
            self.grid_tr = _GridTransient(big, Cd, device, top=3e4, n_log=400)
            # smoothed observed shares, for these lineages' place in the composition (saem.py)
            ker = torch.ones(1, 1, 9, dtype=_F64, device=device)
            num = torch.nn.functional.conv1d(Cd[self.grid_tr.g][:, None, :], ker, padding=4)[:, 0]
            den = torch.nn.functional.conv1d(self.n[None, None, :], ker, padding=4)[0, 0]
            self.grid_share = num / den.clamp(min=1)[None, :]
            del Cd
        else:
            self.grid_tr = None
        self.beta = torch.nn.Parameter(torch.zeros(inp.X.shape[1], dtype=_F64, device=device))
        # log N_e(t), one value per week, under an RW2 (GMRF) smoothness penalty: the sd of
        # its second difference is ne_rw2_sd per week (NOTES s206).
        self.log_Ne = torch.nn.Parameter(torch.full((T,), float(log_Ne), dtype=_F64, device=device))
        self.ne_rw2_sd = ne_rw2_sd
        # negative-binomial dispersion of established lineages' weekly counts around their
        # deterministic path (drift and clustered sampling); log r, learned (s206)
        self.log_r = torch.nn.Parameter(torch.tensor(math.log(20.0), dtype=_F64, device=device))
        # Features at masked sites (0-based positions; e.g. egg-passage sites) have beta held
        # at 0, so mutations there can only be explained as transient (NOTES s206).
        mask = np.ones(inp.X.shape[1])
        if masked_sites and inp.feature_names is not None:
            ms = set(int(x) for x in masked_sites)
            for j, nm in enumerate(inp.feature_names):
                pos = nm[0] if isinstance(nm, tuple) else int(nm[1:-1])
                if pos in ms:
                    mask[j] = 0.0
        self.beta_mask = torch.as_tensor(mask, dtype=_F64, device=device)
        self.n_masked = int((mask == 0).sum())
        self.log_mu = torch.nn.Parameter(torch.tensor(log_mu, dtype=_F64, device=device))
        # E-step state.
        self.Lam = torch.zeros(T, dtype=_F64, device=device)
        self.xbar = self._initial_xbar()

    # ------------------------------------------------------------------ E-state ----
    def _initial_xbar(self):
        """Smoothed empirical shares, floored, from 8 weeks before the first sighting."""
        T = self.T
        C = torch.zeros(self.Gn, T, dtype=_F64, device=self.dev)
        C.index_put_((self.obs_g, self.obs_t), self.obs_y, accumulate=True)
        share = C / self.n.clamp(min=1)[None, :]
        ker = torch.ones(1, 1, 9, dtype=_F64, device=self.dev) / 9
        sm = torch.nn.functional.conv1d(share[:, None, :], ker, padding=4)[:, 0, :]
        T_ = self.kmask.shape[1]
        first = torch.where(self.kmask, torch.arange(T_, device=self.dev)[None, :], -1).max(1).values  # last allowed start
        # alive from the earliest allowed start (the time-tree lower bound), so a child's
        # window always overlaps a week where its parent has a share
        lo = torch.as_tensor(self.k_lower, device=self.dev)
        alive = torch.arange(T, device=self.dev)[None, :] >= torch.minimum(lo, (first - 8).to(lo.dtype))[:, None]
        x = torch.where(alive, sm.clamp(min=1e-4), torch.zeros_like(sm))
        x[0] = 1.0
        return x

    def ne_penalty(self):
        d2 = self.log_Ne[2:] - 2 * self.log_Ne[1:-1] + self.log_Ne[:-2]
        return 0.5 * (d2 ** 2).sum() / self.ne_rw2_sd ** 2

    Y_FORCE = 50        # samples: at or above, a lineage is established (no transient branch)
    EST_GRID = False    # established branch with drift on the grid (too diffusive; s206)
    S_MIN_SIZE = 0.005  # per generation: floor on s in an established lineage's entry size
    BETA_MAX = 0.15  # per generation; |beta| = bmax tanh(raw / bmax) (NOTES s204)

    def beta_value(self):
        b = self.BETA_MAX
        return b * torch.tanh(self.beta / b) * self.beta_mask

    def fbar(self, Lam=None):
        Lam = self.Lam if Lam is None else Lam
        Lprev = torch.cat([torch.zeros(1, dtype=_F64, device=self.dev), Lam[:-1]])
        return (Lam - Lprev) / self.inp.G, Lprev

    def lam_live(self, f):
        """Lambda(t) as it responds to f inside the M-step (generalised EM).

        Holding each lineage's posterior start and size W fixed while its fitness changes
        pivots its trajectory around its start, e^{G df (t - k)}, which over hundreds of
        weeks is enormous and is undone by the next E-step, which re-fits W to the counts.
        The marginal likelihood integrates W, so the data pin a lineage's size where it was
        sampled; the live normaliser pivots each lineage's E-step share around its sampling
        centre a_g instead:
            Lambda(t) = Lambda_E(t) + logsumexp_g [log xbar_g(t) + G (f_g - f0_g)(t - a_g)].
        (NOTES s204.)"""
        if getattr(self, "f_post", None) is None:
            return self.Lam
        Gw, T = self.inp.G, self.T
        t = torch.arange(T, dtype=_F64, device=self.dev)
        df = (f - self.f_post)[:, None]
        z = self.log_xbar_post + Gw * df * (t[None, :] - self.anchor[:, None])
        return self.Lam + torch.logsumexp(z, 0)

    # ------------------------------------------------------------------- terms ----
    def terms(self, Lam=None, X=None):
        """Per (genotype, start week) log weights of the two branches, and pieces for the E-step.

        Lam, X: override the normaliser and the (G, T) share matrix the parents' shares and
        the unseen-mutation term are read from -- SAEM passes a sample's exact composition
        (saem.py, NOTES s205)."""
        Gw, T = self.inp.G, self.T
        f = torch.sparse.mm(self.X, self.beta_value()[:, None])[:, 0]           # (G,)
        Lam = self.lam_live(f) if Lam is None else Lam
        X = self.xbar if X is None else X
        _, Lprev = self.fbar(Lam)                                      # Lambda(k-1)
        # Mean fitness as what it is, the share-weighted mean sum_g x_g f_g -- not the growth
        # of the normaliser, Delta Lambda / G, which also jumps when transient mass or new
        # lineages enter. On H3N2 that put f_bar at +0.034 when sampling begins, so every
        # genotype present then was "below the mean", none could establish, and the root
        # kept the population (NOTES s206).
        fbar = (X * f[:, None]).sum(0) / X.sum(0).clamp(min=1e-300)
        s = f[:, None] - fbar[None, :]                                  # (G, T)
        pe = p_establish(s)
        t = torch.arange(T, dtype=_F64, device=self.dev)
        logNe = self.log_Ne                                            # (T,)
        # established
        lin = self.logn[None, :] + Gw * f[:, None] * t[None, :] - Lam[None, :]
        # Entry size W / (N_e p_est) is the survivor's asymptotic size extrapolated back; it
        # blows up like 1/(2s) as s -> 0, which the sampler exploited on H3N2 (a parent with
        # hundreds of children drawn where s is tiny, implying shares > 1). Floor s at
        # S_MIN_SIZE in the size only -- the class prior keeps the true p_est (NOTES s206).
        pe_min = p_establish(torch.tensor([self.S_MIN_SIZE], dtype=_F64, device=self.dev))[0]
        pe_size = torch.where(s > self.S_MIN_SIZE, pe, pe_min)
        c_est = -logNe[None, :] - torch.log(pe_size) + Lprev[None, :] - Gw * f[:, None] * (t[None, :] - 1)
        logA_est = c_est + _revlogcumsumexp(lin)
        D_est = torch.zeros(self.Gn, dtype=_F64, device=self.dev).index_add(
            0, self.obs_g, self.obs_y * lin[self.obs_g, self.obs_t])
        B_est = self.Y[:, None] * c_est + D_est[:, None]
        # transient: cumulative G log m, m = e^s (1 - p_est)
        logm = s + torch.log1p(-pe.clamp(max=1 - 1e-12))
        Mc = torch.cumsum(Gw * logm, 1)                                 # through week t
        Mprev = torch.cat([torch.zeros(self.Gn, 1, dtype=_F64, device=self.dev), Mc[:, :-1]], 1)
        # a transient lineage's share is n(t) / N_e(t)
        lin_tr = self.logn[None, :] + Mc - logNe[None, :]
        c_tr = -Mprev
        logA_tr = c_tr + _revlogcumsumexp(lin_tr)
        D_tr = torch.zeros(self.Gn, dtype=_F64, device=self.dev).index_add(
            0, self.obs_g, self.obs_y * lin_tr[self.obs_g, self.obs_t])
        B_tr = self.Y[:, None] * c_tr + D_tr[:, None]
        lgY = torch.lgamma(self.Y + 1)[:, None]
        Yp1 = (self.Y + 1)[:, None]
        lp_est = B_est + lgY - Yp1 * torch.nn.functional.softplus(logA_est)
        lp_tr = B_tr + lgY - Yp1 * torch.nn.functional.softplus(logA_tr)  # approx, Y > y_exact
        # Exact transient terms through the local quadratic surrogate tabulated at the last
        # E-step (they depend on the parameters only via f_g and log N_e).
        sg = self.sur
        dF = f - sg["f0"]
        # The exact transient terms are tabulated along a uniform shift of log N_e(.); a
        # lineage's dependence is tied to log N_e at its sampling centre a_g (it lives a few
        # weeks around its samples) -- NOTES s206.
        ai = self.anchor.round().long().clamp(0, self.T - 1)
        dN = (logNe - sg["logNe0"])[ai][:, None]
        dF = 2 * sg["hf"] * torch.tanh(dF / (2 * sg["hf"]))
        dN = 2 * sg["hN"] * torch.tanh(dN / (2 * sg["hN"]))

        def quad(name):
            v0, gf, gN, hff, hNN, hfN = sg[name]
            d = dF[:, None]
            return v0 + gf * d + gN * dN + 0.5 * hff * d * d + 0.5 * hNN * dN * dN + hfN * d * dN

        log_u = quad("log_u").clamp(max=0.0)
        u = torch.exp(log_u)
        exact = sg["exact_rows"][:, None]
        lp_tr = torch.where(exact, quad("lp_tr"), lp_tr)
        # established branch with drift (survival-conditioned branching on the grid) for the
        # genotypes with many samples; the deterministic path + W elsewhere
        lp_est = torch.where(sg["est_rows"][:, None], quad("lp_est"), lp_est)
        # emergence
        theta_log = self.log_mu + logNe + math.log(Gw)                 # (T,)
        xpar = X[self.parent.clamp(min=0)]                             # (G, T)
        loglam = theta_log[None, :] + torch.log(xpar.clamp(min=1e-300)) + self.logq[:, None]
        loglam = torch.where(xpar > 0, loglam, torch.full_like(loglam, -math.inf))
        p_obs = pe * torch.sigmoid(logA_est) + (1 - pe) * (1 - u)
        H = _exclusive_cumsum(torch.exp(loglam) * p_obs)
        base = loglam - H
        # Class prior with a finite-population floor: P(established) >= 1 / N_e(k), the neutral
        # fixation probability, so a large near-neutral lineage can be "established" (drifted
        # up, then tilted) instead of forced into a branch that cannot describe it (s206).
        # The floor is for the large lineages only (forced established, below): small ones
        # have the exact transient branch, and letting them be "established" at s <= 0 gave
        # thousands of weakly constrained deterministic trajectories whose summed mass
        # outlived their clades (18.8k established on H3N2; NOTES s206).
        big = (self.Y >= self.Y_FORCE)[:, None]
        pe_prior = torch.where(big, torch.maximum(pe, torch.exp(-logNe)[None, :]), pe)
        l_est = base + torch.log(pe_prior) + lp_est
        l_tr = base + torch.log1p(-pe_prior.clamp(max=1 - 1e-12)) + lp_tr
        # Lineages with >= Y_FORCE samples are always established: they escaped early drift
        # by any definition and their posterior would be ~1; the soft split stays below.
        l_tr = torch.where((self.Y >= self.Y_FORCE)[:, None], torch.full_like(l_tr, -math.inf), l_tr)
        ninf = torch.full_like(base, -math.inf)
        l_est = torch.where(self.kmask, l_est, ninf)
        l_tr = torch.where(self.kmask, l_tr, ninf)
        # Unseen mutations (the Poisson-process compensator): every genotype, as a parent,
        # introduces mutations at rate theta x q; one never seen has beta = 0, so its fitness
        # is the parent's and its detection probability the parent's own p_obs. Sum q = 1.
        unseen = (torch.exp(theta_log)[None, :] * X * p_obs).sum()
        return dict(f=f, l_est=l_est, l_tr=l_tr, logA_est=logA_est, logA_tr=logA_tr,
                    c_est=c_est, c_tr=c_tr, Mc=Mc, pe=pe, pe_size=pe_size, pe_prior=pe_prior, unseen=unseen, Lam=Lam, base=base,
                    fbar=fbar)

    @torch.no_grad()
    def tabulate(self, hf=0.005, hN=0.25):
        """Exact transient terms on a 3x3 grid in (f_g, log N_e) around the current values;
        store each (g, k)'s value, gradient and Hessian for the M-step's surrogate."""
        Gw, T = self.inp.G, self.T
        f0 = torch.sparse.mm(self.X, self.beta_value()[:, None])[:, 0]
        N0 = self.log_Ne.detach().clone()
        # mean fitness as in terms(): the share-weighted mean over the current composition
        fbar = (self.xbar * f0[:, None]).sum(0) / self.xbar.sum(0).clamp(min=1e-300)
        grid_u, grid_l, grid_e = {}, {}, {}
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                s_ = (f0 + i * hf)[:, None] - fbar[None, :]
                pe = p_establish(s_)
                logm = s_ + torch.log1p(-pe.clamp(max=1 - 1e-12))
                q = torch.exp(self.logn - (N0 + j * hN))
                u = _no_sample_prob(logm, q, Gw)
                lu = torch.log(u.clamp(min=1e-300))
                lp = torch.where((self.Y == 0)[:, None], lu, torch.zeros_like(lu))
                for grp in self.pgf:
                    lp[grp.g] = grp.loglik(logm, q, Gw)
                le = torch.zeros_like(lu)
                if self.grid_tr is not None:
                    gt = self.grid_tr
                    qg = q[None, :].expand(len(gt.g), -1)
                    lp[gt.g] = gt.loglik(logm[gt.g], qg, gt.y, Gw, mode="tr")
                    if self.EST_GRID:
                        le[gt.g] = gt.loglik(s_[gt.g], qg, gt.y, Gw, mode="est")
                grid_u[i, j], grid_l[i, j] = lu, lp
                grid_e[i, j] = le

        def derivs(g):
            g = {k: torch.nan_to_num(v, neginf=-700.0) for k, v in g.items()}
            v0 = g[0, 0]
            gf = (g[1, 0] - g[-1, 0]) / (2 * hf)
            gN = (g[0, 1] - g[0, -1]) / (2 * hN)
            hff = (g[1, 0] - 2 * v0 + g[-1, 0]) / hf ** 2
            hNN = (g[0, 1] - 2 * v0 + g[0, -1]) / hN ** 2
            hfN = (g[1, 1] - g[1, -1] - g[-1, 1] + g[-1, -1]) / (4 * hf * hN)
            return (v0, gf, gN, hff, hNN, hfN)

        exact_rows = torch.ones_like(self.Y, dtype=torch.bool) if self.grid_tr is not None else self.Y <= self.y_exact
        est_rows = ((self.Y > self.y_exact) if (self.grid_tr is not None and self.EST_GRID)
                    else torch.zeros_like(self.Y, dtype=torch.bool))
        self.sur = dict(f0=f0, logNe0=N0, hf=hf, hN=hN, log_u=derivs(grid_u),
                        lp_tr=derivs(grid_l), lp_est=derivs(grid_e), exact_rows=exact_rows,
                        est_rows=est_rows)

    def root_loglik(self, Lam=None):
        """Genotype 0 is established from the start: share exp(-Lambda(t))."""
        m = self.obs_g == 0
        lx = -(self.Lam if Lam is None else Lam)
        return (self.obs_y[m] * (self.logn[self.obs_t[m]] + lx[self.obs_t[m]])).sum() - (
            self.n * torch.exp(lx)).sum()

    def loglik(self, tr=None):
        tr = tr or self.terms()
        both = torch.stack([tr["l_est"], tr["l_tr"]])                  # (2, G, T)
        per_g = torch.logsumexp(both.reshape(2, self.Gn, -1).permute(1, 0, 2).reshape(self.Gn, -1), 1)
        return per_g[1:].sum() + self.root_loglik(tr["Lam"]) - tr["unseen"], per_g

    # ------------------------------------------------------------------ E-step ----
    @torch.no_grad()
    def e_step(self, damp=1.0):
        """Posteriors over (class, start week); new xbar(t) and Lambda(t)."""
        tr = self.terms()
        _, per_g = self.loglik(tr)
        Gw, T = self.inp.G, self.T
        t = torch.arange(T, dtype=_F64, device=self.dev)
        # a genotype with no possible (class, k) has per_g = -inf; keep its posterior empty
        # rather than NaN (-inf - -inf), which would poison the shares and f_bar
        pg = torch.where(torch.isfinite(per_g), per_g, torch.zeros_like(per_g))[:, None]
        lP_est = torch.where(torch.isfinite(per_g)[:, None], tr["l_est"] - pg, torch.full_like(pg.expand_as(tr["l_est"]), -math.inf))
        lP_tr = torch.where(torch.isfinite(per_g)[:, None], tr["l_tr"] - pg, torch.full_like(pg.expand_as(tr["l_tr"]), -math.inf))
        Yp1 = (self.Y + 1)[:, None]
        lEW_est = torch.log(Yp1) - torch.nn.functional.softplus(tr["logA_est"])
        lEW_tr = torch.log(Yp1) - torch.nn.functional.softplus(tr["logA_tr"])
        f = tr["f"]
        # Lambda(t), the log of the population's unnormalised size, by one forward pass: an
        # established genotype entering at k is W / (N_e p_est) of the population then, so
        # its unnormalised size at t is acc_g(t) e^{G f_g t}, with acc_g accumulating
        # P EW / (N_e p_est) e^{Lambda(k-1) - G f_g (k-1)} over k <= t. (A single fixed-point
        # update of Lambda converged very slowly to a delayed solution -- NOTES s204.)
        lw = lP_est + lEW_est - self.log_Ne[None, :] - torch.log(tr["pe_size"])
        # established mass wherever establishment is possible under the (floored) class prior;
        # testing the unfloored p_est dropped large s <= 0 lineages from the composition, and
        # every descendant then had no parent (NOTES s206)
        lw = torch.where(tr["pe_prior"] > 0, lw, torch.full_like(lw, -math.inf))
        lw[0] = -math.inf
        self.lw_post = (lw + self.log_Ne[None, :]).detach()
        # Transient lineages' shares are already fractions of the whole population (n / N_e),
        # so with X_tr(t) their total, e^Lambda = 1 + sum_est u + e^Lambda X_tr:
        #     Lambda(t) = log(1 + sum_est u(t)) - log(1 - X_tr(t)).
        # Leaving X_tr out made the shares sum past 1 whenever large clades were explained as
        # transient (all of them at beta = 0, where nothing can establish) -- NOTES s204.
        b = torch.logcumsumexp(lP_tr + lEW_tr + tr["c_tr"], 1)
        lx_tr = b + tr["Mc"] - self.log_Ne.detach()[None, :]
        lx_tr[0] = -math.inf
        X_tr = torch.exp(torch.logsumexp(lx_tr, 0)).clamp(max=0.99)
        self.log1m_Xtr = torch.log1p(-X_tr)
        Lam = torch.zeros(T, dtype=_F64, device=self.dev)
        log_acc = torch.full((self.Gn,), -math.inf, dtype=_F64, device=self.dev)
        acc_hist = []
        Lprev = torch.zeros((), dtype=_F64, device=self.dev)
        for k in range(T):
            log_acc = torch.logaddexp(log_acc, lw[:, k] + Lprev - Gw * f * (k - 1))
            acc_hist.append(log_acc)
            lu = log_acc + Gw * f * k
            Lam[k] = torch.logaddexp(torch.zeros((), dtype=_F64, device=self.dev),
                                     torch.logsumexp(lu, 0)) - self.log1m_Xtr[k]
            Lprev = Lam[k]
        self.Lam = (1 - damp) * self.Lam + damp * Lam if damp < 1 else Lam
        lx_est = torch.stack(acc_hist, 1) + Gw * f[:, None] * t[None, :] - self.Lam[None, :]
        x = torch.exp(torch.logaddexp(lx_est, lx_tr))
        x = torch.nan_to_num(x, nan=0.0)
        x[0] = torch.exp(-self.Lam)
        self.xbar = torch.nan_to_num(x / x.sum(0, keepdim=True), nan=0.0)
        self.f_post = f.detach().clone()
        self.log_xbar_post = torch.log(self.xbar.clamp(min=1e-300))
        P_est = torch.exp(torch.logsumexp(lP_est, 1))
        return dict(P_est=P_est, per_g=per_g)


def init_lambda_from_root(model: EstablishmentModel, width=9):
    """The root has fitness 0, so its share is exactly exp(-Lambda(t)): start Lambda there
    (a start from Lambda = 0 converges to a delayed solution very slowly -- NOTES s204)."""
    C = model.inp.counts.getrow(0).toarray().ravel().astype(float)
    n = model.inp.n_week.astype(float)
    k = np.ones(width)
    share = np.convolve(C, k, "same") / np.maximum(np.convolve(n, k, "same"), 1)
    model.Lam = torch.as_tensor(-np.log(np.clip(share, 1e-4, 1)), dtype=_F64, device=model.dev)


def settle(model: EstablishmentModel, iters=40):
    """E-steps to convergence of the posterior <-> Lambda coupling (about 50 suffice)."""
    for _ in range(iters):
        es = model.e_step()
    return es


def objective(model, lasso, eps=1e-4):
    """The penalised negative log-likelihood the M-step minimises (E-state held fixed)."""
    ll, _ = model.loglik()
    return -ll + lasso * torch.sqrt(model.beta_value() ** 2 + eps ** 2).sum(), ll


def fit(model: EstablishmentModel, outer=6, inner=20, lr=0.01, lr_beta=0.002, lasso=10.0,
        eps=1e-4, log=True, e_iters=20):
    """Generalised EM. Each M-step keeps the best parameters it visits (by the penalised
    objective with the E-state fixed) and reverts if none improved, so a bad Adam step
    on log N_e / log mu cannot carry over (H3N2 run 1 wandered without this)."""
    opt = torch.optim.Adam([{"params": [model.beta], "lr": lr_beta},
                            {"params": [model.log_Ne, model.log_mu], "lr": lr}])
    params = [model.beta, model.log_Ne, model.log_mu]
    hist = []
    t0 = time.time()
    init_lambda_from_root(model)
    model.tabulate()
    settle(model, 2 * e_iters)
    model.tabulate()
    for o in range(outer):
        with torch.no_grad():
            best, _ = objective(model, lasso, eps)
        best = best.item()
        start = best
        best_p = [p.detach().clone() for p in params]
        for _ in range(inner):
            opt.zero_grad()
            loss, _ = objective(model, lasso, eps)
            loss.backward()
            opt.step()
            with torch.no_grad():
                cur, _ = objective(model, lasso, eps)
            if cur.item() < best:
                best = cur.item()
                best_p = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, v in zip(params, best_p):
                p.copy_(v)
        es = settle(model, e_iters)
        model.tabulate()
        with torch.no_grad():
            obj, ll = objective(model, lasso, eps)
        bv = model.beta_value()
        hist.append(dict(outer=o, obj=obj.item(), ll=ll.item(), m_step_gain=start - best,
                         N_e=math.exp(model.log_Ne.mean().item()), mu=math.exp(model.log_mu.item())))
        if log:
            print(f"outer {o:3d}  obj {obj.item():.1f}  ll {ll.item():.1f}  M-gain {start - best:.1f}  "
                  f"N_e {math.exp(model.log_Ne.mean().item()):.4g}  mu {math.exp(model.log_mu.item()):.3g}  "
                  f"|beta|>1e-3 {(bv.abs() > 1e-3).sum().item()}  max|beta| {bv.abs().max().item():.3f}  "
                  f"P_est>0.5: {(es['P_est'] > 0.5).sum().item()}  {time.time() - t0:.0f}s", flush=True)
    return hist


# ------------------------------------------------------------------- simulation ----

def simulate(N=10_000, T=300, G=2, L=60, mu=5e-4, n_base=200, seed=0, frac_ben=0.08,
             ben=(0.03, 0.01), frac_del=0.3, dele=0.05, q_conc=0.3):
    """Wright-Fisher with mutation: the truth for checking the establishment model.

    Sites x 20 aa; q a fixed Dirichlet(q_conc) categorical over (site, aa) -- a mutation from
    a parent draws (site, aa) from q restricted to aa != the parent's. Fitness additive over
    (site, aa) differences from the root: a fraction beneficial ~ N(ben), a fraction
    deleterious at -dele, the rest neutral. Every generation: selection, multinomial drift,
    then each copy mutates with probability mu. Weekly sampling y_g ~ Poisson(n_t x_g), with
    a seasonal n_t. Returns (Inputs, truth) restricted to sampled genotypes and their ancestors.
    """
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    Nt = np.full(T, N, dtype=np.int64) if np.ndim(N) == 0 else np.asarray(N, dtype=np.int64)
    A = 20
    root = rng.integers(0, A, L)
    q = rng.dirichlet(np.full(L * A, q_conc)).reshape(L, A)
    beta = np.zeros((L, A))
    u = rng.random((L, A))
    beta[u < frac_ben] = rng.normal(*ben, size=(u < frac_ben).sum())
    beta[(u >= frac_ben) & (u < frac_ben + frac_del)] = -dele
    beta[np.arange(L), root] = 0.0
    seqs = [root.copy()]
    par, mut, born = [-1], [None], [0]
    fit_g = [0.0]
    counts = {0: int(Nt[0])}
    maxc = {0: int(Nt[0])}
    n_week = np.maximum(1, rng.poisson(n_base * (1 + 0.8 * np.cos(2 * np.pi * np.arange(T) / 52))))
    ys = {}
    for t in range(T):
        N_now = int(Nt[t])
        for _ in range(G):
            ids = np.fromiter(counts.keys(), dtype=np.int64)
            c = np.fromiter(counts.values(), dtype=np.float64)
            w = c * np.exp(np.array([fit_g[i] for i in ids]))
            c = rng.multinomial(N_now, w / w.sum())
            counts = {int(i): int(v) for i, v in zip(ids, c) if v > 0}
            for g, v in list(counts.items()):
                k = rng.binomial(v, mu)
                for _ in range(k):
                    s0 = seqs[g]
                    while True:
                        j = rng.choice(L * A, p=q.ravel())
                        site, aa = divmod(j, A)
                        if aa != s0[site]:
                            break
                    s1 = s0.copy()
                    s1[site] = aa
                    h = len(seqs)
                    seqs.append(s1)
                    par.append(g)
                    mut.append((site, aa))
                    born.append(t)
                    fit_g.append(float(beta[np.arange(L), s1].sum()))
                    counts[g] -= 1
                    counts[h] = 1
            counts = {g: v for g, v in counts.items() if v > 0}
        for g, v in counts.items():
            maxc[g] = max(maxc.get(g, 0), v)
            lam = n_week[t] * v / N_now
            y = rng.poisson(lam)
            if y:
                ys[(g, t)] = y
    # keep sampled genotypes and their ancestors
    sampled = {g for g, _ in ys}
    keep = set()
    for g in sampled:
        while g >= 0 and g not in keep:
            keep.add(g)
            g = par[g]
    keep = np.array(sorted(keep))
    remap = {g: i for i, g in enumerate(keep)}
    Gn = len(keep)
    parent = np.array([remap[par[g]] if par[g] >= 0 else -1 for g in keep])
    rows, cols, vals = [], [], []
    for (g, t), y in ys.items():
        rows.append(remap[g]); cols.append(t); vals.append(y)
    counts_m = sp.csr_matrix((vals, (rows, cols)), shape=(Gn, T))
    # features: (site, aa) != root
    fi, fr, fc = {}, [], []
    for i, g in enumerate(keep):
        for site in np.flatnonzero(seqs[g] != root):
            key = (int(site), int(seqs[g][site]))
            j = fi.setdefault(key, len(fi))
            fr.append(i); fc.append(j)
    X = sp.csr_matrix((np.ones(len(fr)), (fr, fc)), shape=(Gn, len(fi)))
    logq = np.zeros(Gn)
    for i, g in enumerate(keep[1:], start=1):
        site, aa = mut[g]
        pa = seqs[par[g]][site]
        logq[i] = math.log(q[site, aa] / (q.sum() - q[np.arange(L), seqs[par[g]]].sum()))
    names = [None] * len(fi)
    for (site, aa), j in fi.items():
        names[j] = (site, aa)
    true_beta = np.array([beta[s, a] for s, a in names])
    s_true = np.array([fit_g[g] for g in keep])
    truth = dict(beta=true_beta, born=np.array([born[g] for g in keep]),
                 fitness=s_true, maxcount=np.array([maxc.get(g, 0) for g in keep]),
                 N=Nt, mu=mu, n_created=len(seqs))
    inp = Inputs(parent=parent, X=X, counts=counts_m, n_week=n_week, logq=logq, G=G,
                 feature_names=names)
    return inp, truth
