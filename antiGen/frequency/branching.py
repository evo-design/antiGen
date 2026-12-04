"""Stochastic birth-death-mutation-sampling model for genotype counts (NOTES s224).

Latent N_g(t) >= 0, infected individuals carrying genotype g (one region in stage 1). Within
week t every individual of g transmits at rate b_gt = gamma exp(f_g + u_t) and recovers at
rate gamma (generation time 1/gamma). A transmission from parent pi(g) produces g with
probability mu q(m_g | pi) (q: antiGen's probability of g's HA1 edge from its parent; mu2 for
edges with no HA1 change); genotypes without a parent in the window arrive at rate iota0.
Sequences y_gt ~ Poisson(psi_t N_g(t+1)), psi_t profiled so expected sequences match n_t.

Exact pieces (Kendall 1948), constant rates lam (birth), kd (death) over dt, rho = lam - kd,
h = expm1(rho dt) / rho:
    one individual:  p0 = kd h / (1 + lam h),   P(N = n >= 1) geometric,
                     E = e^{rho dt},  E[N^2] = E (1 + 2 lam h)
    immigration at rate iota: P(no surviving immigrant lineage) = exp(-iota log1p(lam h) / lam),
                     mean iota h,  variance iota (h + lam h^2)
The filter carries a zero-inflated gamma per genotype, N ~ pi0 delta_0 + (1 - pi0) Gamma(k, theta):
predict by the exact moments (P(0) = E[p0^N] P_I(0), mean, variance) and moment-match;
update by Poisson sampling, which is conjugate (negative binomial marginal). The latent
counts are integrated out in closed form, so the log-likelihood is a smooth function of the
parameters and autograd gives exact gradients. Approximations: rates constant within a week;
mutation inflow uses the parent's mean (exact for the mean); the ZIG assumed density.
"""
from __future__ import annotations

import math

import numpy as np
import torch

_F64 = torch.float64
NEG = -1e4                     # log(0) stand-in that keeps gradients finite


def _h(rho, dt):
    """expm1(rho dt) / rho, with its rho -> 0 limit."""
    small = rho.abs() < 1e-7
    r = torch.where(small, torch.ones_like(rho), rho)
    return torch.where(small, dt * (1 + rho * dt / 2), torch.expm1(rho * dt) / r)


def kendall(lam, kd, dt=1.0):
    """Linear birth-death from one individual over dt: (log p0, E, E[N^2], h)."""
    rho = lam - kd
    h = _h(rho, dt)
    logp0 = torch.log(kd) + torch.log(h) - torch.log1p(lam * h)
    E = torch.exp(rho * dt)
    return logp0, E, E * (1 + 2 * lam * h), h


def immigration(lam, iota, h):
    """Immigrants at rate iota over the week, each starting a Kendall process:
    (log P(none alive), mean, variance)."""
    return -iota * torch.log1p(lam * h) / lam, iota * h, iota * (h + lam * h * h)


def cox_immigration(lam, h, A, pla, plb, pk, pth):
    """Immigrants at rate A N_p over the week, N_p the parent's count, random with the ZIG
    (pla, plb, pk, pth) and held at its start-of-week value; each immigrant starts a Kendall
    process (lam, h are the child's). Exact given that law of N_p:
      log P(none alive) = log E[exp(-A L N_p)] = logaddexp(pla, plb - pk log1p(A L pth)),
          L = log1p(lam h) / lam  (the gamma Laplace transform);
      mean A h E[N_p];  variance A (h + lam h^2) E[N_p] + (A h)^2 Var N_p  (total variance).
    With Var N_p = 0 this is `immigration(lam, A N_p, h)`. (NOTES s224)"""
    L = torch.log1p(lam * h) / lam
    li0 = torch.logaddexp(pla, plb - pk * torch.log1p(A * L * pth))
    w = torch.exp(plb)
    m1 = w * pk * pth
    var = (w * pk * pth * pth * (pk + 1) - m1 * m1).clamp(min=0)
    return li0, A * h * m1, A * (h + lam * h * h) * m1 + (A * h) ** 2 * var


def zig_moments(la, lb, k, th):
    """Mean and second moment of pi0 delta_0 + (1 - pi0) Gamma(k, th); la = log pi0, lb = log(1 - pi0)."""
    w = torch.exp(lb)
    return w * k * th, w * k * th * th * (k + 1)


def zig_predict(la, lb, k, th, lam, kd, iota, dt=1.0, floor=1e-8, imm=None):
    """One week of the birth-death-immigration process from a ZIG state, moment-matched
    back to a ZIG. imm: optional callable (lam, h) -> (log P_I(0), mean, variance) of the
    week's immigrants, replacing the constant-rate `immigration(lam, iota, h)` (e.g. a rate
    driven by a random parent count, `cox_immigration`). Returns (la, lb, k, th, mean)."""
    logp0, E, E2, h = kendall(lam, kd, dt)
    li0, Imean, Ivar = immigration(lam, iota, h) if imm is None else imm(lam, h)
    m1, m2 = zig_moments(la, lb, k, th)
    var = (m2 - m1 * m1).clamp(min=0)
    mean = m1 * E + Imean
    varn = var * E * E + m1 * (E2 - E * E) + Ivar
    # P(N' = 0) = E[p0^N] P_I(0);  E[p0^N] = pi0 + (1 - pi0)(1 - th log p0)^{-k}
    lq0 = torch.logaddexp(la, lb - k * torch.log1p(-th * logp0)) + li0
    lq0 = lq0.clamp(max=-1e-300)                       # keeps log(1 - q0) exact for tiny inflows
    lq1 = torch.log(-torch.expm1(lq0))
    # an atom at 0 with no inflow (e.g. a genotype whose parent is also still at 0) stays an atom;
    # its gamma part is irrelevant and set to (1, 1) without touching the gradients of the rest
    ok = mean > 1e-200
    w = torch.exp(-torch.where(ok, lq1, torch.zeros_like(lq1)))
    pm1 = torch.where(ok, mean * w, torch.ones_like(mean))
    pm2 = torch.where(ok, (varn + mean * mean) * w, 2 * torch.ones_like(mean))
    pv = torch.maximum(pm2 - pm1 * pm1, floor * pm1 * pm1)
    return lq0, lq1, (pm1 * pm1 / pv).clamp(min=1e-6), pv / pm1, mean


def zig_update(la, lb, k, th, y, psi):
    """Condition on y ~ Poisson(psi N). Returns (log likelihood, la, lb, k, th)."""
    lp = torch.log1p(psi * th)
    th2 = th / (1 + psi * th)
    # y = 0
    l0 = torch.logaddexp(la, lb - k * lp)
    # y > 0: (1 - pi0) NegBin(y; k, p = psi th / (1 + psi th))
    lpsith = torch.log((psi * th).clamp(min=1e-300))
    l1 = lb + torch.lgamma(y + k) - torch.lgamma(k) - torch.lgamma(y + 1) - k * lp + y * (lpsith - lp)
    pos = y > 0
    ll = torch.where(pos, l1, l0)
    la2 = torch.where(pos, torch.full_like(la, NEG), la - l0)
    lb2 = torch.where(pos, torch.zeros_like(lb), lb - k * lp - l0)
    return ll, la2, lb2, torch.where(pos, k + y, k), th2


_GH_X, _GH_W = np.polynomial.hermite.hermgauss(40)


def _log_nbc(y, N, psi, c):
    """log p(y | N) for clustered sampling: negative binomial with mean psi N and variance
    c psi N (size psi N / (c - 1)); c -> 1 is Poisson(psi N)."""
    a = psi / (c - 1)
    aN = a * N
    return (torch.lgamma(y + aN) - torch.lgamma(aN) - torch.lgamma(y + 1) - aN * torch.log(c)
            + y * (torch.log(c - 1) - torch.log(c)))


def zig_update_nbc(la, lb, k, th, y, psi, c, newton=10):
    """Condition a ZIG state on y ~ NegBin(mean psi N, var c psi N) (clustered sampling).
    y = 0 is conjugate: p(0 | N) = exp(-N psi log(c) / (c - 1)). y > 0: the positive part's
    evidence and posterior moments by Gauss-Hermite quadrature in log N around the posterior
    mode (Newton), moment-matched back to a gamma. c is (G,) or broadcastable, > 1.
    Returns (log likelihood, la, lb, k, th)."""
    c = torch.as_tensor(c, dtype=th.dtype, device=th.device).expand_as(th)
    psi = torch.as_tensor(psi, dtype=th.dtype, device=th.device).expand_as(th)
    rate0 = psi * torch.log(c) / (c - 1)                       # p(0 | N) = exp(-rate0 N)
    lp = torch.log1p(rate0 * th)
    l0 = torch.logaddexp(la, lb - k * lp)
    ll = l0.clone()
    la2, lb2 = la - l0, lb - k * lp - l0
    k2, th2 = k.clone(), th / (1 + rate0 * th)
    pos = torch.nonzero(y > 0).squeeze(1)
    if len(pos):
        yy, kk, tt, pp, cc = y[pos], k[pos], th[pos], psi[pos], c[pos]
        a = pp / (cc - 1)
        def h(z):          # z (P, n) -> log [Gamma kernel x likelihood] without the gamma's normaliser
            E = lambda x: x[:, None]
            return E(kk) * z - torch.exp(z) / E(tt) + _log_nbc(E(yy), torch.exp(z), E(pp), E(cc))
        z = torch.log((kk + yy / cc) * tt / (1 + pp * tt / cc))
        for _ in range(newton):
            N = torch.exp(z)
            aN = a * N
            D1 = torch.digamma(yy + aN) - torch.digamma(aN) - torch.log(cc)
            g1 = kk - N / tt + N * a * D1
            g2 = -N / tt + N * a * D1 + (N * a) ** 2 * (torch.polygamma(1, yy + aN) - torch.polygamma(1, aN))
            z = z - (g1 / torch.minimum(g2, torch.full_like(g2, -1e-8))).clamp(-3, 3)
        N = torch.exp(z)
        aN = a * N
        D1 = torch.digamma(yy + aN) - torch.digamma(aN) - torch.log(cc)
        g2 = -N / tt + N * a * D1 + (N * a) ** 2 * (torch.polygamma(1, yy + aN) - torch.polygamma(1, aN))
        sig = torch.rsqrt((-g2).clamp(min=1e-12))
        X = torch.as_tensor(_GH_X, dtype=th.dtype, device=th.device)
        Wl = torch.log(torch.as_tensor(_GH_W, dtype=th.dtype, device=th.device))
        zi = z[:, None] + math.sqrt(2) * sig[:, None] * X[None, :]
        lw = Wl[None, :] + X[None, :] ** 2 + h(zi) + torch.log(math.sqrt(2) * sig)[:, None]
        lI = torch.logsumexp(lw, 1) - kk * torch.log(tt) - torch.lgamma(kk)
        lm1 = torch.logsumexp(lw + zi, 1) - torch.logsumexp(lw, 1)
        lm2 = torch.logsumexp(lw + 2 * zi, 1) - torch.logsumexp(lw, 1)
        m1, m2 = torch.exp(lm1), torch.exp(lm2)
        v = torch.maximum(m2 - m1 * m1, 1e-10 * m1 * m1)
        ll = ll.index_put((pos,), lb[pos] + lI)
        la2 = la2.index_put((pos,), torch.full_like(lI, NEG))
        lb2 = lb2.index_put((pos,), torch.zeros_like(lI))
        k2 = k2.index_put((pos,), m1 * m1 / v)
        th2 = th2.index_put((pos,), v / m1)
    return ll, la2, lb2, k2, th2


def zig_init(m):
    """N(t0): P(0) = exp(-m), given N > 0 exponential with mean m / (1 - e^{-m}); E[N] = m."""
    lb = torch.log(-torch.expm1(-m))
    return -m, lb, torch.ones_like(m), m / torch.exp(lb)


def edge_logq(P_par, par_aa, child_aa, return_count=False):
    """log q of each child's HA1 edge from its parent: sum over differing HA1 sites of
    log P_par[i, j, child aa] (antiGen's single-substitution probabilities from the parent's
    sequence); nan where the edge has no HA1 change. P_par (n, 329, 20) numpy; aa (n, 329) int,
    -1 unknown (such sites are skipped)."""
    out = np.full(len(par_aa), np.nan)
    cnt = np.zeros(len(par_aa), np.int64)
    for i in range(len(par_aa)):
        d = np.flatnonzero((par_aa[i] != child_aa[i]) & (par_aa[i] >= 0) & (child_aa[i] >= 0))
        cnt[i] = len(d)
        if len(d):
            out[i] = float(np.log(np.maximum(P_par[i, d, child_aa[i, d]], 1e-30)).sum())
    return (out, cnt) if return_count else out


def window_with_ancestors(gd, t0, c, mask_sites=(), max_gap=3):
    """mlr.MLRInputs for weeks [t0, c) over the window genotypes plus their unsampled ancestors:
    for a window genotype whose tree parent has no sequence in the window, the chain of
    ancestors up to the nearest window genotype is added (zero counts) when it is at most
    max_gap steps long, so its arrival is a mutation from a latent lineage rather than an
    external introduction. Returns (inputs, latent (G,) bool)."""
    from .mlr import window_inputs
    C = gd.counts[:, t0:c].tocsr()
    win = np.flatnonzero(np.asarray(C.sum(1)).ravel() > 0)
    ws = set(win.tolist())
    add = set()
    for g in win:
        a, chain = gd.parent[g], []
        while a >= 0 and a not in ws and len(chain) < max_gap:
            chain.append(a)
            a = gd.parent[a]
        if a >= 0 and a in ws:
            add.update(chain)
    gids = np.array(sorted(ws | add))
    inp = window_inputs(gd, t0, c, None, mask_sites, gids=gids)
    return inp, ~np.isin(gids, win)


class BranchingModel(torch.nn.Module):
    """Stage 1: one region. inp is an mlr.MLRInputs (Y (T, G), X, fmask, parent_local); logq_edge
    (G,) from `edge_logq` (nan: no HA1 change on the edge). Fitness f_g = x_g beta / (52 gamma)
    so beta is per year as in the MLR (growth per week ~ x beta / 52 at u = 0, small f).

    Parameters: beta (lasso); log_scale, the total effective population at t0, and a_g its
    split, alpha_g = log_scale + a_g - logsumexp(a) (initial mean of genotype g); log_mu, the
    probability that a transmission carries g's HA1 edge per unit antiGen q; log_mu2, the same
    for edges without an HA1 change; log_iota0, external introductions per week; log_phi, the
    clustered-sampling concentration (sequencing dispersion c_t = 1 + (n_t - 1) / (1 + phi), the
    Dirichlet-multinomial's factor; phi = inf is Poisson sampling). Any of them can be held
    fixed (fix=("log_scale", ...)), e.g. to profile the likelihood over the population size.

    Survivorship corrections (NOTES s224), which make mu meaningful:
    pool=True   one unobserved-mutant state per genotype (its fitness, the q mass its window
                children don't take, mu2 (1 - n2 / n_alt2), y = 0 every week);
    standing    non-founders start at mu q b N_parent x tau0 (tau0 shared, fitted), or with
    ages        x the parent's observed age at t0 (no free time scale; fit_tau for a multiplier)."""

    def __init__(self, inp, logq_edge, lam=3.0, gamma=7.0 / 3.0, tau_u=100.0, ridge_u=1e-3,
                 n0=1e4, mu0=1e-3, device="cuda", alpha0=None, beta0=None, fit_u=False,
                 phi0=None, fix=(), latent=None, ndiff=None, founder=None, standing=False, tau0=26.0,
                 pool=False, n_alt2=None, ages=None, fit_tau=None, cox=False, deplete=False, q_total=1.0):
        super().__init__()
        # cox: a child's immigration is driven by its parent's random count (the parent's
        # filtered ZIG), not by the parent's mean: more P(0) and variance for the child
        self.cox = bool(cox)
        # deplete: a transmission that carries a mutation makes a mutant instead of a copy, so a
        # genotype replicates itself at b (1 - mu_out), mu_out = mu q_total (+ mu2 if non-HA1
        # changes have their own rate); q_total is antiGen's mass over the substitutions q covers
        # (1 for the full-length distribution). Without it mutants are created from nothing.
        self.deplete, self.q_total = bool(deplete), float(q_total)
        # diagnostics only (simulation checks): oracle_par (T, G) true counts that replace the
        # parents' filtered state in the inflow; oracle_psi (T,) the true sampling fraction
        self.oracle_par, self.oracle_psi = None, None
        self.inp, self.dev, self.lam, self.gamma = inp, device, float(lam), float(gamma)
        self.tau_u, self.ridge_u = float(tau_u), float(ridge_u)
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=_F64, device=device)
        T, G = inp.Y.shape
        self.T, self.G = T, G
        self.n = t(inp.Y).sum(1)
        self.N = float(self.n.sum())
        Xc = inp.X.tocoo()
        self.X = torch.sparse_coo_tensor(np.vstack([Xc.row, Xc.col]), Xc.data, Xc.shape,
                                         dtype=_F64, device=device).coalesce()
        self.fmask = t(inp.fmask)
        par = np.asarray(inp.parent_local)
        lq = np.asarray(logq_edge, float)
        ha1 = (par >= 0) & np.isfinite(lq)
        q = np.where(ha1, np.exp(np.where(np.isfinite(lq), lq, 0.0)), 0.0)
        # an edge with d HA1 substitutions needs d mutations: inflow mu^d prod q (d = 1 default)
        nd = np.ones(G) if ndiff is None else np.maximum(np.asarray(ndiff, float), 1)
        # edges without an HA1 change: mu2 is the per-transmission probability of any non-HA1
        # substitution, spread uniformly over n_alt2 possible ones (n_alt2 = None: mu2 per edge)
        self.n_alt2 = n_alt2
        q2 = 1.0 / n_alt2 if n_alt2 else 1.0
        w2 = np.where((par >= 0) & ~ha1, q2, 0.0)
        # unobserved-mutant pools (NOTES s224): every genotype's mutants that never appear in the
        # window are one extra state per parent, with the parent's fitness, the q mass not taken
        # by its window children, and y = 0 in every week. Without it nothing penalises the
        # mutation outflow that was never observed, and mu is fitted on successes only.
        self.pool = bool(pool)
        self.P = G if self.pool else 0
        self.pool_par = np.arange(G)
        if self.pool:
            single = ha1 & (nd == 1)
            taken = np.bincount(par[single], weights=q[single], minlength=G)
            n2 = np.bincount(par[(par >= 0) & ~ha1], minlength=G)
            q_pool = np.clip(1.0 - taken, 0.0, 1.0)
            w2_pool = np.clip(1.0 - n2 * q2, 0.0, 1.0) if n_alt2 else np.zeros(G)
            par = np.concatenate([par, self.pool_par])
            q = np.concatenate([q, q_pool])
            w2 = np.concatenate([w2, w2_pool])
            nd = np.concatenate([nd, np.ones(G)])
        self.Gs = G + self.P
        self.par = torch.as_tensor(np.maximum(par, 0), device=device)
        self.has_par = t(par >= 0)
        self.q, self.w2, self.ndiff = t(q), t(w2), t(nd)
        self.ha1 = t(q > 0)
        self.Y = t(np.concatenate([inp.Y, np.zeros((T, self.P))], 1))
        self.latent = np.zeros(G, bool) if latent is None else np.asarray(latent, bool)
        # founders get a free initial size; every other genotype starts at exactly 0 and can only
        # arrive by mutation from its parent or by external introduction (with free intercepts
        # for all, arrival is redundant and mu -> 0; NOTES s224)
        self.founder_np = np.ones(G, bool) if founder is None else np.asarray(founder, bool)
        self.founder = torch.as_tensor(self.founder_np, device=device)
        self.founder_s = torch.as_tensor(np.concatenate([self.founder_np, np.zeros(self.P, bool)]), device=device)
        tot = inp.Y.sum(0)
        if alpha0 is None:
            a0 = np.log((tot + 0.5) / (tot + 0.5).sum())
        else:
            a0 = np.asarray(alpha0, float) - np.log(np.exp(np.asarray(alpha0, float)).sum())
        a0 = np.where(self.latent, np.log(1.0 / n0), a0)            # latent ancestors start at ~1 individual
        self.a = torch.nn.Parameter(t(a0))
        self.log_scale = torch.nn.Parameter(t(math.log(n0)))
        self.beta = torch.nn.Parameter(t(np.zeros(inp.X.shape[1]) if beta0 is None else beta0))
        # u is held at 0 by default: from sequence counts alone (psi profiled) the likelihood is
        # flat along beta x (shape of u), since shares see only e^{u_t} (e^{f_g} - e^{f_h}), and the
        # lasso then shrinks beta by distorting u (NOTES s224). Fitting u needs case counts.
        self.u = torch.nn.Parameter(torch.zeros(T, dtype=_F64, device=device), requires_grad=fit_u)
        self.log_mu = torch.nn.Parameter(t(math.log(mu0)))
        self.log_mu2 = torch.nn.Parameter(t(math.log(mu0)))
        self.log_iota0 = torch.nn.Parameter(t(math.log(0.1)))
        self.clustered = phi0 is not None
        self.log_phi = torch.nn.Parameter(t(math.log(phi0 if phi0 is not None else 1.0)),
                                          requires_grad=self.clustered)
        # standing variation: a non-founder's initial mean is the mass the mutation process would
        # have accumulated from its parent over a shared pre-window time tau0 (weeks), so its
        # presence at t0 is tied to mu instead of being free (NOTES s224)
        # ages (G,): each genotype's own age at t0 in weeks (from its first sequence in the full
        # history). A state's standing mass is then mu q b N_parent x (its parent's age), with no
        # free time scale; tau0 becomes a multiplier on the ages, held at 1 unless fit_tau
        self.standing = bool(standing) or ages is not None
        self.ages = None
        if ages is not None:
            self.ages = t(np.asarray(ages, float))[self.par] * self.has_par
            tau0 = 1.0
        fit_tau = (ages is None) if fit_tau is None else fit_tau
        self.log_tau0 = torch.nn.Parameter(t(math.log(tau0)), requires_grad=self.standing and fit_tau)
        for name in fix:
            getattr(self, name).requires_grad_(False)

    @property
    def alpha(self):
        a = torch.where(self.founder, self.a, torch.full_like(self.a, NEG))
        return self.log_scale + a - torch.logsumexp(a, 0)

    def uc(self):
        """(T,) log transmission level, centred: mean R over the window is 1. Without case counts
        its level is not identified, and an uncentred u trades off against beta (selection
        strength is gamma e^u (e^{f_g} - e^{f_h})), so the lasso would shrink beta by raising u."""
        return self.u - self.u.mean()

    def fitness(self, states=True):
        """f_g, log relative reproduction number: (Gs,) over all states (a pool carries its
        parent's fitness), or (G,) over the genotypes."""
        f = torch.sparse.mm(self.X, (self.beta * self.fmask)[:, None]).squeeze(1) / (52.0 * self.gamma)
        return torch.cat([f, f[self.pool_par]]) if states and self.P else f

    def _ext(self, v, fill=0.0):
        """(G,) genotype vector -> (Gs,), the pools filled with `fill`."""
        return torch.cat([v, torch.full((self.P,), fill, dtype=v.dtype, device=v.device)]) if self.P else v

    def dispersion(self, n_t):
        """Sequencing dispersion factor c_t > 1 of a week with n_t sequences."""
        return 1.0 + (n_t - 1).clamp(min=0) / (1.0 + self.log_phi.exp()) + 1e-9

    def b_self(self, b):
        """Self-replication rate: b, or b (1 - mu_out) when mutation depletes the parent."""
        if not self.deplete:
            return b
        out = self.log_mu.exp() * self.q_total + (self.log_mu2.exp() if self.n_alt2 else 0.0)
        bs = b * torch.exp(torch.log1p(-out.clamp(max=0.999)))
        # a pool is the clade of its parent's unobserved mutants: its own mutants stay in it
        if self.P and getattr(self, "pool_keeps_mutants", True):
            bs = torch.cat([bs[:self.G], b[self.G:]])
        return bs

    def _coef(self):
        """(Gs,) per-transmission probability that a transmission of the parent produces this state."""
        return torch.exp(self.log_mu * self.ndiff) * self.q + self.log_mu2.exp() * self.w2

    def _imm(self, state, b):
        """Immigration of the week as a callable for zig_predict: Cox (parent count random,
        its filtered ZIG) for states with a parent, constant rate iota0 otherwise."""
        la, lb, k, th = state
        A = self._coef() * b[self.par]
        P = self.par
        hp = self.has_par > 0
        iota0 = self.log_iota0.exp()

        def f(lam, h):
            c = cox_immigration(lam, h, A, la[P], lb[P], k[P], th[P])
            e = immigration(lam, iota0.expand_as(lam), h)
            return tuple(torch.where(hp, x, y) for x, y in zip(c, e))
        return f

    def _inflow(self, mean, b):
        """(Gs,) immigration rate into each state: mutation from the parent (its mean times its
        birth rate) or the external rate."""
        src = b[self.par] * mean[self.par]
        mut = self._coef() * src
        return torch.where(self.has_par > 0, mut, self.log_iota0.exp().expand_as(mut))

    def filter(self, Y=None, return_state=False, state=None, u=None, per_genotype=False, scored=None):
        """Sum over weeks and genotypes of log p(y_gt | y_<t); optionally the final state.
        state: start from this ZIG state instead of the initial one (e.g. the end of the window);
        u: (n,) transmission levels for these weeks (default the fitted, centred u).
        per_genotype: return (Gs,) sums over weeks instead of the total.
        scored: (Gs,) bool, score only these states and profile psi over them alone (the other
        states still evolve), e.g. the observed genotypes, to condition on the genotype set as
        the MLR's renormalised shares do."""
        Y = self.Y if Y is None else Y
        f = self.fitness()
        uc = self.uc() if u is None else u
        la, lb, k, th = self.initial_state() if state is None else state
        kd = torch.full_like(f, self.gamma)
        ll = 0.0
        for t in range(Y.shape[0]):
            b = self.gamma * torch.exp(f + uc[t])
            if self.oracle_par is not None and t < len(self.oracle_par):
                src = self.oracle_par[t]
                if getattr(self, "oracle_mask", None) is not None:     # oracle for these parents only
                    src = torch.where(self.oracle_mask, src, (torch.exp(lb) * k * th)[:self.G])
                imm, iota = None, self._inflow(src, b)
            else:
                imm = self._imm((la, lb, k, th), b) if self.cox else None
                iota = None if self.cox else self._inflow(torch.exp(lb) * k * th, b)
            la, lb, k, th, mean = zig_predict(la, lb, k, th, self.b_self(b), kd, iota, imm=imm)
            n_t = Y[t].sum()
            psi = n_t / (mean.sum() if scored is None else mean[scored].sum())
            if self.oracle_psi is not None and t < len(self.oracle_psi):
                psi = self.oracle_psi[t]
            if self.clustered:
                l, la, lb, k, th = zig_update_nbc(la, lb, k, th, Y[t], psi, self.dispersion(n_t))
            else:
                l, la, lb, k, th = zig_update(la, lb, k, th, Y[t], psi)
            if scored is not None:
                l = torch.where(scored, l, torch.zeros_like(l))
            ll = ll + (l if per_genotype else l.sum())
        return (ll, (la, lb, k, th)) if return_state else ll

    def initial_state(self):
        """ZIG at t0: founders as zig_init(exp(alpha)); others an atom at 0."""
        nf = ~self.founder_s
        alpha = self._ext(self.alpha, NEG)
        if self.standing:
            # founders' means, then parents before children (iterated: chains are short)
            mf = torch.where(nf, torch.zeros_like(alpha), alpha.exp())
            b0 = self.gamma * torch.exp(self.fitness() + self.uc()[0])
            m = mf
            for _ in range(8):
                age = self.log_tau0.exp() if self.ages is None else self.ages * self.log_tau0.exp()
                m = torch.where(nf, self._inflow(m, b0) * age, mf)
            return zig_init(m.clamp(min=1e-300))
        m = torch.where(nf, torch.ones_like(alpha), alpha.exp())      # safe value off the founders (no NaN grads)
        la, lb, k, th = zig_init(m)
        return (torch.where(nf, torch.zeros_like(la), la), torch.where(nf, torch.full_like(lb, NEG), lb),
                torch.where(nf, torch.ones_like(k), k), torch.where(nf, torch.ones_like(th), th))

    def penalty_u(self):
        u = self.uc()
        d2 = u[2:] - 2 * u[1:-1] + u[:-2]
        return 0.5 * self.tau_u * (d2 * d2).sum() + self.ridge_u * (u * u).sum()

    def nll(self):
        return -self.filter()

    def smooth_loss(self):
        return self.nll() + self.penalty_u()

    def l1_terms(self):
        return [("beta", self.lam, self.inp.fmask)]

    @torch.no_grad()
    def summary(self):
        """Interpretable values: N (total effective infecteds at t0), Ne_tau_years (N / 2b, the
        coalescent timescale implied by the birth-death drift, in years), mu, mu2, implied_clock
        (HA1 mutant transmissions per individual per week, mu gamma x mean q mass of the edges
        actually fitted, compared with the calibrated clock), iota0 / N, phi."""
        N = float(self.log_scale.exp())
        return dict(N=N, Ne_tau_years=N / (2 * self.gamma * 52.0), mu=float(self.log_mu.exp()),
                    mu2=float(self.log_mu2.exp()), mu_gamma=float(self.log_mu.exp()) * self.gamma,
                    iota0_rel=float(self.log_iota0.exp()) / N,
                    phi=float(self.log_phi.exp()) if self.clustered else None,
                    nnz=int((self.beta != 0).sum()), latent=int(self.latent.sum()),
                    founders=int(self.founder_np.sum()), pools=self.P,
                    tau0_weeks=float(self.log_tau0.exp()) if self.standing else None,
                    ages=self.ages is not None)

    @torch.no_grad()
    def forecast_means(self, n_weeks, u_future=None):
        """(n_weeks, G) expected counts after the window, by the mean recursion (exact for the
        mean); u held at its last value unless u_future (n_weeks,) is given."""
        _, (la, lb, k, th) = self.filter(return_state=True)
        f = self.fitness()
        mean = torch.exp(lb) * k * th
        out = []
        for i in range(n_weeks):
            uu = self.uc()[-1] if u_future is None else u_future[i]
            b = self.gamma * torch.exp(f + uu)
            _, E, _, h = kendall(self.b_self(b), torch.full_like(b, self.gamma))
            mean = mean * E + self._inflow(mean, b) * h
            out.append(mean[:self.G])
        return torch.stack(out)

    @torch.no_grad()
    def heldout_predictive(self, Y_ho, scored=None):
        """Probabilistic score of held-out weeks right after the window: sum over genotypes of
        log p(y_{g, held-out weeks} | training data), parameters fixed, by running the filter on
        through those weeks (the chain rule of the joint predictive of the block; psi_t from the
        held-out weekly totals). Per held-out sequence. u held at its last fitted value.
        scored: (G,) bool over genotypes, score only these (pools are never scored then)."""
        Yh = torch.as_tensor(Y_ho, dtype=_F64, device=self.dev)
        n_ho = Yh.sum().clamp(min=1)
        Yh = torch.cat([Yh, Yh.new_zeros(len(Yh), self.P)], 1)
        _, st = self.filter(return_state=True)
        u = self.uc()[-1].expand(len(Yh))
        sc = None
        if scored is not None:
            sc = torch.as_tensor(np.concatenate([np.asarray(scored, bool), np.zeros(self.P, bool)]), device=self.dev)
        return (self.filter(Yh, state=st, u=u, scored=sc) / n_ho).item()

    @torch.no_grad()
    def heldout_ll(self, Y_ho):
        """Sum y log E[share] per sequence over held-out weeks right after the window, shares
        renormalised over the window genotypes (as mlr.heldout_ll)."""
        Yh = torch.as_tensor(Y_ho, dtype=_F64, device=self.dev)
        m = self.forecast_means(len(Yh))
        ls = torch.log(m.clamp(min=1e-300)) - torch.log(m.sum(1, keepdim=True))
        return ((Yh * ls).sum() / Yh.sum().clamp(min=1)).item()
