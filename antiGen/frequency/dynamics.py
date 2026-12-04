"""Building blocks of the frequency model's dynamics (NOTES s202).

Time is in generations throughout. A Wright-Fisher population of N_e haploid copies
with Poisson offspring has, in the branching limit, offspring variance 1 per
generation, so a rare lineage of n copies follows the Feller diffusion

    dn = s n dt + sqrt(sigma2 n) dW,    sigma2 = 1,

with s its selective advantage over the population mean. Everything here is torch
float64 so the fit can differentiate through it.
"""
from __future__ import annotations

import math

import numpy as np
import torch

_F64 = torch.float64


def _t(x):
    return torch.as_tensor(x, dtype=_F64)


def feller_scale(s, t, sigma2=1.0):
    """c(s, t) = sigma2 (e^{st} - 1) / (2 s), with the s -> 0 limit sigma2 t / 2."""
    s, t = _t(s), _t(t)
    st = s * t
    small = st.abs() < 1e-8
    safe_s = torch.where(small, torch.ones_like(s), s)
    c = sigma2 * torch.expm1(st) / (2 * safe_s)
    return torch.where(small, sigma2 * t / 2 * (1 + st / 2), c)


def feller_mu(x, s, t, sigma2=1.0):
    """The Poisson mean of the transition: n_t = 0 with probability exp(-mu)."""
    s, t = _t(s), _t(t)
    return _t(x) * torch.exp(s * t) / feller_scale(s, t, sigma2)


def feller_log_p0(x, s, t, sigma2=1.0):
    """log P(n_t = 0 | n_0 = x): extinction by time t."""
    return -feller_mu(x, s, t, sigma2)


def feller_survival(x, s, t, sigma2=1.0):
    return -torch.expm1(feller_log_p0(x, s, t, sigma2))


def feller_logpdf(y, x, s, t, sigma2=1.0):
    """log density of n_t = y > 0 given n_0 = x > 0 (the continuous part).

    n_t | survival is a Poisson(mu)-mixture of Gamma(k, c) for k >= 1, whose density
    sums to (1/c) sqrt(mu c / y) exp(-mu - y/c) I_1(2 sqrt(mu y / c)).
    """
    y = _t(y)
    c = feller_scale(s, t, sigma2)
    mu = feller_mu(x, s, t, sigma2)
    z = 2 * torch.sqrt(mu * y / c)
    return (-torch.log(c) + 0.5 * torch.log(mu * c / y) - mu - y / c
            + torch.log(torch.special.i1e(z)) + z)


def feller_mean(x, s, t):
    return _t(x) * torch.exp(_t(s) * _t(t))


def kimura_pfix(s, Ne):
    """Fixation probability of one new haploid copy with advantage s in N_e copies."""
    s, Ne = _t(s), _t(Ne)
    small = s.abs() < 1e-10
    safe = torch.where(small, torch.full_like(s, 1e-10), s)
    p = -torch.expm1(-2 * safe) / -torch.expm1(-2 * Ne * safe)
    return torch.where(small, 1 / Ne, p)


def riccati_step(v0, s, rho, tau, sigma2=1.0):
    """Exact solution of dv/dtau = rho + s v - (sigma2/2) v^2 from v0 >= 0 over tau.

    With D = sqrt(s^2 + 2 sigma2 rho) and roots a, b = (s +- D) / sigma2,
        v = (a (v0 - b) - b (v0 - a) E) / ((v0 - b) - (v0 - a) E),  E = exp(-D tau),
    whose denominator is positive for v0 >= 0 -- stable however stiff the step is.
    D = 0 (s = rho = 0) is v0 / (1 + sigma2 v0 tau / 2).
    """
    v0, s, rho = _t(v0), _t(s), _t(rho)
    D = torch.sqrt(s * s + 2 * sigma2 * rho)
    a, b = (s + D) / sigma2, (s - D) / sigma2
    E = torch.exp(-D * tau)
    den = (v0 - b) - (v0 - a) * E
    degenerate = D < 1e-12
    safe_den = torch.where(degenerate, torch.ones_like(den), den)
    v = (a * (v0 - b) - b * (v0 - a) * E) / safe_den
    return torch.where(degenerate, v0 / (1 + 0.5 * sigma2 * v0 * tau), v)


def p_sampled(s, rho, dt, sigma2=1.0):
    """Probability that one copy present at the start of each step leaves >= 1 sample.

    For a Feller lineage sampled as a Poisson process at per-copy rate rho(t), the
    probability of no sample after time u from one copy is exp(-v(u)), where
        -dv/dt = s(t) v - (sigma2 / 2) v^2 + rho(t),   v(t_end) = 0,
    the Laplace functional of a continuous-state branching process. s and rho are
    piecewise constant on steps of length dt (generations), so each step is solved
    exactly (riccati_step) going backward. s is a scalar or a (..., T) tensor, rho a
    (..., T) tensor of per-copy, per-generation sampling rates. Returns (..., T):
    p_sampled at each step's start.

    Descendants that are other genotypes are not counted as this genotype's samples,
    which is O(mutation rate).
    """
    rho = _t(rho)
    T = rho.shape[-1]
    s = _t(s).expand(rho.shape)
    v = torch.zeros(rho.shape[:-1], dtype=_F64)
    out = []
    for k in range(T - 1, -1, -1):
        v = riccati_step(v, s[..., k], rho[..., k], dt, sigma2)
        out.append(v)
    v_all = torch.stack(out[::-1], dim=-1)
    return -torch.expm1(-v_all)


def gw_p_sampled(s, q, gens):
    """p_sampled for the discrete Galton-Watson lineage (Poisson offspring, mean e^s).

    The week-level model of the emission: in step k the lineage reproduces for `gens`
    generations, then each copy is sampled independently with probability q_k (n_k / N_e
    for n_k sequences from N_e copies). One copy at the start of step k leaves no sample
    from then on with probability
        u_k = phi^(gens)((1 - q_k) u_{k+1}),   phi(z) = exp(e^{s_k} (z - 1)),   u_T = 1,
    phi being the offspring pgf. Exact for the branching limit of Wright-Fisher, where
    the Feller diffusion is not at a handful of copies: from one copy, one generation,
    GW extinction is e^{-1}, Feller's e^{-2}. s, q: (..., T). Returns (..., T): the
    probability of at least one sample, from one copy at each step's start.
    """
    q = _t(q)
    T = q.shape[-1]
    s = _t(s).expand(q.shape)
    u = torch.ones(q.shape[:-1], dtype=_F64)
    out = []
    for k in range(T - 1, -1, -1):
        lam = torch.exp(s[..., k])
        z = (1 - q[..., k]) * u
        for _ in range(gens):
            z = torch.exp(lam * (z - 1))
        u = z
        out.append(u)
    return 1 - torch.stack(out[::-1], dim=-1)


class CountGrid:
    """A grid over a lineage's copy number for the small regime (NOTES s202).

    Integer nodes 0..n_int (0 is extinction), then log-spaced nodes up to `top`, each
    standing for a bin. Transitions are the Poisson-offspring Galton-Watson process,
    exact at the integer nodes and bin-aggregated above them.
    """

    def __init__(self, top, n_int=64, n_log=160):
        ints = torch.arange(n_int + 1, dtype=_F64)
        if top > n_int + 1:
            logs = torch.logspace(math.log10(n_int + 1.5), math.log10(top), n_log, dtype=_F64)
            self.n = torch.cat([ints, logs])
        else:
            self.n = ints
        self.n_int = n_int
        # Bin [lo, hi) in integer copy numbers for each node: integer nodes are their own
        # integer; a log node's bin runs from midway below it to midway above it.
        mids = 0.5 * (self.n[1:] + self.n[:-1])
        lo = torch.cat([self.n[:1], torch.ceil(mids)])
        hi = torch.cat([torch.ceil(mids), torch.tensor([math.inf], dtype=_F64)])
        lo[: n_int + 1] = ints
        hi[: n_int + 1] = ints + 1
        if len(self.n) > n_int + 1:
            lo[n_int + 1] = n_int + 1
        self.lo, self.hi = lo, hi
        self.width = (hi.clamp(max=lo[-1] + 1) - lo).clamp(min=1)

    def _poisson_cdf(self, k, mu):
        """P(K <= k) for K ~ Poisson(mu); k may be -1 or inf."""
        k = k.expand_as(mu) if k.dim() < mu.dim() else k
        out = torch.special.gammaincc((k + 1).clamp(min=1e-300), mu.clamp(min=1e-300))
        out = torch.where(k < 0, torch.zeros_like(out), out)
        out = torch.where(torch.isinf(k), torch.ones_like(out), out)
        return torch.where(mu <= 0, (k >= 0).to(_F64), out)

    def kernel(self, s, gens=1, N=None):
        """(M, M) transition over `gens` generations, row = from-node.

        N None: Poisson offspring (the branching limit). N given: the exact WF marginal
        of one genotype given the population's mean fitness, Binomial(N, n e^s / N),
        which stays right when the genotype is not rare (NOTES s202).
        """
        if N is not None:
            from scipy.stats import binom
            n = self.n.numpy()
            p = np.clip(n * math.exp(s) / N, 0, 1)[:, None]
            hi = np.minimum(self.hi.numpy() - 1, N)[None, :]
            lo = (self.lo.numpy() - 1)[None, :]
            K = torch.as_tensor(binom.cdf(hi, N, p) - binom.cdf(lo, N, p), dtype=_F64)
            K = K.clamp(min=0)
            K = K / K.sum(1, keepdim=True)
            return torch.linalg.matrix_power(K, gens) if gens > 1 else K
        mu = (self.n * math.exp(s))[:, None].expand(-1, len(self.n))
        hi = (self.hi - 1)[None, :].expand_as(mu)
        lo = (self.lo - 1)[None, :].expand_as(mu)
        K = self._poisson_cdf(hi, mu) - self._poisson_cdf(lo, mu)
        K = K.clamp(min=0)
        K = K / K.sum(1, keepdim=True)
        return torch.linalg.matrix_power(K, gens) if gens > 1 else K


def cic_kernel(nodes, logm, gens=1):
    """Mean-preserving ("cloud-in-cell") Poisson-branching kernel on an arbitrary node grid.

    From n copies, one generation gives K ~ Poisson(n e^{logm}); each outcome value is split
    linearly between the two nodes bracketing it, so the expected copy number is exactly
    m n however coarse the grid. (Binning whole outcomes instead traps a slowly shrinking
    large lineage in its own bin -- it never decays -- NOTES s206.) Small means are
    enumerated exactly (integer nodes receive integer outcomes whole); large ones use a
    9-point Gauss-Hermite rule. Returns (M, M), row = from-node, over `gens` generations.
    """
    import numpy as np
    nd = np.asarray(nodes, dtype=np.float64)
    M = len(nd)
    m = float(np.exp(logm))
    K = np.zeros((M, M))
    gx, gw = np.polynomial.hermite_e.hermegauss(9)
    gw = gw / gw.sum()
    from scipy.stats import poisson
    for i, n in enumerate(nd):
        lam = n * m
        if lam <= 0:
            K[i, 0] = 1.0
            continue
        if lam < 40:
            kmax = int(lam + 12 * np.sqrt(lam) + 20)
            vals = np.arange(kmax + 1, dtype=np.float64)
            w = poisson.pmf(vals, lam)
        else:
            vals = np.maximum(lam + np.sqrt(lam) * gx, 0.0)
            w = gw
        j = np.clip(np.searchsorted(nd, vals, side="right") - 1, 0, M - 1)
        hi = np.clip(j + 1, 0, M - 1)
        span = np.where(hi > j, nd[hi] - nd[j], 1.0)
        a = np.where(hi > j, (vals - nd[j]) / span, 0.0).clip(0, 1)
        np.add.at(K[i], j, w * (1 - a))
        np.add.at(K[i], hi, w * a)
        K[i] /= K[i].sum()
    Kt = torch.as_tensor(K, dtype=_F64)
    return torch.linalg.matrix_power(Kt, gens) if gens > 1 else Kt


def cic_kernels(nodes, logm, gens=1, h_q=None, device="cpu"):
    """Vectorised mean-preserving Poisson-branching kernels for a batch of offspring means.

    nodes (M,); logm (B,) per-generation log offspring means. Outcomes from each node are
    enumerated exactly when the Poisson mean is < 40 and by a 9-point Gauss-Hermite rule
    otherwise, each split linearly between its bracketing nodes (expected copy number
    exactly m n). h_q (B,): if given, the kernel is conditioned on survival (Doob h-transform,
    h(n) = 1 - q^n, q the extinction probability) -- an established lineage's dynamics.
    Returns (B, M, M), row = from-node, over `gens` generations. (NOTES s206.)
    """
    nd = torch.as_tensor(nodes, dtype=_F64, device=device)
    M = nd.shape[0]
    lm = torch.as_tensor(logm, dtype=_F64, device=device)
    B = lm.shape[0]
    lam = nd[None, :] * torch.exp(lm)[:, None]                         # (B, M)
    kmax = 120
    kk = torch.arange(kmax + 1, dtype=_F64, device=device)
    # exact Poisson pmf at integers 0..kmax (used where lam < 40)
    lp = torch.xlogy(kk[None, None, :], lam[:, :, None]) - lam[:, :, None] - torch.lgamma(kk + 1)[None, None, :]
    w_small = torch.exp(lp)
    gx, gw = np.polynomial.hermite_e.hermegauss(9)
    gx = torch.as_tensor(gx, dtype=_F64, device=device)
    gw = torch.as_tensor(gw / gw.sum(), dtype=_F64, device=device)
    v_big = (lam[:, :, None] + torch.sqrt(lam)[:, :, None] * gx[None, None, :]).clamp(min=0)
    small = (lam < 40)[:, :, None]
    vals = torch.cat([kk.expand(B, M, -1), v_big], 2)                  # (B, M, kmax+1+9)
    wts = torch.cat([torch.where(small, w_small, torch.zeros_like(w_small)),
                     torch.where(small, torch.zeros_like(v_big), gw.expand(B, M, -1))], 2)
    j = (torch.searchsorted(nd, vals.reshape(-1), right=True) - 1).clamp(0, M - 1).reshape(vals.shape)
    hi = (j + 1).clamp(max=M - 1)
    span = torch.where(hi > j, nd[hi] - nd[j], torch.ones_like(vals))
    a = torch.where(hi > j, (vals - nd[j]) / span, torch.zeros_like(vals)).clamp(0, 1)
    K = torch.zeros(B, M, M, dtype=_F64, device=device)
    K.scatter_add_(2, j, wts * (1 - a))
    K.scatter_add_(2, hi, wts * a)
    K[:, 0, :] = 0
    K[:, 0, 0] = 1
    K = K / K.sum(2, keepdim=True).clamp(min=1e-300)
    if gens > 1:
        K = torch.linalg.matrix_power(K, gens)
    if h_q is not None:
        q = torch.as_tensor(h_q, dtype=_F64, device=device).clamp(0, 1 - 1e-12)
        h = -torch.expm1(nd[None, :] * torch.log(q)[:, None])          # 1 - q^n, (B, M)
        K = K * h[:, None, :] / h[:, :, None].clamp(min=1e-300)
        K[:, 0, :] = 0
        K[:, 0, 0] = 1
        K = K / K.sum(2, keepdim=True).clamp(min=1e-300)
    return K


def tilt(x, f, dt):
    """Exponential tilting by fitness f over dt generations, renormalised (last dim)."""
    w = torch.log(x) + dt * f
    return torch.softmax(w, dim=-1)


def wf_log_transition(N, s, gens=1):
    """Exact (N+1)x(N+1) log transition matrix of a 2-type haploid WF over `gens` generations.

    The mutant (advantage s) has i copies; one generation selects then draws
    Binomial(N, p'), p' = i e^s / (i e^s + N - i). For the gate's exact reference.
    """
    i = torch.arange(N + 1, dtype=_F64)
    p = i * math.exp(s) / (i * math.exp(s) + (N - i))
    p = p.clamp(0, 1)
    j = torch.arange(N + 1, dtype=_F64)
    logC = torch.lgamma(_t(N + 1.0)) - torch.lgamma(j + 1) - torch.lgamma(N - j + 1)
    pc = p[:, None]
    with torch.no_grad():
        L = logC[None, :] + torch.xlogy(j[None, :], pc) + torch.xlogy(N - j[None, :], 1 - pc)
    if gens == 1:
        return L
    P = torch.exp(L)
    Pk = torch.linalg.matrix_power(P, gens)
    return torch.log(Pk.clamp_min(1e-300))
