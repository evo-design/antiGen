"""Penalised multinomial logistic regression on genotype composition (NOTES s208).

Within a training window [t0, c), every genotype with at least one sequence gets

    eta_g(t) = alpha_g + f_g (t - t0),   f_g = x_g . beta   (per week),
    log x_g(t) = eta_g(t) - logsumexp_h eta_h(t),

alpha_g free (g's log share at t0), beta the site-aa coefficients with a smooth-L1 lasso.
Genotypes without a sequence in the window are left out (a free intercept would send them
to -inf). Everything stays on the log scale.

Emission variants (the user's ablation), all on the same predictor:
  E1 "multinomial":   -sum y log x                                    convex
  E2 "poisson":       y ~ Pois(exp(nu_t + eta)), nu_t free            convex, same (alpha, beta)
  E3 "negbin":        y ~ NB(exp(nu_t + eta), r), r fixed, nu_t free   convex (y mu - (y+r) log(r+e^mu))
  E4 "dirmult":       y_t ~ DirMult(n_t, phi x(t))                    not convex
  E5 "tempered":      (1/temp) x E1                                   convex (= rescaled lambda)
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import scipy.sparse as sp
import torch

_F64 = torch.float64
HA1_SITES = 329
EMISSIONS = ("multinomial", "poisson", "negbin", "dirmult", "tempered")


@dataclasses.dataclass
class MLRInputs:
    gids: np.ndarray          # (G,) genotype ids in the full tree
    Y: np.ndarray             # (T, G) counts, window weeks x window genotypes
    X: sp.csr_matrix          # (G, F) features of the window genotypes (constant columns dropped)
    feat_ids: np.ndarray      # (F,) column ids into the full feature matrix
    fmask: np.ndarray         # (F,) 1 free, 0 held at 0
    parent_local: np.ndarray  # (G,) index of the tree parent within the window set, -1 if absent
    logq: np.ndarray          # (G,) log q of g's mutation from its tree parent (nan if unknown)
    t0: int                   # first window week, in the source grid
    feature_names: list = None


def window_inputs(gd, t0, c, logq=None, mask_sites=(), gids=None):
    """MLRInputs for weeks [t0, c) of a GenotypeData's weekly grid."""
    C = gd.counts[:, t0:c].tocsr()
    if gids is None:
        gids = np.flatnonzero(np.asarray(C.sum(1)).ravel() > 0)
    Y = C[gids].toarray().T.astype(np.float64)
    Xf = gd.features[gids].tocsc()
    nnz = np.diff(Xf.indptr)
    keep = np.flatnonzero((nnz > 0) & (nnz < len(gids)))   # constant columns cancel in softmax
    X = Xf[:, keep].tocsr()
    names = [gd.feature_names[j] for j in keep]
    ms = set(mask_sites)
    fmask = np.array([0.0 if int(n[1:-1]) in ms else 1.0 for n in names])
    loc = -np.ones(gd.G, np.int64)
    loc[gids] = np.arange(len(gids))
    par = gd.parent[gids]
    parent_local = np.where(par >= 0, loc[np.maximum(par, 0)], -1)
    lq = np.full(len(gids), np.nan) if logq is None else np.asarray(logq)[gids]
    return MLRInputs(gids=gids, Y=Y, X=X, feat_ids=keep, fmask=fmask, parent_local=parent_local,
                     logq=lq, t0=t0, feature_names=names)


class MLRModel(torch.nn.Module):
    def __init__(self, inp: MLRInputs, emission="multinomial", lam=10.0, r=20.0, phi=100.0,
                 temp=1.0, eps=1e-4, device="cuda", fit_phi=False, time_scale=52.0,
                 arrival_lag=None):
        super().__init__()
        if emission not in EMISSIONS:
            raise ValueError(emission)
        self.inp, self.dev, self.emission = inp, device, emission
        self.lam, self.r, self.temp, self.eps = lam, r, temp, eps
        T, G = inp.Y.shape
        self.T, self.G = T, G
        t = lambda a, dt=_F64: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
        self.Y = t(inp.Y)
        self.n = self.Y.sum(1)
        self.N = float(self.n.sum())
        # time in units of time_scale weeks (default years): f and beta are per year, which
        # keeps alpha and f on comparable scales (per-week units made L-BFGS crawl)
        self.time_scale = time_scale
        self.weeks = torch.arange(T, dtype=_F64, device=device)
        Xc = inp.X.tocoo()
        self.X = torch.sparse_coo_tensor(np.vstack([Xc.row, Xc.col]), Xc.data, Xc.shape,
                                         dtype=_F64, device=device).coalesce()
        self.fmask = t(inp.fmask)
        # arrival mask: with arrival_lag = d, genotype g is absent from the composition before
        # (its first observed week - d), so its absence before arrival is not read as growth
        # (the emergence bias of a free intercept anchored at t0). None = no mask.
        self.arrival_lag = arrival_lag
        if arrival_lag is not None:
            first = np.argmax(inp.Y > 0, axis=0)
            self.start = t(np.maximum(first - arrival_lag, 0))
            self.absent = torch.arange(T, device=device)[:, None] < self.start[None, :]
        tot = inp.Y.sum(0)
        self.alpha = torch.nn.Parameter(t(np.log((tot + 0.5) / tot.sum())))
        self.beta = torch.nn.Parameter(torch.zeros(inp.X.shape[1], dtype=_F64, device=device))
        if emission in ("poisson", "negbin"):
            self.nu = torch.nn.Parameter(t(np.log(np.maximum(inp.Y.sum(1), 0.5))))
        self.log_phi = torch.nn.Parameter(t(math.log(phi)), requires_grad=fit_phi)

    def fitness(self):
        return torch.sparse.mm(self.X, (self.beta * self.fmask)[:, None]).squeeze(1)

    def eta(self, weeks=None):
        w = self.weeks if weeks is None else weeks
        return self.alpha[None, :] + self.fitness()[None, :] * (w[:, None] / self.time_scale)

    def log_shares(self, weeks=None):
        e = self.eta(weeks)
        if self.arrival_lag is not None and weeks is None:
            e = torch.where(self.absent, torch.full_like(e, -1e4), e)
        return e - torch.logsumexp(e, 1, keepdim=True)

    def nll(self):
        Y, on = self.Y, self.n > 0
        if self.emission in ("multinomial", "tempered"):
            v = -(Y * self.log_shares()).sum()
            return v / self.temp if self.emission == "tempered" else v
        if self.emission == "poisson":
            mu = self.nu[:, None] + self.eta()
            return ((torch.exp(mu) - Y * mu) * on[:, None]).sum()
        if self.emission == "negbin":
            mu = self.nu[:, None] + self.eta()
            # y mu - (y + r) log(r + e^mu) + r log r, written without cancellation
            sp_ = torch.nn.functional.softplus(mu - math.log(self.r))
            ll = Y * (mu - math.log(self.r) - sp_) - self.r * sp_
            return -(ll * on[:, None]).sum()
        # Dirichlet-multinomial per week (constant terms in y dropped)
        phi = self.log_phi.exp()
        a = phi * torch.exp(self.log_shares())
        yp = Y > 0
        term = torch.where(yp, torch.lgamma(Y + a) - torch.lgamma(a), torch.zeros_like(a)).sum(1)
        ll = torch.lgamma(phi) - torch.lgamma(self.n + phi) + term
        return -(ll * on).sum()

    def penalty(self):
        b = self.beta * self.fmask
        return self.lam * (torch.sqrt(b * b + self.eps ** 2) - self.eps).sum()

    def objective(self):
        return self.nll() + self.penalty()

    # hooks for fit(): beta under exact L1, the NLL as the smooth part
    def l1_terms(self):
        return [("beta", self.lam, self.inp.fmask)]

    def smooth_loss(self):
        return self.nll()


def fit(model, maxiter=20000, ftol=1e-13, gtol=1e-9, verbose=False):
    """Exact-L1 fit: every L1-penalised parameter p (model.l1_terms(): (name, lam, mask)) is
    split as p = u - v with u, v >= 0 and penalty lam * sum(u + v); everything else
    (model.smooth_loss(): the NLL plus any smooth penalty) goes to L-BFGS-B as is. Convex
    for the convex emissions; masked entries are bounded at 0. Returns the objective."""
    from scipy.optimize import minimize

    l1 = [(t[0], t[1], t[2], bool(t[3]) if len(t) > 3 else False) for t in model.l1_terms()]
    l1_names = {n for n, *_ in l1}
    params = dict(model.named_parameters())
    free = [(n, p) for n, p in params.items() if p.requires_grad and n not in l1_names]
    sizes = [p.numel() for _, p in free]
    nfree = sum(sizes)
    x0 = [p.detach().cpu().numpy().ravel() for _, p in free]
    bounds = [(None, None)] * nfree
    for n, lam, mask, nonneg in l1:
        b0 = params[n].detach().cpu().numpy().ravel()
        fm = np.broadcast_to(np.asarray(mask), params[n].shape).ravel() > 0
        x0 += [np.maximum(b0, 0), np.maximum(-b0, 0) * (not nonneg)]
        bounds += [(0, None) if m else (0, 0) for m in fm]
        bounds += [(0, None) if m and not nonneg else (0, 0) for m in fm]
    x0 = np.concatenate(x0)
    N = model.N

    def fg(x):
        xt = torch.as_tensor(x, dtype=_F64, device=model.dev)
        off = 0
        for (_, p), k in zip(free, sizes):
            p.data.copy_(xt[off:off + k].view_as(p))
            off += k
        pen, uv = 0.0, []
        for n, lam, *_ in l1:
            k = params[n].numel()
            u, v = xt[off:off + k], xt[off + k:off + 2 * k]
            off += 2 * k
            params[n].data.copy_((u - v).view_as(params[n]))
            pen += lam * float((u + v).sum())
        for p in model.parameters():
            p.grad = None
        loss = model.smooth_loss()
        loss.backward()
        g = [p.grad.cpu().numpy().ravel() for _, p in free]
        for n, lam, *_ in l1:
            gb = params[n].grad.cpu().numpy().ravel()
            g += [gb + lam, -gb + lam]
        return (loss.item() + pen) / N, np.concatenate(g) / N

    res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=ftol, gtol=gtol, maxcor=30))
    fg(res.x)
    if verbose:
        print(f"L-BFGS-B: {res.nit} iterations, {res.message}", flush=True)
    model.fit_result = res
    with torch.no_grad():
        return model.smooth_loss().item() + sum(lam * float(params[n].abs().sum()) for n, lam, *_ in l1)


@torch.no_grad()
def heldout_ll(model: MLRModel, Y_ho: np.ndarray, weeks_ho: np.ndarray):
    """Multinomial log-likelihood per sequence of held-out counts (T_ho, G) of the window's
    genotypes, at weeks (relative to t0) weeks_ho. Sequences of genotypes outside the window
    set are not in Y_ho, so shares renormalise over the known genotypes."""
    w = torch.as_tensor(weeks_ho, dtype=_F64, device=model.dev)
    ls = model.log_shares(w)
    Y = torch.as_tensor(Y_ho, dtype=_F64, device=model.dev)
    return ((Y * ls).sum() / Y.sum().clamp(min=1)).item()


@torch.no_grad()
def heldout_marginal_ll(model: MLRModel, Y_ho: np.ndarray, weeks_ho: np.ndarray, phi=None):
    """Probabilistic score of held-out counts (NOTES s224): sum over genotypes and weeks of
    log Binomial(y_gt; n_t, x_gt) (the multinomial's per-genotype marginals), or beta-binomial
    with concentration phi (the Dirichlet-multinomial's), per held-out sequence; full pmfs,
    constants included. Weeks are independent given the shares."""
    w = torch.as_tensor(weeks_ho, dtype=_F64, device=model.dev)
    x = torch.exp(model.log_shares(w)).clamp(1e-300, 1 - 1e-15)
    Y = torch.as_tensor(Y_ho, dtype=_F64, device=model.dev)
    n = Y.sum(1, keepdim=True)
    lc = torch.lgamma(n + 1) - torch.lgamma(Y + 1) - torch.lgamma(n - Y + 1)
    if phi is None:
        ll = lc + Y * torch.log(x) + (n - Y) * torch.log1p(-x)
    else:
        a, b = phi * x, phi * (1 - x)
        ll = lc + torch.lgamma(Y + a) + torch.lgamma(n - Y + b) - torch.lgamma(n + phi) \
            - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(torch.as_tensor(phi, dtype=_F64))
    return (ll.sum() / Y.sum().clamp(min=1)).item()


@torch.no_grad()
def clock_residuals(model: MLRModel):
    """rho_g = alpha_g - alpha_parent - log q(m_g | parent), for genotypes whose parent is in
    the window set and whose log q is known. Returns (index, rho)."""
    inp = model.inp
    a = model.alpha.detach().cpu().numpy()
    ok = (inp.parent_local >= 0) & np.isfinite(inp.logq)
    idx = np.flatnonzero(ok)
    return idx, a[idx] - a[inp.parent_local[idx]] - inp.logq[idx]


@torch.no_grad()
def full_log_shares(model: MLRModel, G_full: int):
    """(T, G_full) log shares with -inf for genotypes outside the window (for diagnose)."""
    out = np.full((model.T, G_full), -np.inf)
    out[:, model.inp.gids] = model.log_shares().cpu().numpy()
    return out


def simulate_mlr(G=300, F=200, T=104, n_week=200, frac_nonzero=0.1, beta_sd=0.03, seed=0):
    """Synthetic data from the MLR itself: a random tree of genotypes (each adds one feature
    to its parent's), sparse beta (per week), staggered arrivals through very negative
    intercepts. Returned beta is per year (x 52), matching MLRModel's default time_scale."""
    rng = np.random.default_rng(seed)
    parent = np.full(G, -1)
    feat = [set()]
    for g in range(1, G):
        parent[g] = rng.integers(0, g)
        feat.append(feat[parent[g]] | {int(rng.integers(0, F))})
    X = sp.lil_matrix((G, F))
    for g, s in enumerate(feat):
        for j in s:
            X[g, j] = 1.0
    X = X.tocsr()
    beta = np.zeros(F)
    nz = rng.random(F) < frac_nonzero
    beta[nz] = rng.normal(0, beta_sd, nz.sum())
    f = X @ beta
    arrive = np.sort(rng.integers(0, T, G))
    arrive[0] = 0
    alpha = -f * arrive - rng.uniform(4, 8, G)   # each starts around its arrival week
    alpha[0] = 0.0
    eta = alpha[None, :] + f[None, :] * np.arange(T)[:, None]
    p = np.exp(eta - eta.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    Y = np.stack([rng.multinomial(n_week, p[t]) for t in range(T)]).astype(float)
    return dict(Y=Y, X=X, beta=beta * 52.0, alpha=alpha, parent=parent, p=p)


def inputs_from_sim(sim):
    Y = sim["Y"]
    gids = np.flatnonzero(Y.sum(0) > 0)
    loc = -np.ones(Y.shape[1], np.int64)
    loc[gids] = np.arange(len(gids))
    par = sim["parent"][gids]
    Xg = sim["X"][gids]
    return MLRInputs(gids=gids, Y=Y[:, gids], X=Xg.tocsr(), feat_ids=np.arange(Xg.shape[1]),
                     fmask=np.ones(Xg.shape[1]), parent_local=np.where(par >= 0, loc[np.maximum(par, 0)], -1),
                     logq=np.full(len(gids), np.nan), t0=0)


def select_and_fit(gd, t0, c, logq=None, mask_sites=(), lams=(1, 3, 10, 30, 100, 300),
                   emission="multinomial", device="cuda", heldout_weeks=8, **kw):
    """Choose lambda by held-out log-likelihood on the window's last `heldout_weeks`, then
    refit [t0, c) at it. Returns (model, path)."""
    inp_tr = window_inputs(gd, t0, c - heldout_weeks, logq, mask_sites)
    Yho = gd.counts[inp_tr.gids][:, c - heldout_weeks:c].toarray().T.astype(float)
    path, warm = [], None
    for lam in lams:
        m = MLRModel(inp_tr, emission=emission, lam=lam, device=device, **kw)
        if warm is not None:
            with torch.no_grad():
                m.alpha.copy_(warm[0])
                m.beta.copy_(warm[1])
        fit(m)
        warm = (m.alpha.detach().clone(), m.beta.detach().clone())
        path.append(dict(lam=lam, heldout_ll=heldout_ll(m, Yho, np.arange(c - heldout_weeks - t0, c - t0)),
                         nnz=int((m.beta.abs() > 0).sum()), nit=int(m.fit_result.nit)))
    best = max(path, key=lambda d: d["heldout_ll"])["lam"]
    m = MLRModel(window_inputs(gd, t0, c, logq, mask_sites), emission=emission, lam=best,
                 device=device, **kw)
    fit(m)
    return m, path


# --------------------------------------------------------------------------------------
# Regional MLR (NOTES s209): one composition per region, shared fitness.
#
#   eta_{r,g}(t) = alpha_g + delta_{r,g} + f_g (t - t0),   y_{r,.}(t) ~ Mult(n_{r,t}, x_r(t))
#
# Sampling effort per region enters only through n_{r,t}, which is conditioned on.
# delta (region offsets of the intercept) is:
#   "none"   held at 0: per-region multinomials with shared shares, exactly the pooled MLR
#            (with region_weight: the weighted-likelihood ablation)
#   "ridge"  kappa * sum delta^2 (partial pooling toward alpha)
#   "l1"     kappa * sum |delta| (exact zeros: "this region matches the global intercept")
# All convex. The global composition is a pi-weighted mixture of the regional ones.
# --------------------------------------------------------------------------------------

DELTA_PENALTIES = ("none", "ridge", "l1")


@dataclasses.dataclass
class RegionalInputs:
    gids: np.ndarray          # (G,)
    Y: np.ndarray             # (R, T, G)
    X: sp.csr_matrix          # (G, F)
    feat_ids: np.ndarray
    fmask: np.ndarray
    parent_local: np.ndarray
    logq: np.ndarray
    t0: int
    feature_names: list = None
    A: np.ndarray = None      # (G, k) dense extra fitness covariates, unpenalised coefficients
    B: object = None          # (G, p) dense fitness features with ridge-penalised coefficients
                              # (e.g. the antiGen fitness-head probe, NOTES s213)


def regional_window_inputs(gd, Cr, t0, c, logq=None, mask_sites=(), gids=None):
    """RegionalInputs for weeks [t0, c); Cr is the list of (G_full, T) regional count
    matrices (geo.regional_counts). Genotypes: >= 1 sequence in the window in any region."""
    win = [M[:, t0:c].tocsr() for M in Cr]
    if gids is None:
        tot = sum(np.asarray(M.sum(1)).ravel() for M in win)
        gids = np.flatnonzero(tot > 0)
    base = window_inputs(gd, t0, c, logq, mask_sites, gids=gids)   # features, parents, logq
    Y = np.stack([M[gids].toarray().T.astype(np.float64) for M in win])
    return RegionalInputs(gids=gids, Y=Y, X=base.X, feat_ids=base.feat_ids, fmask=base.fmask,
                          parent_local=base.parent_local, logq=base.logq, t0=t0,
                          feature_names=base.feature_names)


class RegionalMLR(torch.nn.Module):
    def __init__(self, inp: RegionalInputs, lam=10.0, kappa=1.0, delta_pen="ridge",
                 region_weight=None, device="cuda", time_scale=52.0, mu=0.0, imm=None):
        super().__init__()
        if delta_pen not in DELTA_PENALTIES:
            raise ValueError(delta_pen)
        self.inp, self.dev, self.lam, self.kappa, self.delta_pen = inp, device, lam, kappa, delta_pen
        R, T, G = inp.Y.shape
        self.R, self.T, self.G = R, T, G
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=_F64, device=device)
        rw = np.ones(R) if region_weight is None else np.asarray(region_weight, float)
        self.rw = t(rw)
        self.Y = t(inp.Y) * self.rw[:, None, None]
        self.N = float(self.Y.sum())
        self.time_scale = time_scale
        self.weeks = torch.arange(T, dtype=_F64, device=device)
        Xc = inp.X.tocoo()
        self.X = torch.sparse_coo_tensor(np.vstack([Xc.row, Xc.col]), Xc.data, Xc.shape,
                                         dtype=_F64, device=device).coalesce()
        self.fmask = t(inp.fmask)
        tot = inp.Y.sum((0, 1))
        self.alpha = torch.nn.Parameter(t(np.log((tot + 0.5) / tot.sum())))
        self.delta = torch.nn.Parameter(torch.zeros(R, G, dtype=_F64, device=device),
                                        requires_grad=delta_pen != "none")
        self.beta = torch.nn.Parameter(torch.zeros(inp.X.shape[1], dtype=_F64, device=device))
        # optional extra covariates (e.g. antiGen path scores, NOTES s210), unpenalised
        self.A = None if inp.A is None else t(inp.A)
        if self.A is not None:
            self.gamma = torch.nn.Parameter(torch.zeros(self.A.shape[1], dtype=_F64, device=device))
        # optional ridge-penalised dense features: f += B theta, loss += mu |theta|^2
        self.mu = float(mu)
        self.B = None if inp.B is None else torch.as_tensor(inp.B, dtype=_F64, device=device)
        if self.B is not None:
            self.theta = torch.nn.Parameter(torch.zeros(self.B.shape[1], dtype=_F64, device=device))
        # optional cross-immunity (NOTES s222): eta -= C J_g(t), J the cumulative immunity
        # (immunity.Immunity); theta_imm >= 0 per HA1 site under a lasso of lam * C
        self.imm = imm
        if imm is not None:
            self.theta_imm = torch.nn.Parameter(torch.zeros(HA1_SITES, dtype=_F64, device=device))

    def fitness(self):
        f = torch.sparse.mm(self.X, (self.beta * self.fmask)[:, None]).squeeze(1)
        if self.A is not None:
            f = f + self.A @ self.gamma
        if self.B is not None:
            f = f + self.B @ self.theta
        return f

    def eta(self, weeks=None):
        """(R, T, G) linear predictor at weeks relative to t0."""
        w = self.weeks if weeks is None else weeks
        a = self.alpha[None, :] + self.delta                       # (R, G)
        e = a[:, None, :] + self.fitness()[None, None, :] * (w[None, :, None] / self.time_scale)
        if self.imm is not None:
            wi = w.round().long()
            if not torch.equal(wi.double(), w) or int(wi.min()) < 0 or int(wi.max()) > self.T:
                raise ValueError("with immunity, eta is defined at integer weeks 0..T only")
            J = self.imm.cumulative(self.theta_imm)                  # (G, T + 1)
            e = e - self.imm.C * J[:, wi].T[None]
        return e

    def growth_at_cutoff(self):
        """(G,) instantaneous growth per time_scale at week T (the cutoff): f, minus C I_g(c)
        with immunity (exposure frozen there)."""
        f = self.fitness()
        if self.imm is not None:
            f = f - self.imm.C * self.imm.at_cutoff(self.theta_imm)
        return f

    def log_shares(self, weeks=None):
        e = self.eta(weeks)
        return e - torch.logsumexp(e, 2, keepdim=True)

    def nll(self):
        return -(self.Y * self.log_shares()).sum()

    def smooth_loss(self):
        v = self.nll()
        if self.delta_pen == "ridge":
            v = v + self.kappa * (self.delta ** 2).sum()
        if self.B is not None:
            v = v + self.mu * (self.theta ** 2).sum()
        return v

    def l1_terms(self):
        t = [("beta", self.lam, self.inp.fmask)]
        if self.delta_pen == "l1":
            t.append(("delta", self.kappa, np.ones(1)))
        if self.imm is not None:
            t.append(("theta_imm", self.imm.lam * self.imm.C, self.imm.fmask, True))   # nonnegative
        return t


@torch.no_grad()
def regional_heldout_ll(model: RegionalMLR, Y_ho: np.ndarray, weeks_ho: np.ndarray):
    """Region-weighted multinomial log-likelihood per (weighted) sequence of held-out counts
    (R, T_ho, G) at weeks relative to t0."""
    w = torch.as_tensor(weeks_ho, dtype=_F64, device=model.dev)
    Y = torch.as_tensor(Y_ho, dtype=_F64, device=model.dev) * model.rw[:, None, None]
    return ((Y * model.log_shares(w)).sum() / Y.sum().clamp(min=1)).item()


def select_and_fit_regional(gd, Cr, t0, c, logq=None, mask_sites=(), lams=(0.3, 1, 3, 10, 30, 100),
                            kappas=(1.0,), delta_pen="ridge", region_weight=None, device="cuda",
                            heldout_weeks=8):
    """Choose (lambda, kappa) by held-out log-likelihood on the window's last
    `heldout_weeks` (lambda path warm-started within each kappa), then refit [t0, c).
    Returns (model, path)."""
    inp_tr = regional_window_inputs(gd, Cr, t0, c - heldout_weeks, logq, mask_sites)
    Yho = np.stack([M[inp_tr.gids][:, c - heldout_weeks:c].toarray().T.astype(float) for M in Cr])
    wk = np.arange(c - heldout_weeks - t0, c - t0)
    path = []
    for kappa in (kappas if delta_pen != "none" else (0.0,)):
        warm = None
        for lam in lams:
            m = RegionalMLR(inp_tr, lam=lam, kappa=kappa, delta_pen=delta_pen,
                            region_weight=region_weight, device=device)
            if warm is not None:
                with torch.no_grad():
                    for p, w in zip((m.alpha, m.delta, m.beta), warm):
                        p.copy_(w)
            fit(m)
            warm = tuple(p.detach().clone() for p in (m.alpha, m.delta, m.beta))
            path.append(dict(lam=lam, kappa=kappa, heldout_ll=regional_heldout_ll(m, Yho, wk),
                             nnz_beta=int((m.beta != 0).sum()), nnz_delta=int((m.delta != 0).sum()),
                             nit=int(m.fit_result.nit)))
    best = max(path, key=lambda d: d["heldout_ll"])
    m = RegionalMLR(regional_window_inputs(gd, Cr, t0, c, logq, mask_sites), lam=best["lam"],
                    kappa=best["kappa"], delta_pen=delta_pen, region_weight=region_weight,
                    device=device)
    fit(m)
    return m, path


@torch.no_grad()
def residual_momentum(m, L=8, k=2.0):
    """Residual momentum per genotype (NOTES s218): how much faster g grew over the last L
    weeks of the window than the fitted model says, per time_scale (per year).

        r_g = [log((O1 + k) / (E1 + k)) - log((O0 + k) / (E0 + k))] / (L / time_scale)

    O1, E1: observed and model-expected counts of g summed over regions in weeks [T-L, T);
    O0, E0 the same in [T-2L, T-L). Expected = n_rt x_rgt under the fitted shares. The
    pseudocount k shrinks genotypes with few sequences toward 0. Returns (G,) float64 torch.
    Works for RegionalMLR (R, T, G) and the single-region model (T, G)."""
    Y = m.Y if m.Y.dim() == 3 else m.Y[None]
    ls = m.log_shares()
    ls = ls if ls.dim() == 3 else ls[None]
    T = Y.shape[1]
    if 2 * L > T:
        raise ValueError(f"window of {T} weeks is shorter than 2L = {2 * L}")
    n = Y.sum(2, keepdim=True)
    E = n * torch.exp(ls)
    o1, e1 = Y[:, T - L:].sum((0, 1)), E[:, T - L:].sum((0, 1))
    o0, e0 = Y[:, T - 2 * L:T - L].sum((0, 1)), E[:, T - 2 * L:T - L].sum((0, 1))
    r = torch.log((o1 + k) / (e1 + k)) - torch.log((o0 + k) / (e0 + k))
    return r / (L / m.time_scale)
