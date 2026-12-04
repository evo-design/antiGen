"""SAEM for the establishment model: the latents are sampled, not maximised (NOTES s205).

Each lineage g has latents z_g = (class, start week k_g, size W_g):

  * established: entering at week k with share W / (N_e p_est) of the population then, and
    tilted by fitness after; its unnormalised log-size is
        B_g + G f_g t,   B_g = log W - log N_e - log p_est(k) + Lambda(k-1) - G f_g (k-1);
  * transient: a doomed Galton-Watson lineage; its trajectory is integrated (exact pgf
    likelihood), and its share, which hardly matters to the population, is its expected
    path.

Given z, the population is exact: Lambda(t) = log(1 + sum_est e^{B + G f t}) -
log(1 - X_tr(t)), every share (each parent's included) follows from it, and the complete-data
log-likelihood is a deterministic, differentiable function of (beta, N_e, mu). No plug-in
of expected values is needed anywhere, which is what broke the EM versions on H3N2
(NOTES s204).

One iteration:
  1. sample every lineage's (class, k) from its conditional given the current sample's
     population (the E-step's per-lineage terms, W integrated), then W ~ Gamma(Y+1, 1+A);
     all lineages at once given the previous draw (blocked Gibbs);
  2. recompute the population from the new sample;
  3. Adam step(s) on the complete-data log-likelihood, with a decaying step size;
     Polyak-average the parameters after burn-in.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .establishment import EstablishmentModel, p_establish, init_lambda_from_root, settle

_F64 = torch.float64


class SAEM:
    def __init__(self, model: EstablishmentModel, seed=0):
        self.m = model
        self.Gn, self.T = model.Gn, model.T
        dev = model.dev
        self.t = torch.arange(self.T, dtype=_F64, device=dev)
        torch.manual_seed(seed)
        C = torch.zeros(self.Gn, self.T, dtype=_F64, device=dev)
        C.index_put_((model.obs_g, model.obs_t), model.obs_y, accumulate=True)
        self.Ydense = C
        self.cls = torch.zeros(self.Gn, dtype=torch.bool, device=dev)   # True: established
        self.k = torch.zeros(self.Gn, dtype=torch.long, device=dev)
        self.logW = torch.zeros(self.Gn, dtype=_F64, device=dev)
        self.log_xtr = None  # (G, T) fixed-share lineages' log shares, from the last draw
        self.small = ((model.Y <= model.y_exact) if (model.grid_tr is not None and model.EST_GRID)
                      else torch.ones_like(model.Y, dtype=torch.bool))

    # -------------------------------------------------------------- population ----
    def composition(self, f, logNe):
        """Lambda (T,) and shares X (G, T) of the current sample; differentiable in f, N_e
        through the established lineages (transient shares are held at the draw)."""
        m, T, Gw = self.m, self.T, self.m.inp.G
        # The W formula is the population model only for established lineages with few samples;
        # many-sample lineages (either class) enter as fixed shares, like transients (s206).
        E = torch.nonzero(self.cls & self.small).squeeze(1)
        kE = self.k[E]
        fE = f[E]
        Xtr = torch.exp(self.log_xtr).sum(0) if self.log_xtr is not None else torch.zeros(T, dtype=_F64, device=m.dev)
        log1m = torch.log1p(-Xtr.clamp(max=0.99))
        zero = torch.zeros((), dtype=_F64, device=m.dev)
        B = torch.full((len(E),), -1e4, dtype=_F64, device=m.dev)
        # p_est at entry with the mean fitness the sampler used (the draw's), so a lineage
        # drawn as established keeps p_est > 0; floored at s = 1e-3 if f has moved since.
        pe = p_establish((fE - self.fbar_s[kE]).clamp(min=m.S_MIN_SIZE))
        lpe = torch.log(pe)
        Lam = []
        Lp = zero
        for t in range(T):
            ent = kE == t
            if bool(ent.any()):
                newB = self.logW[E] - logNe[t] - lpe + Lp - Gw * fE * (t - 1)
                B = torch.where(ent, newB, B)
            Lt = torch.logaddexp(zero, torch.logsumexp(B + Gw * fE * t, 0)) - log1m[t]
            Lam.append(Lt)
            Lp = Lt
        Lam = torch.stack(Lam)
        alive = self.t[None, :] >= kE[:, None].to(_F64)
        logxE = B[:, None] + Gw * fE[:, None] * self.t[None, :] - Lam[None, :]
        XE = torch.where(alive, torch.exp(logxE), torch.zeros_like(logxE))
        X = torch.exp(self.log_xtr) if self.log_xtr is not None else torch.zeros(self.Gn, T, dtype=_F64, device=m.dev)
        X = X.index_put((E,), XE)
        X = X.index_put((torch.tensor([0], device=m.dev),), torch.exp(-Lam)[None, :])
        return Lam, X, E, XE, alive

    # ------------------------------------------------------------------ sample ----
    @torch.no_grad()
    def sample(self, Lam, X):
        """Draw (class, k) per lineage from its conditional, then W | est ~ Gamma(Y+1, 1+A)."""
        m, T = self.m, self.T
        tr = m.terms(Lam=Lam, X=X)
        self.fbar_s = tr["fbar"].detach()
        # Children's emergence factors belong in the parent's conditional: a child emerging at
        # k_c contributes log x_parent(k_c), which under either class is separable in the
        # parent's start k -- n_children (log E[W | k] + c(k)) plus a constant -- and k after
        # the earliest child is impossible. Without this, unsampled ancestors (Y = 0) were
        # drawn late and transient, pinning their whole subtree to the first sampled week
        # (NOTES s206).
        par = m.parent.clamp(min=0)
        nch = torch.zeros(self.Gn, dtype=_F64, device=m.dev).index_add(
            0, par[1:], torch.ones(self.Gn - 1, dtype=_F64, device=m.dev))
        kmin = torch.full((self.Gn,), T, dtype=torch.long, device=m.dev).scatter_reduce(
            0, par[1:], self.k[1:], reduce="amin")
        Yp1 = (m.Y + 1)[:, None]
        lEW_e = torch.log(Yp1) - torch.nn.functional.softplus(tr["logA_est"])
        lEW_t = torch.log(Yp1) - torch.nn.functional.softplus(tr["logA_tr"])
        late = self.t[None, :] > kmin[:, None].to(_F64)
        has = (nch > 0)[:, None]
        ch_e = torch.where(has, nch[:, None] * (lEW_e + tr["c_est"]), torch.zeros_like(lEW_e))
        ch_t = torch.where(has, nch[:, None] * (lEW_t + tr["c_tr"]), torch.zeros_like(lEW_t))
        ninf = torch.full_like(ch_e, -math.inf)
        l_est = torch.where(late & has, ninf, tr["l_est"] + ch_e) if self.children_in_conditional else tr["l_est"]
        l_tr = torch.where(late & has, ninf, tr["l_tr"] + ch_t) if self.children_in_conditional else tr["l_tr"]
        logits = torch.cat([l_est, l_tr], 1)                           # (G, 2T)
        ok = torch.isfinite(logits).any(1)
        gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-300, 1)))
        noisy = torch.where(torch.isfinite(logits), logits + gumbel, torch.full_like(logits, -math.inf))
        j = torch.argmax(noisy, 1)
        k = torch.where(j < T, j, j - T)
        k[0] = 0
        # Parent before child: a lineage drawn to start before its parent's (new) start is
        # re-drawn from its conditional restricted to k >= the parent's; repeat down the tree.
        par = m.parent.clamp(min=0)
        cols = torch.arange(2 * T, device=m.dev) % T
        for _ in range(200):
            bad = (k < k[par]) & (m.parent >= 0)
            if not bool(bad.any()):
                break
            rows = torch.nonzero(bad).squeeze(1)
            sub = torch.where(cols[None, :] >= k[par[rows]][:, None], noisy[rows],
                              torch.full_like(noisy[rows], -math.inf))
            jr = torch.argmax(sub, 1)
            fin = torch.isfinite(sub.gather(1, jr[:, None])[:, 0])
            j[rows] = torch.where(fin, jr, j[rows])
            k = torch.where(j < T, j, j - T)
            k[0] = 0
        cls = (j < T) & ok
        cls[0] = False
        # a lineage with no finite option this draw keeps its previous (valid) state
        if getattr(self, "_drawn", False):
            cls = torch.where(ok, cls, self.cls)
            k = torch.where(ok, k, self.k)
        else:
            k = torch.where(ok, k, torch.as_tensor(m.k_lower, device=m.dev).long())
        self._drawn = True
        A = torch.exp(tr["logA_est"].gather(1, k[:, None])[:, 0])
        W = torch.distributions.Gamma(m.Y + 1, 1 + A).sample()
        self.cls, self.k = cls, k
        self.logW = torch.log(W.clamp(min=1e-300))
        # transient shares: expected path from k with posterior-mean W
        lEW_tr = torch.log(m.Y + 1) - torch.nn.functional.softplus(tr["logA_tr"].gather(1, k[:, None])[:, 0])
        c_tr = tr["c_tr"].gather(1, k[:, None])[:, 0]
        lx = lEW_tr[:, None] + c_tr[:, None] + tr["Mc"] - m.log_Ne.detach()[None, :]
        fixed = (~cls) | (~self.small)
        istr = fixed[:, None] & (self.t[None, :] >= k[:, None].to(_F64))
        istr[0] = False
        if m.grid_tr is not None:  # many-sample transients: their smoothed observed share
            gg = m.grid_tr.g
            lx[gg] = torch.log(m.grid_share.clamp(min=1e-300))
        self.log_xtr = torch.where(istr, lx, torch.full_like(lx, -math.inf))
        self.refresh_W(self.w_sweeps)
        return cls.sum().item()

    w_sweeps = 3
    children_in_conditional = True

    @torch.no_grad()
    def refresh_W(self, sweeps):
        """Re-draw established sizes against the population they imply: W | y ~ Gamma(Y+1,
        1 + A) with A from the *current* composition, not the previous draw's. Without this
        the stale A biased d/dlog N_e at the truth by -724 per draw (NOTES s205)."""
        m = self.m
        f = torch.sparse.mm(m.X, m.beta_value()[:, None])[:, 0]
        for _ in range(sweeps):
            _, _, E, XE, alive = self.composition(f, m.log_Ne)
            if len(E) == 0:
                return
            A = (m.n[None, :] * torch.where(alive, XE, torch.zeros_like(XE))).sum(1) / torch.exp(self.logW[E])
            W = torch.distributions.Gamma(m.Y[E] + 1, 1 + A).sample()
            self.logW[E] = torch.log(W.clamp(min=1e-300))

    # -------------------------------------------------------------- likelihood ----
    def complete_loglik(self):
        """log p(y, z | beta, N_e, mu) up to terms constant in the parameters."""
        m, Gw = self.m, self.m.inp.G
        f = torch.sparse.mm(m.X, m.beta_value()[:, None])[:, 0]
        Lam, X, E, XE, alive = self.composition(f, m.log_Ne)
        tr = m.terms(Lam=Lam, X=X)
        g = torch.arange(self.Gn, device=m.dev)
        kk = self.k[:, None]
        base = tr["base"].gather(1, kk)[:, 0]
        pe = tr["pe_prior"].gather(1, kk)[:, 0]
        l_tr = tr["l_tr"].gather(1, kk)[:, 0]
        # established: emergence + class + Poisson emission given W
        n = m.n[None, :]
        y = self.Ydense[E]
        # negative-binomial emission around the deterministic path (log y! dropped, as in the
        # Poisson convention): lgamma(y+r) - lgamma(r) + r log(r/(r+mu)) + y log(mu/(r+mu))
        r = torch.exp(m.log_r)
        mu_ = (n * XE).clamp(min=1e-300)
        nb = (torch.lgamma(y + r) - torch.lgamma(r) + r * (torch.log(r) - torch.log(r + mu_))
              + y * (torch.log(mu_) - torch.log(r + mu_)))
        em = torch.where(alive, nb, torch.zeros_like(XE)).sum(1)
        t_est = base[E] + torch.log(pe[E].clamp(min=1e-300)) + em
        Eg = torch.nonzero(self.cls & ~self.small).squeeze(1)
        t_est = torch.cat([t_est, tr["l_est"].gather(1, kk)[:, 0][Eg]])
        Tr = torch.nonzero(~self.cls).squeeze(1)
        Tr = Tr[Tr > 0]
        t_tr = l_tr[Tr]
        # A non-finite term means the draw is impossible under the current parameters (the
        # usual case: the parent has no share at the drawn start). It is dropped from this
        # step's likelihood and gradient and counted; the next draw replaces it.
        fe, ft = torch.isfinite(t_est), torch.isfinite(t_tr)
        par_dead = ~torch.isfinite(base)
        self.nonfinite = dict(est=int((~fe).sum()), tr=int((~ft).sum()),
                              parent_absent=int(par_dead[torch.cat([E, Eg])][~fe].sum() + par_dead[Tr][~ft].sum()))
        ll_est = torch.where(fe, t_est, torch.zeros_like(t_est)).sum()
        ll_tr = torch.where(ft, t_tr, torch.zeros_like(t_tr)).sum()
        with torch.no_grad():
            em_f = torch.where(fe[:len(em)], em, torch.zeros_like(em)).sum().item()
            self.components = dict(est_emerge=ll_est.item() - em_f, est_emission=em_f, tr=ll_tr.item(),
                                   root=m.root_loglik(Lam).item(), unseen=-tr["unseen"].item(),
                                   n_est=len(E) + len(Eg), n_tr=len(Tr))
        return (ll_est + ll_tr + m.root_loglik(Lam) - tr["unseen"] - m.ne_penalty(),
                Lam.detach(), X.detach())


def run(model: EstablishmentModel, iters=300, burn=100, lr=0.01, lr_beta=0.002, lasso=5.0,
        eps=1e-4, retab=20, steps=1, decay=0.6, seed=0, log_every=10, init_e=40, warmup=10):
    """SAEM: sample latents, take `steps` Adam steps on the complete-data likelihood (step
    size lr / (1 + i / burn)^decay after burn-in), Polyak-average after burn-in."""
    m = model
    init_lambda_from_root(m)
    m.tabulate()
    settle(m, init_e)
    m.f_post = None          # terms() must use the Lambda / shares it is given
    m.tabulate()
    sa = SAEM(m, seed=seed)
    Lam, X = m.Lam.clone(), m.xbar.clone()
    opt = torch.optim.Adam([{"params": [m.beta], "lr": lr_beta},
                            {"params": [m.log_Ne, m.log_mu, m.log_r], "lr": lr}])
    base_lrs = [g["lr"] for g in opt.param_groups]
    avg = None
    n_avg = 0
    skipped = 0
    hist = []
    t0 = time.time()
    for i in range(iters):
        if i % retab == 0 and i > 0:
            m.Lam, m.xbar = Lam, X
            m.tabulate()
        n_est = sa.sample(Lam, X)
        scale = 1.0 if i < burn else (1 + (i - burn) / burn) ** (-decay)
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * scale
        for _ in range(steps):
            opt.zero_grad()
            if i < warmup:  # sampling-only warm-up: let the draws untangle the initial tree
                with torch.no_grad():
                    ll, Lam, X = sa.complete_loglik()
                break
            ll, Lam, X = sa.complete_loglik()
            loss = -ll + lasso * torch.sqrt(m.beta_value() ** 2 + eps ** 2).sum()
            if not torch.isfinite(loss):
                skipped += 1
                break
            loss.backward()
            # a draw with an impossible term can leave NaN in the gradient even where the term
            # itself was masked out; skip such steps rather than poison the parameters
            if not all(torch.isfinite(p.grad).all() for p in (m.beta, m.log_Ne, m.log_mu, m.log_r)
                       if p.grad is not None):
                skipped += 1
                opt.zero_grad()
                break
            opt.step()
        ll = ll.detach()  # release the graph before the next draw
        with torch.no_grad():
            cur = torch.cat([m.beta.detach(), m.log_Ne.detach(), m.log_mu.detach()[None]])
            if i >= burn:
                avg = cur.clone() if avg is None else avg + (cur - avg) / (n_avg + 1)
                n_avg += 1
        lne = m.log_Ne.detach()
        rec = dict(it=i, ll=ll.item(), skipped=skipped, N_e=math.exp(lne.mean().item()), N_e_min=math.exp(lne.min().item()),
                   N_e_max=math.exp(lne.max().item()), mu=math.exp(m.log_mu.item()), r=math.exp(m.log_r.item()),
                   n_est=n_est, max_beta=m.beta_value().abs().max().item(), **sa.nonfinite)
        hist.append(rec)
        if i % log_every == 0 or i == iters - 1:
            print(f"it {i:4d}  complete ll {rec['ll']:.1f}  N_e {rec['N_e']:.4g} "
                  f"[{rec['N_e_min']:.3g}, {rec['N_e_max']:.3g}]  mu {rec['mu']:.3g}  r {rec['r']:.3g}  "
                  f"established {n_est}  max|beta| {rec['max_beta']:.3f}  nonfinite "
                  f"{rec['est']}+{rec['tr']} (parent absent {rec['parent_absent']})  skipped {skipped}  "
                  f"{time.time() - t0:.0f}s", flush=True)
    if avg is not None:
        with torch.no_grad():
            nb, T = m.beta.numel(), m.T
            m.beta.copy_(avg[:nb])
            m.log_Ne.copy_(avg[nb:nb + T])
            m.log_mu.fill_(avg[nb + T].item())
    return hist, sa
