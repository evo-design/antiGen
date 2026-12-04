"""Genotype counts as independent SIR-type curves under a shared immune landscape (NOTES s207).

Every genotype g on the tree has an effective infection curve I_g(t) on a weekly grid:

    log R_g(t) = a(t) + eta_g - h_{pool(g)}(t),   r_g(t) = gamma (R_g(t) - 1)  per week,
    I_g(t)     = A_g exp(int_{tau_g}^t r_g),   0 before tau_g,

with a(t) a shared seasonal log-R (RW2 penalty), eta_g = x_g . b intrinsic transmissibility
(site-aa features, lasso), h the cross-immunity of g's susceptible pool (pools.py).

Start size. A_g = 1 / p_obs,g(tau_g): the expected size of a lineage that is observed,
given it is. p_obs is the probability that one infection leaves >= 1 sample (or founds a
sampled child genotype), from the backward Riccati of a linear birth-death process with
birth gamma R, death gamma and observation rate rho:

    dw/dtau' = rho + (b - gamma - rho) w - b w^2,  w(T_end) = 0,   b = gamma R,

which is dynamics.riccati_step with s = b - gamma - rho, sigma2 = 2b. Subcritical, A gives
exactly one expected sample per tracked curve; supercritical, A ~ 1/(1 - 1/R), the expected
size of a surviving lineage (so tau is the introduction time, not a time shifted to absorb
the survivor's head start). A soft cap A_max guards the data end, where p_obs -> 0.

Introductions. tau_g is the first observed introduction of g's mutation from its parent,
a Poisson process of intensity lambda_g(u) = mu q_g I_parent(u) p_obs,g(u). Its log density
is log lambda(tau) - int_{tau_parent}^{tau} lambda. Unobserved one-step neighbours enter as
a compensator, -sum_pi int mu (1 - sum_children q) I_pi p_obs,pi.

Three kinds of genotype:
  founders  (subtree first sampled within `founder_weeks` of the origin, so all ancestors
            too): curve from the origin with a free initial size, no tau;
  tracked   (internal, or a leaf with > leaf_max_tips sequences): tau a parameter;
  leaves    (the rest): tau summed out on the weekly grid, Poisson emission.

Emission: y_g(t) ~ NB(psi(t) Ibar_g(t), r), Ibar the week's integral of I, psi(t) profiled
as n_t / sum_g Ibar_g(t). Only psi*I and mu*I are identified; the scale is anchored by a
penalty on mean_t log sum_g Ibar_g(t) at log I_star.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import scipy.sparse as sp
import torch

from .dynamics import riccati_step
from . import pools as fp

_F64 = torch.float64
NEG = -1e4  # finite stand-in for log 0 (keeps where() gradients clean)


@dataclasses.dataclass
class SIRInputs:
    parent: np.ndarray       # (G,) -1 at the root
    U: np.ndarray            # (G,) weeks from the origin: latest possible tau (first sample in subtree)
    counts: sp.csr_matrix    # (G, T)
    n_week: np.ndarray       # (T,)
    X: sp.csr_matrix         # (G, F) site-aa features
    logq: np.ndarray         # (G,) log q of g's mutation from its parent
    pools: fp.Pools
    C_land: np.ndarray       # (P, T) decayed cumulative pool shares (plug-in landscape)
    x_land: np.ndarray       # (P, T) smoothed pool shares (initialisation, diagnostics)
    feature_names: list = None
    feature_mask: np.ndarray = None  # (F,) 1 = free, 0 = held at 0 (passage mask)
    site_names: list = None   # (S,) escape-site labels
    x_pre: np.ndarray = None  # (P, T0) smoothed empirical pool shares before the window
    omega: float = 1.0 / 208  # waning used to build C_land


def _log_phi(r, d):
    """log of int_0^d exp(r u) du, stable for r -> 0 and d > 0."""
    x = r * d
    small = x.abs() < 1e-6
    xs = torch.where(small, torch.ones_like(x), x)
    val = torch.where(small, 0.5 * x, torch.log(torch.expm1(xs) / xs))
    return torch.log(d) + val


def _soft_cap(x, cap):
    return cap - torch.nn.functional.softplus(cap - x)


def riccati_p_obs(b, gamma, rho):
    """(G, T+1) p_obs at each week start; b, rho (G, T) per-week birth and observation rates."""
    G, T = b.shape
    rho = rho.expand(G, T)
    # unbind once: indexing a column per step would allocate a full (G, T) gradient per step
    bs, rs = b.T.unbind(0), rho.T.unbind(0)
    w = torch.zeros(G, dtype=b.dtype, device=b.device)
    out = [w]
    for k in range(T - 1, -1, -1):
        w = riccati_step(w, bs[k] - gamma - rs[k], rs[k], 1.0, 2 * bs[k])
        out.append(w)
    return torch.stack(out[::-1], 1).clamp(1e-300, 1.0)


class SIRModel(torch.nn.Module):
    def __init__(self, inp: SIRInputs, device="cuda", gamma=2.0, I_star=1e4, A_max_frac=0.01,
                 founder_weeks=26, leaf_max_tips=20, escape="lit", bmax=0.3, a_rw2_sd=0.01,
                 lasso_b=10.0, lasso_w=10.0, scale_pen=10.0, log_mu=0.0, log_r=math.log(20.0),
                 r_max=3.0, children_in_p=True, r_min=0.0, learn_omega=False):
        super().__init__()
        self.inp, self.dev = inp, device
        self.gamma, self.I_star, self.A_max = gamma, I_star, A_max_frac * I_star
        self.bmax, self.a_rw2_sd, self.r_max = bmax, a_rw2_sd, r_max
        self.lasso_b, self.lasso_w, self.scale_pen = lasso_b, lasso_w, scale_pen
        self.escape, self.children_in_p, self.r_min = escape, children_in_p, r_min
        G, T = inp.counts.shape
        self.G, self.T = G, T
        t = lambda a, dt=_F64: torch.as_tensor(np.asarray(a), dtype=dt, device=device)

        parent = inp.parent
        U = np.minimum(inp.U, T - 1e-6)
        self.U_np = U
        self.n_tips = np.asarray(inp.counts.sum(1)).ravel()
        has_kids = np.zeros(G, bool)
        has_kids[parent[parent >= 0]] = True
        founder = U < founder_weeks
        founder[0] = True
        for g in range(G - 1, 0, -1):         # ancestors of founders are founders
            if founder[g]:
                founder[parent[g]] = True
        tracked_nf = ~founder & (has_kids | (self.n_tips > leaf_max_tips))
        leaf = ~founder & ~tracked_nf
        if (~founder[parent[tracked_nf | leaf]] & ~tracked_nf[parent[tracked_nf | leaf]]).any():
            raise ValueError("a parent is a summed-out leaf")
        self.F_idx = np.flatnonzero(founder)
        self.N_idx = np.flatnonzero(tracked_nf)
        self.M_idx = np.flatnonzero(leaf)
        self.trk = np.concatenate([self.F_idx, self.N_idx])   # tracked rows: founders then N
        row_of = -np.ones(G, np.int64)
        row_of[self.trk] = np.arange(len(self.trk))
        self.row_of = row_of
        nF = len(self.F_idx)

        # levels of tracked non-founders, so tau_child >= tau_parent can be built in order
        depth = np.zeros(G, np.int64)
        for g in self.N_idx:                   # ids are topologically sorted
            p = parent[g]
            depth[g] = depth[p] + 1 if tracked_nf[p] else 0
        nd = int(depth[self.N_idx].max()) + 1 if len(self.N_idx) else 0
        self.levels = [(t(self.N_idx[depth[self.N_idx] == d], torch.long),
                        t(np.flatnonzero(depth[self.N_idx] == d), torch.long)) for d in range(nd)]

        # tensors
        self.parent_t = t(np.maximum(parent, 0), torch.long)
        self.U_t = t(U)
        self.logq = t(np.where(parent >= 0, inp.logq, 0.0))
        q = np.exp(np.where(parent >= 0, inp.logq, -np.inf))
        qkids = np.zeros(G)
        np.add.at(qkids, parent[1:], q[1:])
        self.q_unseen = t(np.clip(1 - qkids, 1e-12, 1))
        self.n_week = t(inp.n_week)
        Y = inp.counts.tocsr().astype(np.float64)
        self.Y_trk = t(Y[self.trk].toarray())
        self.Y_leaf = t(Y[self.M_idx].toarray())
        Xc = inp.X.tocoo()
        self.X = torch.sparse_coo_tensor(np.vstack([Xc.row, Xc.col]), Xc.data, Xc.shape,
                                         dtype=_F64, device=device).coalesce()
        Fn = inp.X.shape[1]
        self.fmask = t(np.ones(Fn) if inp.feature_mask is None else inp.feature_mask)
        self.pool_of = t(inp.pools.pool_of, torch.long)
        self.C_land = t(inp.C_land)
        self.learn_omega = learn_omega
        pre = inp.x_pre if inp.x_pre is not None else np.zeros((inp.pools.P, 0))
        self.T0 = pre.shape[1]
        self.x_full = t(np.concatenate([pre, inp.x_land], 1))
        if learn_omega:
            self.log_omega = torch.nn.Parameter(t(math.log(inp.omega)))

        # parameters
        self.b = torch.nn.Parameter(torch.zeros(Fn, dtype=_F64, device=device))
        self.log_kappa = torch.nn.Parameter(t(math.log(1e-4)))
        S = inp.pools.S
        if escape == "lit":
            self.log_D = torch.nn.Parameter(t(math.log(2.0)))
        else:
            self.w_raw = torch.nn.Parameter(torch.full((S,), -1.0, dtype=_F64, device=device))
        self.log_mu = torch.nn.Parameter(t(log_mu))
        self.log_r = torch.nn.Parameter(t(log_r))
        n_early = np.asarray(inp.counts[:, :founder_weeks].sum(1)).ravel()[self.F_idx]
        tot = max(n_early.sum(), 1.0)
        ell0 = np.log(I_star * (n_early + 0.02) / tot)
        self.ell = torch.nn.Parameter(t(ell0))
        # tau init: 4 weeks before the first sample, inside [tau_parent, U]
        tau0 = np.zeros(G)
        z0 = np.zeros(len(self.N_idx))
        pos = {g: i for i, g in enumerate(self.N_idx)}
        for g in self.N_idx:
            lo = tau0[parent[g]]
            want = max(lo, U[g] - 4.0)
            fr = np.clip((want - lo) / max(U[g] - lo, 1e-9), 0.02, 0.98)
            tau0[g] = lo + fr * (U[g] - lo)
            z0[pos[g]] = math.log(fr / (1 - fr))
        self.z = torch.nn.Parameter(t(z0))
        with torch.no_grad():
            h0 = self.immunity()
            xl = t(inp.x_land)
            a0 = (xl * h0).sum(0) / xl.sum(0).clamp(min=1e-12)
        self.a = torch.nn.Parameter(a0.clone())

        # buffers carried between passes (detached): psi, children's founding rate, leaf weights
        self.psi_prev = self.n_week / I_star
        self.child_rate = torch.zeros(G, T, dtype=_F64, device=device)
        self.leaf_logw = None

    # ------------------------------------------------------------------ pieces ----
    def beta_value(self):
        return self.bmax * torch.tanh(self.b / self.bmax) * self.fmask

    def escape_weights(self):
        if self.escape == "lit":
            return torch.full((self.inp.pools.S,), 1.0, dtype=_F64, device=self.dev) / self.log_D.exp()
        return torch.nn.functional.softplus(self.w_raw)

    def immunity(self):
        """(P, T) h_p(t) = kappa sum_q exp(-d_pq) C_q(t)."""
        d = self.inp.pools.distance(self.escape_weights(), device=self.dev)
        return self.log_kappa.exp() * (torch.exp(-d) @ self.landscape())

    def landscape(self):
        """(P, T) C_q(t) = sum_{u<t} exp(-omega (t-u)) x_q(u); fixed unless omega is learned."""
        if not self.learn_omega:
            return self.C_land
        om = self.log_omega.exp().clamp(1e-4, 0.5)
        u = torch.arange(self.x_full.shape[1], dtype=_F64, device=self.dev)
        S = torch.cumsum(torch.exp(om * u) * self.x_full, 1) - torch.exp(om * u) * self.x_full
        return (torch.exp(-om * u) * S)[:, self.T0:]

    def taus(self):
        tau = torch.zeros(self.G, dtype=_F64, device=self.dev)
        for idx, pos in self.levels:
            lo = tau[self.parent_t[idx]]
            val = lo + torch.sigmoid(self.z[pos]) * (self.U_t[idx] - lo)
            tau = tau.index_put((idx,), val)
        return tau

    # ------------------------------------------------------------------ forward ---
    def forward(self, update_buffers=True):
        T, gam, dev = self.T, self.gamma, self.dev
        eta = torch.sparse.mm(self.X, self.beta_value()[:, None]).squeeze(1)
        H = self.immunity()
        logR = (self.a[None, :] + eta[:, None] - H[self.pool_of]).clamp(-3.0, 3.0)
        R = logR.exp()
        r = (gam * (R - 1)).clamp(max=self.r_max)
        logE = torch.cat([torch.zeros(self.G, 1, dtype=_F64, device=dev), torch.cumsum(r, 1)], 1)
        logphi1 = _log_phi(r, torch.ones_like(r))
        rho = self.psi_prev[None, :] + (self.child_rate if self.children_in_p else 0)
        p = riccati_p_obs(gam * R, gam, rho)                     # (G, T+1)
        mu = self.log_mu.exp()
        A_cap = 1.0 / self.A_max

        # ---- tracked curves (founders + N)
        tau = self.taus()
        trk = torch.as_tensor(self.trk, device=dev)
        nF = len(self.F_idx)
        tt = tau[trk]
        k0 = torch.floor(tt).long().clamp(0, T - 1)
        f = tt - k0
        rT, logET, logphiT = r[trk], logE[trk], logphi1[trk]
        rk0 = rT.gather(1, k0[:, None]).squeeze(1)
        logE_tau = logET.gather(1, k0[:, None]).squeeze(1) + rk0 * f
        pT = p[trk]
        p_tau = pT.gather(1, k0[:, None]).squeeze(1) * (1 - f) + pT.gather(1, (k0 + 1)[:, None]).squeeze(1) * f
        logA = torch.cat([self.ell, -torch.log(p_tau[nF:] + A_cap)])
        weeks = torch.arange(T, device=dev)[None, :]
        after = weeks > k0[:, None]
        first = weeks == k0[:, None]
        log_first = logA + _log_phi(rk0, (1 - f).clamp(min=1e-9))
        logI = torch.where(after, logA[:, None] - logE_tau[:, None] + logET[:, :T] + logphiT,
                           torch.where(first, log_first[:, None].expand(-1, T), torch.full_like(rT, NEG)))
        logI = _soft_cap(logI, math.log(10 * self.I_star))
        Ib_trk = torch.where(after | first, logI.exp(), torch.zeros_like(logI))

        # ---- leaves: tau summed out on the weekly grid
        M = torch.as_tensor(self.M_idx, device=dev)
        par_row = torch.as_tensor(self.row_of[self.inp.parent[self.M_idx]], device=dev)
        lo = tau[self.parent_t[M]]
        U = self.U_t[M]
        kk = weeks.expand(len(M), -1).to(_F64)
        valid = (kk >= torch.floor(lo)[:, None]) & (kk <= torch.floor(U)[:, None])
        start = torch.maximum(kk, lo[:, None])
        end = torch.minimum(kk + 1, U[:, None])
        tau_k = torch.clamp(0.5 * (start + end), min=lo[:, None], max=U[:, None])
        tau_k = torch.where(valid, tau_k, kk + 0.5)
        fk = (tau_k - kk).clamp(0.0, 1.0)
        rM, logEM, logphiM, pM = r[M], logE[M], logphi1[M], p[M]
        logE_tauk = logEM[:, :T] + rM * fk
        p_tauk = pM[:, :T] * (1 - fk) + pM[:, 1:] * fk
        logA_k = -torch.log(p_tauk + A_cap)
        logc = logA_k - logE_tauk
        logphi_first = _log_phi(rM, (1 - fk).clamp(min=1e-9))
        # psi from tracked + leaves' expected curves under the previous pass's tau weights
        if self.leaf_logw is None:
            lw = torch.where(valid, torch.zeros_like(kk), torch.full_like(kk, NEG))
            self.leaf_logw = lw - torch.logsumexp(lw, 1, keepdim=True)
        lw = self.leaf_logw
        Lc = torch.logcumsumexp(lw + logc, 1)
        Lc_excl = torch.cat([torch.full_like(Lc[:, :1], NEG), Lc[:, :-1]], 1)
        EI_leaf = torch.exp(logEM[:, :T] + logphiM + Lc_excl) + torch.exp(lw + logA_k + logphi_first)
        total = Ib_trk.sum(0) + EI_leaf.sum(0)
        psi = self.n_week / total.clamp(min=1e-30)
        logpsi = torch.log(psi.clamp(min=1e-22))

        # leaf marginal (Poisson)
        Gt = logEM[:, :T] + logphiM + logpsi[None, :]
        SL = torch.logcumsumexp(Gt.flip(1), 1).flip(1)
        SL_next = torch.cat([SL[:, 1:], torch.full_like(SL[:, :1], NEG)], 1)
        P_k = logA_k + logphi_first + logpsi[None, :]
        S_k = torch.exp(P_k) + torch.exp(logc + SL_next)
        Yl = self.Y_leaf
        Ytot = Yl.sum(1, keepdim=True)
        YG = torch.where(Yl > 0, Yl * Gt, torch.zeros_like(Gt)).sum(1, keepdim=True)
        yk = Yl
        Gk = torch.where(Yl > 0, Gt, torch.zeros_like(Gt))
        obs = (Ytot - yk) * logc + (YG - yk * Gk) + yk * P_k
        # emergence mass of week k
        Ipar = Ib_trk[par_row]
        pmid = 0.5 * (pM[:, :T] + pM[:, 1:])
        Hz = mu * self.logq[M].exp()[:, None] * pmid * Ipar
        Lam = torch.cumsum(Hz, 1) - Hz
        wk_par = (kk + 1 - torch.maximum(kk, lo[:, None])).clamp(min=1e-9)
        fracU = ((end - start) / wk_par).clamp(1e-9, 1.0)
        logmass = -Lam + torch.log(-torch.expm1(-(Hz * fracU).clamp(min=1e-300)))
        llk = logmass + obs - S_k
        llk = torch.where(valid, llk, torch.full_like(llk, -float("inf")))
        ll_leaf_g = torch.logsumexp(llk, 1)
        ll_leaf = ll_leaf_g.sum() - torch.lgamma(Yl + 1).sum()

        # ---- tracked emission (NB)
        rnb = self.r_min + self.log_r.exp()
        m = psi[None, :] * Ib_trk
        Yt = self.Y_trk
        ll_trk = (torch.lgamma(Yt + rnb) - torch.lgamma(rnb) - torch.lgamma(Yt + 1)
                  + rnb * (torch.log(rnb) - torch.log(rnb + m))
                  + torch.where(Yt > 0, Yt * torch.log(m.clamp(min=1e-300)), torch.zeros_like(m))
                  - Yt * torch.log(rnb + m)).sum()

        # ---- tracked non-founders: emergence density at tau
        Nr = torch.arange(nF, len(self.trk), device=dev)
        Ng = trk[Nr]
        par_rowN = torch.as_tensor(self.row_of[self.inp.parent[self.N_idx]], device=dev)
        pN = p[Ng]
        HzN = mu * self.logq[Ng].exp()[:, None] * 0.5 * (pN[:, :T] + pN[:, 1:]) * Ib_trk[par_rowN]
        LamN = torch.cumsum(HzN, 1) - HzN
        kN = k0[Nr]
        tpar = tau[self.parent_t[Ng]]
        startN = torch.maximum(kN.to(_F64), tpar)
        widthN = (kN.to(_F64) + 1 - startN).clamp(min=1e-9)
        hN = HzN.gather(1, kN[:, None]).squeeze(1) / widthN
        ll_emerge = (torch.log(hN.clamp(min=1e-300)) - LamN.gather(1, kN[:, None]).squeeze(1)
                     - hN * (tt[Nr] - startN)).sum()

        # ---- compensator for never-observed one-step neighbours
        comp = mu * ((self.q_unseen[trk][:, None] * 0.5 * (pT[:, :T] + pT[:, 1:]) * Ib_trk).sum()
                     + (pmid * EI_leaf).sum())

        # ---- penalties
        a = self.a
        rw2 = 0.5 * ((a[2:] - 2 * a[1:-1] + a[:-2]) ** 2).sum() / self.a_rw2_sd ** 2
        bv = self.beta_value()
        pen_b = self.lasso_b * torch.sqrt(bv ** 2 + 1e-8).sum()
        pen_w = self.lasso_w * self.escape_weights().sum() if self.escape != "lit" else 0.0
        on = self.n_week > 0
        scale = torch.log(total[on].clamp(min=1e-30)).mean() - math.log(self.I_star)
        pen_s = self.scale_pen * scale ** 2

        ll = ll_trk + ll_leaf + ll_emerge - comp
        loss = -ll + rw2 + pen_b + pen_w + pen_s
        if update_buffers:
            with torch.no_grad():
                self.psi_prev = psi.detach().clone()
                self.leaf_logw = (llk - ll_leaf_g[:, None]).detach().clamp(min=NEG)
                if self.children_in_p:
                    pd = p.detach()
                    kids = torch.arange(1, self.G, device=dev)
                    rate = mu.detach() * self.logq[kids].exp()[:, None] * 0.5 * (pd[kids, :T] + pd[kids, 1:])
                    cr = torch.zeros_like(self.child_rate)
                    cr.index_add_(0, self.parent_t[kids], rate)
                    self.child_rate = cr
        self._last = dict(Ib_trk=Ib_trk, EI_leaf=EI_leaf, psi=psi, tau=tau, logR=logR, total=total,
                          r=r, p=p, ll_leaf_g=ll_leaf_g, mu=mu)
        parts = dict(ll_trk=ll_trk.item(), ll_leaf=ll_leaf.item(), ll_emerge=ll_emerge.item(),
                     comp=comp.item(), rw2=rw2.item(), pen_b=float(pen_b), pen_w=float(pen_w),
                     scale=scale.item())
        return loss, parts

    @torch.no_grad()
    def refresh_landscape(self, alpha=0.5):
        """Self-consistent landscape as a damped fixed point: pool shares inside the window
        become (1 - alpha) old + alpha model-predicted; C is rebuilt from them (with the
        empirical shares before the window). No gradient flows through the shares."""
        I = self.predicted()
        P = self.inp.pools.P
        xm = torch.zeros(P, self.T, dtype=_F64, device=self.dev)
        xm.index_add_(0, self.pool_of, I)
        xm = xm / xm.sum(0, keepdim=True).clamp(min=1e-300)
        if not hasattr(self, "x_win"):
            self.x_win = torch.as_tensor(self.inp.x_land, dtype=_F64, device=self.dev)
        self.x_win = (1 - alpha) * self.x_win + alpha * xm
        pre = (torch.as_tensor(self.inp.x_pre, dtype=_F64, device=self.dev)
               if self.inp.x_pre is not None else torch.zeros(P, 0, dtype=_F64, device=self.dev))
        x = torch.cat([pre, self.x_win], 1)
        self.x_full = x
        if self.learn_omega:
            return
        e = math.exp(-self.inp.omega)
        C = torch.zeros_like(x)
        for t in range(1, x.shape[1]):
            C[:, t] = e * (C[:, t - 1] + x[:, t - 1])
        self.C_land = C[:, pre.shape[1]:].contiguous()

    # ------------------------------------------------------------------ outputs ---
    @torch.no_grad()
    def predicted(self):
        """(G, T) expected week-integrated infections (leaves: posterior mean over tau)."""
        self.forward(update_buffers=False)
        out = torch.zeros(self.G, self.T, dtype=_F64, device=self.dev)
        out[torch.as_tensor(self.trk, device=self.dev)] = self._last["Ib_trk"]
        out[torch.as_tensor(self.M_idx, device=self.dev)] = self._last["EI_leaf"]
        return out

    def log_shares(self):
        I = self.predicted()
        return torch.log(I / I.sum(0, keepdim=True).clamp(min=1e-300) + 1e-300).T.cpu().numpy()


def fit(model: SIRModel, iters=500, lr=0.02, lr_tau=0.05, lr_growth=0.002, log_every=25, clip=100.0,
        callback=None, refresh_every=0, refresh_alpha=0.5, refresh_after=0):
    """Adam on everything; steps with a non-finite loss or gradient are skipped.

    a(t) and b act through cumulative growth (a step in week 10 moves every later week), so
    they take a smaller learning rate."""
    slow = {"a", "b"}
    groups = [{"params": [model.z], "lr": lr_tau},
              {"params": [p for n, p in model.named_parameters() if n in slow], "lr": lr_growth},
              {"params": [p for n, p in model.named_parameters() if n not in slow | {"z"}], "lr": lr}]
    opt = torch.optim.Adam(groups)
    hist = []
    for it in range(iters):
        if refresh_every and it >= refresh_after and it % refresh_every == 0:
            model.refresh_landscape(refresh_alpha)
        opt.zero_grad()
        loss, parts = model()
        if not torch.isfinite(loss):
            print(f"it {it}: non-finite loss, skipped", flush=True)
            continue
        loss.backward()
        ok = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if not ok:
            print(f"it {it}: non-finite gradient, skipped", flush=True)
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        rec = dict(it=it, loss=loss.item(), mu=model.log_mu.exp().item(),
                   kappa=model.log_kappa.exp().item(), r=model.r_min + model.log_r.exp().item(), **parts)
        if model.escape == "lit":
            rec["D"] = model.log_D.exp().item()
        if model.learn_omega:
            rec["omega"] = model.log_omega.exp().item()
        hist.append(rec)
        if log_every and it % log_every == 0:
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                  flush=True)
        if callback is not None:
            callback(it, model)
    return hist


# ---------------------------------------------------------------------- inputs ----

def inputs_from_data(gd, T0, logq, sites, omega=1.0 / 208, mask_sites=(), keep=None,
                     smooth_bw=4.0):
    """SIRInputs from a GenotypeData loaded from an earlier origin (for the landscape).

    T0: index of the model's first week in gd's weekly grid; weeks before it only feed the
    plug-in landscape. sites: 0-based escape sites. keep: genotypes to model (default:
    those with a sampled descendant); ids stay topologically sorted.
    """
    if keep is None:
        keep = np.flatnonzero(~np.isnan(gd.subtree_first))
    remap = -np.ones(gd.G, np.int64)
    remap[keep] = np.arange(len(keep))
    parent = np.where(gd.parent[keep] >= 0, remap[np.maximum(gd.parent[keep], 0)], -1)
    counts_all = gd.counts[keep].tocsr()
    counts = counts_all[:, T0:].tocsr()
    T = counts.shape[1]
    # U: first sample in the subtree, in model weeks; tightened by the first counted week + 1
    o = gd.origin + __import__("datetime").timedelta(days=7 * T0)
    o_year = o.year + (o.timetuple().tm_yday - 0.5) / 365.25
    U = (gd.subtree_first[keep] - o_year) * 365.25 / 7.0
    first_wk = np.full(len(keep), np.inf)
    C = counts_all.tocoo()
    np.minimum.at(first_wk, C.row, C.col - T0 + 1.0)
    for g in range(len(keep) - 1, 0, -1):
        first_wk[parent[g]] = min(first_wk[parent[g]], first_wk[g])
    U = np.minimum(U, first_wk)
    sites = np.asarray([s for s in sites if s not in set(mask_sites)], np.int64)
    H = fp.site_matrix(parent, gd.pos[keep], gd.to[keep], gd.root_seq, sites)
    P = fp.Pools(H)
    x = fp.smoothed_shares(P.pool_of, counts_all, P.P, bw=smooth_bw)
    Cl = fp.decayed_cumulative(x, omega)
    X = gd.features[keep].tocsr()
    fmask = np.ones(X.shape[1])
    if len(mask_sites):
        ms = set(mask_sites)
        fmask = np.array([0.0 if int(n[1:-1]) in ms else 1.0 for n in gd.feature_names])
    return SIRInputs(parent=parent, U=U, counts=counts, n_week=gd.n_week[T0:].astype(float),
                     X=X, logq=np.asarray(logq)[keep], pools=P, C_land=Cl[:, T0:],
                     x_land=x[:, T0:], feature_names=gd.feature_names, feature_mask=fmask,
                     x_pre=x[:, :T0], omega=omega,
                     site_names=[f"HA1 {s + 1}" if s < 329 else f"HA2 {s - 328}" for s in sites])
