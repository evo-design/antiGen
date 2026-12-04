"""Regional birth-death-mutation-migration model with integer latent counts, fitness with a
sparsity prior and a GMRF transmission level, sampled by MCMC (antiGen NOTES s226).

States: one per (genotype, region) for every kept genotype, and one pool of unobserved mutants
per (genotype, region). Layout s = kind * G R + g R + r (kind 0 genotype, 1 pool), so
N.view(2, G, R, T + 1). Latent integer counts N[s, t] on D steps a week, t = 0..T = W D.

Per step (rates constant within the step, week w = t // D):
  b[s, t]   = gamma exp(f_g + u[r, w]),  f_g = x_g . beta   (a pool has its genotype's f)
  lam[s, t] = b (1 - mu) for genotypes (a mutant replaces its parent's copy), b for pools
  kd        = gamma + nu                 (recovery and emigration)
  iota[s,t] = mu q_s b[src, t] (N[src, t] + N[src, t+1]) / 2     mutation from the parent in
                                                                   the same region (pools: from
                                                                   their genotype, q = 1 - sum of
                                                                   kept children's q)
            + nu sum_{r' != r} M[r', r] N[(kind, g, r'), t]       migration, start of the step
            + floor
  P(N[s,t+1] | N[s,t]) = sum_j Binom(j; n, 1 - alpha) NB(m - j; j + iota / lam, beta)
Within a step the mutation inflow uses the parent's average (the tree is a DAG), migration the
start-of-step counts, so the product of step laws is a proper generative model.
Observations y[g, r, w] ~ Poisson(psi[r, w] N[(0, g, r), D (w + 1)]); pools have y = 0.
Priors: founders' N[s, 0] ~ 1/N; beta regularized horseshoe (non-centred: beta = tau lt z,
lt = c l / sqrt(c^2 + tau^2 l^2), l ~ C+(0, 1), tau ~ C+(0, tau0)); u[r, :] RW1 (step sd s_u)
with u[r, 0] ~ N(0, s0^2); log mu, log nu ~ N(., 2^2); psi ~ Gamma(1e-3, 1e-3).
Moves: whole-path FFBS for every state of one (depth parity, region) block, dense grid or
binned for large states, exact MH; HMC on (z, log l, log tau, u, log mu, log nu); psi Gibbs.
"""
import math
import numpy as np
import torch
from bd_mcmc import trans_logpmf, obs_logpmf, _kendall_ab, F64

GAMMA = 7.0 / 3.0


def migration_matrix(w):
    w = np.asarray(w, float)
    R = len(w)
    M = np.zeros((R, R))
    for a in range(R):
        for b in range(R):
            if a != b:
                M[a, b] = w[b] / (1 - w[a])
    return M


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------

class RegModel:
    def __init__(self, d, device="cuda", floor=1e-6, gamma=GAMMA, tau0=0.05, slab=1.0, s_u=0.05, s0=0.5,
                 mu_prior=(math.log(0.05), 2.0), nu_prior=(math.log(0.05), 2.0), unseen=None, delta=0.15, s_psi=None, psi_level=None, n0_prior=None):
        """unseen: None = pools (one per (genotype, region), the parent's fitness); "exact" or
        "taylor" = no pools, and an exact no-sample likelihood for every substitution type with no
        kept child, summed over types exactly or by a quadratic in beta through -delta, 0, +delta."""
        t = lambda a, dt=F64: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
        self.unseen, self.delta = unseen, float(delta)
        nk = 1 if unseen else 2
        self.nk = nk
        self.dev, self.gamma, self.floor = device, gamma, float(floor)
        Y = np.asarray(d["Y"], float)                      # (G, R, W)
        G, R, W = Y.shape
        self.G, self.R, self.W, self.D = G, R, W, int(d["D"])
        self.T = W * self.D
        self.dt = 1.0 / self.D
        self.S = nk * G * R
        kind = np.repeat(np.arange(nk), G * R)
        g = np.tile(np.repeat(np.arange(G), R), nk)
        r = np.tile(np.arange(R), nk * G)
        gpar = np.asarray(d["gpar"])
        is_pool = kind == 1
        msrc = np.where(is_pool, g * R + r, np.where(gpar[g] >= 0, np.maximum(gpar[g], 0) * R + r, -1))
        mq = np.where(is_pool, np.asarray(d["qpool"])[g], np.where(gpar[g] >= 0, np.asarray(d["q"])[g], 0.0))
        depth = np.asarray(d["depth"])[g] + is_pool
        self.kind, self.g, self.r = t(kind, torch.long), t(g, torch.long), t(r, torch.long)
        self.is_pool = t(is_pool, torch.bool)
        self.has_src = t(msrc >= 0, torch.bool)
        self.msrc = t(np.maximum(msrc, 0), torch.long)
        self.mq = t(mq)
        self.depth = t(depth, torch.long)
        self.founder = t(~is_pool & np.asarray(d["founder"], bool)[g], torch.bool)
        Yp = np.asarray(d.get("Ypool", np.zeros((G, R, W))), float)    # pools: unsequenced (0) unless a test sets them
        self.Y = t(np.concatenate([Y.reshape(G * R, W), Yp.reshape(G * R, W)][:nk]))   # (S, W)
        self.M = t(migration_matrix(d["w"]))
        self.X = t(d["X"])                                   # (G, P)
        self.P = self.X.shape[1]
        self.week = torch.arange(self.T, device=device) // self.D
        self.obs_cols = torch.arange(1, W + 1, device=device) * self.D
        self.tau0, self.slab, self.s_u, self.s0 = tau0, slab, s_u, s0
        self.mu_prior, self.nu_prior = mu_prior, nu_prior
        self.n0_prior = n0_prior                             # (log centre, sd): founders' log N[s, 0] normal (None: 1/N)
        self.psi_level = psi_level                           # (log centre, sd) of log psi[r, 0] (None: flat)
        self.s_psi = s_psi                                   # RW1 step sd of log psi[r, :] (None: independent weeks)
        # migration partners of each state: same kind and genotype, other regions
        self.mig_dst = torch.stack([(self.kind * G * R + self.g * R + rr) for rr in range(R)], 1)   # (S, R)
        # parameter layout: z, log l (P each), log tau, u (R W), log mu, log nu[, log psi (R W) if unseen]
        self.i_u = 2 * self.P + 1
        self.i_mu = self.i_u + R * W
        self.i_nu = self.i_mu + 1
        self.i_psi = self.i_nu + 1
        if unseen and "Anew" in d:
            # real data (bd_reg_real.py): antiGen q over every substitution, aggregated by the
            # fitness offset it causes: + beta_new (Anew), - beta_old (Bold), and the cross term
            # of the squared offset (Kp: g, p_old, p_new, q). Taylor mode only.
            if unseen != "taylor":
                raise ValueError("real data supports unseen='taylor' only")
            self.Q0 = t(d["Q0"]); self.Anew = t(d["Anew"]); self.Bold = t(d["Bold"])
            kg, ko, kn_, kq = d["Kp"]
            self.kp_g, self.kp_o, self.kp_n = t(kg, torch.long), t(ko, torch.long), t(kn_, torch.long)
            self.kp_q = t(kq)
            self.obs_mask = torch.zeros(self.T + 1, dtype=torch.bool, device=device); self.obs_mask[self.obs_cols] = True
        elif unseen:
            # q of every substitution type with no kept child, per kept genotype: the simulator's
            # type probabilities p (columns of X are types), renormalised over the types not
            # already on the genotype's path (finite sites), minus the kept children's types.
            p = np.asarray(d.get("ptype", d["truth"]["p"]), float)
            Xn = np.asarray(d["X"])
            onpath = Xn > 0
            Qg = np.where(onpath, 0.0, p[None, :]) / (1.0 - (onpath * p[None, :]).sum(1, keepdims=True))
            for c in np.flatnonzero(gpar >= 0):
                j = int(np.argmax(Xn[c] - Xn[gpar[c]]))
                Qg[gpar[c], j] = 0.0
            self.Qg = t(Qg)                                       # (G, M)
            self.Q0 = self.Qg.sum(1)                              # (G,)
            self.Anew, self.Bold = self.Qg, torch.zeros_like(self.Qg)   # a type adds its own beta
            self.kp_g = self.kp_o = self.kp_n = torch.zeros(0, dtype=torch.long, device=device)
            self.kp_q = torch.zeros(0, dtype=F64, device=device)
            self.obs_mask = torch.zeros(self.T + 1, dtype=torch.bool, device=device); self.obs_mask[self.obs_cols] = True

    # ---- parameters <-> unconstrained vector ----
    def n_phi(self):
        return 2 * self.P + 1 + self.R * self.W + 2 + (self.R * self.W if self.unseen else 0)

    def unpack(self, phi):
        P, R, W = self.P, self.R, self.W
        z, el, et = phi[:P], phi[P:2 * P], phi[2 * P]
        u = phi[self.i_u:self.i_mu].view(R, W)
        lmu, lnu = phi[self.i_mu], phi[self.i_nu]
        tau, lam = torch.exp(et), torch.exp(el)
        lt = self.slab * lam / torch.sqrt(self.slab ** 2 + tau ** 2 * lam ** 2)
        th = dict(beta=tau * lt * z, u=u, mu=torch.exp(lmu), nu=torch.exp(lnu), z=z, el=el, et=et, lmu=lmu, lnu=lnu)
        if self.unseen:
            th["lpsi"] = phi[self.i_psi:self.i_psi + R * W].view(R, W)
            th["psi"] = torch.exp(th["lpsi"])
        return th

    def log_prior(self, th):
        lp = -0.5 * (th["z"] ** 2).sum()
        lp = lp + (th["el"] - torch.log1p(torch.exp(2 * th["el"]))).sum()                   # l ~ C+(0,1), in log l
        lp = lp + th["et"] - torch.log1p(torch.exp(2 * th["et"]) / self.tau0 ** 2)           # tau ~ C+(0, tau0)
        u = th["u"]
        lp = lp - 0.5 * ((u[:, 1:] - u[:, :-1]) ** 2).sum() / self.s_u ** 2 - 0.5 * (u[:, 0] ** 2).sum() / self.s0 ** 2
        lp = lp - 0.5 * ((th["lmu"] - self.mu_prior[0]) / self.mu_prior[1]) ** 2
        lp = lp - 0.5 * ((th["lnu"] - self.nu_prior[0]) / self.nu_prior[1]) ** 2
        if self.unseen:                                                      # psi ~ Gamma(1e-3, 1e-3), in log psi
            lp = lp + (1e-3 * th["lpsi"] - 1e-3 * th["psi"]).sum()
            if self.psi_level:
                lp = lp - 0.5 * (((th["lpsi"][:, 0] - self.psi_level[0]) / self.psi_level[1]) ** 2).sum()
            if self.s_psi:                                                   # the sequencing fraction varies smoothly (NOTES s226)
                lp = lp - 0.5 * ((th["lpsi"][:, 1:] - th["lpsi"][:, :-1]) ** 2).sum() / self.s_psi ** 2
        return lp

    # ---- rates ----
    def rates(self, th):
        f = (self.X @ th["beta"])[self.g]                                   # (S,)
        b = self.gamma * torch.exp(f[:, None] + th["u"][self.r][:, self.week])   # (S, T)
        lam = torch.where(self.is_pool[:, None], b, b * (1 - th["mu"]))
        kd = self.gamma + th["nu"]
        return b, lam, kd

    def iota(self, N, th, b):
        G, R, T = self.G, self.R, self.T
        Nb = 0.5 * (N[self.msrc, :-1] + N[self.msrc, 1:])
        mut = (th["mu"] * self.mq)[:, None] * b[self.msrc] * Nb
        mut = torch.where(self.has_src[:, None], mut, torch.zeros_like(mut))
        Nv = N[:, :-1].reshape(self.nk, G, R, T)
        mig = th["nu"] * torch.einsum("kgat,ab->kgbt", Nv, self.M).reshape(self.S, T)
        return mut + mig + self.floor

    def trans_rows(self, N, lam, kd, iota, rows, budget=2 ** 26):
        """(len(rows), T) transition log-probabilities, rows grouped by size for the j-sum."""
        T = self.T
        Nr = N[rows]
        mn = torch.minimum(Nr[:, 1:], Nr[:, :-1]).max(1).values
        order = torch.argsort(mn)
        mn_s = mn[order].tolist()
        out = torch.empty(len(rows), T, dtype=F64, device=self.dev)
        lam_r, io_r = lam[rows], iota[rows]
        kd_t = kd * torch.ones_like(lam_r) if torch.is_tensor(kd) else torch.full_like(lam_r, kd)
        i = 0
        while i < len(rows):
            j = i + 1
            while j < len(rows) and (j - i + 1) * T * (int(mn_s[j]) + 1) <= budget:
                j += 1
            o = order[i:j]
            out[o] = trans_logpmf(Nr[o, 1:], Nr[o, :-1], lam_r[o], kd_t[o], io_r[o] / lam_r[o], J=int(mn_s[j - 1]) + 1, dt=self.dt)
            i = j
        return out

    def obs(self, N, psi, rows=None):
        rows = torch.arange(self.S, device=self.dev) if rows is None else rows
        return obs_logpmf(self.Y[rows], N[rows][:, self.obs_cols], psi[self.r[rows]])             # (len, W)

    def prior0(self, N):
        ln = torch.log(N[:, 0].clamp(min=1))
        lp = -ln if self.n0_prior is None else -ln - 0.5 * ((ln - self.n0_prior[0]) / self.n0_prior[1]) ** 2
        return torch.where(self.founder, lp, torch.zeros_like(ln))

    def _nosample(self, b, nu, psi, off, nsub=4):
        """Unseen subtrees across regions. b (S, T) the parent states' birth rates (layout g R + r),
        off (G, K) fitness offsets of the subtree (beta of its type). A subtree individual in region
        r gives birth at b[g, r] e^off, recovers at gamma and migrates at nu (to r' with M[r, r']);
        it stays in the subtree wherever it goes, and is sampled at each week end with probability
        1 - e^{-psi[r', w]} in its current region r'. phi_r(tau): probability that one individual in
        r with tau left in the step leaves no sample by the end of the window,
          dphi_r/dtau = lam_r (phi_r^2 - phi_r) + gamma (1 - phi_r) + nu (sum_r' M[r, r'] phi_r' - phi_r),
        RK4 with nsub substeps per step; I_r = int_0^dt (1 - phi_r) dtau. Returns I (G, K, R, T):
        arrivals at rate iota in step t leave no sample with probability exp(-iota I) (NOTES s226)."""
        G, R, T = self.G, self.R, self.T
        bg = b.view(G, R, T)
        eo = torch.exp(off)[:, :, None]                                       # (G, K, 1)
        gam = self.gamma
        Mt = self.M.T
        epsi = torch.exp(-psi)                                                # (R, W)
        h = self.dt / nsub
        Z = torch.ones(G, off.shape[1], R, dtype=F64, device=self.dev)
        out = [None] * T
        for t in range(T - 1, -1, -1):
            if bool(self.obs_mask[t + 1]):
                Z = Z * epsi[:, int(self.week[t])][None, None, :]
            lam = bg[:, None, :, t] * eo                                      # (G, K, R)
            def f(p):
                return lam * (p * p - p) + gam * (1 - p) + nu * (p @ Mt - p)
            p = Z
            I = torch.zeros_like(Z)
            for _ in range(nsub):
                k1 = f(p); k2 = f(p + 0.5 * h * k1); k3 = f(p + 0.5 * h * k2); k4 = f(p + h * k3)
                p1, p2, p3 = p + 0.5 * h * k1, p + 0.5 * h * k2, p + h * k3
                I = I + h / 6 * ((1 - p) + 2 * (1 - p1) + 2 * (1 - p2) + (1 - p3))
                p = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            out[t] = I
            Z = p
        return torch.stack(out, -1)

    def unseen_coef(self, th, psi, b=None, kd=None, mchunk=32):
        """(S, T) coefficient C <= 0: the unseen children's log-likelihood is sum C N-bar, with
        C[(g, r), t] = -mu b[(g, r), t] sum_j q_gj I_{g, j, r, t}: arrivals of type j into the unseen
        subtree at rate mu q_gj b N, each leaving no sample (in any region) with the subtree's
        fitness f_g + beta_j."""
        if b is None:
            b, _, kd = self.rates(th)
        G, R, T = self.G, self.R, self.T
        nu = th["nu"]
        if self.unseen == "exact":
            M = self.Qg.shape[1]
            Sq = 0.0
            for j0 in range(0, M, mchunk):
                off = th["beta"][j0:j0 + mchunk][None, :].expand(G, -1)
                I = self._nosample(b, nu, psi, off)                               # (G, k, R, T)
                Sq = Sq + (self.Qg[:, j0:j0 + mchunk, None, None] * I).sum(1)
        else:
            dl = self.delta
            off = torch.tensor([-dl, 0.0, dl], dtype=F64, device=self.dev)[None, :].expand(G, -1)
            I = self._nosample(b, nu, psi, off)                                   # (G, 3, R, T)
            I0, I1, I2 = I[:, 1], (I[:, 2] - I[:, 0]) / (2 * dl), (I[:, 2] - 2 * I[:, 1] + I[:, 0]) / dl ** 2
            be = th["beta"]
            qb = (self.Anew @ be - self.Bold @ be)[:, None, None]                 # sum_j q_j off_j
            cross = torch.zeros(G, dtype=F64, device=self.dev).index_add(0, self.kp_g, self.kp_q * be[self.kp_o] * be[self.kp_n])
            qb2 = (self.Anew @ be ** 2 + self.Bold @ be ** 2 - 2 * cross)[:, None, None]   # sum_j q_j off_j^2
            Sq = self.Q0[:, None, None] * I0 + qb * I1 + 0.5 * qb2 * I2
        return -th["mu"] * b * Sq.reshape(G * R, T)

    def unseen_term(self, N, C, rows=None):
        rows = torch.arange(self.S, device=self.dev) if rows is None else rows
        return C[rows] * 0.5 * (N[rows, :-1] + N[rows, 1:])                   # (len, T)

    def logjoint(self, N, th, psi):
        with torch.no_grad():
            b, lam, kd = self.rates(th)
            io = self.iota(N, th, b)
            rows = torch.arange(self.S, device=self.dev)
            v = self.trans_rows(N, lam, kd, io, rows).sum() + self.obs(N, psi).sum() + self.prior0(N).sum()
            if self.unseen:
                v = v + self.unseen_term(N, self.unseen_coef(th, psi, b, kd)).sum()
            return float(v)

    def loglik_grad(self, N, phi, budget=2 ** 25):
        """log p(N | theta) + log prior(phi) and its gradient in phi, the transition terms
        differentiated chunk by chunk (element-wise gradients, then one backward through the
        rates)."""
        phi = phi.detach().requires_grad_(True)
        th = self.unpack(phi)
        b, lam, kd = self.rates(th)
        io = self.iota(N, th, b)
        lam_d, io_d, kd_d = lam.detach(), io.detach(), kd.detach()
        g_lam = torch.zeros_like(lam_d); g_io = torch.zeros_like(io_d); g_kd = torch.zeros((), dtype=F64, device=self.dev)
        T = self.T
        mn = torch.minimum(N[:, 1:], N[:, :-1]).max(1).values
        order = torch.argsort(mn); mn_s = mn[order].tolist()
        total = 0.0
        i = 0
        while i < self.S:
            j = i + 1
            while j < self.S and (j - i + 1) * T * (int(mn_s[j]) + 1) <= budget:
                j += 1
            o = order[i:j]
            l_ = lam_d[o].clone().requires_grad_(True); io_ = io_d[o].clone().requires_grad_(True)
            k_ = kd_d.clone().requires_grad_(True)
            v = trans_logpmf(N[o, 1:], N[o, :-1], l_, k_ * torch.ones_like(l_), io_ / l_, J=int(mn_s[j - 1]) + 1, dt=self.dt).sum()
            gl, gi, gk = torch.autograd.grad(v, (l_, io_, k_))
            g_lam[o] = gl; g_io[o] = gi; g_kd = g_kd + gk
            total += float(v)
            i = j
        lp = self.log_prior(th)
        if self.unseen:
            lp = lp + self.obs(N, th["psi"]).sum() + self.unseen_term(N, self.unseen_coef(th, th["psi"], b, kd)).sum()
        torch.autograd.backward([lam, io, kd, lp], [g_lam, g_io, g_kd, torch.ones_like(lp)])
        return total + float(lp), phi.grad.detach()


# --------------------------------------------------------------------------------------------
# Sampler
# --------------------------------------------------------------------------------------------

def _rows_fft(alpha, beta, r, K, L):
    """(n, K+1, L) coefficient rows of G1(z)^m G_I(z) for m = 0..K; alpha, beta, r (n,)."""
    k = torch.arange(L, device=r.device, dtype=F64)
    z = torch.exp(2j * math.pi * k / L)
    a, b = alpha[:, None].to(torch.complex128), beta[:, None].to(torch.complex128)
    G1 = a + (1 - a) * (1 - b) * z[None, :] / (1 - b * z[None, :])
    GI = torch.exp(r[:, None].to(torch.complex128) * (torch.log(1 - b) - torch.log(1 - b * z[None, :])))
    n = torch.arange(K + 1, device=r.device, dtype=F64)
    Pw = torch.exp(n[None, :, None].to(torch.complex128) * torch.log(G1)[:, None, :])
    return torch.fft.fft(Pw * GI[:, None, :], dim=-1).real / L


class RegSampler:
    def __init__(self, model, N, phi, psi, rng, budget=6e8, kmax=1024):
        self.m, self.N, self.phi, self.psi, self.rng = model, N.clone(), phi.clone(), psi.clone(), rng
        self.budget, self.kmax = budget, kmax
        self.acc = {"ffbs": [0, 0], "binned": [0, 0], "hmc": [0, 0]}
        self.eps, self.L = 0.01, 20
        self.inv_mass = torch.ones(model.n_phi(), dtype=F64, device=model.dev)
        self.free = torch.ones(model.n_phi(), dtype=F64, device=model.dev)   # 0 = coordinate held fixed
        self._phi_hist = []

    def theta(self):
        with torch.no_grad():
            return {k: v.detach() for k, v in self.m.unpack(self.phi).items()}

    # ---- dependents of a block: (dst, slot, kind, coef (E, T)) ----
    def _dependents(self, idx, th, b):
        m = self.m
        S = m.S
        pos = -torch.ones(S, dtype=torch.long, device=m.dev); pos[idx] = torch.arange(len(idx), device=m.dev)
        # mutation dependents (trapezoid in the source)
        mut_d = torch.nonzero(m.has_src & (pos[m.msrc] >= 0)).squeeze(1)
        mut_slot = pos[m.msrc[mut_d]]
        mut_coef = (th["mu"] * m.mq[mut_d])[:, None] * b[m.msrc[mut_d]]                    # (E, T)
        # migration dependents (start of step): same kind and genotype, other regions
        md = m.mig_dst[idx]                                                                # (B, R)
        rr = torch.arange(m.R, device=m.dev)[None, :].expand_as(md)
        keep = rr != m.r[idx][:, None]
        mig_d = md[keep]
        mig_slot = torch.arange(len(idx), device=m.dev)[:, None].expand_as(md)[keep]
        mig_coef = (th["nu"] * m.M[m.r[idx][:, None].expand_as(md)[keep], rr[keep]])[:, None].expand(-1, m.T)
        return (mut_d, mut_slot, mut_coef), (mig_d, mig_slot, mig_coef)

    def _dep_terms(self, d_, coef, xgrid, xcur, lam, kd, iota, J):
        """(E, T, X) log P of dependents' transitions with the source's contribution x on xgrid
        (X,) in place of the current xcur (E, T)."""
        m, N = self.m, self.N
        E, T = len(d_), m.T
        out = torch.empty(E, T, len(xgrid), dtype=F64, device=m.dev)
        Jc = torch.minimum(N[d_, 1:], N[d_, :-1]).max(1).values + 1
        order = torch.argsort(Jc); Jl = Jc[order].tolist()
        X = len(xgrid)
        i = 0
        while i < E:
            j = i + 1
            while j < E and (j - i + 1) * T * X * Jl[j] <= 2 ** 25:
                j += 1
            o = order[i:j]; dd = d_[o]
            Jm = int(Jl[j - 1])
            tc = max(1, min(T, 2 ** 25 // max(1, len(o) * X * Jm)))                       # time chunks if one row is too big
            for t0 in range(0, T, tc):
                ts = slice(t0, min(T, t0 + tc)); Tc = ts.stop - ts.start
                base = iota[dd, ts] - coef[o, ts] * xcur[o, ts]                            # (e, Tc)
                io = (base[:, :, None] + coef[o, ts][:, :, None] * xgrid[None, None, :]).clamp(min=self.m.floor)
                shp = (len(o), Tc, X)
                la = lam[dd, ts][:, :, None].expand(shp)
                out[o, ts] = trans_logpmf(N[dd, 1:][:, ts, None].expand(shp), N[dd, :-1][:, ts, None].expand(shp), la,
                                          torch.full(shp, float(kd), dtype=F64, device=m.dev), io / la, J=Jm, dt=m.dt)
            i = j
        return out

    def _block_delta(self, idx, Np, th):
        """Per block state: log target(Np) - log target(N), from its own and its dependents' rows."""
        m = self.m
        b, lam, kd = m.rates(th)
        (mu_d, mu_s, _), (mg_d, mg_s, _) = self._dependents(idx, th, b)
        rows = torch.cat([idx, mu_d, mg_d])
        def tot(N):
            io = m.iota(N, th, b)
            tr = m.trans_rows(N, lam, kd, io, rows).sum(1)
            B = len(idx)
            own = tr[:B] + m.obs(N, self.psi, idx).sum(1) + m.prior0(N)[idx]
            if m.unseen:
                own = own + m.unseen_term(N, self._C, idx).sum(1)
            own = own.index_add(0, mu_s, tr[B:B + len(mu_d)])
            return own.index_add(0, mg_s, tr[B + len(mu_d):])
        return tot(Np) - tot(self.N)

    def propose_dense(self, idx, K, th, cur=None):
        """FFBS draw on 0..K; lq_cur scores `cur` (default the current paths) under the same law."""
        m, N = self.m, self.N
        dev, T = m.dev, m.T
        B = len(idx)
        L = 1 << int(math.ceil(math.log2(2 * K + 64)))
        b, lam, kd = m.rates(th)
        io = m.iota(N, th, b)
        al, be = _kendall_ab(lam[idx], kd * torch.ones_like(lam[idx]), m.dt)               # (B, T)
        r_ = io[idx] / lam[idx]
        A = torch.empty(B, T, K + 1, K + 1, dtype=F64, device=dev)
        tb = max(1, int(2 ** 25 // (B * (K + 1) * L)))
        for t0 in range(0, T, tb):
            t1 = min(T, t0 + tb)
            rows = _rows_fft(al[:, t0:t1].reshape(-1), be[:, t0:t1].reshape(-1), r_[:, t0:t1].reshape(-1), K, L)
            A[:, t0:t1] = rows[:, :, :K + 1].clamp(min=1e-300).log().view(B, t1 - t0, K + 1, K + 1)
            del rows
        grid = torch.arange(K + 1, device=dev, dtype=F64)
        (mu_d, mu_s, mu_c), (mg_d, mg_s, mg_c) = self._dependents(idx, th, b)
        if len(mu_d):
            U = torch.arange(2 * K + 1, device=dev, dtype=F64)
            src = m.msrc[mu_d]
            xcur = 0.5 * (N[src, :-1] + N[src, 1:])
            f = self._dep_terms(mu_d, mu_c, U / 2, xcur, lam, kd, io, None)
            cf = torch.zeros(B, T, 2 * K + 1, dtype=F64, device=dev).index_add_(0, mu_s, f)
            ii = grid.long()[:, None] + grid.long()[None, :]
            for t in range(T):                                                             # in place, one step at a time
                A[:, t] += cf[:, t][:, ii]
            del cf
        if len(mg_d):
            src = idx[mg_s]
            f = self._dep_terms(mg_d, mg_c, grid, N[src, :-1], lam, kd, io, None)
            cs = torch.zeros(B, T, K + 1, dtype=F64, device=dev).index_add_(0, mg_s, f)
            A += cs[:, :, :, None]
        if m.unseen:                                                                       # C (n + m) / 2
            pair = 0.5 * (grid[:, None] + grid[None, :])
            for t in range(T):
                A[:, t] += self._C[idx, t][:, None, None] * pair
        Un = torch.zeros(B, T + 1, K + 1, dtype=F64, device=dev)
        Un[:, m.obs_cols, :] = obs_logpmf(m.Y[idx][:, :, None], grid[None, None, :], self.psi[m.r[idx]][:, :, None])
        la0 = torch.full((B, K + 1), -math.inf, dtype=F64, device=dev)
        fo = m.founder[idx]
        la0[~fo, 0] = 0.0
        p0 = -torch.log(grid.clamp(min=1)); p0 = p0 - torch.logsumexp(p0, 0)
        la0[fo] = p0
        fwd = torch.empty(B, T + 1, K + 1, dtype=F64, device=dev); fwd[:, 0] = la0
        for t in range(T):
            nxt = torch.logsumexp(fwd[:, t, :, None] + A[:, t], 1) + Un[:, t + 1]
            fwd[:, t + 1] = nxt - torch.logsumexp(nxt, 1, keepdim=True)
        cur = (N[idx] if cur is None else cur).long(); inside = (cur <= K).all(1); curc = cur.clamp(max=K)
        Gm = torch.as_tensor(self.rng.gumbel(size=(B, T + 1, K + 1)), device=dev)
        new = torch.zeros(B, T + 1, dtype=torch.long, device=dev)
        new[:, T] = torch.argmax(fwd[:, T] + Gm[:, T], 1)
        lq_new = fwd[:, T].gather(1, new[:, T:T + 1]).squeeze(1)
        lq_cur = fwd[:, T].gather(1, curc[:, T:T + 1]).squeeze(1)
        ar = torch.arange(B, device=dev)
        for t in range(T - 1, -1, -1):
            pn = fwd[:, t] + A[ar, t, :, new[:, t + 1]]; pn = pn - torch.logsumexp(pn, 1, keepdim=True)
            new[:, t] = torch.argmax(pn + Gm[:, t], 1); lq_new += pn.gather(1, new[:, t:t + 1]).squeeze(1)
            pc = fwd[:, t] + A[ar, t, :, curc[:, t + 1]]; pc = pc - torch.logsumexp(pc, 1, keepdim=True)
            lq_cur += pc.gather(1, curc[:, t:t + 1]).squeeze(1)
        lq_cur = torch.where(inside, lq_cur, torch.full_like(lq_cur, -math.inf))
        return new.to(F64), lq_new, lq_cur

    def propose_binned(self, s_, th, n_exact=64, c=0.45, nu_=768, mx=None, cur=None):
        """Binned FFBS; the grid reaches past mx (default the current path's max); lq_cur scores `cur`."""
        m, N = self.m, self.N
        dev, T = m.dev, m.T
        idx = torch.tensor([s_], device=dev)
        b, lam, kd = m.rates(th)
        io = m.iota(N, th, b)
        mx = float(N[s_].max()) if mx is None else float(mx)
        V = 1.5 * mx + 24 * math.sqrt(mx + 1) + n_exact
        edges = list(range(n_exact + 1))
        while edges[-1] < V:
            edges.append(edges[-1] + max(1, int(round(c * math.sqrt(edges[-1])))))
        E_ = torch.as_tensor(edges, dtype=F64, device=dev)
        lo, w = E_[:-1], E_[1:] - E_[:-1]
        nb = len(lo)
        rep = torch.floor(lo + (w - 1) / 2)
        lw = torch.log(w)
        la_s = lam[s_]                                                                      # (T,)
        al, be = _kendall_ab(la_s, kd * torch.ones_like(la_s), m.dt)
        r_t = io[s_] / la_s
        n_ = rep[None, :, None]; a_ = al[:, None, None]; b_ = be[:, None, None]; rr = r_t[:, None, None]
        mean = (n_ * (1 - a_) + rr * b_) / (1 - b_)
        var = (((n_ * (1 - a_) + rr) * b_ + n_ * a_ * (1 - a_)) / (1 - b_) ** 2).clamp(min=0.25)
        A = -0.5 * (rep[None, None, :] - mean) ** 2 / var - 0.5 * torch.log(2 * math.pi * var) + lw[None, None, :]
        ne = n_exact
        def ex(mv, nv):
            shp = (T, len(nv), len(mv))
            lt = la_s[:, None, None].expand(shp)
            return trans_logpmf(mv[None, None, :].expand(shp), nv[None, :, None].expand(shp), lt,
                                torch.full(shp, float(kd), dtype=F64, device=dev), r_t[:, None, None].expand(shp), J=ne, dt=m.dt)
        A[:, :ne, :] = ex(rep, rep[:ne]) + lw[None, None, :]
        A[:, :, :ne] = ex(rep[:ne], rep) + lw[None, None, :ne]
        (mu_d, mu_s, mu_c), (mg_d, mg_s, mg_c) = self._dependents(idx, th, b)
        if len(mu_d):
            Umax = float(2 * rep[-1])
            ug = torch.unique(torch.cat([torch.arange(0, 2 * ne, dtype=F64, device=dev),
                                         torch.exp(torch.linspace(math.log(2 * ne), math.log(Umax + 1), nu_, dtype=F64, device=dev)).floor()]))
            xcur = 0.5 * (N[s_, :-1] + N[s_, 1:])[None, :].expand(len(mu_d), -1)
            fs = self._dep_terms(mu_d, mu_c, ug / 2, xcur, lam, kd, io, None).sum(0)       # (T, |ug|)
            Uq = (rep[:, None] + rep[None, :]).reshape(-1)
            k = torch.clamp(torch.searchsorted(ug, Uq, right=True) - 1, 0, len(ug) - 2)
            fr = ((Uq - ug[k]) / (ug[k + 1] - ug[k])).clamp(0, 1)
            A = A + (fs[:, k] * (1 - fr) + fs[:, k + 1] * fr).view(T, nb, nb)
        if len(mg_d):
            fs = self._dep_terms(mg_d, mg_c, rep, N[s_, :-1][None, :].expand(len(mg_d), -1), lam, kd, io, None).sum(0)   # (T, nb)
            A = A + fs[:, :, None]
        if m.unseen:
            A = A + self._C[s_][:, None, None] * 0.5 * (rep[None, :, None] + rep[None, None, :])
        Un = torch.zeros(T + 1, nb, dtype=F64, device=dev)
        Un[m.obs_cols] = obs_logpmf(m.Y[s_][:, None], rep[None, :], self.psi[m.r[s_]][:, None])
        if bool(m.founder[s_]):
            la0 = -torch.log(rep.clamp(min=1)) + lw; la0 = la0 - torch.logsumexp(la0, 0)
        else:
            la0 = torch.full((nb,), -math.inf, dtype=F64, device=dev); la0[0] = 0.0
        fwd = torch.empty(T + 1, nb, dtype=F64, device=dev); fwd[0] = la0
        for t in range(T):
            x = torch.logsumexp(fwd[t][:, None] + A[t], 0) + Un[t + 1]
            fwd[t + 1] = x - torch.logsumexp(x, 0)
        cur = N[s_] if cur is None else cur
        if float(cur.max()) >= float(E_[-1]):
            return None
        cb = torch.searchsorted(E_, cur, right=True) - 1
        Gm = torch.as_tensor(self.rng.gumbel(size=(T + 1, nb)), device=dev)
        nbn = torch.zeros(T + 1, dtype=torch.long, device=dev)
        nbn[T] = torch.argmax(fwd[T] + Gm[T])
        lq_new = fwd[T, nbn[T]].clone(); lq_cur = fwd[T, cb[T]].clone()
        for t in range(T - 1, -1, -1):
            pn = fwd[t] + A[t, :, nbn[t + 1]]; pn = pn - torch.logsumexp(pn, 0)
            nbn[t] = torch.argmax(pn + Gm[t]); lq_new += pn[nbn[t]]
            pc = fwd[t] + A[t, :, cb[t + 1]]; pc = pc - torch.logsumexp(pc, 0)
            lq_cur += pc[cb[t]]
        u = torch.as_tensor(self.rng.random(T + 1), device=dev)
        newv = lo[nbn] + torch.floor(u * w[nbn])
        return newv, lq_new - lw[nbn].sum(), lq_cur - lw[cb].sum()

    def _kof(self, paths):
        mx = paths.max(1).values
        return torch.clamp(2 ** torch.ceil(torch.log2(1.5 * mx + 24)), min=32)

    def _lq_rev(self, idx, newp, th):
        """log q(current path | proposed state): the truncation (dense K, or the binned grid) is a
        function of the state's own path, so the reverse move uses the one implied by newp
        (NOTES s226: without this the sampler drifts to small counts)."""
        Kn = self._kof(newp)
        out = torch.empty(len(idx), dtype=F64, device=self.m.dev)
        for K in sorted(set(Kn.tolist())):
            sel = torch.nonzero(Kn == K).squeeze(1)
            if K <= self.kmax:
                out[sel] = self.propose_dense(idx[sel], int(K), th, cur=self.N[idx[sel]])[2]
            else:
                for i in sel.tolist():
                    r = self.propose_binned(int(idx[i]), th, mx=float(newp[i].max()), cur=self.N[idx[i]])
                    out[i] = -math.inf if r is None else r[2]
        return out

    def path_sweep(self):
        m = self.m
        th = self.theta()
        if m.unseen:
            with torch.no_grad():
                self.psi = th["psi"].clone()
                self._C = m.unseen_coef(th, self.psi)
        mx = self.N.max(1).values
        Ks = torch.clamp(2 ** torch.ceil(torch.log2(1.5 * mx + 24)), min=32)
        with torch.no_grad():
            for dpar in (0, 1):
                for r in range(m.R):
                    blk = (m.depth % 2 == dpar) & (m.r == r)
                    for K in sorted(set(Ks[blk].tolist())):
                        if K > self.kmax:
                            continue
                        idx = torch.nonzero(blk & (Ks == K)).squeeze(1)
                        for chunk in torch.split(idx, max(1, int(self.budget // (m.T * (K + 1) ** 2)))):
                            newp, lq_new, lq_cur = self.propose_dense(chunk, int(K), th)
                            keep0 = ~m.founder[chunk]
                            newp[keep0, 0] = self.N[chunk[keep0], 0]
                            ch = self._kof(newp) != K
                            if bool(ch.any()):
                                lq_cur = lq_cur.clone(); lq_cur[ch] = self._lq_rev(chunk[ch], newp[ch], th)
                            Np = self.N.clone(); Np[chunk] = newp
                            dl = self._block_delta(chunk, Np, th)
                            a = torch.log(torch.as_tensor(self.rng.random(len(chunk)), device=m.dev)) < dl + lq_cur - lq_new
                            self.N[chunk[a]] = Np[chunk[a]]
                            self.acc["ffbs"][0] += int(a.sum()); self.acc["ffbs"][1] += len(chunk)
                    for s_ in torch.nonzero(blk & (Ks > self.kmax)).squeeze(1).tolist():
                        out = self.propose_binned(s_, th)
                        self.acc["binned"][1] += 1
                        if out is None:
                            continue
                        newv, lq_new, lq_cur = out
                        if not bool(m.founder[s_]):
                            newv[0] = self.N[s_, 0]
                        lq_cur = self._lq_rev(torch.tensor([s_], device=m.dev), newv[None], th)[0]
                        Np = self.N.clone(); Np[s_] = newv
                        dl = float(self._block_delta(torch.tensor([s_], device=m.dev), Np, th)[0])
                        if math.log(self.rng.random()) < dl + float(lq_cur - lq_new):
                            self.N = Np; self.acc["binned"][0] += 1

    def psi_step(self, a0=1e-3, b0=1e-3):
        m = self.m
        if m.unseen:                                                          # psi is in the HMC vector
            return
        G, R, W = m.G, m.R, m.W
        Yg = m.Y.view(m.nk, G, R, W).sum((0, 1))                                           # (R, W)
        Ng = self.N[:, m.obs_cols].view(m.nk, G, R, W).sum((0, 1))                        # genotypes and pools (pools y=0)
        g = torch.as_tensor(self.rng.gamma((a0 + Yg).cpu().numpy()), dtype=F64, device=m.dev)
        self.psi = g / (b0 + Ng)

    def hmc_step(self, adapt=False, target=0.75):
        m = self.m
        n = len(self.phi)
        mass_sd = 1 / torch.sqrt(self.inv_mass)
        p0 = torch.as_tensor(self.rng.standard_normal(n), device=m.dev) * mass_sd * self.free
        lp0, g0 = m.loglik_grad(self.N, self.phi)
        H0 = -lp0 + 0.5 * (p0 * p0 * self.inv_mass).sum()
        x, p, g = self.phi.clone(), p0.clone(), g0
        eps = self.eps * math.exp(0.2 * self.rng.standard_normal())
        Lr = int(self.rng.integers(max(1, self.L // 2), self.L + 1))
        ok = True
        for _ in range(Lr):
            p = p + 0.5 * eps * g * self.free
            x = x + eps * self.inv_mass * self.free * p
            lp, g = m.loglik_grad(self.N, x)
            if not math.isfinite(lp):
                ok = False; break
            p = p + 0.5 * eps * g * self.free
        if ok:
            H1 = -lp + 0.5 * (p * p * self.inv_mass).sum()
            la = min(0.0, float(H0 - H1))
        else:
            la = -math.inf
        accept = math.log(self.rng.random()) < la
        if accept:
            self.phi = x
            if m.unseen:
                self.psi = torch.exp(x[m.i_psi:m.i_psi + m.R * m.W]).view(m.R, m.W).clone()
        self.acc["hmc"][0] += int(accept); self.acc["hmc"][1] += 1
        if adapt:
            self.eps *= math.exp(0.5 * ((math.exp(la) if math.isfinite(la) else 0.0) - target))
            self._phi_hist.append(self.phi.clone())
        return accept

    def curvature_var(self, h=1e-4):
        """1 / -diag(Hessian) of log p(N | theta) + log prior at the current phi, coordinate by
        coordinate by central differences of the gradient: the conditional variance of each
        coordinate (variance capped at 1). Coordinates held fixed are left at 1. Exact
        rather than Hutchinson: on reg_exact_s3 the probe estimate overstated some z variances
        up to 2,300x, which capped the step size at 0.04 against ~1 here (NOTES s226)."""
        m = self.m
        cv = torch.ones(len(self.phi), dtype=F64, device=m.dev)
        for k in torch.nonzero(self.free > 0).squeeze(1).tolist():
            e = torch.zeros_like(self.phi); e[k] = h
            Hkk = float(m.loglik_grad(self.N, self.phi + e)[1][k] - m.loglik_grad(self.N, self.phi - e)[1][k]) / (2 * h)
            cv[k] = 1.0 / max(-Hkk, 1.0)                                      # variance <= 1 (prior scale; the horseshoe funnel)
        return cv

    def fisher_var(self):
        """Cheap conditional variances from the expected information of a birth-death process: the
        information about a log rate is about the expected number of its events. beta_j: births in
        its carriers (times (tau lt)^2 for z_j); u[r, w]: births in r during w, plus the RW prior;
        log mu: expected mutation arrivals; log nu: migrations; log psi[r, w]: the expected
        sequences; log l, log tau: beta^2 times beta's information, plus 1/2. Capped at 1. Used
        when the exact diagonal (2 gradients per coordinate) is too dear (NOTES s226)."""
        m = self.m
        with torch.no_grad():
            th = self.theta()
            b, lam, kd = m.rates(th)
            Nb = 0.5 * (self.N[:, :-1] + self.N[:, 1:])
            births = b * Nb * m.dt                                                   # (S, T)
            bg = births.sum(1).view(m.nk, m.G, m.R).sum((0, 2))                     # (G,)
            info_beta = (m.X * m.X).T @ bg                                           # (P,)
            P, R, W = m.P, m.R, m.W
            tau = torch.exp(th["et"]); lamv = torch.exp(th["el"])
            lt = m.slab * lamv / torch.sqrt(m.slab ** 2 + tau ** 2 * lamv ** 2)
            info = torch.ones(len(self.phi), dtype=F64, device=m.dev)
            info[:P] = 1 + (tau * lt) ** 2 * info_beta
            info[P:2 * P] = 0.5 + th["beta"] ** 2 * info_beta
            info[2 * P] = 0.5 + (th["beta"] ** 2 * info_beta).sum()
            bw = torch.zeros(R, W, dtype=F64, device=m.dev)
            bw.index_put_((m.r[:, None].expand(-1, m.T).reshape(-1), m.week[None, :].expand(m.S, -1).reshape(-1)),
                          births.reshape(-1), accumulate=True)
            info[m.i_u:m.i_mu] = (bw + 2.0 / m.s_u ** 2).reshape(-1)
            io = m.iota(self.N, th, b)
            mig = th["nu"] * Nb.sum() * m.dt
            info[m.i_mu] = 1 + float((io.sum() - mig - m.floor * io.numel()).clamp(min=0) * m.dt)
            info[m.i_nu] = 1 + float(mig)
            if m.unseen:
                yw = m.Y.view(m.nk, m.G, m.R, W).sum((0, 1))
                info[m.i_psi:] = (yw + 1 + (2.0 / m.s_psi ** 2 if m.s_psi else 0.0)).reshape(-1)
            return (1.0 / info).clamp(max=1.0)

    def adapt_mass(self):
        """Inverse mass = max(warm-up variance, conditional variance from the curvature). The
        floor stops a chain that has barely moved from shrinking its own steps (NOTES s226)."""
        cv = self.curvature_var() if self.m.n_phi() <= 600 else self.fisher_var()
        cv = torch.where(self.free > 0, cv, torch.ones_like(cv))
        if len(self._phi_hist) >= 20:
            H = torch.stack(self._phi_hist[len(self._phi_hist) // 2:])
            v = H.var(0)
        else:
            v = torch.zeros_like(cv)
        self.inv_mass = torch.maximum(v, cv)
        self._phi_hist = []


# --------------------------------------------------------------------------------------------
# Simulators
# --------------------------------------------------------------------------------------------

def _seasonal_u(R, W, amp, seed_phase):
    w = np.arange(W)
    ph = np.asarray(seed_phase)[:, None]
    return amp * np.sin(2 * np.pi * (w[None, :] - ph) / 52.0)


def simulate_reg_exact(R=3, w=(0.5, 0.3, 0.2), F=4, N0=150, M=120, W=24, D=2, mu=0.05, nu=0.1, psi=(0.04, 0.02, 0.03),
                       n_eff=6, eff=0.15, amp=0.08, phase=(0, 26, 13), seed=0, gamma=GAMMA, floor=1e-6, p_pos=0.5, regulate=True, s_psi=0.0, psi_sd=0.0):
    """Draws from the model's own step law (fitness from per-type effects, seasonal u, migration
    at start-of-step counts, mutation with the parent's average), on the full finite-sites tree.
    Then keeps what an analysis sees (sequenced genotypes, their ancestors, founders) and sums
    the rest into pools per (kept genotype, region)."""
    rng = np.random.default_rng(seed)
    p = np.exp(rng.normal(0, 1.0, M)); p /= p.sum()
    beta = np.zeros(M)
    hit = rng.choice(M, n_eff, replace=False)
    beta[hit] = eff * np.where(rng.random(n_eff) < p_pos, 1, -1) * rng.uniform(0.5, 1.5, n_eff)
    u = _seasonal_u(R, W, amp, phase)
    Mm = migration_matrix(w)
    dt = 1.0 / D
    wr = np.asarray(w)
    n = [np.round(N0 * wr * R).astype(float) for _ in range(F)]            # (R,) per genotype
    par, typ, f, depth = [-1] * F, [-1] * F, [0.0] * F, [0] * F
    qe, path = [0.0] * F, [frozenset()] * F               # q of the edge into g; substitution types on g's lineage
    child = {}
    traj = [np.stack(n)]
    def kab(lam, kd):
        rho = (lam - kd) * dt
        h = np.where(np.abs(rho) < 1e-8, dt * (1 + rho / 2), np.expm1(rho) / np.where(np.abs(rho) < 1e-8, 1, lam - kd))
        return kd * h / (1 + lam * h), lam * h / (1 + lam * h)
    def nb(rr, be):
        out = np.zeros(np.shape(rr))
        ok = rr > 0
        if not (np.isfinite(rr).all() and np.isfinite(be).all()) or (ok.any() and (rr[ok].max() > 1e12 or be[ok].max() > 1 - 1e-12)):
            raise FloatingPointError(f"NB parameters out of range: r max {np.nanmax(rr):.3g}, beta max {np.nanmax(be):.3g}, "
                                     f"nan r {int(np.isnan(rr).sum())} nan beta {int(np.isnan(be).sum())}")
        out[ok] = rng.negative_binomial(rr[ok], 1 - be[ok])
        return out
    kd = gamma + nu
    useas = u.copy()
    for t in range(W * D):
        wk = t // D
        old = np.stack(n)                                                    # (G, R)
        G0 = len(old)
        fa = np.asarray(f)
        if regulate and t % D == 0:                                          # u holds mean fitness at its seasonal level
            tot = old.sum(0)
            mbar = np.where(tot > 0, (old * np.exp(fa)[:, None]).sum(0) / np.maximum(tot, 1), 1.0)
            u[:, wk] = useas[:, wk] - np.log(mbar)
        bb = gamma * np.exp(fa[:, None] + u[None, :, wk])                    # (G, R)
        lam = bb * (1 - mu)
        al, be = kab(lam, kd)
        mig = nu * old @ Mm                                                  # (G, R)
        new = np.zeros_like(old)
        dep = np.asarray(depth)
        newg = []                                                            # (par, type, counts)
        for dd in range(dep.max() + 1):
            idx = np.flatnonzero(dep == dd)
            j = rng.binomial(old[idx].astype(np.int64), 1 - al[idx])
            pa = np.asarray(par)[idx]
            Nb = np.where(pa[:, None] >= 0, 0.5 * (old[np.maximum(pa, 0)] + new[np.maximum(pa, 0)]), 0.0)
            qq = np.where(pa >= 0, np.asarray(qe)[idx], 0.0)
            io = mu * qq[:, None] * bb[np.maximum(pa, 0)] * Nb + mig[idx] + floor
            new[idx] = j + nb(j + io / lam[idx], be[idx])
            # arrivals into children of idx that do not exist yet, per type and region
            Nbg = 0.5 * (old[idx] + new[idx])                                # (n, R)
            alive = np.flatnonzero(Nbg.sum(1) > 0)
            for a_ in alive:
                g = idx[a_]
                free = np.array([jj for jj in range(M) if (int(g), jj) not in child and jj not in path[g]])
                if len(free) == 0:
                    continue
                qg = p[free] / (1.0 - p[list(path[g])].sum())                 # renormalised over g's possible types
                fc = f[g] + beta[free]                                       # (nf,)
                lc = gamma * np.exp(fc[:, None] + u[None, :, wk]) * (1 - mu)  # (nf, R)
                _, bc = kab(lc, kd)
                rr = mu * qg[:, None] * bb[g][None, :] * Nbg[a_][None, :] / lc
                k = nb(rr, bc)
                for ii in np.flatnonzero(k.sum(1) > 0):
                    newg.append((int(g), int(free[ii]), k[ii], float(qg[ii])))
                    child[(int(g), int(free[ii]))] = -1                      # placeholder, index set below
        n = list(new)
        for (g, jj, cnt, qq_) in newg:
            child[(g, jj)] = len(n)
            n.append(cnt.astype(float)); par.append(g); typ.append(jj); f.append(f[g] + beta[jj]); depth.append(depth[g] + 1)
            qe.append(qq_); path.append(path[g] | {jj})
        traj.append(None)
        traj[-1] = np.stack(n)
    G = len(n)
    Ntrue = np.zeros((G, R, W * D + 1))
    for t, x in enumerate(traj):
        Ntrue[:len(x), :, t] = x
    truth = dict(beta=beta, u=u, mu=mu, nu=nu, p=p)
    return _observe_keep_reg(Ntrue, np.asarray(par), np.asarray(typ), np.asarray(qe), M, F, W, D, _draw_psi(psi, W, s_psi, psi_sd, seed), w, rng, truth)


def simulate_reg_tau(R=3, w=(0.5, 0.3, 0.2), F=4, N0=150, M=120, W=24, D=2, mu=0.05, nu=0.1, psi=(0.04, 0.02, 0.03),
                     n_eff=6, eff=0.15, amp=0.08, phase=(0, 26, 13), seed=0, gamma=GAMMA, sub=28, p_pos=0.5, regulate=True, s_psi=0.0, psi_sd=0.0,
                     beta=None, u=None, n0=None, n_max=None):
    """Individual-level process by tau-leaping (sub steps a week): births at gamma e^{f+u},
    each a mutant with probability mu (type j with probability p_j, finite sites), deaths at
    gamma, emigration at nu to region r' with probability w_r' / (1 - w_r)."""
    rng = np.random.default_rng(seed)
    p = np.exp(rng.normal(0, 1.0, M)); p /= p.sum()
    beta = np.zeros(M)
    hit = rng.choice(M, n_eff, replace=False)
    beta[hit] = eff * np.where(rng.random(n_eff) < p_pos, 1, -1) * rng.uniform(0.5, 1.5, n_eff)
    if beta is not None:                                  # given (bd_reg_sbc.py: drawn from the priors)
        beta = np.asarray(beta, float).copy()
    u = _seasonal_u(R, W, amp, phase) if u is None else np.asarray(u, float).copy()
    Mm = migration_matrix(w)
    wr = np.asarray(w)
    n = np.stack([np.round(N0 * wr * R).astype(float) for _ in range(F)])     # (G, R)
    if n0 is not None:
        n = np.asarray(n0, float).copy()
    par, typ, f = [-1] * F, [-1] * F, [0.0] * F
    qe, path, pal = [0.0] * F, [frozenset()] * F, {}
    child = {}
    traj = [n.copy()]
    h = 1.0 / sub
    def allowed(g):                                     # g's possible types, renormalised (cached)
        if g not in pal:
            pa_ = p.copy(); pa_[list(path[g])] = 0; pal[g] = pa_ / pa_.sum()
        return pal[g]
    useas = u.copy()
    for wk in range(W):
        if regulate:                                                         # u holds mean fitness at its seasonal level
            fa = np.asarray(f); tot = n.sum(0)
            mbar = np.where(tot > 0, (n * np.exp(fa)[:, None]).sum(0) / np.maximum(tot, 1), 1.0)
            u[:, wk] = useas[:, wk] - np.log(mbar)
        for k_ in range(sub):
            fa = np.asarray(f)
            rate = gamma * np.exp(fa[:, None] + u[None, :, wk]) * h
            births = rng.poisson(rate * n)
            muts = rng.binomial(births, mu)
            deaths = np.minimum(rng.poisson(gamma * h * n), n + births - muts)
            n = n + births - muts - deaths
            em = rng.binomial(n.astype(np.int64), -np.expm1(-nu * h))
            n = n - em
            for r in range(R):
                if em[:, r].sum() == 0:
                    continue
                pr = Mm[r] / Mm[r].sum()
                dest = np.stack([rng.multinomial(int(e), pr) for e in em[:, r]])       # (G, R)
                n = n + dest
            gi, ri = np.nonzero(muts)
            add = {}
            for g, r in zip(gi, ri):
                for jj in rng.choice(M, size=int(muts[g, r]), p=allowed(int(g))):
                    key = (int(g), int(jj))
                    if key in child:
                        n[child[key], r] += 1
                    else:
                        add.setdefault(key, np.zeros(R))[r] += 1
            for key, cnt in add.items():
                child[key] = len(n)
                n = np.vstack([n, cnt]); par.append(key[0]); typ.append(key[1]); f.append(f[key[0]] + beta[key[1]])
                qe.append(float(allowed(key[0])[key[1]])); path.append(path[key[0]] | {key[1]})
            if (k_ + 1) % (sub // D) == 0:
                traj.append(n.copy())
        if n_max is not None and n.sum() > n_max:            # too large to analyse: the caller redraws
            return None
    G = len(n)
    Ntrue = np.zeros((G, R, W * D + 1))
    for t, x in enumerate(traj):
        Ntrue[:len(x), :, t] = x
    truth = dict(beta=beta, u=u, mu=mu, nu=nu, p=p)
    return _observe_keep_reg(Ntrue, np.asarray(par), np.asarray(typ), np.asarray(qe), M, F, W, D, _draw_psi(psi, W, s_psi, psi_sd, seed), w, rng, truth)


def crude_counts(Y, psi, gpar, depth, founder, D):
    """Starting counts from the data alone, (G, R, W D + 1). Each (genotype, region): y / psi
    smoothed over +-2 weeks, held at >= 1 from its first to its last sequence there (0 outside),
    linear on the latent grid. A parent is held at >= 1 in a region for the step in which a child
    first appears there, and between its own first and last positive step; it is not raised to
    its children's size (that made every ancestor of a large clade as large as the clade: starts
    1.5-2.3x the true total, NOTES s226). Founders start at their first value; others at 0."""
    Y = np.asarray(Y, float); G, R, W = Y.shape; T = W * D
    psi = np.broadcast_to(np.asarray(psi, float), (R, W))
    k = np.ones(5) / 5
    sm = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 2, Y) / psi[None]
    seen = Y > 0
    first = np.where(seen.any(2), seen.argmax(2), W)
    last = np.where(seen.any(2), W - 1 - seen[:, :, ::-1].argmax(2), -1)
    wk = np.arange(W)[None, None, :]
    alive = (wk >= first[:, :, None]) & (wk <= last[:, :, None])
    est = np.where(alive, np.maximum(1, np.round(sm)), 0)
    x = np.arange(T + 1) / D
    lo = np.clip(np.floor(x).astype(int) - 1, -1, W - 1); fr = x - np.floor(x)
    pad = np.concatenate([np.zeros((G, R, 1)), est], 2)
    i0 = np.clip(lo + 1, 0, W); i1 = np.clip(lo + 2, 0, W)
    Ng = np.round(pad[:, :, i0] * (1 - fr) + pad[:, :, i1] * fr)
    gpar = np.asarray(gpar); fo = np.asarray(founder, bool)
    for g in np.argsort(-np.asarray(depth)):                             # children before parents
        for r in range(R):
            nz = np.flatnonzero(Ng[g, r] > 0)
            if len(nz):
                Ng[g, r, nz[0]:nz[-1] + 1] = np.maximum(Ng[g, r, nz[0]:nz[-1] + 1], 1)
                if gpar[g] >= 0 and not fo[g]:
                    t0 = max(nz[0] - 1, 0)
                    Ng[gpar[g], r, t0:nz[0] + 1] = np.maximum(Ng[gpar[g], r, t0:nz[0] + 1], 1)
    Ng[fo, :, 0] = np.maximum(Ng[fo, :, 1], 1)
    Ng[~fo, :, 0] = 0
    return Ng


def init_rates(m, N, phi, psi_scale=True, grid=np.linspace(-2.5, 2.5, 41), rounds=2):
    """Coordinate maximisation of the complete-data log-likelihood at the starting counts over
    log mu, log nu and (psi_scale) a common shift of log psi: a start at mu 0.4x the truth made
    the first sweeps inflate every parent to supply its children (NOTES s226)."""
    phi = phi.clone()
    dirs = [[m.i_mu], [m.i_nu]] + ([list(range(m.i_psi, m.i_psi + m.R * m.W))] if psi_scale and m.unseen else [])
    for _ in range(rounds):
        for ix in dirs:
            best, bv = 0.0, -math.inf
            for s_ in grid:
                ph = phi.clone(); ph[ix] += float(s_)
                th = m.unpack(ph)
                v = m.logjoint(N, th, th["psi"] if m.unseen else None)
                if math.isfinite(v) and v > bv:
                    best, bv = float(s_), v
            phi[ix] += best
        grid = grid / 5
    return phi


def _draw_psi(psi, W, s_psi, psi_sd, seed):
    """(R, W) sequencing fractions from the inference model's prior: log psi[r, 0] ~ N(log psi[r],
    psi_sd^2), then a random walk with step sd s_psi (both 0: constant, as before). Its own
    generator, so the counts of a seed do not change with these settings (NOTES s226)."""
    psi = np.asarray(psi, float)
    g = np.random.default_rng(seed + 7919)
    lp = np.log(psi)[:, None] + psi_sd * g.standard_normal((len(psi), 1)) + np.concatenate(
        [np.zeros((len(psi), 1)), np.cumsum(s_psi * g.standard_normal((len(psi), W - 1)), 1)], 1)
    return np.exp(lp)


def _observe_keep_reg(Ntrue, par, typ, qe, M, F, W, D, psi, w, rng, truth):
    """qe[g]: the q of the edge into g (its parent's probability of this substitution among the
    parent's possible ones)."""
    G, R, _ = Ntrue.shape
    Yall = rng.poisson(psi[None, :, :] * Ntrue[:, :, D::D])                        # (G, R, W)
    seen = Yall.sum((1, 2)) > 0
    keep = seen.copy(); keep[:F] = True
    for g in np.flatnonzero(seen):
        a = par[g]
        while a >= 0 and not keep[a]:
            keep[a] = True; a = par[a]
    ids = np.flatnonzero(keep)
    loc = -np.ones(G, int); loc[ids] = np.arange(len(ids))
    K = len(ids)
    owner = -np.ones(G, int)
    for g in range(G):
        if keep[g]:
            continue
        a = par[g]
        while not keep[a]:
            a = par[a]
        owner[g] = loc[a]
    gpar = np.where(par[ids] >= 0, loc[np.maximum(par[ids], 0)], -1)
    q = np.where(gpar >= 0, qe[ids], 0.0)
    taken = np.bincount(gpar[gpar >= 0], weights=q[gpar >= 0], minlength=K)
    pool_true = np.zeros((K, R, W * D + 1))
    unk = np.flatnonzero(~keep)
    np.add.at(pool_true, owner[unk], Ntrue[unk])
    # features: count of each substitution type on the path from the founder
    X = np.zeros((K, M))
    depth = np.zeros(K, int)
    for i, g in enumerate(ids):
        a = g
        while par[a] >= 0:
            X[i, typ[a]] += 1; depth[i] += 1
            a = par[a]
    N_state = np.concatenate([Ntrue[ids].reshape(K * R, -1), pool_true.reshape(K * R, -1)])
    psi_rw = psi
    truth = dict(truth, psi=psi_rw)
    return dict(gpar=gpar, q=q, qpool=np.clip(1 - taken, 0, 1), X=X, founder=ids < F, depth=depth, Y=Yall[ids], w=np.asarray(w),
                D=D, N=N_state, latent=~seen[ids], truth=truth, G_sim=G)


def resample_model_law(d, seed=0):
    """Same state structure as d, new counts drawn from the model's own law at the true theta
    (founders keep their true start), and new sequences Poisson(psi N) for every state, pools
    included (stored as Ypool). The truth is then an exact posterior draw (up to the founders'
    start prior), so a correct sampler started there must not drift (NOTES s226)."""
    rng = np.random.default_rng(seed)
    tr = d["truth"]
    m = RegModel(d, device="cpu")
    th = dict(beta=torch.as_tensor(tr["beta"], dtype=F64), u=torch.as_tensor(np.asarray(tr["u"]), dtype=F64),
              mu=torch.tensor(float(tr["mu"]), dtype=F64), nu=torch.tensor(float(tr["nu"]), dtype=F64))
    b, lam, kd = m.rates(th)
    al, be = _kendall_ab(lam, kd * torch.ones_like(lam), m.dt)
    al, be, lam_, b_ = al.numpy(), be.numpy(), lam.numpy(), b.numpy()
    S, T, G, R = m.S, m.T, m.G, m.R
    N = np.zeros((S, T + 1))
    fo = m.founder.numpy()
    N[fo, 0] = np.asarray(d["N"])[fo, 0]
    depth = m.depth.numpy(); msrc = m.msrc.numpy(); has = m.has_src.numpy(); mq = m.mq.numpy()
    Mm = m.M.numpy(); mu, nu = float(tr["mu"]), float(tr["nu"])
    levels = [np.flatnonzero(depth == k) for k in range(depth.max() + 1)]
    for t in range(T):
        mig = nu * np.einsum("kgat,ab->kgbt", N[:, t:t + 1].reshape(2, G, R, 1), Mm).reshape(S)
        for idx in levels:
            src = msrc[idx]
            Nb = 0.5 * (N[src, t] + N[src, t + 1])
            io = np.where(has[idx], mu * mq[idx] * b_[src, t] * Nb, 0.0) + mig[idx] + m.floor
            j = rng.binomial(N[idx, t].astype(np.int64), 1 - al[idx, t])
            N[idx, t + 1] = j + rng.negative_binomial(j + io / lam_[idx, t], 1 - be[idx, t])
    psi = np.asarray(tr["psi"])                                                     # (R, W)
    Yall = rng.poisson(psi[m.r.numpy()] * N[:, m.obs_cols.numpy()])                  # (S, W)
    out = dict(d)
    out["N"] = N
    out["Y"] = Yall[:G * R].reshape(G, R, -1)
    out["Ypool"] = Yall[G * R:].reshape(G, R, -1)
    out["latent"] = out["Y"].sum((1, 2)) == 0
    return out
