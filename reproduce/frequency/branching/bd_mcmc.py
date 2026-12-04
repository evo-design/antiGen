"""Fully Bayesian birth-death-mutation model with integer latent counts, sampled by MCMC
(prototype on small simulated data; antiGen NOTES s225).

Latent N[s, t] >= 0 integers for every state s (sequenced genotypes, unsampled ancestors, one
pool of unobserved mutants per genotype) at week boundaries t = 0..T. Joint density

  p(y, N | theta) = prod_s prior(N[s,0]) prod_t P(N[s,t+1] | N[s,t], r[s,t]) Pois(y[s,t]; psi_t N[s,t+1])

with the exact one-week birth-death-immigration law (rates constant within the week):
  lam_s self-replication (gamma (1 - mu) for genotypes: a transmission carrying a mutation makes
  a mutant; gamma for pools, whose mutants stay in the pool), death gamma, immigration
  iota[s,t] = coef_s gamma N[parent(s), t] (coef_s = mu q_s), r = iota / lam_s;
  P(m | n, r) = sum_j Binom(j; n, 1 - alpha) NB(m - j; j + r, beta),
  alpha = gamma h / (1 + lam h), beta = lam h / (1 + lam h), h = expm1(rho) / rho, rho = lam - gamma
(surviving initial lineages are geometric, immigrants' total is NB with the same beta).
Moves: single-site integer random walks (Metropolis, symmetric), in 4 colour classes so that
no two updated sites share a term; interval shifts of a whole stretch of a path; mu by
random-walk MH on log mu (step adapted in burn-in); psi_t by its conjugate gamma; whole-path
FFBS proposals per depth parity on an exact integer grid (PathFFBS.sweep), and on a binned grid
for large lineages (PathFFBS.sweep_binned), each corrected by MH against the exact target.
Warm start from the ZIG filter (filter_init). Simulators: simulate (tau-leap, near continuous
time) and simulate_exact (the model's own law). Run: env DATA (pickle) or SIM/F/N0/MU/T/PSI/SEED,
D, INIT (truth | bad | filter), SWEEPS, BURN, FFBS, PIN, KMAX; bd_mcmc.sbatch on gpu_batch.
"""
import math
import numpy as np
import torch

F64 = torch.float64


def _h(rho):
    small = rho.abs() < 1e-8
    r = torch.where(small, torch.ones_like(rho), rho)
    return torch.where(small, 1 + rho / 2, torch.expm1(rho) / r)


def trans_logpmf(m, n, lam, kd, r, J=None, dt=1.0):
    """log P(N(1) = m | N(0) = n) for a linear birth-death process with immigration over one
    week, elementwise over broadcastable tensors (m, n integer-valued float64; r = iota / lam).
    J: number of j terms (default max min(n, m) + 1)."""
    m, n, lam, kd, r = torch.broadcast_tensors(m, n, lam, kd, r)
    h = _h((lam - kd) * dt) * dt
    la = torch.log(kd * h) - torch.log1p(lam * h)                   # log alpha
    l1a = -torch.log1p(lam * h) + torch.log1p((lam - kd) * h)       # log(1 - alpha) = log((1 + (lam-kd) h)/(1 + lam h))
    lb = torch.log(lam * h) - torch.log1p(lam * h)                  # log beta
    l1b = -torch.log1p(lam * h)                                     # log(1 - beta)
    J = int(torch.minimum(m, n).max().item()) + 1 if J is None else J
    j = torch.arange(J, dtype=F64, device=m.device).view(*([1] * m.dim()), J)
    M, Nn, R = m.unsqueeze(-1), n.unsqueeze(-1), r.unsqueeze(-1)
    ok = (j <= torch.minimum(M, Nn))
    jj = torch.where(ok, j, torch.zeros_like(j))
    x = (M - jj).clamp(min=0)
    s = jj + R
    lbin = (torch.lgamma(Nn + 1) - torch.lgamma(jj + 1) - torch.lgamma(Nn - jj + 1)
            + (Nn - jj) * la.unsqueeze(-1) + jj * l1a.unsqueeze(-1))
    # NB(x; s, beta); s = 0 is a point mass at 0
    s_pos = s > 0
    ss = torch.where(s_pos, s, torch.ones_like(s))
    lnb = torch.lgamma(x + ss) - torch.lgamma(ss) - torch.lgamma(x + 1) + x * lb.unsqueeze(-1) + ss * l1b.unsqueeze(-1)
    lnb = torch.where(s_pos, lnb, torch.where(x == 0, torch.zeros_like(x), torch.full_like(x, -math.inf)))
    t = torch.where(ok, lbin + lnb, torch.full_like(lbin, -math.inf))
    return torch.logsumexp(t, -1)


def obs_logpmf(y, N, psi):
    """log Poisson(y; psi N), with N = 0 allowing only y = 0."""
    lp = y * torch.log((psi * N).clamp(min=1e-300)) - psi * N - torch.lgamma(y + 1)
    return torch.where(N > 0, lp, torch.where(y > 0, torch.full_like(lp, -math.inf), torch.zeros_like(lp)))


class Model:
    """States s with parent par[s] (-1: none), mutation weight q[s] (coef = mu q), pool flag,
    founder flag (free N[s,0] with prior 1/N; others N[s,0] = 0). Y (S, T) sequences at the
    end of each week (y[s,t] observes N[s,t+1])."""

    def __init__(self, par, q, is_pool, founder, Y, gamma=7.0 / 3.0, device="cpu", D=7, iota_floor=1e-6):
        """D latent steps per week (y[s, w] observes N[s, D (w + 1)]); immigration over a step uses
        the parent's average count over the step, plus iota_floor per week."""
        t = lambda a, d=F64: torch.as_tensor(np.asarray(a), dtype=d, device=device)
        self.dev, self.gamma, self.D, self.dt, self.floor = device, gamma, int(D), 1.0 / D, float(iota_floor)
        self.par_np = np.asarray(par)
        self.has_par = t(self.par_np >= 0, torch.bool)
        self.par = t(np.maximum(self.par_np, 0), torch.long)
        self.q, self.is_pool, self.founder = t(q), t(is_pool, torch.bool), t(founder, torch.bool)
        self.Y = t(Y)
        self.S, self.W = self.Y.shape
        self.T = self.W * self.D                       # latent steps; N has T + 1 columns
        self.obs_cols = torch.arange(1, self.W + 1, device=device) * self.D
        depth = np.zeros(self.S, int)
        for s in range(self.S):                        # parents may come later in the order: iterate
            pass
        for _ in range(self.S):
            nd = np.where(self.par_np >= 0, depth[np.maximum(self.par_np, 0)] + 1, 0)
            if (nd == depth).all():
                break
            depth = nd
        self.depth = t(depth, torch.long)

    def lam(self, mu):
        return torch.where(self.is_pool, torch.full_like(self.q, self.gamma), self.gamma * (1 - mu) * torch.ones_like(self.q))

    def r(self, N, mu):
        """(S, T) immigrant NB size iota / lam for step t (parent's mean count over the step)."""
        lam = self.lam(mu)
        Np = 0.5 * (N[self.par, :-1] + N[self.par, 1:])
        iota = (mu * self.q * self.gamma)[:, None] * Np
        iota = torch.where(self.has_par[:, None], iota, torch.zeros_like(iota)) + self.floor
        return iota / lam[:, None]

    def trans(self, N, mu, rows=None, budget=2 ** 26):
        """(len(rows), T) transition terms; rows grouped by size so that the j-sum of each group
        is only as long as its own largest min(n, m), within a memory budget."""
        rows = torch.arange(self.S, device=self.dev) if rows is None else rows
        lam = self.lam(mu)[rows][:, None].expand(-1, self.T)
        r = self.r(N, mu)[rows]
        Nr = N[rows]
        mn = torch.minimum(Nr[:, 1:], Nr[:, :-1]).max(1).values
        order = torch.argsort(mn)
        out = torch.empty(len(rows), self.T, dtype=F64, device=self.dev)
        i = 0
        mn_s = mn[order].tolist()
        while i < len(rows):
            J = int(mn_s[i]) + 1
            j = i
            while j < len(rows) and (j - i + 1) * self.T * (int(mn_s[j]) + 1) <= budget:
                j += 1
            j = max(j, i + 1)
            J = int(mn_s[j - 1]) + 1
            o = order[i:j]
            out[o] = trans_logpmf(Nr[o, 1:], Nr[o, :-1], lam[o], torch.full_like(lam[o], self.gamma), r[o], J=J, dt=self.dt)
            i = j
        return out

    def obs(self, N, psi):
        """(S, T) on the latent grid: the week's observation term sits at the step it observes."""
        o = torch.zeros(self.S, self.T, dtype=F64, device=self.dev)
        o[:, self.obs_cols - 1] = obs_logpmf(self.Y, N[:, self.obs_cols], psi[None, :])
        return o

    def prior0(self, N):
        return torch.where(self.founder, -torch.log(N[:, 0].clamp(min=1)), torch.zeros_like(N[:, 0]))

    def logjoint(self, N, mu, psi):
        return float(self.trans(N, mu).sum() + self.obs(N, psi).sum() + self.prior0(N).sum())


class Sampler:
    def __init__(self, model, N, mu, psi, rng, step=None):
        self.m, self.N, self.mu, self.psi, self.rng = model, N.clone(), float(mu), psi.clone(), rng
        self.step = torch.ones(model.S, dtype=F64, device=model.dev) if step is None else step
        self.acc = {"site": [0, 0], "shift": [0, 0], "mu": [0, 0]}

    def _terms(self, N):
        m = self.m
        return m.trans(N, self.mu), m.obs(N, self.psi), m.prior0(N)

    def _assign(self, upd, dT, dO, dP):
        """Sum term deltas onto the updated site responsible for each term: trans[s,t] depends on
        N[s,t], N[s,t+1], N[par s, t]; obs[s,t] on N[s,t+1]; prior on N[s,0]. upd (S, T+1) bool,
        at most one updated site per term by construction."""
        m = self.m
        S, T = m.S, m.T
        tot = torch.zeros(S, T + 1, dtype=F64, device=m.dev)
        own0, own1 = upd[:, :-1], upd[:, 1:]
        hp = m.has_par[:, None]
        par0, par1 = upd[m.par, :-1] & hp, upd[m.par, 1:] & hp       # trans[s,t] also sees N[par,t], N[par,t+1]
        d = torch.where(torch.isnan(dT), torch.zeros_like(dT), dT)
        tot[:, :-1] += torch.where(own0, d, torch.zeros_like(d))
        tot[:, 1:] += torch.where(own1 & ~own0, d, torch.zeros_like(d))
        free = ~own0 & ~own1
        P_ = m.par[:, None].expand(-1, T)
        ar = torch.arange(T, device=m.dev).expand(S, -1)
        tot.index_put_((P_, ar), torch.where(par0 & free, d, torch.zeros_like(d)), accumulate=True)
        tot.index_put_((P_, ar + 1), torch.where(par1 & ~par0 & free, d, torch.zeros_like(d)), accumulate=True)
        tot[:, 1:] += torch.where(own1, dO, torch.zeros_like(dO))
        tot[:, 0] += torch.where(upd[:, 0], dP, torch.zeros_like(dP))
        return tot

    def site_sweep(self):
        m = self.m
        S, T = m.S, m.T
        tt = torch.arange(T + 1, device=m.dev)
        for dpar in (0, 1):
            for tpar in (0, 1):
                upd = ((m.depth % 2 == dpar)[:, None] & (tt % 2 == tpar)[None, :])
                upd &= ~((tt == 0)[None, :] & ~m.founder[:, None])            # N[s,0] fixed for non-founders
                z = torch.as_tensor(self.rng.standard_normal((S, T + 1)), device=m.dev)
                delta = torch.round(z * self.step[:, None])
                delta = torch.where(delta == 0, torch.sign(z), delta)
                Np = torch.where(upd, self.N + delta, self.N)
                bad = upd & (Np < 0)
                Np = torch.where(bad, self.N, Np)
                upd = upd & ~bad
                (T0, O0, P0), (T1, O1, P1) = self._terms(self.N), self._terms(Np)
                tot = self._assign(upd, T1 - T0, O1 - O0, P1 - P0)
                # -inf - -inf = nan: such a term was impossible before and after; treat as 0
                u = torch.as_tensor(self.rng.random((S, T + 1)), device=m.dev)
                accept = upd & (torch.log(u) < tot)
                self.N = torch.where(accept, Np, self.N)
                self.acc["site"][0] += int(accept.sum()); self.acc["site"][1] += int(upd.sum())

    def shift_sweep(self, max_len=None):
        """For each state of one depth parity: add the same integer to a random stretch of its path."""
        m = self.m
        S, T = m.S, m.T
        max_len = max_len or T
        tt = torch.arange(T + 1, device=m.dev)
        for dpar in (0, 1):
            sel = (m.depth % 2 == dpar)
            lo = torch.where(m.founder, 0, 1)
            L = torch.as_tensor(self.rng.integers(1, max_len + 1, S), device=m.dev)
            a = lo + (torch.as_tensor(self.rng.random(S), device=m.dev) * (T + 1 - lo).to(F64)).long()
            b = torch.minimum(a + L - 1, torch.full_like(a, T))
            upd = sel[:, None] & (tt[None, :] >= a[:, None]) & (tt[None, :] <= b[:, None])
            z = torch.as_tensor(self.rng.standard_normal(S), device=m.dev)
            delta = torch.round(z * self.step)
            delta = torch.where(delta == 0, torch.sign(z), delta)
            Np = torch.where(upd, self.N + delta[:, None], self.N)
            ok = ~((upd & (Np < 0)).any(1))
            upd = upd & ok[:, None]
            Np = torch.where(upd, Np, self.N)
            (T0, O0, P0), (T1, O1, P1) = self._terms(self.N), self._terms(Np)
            tot = self._assign(upd, T1 - T0, O1 - O0, P1 - P0).sum(1)      # per state
            u = torch.as_tensor(self.rng.random(S), device=m.dev)
            accept = upd.any(1) & (torch.log(u) < tot)
            self.N = torch.where(accept[:, None], Np, self.N)
            self.acc["shift"][0] += int(accept.sum()); self.acc["shift"][1] += int(upd.any(1).sum())

    def mu_step(self, sd=None, n=5):
        m = self.m
        sd = getattr(self, "mu_sd", 0.05) if sd is None else sd
        cur = float(m.trans(self.N, self.mu).sum())
        for _ in range(n):
            mp = self.mu * math.exp(sd * self.rng.standard_normal())
            new = float(m.trans(self.N, mp).sum())
            # flat prior on log mu: symmetric proposal in log mu
            if math.log(self.rng.random()) < new - cur:
                self.mu, cur = mp, new
                self.acc["mu"][0] += 1
            self.acc["mu"][1] += 1

    def psi_step(self, a0=1e-3, b0=1e-3):
        m = self.m
        shape = a0 + m.Y.sum(0)
        rate = b0 + self.N[:, self.m.obs_cols].sum(0)
        g = torch.as_tensor(self.rng.gamma(shape.cpu().numpy(), 1.0), dtype=F64, device=m.dev)
        self.psi = g / rate

    def adapt_mu(self, target=0.35):
        a, n = self.acc["mu"]; a0, n0 = getattr(self, "_mu_last", (0, 0))
        if n - n0 > 0:
            self.mu_sd = getattr(self, "mu_sd", 0.05) * math.exp((a - a0) / (n - n0) - target)
        self._mu_last = (a, n)

    def adapt_steps(self, c=0.6):
        self.step = torch.clamp(c * torch.sqrt(self.N.mean(1) + 1), min=1.0)


def simulate(F=3, N0=200, mu=0.05, M=200, T=20, psi=0.1, gamma=7.0 / 3.0, sub=28, D=7, seed=0):
    """Neutral finite-sites birth-death-mutation process with Poisson sampling. Returns the
    states an analysis would keep (sequenced genotypes, all their ancestors, one pool per kept
    genotype) with their true paths."""
    rng = np.random.default_rng(seed)
    p = np.exp(rng.normal(0, 1.2, M)); p /= p.sum()
    n = [float(N0)] * F
    par, qe, child = [-1] * F, [np.nan] * F, {}
    traj = [np.asarray(n)]
    for t in range(T):
        for k in range(sub):
            na = np.asarray(n, float)
            alive = np.flatnonzero(na > 0)
            lamd = gamma * na[alive] / sub
            births = rng.poisson(lamd)
            mut = rng.binomial(births, mu)
            deaths = np.minimum(rng.poisson(lamd), na[alive] + births - mut)
            na[alive] += births - mut - deaths
            n = list(na)
            for g, j in zip(np.repeat(alive, mut), rng.choice(M, size=int(mut.sum()), p=p)):
                key = (int(g), int(j))
                if key in child:
                    n[child[key]] += 1.0
                else:
                    child[key] = len(n); n.append(1.0); par.append(int(g)); qe.append(float(p[j]))
            if (k + 1) % (sub // D) == 0:
                traj.append(np.asarray(n))
    G = len(n)
    Ntrue = np.zeros((G, T * D + 1))
    for t, x in enumerate(traj):
        Ntrue[:len(x), t] = x
    return _observe_and_keep(Ntrue, par, qe, F, T, D, psi, mu, rng)


def simulate_exact(F=3, N0=200, mu=0.05, M=200, T=20, psi=0.1, gamma=7.0 / 3.0, D=7, seed=0, keep_all=False):
    """Draws from the model's own one-step law on the full (finite-sites) genotype tree: each step
    a genotype keeps Binom(N, 1 - alpha) surviving lineages, which with its immigrants give
    N' = j + NB(j + r, beta); r = mu q gamma Nbar_parent / lam with Nbar the parent's average over
    the step (parents are drawn first). Arrivals into never-seen children of g: total
    NB(sum r_j, beta) split Dirichlet-multinomially with concentrations r_j. Exact for every kept state;
    pools are sums of such genotypes (their within-step internal mutation is the only mismatch)."""
    rng = np.random.default_rng(seed)
    p = np.exp(rng.normal(0, 1.2, M)); p /= p.sum()
    dt = 1.0 / D
    lam = gamma * (1 - mu)
    h = math.expm1((lam - gamma) * dt) / (lam - gamma)
    alpha, beta = gamma * h / (1 + lam * h), lam * h / (1 + lam * h)
    n = [float(N0)] * F
    par, qe, depth, child = [-1] * F, [np.nan] * F, [0] * F, {}
    taken = [0.0] * F                                   # q mass of g's existing children
    traj = [np.asarray(n)]
    def nb(r, size=None):
        r = np.asarray(r, float)
        out = np.zeros(r.shape)
        ok = r > 0
        out[ok] = rng.negative_binomial(r[ok], 1 - beta)
        return out
    for t in range(T * D):
        old = np.asarray(n, float)
        new = old.copy()
        born = np.zeros(len(old), bool)
        dep = np.asarray(depth)
        for d in range(dep.max() + 1):
            idx = np.flatnonzero((dep == d) & ~born[:len(dep)])
            if len(idx) == 0:
                continue
            j = rng.binomial(old[idx].astype(np.int64), 1 - alpha)
            pi = np.asarray(par)[idx]
            Nbar = np.where(pi >= 0, 0.5 * (old[np.maximum(pi, 0)] + new[np.maximum(pi, 0)]), 0.0)
            r = np.where(pi >= 0, mu * np.asarray(qe)[idx] * gamma * Nbar / lam, 0.0)
            r = np.nan_to_num(r)
            new[idx] = j + nb(j + r)
            # arrivals into children of idx that do not exist yet
            Nb = 0.5 * (old[idx] + new[idx])
            rnew = mu * gamma * Nb / lam * np.maximum(0.0, 1 - np.asarray(taken)[idx])
            k = nb(rnew)
            cg = mu * gamma * Nb / lam                          # r_j = cg p_j for each child type of g
            for g, kk, c_ in zip(idx[k > 0], k[k > 0], cg[k > 0]):
                free = np.array([jj for jj in range(M) if (int(g), jj) not in child])
                # independent NB(r_j, beta) arrivals, given their total: Dirichlet-multinomial with
                # concentrations r_j (NOTES s225: an earlier version used p_j, clumping arrivals)
                w = rng.gamma(np.maximum(c_ * p[free], 1e-300))
                w = p[free] / p[free].sum() if w.sum() <= 0 else w / w.sum()
                cnt = rng.multinomial(int(kk), w)
                for jj, c in zip(free[cnt > 0], cnt[cnt > 0]):
                    child[(int(g), int(jj))] = len(n)
                    n.append(0.0); par.append(int(g)); qe.append(float(p[jj])); depth.append(d + 1); taken.append(0.0)
                    taken[g] += float(p[jj])
                    new = np.r_[new, float(c)]; old = np.r_[old, 0.0]; born = np.r_[born, True]
                    dep = np.asarray(depth)
        n = list(new)
        traj.append(np.asarray(n))
    G = len(n)
    Ntrue = np.zeros((G, T * D + 1))
    for t, x in enumerate(traj):
        Ntrue[:len(x), t] = x
    return _observe_and_keep(Ntrue, np.asarray(par), np.asarray(qe), F, T, D, psi, mu, rng, keep_all=keep_all)


def _observe_and_keep(Ntrue, par, qe, F, T, D, psi, mu, rng, keep_all=False):
    """keep_all: every genotype that ever existed is a state (pools then hold only children that
    never arrived, so the model is exact)."""
    G = len(Ntrue)
    Yall = rng.poisson(psi * Ntrue[:, D::D])
    par = np.asarray(par); qe = np.asarray(qe)
    seen = Yall.sum(1) > 0
    keep = seen.copy(); keep[:F] = True
    if keep_all:
        keep[:] = True
    for g in np.flatnonzero(seen):
        a = par[g]
        while a >= 0 and not keep[a]:
            keep[a] = True; a = par[a]
    ids = np.flatnonzero(keep)
    loc = -np.ones(G, int); loc[ids] = np.arange(len(ids))
    K = len(ids)
    # pools: unkept genotypes belong to the pool of their nearest kept ancestor
    owner = -np.ones(G, int)
    for g in range(G):
        if keep[g]:
            continue
        a = par[g]
        while not keep[a]:
            a = par[a]
        owner[g] = loc[a]
    gpar = np.where(par[ids] >= 0, loc[np.maximum(par[ids], 0)], -1)
    q_g = np.where(gpar >= 0, qe[ids], 0.0)
    taken = np.bincount(gpar[gpar >= 0], weights=q_g[gpar >= 0], minlength=K)
    pool_true = np.zeros((K, T * D + 1))
    unk = np.flatnonzero(~keep)
    np.add.at(pool_true, owner[unk], Ntrue[unk])
    parS = np.r_[gpar, np.arange(K)]
    qS = np.r_[q_g, np.clip(1 - taken, 0, 1)]
    poolS = np.r_[np.zeros(K, bool), np.ones(K, bool)]
    founderS = np.r_[ids < F, np.zeros(K, bool)]
    YS = np.r_[Yall[ids], np.zeros((K, T))]
    NS = np.r_[Ntrue[ids], pool_true]
    latent = np.r_[~seen[ids], np.zeros(K, bool)]
    return dict(par=parS, q=qS, is_pool=poolS, founder=founderS, Y=YS, N=NS, latent=latent, mu=mu, psi=psi,
                G_sim=G, K=K)


def filter_init(d, m, device="cuda"):
    """Warm start from the ZIG assumed-density filter (antiGen.frequency.branching, NOTES s224):
    fit it to the same data (Cox inflow, depletion, pools keeping their mutants: the MCMC model's
    law), then take mu-hat, the profiled psi_t and each state's filtered expected count
    E[N | y_<=t] at the week ends, interpolated linearly onto the latent grid and rounded.
    Founders' step 0 from the filter's initial state. Returns N (S, T+1), mu, psi (W,), info."""
    import scipy.sparse as sps
    from antiGen.frequency import mlr, branching as br
    pool = np.asarray(d["is_pool"]); G = int((~pool).sum())
    par = np.asarray(d["par"])[:G]
    Yg = np.asarray(d["Y"])[:G].T                                   # (W, G)
    inp = mlr.MLRInputs(gids=np.arange(G), Y=Yg, X=sps.csr_matrix((G, 1)), feat_ids=np.zeros(1, int), fmask=np.zeros(1),
                        parent_local=par, logq=np.full(G, np.nan), t0=0)
    lq = np.where(par >= 0, np.log(np.maximum(np.asarray(d["q"])[:G], 1e-300)), np.nan)
    fm = br.BranchingModel(inp, lq, n0=1e3, mu0=0.01, device=device, latent=np.asarray(d["latent"])[:G],
                           founder=np.asarray(d["founder"])[:G], pool=True, n_alt2=None, fix=("log_mu2",), cox=True, deplete=True)
    mlr.fit(fm, ftol=1e-10)
    with torch.no_grad():
        f_ = fm.fitness(); uc = fm.uc(); la, lb, k, th = fm.initial_state(); kd = torch.full_like(f_, fm.gamma)
        means = [(1 - torch.exp(la)) * k * th]
        psi = []
        for t in range(fm.Y.shape[0]):
            b = fm.gamma * torch.exp(f_ + uc[t])
            la, lb, k, th, mean = br.zig_predict(la, lb, k, th, fm.b_self(b), kd, None, imm=fm._imm((la, lb, k, th), b))
            p = fm.Y[t].sum() / mean.sum()
            _, la, lb, k, th = br.zig_update(la, lb, k, th, fm.Y[t], p)
            psi.append(float(p)); means.append((1 - torch.exp(la)) * k * th)
        Mw = torch.stack(means, 1).to(F64)                          # (S, W+1) at week boundaries
    D = m.D
    x = torch.arange(m.T + 1, device=Mw.device, dtype=F64) / D
    lo = torch.clamp(x.floor().long(), max=m.W - 1); fr = x - lo
    N = torch.round(Mw[:, lo] * (1 - fr) + Mw[:, lo + 1] * fr)
    N[~m.founder.to(N.device), 0] = 0
    N = N.to(m.dev)
    # the observations need N > 0 where y > 0
    yo = m.Y > 0
    Nw = N[:, m.obs_cols]
    N[:, m.obs_cols] = torch.where(yo & (Nw < 1), torch.ones_like(Nw), Nw)
    s = fm.summary()
    info = dict(filter_mu=float(s["mu"]), filter_N=float(s["N"]))
    return N, float(s["mu"]), torch.as_tensor(psi, dtype=F64, device=m.dev), info


def crude_init(d, m, psi0):
    """Feasible start: every state >= 1 from step 1 (founders from step 0), observed genotypes at
    their week's sequence count / psi0."""
    D, W = m.D, m.W
    Y = np.asarray(d["Y"])
    est = np.maximum(1.0, np.round(Y / psi0))
    N = np.repeat(est, D, axis=1)
    N = np.concatenate([N[:, :1], N], 1)
    N[~np.asarray(d["founder"]), 0] = 0
    return torch.as_tensor(N, dtype=F64, device=m.dev)


def run(d, init="truth", sweeps=3000, burn=1000, seed=0, device="cuda", thin=10, log_every=250, shifts=True, ffbs=0, D=7, pin=0, kmax=1024):
    import json, time
    m = Model(d["par"], d["q"], d["is_pool"], d["founder"], d["Y"], device=device, D=D)
    rng = np.random.default_rng(seed)
    info = {}
    if init == "filter":
        N, mu, psi, info = filter_init(d, m, device)
        print("filter init", info, "mu/true", mu / d["mu"], "psi/true", float(psi.mean()) / d["psi"],
              "logjoint", m.logjoint(N, mu, psi), flush=True)
    elif init == "truth":
        N = torch.as_tensor(d["N"], dtype=F64, device=device); mu = d["mu"]; psi = torch.full((m.W,), d["psi"], dtype=F64, device=device)
    else:
        psi0 = d["psi"] / 2
        N = crude_init(d, m, psi0); mu = 5 * d["mu"]; psi = torch.full((m.W,), psi0, dtype=F64, device=device)
    smp = Sampler(m, N, mu, psi, rng)
    smp.adapt_steps()
    fb = PathFFBS(smp) if ffbs else None
    trace, keepN = [], []
    t0 = time.time()
    for it in range(sweeps):
        if fb is not None and it % ffbs == 0:
            fb.sweep(kmax=kmax)
            fb.sweep_binned(kmax)
            if it >= pin:
                smp.psi_step()
        smp.site_sweep()
        if shifts:
            smp.shift_sweep()
        if it >= pin:                    # parameters held at the warm start for the first pin sweeps
            smp.psi_step()
            smp.mu_step()
        if it < burn // 2 and it % 50 == 49:
            smp.adapt_steps()
        if it < burn // 2 and it % 10 == 9:
            smp.adapt_mu()
        if it % thin == 0:
            trace.append((it, smp.mu, float(smp.psi.mean()), m.logjoint(smp.N, smp.mu, smp.psi)))
            if it >= burn:
                keepN.append(smp.N.cpu().numpy().copy())
        if it % log_every == 0:
            print(f"  it {it} mu/true {smp.mu / d['mu']:.3f} psi/true {float(smp.psi.mean()) / d['psi']:.3f} logjoint {trace[-1][3]:.1f} "
                  f"acc site {smp.acc['site'][0] / max(1, smp.acc['site'][1]):.2f} shift {smp.acc['shift'][0] / max(1, smp.acc['shift'][1]):.2f} "
                  f"mu {smp.acc['mu'][0] / max(1, smp.acc['mu'][1]):.2f} ffbs {smp.acc.get('ffbs', [0, 1])[0] / max(1, smp.acc.get('ffbs', [0, 1])[1]):.2f} binned {smp.acc.get('binned', [0, 0])[0]}/{smp.acc.get('binned', [0, 0])[1]}  {time.time() - t0:.0f}s", flush=True)
    tr = np.array(trace)
    post = tr[tr[:, 0] >= burn]
    mus = post[:, 1] / d["mu"]
    out = dict(init=init, ffbs=ffbs, D=D, pin=pin, **info, mu_post_mean=float(mus.mean()), mu_ci=[float(np.quantile(mus, .025)), float(np.quantile(mus, .975))],
               psi_post_mean=float((post[:, 2] / d["psi"]).mean()), psi_ci=[float(np.quantile(post[:, 2] / d["psi"], .025)), float(np.quantile(post[:, 2] / d["psi"], .975))], logjoint_truth=m.logjoint(torch.as_tensor(d["N"], dtype=F64, device=device), d["mu"], torch.full((m.W,), d["psi"], dtype=F64, device=device)),
               logjoint_post_mean=float(post[:, 3].mean()), sec=round(time.time() - t0))
    # coverage of the true counts by the posterior 95% interval, at the week ends, by kind of state
    Ns = np.stack(keepN)                                           # (n, S, T+1)
    cols = np.arange(m.D, m.T + 1, m.D)
    truth = np.asarray(d["N"])[:, cols]
    lo, hi = np.quantile(Ns[:, :, cols], [.025, .975], axis=0)
    inside = (truth >= lo) & (truth <= hi)
    pp = np.asarray(d["par"]); gen_child = (pp >= 0) & ~np.asarray(d["is_pool"])
    is_par = np.zeros(m.S, bool); is_par[pp[gen_child]] = True                 # has a non-pool child
    lat = np.asarray(d["latent"]); pool = np.asarray(d["is_pool"]); fo = np.asarray(d["founder"])
    for name, sel in (("latent parents", is_par & lat), ("sequenced parents", is_par & ~lat & ~fo), ("founders", fo),
                      ("sequenced, no child", ~is_par & ~lat & ~pool & ~fo), ("pools", pool)):
        out[f"cover95 {name}"] = (float(inside[sel].mean()), int(sel.sum()))
    print("RES", json.dumps(out), flush=True)
    return out, tr


# --------------------------------------------------------------------------------------------
# Whole-path proposals: forward-filter backward-sample on an integer grid 0..K (NOTES s225)
# --------------------------------------------------------------------------------------------

def _kendall_ab(lam, kd, dt):
    h = _h((lam - kd) * dt) * dt
    return kd * h / (1 + lam * h), lam * h / (1 + lam * h)


class PathFFBS:
    """Proposes a new path for each state in `idx` (all of one depth parity, so no two of them
    are parent and child), conditional on everything else, from the exact conditional of the
    grid-truncated chain; transition rows from the pgf G1(z)^n G_I(z) by FFT. Exactness comes
    from the MH correction with the exact target (truncation and FFT round-off only change the
    acceptance rate)."""

    def __init__(self, sampler, floor=1e-300, budget=1.5e9):
        """budget: doubles in the (B, T, K+1, K+1) potential array of one chunk."""
        self.s, self.floor, self.budget = sampler, floor, budget

    def _rows(self, alpha, beta, r, K, L):
        """(B, K+1, K+1) P(n -> m) for n, m in 0..K, by FFT of G1^n G_I on L points.
        alpha, beta (B,); r (B,)."""
        dev = r.device
        k = torch.arange(L, device=dev, dtype=F64)
        z = torch.exp(2j * math.pi * k / L)                                       # (L,)
        a, b = alpha[:, None].to(torch.complex128), beta[:, None].to(torch.complex128)
        G1 = a + (1 - a) * (1 - b) * z[None, :] / (1 - b * z[None, :])          # (B, L)
        GI = torch.exp(r[:, None].to(torch.complex128) * (torch.log(1 - b) - torch.log(1 - b * z[None, :])))
        n = torch.arange(K + 1, device=dev, dtype=F64)
        Pw = torch.exp(n[None, :, None].to(torch.complex128) * torch.log(G1)[:, None, :])   # (B, K+1, L)
        rows = torch.fft.fft(Pw * GI[:, None, :], dim=-1).real / L                # coefficients (conj symmetric)
        # fft with z = exp(+2 pi i k / L) evaluates sum_m c_m z^m; coefficients are the inverse DFT
        return rows

    def propose(self, idx, K):
        """All T pairwise potentials are built at once ((B, T, K+1, K+1)); then a sequential
        forward filter and backward sample."""
        sp, m = self.s, self.s.m
        dev, S, T = m.dev, m.S, m.T
        B = len(idx)
        L = 1 << int(math.ceil(math.log2(2 * K + 64)))
        mu, psi, N = sp.mu, sp.psi, sp.N
        lam_all = m.lam(mu)
        lam = lam_all[idx]
        alpha, beta = _kendall_ab(lam, torch.full_like(lam, m.gamma), m.dt)
        r_all = m.r(N, mu)                                                         # (S, T)
        grid = torch.arange(K + 1, device=dev, dtype=F64)
        # own transitions, all steps: (B*T, K+1, K+1)
        A = torch.empty(B, T, K + 1, K + 1, dtype=F64, device=dev)
        tb = max(1, int(2 ** 25 // (B * (K + 1) * L)))              # time block: bounded FFT scratch
        for t0 in range(0, T, tb):
            t1 = min(T, t0 + tb)
            rows = self._rows(alpha.repeat_interleave(t1 - t0), beta.repeat_interleave(t1 - t0), r_all[idx, t0:t1].reshape(-1), K, L)
            A[:, t0:t1] = rows[:, :, :K + 1].clamp(min=self.floor).log().view(B, t1 - t0, K + 1, K + 1)
            del rows
        # children's terms through n_t + n_{t+1}
        pos = -torch.ones(S, dtype=torch.long, device=dev); pos[idx] = torch.arange(B, device=dev)
        ch = torch.nonzero(m.has_par & (pos[m.par] >= 0)).squeeze(1)
        if len(ch):
            cb = pos[m.par[ch]]
            lam_c = lam_all[ch]
            U = torch.arange(2 * K + 1, device=dev, dtype=F64)
            E_ = len(ch)
            Jc = torch.minimum(N[ch, 1:], N[ch, :-1]).max(1).values + 1                   # (E,) j-sum length per child
            f = torch.empty(E_, T, 2 * K + 1, dtype=F64, device=dev)
            order = torch.argsort(Jc); Jl = Jc[order].tolist()
            i = 0
            while i < E_:
                j = i + 1
                while j < E_ and (j - i + 1) * T * (2 * K + 1) * Jl[j] <= 2 ** 25:
                    j += 1
                o = order[i:j]
                shp = (len(o), T, 2 * K + 1)
                iota = (mu * m.q[ch[o]] * m.gamma)[:, None, None] * (U[None, None, :] / 2) + m.floor
                f[o] = trans_logpmf(N[ch[o], 1:][:, :, None].expand(shp), N[ch[o], :-1][:, :, None].expand(shp),
                                    lam_c[o][:, None, None].expand(shp), torch.full(shp, m.gamma, dtype=F64, device=dev),
                                    (iota / lam_c[o][:, None, None]).expand(shp), J=int(Jl[j - 1]), dt=m.dt)
                i = j
            cf = torch.zeros(B, T, 2 * K + 1, dtype=F64, device=dev).index_add_(0, cb, f)
            ii = grid.long()[:, None] + grid.long()[None, :]
            A = A + cf[:, :, ii]
        # unary at the observed steps
        Un = torch.zeros(B, T + 1, K + 1, dtype=F64, device=dev)
        Un[:, m.obs_cols, :] = obs_logpmf(m.Y[idx][:, :, None], grid[None, None, :], psi[None, :, None])
        # forward
        la0 = torch.full((B, K + 1), -math.inf, dtype=F64, device=dev)
        fo = m.founder[idx]
        la0[~fo, 0] = 0.0
        p0 = -torch.log(grid.clamp(min=1)); p0 = p0 - torch.logsumexp(p0, 0)
        la0[fo] = p0
        fwd = torch.empty(B, T + 1, K + 1, dtype=F64, device=dev); fwd[:, 0] = la0
        for t in range(T):
            nxt = torch.logsumexp(fwd[:, t, :, None] + A[:, t], 1) + Un[:, t + 1]
            fwd[:, t + 1] = nxt - torch.logsumexp(nxt, 1, keepdim=True)
        # backward: sample the new path; score new and current paths under the proposal
        cur = N[idx].long()
        inside = (cur <= K).all(1)
        curc = cur.clamp(max=K)
        G = torch.as_tensor(sp.rng.gumbel(size=(B, T + 1, K + 1)), device=dev)
        new = torch.zeros(B, T + 1, dtype=torch.long, device=dev)
        new[:, T] = torch.argmax(fwd[:, T] + G[:, T], 1)
        lq_new = fwd[:, T].gather(1, new[:, T:T + 1]).squeeze(1)
        lq_cur = fwd[:, T].gather(1, curc[:, T:T + 1]).squeeze(1)
        ar = torch.arange(B, device=dev)
        for t in range(T - 1, -1, -1):
            pn = fwd[:, t] + A[ar, t, :, new[:, t + 1]]
            pn = pn - torch.logsumexp(pn, 1, keepdim=True)
            new[:, t] = torch.argmax(pn + G[:, t], 1)
            lq_new += pn.gather(1, new[:, t:t + 1]).squeeze(1)
            pc = fwd[:, t] + A[ar, t, :, curc[:, t + 1]]
            pc = pc - torch.logsumexp(pc, 1, keepdim=True)
            lq_cur += pc.gather(1, curc[:, t:t + 1]).squeeze(1)
        lq_cur = torch.where(inside, lq_cur, torch.full_like(lq_cur, -math.inf))
        return new.to(F64), lq_new, lq_cur

    def propose_binned(self, s_, n_exact=64, c=0.45, nu=768):
        """Whole-path proposal for one large state on a coarse grid: values 0..n_exact-1 exactly,
        then bins of width ~ c sqrt(v); a bin path by FFBS with approximate potentials (exact law
        where either end is < n_exact, else a moment-matched Gaussian; children's terms
        interpolated in the parent's n_t + n_{t+1}), then a uniform value within each bin. The
        proposal probability of any path is computable, so the MH step keeps the chain exact."""
        sp, m = self.s, self.s.m
        dev, T = m.dev, m.T
        mu, psi, N = sp.mu, sp.psi, sp.N
        mx = float(N[s_].max())
        V = 1.5 * mx + 24 * math.sqrt(mx + 1) + n_exact
        edges = list(range(n_exact + 1))
        while edges[-1] < V:
            edges.append(edges[-1] + max(1, int(round(c * math.sqrt(edges[-1])))))
        E_ = torch.as_tensor(edges, dtype=F64, device=dev)              # bin b = [E_b, E_{b+1})
        lo, w = E_[:-1], E_[1:] - E_[:-1]
        nb = len(lo)
        rep = torch.floor(lo + (w - 1) / 2)                              # representative integer
        lw = torch.log(w)
        lam = m.lam(mu)[s_]
        alpha, beta = _kendall_ab(lam[None], torch.full((1,), m.gamma, dtype=F64, device=dev), m.dt)
        alpha, beta = float(alpha), float(beta)
        r_t = m.r(N, mu)[s_]                                             # (T,)
        # Gaussian moments of P(. | n) per step: mean, var (exact moments of the one-step law)
        n_ = rep[None, :, None]; r_ = r_t[:, None, None]
        mean = (n_ * (1 - alpha) + r_ * beta) / (1 - beta)
        var = ((n_ * (1 - alpha) + r_) * beta + n_ * alpha * (1 - alpha)) / (1 - beta) ** 2
        var = var.clamp(min=0.25)
        mprime = rep[None, None, :]
        A = -0.5 * (mprime - mean) ** 2 / var - 0.5 * torch.log(2 * math.pi * var) + lw[None, None, :]   # (T, nb, nb)
        # exact rows / columns where an end is small
        ne = n_exact
        lamT = torch.full((T, ne, nb), float(lam), dtype=F64, device=dev)
        ex1 = trans_logpmf(rep[None, None, :].expand(T, ne, nb), rep[None, :ne, None].expand(T, ne, nb), lamT,
                           torch.full_like(lamT, m.gamma), r_t[:, None, None].expand(T, ne, nb), J=ne, dt=m.dt)
        ex2 = trans_logpmf(rep[None, None, :ne].expand(T, nb, ne), rep[None, :, None].expand(T, nb, ne), lamT.transpose(1, 2),
                           torch.full_like(lamT.transpose(1, 2), m.gamma), r_t[:, None, None].expand(T, nb, ne), J=ne, dt=m.dt)
        A[:, :ne, :] = ex1 + lw[None, None, :]
        A[:, :, :ne] = ex2 + lw[None, None, :ne]
        # children: f_c(U) on a grid of U, interpolated at rep_b + rep_b'
        ch = torch.nonzero(m.has_par & (m.par == s_)).squeeze(1)
        if len(ch):
            Umax = float(2 * rep[-1])
            ug = torch.unique(torch.cat([torch.arange(0, 2 * ne, dtype=F64, device=dev),
                                         torch.exp(torch.linspace(math.log(2 * ne), math.log(Umax + 1), nu, dtype=F64, device=dev)).floor()]))
            Lc = m.lam(mu)[ch]
            Jc = int(torch.minimum(N[ch, 1:], N[ch, :-1]).max()) + 1
            fsum = torch.zeros(T, len(ug), dtype=F64, device=dev)
            step = max(1, int(2 ** 25 // (T * len(ug) * Jc)))
            for i in range(0, len(ch), step):
                cc = ch[i:i + step]; shp = (len(cc), T, len(ug))
                iota = (mu * m.q[cc] * m.gamma)[:, None, None] * (ug[None, None, :] / 2) + m.floor
                fsum += trans_logpmf(N[cc, 1:][:, :, None].expand(shp), N[cc, :-1][:, :, None].expand(shp),
                                     Lc[i:i + step][:, None, None].expand(shp), torch.full(shp, m.gamma, dtype=F64, device=dev),
                                     (iota / Lc[i:i + step][:, None, None]).expand(shp), J=Jc, dt=m.dt).sum(0)
            Uq = (rep[:, None] + rep[None, :]).reshape(-1)
            k = torch.clamp(torch.searchsorted(ug, Uq, right=True) - 1, 0, len(ug) - 2)
            fr = ((Uq - ug[k]) / (ug[k + 1] - ug[k])).clamp(0, 1)
            A = A + (fsum[:, k] * (1 - fr) + fsum[:, k + 1] * fr).view(T, nb, nb)
        Un = torch.zeros(T + 1, nb, dtype=F64, device=dev)
        Un[m.obs_cols] = obs_logpmf(m.Y[s_][:, None], rep[None, :], psi[:, None])
        if bool(m.founder[s_]):
            la0 = -torch.log(rep.clamp(min=1)) + lw
            la0 = la0 - torch.logsumexp(la0, 0)
        else:
            la0 = torch.full((nb,), -math.inf, dtype=F64, device=dev); la0[0] = 0.0
        fwd = torch.empty(T + 1, nb, dtype=F64, device=dev); fwd[0] = la0
        for t in range(T):
            x = torch.logsumexp(fwd[t][:, None] + A[t], 0) + Un[t + 1]
            fwd[t + 1] = x - torch.logsumexp(x, 0)
        cur = N[s_]
        if float(cur.max()) >= float(E_[-1]):
            return None
        cb = torch.searchsorted(E_, cur, right=True) - 1                 # current path's bins
        G = torch.as_tensor(sp.rng.gumbel(size=(T + 1, nb)), device=dev)
        nbn = torch.zeros(T + 1, dtype=torch.long, device=dev)
        nbn[T] = torch.argmax(fwd[T] + G[T])
        lq_new = fwd[T, nbn[T]].clone(); lq_cur = fwd[T, cb[T]].clone()
        for t in range(T - 1, -1, -1):
            pn = fwd[t] + A[t, :, nbn[t + 1]]; pn = pn - torch.logsumexp(pn, 0)
            nbn[t] = torch.argmax(pn + G[t]); lq_new += pn[nbn[t]]
            pc = fwd[t] + A[t, :, cb[t + 1]]; pc = pc - torch.logsumexp(pc, 0)
            lq_cur += pc[cb[t]]
        u = torch.as_tensor(sp.rng.random(T + 1), device=dev)
        newv = lo[nbn] + torch.floor(u * w[nbn])
        # within-bin uniform choice; step 0 of a non-founder is fixed at 0 (bin 0 has width 1)
        lq_new = lq_new - lw[nbn].sum(); lq_cur = lq_cur - lw[cb].sum()
        return newv, lq_new, lq_cur

    def sweep_binned(self, kmin):
        """Binned whole-path MH update of every state whose dense grid would exceed kmin."""
        sp, m = self.s, self.s.m
        acc = sp.acc.setdefault("binned", [0, 0])
        mx = sp.N.max(1).values
        Ks = torch.clamp(2 ** torch.ceil(torch.log2(1.5 * mx + 24)), min=32)
        for s_ in torch.nonzero(Ks > kmin).squeeze(1).tolist():
            out = self.propose_binned(s_)
            acc[1] += 1
            if out is None:
                continue
            newv, lq_new, lq_cur = out
            chunk = torch.tensor([s_], device=m.dev)
            if not bool(m.founder[s_]):
                newv[0] = sp.N[s_, 0]
            Np = sp.N.clone(); Np[s_] = newv
            dlog = float(self._delta(chunk, Np)[0])
            if math.log(sp.rng.random()) < dlog + float(lq_cur - lq_new):
                sp.N = Np; acc[0] += 1

    def _delta(self, chunk, Np):
        """Per state of chunk: log target(Np) - log target(N), from the rows it touches only
        (its own transition, observation and prior terms, and its children's transitions)."""
        sp, m = self.s, self.s.m
        pos = -torch.ones(m.S, dtype=torch.long, device=m.dev); pos[chunk] = torch.arange(len(chunk), device=m.dev)
        ch = torch.nonzero(m.has_par & (pos[m.par] >= 0)).squeeze(1)
        rows = torch.cat([chunk, ch])
        def tot(N):
            tr = m.trans(N, sp.mu, rows).sum(1)
            own = tr[:len(chunk)] + obs_logpmf(m.Y[chunk], N[chunk][:, m.obs_cols], sp.psi[None, :]).sum(1) + m.prior0(N)[chunk]
            return own.index_add(0, pos[m.par[ch]], tr[len(chunk):])
        return tot(Np) - tot(sp.N)

    def sweep(self, kmax=1024):
        """One FFBS-MH update of every state whose grid fits in kmax, by depth parity, in buckets
        of grid size."""
        sp, m = self.s, self.s.m
        acc = sp.acc.setdefault("ffbs", [0, 0])
        mx = sp.N.max(1).values
        Ks = torch.clamp(2 ** torch.ceil(torch.log2(1.5 * mx + 24)), min=32)
        for dpar in (0, 1):
            for K in sorted(set(Ks.tolist())):
                if K > kmax:
                    continue
                idx = torch.nonzero((m.depth % 2 == dpar) & (Ks == K)).squeeze(1)
                if len(idx) == 0:
                    continue
                for chunk in torch.split(idx, max(1, int(self.budget // (m.T * (K + 1) ** 2)))):
                    newp, lq_new, lq_cur = self.propose(chunk, int(K))
                    keep0 = ~m.founder[chunk]                                       # N[s,0] fixed for non-founders
                    newp[keep0, 0] = sp.N[chunk[keep0], 0]
                    Np = sp.N.clone(); Np[chunk] = newp
                    dlog = self._delta(chunk, Np)
                    u = torch.as_tensor(sp.rng.random(len(chunk)), device=m.dev)
                    a = torch.log(u) < dlog + lq_cur - lq_new
                    sp.N[chunk[a]] = Np[chunk[a]]
                    acc[0] += int(a.sum()); acc[1] += len(chunk)


if __name__ == "__main__":
    import os, sys
    E = os.environ.get
    if E("DATA"):                       # a pickled simulation
        import pickle
        d = pickle.load(open(E("DATA"), "rb"))
    else:
        sim = simulate_exact if E("SIM", "exact") == "exact" else simulate
        kw = dict(D=int(E("D", "7")))
        d = sim(F=int(E("F", "3")), N0=int(E("N0", "200")), mu=float(E("MU", "0.05")), T=int(E("T", "20")),
                psi=float(E("PSI", "0.1")), seed=int(E("SEED", "0")), **kw)
    print("states", len(d["par"]), "latent", int(d["latent"].sum()), "seqs", float(d["Y"].sum()), flush=True)
    run(d, init=E("INIT", "truth"), sweeps=int(E("SWEEPS", "3000")), burn=int(E("BURN", "1000")), seed=int(E("SEED", "0")),
        ffbs=int(E("FFBS", "0")), log_every=int(E("LOG", "250")), thin=int(E("THIN", "10")), D=int(E("D", "7")),
        pin=int(E("PIN", "0")), kmax=int(E("KMAX", "1024")))
