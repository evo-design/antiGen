"""The hybrid filter for many genotypes, and an SMC reference for it (NOTES s202).

Model, per week t (G generations of Wright-Fisher at N_e(t), then sampling):
  * genotype g, with fitness f_g, appears at the start of week tau_g as one copy
    taken from its parent pi(g); the event's intensity is proportional to the
    parent's share, so it weights the trajectory by x_pi(tau_g) (`emergence_factor`);
  * selection and drift: WF with fitness f;
  * sampling: y_g(t) ~ Poisson(n_t x_g(t)) independently (the per-genotype emission
    the model uses; NB later).

Hybrid representation of the latent state:
  bulk   a Gaussian over z_g = log(x_g / x_r) for the bulk genotypes against a
         reference r, under the K-type WF diffusion
             dz_g = [(f_g - f_r) + (1/x_r - 1/x_g) / (2 N)] dt + noise,
             Cov(dz) = (diag(1/x_g) + 1/x_r 11^T) / N   per generation,
         by EKF; updated on the counts by Laplace (Newton on z).
  small  each other live genotype is a Galton-Watson lineage on a CountGrid with
         relative fitness f_g - fbar, independent of the others given the bulk.
The small lineages' total expected share M is deducted from the bulk:
x_g = (1 - M) softmax(z)_g. A small lineage is promoted when its extinction mass
< 1e-3 and its mean count > n_star; a bulk genotype is demoted when its mean count
< n_star / 2 (capped at N / 8, as in gate.py). The reference is the largest bulk
genotype and is switched by a linear change of coordinates.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

from . import dynamics as dy

_F64 = torch.float64


@dataclasses.dataclass
class Spec:
    parent: np.ndarray   # (K,) -1 for genotype 0, present from the start
    f: np.ndarray        # (K,) fitness per generation
    tau: np.ndarray      # (K,) week of emergence; tau[0] is ignored
    N: np.ndarray        # (T,) N_e per week
    G: int               # generations per week
    n: np.ndarray        # (T,) sequences per week
    y: np.ndarray        # (K, T) sequences per genotype per week
    emergence_factor: bool = True


def _log_pois(y, lam):
    lam = torch.as_tensor(lam, dtype=_F64)
    y = torch.as_tensor(y, dtype=_F64)
    return torch.xlogy(y, lam) - lam - torch.lgamma(y + 1)


# ------------------------------------------------------------------- hybrid ----

class _Bulk:
    """Gaussian over log-ratios of the bulk genotypes to the reference."""

    def __init__(self, ids, m, P):
        self.ids = list(ids)   # ids[0] is the reference
        self.m = m             # (B-1,)
        self.P = P             # (B-1, B-1)

    def shares(self, m=None):
        m = self.m if m is None else m
        z = torch.cat([torch.zeros(1, dtype=_F64), m])
        return torch.softmax(z, 0)

    def rereference(self, k):
        """Make bulk position k the reference (A m, A P A^T)."""
        if k == 0:
            return
        B = len(self.ids)
        A = torch.eye(B - 1, dtype=_F64)
        A[:, k - 1] -= 1.0                       # z'_g = z_g - z_k for g != k
        row = torch.zeros(B - 1, dtype=_F64)
        row[k - 1] = -1.0                        # the old reference: z'_r = -z_k
        A[k - 1] = row
        self.m = A @ self.m
        self.P = A @ self.P @ A.T
        ids = self.ids
        self.ids = [ids[k]] + [ids[0] if i == k else ids[i] for i in range(1, B)]

    def drop(self, k):
        """Marginalise bulk position k >= 1 out; returns its marginal (mean, var)."""
        keep = [i for i in range(len(self.ids) - 1) if i != k - 1]
        mk, Pk = self.m[k - 1].item(), self.P[k - 1, k - 1].item()
        self.m = self.m[keep]
        self.P = self.P[keep][:, keep]
        self.ids = [g for i, g in enumerate(self.ids) if i != k]
        return mk, Pk

    def add(self, g, mean, var):
        self.ids.append(g)
        self.m = torch.cat([self.m, torch.tensor([mean], dtype=_F64)])
        B1 = len(self.m)
        P = torch.zeros(B1, B1, dtype=_F64)
        P[:-1, :-1] = self.P
        P[-1, -1] = var
        self.P = P


def _laplace_multinomial(bulk, yb, iters=30):
    """Update the bulk Gaussian on a likelihood sum_h y_h log pi_h(z) (a multinomial
    kernel: the bulk part of a Poisson emission, or the emergence weight on a parent).
    Returns the log evidence of that kernel (sum y log pi, integrated by Laplace)."""
    m0, P0 = bulk.m, bulk.P
    Pinv = torch.linalg.inv(P0)
    Y = yb.sum()
    zc = m0.clone()
    for _ in range(iters):
        pi = bulk.shares(zc)
        p1 = pi[1:]
        grad = (yb[1:] - p1 * Y) - Pinv @ (zc - m0)
        H = -Y * (torch.diag(p1) - torch.outer(p1, p1)) - Pinv
        step = torch.linalg.solve(H, grad)
        zc = zc - step
        if step.abs().max() < 1e-10:
            break
    pi = bulk.shares(zc)
    p1 = pi[1:]
    H = -Y * (torch.diag(p1) - torch.outer(p1, p1)) - Pinv
    Ppost = torch.linalg.inv(-H)
    d = zc - m0
    ev = ((yb * torch.log(pi)).sum() - 0.5 * d @ Pinv @ d
          - 0.5 * torch.logdet(P0) + 0.5 * torch.logdet(Ppost))
    bulk.m, bulk.P = zc, 0.5 * (Ppost + Ppost.T)
    return ev.item()


def hybrid_loglik(spec: Spec, n_star=100.0, n_int=64, return_filter=False, s_bank_step=0.002,
                  kernel="binomial", strict_promote=False, max_sd=None, phi=None):
    K, T = spec.y.shape
    if not np.all(spec.N == spec.N[0]):
        raise NotImplementedError("a varying N_e needs re-gridding the small lineages")
    N = float(spec.N[0])
    f = torch.as_tensor(spec.f, dtype=_F64)
    emerge_at = {}
    for g in range(1, K):
        emerge_at.setdefault(int(spec.tau[g]), []).append(g)
        if spec.y[g, : spec.tau[g]].sum() > 0:  # seen before it exists
            return (-math.inf, None) if return_filter else -math.inf
    last_child = np.full(K, -1)
    for g in range(1, K):
        last_child[spec.parent[g]] = max(last_child[spec.parent[g]], spec.tau[g])

    # With the binomial marginal the grid is valid at any share, so the cap on n_star
    # (which the branching limit needs) is only for the Poisson kernel.
    # phi: a frequency threshold -- bulk only above max(n_star, phi N) copies, so a
    # lineage stays on its grid (which can hold a skewed posterior) until it is large.
    ns = (min(float(n_star), N / 8) if kernel == "poisson"
          else min(max(float(n_star), (phi or 0.0) * N), N / 4))
    grid = dy.CountGrid(top=max(min(N if kernel == "binomial" else N / 2, 30.0 * ns), 2.0),
                        n_int=min(n_int, int(N / 2)))
    nodes = grid.n
    kernels = {}
    ds = s_bank_step

    def kern(sv):
        """K(s) by linear interpolation between a bank of kernels every `ds` in s."""
        i = math.floor(sv / ds)
        a = sv / ds - i
        for j in (i, i + 1):
            if j not in kernels:
                kernels[j] = grid.kernel(j * ds, spec.G, N=N if kernel == "binomial" else None)
        return (1 - a) * kernels[i] + a * kernels[i + 1]

    bulk = _Bulk([0], torch.zeros(0, dtype=_F64), torch.zeros(0, 0, dtype=_F64))
    small = {}
    ll = 0.0
    means = np.full((K, T), np.nan)
    fail = (-math.inf, means) if return_filter else -math.inf

    def small_mass():
        return sum((w * nodes).sum().item() for w in small.values()) / N

    for t in range(T):
        # ---- emergence at the start of week t, weighted by the parent's share ----------
        for g in emerge_at.get(t, []):
            p = int(spec.parent[g])
            if spec.emergence_factor:
                if p in small:
                    w = small[p] * nodes / N
                    z = w.sum().item()
                    if z <= 0:
                        return fail
                    ll += math.log(z)
                    small[p] = w / z
                elif p in bulk.ids:
                    ll += math.log(1 - small_mass())
                    if len(bulk.ids) > 1:
                        yb = torch.zeros(len(bulk.ids), dtype=_F64)
                        yb[bulk.ids.index(p)] = 1.0
                        ll += _laplace_multinomial(bulk, yb)
                else:
                    return fail
            w0 = torch.zeros(len(nodes), dtype=_F64)
            w0[1] = 1.0
            small[g] = w0

        # ---- G generations ---------------------------------------------------------------
        M = small_mass()
        ids = torch.tensor(bulk.ids)
        xb = (1 - M) * bulk.shares()
        fbar = (xb * f[ids]).sum().item() + sum(
            (w * nodes).sum().item() / N * f[h].item() for h, w in small.items())
        for h in small:
            small[h] = small[h] @ kern(f[h].item() - fbar)
        if len(bulk.ids) > 1:
            for _ in range(spec.G):
                pi = bulk.shares()
                x = (1 - M) * pi
                xr, xg, p1 = x[0], x[1:], pi[1:]
                drift = (f[ids[1:]] - f[ids[0]]) + (1 / xr - 1 / xg) / (2 * N)
                I = torch.eye(len(xg), dtype=_F64)
                J = (p1[None, :] / xr + (I - p1[None, :]) / xg[:, None]) / (2 * N)
                F = I + J
                Q = (torch.diag(1 / xg) + 1 / xr) / N
                bulk.m = bulk.m + drift
                bulk.P = F @ bulk.P @ F.T + Q

        # ---- emission: Poisson per genotype ----------------------------------------------
        n_t = float(spec.n[t])
        for h in small:
            lik = torch.exp(_log_pois(spec.y[h, t], n_t * nodes / N))
            z = (small[h] * lik).sum().item()
            if z <= 0:
                return fail
            ll += math.log(z)
            small[h] = small[h] * lik / z
        M = small_mass()
        yb = torch.as_tensor(spec.y[bulk.ids, t], dtype=_F64)
        lam_tot = n_t * (1 - M)
        Yb = yb.sum().item()
        ll += Yb * math.log(lam_tot) - lam_tot - torch.lgamma(yb + 1).sum().item()
        if len(bulk.ids) > 1:
            ll += _laplace_multinomial(bulk, yb)

        # ---- regime changes ----------------------------------------------------------------
        for h in list(small):
            w = small[h]
            if w[0].item() > 1 - 1e-9 and last_child[h] <= t:
                del small[h]  # extinct, and nothing left to emerge from it
                continue
            below = w[nodes < ns].sum().item() if strict_promote else w[0].item()
            if below < 1e-3 and (w * nodes).sum().item() > ns:
                live = w.clone()
                live[0] = 0
                live = live / live.sum()
                xr = ((1 - small_mass()) * bulk.shares()[0]).item()
                zs = torch.log(nodes.clamp(min=1e-12) / N) - math.log(xr)
                mu = (live * zs).sum().item()
                var = (live * (zs - mu) ** 2).sum().item()
                del small[h]
                bulk.add(h, mu, var)
        if len(bulk.ids) > 1:
            bulk.rereference(int(torch.argmax(bulk.shares())))
            x = (1 - small_mass()) * bulk.shares()
            for k in range(len(bulk.ids) - 1, 0, -1):
                # Demote when the 3-sigma lower edge of log x_g reaches n_star / 2 copies.
                sd = math.sqrt(bulk.P[k - 1, k - 1].item())
                lo = x[k].item() * math.exp(-3 * sd)
                if N * lo < ns / 2 or (max_sd is not None and sd > max_sd):
                    g = bulk.ids[k]
                    mk, Pk = bulk.drop(k)
                    xr = x[0].item()
                    xn = (nodes / N).clamp(min=1e-12)
                    dens = (torch.exp(-0.5 * (torch.log(xn / xr) - mk) ** 2 / Pk)
                            / nodes.clamp(min=1e-12))
                    w = dens * grid.width
                    w[0] = 0
                    small[g] = w / w.sum()

        # ---- filtered shares ---------------------------------------------------------------
        x = (1 - small_mass()) * bulk.shares()
        for k, g in enumerate(bulk.ids):
            means[g, t] = x[k].item()
        for h, w in small.items():
            means[h, t] = (w * nodes).sum().item() / N
    return (ll, means) if return_filter else ll


# ---------------------------------------------------------------------- SMC ----

def smc_loglik(spec: Spec, particles=100_000, device="cuda", seed=0, return_filter=False):
    """Bootstrap particle filter with exact WF multinomial transitions (integer counts)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    K, T = spec.y.shape
    P = particles
    f = torch.as_tensor(spec.f, dtype=_F64, device=device)
    counts = torch.zeros(P, K, dtype=_F64, device=device)
    counts[:, 0] = float(spec.N[0])
    ll = 0.0
    logw = torch.zeros(P, dtype=_F64, device=device)
    means = np.full((K, T), np.nan)
    for t in range(T):
        N = float(spec.N[t])
        # Rescale to this week's N (N_e changes between weeks).
        tot = counts.sum(1, keepdim=True)
        if not torch.allclose(tot, torch.full_like(tot, N)):
            counts = _multinomial(counts / tot, N, gen)
        for g in np.flatnonzero(spec.tau == t):
            if g == 0:
                continue
            p = int(spec.parent[g])
            if spec.emergence_factor:
                logw = logw + torch.log(counts[:, p] / N)
            has = counts[:, p] >= 1
            counts[:, p] = torch.where(has, counts[:, p] - 1, counts[:, p])
            counts[:, g] = torch.where(has, torch.ones_like(counts[:, g]), counts[:, g])
        for _ in range(spec.G):
            w = counts * torch.exp(f)[None, :]
            counts = _multinomial(w / w.sum(1, keepdim=True), N, gen)
        lam = float(spec.n[t]) * counts / N
        y = torch.as_tensor(spec.y[:, t], dtype=_F64, device=device)
        logw = logw + _log_pois(y[None, :], lam).sum(1)
        mx = logw.max()
        if not torch.isfinite(mx):
            return (-math.inf, means) if return_filter else -math.inf
        wn = torch.exp(logw - mx)
        ll += (mx + torch.log(wn.mean())).item()
        wn = wn / wn.sum()
        means[:, t] = ((wn[:, None] * counts).sum(0) / N).cpu().numpy()
        idx = torch.multinomial(wn, P, replacement=True, generator=gen)
        counts = counts[idx]
        logw = torch.zeros(P, dtype=_F64, device=device)
    return (ll, means) if return_filter else ll


def _multinomial(p, N, gen):
    """Multinomial(N, p) row-wise, by sequential conditional binomials."""
    P, K = p.shape
    out = torch.zeros_like(p)
    remaining = torch.full((P,), float(N), dtype=_F64, device=p.device)
    rest = torch.ones(P, dtype=_F64, device=p.device)
    for k in range(K - 1):
        q = (p[:, k] / rest.clamp(min=1e-300)).clamp(0, 1)
        draw = torch.binomial(remaining, q, generator=gen)
        out[:, k] = draw
        remaining = remaining - draw
        rest = rest - p[:, k]
    out[:, K - 1] = remaining
    return out


# ---------------------------------------------------------------- simulation ----

def simulate(parent, f, tau, N, G, n, rng, min_seen=1, window=20, max_tries=2000):
    """Exact WF forward of the Spec's model; returns (y, x) with x the true shares.

    Conditioned so every genotype is seen: when genotype g emerges at tau_g, if it has
    fewer than `min_seen` samples by tau_g + window (or by the end), the run is restored
    to the start of week tau_g and that stretch re-simulated.
    """
    K, T = len(parent), len(n)
    y = np.zeros((K, T), dtype=np.int64)
    x = np.zeros((K, T))
    c = np.zeros(K)
    c[0] = N[0]
    checkpoints = {}   # g -> (week, counts) at its emergence
    t, tries = 0, 0
    while t < T:
        dead_parent = None
        for g in np.flatnonzero(tau == t):
            if g == 0:
                continue
            if c[parent[g]] < 1:  # the parent died before its child could emerge
                dead_parent = int(parent[g])
                break
            if g not in checkpoints:
                checkpoints[g] = (t, c.copy())
            c[parent[g]] -= 1
            c[g] = 1
        if dead_parent is not None:
            if dead_parent not in checkpoints:
                raise RuntimeError(f"genotype {dead_parent} extinct before its child emerged")
            tries += 1
            if tries > max_tries:
                raise RuntimeError("could not condition every genotype on being seen")
            t0, c0 = checkpoints[dead_parent]
            for g in [g for g, (tg, _) in checkpoints.items() if tg >= t0]:
                del checkpoints[g]
            c = c0.copy()
            y[:, t0:] = 0
            x[:, t0:] = 0
            t = t0
            continue
        if c.sum() != N[t]:
            c = rng.multinomial(int(N[t]), c / c.sum()).astype(float)
        for _ in range(G):
            w = c * np.exp(f)
            c = rng.multinomial(int(N[t]), w / w.sum()).astype(float)
        x[:, t] = c / N[t]
        y[:, t] = rng.poisson(n[t] * x[:, t])
        redo = None
        for g, (t0, _) in checkpoints.items():
            due = min(t0 + window, T - 1)
            if t == due and y[g, t0:t + 1].sum() < min_seen:
                redo = g if redo is None or t0 < checkpoints[redo][0] else redo
        if redo is not None:
            tries += 1
            if tries > max_tries:
                raise RuntimeError("could not condition every genotype on being seen")
            t0, c0 = checkpoints[redo]
            for g in [g for g, (tg, _) in checkpoints.items() if tg >= t0]:
                del checkpoints[g]
            c = c0.copy()
            y[:, t0:] = 0
            x[:, t0:] = 0
            t = t0
            continue
        t += 1
    return y, x
