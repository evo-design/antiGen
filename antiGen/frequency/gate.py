"""Phase-2 gate: is the small/bulk split a good approximation to Wright-Fisher? (NOTES s202)

Two types: a resident and one mutant with advantage s, introduced as one copy at the
start of week tau into N haploid copies; G generations per week; at the end of each
week n_t sequences are sampled and y_t of them are the mutant (binomial). The
emission is the same in both computations below, so the comparison isolates the
latent process.

  exact   forward algorithm over mutant counts 0..N with the exact WF transition
          (selection, then Binomial(N, p') each generation). Dense on the GPU, which
          is feasible to N ~ 1e4.
  hybrid  the plan's approximation. While small, the lineage is a Feller branching
          diffusion filtered on a grid over n (an atom at 0 for extinction). Once its
          mean passes n_star with negligible extinction mass, it becomes a Gaussian
          on z = logit(n / N) under the WF diffusion with the Ito drift, propagated
          by an EKF and updated on the counts by Laplace. A Gaussian lineage whose
          mean falls below n_star / 2 goes back to the grid.

`run_gate` compares log-likelihood surfaces in s, N and tau, and the filtered
frequencies, over simulated datasets.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

from . import dynamics as dy

_F64 = torch.float64


# ---------------------------------------------------------------- simulation ----

@dataclasses.dataclass
class TwoTypeData:
    N: int
    s: float
    tau: int
    G: int
    n: np.ndarray  # (T,) samples per week
    y: np.ndarray  # (T,) mutant samples per week
    x: np.ndarray  # (T,) true mutant frequency at week end


def simulate(N, s, tau, n_week, G=2, rng=None, min_seen=1, max_tries=200_000):
    """Exact WF forward; resample until the mutant is sampled at least `min_seen` times.

    min_seen=1 is the observation process itself (a genotype is in the data only if
    sampled); a larger value conditions on lineages that reach the bulk regime.
    """
    rng = rng or np.random.default_rng()
    T = len(n_week)
    for _ in range(max_tries):
        i = 0
        x = np.zeros(T)
        y = np.zeros(T, dtype=np.int64)
        for t in range(T):
            if t == tau:
                i = 1
            if t >= tau:
                for _ in range(G):
                    if 0 < i < N:
                        p = i * math.exp(s) / (i * math.exp(s) + N - i)
                        i = rng.binomial(N, p)
            x[t] = i / N
            y[t] = rng.binomial(n_week[t], x[t])
        if y.sum() >= min_seen:
            return TwoTypeData(N, s, tau, G, np.asarray(n_week), y, x)
    raise RuntimeError("mutant never sampled")


# --------------------------------------------------------------------- exact ----

def _log_binom(y, n, p):
    y, n = torch.as_tensor(y, dtype=_F64), torch.as_tensor(n, dtype=_F64)
    return (torch.lgamma(n + 1) - torch.lgamma(y + 1) - torch.lgamma(n - y + 1)
            + torch.xlogy(y, p) + torch.xlogy(n - y, 1 - p))


def exact_loglik(d: TwoTypeData, s, N, tau, device="cuda", return_filter=False, trace=None):
    """log p(y | s, N, tau) by the forward algorithm over counts (exact WF)."""
    N = int(N)
    i = torch.arange(N + 1, dtype=_F64, device=device)
    p = i * math.exp(s) / (i * math.exp(s) + (N - i))
    j = i
    logC = torch.lgamma(torch.tensor(N + 1.0, dtype=_F64, device=device)) - torch.lgamma(j + 1) - torch.lgamma(N - j + 1)
    P1 = torch.exp(logC[None, :] + torch.xlogy(j[None, :], p[:, None]) + torch.xlogy(N - j[None, :], 1 - p[:, None]))
    P = torch.linalg.matrix_power(P1, d.G)
    ll = 0.0
    for t in range(tau):  # mutant absent: y must be 0
        if d.y[t] > 0:
            return -math.inf
    alpha = torch.zeros(N + 1, dtype=_F64, device=device)
    alpha[1] = 1.0
    freq = i / N
    means = np.full(len(d.y), np.nan)
    for t in range(tau, len(d.y)):
        alpha = alpha @ P
        lik = torch.exp(_log_binom(d.y[t], d.n[t], freq))
        alpha = alpha * lik
        z = alpha.sum()
        ll += math.log(z.item())
        if trace is not None:
            trace.append((t, math.log(z.item()), "exact"))
        alpha = alpha / z
        means[t] = (alpha * freq).sum().item()
    return (ll, means) if return_filter else ll


# -------------------------------------------------------------------- hybrid ----

def _ekf_week(m, P, s, N, G):
    """G generations of the WF diffusion on z = logit(x), by EKF, with the Ito drift."""
    for _ in range(G):
        x = 1 / (1 + math.exp(-m))
        q = x * (1 - x)
        drift = s + (2 * x - 1) / (2 * N * q)
        J = (1 - 2 * x + 2 * x * x) / (2 * N * q)
        m = m + drift
        P = (1 + J) ** 2 * P + 1 / (N * q)
    return m, P


# Gauss-Hermite nodes and weights for E over a standard normal (7 points).
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(7)
_GH_W = _GH_W / _GH_W.sum()


def _ukf_week(m, P, s, N, G):
    """G generations by a sigma-point (Gauss-Hermite) prediction.

    The EKF evaluates the logit-scale drift variance 1/(N x(1-x)) at the mean. Under a
    wide posterior that variance is far larger on the low-x side, which is where the
    collapse paths a later zero-count week requires live. Here each generation's mean,
    variance and noise are averaged over the current Gaussian instead.
    """
    for _ in range(G):
        z = m + math.sqrt(P) * _GH_X
        x = 1 / (1 + np.exp(-z))
        q = x * (1 - x)
        zn = z + s + (2 * x - 1) / (2 * N * q)
        mn = float((_GH_W * zn).sum())
        P = float((_GH_W * (zn - mn) ** 2).sum() + (_GH_W / (N * q)).sum())
        m = mn
    return m, P


def _laplace_binomial(m, P, y, n, iters=30):
    """Gaussian prior N(m, P) on z, y ~ Bin(n, sigmoid z): (log evidence, m', P')."""
    zc = m
    for _ in range(iters):
        x = 1 / (1 + math.exp(-zc))
        g = (y - n * x) - (zc - m) / P
        h = -n * x * (1 - x) - 1 / P
        step = g / h
        zc -= step
        if abs(step) < 1e-10:
            break
    x = 1 / (1 + math.exp(-zc))
    Ppost = 1 / (n * x * (1 - x) + 1 / P)
    logjoint = (_log_binom(y, n, torch.tensor(x, dtype=_F64)).item()
                - 0.5 * (zc - m) ** 2 / P - 0.5 * math.log(2 * math.pi * P))
    return logjoint + 0.5 * math.log(2 * math.pi * Ppost), zc, Ppost


def hybrid_loglik(d: TwoTypeData, s, N, tau, n_star=100.0, return_filter=False,
                  n_int=64, trace=None, max_sd=None, predict="ekf", kernel="poisson", phi=None):
    """log p(y | s, N, tau) under the small/bulk approximation.

    Small regime: whichever type is in the minority is a Galton-Watson lineage
    (Poisson offspring, mean e^{+-s}) on a CountGrid -- the mutant after its
    introduction, the resident once the mutant is near fixation. Bulk: a Gaussian on
    logit(x_mutant). Promote when the minority's extinction mass < 1e-3 and its mean
    count > n_star; demote when either type's expected count < n_star / 2.

    The branching approximation needs the minority to be a small part of the
    population, so with kernel="poisson" the threshold is capped at N / 8. With
    kernel="binomial" the grid's transition is the exact WF marginal of one type given
    the mean fitness, valid at any share, so there is no cap, the grid runs to N, and
    `phi` can set a frequency threshold: bulk only above max(n_star, phi N) copies.
    """
    N = float(N)
    if kernel == "poisson":
        n_star = min(float(n_star), N / 8)
    else:
        n_star = max(float(n_star), (phi or 0.0) * N)
        n_star = min(n_star, N / 4)  # the bulk must exist: both types above n_star / 2
    for t in range(tau):
        if d.y[t] > 0:
            return (-math.inf, None) if return_filter else -math.inf
    top = N if kernel == "binomial" else min(N / 2, 30.0 * n_star)
    grid = dy.CountGrid(top=max(top, 2.0), n_int=min(n_int, int(N / 2)))
    bank = {}

    def kern(sv, ds=0.0005):
        """K(s) interpolated in a bank every ds: the minority's advantage over the
        population mean, which changes as it grows."""
        i = math.floor(sv / ds)
        a = sv / ds - i
        for j in (i, i + 1):
            if j not in bank:
                bank[j] = grid.kernel(j * ds, d.G, N=int(N) if kernel == "binomial" else None)
        return (1 - a) * bank[i] + a * bank[i + 1]
    ll = 0.0
    means = np.full(len(d.y), np.nan)
    mode, minor = "grid", +1  # +1: the grid counts the mutant; -1: the resident
    w = torch.zeros(len(grid.n), dtype=_F64)
    w[1] = 1.0  # the introduction: one copy at the start of week tau
    m = P = None

    def x_mut(nodes, minor):
        f = (nodes / N).clamp(0, 1)
        return f if minor == +1 else 1 - f

    for t in range(tau, len(d.y)):
        n_t, y_t = int(d.n[t]), int(d.y[t])
        if mode == "grid":
            # Advantage over the mean fitness wbar = x e^s + 1 - x (x the mutant's share):
            # log(e^s / wbar) for the mutant, log(1 / wbar) for the resident.
            xm = (w * x_mut(grid.n, minor)).sum().item()
            lw = math.log(xm * math.exp(s) + 1 - xm)
            w = w @ kern(s - lw if minor == +1 else -lw)
            x = x_mut(grid.n, minor)
            lik = torch.exp(_log_binom(y_t, n_t, x))
            z = (w * lik).sum().item()
            if z <= 0:
                return (-math.inf, means) if return_filter else -math.inf
            ll += math.log(z)
            if trace is not None:
                trace.append((t, math.log(z), "grid"))
            w = w * lik / z
            means[t] = (w * x).sum().item()
            mean_n = (w * grid.n).sum().item()
            # Promote only when the lineage is well clear of the small regime: less than
            # 1e-3 of its mass below n_star. (Extinction mass is part of that.)
            narrow = True
            if max_sd is not None:
                xs = x_mut(grid.n, minor).clamp(1e-12, 1 - 1e-12)
                zs_ = torch.logit(xs)
                mz = (w * zs_).sum() / w.sum()
                narrow = math.sqrt(((w * (zs_ - mz) ** 2).sum() / w.sum()).item()) < 0.8 * max_sd
            if w[grid.n < n_star].sum().item() < 1e-3 and mean_n > n_star and narrow:  # promote
                live = w.clone()
                live[0] = 0
                live = live / live.sum()
                zs = torch.logit(x.clamp(1e-12, 1 - 1e-12))
                m = (live * zs).sum().item()
                P = (live * (zs - m) ** 2).sum().item()
                mode = "bulk"
        else:
            m, P = (_ukf_week if predict == "ukf" else _ekf_week)(m, P, s, N, d.G)
            # Decide on the *predictive*, before this week's emission: if its 3-sigma band
            # reaches n_star / 2 copies of either type, the emission goes to the grid. A
            # Gaussian on the logit cannot hold mass near extinction, and a sparse stretch
            # followed by a week of zeros is exactly when the update needs it.
            sd = 3 * math.sqrt(P)
            lo, hi = 1 / (1 + math.exp(-(m - sd))), 1 / (1 + math.exp(-(m + sd)))
            wide = max_sd is not None and math.sqrt(P) > max_sd
            if N * lo < n_star / 2 or N * (1 - hi) < n_star / 2 or wide:  # demote, emit on the grid
                minor = +1 if m < 0 else -1
                x = x_mut(grid.n, minor).clamp(1e-12, 1 - 1e-12)
                dens = torch.exp(-0.5 * (torch.logit(x) - m) ** 2 / P) / (N * x * (1 - x))
                w = dens * grid.width
                w[0] = 0
                w = w / w.sum()
                mode = "grid"
                lik = torch.exp(_log_binom(y_t, n_t, x))
                z = (w * lik).sum().item()
                if z <= 0:
                    return (-math.inf, means) if return_filter else -math.inf
                ll += math.log(z)
                if trace is not None:
                    trace.append((t, math.log(z), "grid"))
                w = w * lik / z
                means[t] = (w * x).sum().item()
                continue
            ev, m, P = _laplace_binomial(m, P, y_t, n_t)
            ll += ev
            if trace is not None:
                trace.append((t, ev, "bulk"))
            means[t] = 1 / (1 + math.exp(-m))
    return (ll, means) if return_filter else ll


# ---------------------------------------------------------------------- gate ----

def default_sampling(T=104, base=100, sparse=(40, 60), sparse_n=5, seed=0):
    """Weekly sample counts: a seasonal profile around `base`, with a sparse stretch."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    n = base * (1 + 0.8 * np.cos(2 * np.pi * t / 52)) + 1
    n = rng.poisson(n)
    a, b = min(sparse[0], T), min(sparse[1], T)
    n[a:b] = rng.poisson(sparse_n, b - a)
    return n.astype(np.int64)


def _axes(d, s_grid, N_grid, tau_grid):
    return (("s", s_grid, lambda v: (v, d.N, d.tau)),
            ("N", N_grid, lambda v: (d.s, v, d.tau)),
            ("tau", tau_grid, lambda v: (d.s, d.N, v)))


def exact_surfaces(d, s_grid, N_grid, tau_grid, device="cuda"):
    return {name: (np.asarray(g), np.array([exact_loglik(d, *f(v), device=device) for v in g]))
            for name, g, f in _axes(d, s_grid, N_grid, tau_grid)}


def surfaces(d: TwoTypeData, s_grid, N_grid, tau_grid, n_star=100.0, device="cuda", exact=None,
             max_sd=None):
    """Log-likelihood profiles along each axis through the truth, exact and hybrid."""
    exact = exact or exact_surfaces(d, s_grid, N_grid, tau_grid, device)
    out = {}
    for name, g, f in _axes(d, s_grid, N_grid, tau_grid):
        hy = np.array([hybrid_loglik(d, *f(v), n_star=n_star, max_sd=max_sd) for v in g])
        out[name] = (np.asarray(g), exact[name][1], hy)
    return out


def _shape_error(grid, ex, hy, within=None):
    """max |(hy - hy[ref]) - (ex - ex[ref])| over finite points, ref = the exact argmax.

    A constant offset between the two surfaces is harmless to inference; this is
    the part that is not.
    """
    ok = np.isfinite(ex) & np.isfinite(hy)
    if within is not None and ok.any():
        ok &= ex >= np.max(ex[ok]) - within
    if ok.sum() < 2:
        return np.nan
    r = np.flatnonzero(ok)[np.argmax(ex[ok])]
    return float(np.max(np.abs((hy[ok] - hy[r]) - (ex[ok] - ex[r]))))


def main(argv=None):
    import argparse
    import itertools
    import time

    ap = argparse.ArgumentParser(description="Phase-2 gate: hybrid vs exact WF (NOTES s202)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--N", default="300,1000,3000,10000")
    ap.add_argument("--s", default="0,0.02,0.05")
    ap.add_argument("--min-seen", default="1,20")
    ap.add_argument("--n-star", default="100")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--tau", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-sd", type=float, default=None,
                    help="also demote a bulk lineage whose logit sd exceeds this")
    ap.add_argument("--threads", type=int, default=1,
                    help="torch threads; 1 is much faster for these small ops (NOTES s202)")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    n_week = default_sampling()
    rng = np.random.default_rng(a.seed)
    rows = []
    with open(a.out, "w") as f:
        f.write("N\ts\tmin_seen\tn_star\trep\tseen\tfinal_x\tdll_truth\t"
                "shape_s\tshape_N\tshape_tau\tnear_s\tnear_N\tnear_tau\targmax_s_exact\targmax_s_hybrid\t"
                "argmax_N_exact\targmax_N_hybrid\targmax_tau_exact\targmax_tau_hybrid\t"
                "max_dmean\tseconds\n")
        for N, s, ms in itertools.product([int(v) for v in a.N.split(",")],
                                          [float(v) for v in a.s.split(",")],
                                          [int(v) for v in a.min_seen.split(",")]):
            for rep in range(a.reps):
                d = simulate(N, s, a.tau, n_week, rng=rng, min_seen=ms)
                first = int(np.flatnonzero(d.y)[0])
                s_grid = np.round(s + np.linspace(-0.03, 0.03, 13), 6)
                N_grid = np.unique(np.round(N * 2.0 ** np.linspace(-2, 2, 9)).astype(int))
                tau_grid = np.arange(max(0, a.tau - 8), min(first, a.tau + 8) + 1)
                t0 = time.time()
                ex = exact_surfaces(d, s_grid, N_grid, tau_grid)
                le, me = exact_loglik(d, s, N, a.tau, return_filter=True)
                t_exact = time.time() - t0
                for n_star in [float(v) for v in a.n_star.split(",")]:
                    t0 = time.time()
                    sf = surfaces(d, s_grid, N_grid, tau_grid, n_star=n_star, exact=ex,
                                  max_sd=a.max_sd)
                    lh, mh = hybrid_loglik(d, s, N, a.tau, n_star=n_star, return_filter=True,
                                           max_sd=a.max_sd)
                    am = {k: (v[0][np.nanargmax(np.where(np.isfinite(v[1]), v[1], -np.inf))],
                              v[0][np.nanargmax(np.where(np.isfinite(v[2]), v[2], -np.inf))])
                          for k, v in sf.items()}
                    row = [N, s, ms, n_star, rep, int(d.y.sum()), d.x[-1], lh - le,
                           _shape_error(*sf["s"]), _shape_error(*sf["N"]), _shape_error(*sf["tau"]),
                           _shape_error(*sf["s"], within=8), _shape_error(*sf["N"], within=8),
                           _shape_error(*sf["tau"], within=8),
                           *am["s"], *am["N"], *am["tau"], float(np.nanmax(np.abs(me - mh))),
                           time.time() - t0 + t_exact]
                    f.write("\t".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row) + "\n")
                    f.flush()
                    print(*[f"{v:.4g}" if isinstance(v, float) else v for v in row], flush=True)


if __name__ == "__main__":
    main()
