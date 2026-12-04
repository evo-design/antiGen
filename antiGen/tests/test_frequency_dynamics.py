"""antiGen.frequency.dynamics against brute force (NOTES s202).

  * the Feller transition is a proper distribution (atom at 0 + density) and agrees
    with an Euler-Maruyama simulation of the SDE on extinction, mean and quantiles;
  * p_sampled (the backward Riccati) agrees with simulating the sampled lineage;
  * Kimura's limits; the exact WF transition matrix is stochastic.
"""
import math

import numpy as np
import pytest
import torch

from antiGen.frequency import dynamics as dy


def _simulate_feller(x0, s, t, n=200_000, steps=3000, seed=0, rho=None):
    """Euler-Maruyama with absorption at 0. If rho is given, also Poisson sampling."""
    rng = np.random.default_rng(seed)
    h = t / steps
    x = np.full(n, float(x0))
    sampled = np.zeros(n, dtype=bool)
    for _ in range(steps):
        alive = x > 0
        dW = rng.standard_normal(n) * math.sqrt(h)
        x = np.where(alive, x + s * x * h + np.sqrt(np.maximum(x, 0)) * dW, 0.0)
        x = np.maximum(x, 0.0)
        if rho is not None:
            sampled |= rng.random(n) < 1 - np.exp(-rho * x * h)
    return x, sampled


@pytest.mark.parametrize("x0,s,t", [(5.0, 0.0, 10.0), (20.0, 0.03, 30.0), (10.0, -0.05, 20.0)])
def test_feller_is_a_distribution(x0, s, t):
    p0 = math.exp(dy.feller_log_p0(x0, s, t).item())
    ys = torch.linspace(1e-6, 60 * (x0 + t), 400_001, dtype=torch.float64)
    dens = torch.exp(dy.feller_logpdf(ys, x0, s, t))
    mass = torch.trapezoid(dens, ys).item()
    mean = torch.trapezoid(dens * ys, ys).item()
    assert p0 + mass == pytest.approx(1.0, abs=2e-4)
    assert mean == pytest.approx(dy.feller_mean(x0, s, t).item(), rel=2e-3)


def test_feller_matches_sde():
    x0, s, t = 8.0, 0.02, 25.0
    x, _ = _simulate_feller(x0, s, t)
    p0 = math.exp(dy.feller_log_p0(x0, s, t).item())
    assert (x == 0).mean() == pytest.approx(p0, abs=0.01)
    surv = np.sort(x[x > 0])
    ys = torch.linspace(1e-6, surv.max() * 1.5, 200_001, dtype=torch.float64)
    cdf = torch.cumulative_trapezoid(torch.exp(dy.feller_logpdf(ys, x0, s, t)), ys)
    cdf = cdf / cdf[-1]
    for q in (0.1, 0.5, 0.9):
        y_model = ys[1:][torch.searchsorted(cdf, torch.tensor(q, dtype=torch.float64))].item()
        assert np.quantile(surv, q) == pytest.approx(y_model, rel=0.05)


def test_p_sampled_matches_simulation():
    s, rho, t = 0.01, 0.02, 40.0
    T = 8
    dt = t / T
    p = dy.p_sampled(s, torch.full((T,), rho, dtype=torch.float64), dt)[0].item()
    _, sampled = _simulate_feller(1.0, s, t, n=200_000, steps=4000, rho=rho, seed=1)
    assert sampled.mean() == pytest.approx(p, abs=0.006)


def test_p_sampled_no_sampling_is_zero_and_long_horizon_approaches_survival():
    p = dy.p_sampled(0.05, torch.zeros(5, dtype=torch.float64), 2.0)
    assert torch.all(p.abs() < 1e-12)
    # Heavy sampling over a long horizon: p -> P(survives long enough) ~ 2s for small s.
    p = dy.p_sampled(0.02, torch.full((400,), 50.0, dtype=torch.float64), 5.0)[0].item()
    assert p > 0.04 - 1e-3  # at least the ultimate survival 2s/sigma2 = 0.04


def test_kimura_limits():
    assert dy.kimura_pfix(0.0, 1000).item() == pytest.approx(1e-3)
    assert dy.kimura_pfix(0.05, 1e6).item() == pytest.approx(1 - math.exp(-0.1), rel=1e-6)


def test_wf_transition_stochastic():
    L = dy.wf_log_transition(50, 0.02, gens=3)
    assert torch.allclose(torch.exp(L).sum(1), torch.ones(51, dtype=torch.float64), atol=1e-10)


def _simulate_gw(s, q, steps, gens, n=200_000, seed=2):
    """Poisson-offspring GW from one copy: `gens` generations, then each copy sampled w.p. q."""
    rng = np.random.default_rng(seed)
    k = np.ones(n, dtype=np.int64)
    sampled = np.zeros(n, dtype=bool)
    for _ in range(steps):
        for _ in range(gens):
            k = rng.poisson(k * math.exp(s))
        sampled |= rng.binomial(k, q) > 0
    return sampled


@pytest.mark.parametrize("s,q", [(0.0, 0.01), (0.03, 0.002), (-0.02, 0.05)])
def test_gw_p_sampled_matches_simulation(s, q):
    T, gens = 20, 2
    p = dy.gw_p_sampled(s, torch.full((T,), q, dtype=torch.float64), gens)[0].item()
    sim = _simulate_gw(s, q, T, gens).mean()
    assert sim == pytest.approx(p, abs=0.004)


def test_count_grid_kernel_is_poisson_branching():
    g = dy.CountGrid(top=2000, n_int=64)
    K = g.kernel(0.02, gens=1)
    assert torch.allclose(K.sum(1), torch.ones(len(g.n), dtype=torch.float64), atol=1e-12)
    # From 3 copies, integer destinations are Poisson(3 e^0.02) exactly.
    lam = 3 * math.exp(0.02)
    for k in range(10):
        assert K[3, k].item() == pytest.approx(math.exp(-lam) * lam ** k / math.factorial(k), rel=1e-9)
    # One copy, one generation: extinction e^{-e^s}, where Feller would give e^{-2 e^s}-ish.
    assert K[1, 0].item() == pytest.approx(math.exp(-math.exp(0.02)), rel=1e-9)
    # Mean is preserved through the log bins to within the binning.
    i = 100
    mean = (K[i] * g.n).sum().item()
    assert mean == pytest.approx(g.n[i].item() * math.exp(0.02), rel=0.01)
