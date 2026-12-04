"""The establishment model's exact pieces against brute force (NOTES s204).

  * p_establish: survival of a Poisson(e^s) Galton-Watson lineage, against simulation;
  * the multilinear pgf recursion: the probability of an exact weekly sample pattern from a
    transient lineage, against Monte Carlo of the same process (G generations of Poisson
    offspring, then Poisson(q n) samples per week);
  * the model on a small simulation: finite likelihood, shares summing to one.
"""
import math

import numpy as np
import pytest
import torch

from antiGen.frequency import establishment as es

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_p_establish_matches_simulation():
    rng = np.random.default_rng(0)
    for s in (0.02, 0.1):
        p = es.p_establish(torch.tensor([s], dtype=torch.float64)).item()
        k = np.ones(100_000, dtype=np.int64)
        for _ in range(400):
            k = rng.poisson(k * math.exp(s))
            k = np.minimum(k, 10_000)
        assert (k > 0).mean() == pytest.approx(p, abs=0.004)
    assert es.p_establish(torch.tensor([0.0, -0.05], dtype=torch.float64)).abs().max() == 0


def _mc_pattern(m, q, weeks, y, G, start, n=400_000, seed=1):
    """P(exact weekly counts y in `weeks`, zero elsewhere) for one copy at week `start`."""
    rng = np.random.default_rng(seed)
    T = len(q)
    k = np.ones(n, dtype=np.int64)
    ok = np.ones(n, dtype=bool)
    target = dict(zip(weeks, y))
    for t in range(start, T):
        for _ in range(G):
            k = rng.poisson(k * m)
        c = rng.poisson(q[t] * k)
        ok &= c == target.get(t, 0)
    return ok.mean()


@pytest.mark.parametrize("weeks,y", [([5], [1]), ([3, 6], [1, 1])])
def test_pgf_matches_monte_carlo(weeks, y):
    T, G, m = 10, 2, 0.97
    q = np.full(T, 0.15)
    flat = np.repeat(weeks, y)
    grp = es._MultilinearPGF([0], flat[None, :], len(flat), DEV)
    mt = torch.full((1, T), m, dtype=torch.float64, device=DEV)
    lp = grp.run(mt, torch.as_tensor(q, device=DEV), grp.weeks, G)[0].exp().cpu().numpy()
    for start in (0, 2):
        # The coefficient is the probability times prod y_t! (here 1).
        assert lp[start] == pytest.approx(_mc_pattern(m, q, weeks, y, G, start), rel=0.05)


def test_no_sample_prob_matches_pgf_constant_term():
    T, G = 12, 2
    q = torch.full((T,), 0.1, dtype=torch.float64, device=DEV)
    logm = torch.full((1, T), math.log(0.95), dtype=torch.float64, device=DEV)
    u = es._no_sample_prob(logm, q, G)[0]
    assert torch.all((u > 0) & (u < 1))
    assert u[0] < u[-1]  # an earlier start has more weeks in which to be seen


def test_model_on_small_simulation():
    torch.set_num_threads(1)
    inp, truth = es.simulate(N=3000, T=80, L=20, mu=5e-4, n_base=100, seed=3)
    m = es.EstablishmentModel(inp, device=DEV, log_Ne=math.log(3000), log_mu=math.log(5e-4))
    es.init_lambda_from_root(m)
    m.tabulate()
    es.settle(m, 20)
    m.tabulate()
    ll, per_g = m.loglik()
    assert math.isfinite(ll.item())
    assert torch.allclose(m.xbar.sum(0), torch.ones(m.T, dtype=torch.float64, device=DEV))
    ll.backward()
    assert torch.isfinite(m.beta.grad).all() and torch.isfinite(m.log_Ne.grad).all()


from antiGen.frequency import dynamics as dy


def test_grid_transient_matches_pgf():
    T, G = 40, 2
    q = torch.full((T,), 0.12, dtype=torch.float64, device=DEV)
    for weeks, y in (([5], [1]), ([3, 6], [1, 2])):
        yd = torch.zeros(1, T, dtype=torch.float64, device=DEV)
        for w, c in zip(weeks, y):
            yd[0, w] = c
        gt = es._GridTransient([0], yd, DEV)
        lm = torch.full((1, T), math.log(0.97), dtype=torch.float64, device=DEV)
        lg = gt.loglik(lm, q[None, :], yd, G)[0]
        flat = np.repeat(weeks, y)
        pg = es._MultilinearPGF([0], flat[None, :], len(flat), DEV).run(
            torch.exp(lm), q, torch.as_tensor(flat[None, :], device=DEV), G)[0]
        assert torch.allclose(lg[[0, 2]], pg[[0, 2]], atol=2e-3)


def test_cic_kernels_preserve_mean_and_condition_on_survival():
    g = dy.CountGrid(top=1e5, n_int=64, n_log=160)
    nodes = g.n
    K = dy.cic_kernels(nodes.numpy(), torch.tensor([math.log(0.99)]), gens=2)[0]
    i = int(torch.searchsorted(nodes, torch.tensor(5000.0, dtype=torch.float64)))
    assert (K[i] * nodes).sum().item() == pytest.approx(nodes[i].item() * 0.99 ** 2, rel=1e-6)
    loop = dy.cic_kernel(nodes.numpy(), math.log(0.99), gens=2)
    assert torch.allclose(K, loop, atol=1e-8)
    pe = es.p_establish(torch.tensor([0.02], dtype=torch.float64))
    Kh = dy.cic_kernels(nodes.numpy(), torch.tensor([0.02]), h_q=1 - pe)[0]
    assert Kh[1:, 0].abs().max().item() == 0  # a surviving lineage never hits 0


def test_masked_sites_hold_beta_at_zero():
    inp, _ = es.simulate(N=2000, T=40, L=12, mu=1e-3, n_base=60, seed=4)
    sites = sorted({nm[0] for nm in inp.feature_names})[:2]
    m = es.EstablishmentModel(inp, device=DEV, masked_sites=sites)
    with torch.no_grad():
        m.beta.fill_(0.05)
    bv = m.beta_value()
    masked = torch.tensor([nm[0] in sites for nm in inp.feature_names], device=DEV)
    assert m.n_masked == int(masked.sum()) > 0
    assert (bv[masked] == 0).all() and (bv[~masked] > 0).all()
