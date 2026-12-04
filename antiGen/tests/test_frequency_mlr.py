"""Penalised MLR on genotype composition (NOTES s208)."""
import dataclasses
import math

import numpy as np
import pytest
import torch

from antiGen.frequency import mlr

torch.set_num_threads(1)

F64 = torch.float64


@pytest.fixture(scope="module")
def sim():
    return mlr.simulate_mlr(G=60, F=40, T=40, n_week=150, seed=1)


def _fit(sim, emission, **kw):
    m = mlr.MLRModel(mlr.inputs_from_sim(sim), emission=emission, device="cpu", **kw)
    mlr.fit(m)
    return m


def test_poisson_with_free_week_offsets_matches_multinomial(sim):
    a = _fit(sim, "multinomial", lam=5.0)
    b = _fit(sim, "poisson", lam=5.0)
    pa = a.log_shares().detach()
    pb = b.log_shares().detach()
    assert torch.allclose(a.beta, b.beta, atol=2e-4)
    assert torch.allclose(pa, pb, atol=2e-3)


def test_negbin_with_large_r_approaches_poisson(sim):
    b = _fit(sim, "poisson", lam=5.0)
    c = _fit(sim, "negbin", lam=5.0, r=1e7)
    assert torch.allclose(b.beta, c.beta, atol=1e-3)


def test_tempered_equals_multinomial_with_rescaled_lambda(sim):
    a = _fit(sim, "tempered", lam=5.0, temp=2.0)
    b = _fit(sim, "multinomial", lam=10.0)
    assert torch.allclose(a.beta, b.beta, atol=2e-4)


@pytest.mark.parametrize("emission", mlr.EMISSIONS)
def test_gradient_matches_finite_differences(sim, emission):
    m = mlr.MLRModel(mlr.inputs_from_sim(sim), emission=emission, device="cpu", lam=3.0, r=5.0)
    torch.manual_seed(0)
    with torch.no_grad():
        m.beta.normal_(0, 0.02)
        m.alpha.add_(torch.randn_like(m.alpha) * 0.3)
    loss = m.objective()
    loss.backward()
    for p in (m.alpha, m.beta):
        i = int(torch.argmax(p.grad.abs()))
        h = 1e-6
        with torch.no_grad():
            p[i] += h
            up = m.objective().item()
            p[i] -= 2 * h
            dn = m.objective().item()
            p[i] += h
        assert p.grad[i].item() == pytest.approx((up - dn) / (2 * h), rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("emission", ["multinomial", "poisson", "negbin", "tempered"])
def test_objective_is_convex_along_random_chords(sim, emission):
    m = mlr.MLRModel(mlr.inputs_from_sim(sim), emission=emission, device="cpu", lam=3.0, r=5.0)
    params = [p for p in m.parameters() if p.requires_grad]
    rng = torch.Generator().manual_seed(3)
    for _ in range(5):
        A = [torch.randn(p.shape, generator=rng, dtype=F64) * 0.5 for p in params]
        B = [torch.randn(p.shape, generator=rng, dtype=F64) * 0.5 for p in params]
        vals = []
        for w in (0.0, 0.5, 1.0):
            with torch.no_grad():
                for p, a, b in zip(params, A, B):
                    p.copy_((1 - w) * a + w * b)
                vals.append(m.objective().item())
        assert vals[1] <= 0.5 * (vals[0] + vals[2]) + 1e-9 * abs(vals[0])


def test_reanchoring_intercepts_leaves_predictions_unchanged(sim):
    m = _fit(sim, "multinomial", lam=5.0)
    weeks = torch.arange(10, 40, dtype=F64)
    before = m.log_shares(weeks).detach()
    with torch.no_grad():
        m.alpha.add_(m.fitness() * 10 / m.time_scale)
    after = m.log_shares(weeks - 10).detach()
    assert torch.allclose(before, after, atol=1e-10)


def test_shares_finite_with_very_negative_intercepts(sim):
    m = mlr.MLRModel(mlr.inputs_from_sim(sim), device="cpu")
    with torch.no_grad():
        m.alpha.fill_(-50.0)
        m.alpha[0] = 0.0
    ls = m.log_shares()
    assert torch.isfinite(ls).all() and ls[:, 1:].max() < -45


def test_lbfgs_reaches_the_same_optimum_from_different_starts(sim):
    vals = []
    for s in range(2):
        m = mlr.MLRModel(mlr.inputs_from_sim(sim), device="cpu", lam=5.0)
        with torch.no_grad():
            torch.manual_seed(s)
            m.beta.normal_(0, 0.05)
            m.alpha.add_(torch.randn_like(m.alpha))
        vals.append(mlr.fit(m))
    assert vals[0] == pytest.approx(vals[1], rel=1e-7)


def test_recovers_sparse_beta():
    s = mlr.simulate_mlr(G=300, F=200, T=104, n_week=400, seed=0)
    m = _fit(s, "multinomial", lam=3.0)
    inp = m.inp
    bt = s["beta"]
    bh = m.beta.detach().numpy()
    # features of window genotypes only (all columns kept in inputs_from_sim)
    assert np.corrcoef(bt, bh)[0, 1] > 0.6


# ---- regional MLR (NOTES s209) ----

def _regional_sim(R=3, seed=2, off_sd=1.0):
    s = mlr.simulate_mlr(G=60, F=40, T=40, n_week=150, seed=seed)
    rng = np.random.default_rng(seed)
    G = s["Y"].shape[1]
    delta = rng.normal(0, off_sd, (R, G))
    f = s["X"] @ (s["beta"] / 52.0)
    eta = s["alpha"][None, None, :] + delta[:, None, :] + f[None, None, :] * np.arange(40)[None, :, None]
    p = np.exp(eta - eta.max(2, keepdims=True))
    p /= p.sum(2, keepdims=True)
    n = rng.integers(20, 120, (R, 40))
    Y = np.stack([[rng.multinomial(n[r, t], p[r, t]) for t in range(40)] for r in range(R)]).astype(float)
    base = mlr.inputs_from_sim(dict(s, Y=Y.sum(0)))
    inp = mlr.RegionalInputs(gids=base.gids, Y=Y[:, :, base.gids], X=base.X, feat_ids=base.feat_ids,
                             fmask=base.fmask, parent_local=base.parent_local, logq=base.logq, t0=0)
    return inp, base


def test_regional_without_offsets_equals_pooled_mlr():
    inp, base = _regional_sim()
    a = mlr.MLRModel(base, lam=5.0, device="cpu")
    mlr.fit(a)
    b = mlr.RegionalMLR(inp, lam=5.0, delta_pen="none", device="cpu")
    mlr.fit(b)
    assert torch.allclose(a.beta, b.beta, atol=2e-4)
    assert torch.allclose(a.alpha - a.alpha.mean(), b.alpha - b.alpha.mean(), atol=2e-3)


def test_regional_ridge_with_huge_kappa_approaches_pooled():
    inp, _ = _regional_sim()
    a = mlr.RegionalMLR(inp, lam=5.0, delta_pen="none", device="cpu")
    mlr.fit(a)
    b = mlr.RegionalMLR(inp, lam=5.0, kappa=1e8, delta_pen="ridge", device="cpu")
    mlr.fit(b)
    assert b.delta.abs().max() < 1e-4
    assert torch.allclose(a.beta, b.beta, atol=1e-3)


def test_regional_l1_zeroes_offsets_at_large_kappa_and_frees_them_at_small():
    inp, _ = _regional_sim()
    b = mlr.RegionalMLR(inp, lam=5.0, kappa=1e4, delta_pen="l1", device="cpu")
    mlr.fit(b)
    assert int((b.delta != 0).sum()) == 0
    c = mlr.RegionalMLR(inp, lam=5.0, kappa=0.5, delta_pen="l1", device="cpu")
    mlr.fit(c)
    assert int((c.delta != 0).sum()) > 0


@pytest.mark.parametrize("pen", ["ridge", "l1"])
def test_regional_gradient_and_convexity(pen):
    inp, _ = _regional_sim()
    m = mlr.RegionalMLR(inp, lam=3.0, kappa=2.0, delta_pen=pen, device="cpu")
    params = [m.alpha, m.delta, m.beta]
    obj = lambda: m.smooth_loss() + sum(l * p.abs().sum() for n, l, _ in m.l1_terms()
                                         for p in [dict(m.named_parameters())[n]])
    torch.manual_seed(0)
    with torch.no_grad():
        for p in params:
            p.add_(torch.randn_like(p) * 0.3)
    m.smooth_loss().backward()
    for p in params:
        i = int(torch.argmax(p.grad.abs()))
        h = 1e-6
        with torch.no_grad():
            p.view(-1)[i] += h
            up = m.smooth_loss().item()
            p.view(-1)[i] -= 2 * h
            dn = m.smooth_loss().item()
            p.view(-1)[i] += h
        assert p.grad.view(-1)[i].item() == pytest.approx((up - dn) / (2 * h), rel=1e-4, abs=1e-6)
    rng = torch.Generator().manual_seed(3)
    for _ in range(3):
        A = [torch.randn(p.shape, generator=rng, dtype=F64) for p in params]
        B = [torch.randn(p.shape, generator=rng, dtype=F64) for p in params]
        vals = []
        for w in (0.0, 0.5, 1.0):
            with torch.no_grad():
                for p, a, b in zip(params, A, B):
                    p.copy_((1 - w) * a + w * b)
                vals.append(obj().item())
        assert vals[1] <= 0.5 * (vals[0] + vals[2]) + 1e-9 * abs(vals[0])


def test_regional_offsets_improve_heldout_fit_when_regions_differ():
    inp, _ = _regional_sim(off_sd=1.5)
    tr = dataclasses.replace(inp, Y=inp.Y[:, :32])
    ho = inp.Y[:, 32:]
    lls = {}
    for pen, k in (("none", 0.0), ("ridge", 1.0)):
        m = mlr.RegionalMLR(tr, lam=5.0, kappa=k, delta_pen=pen, device="cpu")
        mlr.fit(m)
        lls[pen] = mlr.regional_heldout_ll(m, ho, np.arange(32, 40))
    assert lls["ridge"] > lls["none"] + 0.1


# ---- ridge-penalised dense fitness features (antiGen fitness-head probe, NOTES s213) ----

def test_regional_ridge_features_vanish_at_huge_mu_and_recover_signal_at_small():
    import dataclasses
    inp, _ = _regional_sim()
    G = inp.Y.shape[2]
    rng = np.random.default_rng(5)
    B = rng.normal(0, 1, (G, 7))
    a = mlr.RegionalMLR(inp, lam=5.0, kappa=1.0, device="cpu")
    mlr.fit(a, ftol=1e-12)
    b = mlr.RegionalMLR(dataclasses.replace(inp, B=B), lam=5.0, kappa=1.0, mu=1e6, device="cpu")
    mlr.fit(b, ftol=1e-12)
    assert b.theta.abs().max() < 1e-3
    assert torch.allclose(a.beta, b.beta, atol=1e-3)
    # a feature equal to the true fitness (per year) gets a clearly positive coefficient and
    # fits better than a random feature (slopes are weakly identified in this simulation, so
    # the coefficient is attenuated below 1)
    sm = mlr.simulate_mlr(G=60, F=40, T=40, n_week=150, seed=2)
    f_true = (sm["X"] @ sm["beta"])[inp.gids]
    c = mlr.RegionalMLR(dataclasses.replace(inp, B=f_true[:, None]), lam=1e6, kappa=1.0, mu=1e-3, device="cpu")
    mlr.fit(c, ftol=1e-12)
    r = mlr.RegionalMLR(dataclasses.replace(inp, B=B[:, :1] * f_true.std()), lam=1e6, kappa=1.0, mu=1e-3,
                        device="cpu")
    mlr.fit(r, ftol=1e-12)
    assert float(c.theta[0]) > 0.3
    assert c.nll().item() < r.nll().item()


def test_regional_ridge_features_gradient_and_convexity():
    import dataclasses
    inp, _ = _regional_sim()
    G = inp.Y.shape[2]
    B = np.random.default_rng(6).normal(0, 1, (G, 5))
    m = mlr.RegionalMLR(dataclasses.replace(inp, B=B), lam=3.0, kappa=2.0, mu=4.0, device="cpu")
    with torch.no_grad():
        m.theta.add_(torch.randn_like(m.theta) * 0.1)
    m.smooth_loss().backward()
    i = int(torch.argmax(m.theta.grad.abs()))
    h = 1e-6
    with torch.no_grad():
        m.theta[i] += h
        up = m.smooth_loss().item()
        m.theta[i] -= 2 * h
        dn = m.smooth_loss().item()
        m.theta[i] += h
    assert m.theta.grad[i].item() == pytest.approx((up - dn) / (2 * h), rel=1e-4, abs=1e-6)
    rng = torch.Generator().manual_seed(4)
    for _ in range(3):
        a, b = (torch.randn(m.theta.shape, generator=rng, dtype=F64) for _ in range(2))
        vals = []
        for w in (0.0, 0.5, 1.0):
            with torch.no_grad():
                m.theta.copy_((1 - w) * a + w * b)
            vals.append(m.smooth_loss().item())
        assert vals[1] <= 0.5 * (vals[0] + vals[2]) + 1e-9 * abs(vals[0])


def test_residual_momentum():
    """NOTES s218: zero when the fit is exact; positive for a genotype whose recent counts
    run ahead of the fitted shares."""
    import numpy as np
    import torch
    from types import SimpleNamespace
    from antiGen.frequency import mlr
    R, T, G = 2, 20, 3
    sh = torch.softmax(torch.randn(R, T, G, dtype=torch.float64), 2)
    n = torch.full((R, T, 1), 100.0, dtype=torch.float64)
    Y = n * sh
    fake = SimpleNamespace(Y=Y, log_shares=lambda: torch.log(sh), time_scale=52.0)
    assert torch.allclose(mlr.residual_momentum(fake, L=5), torch.zeros(G, dtype=torch.float64), atol=1e-12)
    Y2 = Y.clone()                                  # move counts from genotype 1 to 0: n unchanged
    x = 0.5 * Y[:, -5:, 1]
    Y2[:, -5:, 0] += x
    Y2[:, -5:, 1] -= x
    fake2 = SimpleNamespace(Y=Y2, log_shares=lambda: torch.log(sh), time_scale=52.0)
    r = mlr.residual_momentum(fake2, L=5, k=0.0)
    e1 = Y[:, -5:, 0].sum()
    want = float(torch.log((e1 + x.sum()) / e1)) / (5 / 52)
    assert r[0] > 0 and r[1] < 0 and abs(float(r[0]) - want) < 1e-9 and abs(float(r[2])) < 1e-12
