"""Birth-death-mutation-sampling model with a zero-inflated gamma filter (NOTES s224)."""
import numpy as np
import scipy.sparse as sp
import torch
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.special import gammaln

from antiGen.frequency import branching as br, mlr

T64 = lambda x: torch.tensor(x, dtype=torch.float64)


def _master(lam, kd, iota, dt, n0, nmax=400):
    """Exact pmf after dt of a linear birth-death-immigration chain from n0 (truncated)."""
    Q = np.zeros((nmax + 1, nmax + 1))
    for n in range(nmax + 1):
        if n < nmax:
            Q[n, n + 1] = lam * n + iota
        if n > 0:
            Q[n, n - 1] = kd * n
        Q[n, n] = -Q[n].sum()
    p = np.zeros(nmax + 1)
    p[n0] = 1.0
    return p @ expm(Q * dt)


def _mom(p):
    n = np.arange(len(p))
    return p[0], (n * p).sum(), (n * n * p).sum()


def test_kendall_matches_master_equation():
    for lam, kd in ((3.0, 2.0), (2.0, 2.5), (2.3333333, 2.3333333 + 1e-9)):
        lp0, E, E2, _ = br.kendall(T64(lam), T64(kd), 1.0)
        p0, m1, m2 = _mom(_master(lam, kd, 0.0, 1.0, 1))
        assert np.isclose(float(lp0.exp()), p0, rtol=1e-6)
        assert np.isclose(float(E), m1, rtol=1e-6)
        assert np.isclose(float(E2), m2, rtol=1e-5)


def test_immigration_matches_master_equation():
    lam, kd, iota = 2.5, 2.0, 0.7
    _, _, _, h = br.kendall(T64(lam), T64(kd))
    li0, m, v = br.immigration(T64(lam), T64(iota), h)
    p0, m1, m2 = _mom(_master(lam, kd, iota, 1.0, 0))
    assert np.isclose(float(li0.exp()), p0, rtol=1e-6)
    assert np.isclose(float(m), m1, rtol=1e-6)
    assert np.isclose(float(v), m2 - m1 * m1, rtol=1e-5)


def test_predict_from_point_mass_matches_master_equation():
    lam, kd, iota, n0 = 2.6, 2.3333333, 0.4, 5
    big = 1e7                                                   # Gamma(k, n0/k) -> point mass at n0
    la, lb = T64(-1e4), T64(0.0)
    lq0, lq1, k, th, mean = br.zig_predict(la, lb, T64(big), T64(n0 / big), T64(lam), T64(kd), T64(iota))
    p0, m1, m2 = _mom(_master(lam, kd, iota, 1.0, n0))
    assert np.isclose(float(lq0.exp()), p0, rtol=1e-4)
    assert np.isclose(float(mean), m1, rtol=1e-6)
    # moments of the matched ZIG reproduce mean and second moment
    w = float(lq1.exp())
    assert np.isclose(w * float(k * th), m1, rtol=1e-6)
    assert np.isclose(w * float(k * th * th * (k + 1)), m2, rtol=1e-4)


def test_gamma_zero_probability_identity():
    k, th, p0 = 2.5, 3.0, 0.3
    num = quad(lambda x: p0 ** x * x ** (k - 1) * np.exp(-x / th) / (np.exp(gammaln(k)) * th ** k), 0, np.inf)[0]
    assert np.isclose(num, (1 - th * np.log(p0)) ** (-k), rtol=1e-8)


def test_update_matches_numerical_integration():
    pi0, k, th, psi = 0.3, 1.7, 4.0, 0.2
    dens = lambda x: (1 - pi0) * x ** (k - 1) * np.exp(-x / th) / (np.exp(gammaln(k)) * th ** k)
    for y in (0, 3):
        pois = lambda x: np.exp(-psi * x + y * np.log(psi * x + 1e-300) - gammaln(y + 1))
        ev = quad(lambda x: dens(x) * pois(x), 0, np.inf)[0] + (pi0 if y == 0 else 0.0)
        post_m = quad(lambda x: x * dens(x) * pois(x), 0, np.inf)[0] / ev
        ll, la, lb, k2, th2 = br.zig_update(T64(np.log(pi0)), T64(np.log(1 - pi0)), T64(k), T64(th), T64(float(y)), T64(psi))
        assert np.isclose(float(ll.exp()), ev, rtol=1e-8)
        assert np.isclose(float(lb.exp() * k2 * th2), post_m, rtol=1e-8)
        if y == 0:
            assert np.isclose(float(la.exp()), pi0 / ev, rtol=1e-8)


def _toy(G=6, T=12, seed=0):
    rng = np.random.default_rng(seed)
    X = sp.csr_matrix(rng.integers(0, 2, (G, 3)).astype(float))
    Y = rng.poisson(2.0, (T, G)).astype(float)
    Y[:4, 3] = 0                                                # a late genotype
    inp = mlr.MLRInputs(gids=np.arange(G), Y=Y, X=X, feat_ids=np.arange(3), fmask=np.ones(3),
                        parent_local=np.array([-1, 0, 0, 1, -1, 4]), logq=np.full(G, np.nan), t0=0)
    lq = np.array([np.nan, -3.0, np.nan, -5.0, np.nan, -2.0])
    return inp, lq


def _fd_check(m, params):
    loss = m.smooth_loss()
    grads = torch.autograd.grad(loss, params)
    for p, g in zip(params, grads):
        for i in range(min(p.numel(), 4)):
            with torch.no_grad():
                p.view(-1)[i] += 1e-6
                lp = m.smooth_loss().item()
                p.view(-1)[i] -= 2e-6
                lm = m.smooth_loss().item()
                p.view(-1)[i] += 1e-6
            assert np.isclose(g.view(-1)[i].item(), (lp - lm) / 2e-6, rtol=1e-4, atol=1e-6)


def test_filter_gradients_match_finite_differences():
    inp, lq = _toy()
    m = br.BranchingModel(inp, lq, device="cpu", n0=200.0, tau_u=10.0, fit_u=True)
    with torch.no_grad():
        m.beta.copy_(T64([5.0, -3.0, 1.0]))
        m.u.copy_(torch.linspace(-0.2, 0.3, m.T, dtype=torch.float64))
    _fd_check(m, [m.a, m.log_scale, m.beta, m.u, m.log_mu, m.log_mu2, m.log_iota0])


def test_clustered_filter_gradients_match_finite_differences():
    inp, lq = _toy()
    m = br.BranchingModel(inp, lq, device="cpu", n0=200.0, phi0=30.0)
    with torch.no_grad():
        m.beta.copy_(T64([5.0, -3.0, 1.0]))
    _fd_check(m, [m.a, m.log_scale, m.beta, m.log_mu, m.log_iota0, m.log_phi])


def test_large_population_mean_is_the_deterministic_growth():
    inp, lq = _toy()
    m = br.BranchingModel(inp, lq, device="cpu", n0=1e9, mu0=1e-30)
    with torch.no_grad():
        m.beta.copy_(T64([10.0, -5.0, 2.0]))
        m.log_iota0.fill_(-80.0)
    _, (la, lb, k, th) = m.filter(return_state=True)
    m0 = (lb.exp() * k * th)
    fm = m.forecast_means(5)
    f = m.fitness()
    rho = m.gamma * (torch.exp(f + m.uc()[-1]) - 1)
    expect = m0[None] * torch.exp(rho[None] * torch.arange(1, 6, dtype=torch.float64)[:, None])
    assert torch.allclose(fm, expect, rtol=1e-9)


def test_fit_runs_and_respects_mask():
    inp, lq = _toy()
    inp.fmask[1] = 0.0
    m = br.BranchingModel(inp, lq, device="cpu", n0=200.0)
    mlr.fit(m, maxiter=200)
    assert float(m.beta[1]) == 0.0
    assert np.isfinite(m.smooth_loss().item())


def _simulate(G=80, F=10, T=40, gamma=7 / 3, seed=1):
    """Exact weekly birth-death transitions (survivors binomial, each survivor's count
    geometric), seasonal u, Poisson sampling of about 300 sequences a week."""
    rng = np.random.default_rng(seed)
    X = (rng.random((G, F)) < 0.3).astype(float)
    beta = np.zeros(F)
    beta[[2, 7]] = [8.0, -8.0]                                  # per year, as in the MLR
    f = X @ beta / (52 * gamma)
    u = 0.05 * np.sin(np.arange(T) * 2 * np.pi / 40)
    N = rng.integers(50, 2000, G).astype(float)
    Y = np.zeros((T, G))
    for t in range(T):
        lam = gamma * np.exp(f + u[t])
        lp0, E, _, h = (x.numpy() for x in br.kendall(T64(lam), T64(np.full(G, gamma))))
        p0 = np.exp(lp0)
        xi = lam * h / (1 + lam * h)
        surv = rng.binomial(N.astype(np.int64), 1 - p0)
        N = np.where(surv > 0, rng.negative_binomial(np.maximum(surv, 1), 1 - xi) + surv, 0).astype(float)
        Y[t] = rng.poisson(300 * N / max(N.sum(), 1))
    inp = mlr.MLRInputs(gids=np.arange(G), Y=Y, X=sp.csr_matrix(X), feat_ids=np.arange(F), fmask=np.ones(F),
                        parent_local=-np.ones(G, np.int64), logq=np.full(G, np.nan), t0=0)
    return inp, beta


def test_recovers_sparse_fitness_from_simulated_counts():
    inp, beta = _simulate()
    m = br.BranchingModel(inp, np.full(inp.Y.shape[1], np.nan), device="cpu", lam=1.0, n0=2e4)
    with torch.no_grad():
        m.log_iota0.fill_(-20.0)
    mlr.fit(m, maxiter=2000)
    b = m.beta.detach().numpy()
    assert set(np.argsort(-np.abs(b))[:2]) == {2, 7}
    assert 6 < b[2] < 10 and -10 < b[7] < -6                   # truth +-8 (the MLR gets 8.7, -8.3)


def test_heldout_predictive_is_the_chain_rule_of_the_full_filter():
    inp, lq = _toy(T=14)
    Y = inp.Y.copy()
    tr = mlr.MLRInputs(gids=inp.gids, Y=Y[:10], X=inp.X, feat_ids=inp.feat_ids, fmask=inp.fmask,
                       parent_local=inp.parent_local, logq=inp.logq, t0=0)
    m = br.BranchingModel(tr, lq, device="cpu", n0=300.0)
    with torch.no_grad():
        m.beta.copy_(T64([4.0, -2.0, 1.0]))
        full = m.filter(torch.as_tensor(Y, dtype=torch.float64), u=torch.zeros(14, dtype=torch.float64)).item()
        part = m.filter().item()
    assert np.isclose(m.heldout_predictive(Y[10:]) * Y[10:].sum(), full - part, rtol=1e-10)


def test_beta_binomial_approaches_binomial():
    inp, _ = _toy()
    mm = mlr.MLRModel(inp, lam=1.0, device="cpu")
    mlr.fit(mm)
    w = np.arange(8, 12)
    b = mlr.heldout_marginal_ll(mm, inp.Y[8:12], w)
    assert np.isclose(mlr.heldout_marginal_ll(mm, inp.Y[8:12], w, phi=1e9), b, rtol=1e-5)
    assert mlr.heldout_marginal_ll(mm, inp.Y[8:12], w, phi=10.0) != b


def test_clustered_update_matches_numerical_integration():
    from scipy.stats import nbinom
    for pi0, k, th, psi, c, y in ((0.3, 1.7, 40.0, 0.05, 3.0, 0), (0.3, 1.7, 40.0, 0.05, 3.0, 4),
                                  (0.0, 0.6, 200.0, 0.02, 1.5, 9), (0.1, 50.0, 3.0, 0.3, 8.0, 2),
                                  (0.0, 4000.0, 0.5, 0.01, 2.0, 30)):
        size = lambda x: psi * x / (c - 1)
        lik = lambda x: nbinom.pmf(y, size(x), 1 / c)
        dens = lambda x: (1 - pi0) * np.exp((k - 1) * np.log(x) - x / th - gammaln(k) - k * np.log(th))
        lo, hi = max(1e-12, k * th - 40 * np.sqrt(k) * th), k * th + 40 * np.sqrt(k) * th + 50 * th
        ev = quad(lambda x: dens(x) * lik(x), 1e-12 if k < 50 else lo, hi, limit=500, points=[k * th])[0] + (pi0 if y == 0 else 0.0)
        pm = quad(lambda x: x * dens(x) * lik(x), 1e-12 if k < 50 else lo, hi, limit=500, points=[k * th])[0] / ev
        ll, la, lb, k2, th2 = br.zig_update_nbc(T64([np.log(max(pi0, 1e-300))]), T64([np.log(1 - pi0)]), T64([k]), T64([th]),
                                                T64([float(y)]), T64([psi]), T64([c]))
        assert np.isclose(float(ll.exp()), ev, rtol=1e-5), (y, float(ll.exp()), ev)
        assert np.isclose(float(lb.exp() * k2 * th2), pm, rtol=1e-4)


def test_clustered_update_tends_to_poisson():
    args = (T64([np.log(0.3)]), T64([np.log(0.7)]), T64([2.0]), T64([5.0]))
    for y in (0.0, 3.0):
        a = br.zig_update(*args, T64([y]), T64([0.4]))
        b = br.zig_update_nbc(*args, T64([y]), T64([0.4]), T64([1 + 1e-7]))
        assert np.isclose(float(a[0]), float(b[0]), rtol=1e-5)
        assert np.isclose(float(a[2].exp() * a[3] * a[4]), float(b[2].exp() * b[3] * b[4]), rtol=1e-4)


def test_predict_from_an_atom_at_zero_with_tiny_inflow():
    """A genotype that starts at exactly 0 and receives a tiny inflow: P(N > 0) ~ iota x
    (survival integral), and the positive part has the right mean (no underflow to k = 0)."""
    lam, kd = T64(2.5), T64(7 / 3)
    for iota in (1e-3, 1e-9, 1e-20):
        lq0, lq1, k, th, mean = br.zig_predict(T64(0.0), T64(br.NEG), T64(1.0), T64(1.0), lam, kd, T64(iota))
        _, _, _, h = br.kendall(lam, kd)
        surv = float(torch.log1p(lam * h) / lam)
        assert np.isclose(float(lq1.exp()), iota * surv, rtol=1e-3)
        assert np.isclose(float(lq1.exp() * k * th), float(mean), rtol=1e-6)
        assert float(k) > 1e-3 and np.isfinite(float(th))


def test_atom_at_zero_without_inflow_stays_finite():
    out = br.zig_predict(T64([0.0]), T64([br.NEG]), T64([1.0]), T64([1.0]), T64([2.5]), T64([7 / 3]), T64([0.0]))
    assert all(torch.isfinite(x).all() for x in out[1:])
    assert float(out[0]) > -1e-200                              # still P(0) = 1
    ll, *_ = br.zig_update(out[0], out[1], out[2], out[3], T64([0.0]), T64([0.3]))
    assert np.isclose(float(ll), 0.0)


def test_founder_gradients_are_finite():
    inp, lq = _toy()
    m = br.BranchingModel(inp, lq, device="cpu", n0=200.0, founder=np.array([1, 1, 0, 0, 1, 0], bool))
    m.smooth_loss().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    _fd_check(m, [m.a, m.log_scale, m.log_mu, m.log_iota0])


def test_standing_variation_initial_state():
    inp, lq = _toy()
    fo = np.array([1, 0, 0, 0, 1, 0], bool)
    m = br.BranchingModel(inp, lq, device="cpu", n0=200.0, founder=fo, standing=True, tau0=10.0)
    with torch.no_grad():
        la, lb, k, th = m.initial_state()
        mean = lb.exp() * k * th
        a = m.alpha.exp()
        b = m.gamma * torch.exp(m.fitness())
        mu, mu2, tau = m.log_mu.exp(), m.log_mu2.exp(), m.log_tau0.exp()
        # genotype 1: HA1 edge from founder 0; 2: non-HA1 edge from 0; 3: HA1 edge from non-founder 1
        assert np.isclose(float(mean[1]), float(mu * m.q[1] * b[0] * a[0] * tau), rtol=1e-9)
        assert np.isclose(float(mean[2]), float(mu2 * b[0] * a[0] * tau), rtol=1e-9)
        assert np.isclose(float(mean[3]), float(mu * m.q[3] * b[1] * mean[1] * tau), rtol=1e-9)
    _fd_check(m, [m.a, m.log_scale, m.log_mu, m.log_tau0])


def test_unobserved_mutant_pools():
    inp, lq = _toy()
    fo = np.array([1, 0, 0, 0, 1, 0], bool)
    G = len(lq)
    m = br.BranchingModel(inp, lq, device="cpu", n0=200.0, founder=fo, pool=True, n_alt2=50)
    assert m.Gs == 2 * G and m.Y.shape[1] == 2 * G and float(m.Y[:, G:].abs().sum()) == 0
    par = np.asarray(inp.parent_local)
    q = m.q.numpy()
    for g in range(G):
        ch = np.flatnonzero((par == g) & np.isfinite(lq))
        n2 = int(((par == g) & ~np.isfinite(lq)).sum())
        assert np.isclose(q[G + g], max(0.0, 1 - np.exp(lq[ch]).sum()))
        assert np.isclose(float(m.w2[G + g]), 1 - n2 / 50)
    with torch.no_grad():
        f = m.fitness()
        assert torch.equal(f[G:], f[:G])
        # all mutation outflow of a genotype goes to its children plus its pool: mu + mu2 per unit
        src = torch.zeros(m.Gs, dtype=torch.float64); src[0] = 1.0
        inf = m._inflow(src, torch.ones(m.Gs, dtype=torch.float64))
        to0 = (m.par == 0) & (m.has_par > 0)
        mu, mu2 = float(m.log_mu.exp()), float(m.log_mu2.exp())
        n2 = int(((par == 0) & ~np.isfinite(lq)).sum())
        ha1_taken = min(1.0, np.exp(lq[(par == 0) & np.isfinite(lq)]).sum())
        assert np.isclose(float(inf[to0].sum()), mu * max(1.0, ha1_taken) + mu2, rtol=1e-9) or \
            np.isclose(float(inf[to0].sum()), mu + mu2, rtol=1e-9)
        # the forecast and held-out scores are over the genotypes only
        assert m.forecast_means(3).shape == (3, G)
    assert np.isfinite(m.heldout_predictive(np.ones((2, G))))
    _fd_check(m, [m.a, m.log_scale, m.log_mu, m.log_mu2])


def test_scored_subset_all_true_matches_default():
    inp, lq = _toy()
    fo = np.array([1, 0, 0, 0, 1, 0], bool)
    m = br.BranchingModel(inp, lq, device="cpu", n0=200.0, founder=fo, pool=False)
    G = len(lq)
    Yh = np.ones((2, G))
    assert np.isclose(m.heldout_predictive(Yh), m.heldout_predictive(Yh, scored=np.ones(G, bool)))
    mp = br.BranchingModel(inp, lq, device="cpu", n0=200.0, founder=fo, pool=True, n_alt2=50)
    assert np.isfinite(mp.heldout_predictive(Yh, scored=np.r_[np.ones(G - 1, bool), False]))


def test_standing_from_parent_ages():
    inp, lq = _toy()
    fo = np.array([1, 0, 0, 0, 1, 0], bool)
    ages = np.array([30.0, 5.0, 2.0, 1.0, 40.0, 3.0])
    m = br.BranchingModel(inp, lq, device="cpu", n0=200.0, founder=fo, pool=True, n_alt2=50, ages=ages)
    assert not m.log_tau0.requires_grad
    G = len(lq)
    with torch.no_grad():
        la, lb, k, th = m.initial_state()
        mean = lb.exp() * k * th
        b = m.gamma * torch.exp(m.fitness())
        a = m.alpha.exp()
        mu = m.log_mu.exp()
        assert np.isclose(float(mean[1]), float(mu * m.q[1] * b[0] * a[0] * 30.0), rtol=1e-9)    # parent 0, age 30
        assert np.isclose(float(mean[3]), float(mu * m.q[3] * b[1] * mean[1] * 5.0), rtol=1e-9)  # parent 1, age 5
        assert np.isclose(float(mean[G + 4]), float(mu * m.q[G + 4] * b[4] * a[4] * 40.0
                                                    + m.log_mu2.exp() * m.w2[G + 4] * b[4] * a[4] * 40.0), rtol=1e-9)
    _fd_check(m, [m.a, m.log_scale, m.log_mu])


def test_cox_immigration_matches_integration_over_the_parent():
    from scipy import integrate, stats
    lam, kd, A = 2.6, 7 / 3, 0.003
    _, _, _, h = br.kendall(T64(lam), T64(kd))
    for pi0, k, th in ((0.3, 0.7, 400.0), (0.0, 5.0, 50.0), (0.9, 1.5, 2000.0)):
        li0, m, v = br.cox_immigration(T64(lam), h, T64(A), T64(np.log(pi0) if pi0 else br.NEG),
                                       T64(np.log1p(-pi0)), T64(k), T64(th))
        g = stats.gamma(k, scale=th)
        def cond(N):              # constant-rate immigration given the parent's count N
            return [float(x) for x in br.immigration(T64(lam), T64(A * N), h)]
        E = lambda fn: pi0 * fn(0.0) + (1 - pi0) * integrate.quad(lambda N: fn(N) * g.pdf(N), 0, np.inf, limit=200)[0]
        p0 = E(lambda N: np.exp(cond(N)[0]))
        mean = E(lambda N: cond(N)[1])
        second = E(lambda N: cond(N)[2] + cond(N)[1] ** 2)
        assert np.isclose(float(li0.exp()), p0, rtol=1e-8)
        assert np.isclose(float(m), mean, rtol=1e-8)
        assert np.isclose(float(v), second - mean ** 2, rtol=1e-6)
    # a near-deterministic parent recovers the plug-in
    li0, m, v = br.cox_immigration(T64(lam), h, T64(A), T64(br.NEG), T64(0.0), T64(1e8), T64(1e-6))
    ref = br.immigration(T64(lam), T64(A * 100.0), h)
    assert np.allclose([float(li0), float(m), float(v)], [float(x) for x in ref], rtol=1e-6)


def test_cox_filter_gradients_and_more_zeros_than_plugin():
    inp, lq = _toy()
    fo = np.array([1, 0, 0, 0, 1, 0], bool)
    kw = dict(device="cpu", n0=50.0, founder=fo, pool=True, n_alt2=50)
    m = br.BranchingModel(inp, lq, cox=True, **kw)
    _fd_check(m, [m.a, m.log_scale, m.log_mu, m.log_mu2, m.log_iota0])
    p = br.BranchingModel(inp, lq, cox=False, **kw)
    with torch.no_grad():
        _, (la_c, *_) = m.filter(return_state=True)
        _, (la_p, *_) = p.filter(return_state=True)
        # pools see y = 0 throughout; with a random parent count they are at least as likely empty
        assert (la_c[m.G:] >= la_p[m.G:] - 1e-9).all()
