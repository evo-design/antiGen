"""Cross-immunity kernel with learned site weights (NOTES s222)."""
import numpy as np
import scipy.sparse as sp
import torch

from antiGen.frequency import immunity as im, mlr
from antiGen.frequency.kernel import AAS, HA1_LEN

L = HA1_LEN


def _seqs(n, rng, var_sites=(3, 10, 50, 200), n_aa=3, p_gap=0.0):
    q = np.zeros((n, L), np.int64)
    for j in var_sites:
        q[:, j] = rng.integers(0, n_aa, n)
    if p_gap:
        q[rng.random((n, L)) < p_gap] = -1
    return q


def _brute_d(theta, q, h):
    ok = (q[:, None, :] >= 0) & (h[None, :, :] >= 0)
    return ((q[:, None, :] != h[None, :, :]) & ok) @ theta


def test_distance_matches_brute_force_with_unknown_residues():
    rng = np.random.default_rng(0)
    h = _seqs(30, rng, p_gap=0.01)
    q = _seqs(12, rng, var_sites=(3, 10, 50, 200, 300), n_aa=4, p_gap=0.01)   # residues absent from h too
    theta = rng.random(L)
    k = im.Kernel(h, device="cpu")
    d = k.distance(torch.as_tensor(theta), torch.as_tensor(q)).numpy()
    assert np.allclose(d, _brute_d(theta, q, h))


def test_step_delta_matches_recomputed_immunity():
    rng = np.random.default_rng(1)
    h = _seqs(40, rng)
    q = _seqs(5, rng)
    theta = np.zeros(L)
    theta[[3, 10, 50, 200]] = [0.5, 2.0, 0.1, 1.0]
    theta[7] = 0.7                                                    # monomorphic site in h
    m = rng.random(40)
    m /= m.sum()
    k = im.Kernel(h, device="cpu")
    th, mt = torch.as_tensor(theta), torch.as_tensor(m)
    dI = k.step_delta(th, torch.as_tensor(q), mt).numpy()
    I0 = k.immunity(th, torch.as_tensor(q), mt[:, None]).numpy()[:, 0]
    for g in range(len(q)):
        for j in (3, 7, 10, 100):
            for b in range(20):
                if b == q[g, j]:
                    assert dI[g, j, b] == 0
                    continue
                q2 = q[g:g + 1].copy()
                q2[0, j] = b
                I1 = k.immunity(th, torch.as_tensor(q2), mt[:, None]).numpy()[0, 0]
                assert np.isclose(dI[g, j, b], I1 - I0[g], atol=1e-12)


def test_exposure_shares_match_brute_force():
    rng = np.random.default_rng(2)
    Kc = sp.csr_matrix(rng.poisson(0.3, (15, 200)).astype(float))
    weeks = np.arange(120, 140)
    cls, M = im.exposure(Kc, weeks, lag=4, span=52)
    D = Kc.toarray()
    for i, t in enumerate(weeks):
        x = D[:, t - 56:t - 4].sum(1)
        assert np.allclose(M[:, i], x[cls] / x.sum())


def _imm_sim(R=2, G=40, T=60, C=3.0, true_site=10, theta_true=2.0, seed=3):
    """Shares driven only by cross-immunity at one site against an exogenous exposure."""
    rng = np.random.default_rng(seed)
    q = _seqs(G, rng)
    H = 30
    h = _seqs(H, rng)
    # exposure: smooth random walk on class log weights
    lw = np.cumsum(rng.normal(0, 0.3, (H, T + 1)), 1)
    M = np.exp(lw) / np.exp(lw).sum(0, keepdims=True)
    k = im.Kernel(h, device="cpu")
    theta = np.zeros(L)
    theta[true_site] = theta_true
    I = k.immunity(torch.as_tensor(theta), torch.as_tensor(q), torch.as_tensor(M[:, :-1])).numpy()
    J = np.concatenate([np.zeros((G, 1)), np.cumsum(I, 1)], 1) / 52.0
    alpha = rng.normal(0, 0.5, G)
    eta = alpha[None, :] - C * J[:, :T].T
    p = np.exp(eta - eta.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    Y = np.stack([np.stack([rng.multinomial(400, pt) for pt in p]) for _ in range(R)]).astype(float)
    X = sp.csr_matrix((G, 1))
    inp = mlr.RegionalInputs(gids=np.arange(G), Y=Y, X=X, feat_ids=np.zeros(1, int), fmask=np.zeros(1),
                             parent_local=-np.ones(G, int), logq=np.full(G, np.nan), t0=0)

    def bundle(lam, mask=()):
        return im.Immunity(k, torch.as_tensor(q), torch.arange(G), torch.as_tensor(M), C, lam, mask)
    return inp, bundle


def test_zero_theta_leaves_the_model_unchanged():
    inp, bundle = _imm_sim()
    a = mlr.RegionalMLR(inp, lam=1.0, kappa=1.0, device="cpu")
    b = mlr.RegionalMLR(inp, lam=1.0, kappa=1.0, device="cpu", imm=bundle(1.0))
    with torch.no_grad():
        b.alpha.copy_(a.alpha)
        assert torch.allclose(a.log_shares(), b.log_shares(), atol=1e-12)


def test_recovers_the_immune_site_and_respects_mask_and_sign():
    inp, bundle = _imm_sim()
    m = mlr.RegionalMLR(inp, lam=1.0, kappa=1.0, device="cpu", imm=bundle(0.5, mask=(50,)))
    mlr.fit(m)
    th = m.theta_imm.detach().numpy()
    assert (th >= 0).all() and th[50] == 0
    assert th.argmax() == 10 and th[10] > 0.5
    base = mlr.RegionalMLR(inp, lam=1.0, kappa=1.0, device="cpu")
    mlr.fit(base)
    assert m.nll().item() < base.nll().item() - 10
    # growth at the cutoff carries -C I(c); eta is defined only at integer weeks in 0..T
    g = m.growth_at_cutoff().detach()
    assert torch.allclose(g, -3.0 * m.imm.at_cutoff(m.theta_imm))
    e = m.eta(torch.tensor([float(m.T)], dtype=torch.float64))
    assert e.shape == (m.R, 1, m.G)
