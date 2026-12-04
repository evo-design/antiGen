"""The SIR counts model (NOTES s207): p_obs, curves, the leaf marginal over tau, pools."""
import math

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from antiGen.frequency import pools as fp
from antiGen.frequency import sir
from antiGen.frequency.sir_sim import simulate_sir, sim_inputs

F64 = torch.float64


def closed_form_p(b, g, psi):
    c = b - g - psi
    return (c + math.sqrt(c * c + 4 * b * psi)) / (2 * b)


@pytest.mark.parametrize("R,psi", [(0.8, 0.05), (1.3, 0.05), (1.0, 0.2), (1.5, 1e-6)])
def test_p_obs_matches_constant_rate_closed_form(R, psi):
    g, T = 2.0, 400
    b = torch.full((1, T), g * R, dtype=F64)
    rho = torch.full((1, T), psi, dtype=F64)
    p = sir.riccati_p_obs(b, g, rho)
    assert p[0, 0].item() == pytest.approx(closed_form_p(g * R, g, psi), rel=1e-6)
    assert p[0, -1].item() == pytest.approx(0.0, abs=1e-200)


def test_p_obs_limits():
    g = 2.0
    assert closed_form_p(g * 1.5, g, 1e-9) == pytest.approx(1 - 1 / 1.5, rel=1e-6)
    R, psi = 0.7, 1e-4
    assert closed_form_p(g * R, g, psi) == pytest.approx(psi / (g * (1 - R)), rel=1e-3)


def test_p_obs_against_birth_death_monte_carlo():
    """One infection at time 0, birth gamma R, death gamma, sampling psi, horizon 6 weeks."""
    rng = np.random.default_rng(0)
    g, R, psi, H = 2.0, 1.1, 0.3, 6.0
    n, hits = 6000, 0
    for _ in range(n):
        t, I = 0.0, 1
        while I > 0:
            if I > 400:      # sampled with probability ~1 from here
                hits += 1
                break
            tot = I * (g * R + g + psi)
            t += rng.exponential(1 / tot)
            if t > H:
                break
            u = rng.random() * (g * R + g + psi)
            if u < g * R:
                I += 1
            elif u < g * R + g:
                I -= 1
            else:
                hits += 1
                break
    p_mc = hits / n
    b = torch.full((1, 6), g * R, dtype=F64)
    p = sir.riccati_p_obs(b, g, torch.full((1, 6), psi, dtype=F64))[0, 0].item()
    assert abs(p - p_mc) < 3 * math.sqrt(p * (1 - p) / n)


def test_log_phi_is_the_week_integral():
    r = torch.tensor([-3.0, -1e-8, 0.0, 1e-8, 0.7], dtype=F64)
    d = torch.tensor([0.3, 1.0, 1.0, 0.5, 1.0], dtype=F64)
    got = sir._log_phi(r, d).exp()
    want = torch.where(r.abs() < 1e-12, d, torch.expm1(r * d) / r)
    assert torch.allclose(got, want, rtol=1e-9)


def _toy_inputs():
    """0 root (founder) -> 1 leaf; 0 -> 2 internal -> 3 leaf. T = 20 weeks."""
    T = 20
    parent = np.array([-1, 0, 0, 2])
    U = np.array([0.0, 10.5, 4.3, 9.2])
    Y = np.zeros((4, T))
    Y[0, :] = 3
    Y[1, 10] = 2
    Y[1, 12] = 1
    Y[2, 4] = 1
    Y[2, 6] = 2
    Y[3, 9] = 1
    X = sp.csr_matrix(np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float))
    hap = np.array([[0], [1], [0], [1]], dtype=np.uint8)
    P = fp.Pools(hap)
    rng = np.random.default_rng(3)
    x = rng.dirichlet([1, 1], size=T).T
    return sir.SIRInputs(parent=parent, U=U, counts=sp.csr_matrix(Y), n_week=Y.sum(0), X=X,
                         logq=np.log([1.0, 0.01, 0.02, 0.03]), pools=P,
                         C_land=fp.decayed_cumulative(x, 0.05), x_land=x)


def _brute_leaf_ll(m, g, last, steps=4000):
    r = last["r"][g].detach().cpu().numpy()
    p = last["p"][g].detach().cpu().numpy()
    psi = last["psi"].detach().cpu().numpy()
    tau = last["tau"].detach().cpu().numpy()
    mu = last["mu"].item()
    T = m.T
    par = m.inp.parent[g]
    Ipar = last["Ib_trk"][m.row_of[par]].detach().cpu().numpy()
    lo, U = tau[par], m.U_np[g]
    y = m.inp.counts.toarray()[g]
    q = math.exp(m.inp.logq[g])
    H = mu * q * 0.5 * (p[:T] + p[1:]) * Ipar
    Lam = np.concatenate([[0.0], np.cumsum(H)])[:T]
    lls = []
    for k in range(int(math.floor(lo)), int(math.floor(U)) + 1):
        start, end = max(k, lo), min(k + 1, U)
        tk = 0.5 * (start + end)
        fk = tk - k
        A = 1.0 / (p[k] * (1 - fk) + p[k + 1] * fk + 1.0 / m.A_max)
        Ibar = np.zeros(T)
        logI = math.log(A)
        for t in range(k, T):          # integrate the piecewise-exponential curve numerically
            a0 = tk if t == k else float(t)
            us = a0 + (np.arange(steps) + 0.5) * (t + 1 - a0) / steps
            Ibar[t] = np.exp(logI + r[t] * (us - a0)).sum() * (t + 1 - a0) / steps
            logI += r[t] * (t + 1 - a0)
        mlam = psi * Ibar
        pois = (np.where(y > 0, y * np.log(np.maximum(mlam, 1e-300)), 0) - mlam).sum() \
            - sum(math.lgamma(v + 1) for v in y)
        fracU = (end - start) / (k + 1 - max(k, lo))
        mass = math.exp(-Lam[k]) * (-math.expm1(-H[k] * fracU))
        lls.append(math.log(mass) + pois)
    lls = np.array(lls)
    return lls.max() + math.log(np.exp(lls - lls.max()).sum())


def test_leaf_marginal_matches_brute_force():
    inp = _toy_inputs()
    m = sir.SIRModel(inp, device="cpu", founder_weeks=2, I_star=50.0)
    with torch.no_grad():
        m.b.copy_(torch.tensor([0.05, -0.1], dtype=F64))
        m.a.copy_(torch.linspace(-0.1, 0.1, m.T, dtype=F64))
        m.log_mu.fill_(math.log(0.5))
        m.z.fill_(0.3)
        m()                       # one pass so the carried buffers are non-trivial
        m()
    assert list(m.M_idx) == [1, 3] and list(m.N_idx) == [2]
    last = m._last
    for j, g in enumerate(m.M_idx):
        model_ll = last["ll_leaf_g"][j].item() - torch.lgamma(m.Y_leaf[j] + 1).sum().item()
        assert model_ll == pytest.approx(_brute_leaf_ll(m, g, last), abs=2e-3)


def test_tracked_curve_is_continuous_in_tau_across_week_boundaries():
    inp = _toy_inputs()
    m = sir.SIRModel(inp, device="cpu", founder_weeks=2, I_star=50.0)
    lo, U = 0.0, m.U_np[2]
    tot = []
    for target in (2.0 - 1e-7, 2.0 + 1e-7):
        fr = (target - lo) / (U - lo)
        with torch.no_grad():
            m.z.fill_(math.log(fr / (1 - fr)))
            m(update_buffers=False)
        tot.append(m._last["Ib_trk"][m.row_of[2]].sum().item())
    assert tot[0] == pytest.approx(tot[1], rel=1e-4)


def test_gradients_are_finite():
    inp = _toy_inputs()
    m = sir.SIRModel(inp, device="cpu", founder_weeks=2, I_star=50.0)
    loss, _ = m()
    loss.backward()
    for n, p in m.named_parameters():
        assert torch.isfinite(p.grad).all(), n


def test_pools_and_distance():
    hap = np.array([[1, 2, 3], [1, 2, 3], [1, 5, 3], [4, 5, 6]], dtype=np.uint8)
    P = fp.Pools(hap)
    assert P.P == 3
    assert P.pool_of[0] == P.pool_of[1] != P.pool_of[2]
    w = torch.tensor([0.5, 1.0, 2.0], dtype=F64)
    d = P.distance(w).numpy()
    H = P.hap
    want = ((H[:, None, :] != H[None, :, :]) * w.numpy()).sum(-1)
    assert np.allclose(d, want) and np.allclose(d, d.T)


def test_site_matrix_follows_mutations():
    parent = np.array([-1, 0, 1, 0])
    pos = np.array([-1, 2, 0, 2])
    to = np.array(["", "K", "M", "R"])
    M = fp.site_matrix(parent, pos, to, "ACDE", sites=[0, 2])
    assert [bytes(r).decode() for r in M] == ["AD", "AK", "MK", "AR"]


def test_simulator_and_inputs():
    s = simulate_sir(L=20, T_burn=10, T=30, I_star=2000, n_base=40, seed=2)
    inp = sim_inputs(s, s["truth"]["esc"])
    G = len(inp.parent)
    assert (inp.parent[1:] < np.arange(1, G)).all()
    assert inp.counts.shape == (G, 30)
    assert np.allclose(np.asarray(inp.counts.sum(0)).ravel(), inp.n_week)
    first = np.full(G, np.inf)
    C = inp.counts.tocoo()
    np.minimum.at(first, C.row, C.col.astype(float))
    assert (inp.U <= first + 1 + 1e-9).all()


def test_landscape_refresh_with_alpha_zero_reproduces_plug_in():
    s = simulate_sir(L=20, T_burn=10, T=30, I_star=2000, n_base=40, seed=2)
    inp = sim_inputs(s, s["truth"]["esc"])
    m = sir.SIRModel(inp, device="cpu", I_star=2000)
    C0 = m.C_land.clone()
    m.refresh_landscape(0.0)
    assert torch.allclose(m.C_land, C0)


def test_learned_omega_landscape_matches_fixed_at_same_omega():
    s = simulate_sir(L=20, T_burn=10, T=30, I_star=2000, n_base=40, seed=2)
    inp = sim_inputs(s, s["truth"]["esc"])
    fixed = sir.SIRModel(inp, device="cpu", I_star=2000)
    learned = sir.SIRModel(inp, device="cpu", I_star=2000, learn_omega=True)
    assert torch.allclose(learned.landscape(), fixed.C_land, rtol=1e-9, atol=1e-12)
