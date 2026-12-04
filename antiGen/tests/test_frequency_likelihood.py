"""Tests for the K-step forecast log score (antiGen NOTES s212)."""
import itertools

import numpy as np
import pytest
import torch

from antiGen.frequency import likelihood as lk
from antiGen.frequency.kernel import AAS, HA1_LEN

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LET = np.frombuffer(AAS.encode(), np.uint8).copy()


def rand_seqs(n, L=HA1_LEN + 5, seed=0):
    rng = np.random.default_rng(seed)
    return torch.as_tensor(LET[rng.integers(0, 20, (n, L))], device=DEV)


class FakeTables:
    """Order-dependent toy kernel: logits depend on the current aa at each site and on the
    number of K residues in the sequence."""

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn(HA1_LEN, 20, 20, generator=g).to(DEV)
        self.V = torch.randn(HA1_LEN, 20, generator=g).to(DEV)
        self.B = 0.3 * torch.randn(HA1_LEN, 20, generator=g).to(DEV)

    def __call__(self, seqs):
        cur = lk.aa_index(seqs[:, :HA1_LEN])
        nK = (cur == AAS.index("K")).sum(1).float()
        logits = self.W[torch.arange(HA1_LEN, device=DEV)[None, :], cur] + self.V[None] * nK[:, None, None] * 0.2
        ok = torch.ones_like(logits, dtype=torch.bool)
        ok.scatter_(2, cur[:, :, None], False)
        logits = logits.masked_fill(~ok, -torch.inf)
        lq = torch.log_softmax(logits.reshape(len(seqs), -1), 1).reshape(logits.shape)
        bcur = torch.gather(self.B[None].expand(len(cur), -1, -1), 2, cur[:, :, None])
        dF = (self.B[None] - bcur) + 0.05 * nK[:, None, None]      # path-dependent part
        return lq, dF


def test_subset_dp_equals_brute_force_orderings():
    T = FakeTables()
    par = rand_seqs(3)
    rng = np.random.default_rng(1)
    d = 3
    g = torch.tensor([0, 1, 2], device=DEV)
    sites = torch.as_tensor(np.stack([np.sort(rng.choice(HA1_LEN, d, replace=False)) for _ in range(3)]), device=DEV)
    cur = lk.aa_index(par[:, :HA1_LEN]).gather(1, sites)
    aas = (cur + torch.as_tensor(rng.integers(1, 20, (3, d)), device=DEV)) % 20
    tr = lk.pair_transitions(par, {d: (g, sites, aas)}, T)
    tau = torch.tensor([0.0, 0.3, -0.7], dtype=torch.float64, device=DEV)
    got = lk.path_logW(*tr[d], tau)
    for p in range(3):
        acc = torch.full((3,), -torch.inf, dtype=torch.float64, device=DEV)
        for perm in itertools.permutations(range(d)):
            s = par[p:p + 1].clone()
            lw, F = 0.0, 0.0
            for k in perm:
                lq, dF = T(s)
                j, b = int(sites[p, k]), int(aas[p, k])
                lw += float(lq[0, j, b])
                F += float(dF[0, j, b])
                s[0, j] = int(LET[b])
            acc = torch.logaddexp(acc, lw + F * tau)
        torch.testing.assert_close(got[p], acc, rtol=1e-5, atol=1e-5)


def _one_step_universe(par, tables):
    """Every parent and every one-step child, as distinct HA1 haplotypes."""
    lq, _ = tables(par)
    rows = [par[:, :HA1_LEN]]
    for g in range(len(par)):
        ok = torch.isfinite(lq[g])
        j, b = torch.nonzero(ok, as_tuple=True)
        ch = par[g:g + 1, :HA1_LEN].expand(len(j), -1).clone()
        ch[torch.arange(len(j), device=DEV), j] = torch.as_tensor(LET, device=DEV)[b]
        rows.append(ch)
    return torch.unique(torch.cat(rows), dim=0)


@pytest.mark.parametrize("kernel", ["uniform", "uniform_nt1"])
def test_probabilities_sum_to_one_K1(kernel):
    from antiGen.frequency.kernel import reach1_matrix
    rng = np.random.default_rng(2)
    par = rand_seqs(3, seed=3)        # random parents: pairwise HA1 distance >> 2
    beta = rng.normal(0, 0.5, (HA1_LEN, 20))
    tab = lk.StepTables(kernel, beta, reach1=reach1_matrix(), device=DEV)
    tgt = _one_step_universe(par, tab)
    R, G, Tn = 2, 3, 4
    ec = torch.as_tensor(rng.normal(0, 1, (R, G)), device=DEV)
    f = torch.as_tensor(rng.normal(0, 1, G), device=DEV)
    tau = torch.linspace(0.1, 0.6, Tn, dtype=torch.float64, device=DEV)
    clim = torch.full((R, Tn), 1.0 / Tn, dtype=torch.float64, device=DEV)
    lq1, dF1 = tab(par)
    logE = torch.zeros(G, 2, Tn, dtype=torch.float64, device=DEV)
    logE[:, 1] = lk.depth1_exact(lq1, dF1, tau)
    dmin, h, g, d = lk.find_pairs(par[:, :HA1_LEN], tgt, K=1, max_par=8)
    assert int(dmin.max()) <= 1
    groups = lk.pair_substitutions(par[:, :HA1_LEN], tgt, h, g, d)
    lw = torch.zeros(len(h), Tn, dtype=torch.float64, device=DEV)
    for dd, (sel, gg, sites, aas) in groups.items():
        tr = lk.pair_transitions(par, {dd: (gg, sites, aas)}, tab)
        lw[sel] = lk.path_logW(*tr[dd], tau)
    for rho in (-3.0, 0.0, 1.0):
        lp = lk.season_logprob(ec, f, tau, clim, [0.4, 0.6], [0, 1], logE, h, g, d, lw, len(tgt), rho, K=1)
        assert torch.isfinite(lp).all()
        assert abs(float(torch.exp(lp).sum()) - 1.0) < 1e-6


def test_monte_carlo_normaliser_matches_exact_depth1():
    T = FakeTables(seed=4)
    par = rand_seqs(4, seed=5)
    tau = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64, device=DEV)
    gen = torch.Generator(device=DEV).manual_seed(0)
    owner, F = lk.sample_paths(par, [20000] * 4, 2, T, gen=gen)
    mc = lk.normaliser_logE(owner, F, 4, tau)
    lq1, dF1 = T(par)
    ex = lk.depth1_exact(lq1, dF1, tau)
    torch.testing.assert_close(mc[:, 0], torch.zeros_like(mc[:, 0]))
    torch.testing.assert_close(mc[:, 1, 0], torch.zeros(4, dtype=torch.float64, device=DEV), atol=1e-9, rtol=0)
    assert float((mc[:, 1] - ex).abs().max()) < 0.03
    assert torch.isfinite(mc).all()


def test_find_pairs_minimum_distance():
    par = rand_seqs(5, seed=6)[:, :HA1_LEN]
    tgt = par[[0, 3]].clone()
    tgt[0, 10] = LET[(lk.aa_index(tgt[0:1, 10:11])[0, 0] + 1) % 20]
    tgt[1, [5, 6]] = torch.as_tensor(LET[[(int(lk.aa_index(tgt[1:2, 5:6])) + 1) % 20,
                                          (int(lk.aa_index(tgt[1:2, 6:7])) + 1) % 20]], device=DEV)
    dmin, h, g, d = lk.find_pairs(par, tgt, K=4)
    assert dmin.tolist() == [1, 2]
    assert set(zip(h.tolist(), g.tolist(), d.tolist())) == {(0, 0, 1), (1, 3, 2)}


def test_clock_depth_weights():
    """NOTES s216: the clock table is (lam dt)^d / d!, zero novel weight at the cutoff, and
    a constant table d rho reproduces the scalar-rho score exactly."""
    import math
    import torch
    from antiGen.frequency import likelihood as lk
    dt = torch.tensor([0.0, 1.0, 10.0])
    w = lk.clock_logw(0.05, dt, 3)
    assert w.shape == (4, 3)
    assert torch.all(w[0] == 0) and torch.all(torch.isinf(w[1:, 0]))
    assert abs(float(w[2, 2]) - (2 * math.log(0.5) - math.log(2))) < 1e-12
    tab = lk.depth_logw(-0.7, 3, 5, "cpu")
    assert torch.allclose(tab[:, 0], torch.arange(4.0, dtype=torch.float64) * -0.7)
    g = torch.Generator().manual_seed(0)
    G, T, Q, K0 = 4, 5, 6, 3
    ec = torch.log_softmax(torch.randn(2, G, generator=g, dtype=torch.float64), 1)
    f = torch.randn(G, generator=g, dtype=torch.float64)
    tau = torch.linspace(0, 0.3, T, dtype=torch.float64)
    clim = torch.full((2, T), 1.0 / T, dtype=torch.float64)
    logE = torch.randn(G, K0 + 1, T, generator=g, dtype=torch.float64) * 0.1
    logE[:, 0] = 0
    ph = torch.tensor([0, 1, 2, 3, 4, 5]); pg = torch.tensor([0, 1, 2, 3, 0, 1]); pd = torch.tensor([0, 1, 2, 3, 1, 2])
    lw = torch.randn(Q, T, generator=g, dtype=torch.float64)
    lw[pd == 0] = 0
    a = lk.season_logprob(ec, f, tau, clim, [0.5, 0.5], [0, 1], logE, ph, pg, pd, lw, Q, -0.7, 3)
    b = lk.season_logprob(ec, f, tau, clim, [0.5, 0.5], [0, 1], logE, ph, pg, pd, lw, Q, tab, 3)
    assert torch.allclose(a, b)


def test_clock2_new_mass():
    """With no fitness spread (every E = 1), the depth-0 share is exp(-lam dt)."""
    import math
    import torch
    from antiGen.frequency import likelihood as lk
    dt = torch.tensor([0.0, 5.0, 30.0], dtype=torch.float64)
    w = lk.clock2_logw(0.03, -1.0, dt, 4)
    p0 = 1.0 / torch.exp(w).sum(0)
    assert torch.allclose(p0, torch.exp(-0.03 * dt), atol=1e-12)
    r = torch.exp(w[2, 2] - w[1, 2])
    assert abs(float(r) - math.exp(-1.0)) < 1e-12


def test_fixed_share_depth_weights():
    """NOTES s221: each parent's depth >= 1 mass is exactly pi(t) of its descendants."""
    import torch
    from antiGen.frequency import likelihood as lk
    g = torch.Generator().manual_seed(1)
    G, K, T = 5, 4, 6
    logE = torch.randn(G, K + 1, T, generator=g, dtype=torch.float64) * 0.5
    logE[:, 0] = 0
    pi = torch.linspace(0.05, 0.6, T, dtype=torch.float64)
    w = lk.fixed_share_logw(pi, -0.5, logE)
    m = torch.exp(w + logE)
    share_new = m[:, 1:].sum(1) / m.sum(1)
    assert torch.allclose(share_new, pi.expand(G, -1), atol=1e-12)
    r = m[:, 2] / m[:, 1] * torch.exp(logE[:, 1] - logE[:, 2])          # geometric profile, fitness removed
    assert torch.allclose(r, torch.full_like(r, float(torch.exp(torch.tensor(-0.5)))), atol=1e-12)


def test_calibrated_clock_recovers_rate():
    import datetime as dt
    import numpy as np
    from antiGen.frequency import newmass as nm
    rng = np.random.default_rng(0)
    p = nm.clock_share(0.02, 8.0)
    curves = [(rng.binomial(400, p).astype(float), np.full(52, 400.0)) for _ in range(40)]
    lam, delta = nm.fit_clock(curves)
    assert abs(lam - 0.02) < 0.002 and abs(delta - 8.0) < 1.5
    cs = nm.monthly_cutoffs(dt.date(2013, 1, 7), 300)
    assert cs[0] >= 52 and all(b > a for a, b in zip(cs, cs[1:]))
