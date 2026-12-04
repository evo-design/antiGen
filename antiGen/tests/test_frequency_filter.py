"""The K-genotype hybrid filter against an exact-WF SMC (NOTES s202).

A nested 5-genotype tree (0 -> 1 -> {3, 4}, 0 -> 2) through a sweep, an extinction and
a sparse sampling stretch: the hybrid log-likelihood is within SMC noise plus a small
margin of a 200k-particle bootstrap filter with exact multinomial transitions.
"""
import numpy as np
import pytest
import torch

from antiGen.frequency import filter as fl
from antiGen.frequency import gate


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the SMC reference runs on the GPU")
def test_hybrid_matches_smc_on_nested_tree():
    torch.set_num_threads(1)
    T = 104
    n = gate.default_sampling(T=T)
    parent = np.array([-1, 0, 0, 1, 1])
    f = np.array([0, 0.03, 0.01, 0.06, -0.01])
    tau = np.array([0, 5, 12, 30, 35])
    N = np.full(T, 2000)
    y, _ = fl.simulate(parent, f, tau, N, 2, n, np.random.default_rng(5), min_seen=3)
    spec = fl.Spec(parent, f, tau, N, 2, n, y)
    lh = fl.hybrid_loglik(spec)
    ls = [fl.smc_loglik(spec, particles=200_000, seed=s) for s in range(3)]
    assert abs(lh - np.mean(ls)) < 0.5 + 3 * np.std(ls)


def test_conditioned_simulator_sees_every_genotype():
    T = 80
    n = gate.default_sampling(T=T)
    parent = np.array([-1, 0, 1])
    f = np.array([0, 0.04, 0.08])
    tau = np.array([0, 5, 20])
    y, x = fl.simulate(parent, f, tau, np.full(T, 1000), 2, n, np.random.default_rng(0), min_seen=2)
    assert (y.sum(1) >= 2).all()
    assert np.allclose(x.sum(0), 1)
    assert (y[1, :5] == 0).all() and (y[2, :20] == 0).all()
