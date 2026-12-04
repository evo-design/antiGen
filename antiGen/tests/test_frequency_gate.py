"""The phase-2 gate's two computations agree on a small case (NOTES s202).

The full comparison is `python -m antiGen.frequency.gate`; this pins that the hybrid
(GW grid + logit-Gaussian bulk) tracks the exact WF forward algorithm on a lineage that
passes through both regimes, including the shape of the likelihood in tau.
"""
import numpy as np
import pytest
import torch

from antiGen.frequency import gate


def test_hybrid_tracks_exact_on_a_sweep():
    n = gate.default_sampling(T=80)
    d = gate.simulate(800, 0.04, 6, n, rng=np.random.default_rng(11), min_seen=50)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    le, me = gate.exact_loglik(d, d.s, d.N, d.tau, device=dev, return_filter=True)
    lh, mh = gate.hybrid_loglik(d, d.s, d.N, d.tau, n_star=60, return_filter=True)
    assert abs(lh - le) < 1.0
    assert np.nanmax(np.abs(me - mh)) < 0.02
    first = int(np.flatnonzero(d.y)[0])
    taus = np.arange(0, first + 1)
    ex = np.array([gate.exact_loglik(d, d.s, d.N, t, device=dev) for t in taus])
    hy = np.array([gate.hybrid_loglik(d, d.s, d.N, t, n_star=60) for t in taus])
    assert gate._shape_error(taus, ex, hy, within=8) < 0.1


def test_mutant_seen_before_introduction_is_impossible():
    n = gate.default_sampling(T=30)
    d = gate.simulate(200, 0.0, 5, n, rng=np.random.default_rng(1), min_seen=1)
    first = int(np.flatnonzero(d.y)[0])
    assert gate.hybrid_loglik(d, 0.0, 200, first + 1) == -np.inf
    assert gate.exact_loglik(d, 0.0, 200, first + 1, device="cpu") == -np.inf
