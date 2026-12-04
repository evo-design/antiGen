"""Novel one-step genotypes from a mutation kernel (NOTES s210)."""
import numpy as np
import pytest
import torch

from antiGen.frequency import forecast as fc, kernel as kn, mlr

torch.set_num_threads(1)


def test_reach1_codon_distance_one():
    r = kn.reach1_matrix()
    a = {c: i for i, c in enumerate(kn.AAS)}
    assert r[a["W"], a["C"]]          # TGG -> TGT
    assert r[a["W"], a["R"]]          # TGG -> CGG
    assert not r[a["W"], a["A"]]      # TGG vs GCN: >= 2 changes
    assert not r.diagonal().any()


def test_candidate_mask_excludes_wild_type_reach_and_seen():
    seq = np.frombuffer(b"ACDW", np.uint8)[None, :]
    ok, cur = kn.candidate_mask(seq, sites=4)
    assert ok.shape == (1, 4, 20) and ok.sum() == 4 * 19
    assert not ok[0, 3, kn.AAS.index("W")]
    ok1, _ = kn.candidate_mask(seq, reach1=kn.reach1_matrix(), sites=4)
    assert not ok1[0, 3, kn.AAS.index("A")] and ok1[0, 3, kn.AAS.index("C")]
    seen = np.zeros((4, 20), bool)
    seen[3, kn.AAS.index("C")] = True
    ok2, _ = kn.candidate_mask(seq, seen=seen, sites=4)
    assert not ok2[0, 3, kn.AAS.index("C")] and ok2[0, 3, kn.AAS.index("R")]


@pytest.fixture(scope="module")
def fitted():
    s = mlr.simulate_mlr(G=40, F=30, T=30, n_week=100, seed=4)
    base = mlr.inputs_from_sim(s)
    Y = np.stack([base.Y * 0.5, base.Y * 0.5]).round()
    inp = mlr.RegionalInputs(gids=base.gids, Y=Y, X=base.X, feat_ids=base.feat_ids, fmask=base.fmask,
                             parent_local=base.parent_local, logq=base.logq, t0=0,
                             feature_names=[f"A{j}C" for j in range(base.X.shape[1])])
    m = mlr.RegionalMLR(inp, lam=3.0, kappa=1.0, delta_pen="ridge", device="cpu")
    mlr.fit(m)
    rng = np.random.default_rng(0)
    S = rng.choice(np.frombuffer(kn.AAS.encode(), np.uint8), size=(base.Y.shape[1] + 5, 12))
    return m, S


def _run(m, S, rho, s=0.5):
    P = 5
    parents = np.arange(P)
    lq = np.log(np.full((P, 12, 20), 1.0 / (12 * 19)))
    cur = kn.S_cur(S, m.inp.gids[parents], 12)
    lq[np.arange(P)[:, None], np.arange(12)[None, :], cur] = -np.inf
    clim = np.ones((2, 10))
    return kn.forecast_with_novel(m, S, (30, 40), clim, 30, s, parents, lq, rho, np.zeros((12, 20)))


def test_no_novel_mass_reproduces_the_base_forecast(fitted):
    m, S = fitted
    old, new = _run(m, S, -np.inf)
    base = fc.regional_forecast(m, (30, 40), np.ones((2, 10)), cutoff=30, s=0.5)
    for r in range(2):
        assert np.allclose(old[r].numpy(), base[r][1], atol=1e-12)
        assert float(new[r].sum()) == 0.0


def test_shares_with_novel_genotypes_sum_to_one_and_grow_with_rho(fitted):
    m, S = fitted
    tot = []
    for rho in (-3.0, 0.0):
        old, new = _run(m, S, rho)
        for r in range(2):
            assert float(old[r].sum() + new[r].sum()) == pytest.approx(1.0, abs=1e-10)
        tot.append(float(new[0].sum()))
    assert 0 < tot[0] < tot[1]
