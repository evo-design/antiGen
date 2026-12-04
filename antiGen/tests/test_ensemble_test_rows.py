"""The combination bars scored off the test-set cache (NOTES s68).

`ensemble_test_rows.py` is the only path by which a cached-map rule reaches
`sc2_results`' recall panels, and it reaches them through a different code path than
every rung beside it: a cache on disk rather than a forward pass in `evaluate_full`.
These tests pin the identity the whole thing rests on -- a one-member rule scores
exactly like its member, UNDER A POOL, through `compute_hit_rate` -- and then run the
script end to end over a synthetic cache so the query order, the CSV schema and the
`--verify-member` gate are exercised rather than reasoned about.
"""
import csv
import os
import runpy
import sys

import numpy as np
import pytest
import torch

from antiGen import ensemble_rules as er
from antiGen import score_cache as sc
from antiGen.eval_utils import (compute_hit_rate, real_substitution_mask,
                                real_wildtype_mask)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
E = len(AA20)
SEQ_LEN = 12
EVAL_RANGE = list(range(2, 10))          # 8 positions, so the range is not the whole
R = len(EVAL_RANGE)
N = 7
SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "experiments", "multitree", "ensemble_test_rows.py")


def _fixture(seed=0, nan_rows=()):
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(N, R, E, generator=g)
    for r in nan_rows:
        maps[:, r, :] = float('nan')
    return maps


def _aa(seed=5):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, E, (N, SEQ_LEN), generator=g)


def _targets(aa, seed=9, n=25):
    g = torch.Generator().manual_seed(seed)
    tgt = torch.zeros(N, SEQ_LEN, E)
    while tgt.sum() < n:
        q = int(torch.randint(0, N, (1,), generator=g))
        r = EVAL_RANGE[int(torch.randint(0, R, (1,), generator=g))]
        a = int(torch.randint(0, E, (1,), generator=g))
        if a != int(aa[q, r]):
            tgt[q, r, a] = 1.0
    return tgt


@pytest.mark.parametrize("nan_rows", [(), (0, 3)])
def test_one_member_is_still_a_no_op_under_a_pool(nan_rows):
    """`test_ensemble_rules.test_one_member_is_a_no_op` pins this without a pool. The
    gate in `ensemble_test_rows.py` relies on it WITH one, where a member's NaN cells
    are filled and ranked last instead of leaving the pool -- so the normalisation now
    runs over a different set than the metric's candidate pool and the identity has to
    be checked again rather than inherited."""
    x, aa = _fixture(1, nan_rows), _aa()
    tgt = _targets(aa)
    pool = real_substitution_mask(R, AA20)
    wt = real_wildtype_mask(aa[:, EVAL_RANGE], AA20)
    for q in (0.1, 0.5, 0.9):
        ref = compute_hit_rate(x.clone(), tgt, aa, q, eval_range=EVAL_RANGE,
                               pool_mask=pool, wt_pool_mask=wt)
        for norm in ("pctile", "logsoftmax", "zscore"):
            rule = er.Rule(norm=norm, pool="arith", nan="union_min", members=("m",))
            got = compute_hit_rate(er.apply({"m": x.clone()}, rule), tgt, aa, q,
                                   eval_range=EVAL_RANGE, pool_mask=pool,
                                   wt_pool_mask=wt)
            assert got[0] == pytest.approx(ref[0], abs=1e-9), (norm, q)
            assert got[1] == ref[1], (norm, q)


def _build_cache(d, members, maps_by_member, aa, tgt):
    sha1 = sc.query_sha1(aa[:, EVAL_RANGE])
    sc.write_query_manifest(str(d), dataset="sc2", variant="BA.2", seq_len=SEQ_LEN,
                            eval_range=EVAL_RANGE, list_specs=[], sha1=sha1,
                            n_queries=N, n_events=float(tgt.sum()))
    qi, po, al, ct = [], [], [], []
    for q in range(N):
        for r, a in (tgt[q, EVAL_RANGE, :] > 0).nonzero().tolist():
            qi.append(q); po.append(EVAL_RANGE[r]); al.append(a)
            ct.append(float(tgt[q, EVAL_RANGE[r], a]))
    sc.write_queries(str(d), aa.to(torch.int8).numpy(),
                     (np.array(qi), np.array(po), np.array(al),
                      np.array(ct, dtype=np.float32)))
    for m in members:
        w = sc.MapWriter(str(d), m, N, R, E)
        w.write_batch(0, maps_by_member[m].numpy())
        w.close(manifest_sha1=sha1)
    return sha1


def _write_root_counts(path, seen_positions):
    """A counts TSV in antiGen-data-revised's format; nonzero == seen in training."""
    with open(path, "w") as f:
        f.write("#sequences\t100\n")
        f.write(f"#sites\t{SEQ_LEN}\n")
        f.write("#site\t" + "\t".join(AA20) + "\n")
        for i in range(SEQ_LEN):
            row = [str(7 if i in seen_positions else 0)] * E
            f.write(f"{i + 1}\t" + "\t".join(row) + "\n")


def test_end_to_end_and_the_verify_gate(tmp_path, monkeypatch, capsys):
    members = ["mA", "mB"]
    aa = _aa()
    tgt = _targets(aa)
    maps = {"mA": _fixture(1), "mB": _fixture(2, nan_rows=(4,))}
    cache = tmp_path / "cache"
    _build_cache(cache, members, maps, aa, tgt)

    rules_path = tmp_path / "rules.json"
    import json
    rules_path.write_text(json.dumps([{"norm": "logsoftmax", "pool": "arith",
                                       "nan": "union_min", "members": members,
                                       "figure_label": "Mean of log-probs"}]))
    counts = tmp_path / "counts.tsv"
    _write_root_counts(counts, seen_positions={2, 3, 4})
    out = tmp_path / "out"
    out.mkdir()

    # The gate compares against eval.py's CSV, so write the row the gate must match,
    # computed the way evaluate_full computes it.
    pool = real_substitution_mask(R, AA20)
    wt = real_wildtype_mask(aa[:, EVAL_RANGE], AA20)
    n_mut = float(tgt[:, EVAL_RANGE, :].sum())
    row = []
    for i in range(9):
        h, _ = compute_hit_rate(maps["mA"].clone(), tgt, aa, (i + 1) / 10,
                                eval_range=EVAL_RANGE, pool_mask=pool, wt_pool_mask=wt)
        row.append(h / n_mut)
    with open(out / "quantile_hit_rates_all_all-models.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + [f"top_{(i + 1) * 10:.1f}%" for i in range(9)])
        w.writerow(["mA"] + [f"{v:.8f}" for v in row])

    monkeypatch.setattr(sys, "argv", [
        SCRIPT, "--maps-dir", str(cache), "--rules", str(rules_path),
        "--root-counts", str(counts), "--output-dir", str(out),
        "--alphabet", AA20, "--block", "3", "--device", "cpu",
        "--verify-member", "mA"])
    runpy.run_path(SCRIPT, run_name="__main__")
    printed = capsys.readouterr().out
    assert "[verify] mA" in printed
    assert "worst |delta| = " in printed

    # four recall CSVs, each holding the one drawn rule and NOT the probe
    for suffix in ("all", "unseen", "all_nogapstop", "unseen_nogapstop"):
        p = out / f"quantile_hit_rates_{suffix}_ensemble.csv"
        assert p.exists(), suffix
        rows = list(csv.reader(p.open()))
        assert rows[0][0] == "model" and len(rows[0]) == 10
        assert len(rows) == 2, f"{suffix}: expected exactly the one rule, got {rows[1:]}"
        assert rows[1][0].startswith("ens_")
        assert all(0.0 <= float(v) <= 1.0 for v in rows[1][1:])

    # at 20 letters nogapstop is the same question as its twin, and the two files agree
    for a, b in (("all", "all_nogapstop"), ("unseen", "unseen_nogapstop")):
        ra = list(csv.reader((out / f"quantile_hit_rates_{a}_ensemble.csv").open()))[1]
        rb = list(csv.reader((out / f"quantile_hit_rates_{b}_ensemble.csv").open()))[1]
        assert ra == rb, (a, b)

    # and the de novo cut is a different measurement from the unrestricted one
    r_all = list(csv.reader((out / "quantile_hit_rates_all_ensemble.csv").open()))[1]
    r_dn = list(csv.reader((out / "quantile_hit_rates_unseen_ensemble.csv").open()))[1]
    assert r_all != r_dn


def test_a_missing_member_is_named_rather_than_guessed(tmp_path, monkeypatch):
    aa = _aa()
    tgt = _targets(aa)
    cache = tmp_path / "cache"
    _build_cache(cache, ["mA"], {"mA": _fixture(1)}, aa, tgt)
    import json
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(json.dumps([{"norm": "logsoftmax", "pool": "arith",
                                       "nan": "union_min",
                                       "members": ["mA", "vs10Antigen_s0"]}]))
    counts = tmp_path / "counts.tsv"
    _write_root_counts(counts, seen_positions=set())
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(sys, "argv", [
        SCRIPT, "--maps-dir", str(cache), "--rules", str(rules_path),
        "--root-counts", str(counts), "--output-dir", str(out),
        "--alphabet", AA20, "--device", "cpu"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(SCRIPT, run_name="__main__")
    assert "vs10Antigen_s0" in str(e.value)
