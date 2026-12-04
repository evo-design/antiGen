"""antiGen.frequency.data on the antiGen-data toy example (NOTES s202).

The fixture is `antigen place --out-genotypes --out-tips --out-examples` on
antiGen-data/example/tree_late.json with every sequence before 2020-11-15. It pins:

  * a genotype with children has id == its EXAMPLE_ID, and its reconstructed sequence
    is the one the examples file wrote;
  * a homoplasy (Q21R arises twice, at genotypes 3 and 5) is one fitness feature;
  * backbone tips never reach the counts, and every placed sequence lands exactly once.
"""
from pathlib import Path

import numpy as np
import pytest

from antiGen.frequency import data as fd

TOY = Path(__file__).parent / "data" / "frequency_toy"


@pytest.fixture(scope="module")
def toy():
    return fd.load(TOY, origin="2020-01-06")


def _example_sequences(path):
    recs, lines = {}, open(path).read().split("\n")
    for i, line in enumerate(lines):
        if line.startswith("EXAMPLE_ID: "):
            eid = int(line.split()[1])
            j = lines.index("MUTATIONS_TO_CHILDREN:", i)
            recs[eid] = lines[j - 1]
    return recs


def test_example_ids_and_sequences(toy):
    ex = _example_sequences(TOY / "examples.txt")
    assert set(ex) == set(np.flatnonzero(toy.has_children))
    for eid, seq in ex.items():
        assert toy.sequence(eid) == seq


def test_parent_before_child_and_root(toy):
    assert toy.parent[0] == -1
    assert (toy.parent[1:] < np.arange(1, toy.G)).all()
    assert toy.root_seq == "MTEYKLVVVGAGGVGKSALTIQLIQ"


def test_homoplasy_shares_a_feature(toy):
    j = toy.feature_names.index("Q21R")
    has = set(toy.features[:, j].nonzero()[0])
    # Q21R at 3 and at 5, and everything below either (11 under 3; 6, 13, 14 under 5).
    assert {3, 5, 6, 11, 13, 14} == has


def test_features_match_sequences(toy):
    for g in range(toy.G):
        seq = toy.sequence(g)
        want = {f"{toy.root_seq[s]}{s}{a}" for s, a in enumerate(seq) if a != toy.root_seq[s]}
        got = {toy.feature_names[j] for j in toy.features[g].nonzero()[1]}
        assert got == want


def test_counts_exclude_backbone(toy):
    # 7 placed sequences; 8 backbone tips (two of them duplicates of placed strains).
    assert toy.counts.sum() == 7 == toy.n_week.sum()
    assert (toy.tips["how"] != "backbone").all()
    assert (np.asarray(toy.counts.sum(axis=1)).ravel() == toy.n_tips).all()


def test_subtree_first_bounds_children(toy):
    for g in range(1, toy.G):
        p = toy.parent[g]
        if not np.isnan(toy.subtree_first[g]):
            assert toy.subtree_first[p] <= toy.subtree_first[g]
