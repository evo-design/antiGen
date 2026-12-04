"""eval.py's two metrics on a common candidate pool (NOTES s68).

`compute_hit_rate` has taken a `pool_mask` since s51 and `list_macro.py` has passed one
since; `eval.py` -- the script behind Figure 2 and `sc2_results` -- did not, so its
"top 10%" was 10% of each rung's OWN emission set. These tests pin the three properties
that change costs nothing and the one place it bites:

  * a rung that scores every cell is UNMOVED -- the common pool must not perturb the
    numbers of the models the figure is actually about;
  * a rung that scores only part of the range now selects the same NUMBER of cells as
    its rivals instead of a proportionally smaller set;
  * a variant's score mask narrows the POOL rather than being written into the scores,
    which is the same thing for n_valid and not the same thing for a filled cell;
  * at 20 letters the gap/stop masks are no-ops, where indexing them with a `None`
    column index silently wiped the whole tensor.
"""
import pytest
import torch
from torch import nn

from antiGen.eval_utils import (build_special_mask, evaluate_full,
                                real_substitution_mask, variant_hit_rates)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
E20 = len(AA20)
R = 10
B = 6


class _Fixed(nn.Module):
    """A model whose logits are a fixed (R, E) map, so the metric is all that varies."""

    def __init__(self, score_map):
        super().__init__()
        self.register_buffer("map", score_map)

    def forward(self, aa_batch):
        return self.map.unsqueeze(0).expand(aa_batch.shape[0], -1, -1).clone()


def _batch(seed=0, n_targets=8):
    g = torch.Generator().manual_seed(seed)
    aa = torch.randint(0, E20, (B, R), generator=g)
    target = torch.zeros(B, R, E20)
    for _ in range(n_targets):
        b = int(torch.randint(0, B, (1,), generator=g))
        r = int(torch.randint(0, R, (1,), generator=g))
        e = int(torch.randint(0, E20, (1,), generator=g))
        if e != int(aa[b, r]):
            target[b, r, e] = 1.0
    return aa, target


def _map(seed, nan_rows=()):
    g = torch.Generator().manual_seed(seed)
    m = torch.randn(R, E20, generator=g)
    for r in nan_rows:
        m[r, :] = float('nan')
    return m


def _run(score_map, variants, common_pool, n_buckets=10):
    aa, target = _batch()
    out = evaluate_full(
        _Fixed(score_map), [(aa, target)], torch.device("cpu"),
        variants=variants, baselines=[], n_buckets=n_buckets,
        eval_range=list(range(R)), common_pool=common_pool, alphabet=AA20)
    return {label: out[label][1] for label, _ in variants}


FULL_POOL = real_substitution_mask(R, AA20)


def test_at_20_letters_the_pool_is_every_cell():
    assert FULL_POOL.shape == (R, E20)
    assert int(FULL_POOL.sum()) == R * E20


@pytest.mark.parametrize("mask", [None, "seen", "tuple"])
def test_a_fully_scoring_rung_is_unmoved_by_the_pool(mask):
    """The gate that matters for the figure: every trained rung scores every cell, so
    switching the convention must not move its curve by a float."""
    g = torch.Generator().manual_seed(7)
    seen = torch.rand(R, E20, generator=g) > 0.6
    sm = {None: None, "seen": seen, "tuple": (seen, seen)}[mask]
    legacy = _run(_map(3), [("v", sm)], common_pool=None)
    pooled = _run(_map(3), [("v", sm)], common_pool=FULL_POOL)
    assert legacy["v"] == pytest.approx(pooled["v"], abs=1e-12)


def test_a_partially_covering_map_selected_fewer_cells_before_and_does_not_now():
    """Three positions unscored. Under the old convention that map's top decile was
    30% smaller than a full map's; under the pool both select q * (|pool| - 1)."""
    full, partial = _map(3), _map(3, nan_rows=(0, 1, 2))
    aa, _ = _batch()

    # n_valid is not returned, so read it off the one quantity it sets: give every
    # cell a target and the hit rate becomes (cells selected) / (cells targeted).
    target = torch.ones(B, R, E20)
    target.scatter_(2, aa.unsqueeze(-1), 0.0)

    def selected(score_map, pool):
        out = evaluate_full(_Fixed(score_map), [(aa, target)], torch.device("cpu"),
                            variants=[("v", None)], baselines=[], n_buckets=10,
                            eval_range=list(range(R)), common_pool=pool, alphabet=AA20)
        return out["v"][1][0]          # q = 0.1

    legacy_full, legacy_part = selected(full, None), selected(partial, None)
    pooled_full, pooled_part = selected(full, FULL_POOL), selected(partial, FULL_POOL)

    # Every non-wild-type cell is a target here, so the hit rate IS the selected
    # fraction. Legacy: 190 candidates against 133, so 19 cells selected against 14
    # (the top-q count is rounded up to the boundary cell, which is why it is not
    # exactly 0.7). Pooled: 19 for both, because the pool is the same 190 cells.
    assert legacy_part < legacy_full
    assert 0.6 < legacy_part / legacy_full < 0.8
    assert pooled_full == pytest.approx(legacy_full, abs=1e-12)
    assert pooled_part == pytest.approx(pooled_full, abs=1e-12)


def test_the_unscored_cells_are_in_the_pool_but_never_credited():
    """Ranked last is not dropped: the partial map keeps a full-size top decile and
    still catches nothing at the positions it declined to score."""
    partial = _map(3, nan_rows=(0, 1, 2))
    aa, _ = _batch()
    target = torch.zeros(B, R, E20)
    target[:, 0, 5] = 1.0                       # every target inside the dead rows
    out = evaluate_full(_Fixed(partial), [(aa, target)], torch.device("cpu"),
                        variants=[("v", None)], baselines=[], n_buckets=10,
                        eval_range=list(range(R)), common_pool=FULL_POOL, alphabet=AA20)
    assert out["v"][1][0] == pytest.approx(0.0)


def test_variant_hit_rates_denominator_is_model_independent_under_a_pool():
    """The precision row's n_valid IS its denominator, so a map that declines part of
    the range used to be scored against a smaller top decile -- and could catch fewer
    emerged cells than a rival while reporting the higher number."""
    wt = torch.ones(R, E20, dtype=torch.bool)
    wt[:, 0] = False                            # one wild-type column, as the root gives
    pool = FULL_POOL & wt
    emerged = torch.zeros(R, E20)
    emerged[5:, :] = 500.0                      # everything in the second half emerged

    full, partial = _map(11), _map(11, nan_rows=(0, 1, 2))
    kw = dict(threshold_count=100, quantiles=(0.1, 0.25))

    legacy = {n: variant_hit_rates(m, wt, [emerged], **kw)
              for n, m in (("full", full), ("partial", partial))}
    pooled = {n: variant_hit_rates(m, wt, [emerged], pool_mask=pool, **kw)
              for n, m in (("full", full), ("partial", partial))}

    # The full map is unmoved; the partial one is not, and that is the fix.
    assert pooled["full"][0.1] == pytest.approx(legacy["full"][0.1], abs=1e-12)
    assert pooled["partial"][0.1] != pytest.approx(legacy["partial"][0.1], abs=1e-9)
    # Under the pool the partial map pays for its missing third: the cells it cannot
    # score occupy top-decile slots it is never credited for, so it cannot exceed the
    # share of the pool it actually measures.
    assert pooled["partial"][0.1][0] <= 0.7 + 1e-9


def test_a_fully_scoring_map_is_unmoved_on_the_precision_row():
    wt = torch.ones(R, E20, dtype=torch.bool)
    wt[:, 0] = False
    emerged = torch.zeros(R, E20)
    emerged[:, 3:7] = 500.0
    m = _map(13)
    legacy = variant_hit_rates(m, wt, [emerged], quantiles=(0.1, 0.5))
    pooled = variant_hit_rates(m, wt, [emerged], quantiles=(0.1, 0.5),
                               pool_mask=FULL_POOL & wt)
    for q in (0.1, 0.5):
        assert pooled[q] == pytest.approx(legacy[q], abs=1e-12)


def test_the_20_letter_gap_stop_masks_are_no_ops_not_wipes():
    """`special_mask[:, None] = True` does not raise -- it assigns the WHOLE tensor.
    Every `*_nogapstop*` emergence row was built that way before s68."""
    special = build_special_mask(R, E20, None, None)
    assert not special.any()

    wt = torch.ones(R, E20, dtype=torch.bool)
    wt[:, 0] = False
    assert torch.equal(wt & ~special, wt)       # the form eval.py uses now

    wiped = wt.clone()
    wiped[:, None] = False                      # the form it used before
    assert not wiped.any()


@pytest.mark.parametrize("q", [0.05, 0.1, 0.25, 0.5, 0.9])
def test_a_fully_scoring_map_is_unmoved_on_the_precision_row_at_every_q(q):
    wt = torch.ones(R, E20, dtype=torch.bool)
    wt[:, 0] = False
    emerged = torch.zeros(R, E20)
    emerged[:, 3:9] = 500.0
    m = _map(5)
    assert (variant_hit_rates(m, wt, [emerged], quantiles=(q,),
                              pool_mask=FULL_POOL & wt)[q]
            == pytest.approx(variant_hit_rates(m, wt, [emerged],
                                               quantiles=(q,))[q], abs=1e-12))


def test_a_blind_map_goes_deeper_into_its_own_ranking_and_then_pays():
    """Two regimes, and the second is the one the filled cells are for. The map
    scores 7 of 10 rows, so 70% of the pool.

    q below 0.7: its top-q is the same SIZE as a full map's, which means it reaches
    further down its own (shorter) ranking than it used to -- the published
    convention handed it a top-q that was 30% smaller.

    q above 0.7: the boundary crosses into the filled block, so cells it never
    scored occupy top-q slots it can never be credited for and the precision is
    capped below 1 however good the cells it did score are."""
    wt = torch.ones(R, E20, dtype=torch.bool)
    wt[:, 0] = False
    pool = FULL_POOL & wt
    everything = torch.full((R, E20), 500.0)    # every cell counts as emerged
    blind = _map(5, nan_rows=(0, 1, 2))

    shallow = variant_hit_rates(blind, wt, [everything], quantiles=(0.1,),
                                pool_mask=pool)[0.1][0]
    deep = variant_hit_rates(blind, wt, [everything], quantiles=(0.9,),
                             pool_mask=pool)[0.9][0]
    assert shallow == pytest.approx(1.0)        # 19 of 190 slots, all real
    assert deep < 0.85                          # 171 slots, only ~133 scorable
    # and the full map is not capped at either q
    full = _map(5)
    assert variant_hit_rates(full, wt, [everything], quantiles=(0.9,),
                             pool_mask=pool)[0.9][0] == pytest.approx(1.0)


def test_the_score_sink_sees_the_cache_contract(tmp_path):
    """`--dump-scores` exists so the ensemble rules can be scored on the recall panels
    without re-running the member forward passes, which only works if the cached map
    is what `score_cache` says it is: the model's gap/stop mask applied, the query's
    own residue still present, batch offsets naming the right queries."""
    from antiGen import score_cache as sc

    score_map = _map(21)
    aa, target = _batch()
    # two batches, so an offset that is always zero would be caught
    loader = [(aa[:4], target[:4]), (aa[4:], target[4:])]
    w = sc.MapWriter(str(tmp_path), "m", B, R, E20)
    evaluate_full(_Fixed(score_map), loader, torch.device("cpu"),
                  variants=[("v", None)], baselines=[], n_buckets=10,
                  eval_range=list(range(R)), common_pool=FULL_POOL, alphabet=AA20,
                  score_sink=w.write_batch)
    w.close()

    arr, _n_neginf = sc.load_map(str(tmp_path), "m", mmap=False)
    got = torch.from_numpy(arr)
    assert got.shape == (B, R, E20)
    for b in range(B):
        assert torch.equal(got[b], score_map)          # every query, not just the first
    # the wild-type cell is still present -- masking it is the metric's job
    for b in range(B):
        for r in range(R):
            assert torch.isfinite(got[b, r, aa[b, r]])


def test_the_sink_does_not_change_the_metric(tmp_path):
    from antiGen import score_cache as sc
    aa, target = _batch()
    loader = [(aa, target)]
    quiet = evaluate_full(_Fixed(_map(21)), loader, torch.device("cpu"),
                          variants=[("v", None)], baselines=[], n_buckets=10,
                          eval_range=list(range(R)), common_pool=FULL_POOL,
                          alphabet=AA20)["v"][1]
    w = sc.MapWriter(str(tmp_path), "m", B, R, E20)
    loud = evaluate_full(_Fixed(_map(21)), loader, torch.device("cpu"),
                         variants=[("v", None)], baselines=[], n_buckets=10,
                         eval_range=list(range(R)), common_pool=FULL_POOL,
                         alphabet=AA20, score_sink=w.write_batch)["v"][1]
    w.close()
    assert quiet == pytest.approx(loud, abs=0.0)
