"""The statistical next-mutation baselines of the manuscript (README §3) as mutation
kernels for the frequency forecast (NOTES s214).

Each is fitted on a cutoff's antiGen train corpus (the same data the per-cutoff antiGen
ensemble saw) and exposes the model interface, forward(aa_idx) -> (n, L, 20) logits, so
it drops in where the antiGen ensemble does (likelihood.AntigenRaw):

  sxs      S x S                 site_substitution: s_i * M[wt_i, a]
  sxs_mcm  S x S - MCM interp.   mcm_interpolation
  sxm      S x M                 where_times_which: s_i * B[wt_i, a] (B the fitted codon x
                                 BLOSUM62 mixture)
  sxm_mcm  S x M - MCM interp.   wxw_dirichlet
"""
from __future__ import annotations

NAMES = {"sxs": "S×S", "sxs_mcm": "S×S–MCM interp.", "sxm": "S×M", "sxm_mcm": "S×M–MCM interp."}


def train_corpus(date):
    return (f"/home/ivan.specht/antiGen-data-revised/output/h3n2-{date}/train/"
            f"examples_{date}_cur.txt")


def build(names, train_path, device="cuda", alphabet="ACDEFGHIKLMNPQRSTVWY", seed=0):
    """dict name -> model (eval mode) for the requested baselines, fitted on train_path."""
    from antiGen import datasets
    from antiGen.config import AlphabetConfig, ModelConfig, ModelType
    from antiGen.eval_utils import (CountedStatPredictor, WhereTimesWhichPredictor,
                                    fit_substitution_baseline, positional_marginal_counts,
                                    where_times_which_dirichlet)
    from antiGen.load import load_examples, require_train_corpus
    from antiGen.statistical_baselines import fit as cs_fit
    ex = load_examples(train_path, alphabet, datasets.default_variant("flu"))
    ex = [e for e in ex if e.is_training]
    require_train_corpus(ex, "fitting the kernel baselines")
    L, E = len(ex[0].aa_idx), len(alphabet)
    out = {}
    if {"sxs", "sxs_mcm"} & set(names):
        st = cs_fit(ex, L, E)
        cfg = ModelConfig(model_type=ModelType.SITE_SUBSTITUTION, seq_len=L,
                          alphabet=AlphabetConfig(amino_acids=alphabet))
        if "sxs" in names:
            out["sxs"] = CountedStatPredictor(cfg, st, "site_substitution").to(device)
        if "sxs_mcm" in names:
            out["sxs_mcm"] = CountedStatPredictor(cfg, st, "mcm_interpolation").to(device)
    if {"sxm", "sxm_mcm"} & set(names):
        sub = fit_substitution_baseline(ex, device, alphabet, seed=seed)
        if "sxm" in names:
            out["sxm"] = WhereTimesWhichPredictor(sub.config, positional_marginal_counts(ex, L, E),
                                                  sub).to(device)
        if "sxm_mcm" in names:
            out["sxm_mcm"] = where_times_which_dirichlet(sub, ex, L, E).to(device)
    for m in out.values():
        m.eval()
    return out
