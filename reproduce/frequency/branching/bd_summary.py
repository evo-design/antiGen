"""Table of bd_fit.py results by tag (antiGen NOTES s224). args: tags"""
import sys, json, glob, numpy as np
rows = {}
for f in sorted(glob.glob("logs/*.log")) + sorted(glob.glob("logs/*.rescore")):     # rescore records override
    for l in open(f):
        if l.startswith("RES "):
            r = json.loads(l[4:])
            if "tag" not in r: continue
            rows.setdefault(r["tag"], {})[r["cutoff"]] = r
base = {}
for t in rows:
    for c, r in rows[t].items():
        if "prob_mlr" in r:
            base[c] = r
tags = sys.argv[1:] or sorted(rows)
cut = sorted(base)
print("baselines over", len(cut), "cutoffs: prob mlr / dm100 / dm1000 =",
      *[round(np.mean([base[c][k] for c in cut]), 3) for k in ("prob_mlr", "prob_dm100", "prob_dm1000")],
      " mean mlr / dm100 =", *[round(np.mean([base[c][k] for c in cut]), 3) for k in ("mean_mlr", "mean_dm100")])
for t in tags:
    R = rows.get(t, {}); cs = [c for c in cut if c in R]
    if not cs: continue
    g = lambda k: np.array([R[c][k] if R[c].get(k) is not None else np.nan for c in cs], float)
    best = np.array([max(base[c]["prob_mlr"], base[c]["prob_dm100"], base[c]["prob_dm1000"]) for c in cs])
    pb, mb = g("prob_bd_obs"), g("mean_bd")
    print(f"{t:6s} n={len(cs):2d} prob_all {np.mean(g('prob_bd')):7.3f}  prob_obs {pb.mean():7.3f} (vs best MLR {np.mean(pb - best):+.3f}, wins {(pb > best).sum()}/{len(cs)})"
          f"  mean {mb.mean():7.3f} (vs mlr {np.mean(mb - np.array([base[c]['mean_mlr'] for c in cs])):+.3f})")
    for k in ("mu", "mu2", "mu_ha1_over_cal", "ha1_mass", "N", "tau0_weeks", "phi", "iota0_rel", "corr_beta_mlr", "nnz", "n_founders"):
        v = g(k)
        if np.isfinite(v).any():
            print(f"        {k:14s} median {np.nanmedian(v):.4g}  range [{np.nanmin(v):.3g}, {np.nanmax(v):.3g}]")
    print("        mu/mu_cal", np.round(g("mu") / g("mu_cal"), 2))
