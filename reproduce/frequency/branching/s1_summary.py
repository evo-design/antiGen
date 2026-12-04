"""Stage 1 summary (antiGen NOTES s224): held-out 8 weeks, per sequence, birth-death model
against the MLR emissions at the same lam. "mean": sum y log E[share]; "prob": per-genotype
predictive log-likelihood of the held-out counts (higher is better for both)."""
import glob, json
import pandas as pd
pd.set_option("display.width", 220)
rows = [json.loads(l[4:]) for f in glob.glob("logs/s1_*_lam*.log") for l in open(f) if l.startswith("RES ")]
d = pd.DataFrame(rows)
M = ["mlr_multinomial", "mlr_negbin_5", "mlr_negbin_20", "mlr_dirmult_100", "mlr_dirmult_1000"]
B = ["bd_n0_10000", "bd_n0_1e+06"]
for score, pre in (("mean", ""), ("prob", "prob_")):
    for lam, g in d.groupby("lam"):
        g = g.set_index("cutoff").sort_index()
        cols = [pre + c for c in M + B]
        print(f"\n== {score} score, lam {lam:g} ({len(g)} cutoffs)")
        print(g[cols].round(3).to_string())
        print("mean", g[cols].mean().round(3).to_dict())
        best = g[[pre + c for c in M]].max(1)
        for b in B:
            x = g[pre + b]
            print(f"  {b}: vs multinomial {(x - g[pre + 'mlr_multinomial']).mean():+.3f} ({(x > g[pre + 'mlr_multinomial']).sum()}/{len(g)}); "
                  f"beats the best MLR emission at {(x > best).sum()}/{len(g)}")
g = d.set_index(["cutoff", "lam"])
print("\n== birth-death fits: the two starting sizes; obj = penalised objective (lower is better)")
print(pd.DataFrame({f"{k}": g[f"bd_n0_{n}_info"].map(lambda v: v[k]) for n in ("10000",) for k in ("N", "mu", "mu2", "iota0", "nnz", "nnz_mlr", "corr_beta", "sec")})
      .assign(obj_1e4=g.obj_bd_n0_10000, obj_1e6=g["obj_bd_n0_1e+06"]).round(4).to_string())
