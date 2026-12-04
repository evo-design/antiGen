"""Profile of the training objective and held-out score over mu (antiGen NOTES s224). args: tags in mu order, with k values: tag:k ..."""
import json, glob, sys, numpy as np
R = {}
for f in sorted(glob.glob("logs/*.log")) + sorted(glob.glob("logs/*.rescore")):
    for l in open(f):
        if l.startswith("RES "):
            r = json.loads(l[4:])
            if "tag" in r: R[(r["tag"], r["cutoff"])] = r
ks = [(a.split(":")[0], float(a.split(":")[1])) for a in sys.argv[1:]]
ref = [t for t, k in ks if k == 1][0]
cs = sorted({c for t, c in R if t == ref})
print("obj - obj(mu_cal):  " + "  ".join(f"{k:>8g}" for _, k in ks) + "  | prob_obs")
O, P = [], []
for c in cs:
    o = np.array([R[(t, c)]["obj"] if (t, c) in R else np.nan for t, _ in ks]); o = o - o[[k for _, k in ks].index(1)]
    p = np.array([R[(t, c)].get("prob_bd_obs", np.nan) if (t, c) in R else np.nan for t, _ in ks])
    O.append(o); P.append(p)
    print(c, "         ", "  ".join(f"{x:8.1f}" for x in o), "|", " ".join(f"{x:6.3f}" for x in p))
print("sum                ", "  ".join(f"{x:8.1f}" for x in np.nansum(O, 0)))
print("mean prob_obs", " ".join(f"{x:6.3f}" for x in np.nanmean(P, 0)))
for key in ("N", "tau0_weeks", "mu2"):
    print(f"{key} median", [f"{np.median([R[(t, c)][key] for c in cs if (t, c) in R]):.3g}" for t, _ in ks])
