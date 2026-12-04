"""Simulated data whose sequencing fractions are drawn from the inference model's prior
(antiGen NOTES s226): log psi[r, 0] ~ N(log psi_r, 0.5^2), random walk with step sd 0.1.
Writes diag/reg_gm_<name>.pkl. Same seeds as the constant-psi sets, so the counts are the same."""
import pickle, numpy as np
from bd_reg import simulate_reg_tau
for name, kw in (("strong_s7", dict(seed=7, eff=0.3, n_eff=8)), ("strong_s8", dict(seed=8, eff=0.3, n_eff=8)), ("mild_s3", dict(seed=3))):
    d = simulate_reg_tau(s_psi=0.1, psi_sd=0.5, **kw)
    tr = d["truth"]; b = np.asarray(tr["beta"])
    print(name, "genotypes", np.asarray(d["Y"]).shape[0], "seqs", int(np.asarray(d["Y"]).sum()), "beta", np.round(b[b != 0], 2),
          "psi first/last by region", np.round(tr["psi"][:, 0], 3), np.round(tr["psi"][:, -1], 3), flush=True)
    pickle.dump(d, open(f"diag/reg_gm_{name}.pkl", "wb"))
