"""Simulation-based calibration data for the regional model (antiGen NOTES s226): every
parameter is drawn from the prior the inference then uses, and the data from the individual-level
process (tau-leaping, 28 substeps a week). Priors tightened so that most draws give an analysable
data set; the pickle carries them (d["prior"]) and bd_reg_run.py passes them to RegModel.
  beta   regularized horseshoe: z ~ N(0,1), l ~ C+(0,1), tau ~ C+(0, tau0), slab
  u      u[r, 0] ~ N(0, s0^2), random walk with step sd s_u (no mean-fitness feedback)
  mu, nu log-normal
  psi    log psi[r, 0] ~ N(log 0.03, 0.4^2), random walk with step sd 0.1
  N0     founders: log N ~ N(log 80, 0.5^2) per (genotype, region), rounded, >= 1
  types  q_j proportional to exp(N(0, 1)) (given to the inference as known)
A draw is redrawn if the data are unusable: sequences outside [200, 6000] or more than 1500 kept
genotypes (conditions on the data alone, which leave the posterior unchanged), or the population
passing 2e5 (far past the sequence limit).
args: first replicate, number of replicates. Writes diag/sbc/rep_<i>.pkl"""
import sys, math, os, pickle
import numpy as np
from bd_reg import simulate_reg_tau
PRIOR = dict(tau0=0.05, slab=0.3, s_u=0.03, s0=0.05, mu_prior=(math.log(0.05), 0.3), nu_prior=(math.log(0.1), 0.3),
             s_psi=0.1, psi_level=(math.log(0.03), 0.4), n0_prior=(math.log(80.0), 0.5))
R, F, W, M = 3, 3, 16, 40
os.makedirs("diag/sbc", exist_ok=True)
i0, n = int(sys.argv[1]), int(sys.argv[2])
for i in range(i0, i0 + n):
    tries = 0
    while True:
        seed = 100000 + 1000 * i + tries
        g = np.random.default_rng(seed)
        P = PRIOR
        z = g.standard_normal(M); l = np.abs(g.standard_cauchy(M)); tau = P["tau0"] * abs(g.standard_cauchy())
        beta = tau * P["slab"] * l / np.sqrt(P["slab"] ** 2 + tau ** 2 * l ** 2) * z
        u = P["s0"] * g.standard_normal((R, 1)) + np.concatenate([np.zeros((R, 1)), np.cumsum(P["s_u"] * g.standard_normal((R, W - 1)), 1)], 1)
        mu = math.exp(P["mu_prior"][0] + P["mu_prior"][1] * g.standard_normal())
        nu = math.exp(P["nu_prior"][0] + P["nu_prior"][1] * g.standard_normal())
        n0 = np.maximum(1, np.round(np.exp(P["n0_prior"][0] + P["n0_prior"][1] * g.standard_normal((F, R)))))
        c = math.exp(P["psi_level"][0])
        d = simulate_reg_tau(R=R, F=F, M=M, W=W, mu=mu, nu=nu, psi=(c,) * R, s_psi=P["s_psi"], psi_sd=P["psi_level"][1],
                             seed=seed, regulate=False, beta=beta, u=u, n0=n0, n_max=2e5)
        tries += 1
        if d is None:
            continue
        Y = np.asarray(d["Y"])
        if 200 <= Y.sum() <= 6000 and Y.shape[0] <= 1500:
            break
    d["prior"] = dict(PRIOR); d["truth"]["tau"] = tau; d["truth"]["n0"] = n0; d["truth"]["z"] = z; d["truth"]["l"] = l
    pickle.dump(d, open(f"diag/sbc/rep_{i}.pkl", "wb"))
    print(f"rep {i}: tries {tries} genotypes {Y.shape[0]} seqs {int(Y.sum())} mu {mu:.3f} nu {nu:.3f} tau {tau:.3f} max|beta| {np.abs(beta).max():.2f} "
          f"u range {u.min():+.2f} {u.max():+.2f}", flush=True)
