"""Where does the log joint at the truth fall short of the chain's (antiGen NOTES s225)? Start at
the truth, run FFBS sweeps with mu and psi held at the truth, and compare the transition and
observation terms by kind of state. args: pickled simulation, sweeps"""
import sys, time, pickle
import numpy as np, torch
from bd_mcmc import Model, Sampler, PathFFBS, F64

d = pickle.load(open(sys.argv[1], "rb"))
sweeps = int(sys.argv[2]) if len(sys.argv) > 2 else 30
m = Model(d["par"], d["q"], d["is_pool"], d["founder"], d["Y"], device="cuda", D=int(d.get("D", 2)) if "D" in d else 2)
Nt = torch.as_tensor(d["N"], dtype=F64, device="cuda")
psi = torch.full((m.W,), d["psi"], dtype=F64, device="cuda")
smp = Sampler(m, Nt, d["mu"], psi, np.random.default_rng(1))
fb = PathFFBS(smp)
pool = torch.as_tensor(d["is_pool"], device="cuda"); lat = torch.as_tensor(d["latent"], device="cuda"); fo = m.founder
groups = {"pools": pool, "latent": lat, "founders": fo, "other genotypes": ~pool & ~lat & ~fo}
def parts(N):
    tr = m.trans(N, d["mu"]).sum(1); ob = m.obs(N, psi).sum(1)
    return {k: (float(tr[s].sum()), float(ob[s].sum())) for k, s in groups.items()}
p0 = parts(Nt)
t0 = time.time()
for it in range(sweeps):
    fb.sweep(kmax=1024); fb.sweep_binned(1024)
    if it % 10 == 9:
        print("sweep", it + 1, "logjoint", m.logjoint(smp.N, d["mu"], psi), f"{time.time() - t0:.0f}s", flush=True)
p1 = parts(smp.N)
print("logjoint truth", m.logjoint(Nt, d["mu"], psi))
for k in p0:
    print(f"  {k:16s} n={int(groups[k].sum()):6d} trans {p0[k][0]:12.1f} -> {p1[k][0]:12.1f}   obs {p0[k][1]:10.1f} -> {p1[k][1]:10.1f}", flush=True)
oc = m.obs_cols
print("pool total N (week ends), truth vs chain:", float(Nt[pool][:, oc].sum()), float(smp.N[pool][:, oc].sum()))
print("genotype total N, truth vs chain:", float(Nt[~pool][:, oc].sum()), float(smp.N[~pool][:, oc].sum()))
# per-pool: trans at truth minus chain, the largest gaps, with the pool's size
tr0 = m.trans(Nt, d["mu"]).sum(1); tr1 = m.trans(smp.N, d["mu"]).sum(1)
gap = (tr1 - tr0)[pool]
idx = torch.nonzero(pool).squeeze(1)
o = torch.argsort(gap, descending=True)[:8]
for i in o.tolist():
    s = int(idx[i])
    print(f"  pool {s}: gap {float(gap[i]):.1f}, true max N {float(Nt[s].max()):.0f}, chain max N {float(smp.N[s].max()):.0f}, parent true max {float(Nt[m.par[s]].max()):.0f}")
