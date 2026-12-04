"""Simulation check of the survivorship corrections (antiGen NOTES s224).

Simulate the individual-level process (neutral birth-death, b = d = gamma, HA1 mutation with
probability mu per transmission split over M substitution types with probabilities p_j,
infinite sites), sample n_seq sequences a week, then keep only what an analysis would see:
genotypes with a sequence, plus their unsampled ancestors as latent genotypes. Fit the
birth-death model with and without unobserved-mutant pools and compare mu, N with the truth.
args: seed; env MU (0.02), N (2e4), POOLS (both | 1 | 0), FOUNDERS (true | first8), NSEQ (300), COX (0)
"""
import os, sys, json
import numpy as np, scipy.sparse as sp, torch
from antiGen.frequency import mlr, branching as br

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
E = os.environ.get
MU, N0 = float(E("MU", "0.02")), float(E("N", "2e4"))
GAMMA, T, SUB, M, F, NSEQ = 7.0 / 3.0, 44, 7, 2000, 20, int(E("NSEQ", "300"))
rng = np.random.default_rng(seed)
p = np.exp(rng.normal(0, 1.2, M)); p /= p.sum()
FINITE = E("SITES", "finite") == "finite"
# founders
n = list(rng.multinomial(int(N0), rng.dirichlet(np.ones(F))).astype(float))
par, qe = [-1] * F, [np.nan] * F
child = {}                              # finite sites: (parent, substitution type) -> genotype
Y, Nstart, Ntot = [], [], []            # weekly samples; true counts at each week's start; totals at its end
for t in range(T):
    Nstart.append(np.asarray(n, float))
    for _ in range(SUB):
        na = np.asarray(n, float)
        alive = np.flatnonzero(na > 0)
        lam = GAMMA * na[alive] / SUB
        births = rng.poisson(lam)
        mut = rng.binomial(births, MU)
        deaths = np.minimum(rng.poisson(lam), na[alive] + births - mut)
        na[alive] += births - mut - deaths
        n = list(na)
        src = np.repeat(alive, mut)
        for g, j in zip(src, rng.choice(M, size=len(src), p=p)):
            key = (int(g), int(j))
            if FINITE and key in child:
                n[child[key]] += 1.0
            else:
                child[key] = len(n)
                n.append(1.0); par.append(int(g)); qe.append(float(p[j]))
    na = np.asarray(n, float)
    Ntot.append(na.sum())
    y = rng.multinomial(NSEQ, na / na.sum())
    Y.append({int(g): int(y[g]) for g in np.flatnonzero(y)})
G_all = len(n)
par = np.asarray(par); qe = np.asarray(qe)
seen = np.zeros(G_all, bool)
for d in Y:
    seen[list(d)] = True
keep = seen.copy()
if E("ALL") == "1":                     # every genotype that ever existed is a state (no pool needed)
    keep[:] = True
for g in np.flatnonzero(seen):          # add unsampled ancestors
    a = par[g]
    while a >= 0 and not keep[a]:
        keep[a] = True; a = par[a]
ids = np.flatnonzero(keep)
loc = -np.ones(G_all, int); loc[ids] = np.arange(len(ids))
Ym = np.zeros((T, len(ids)))
for t, d in enumerate(Y):
    for g, c in d.items():
        Ym[t, loc[g]] = c
pl = np.where(par[ids] >= 0, loc[np.maximum(par[ids], 0)], -1)
latent = ~seen[ids]
true_f = ids < F
first8 = Ym[:8].sum(0) > 0
founder = true_f if E("FOUNDERS", "true") == "true" else first8
inp = mlr.MLRInputs(gids=ids, Y=Ym, X=sp.csr_matrix((len(ids), 1)), feat_ids=np.zeros(1, int), fmask=np.zeros(1),
                    parent_local=pl, logq=np.full(len(ids), np.nan), t0=0)
lq = np.where(pl >= 0, np.log(np.where(np.isnan(qe[ids]), 1.0, qe[ids])), np.nan)
out = dict(sites=E("SITES", "finite"), all_states=E("ALL") == "1", oracle_par=E("ORACLE_PAR") == "1", oracle_psi=E("ORACLE_PSI") == "1", seed=seed, mu_true=MU, N_true=N0, G_sim=G_all, G_kept=len(ids), latent=int(latent.sum()),
           founders=E("FOUNDERS", "true"), n_founder=int(founder.sum()))
for pool in ((True, False) if E("POOLS", "both") == "both" else (E("POOLS") == "1",)):
    if E("MUFIX"):                      # profile: mu fixed at MUFIX x the truth
        pass
    m = br.BranchingModel(inp, lq, n0=N0 if E("FIXN") else N0 / 3, mu0=MU * float(E("MUFIX")) if E("MUFIX") else MU / 5, device="cuda", latent=latent, founder=founder,
                          pool=pool, n_alt2=None, fix=("log_mu2",) + (("log_scale",) if E("FIXN") else ()) + (("log_mu",) if E("MUFIX") else ()), cox=E("COX", "0") == "1", deplete=E("DEPLETE", "0") == "1")
    if E("ORACLE_PAR") == "1" or E("ORACLE_WHICH"):          # parents' true start-of-week counts drive the inflow
        O = np.stack([np.r_[x, np.zeros(G_all - len(x))] for x in Nstart])[:, ids]
        m.oracle_par = torch.as_tensor(O, dtype=torch.float64, device="cuda")
        if E("ORACLE_WHICH") in ("latent", "observed"):
            msk = latent if E("ORACLE_WHICH") == "latent" else ~latent
            m.oracle_mask = torch.as_tensor(msk, device="cuda")
    if E("ORACLE_PSI") == "1":          # the true sampling fraction
        m.oracle_psi = torch.as_tensor(NSEQ / np.asarray(Ntot), dtype=torch.float64, device="cuda")
    mlr.fit(m, ftol=1e-12)
    s = m.summary()
    out[f"pool{int(pool)}"] = dict(mu=s["mu"], N=s["N"], iota0_rel=s["iota0_rel"], nll=float(m.nll()))
print("RES", json.dumps(out), flush=True)

if E("DIAG") == "1":
    # filtered start-of-week parent means at the true mu and N, against the true counts, by parent
    # kind, weighted by the inflow they drive (coef_child x true parent count)
    with torch.no_grad():
        m.log_mu.fill_(np.log(MU)); m.log_scale.fill_(np.log(N0))
        O = torch.as_tensor(np.stack([np.r_[x, np.zeros(G_all - len(x))] for x in Nstart])[:, ids], device="cuda")
        f_ = m.fitness(); la, lb, k, th = m.initial_state(); kd = torch.full_like(f_, m.gamma)
        coef = m._coef(); P_ = m.par; hp = m.has_par > 0
        lat_par = torch.as_tensor(latent, device="cuda")[P_] & hp
        obs_par = ~torch.as_tensor(latent, device="cuda")[P_] & hp
        acc = {k_: [0.0, 0.0] for k_ in ("latent", "observed")}
        Yd = m.Y
        for t in range(T):
            b = m.gamma * torch.exp(f_)
            mean0 = torch.exp(lb) * k * th
            for name, sel in (("latent", lat_par), ("observed", obs_par)):
                acc[name][0] += float((coef * b[P_] * mean0[P_])[sel].sum())     # model inflow
                acc[name][1] += float((coef * b[P_] * O[t][P_])[sel].sum())      # true-parent inflow
            la, lb, k, th, mean = br.zig_predict(la, lb, k, th, m.b_self(b), kd, m._inflow(mean0, b))
            psi = Yd[t].sum() / mean.sum()
            _, la, lb, k, th = br.zig_update(la, lb, k, th, Yd[t], psi)
        print("DIAG", json.dumps({k_: dict(model=v[0], true=v[1], ratio=v[0] / v[1]) for k_, v in acc.items()}), flush=True)

if E("COVER") == "1":
    # calibration of the filtered start-of-week state (what drives the children's inflow) against
    # the true counts: PIT = P(N < true) + U P(N = true); coverage of the central 95% interval
    from scipy import stats
    O = np.stack([np.r_[x, np.zeros(G_all - len(x))] for x in Nstart])[:, ids]        # (T, G) true
    parent_np = m.par.cpu().numpy()[:m.G][(m.has_par.cpu().numpy()[:m.G] > 0)]
    has_child = np.zeros(m.G, bool); has_child[np.unique(parent_np)] = True
    def cover(tag):
        with torch.no_grad():
            f_ = m.fitness(); la, lb, k, th = m.initial_state(); kd = torch.full_like(f_, m.gamma)
            rows = []
            for t in range(T):
                pi0 = torch.exp(la)[:m.G].cpu().numpy(); kk = k[:m.G].cpu().numpy(); tt = th[:m.G].cpu().numpy()
                rows.append((pi0, kk, tt))
                b = m.gamma * torch.exp(f_)
                mean0 = torch.exp(lb) * k * th
                la, lb, k, th, mean = br.zig_predict(la, lb, k, th, m.b_self(b), kd, m._inflow(mean0, b))
                psi = m.Y[t].sum() / mean.sum()
                _, la, lb, k, th = br.zig_update(la, lb, k, th, m.Y[t], psi)
        u = np.random.default_rng(1).random(O.shape)
        PIT = np.zeros(O.shape)
        for t, (pi0, kk, tt) in enumerate(rows):
            tr = O[t]
            cdf = pi0 + (1 - pi0) * stats.gamma.cdf(tr, kk, scale=tt)
            PIT[t] = np.where(tr == 0, u[t] * pi0, cdf)
        res = {}
        fo_ = np.asarray(founder, bool)
        groups = (("latent parents", has_child & latent), ("sequenced parents, not founders", has_child & ~latent & ~fo_),
                  ("sequenced, no kept child", ~has_child & ~latent & ~fo_), ("founders", fo_))
        for name, sel in groups:
            for alive in (False, True):
                msk = np.zeros(O.shape, bool); msk[:, sel] = True
                if alive:
                    msk &= O > 0
                x = PIT[msk]
                key = name + (" (true N > 0)" if alive else "")
                res[key] = dict(n=int(msk.sum()), cover95=float(((x > 0.025) & (x < 0.975)).mean()),
                                above=float((x >= 0.975).mean()), below=float((x <= 0.025).mean()),
                                pit_quartiles=[float(v) for v in np.quantile(x, [0.25, 0.5, 0.75])])
        print("COVER", tag, json.dumps(res), flush=True)
    cover("fitted")
    with torch.no_grad():
        m.log_mu.fill_(np.log(MU)); m.log_scale.fill_(np.log(N0))
    cover("truth")
