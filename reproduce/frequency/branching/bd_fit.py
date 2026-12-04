"""Birth-death-mutation-sampling model, one cutoff, one configuration (antiGen NOTES s224).

Fit on [c - 52, c - 8) (global pooled counts), score the held-out last 8 weeks:
  mean  sum y log E[share] per sequence;
  prob  per-genotype predictive log-likelihood of the held-out counts, per sequence.
MLR baselines at the same lam (multinomial, Dirichlet-multinomial phi 100 / 1000) are scored
the same way over the observed window genotypes (latent ancestors carry no counts).
args: month year
env: TAG, LAM (3), ANC (1: unsampled ancestors up to 3 steps as latent genotypes), PHI (none:
     Poisson sampling; a number: clustered sampling started there, fitted), SCALE (free, or a
     fixed total effective population), N0 (start of the scale, 1e4), MU (free | cal: mu pinned
     to the calibrated clock, mu = lam_cal / gamma), BASELINES (1), FOUND (8: genotypes with a
     sequence in the window's first FOUND weeks are founders with a free initial size, all others
     start at 0 and arrive by mutation or introduction; 0 = every genotype free),
     POOL (0; 1: unobserved-mutant pools), STANDING (0; 1: standing variation over a fitted tau0;
     age: from the parents' observed ages, AGECAP 104 weeks; agefit: ages x a fitted multiplier),
     MU also x<k> (fixed at k mu_cal, for profiles), INIT (tag: warm start from that fit's state).
Recommended (NOTES s224): POOL=1 STANDING=age PHI=none MU=free FULLQ=1 COX=1 NOPARFOUND=1.
FULLQ (antiGen full-length q, one rate mu), COX (parent count random in the inflow), NOPARFOUND.
"""
import os, sys, json, time
import numpy as np, torch
torch.set_num_threads(1)
from antiGen.frequency import data as fd, mlr, forecast as fc, branching as br, likelihood as lk, kernel as kn, newmass as nm
from antiGen.frequency.immunity import aa_np

month, y = int(sys.argv[1]), int(sys.argv[2])
E = os.environ.get
TAG, LAM, ANC, PHI, SCALE, N0, MU = E("TAG", "x"), float(E("LAM", "3")), E("ANC", "1") == "1", E("PHI", "none"), E("SCALE", "free"), float(E("N0", "1e4")), E("MU", "free")
Wd = "/home/ivan.specht/antiGen-data-revised/work/freq"
STORE = "/large_storage/hielab/ispecht/fitness-inference/endemic_series"
MASK = [p - 1 for p in (138, 156, 183, 186, 194, 219, 225, 226)]
W, HO, dev, GAMMA = 52, 8, "cuda", 7.0 / 3.0
T0 = time.time()
gd = fd.load(f"{Wd}/h3n2-full", origin="2013-01-07")
c, tgt, season, _ = fc.season_target(gd, month, y)
date = f"{y}-{month:02d}-01"
S = kn.all_sequences(gd)
if ANC:
    inp, latent = br.window_with_ancestors(gd, c - W, c - HO, MASK)
else:
    inp, latent = mlr.window_inputs(gd, c - W, c - HO, None, MASK), None
obs = np.ones(len(inp.gids), bool) if latent is None else ~latent
Yho = gd.counts[inp.gids][:, c - HO:c].toarray().T.astype(float)
FOUND = int(E("FOUND", "8"))
founder = (inp.Y[:FOUND].sum(0) > 0) if FOUND > 0 else np.ones(len(inp.gids), bool)
# NOPARFOUND=1: a genotype with no parent among the states (its parent was sampled only outside the
# window, or is more than 3 unsampled steps away) is a founder too: free initial size (NOTES s224)
if E("NOPARFOUND", "0") == "1":
    founder = founder | (inp.parent_local < 0)
FULLQ, COX = E("FULLQ", "0") == "1", E("COX", "0") == "1"
wk = np.arange(W - HO, W)
raw = lk.AntigenRaw(f"{STORE}/h3n2-{date}/valsel/antigen_vs_s*/fitness_*_best.pt", device=dev, full=FULLQ)
pl = inp.parent_local
has = np.flatnonzero(pl >= 0)
seq = torch.as_tensor(S[inp.gids], device=dev)
P = torch.cat([raw(seq[pl[has[i:i + 512]]]) for i in range(0, len(has), 512)]).cpu().numpy()
aa = aa_np(S[inp.gids]) if FULLQ else aa_np(S[inp.gids][:, :kn.HA1_LEN])
lq, nd = np.full(len(inp.gids), np.nan), np.zeros(len(inp.gids), np.int64)
lq[has], nd[has] = br.edge_logq(P, aa[pl[has]], aa[has], return_count=True)
HA1_MASS = float(P[:, :kn.HA1_LEN].sum((1, 2)).mean()) if len(P) else 1.0   # antiGen's mass on HA1 (1 if HA1-only)
N_NOQ = 0
if FULLQ:
    # every edge carries antiGen's full-length q and the one rate mu; an edge whose differences are
    # all at unknown residues (no countable change) gets the median single-substitution q
    noq = (pl >= 0) & ~np.isfinite(lq)
    N_NOQ = int(noq.sum())
    lq[noq] = np.median(lq[(pl >= 0) & np.isfinite(lq) & (nd == 1)])
    nd[noq] = 1
del raw
torch.cuda.empty_cache()
Kc = nm.ha1_class_counts(S[:, :kn.HA1_LEN], gd.counts)
lam_cal, delta_cal, _ = nm.calibrated_clock(Kc, gd.origin, c - HO)
# possible non-HA1 substitutions (one nucleotide change from the root's residues, HA2 + signal)
POOL = E("POOL", "0") == "1"
r1 = kn.reach1_matrix()
root = [kn.AAS.index(ch) for ch in str(gd.root_seq)[kn.HA1_LEN:] if ch in kn.AAS]
N_ALT2 = int(sum(r1[a].sum() for a in root))
# genotype ages at t0 for STANDING=age / agefit: weeks since the first sequence in the full
# history, capped at AGECAP; a latent ancestor is at least as old as its oldest local child
AGES = None
if E("STANDING", "0") in ("age", "agefit"):
    cnt = gd.counts[inp.gids].tocsr()
    first = np.array([cnt.indices[cnt.indptr[i]:cnt.indptr[i + 1]].min() if cnt.indptr[i + 1] > cnt.indptr[i] else 10**9
                      for i in range(cnt.shape[0])], float)
    AGES = np.clip((c - W) - first, 0, None)
    AGES[first >= 10**9] = 0
    for _ in range(4):
        ch = np.flatnonzero(pl >= 0)
        np.maximum.at(AGES, pl[ch], np.where(latent[pl[ch]], AGES[ch], 0) if latent is not None else 0)
    AGES = np.minimum(AGES, float(E("AGECAP", "104")))
res = dict(fullq=FULLQ, cox=COX, noparfound=E("NOPARFOUND", "0") == "1", ha1_mass=HA1_MASS, n_noq=N_NOQ, pool=POOL, n_alt2=N_ALT2, season=season, cutoff=date, tag=TAG, found=FOUND, standing=E("STANDING", "0"), agecap=E("AGECAP", "104"), n_founders=int(founder.sum()), lam=LAM, anc=ANC, phi0=PHI, scale=SCALE, n0=N0, mu_mode=MU,
           G=int(len(inp.gids)), latent=int((~obs).sum()), no_parent=int((pl < 0).sum()),
           edges_ha1=int(np.isfinite(lq).sum()), edges_multi=int((nd > 1).sum()), lam_cal=lam_cal, mu_cal=lam_cal / GAMMA)
# MLR on the observed genotypes only (warm start and baselines)
io = mlr.window_inputs(gd, c - W, c - HO, None, MASK, gids=inp.gids[obs])
m0 = mlr.MLRModel(io, lam=LAM, device=dev)
mlr.fit(m0, ftol=1e-10)
Yho_o = Yho[:, obs]
if E("BASELINES", "1") == "1":
    res["mean_mlr"] = mlr.heldout_ll(m0, Yho_o, wk)
    res["prob_mlr"] = mlr.heldout_marginal_ll(m0, Yho_o, wk)
    for phi in (100.0, 1000.0):
        mm = mlr.MLRModel(io, emission="dirmult", lam=LAM, phi=phi, device=dev)
        with torch.no_grad():
            mm.alpha.copy_(m0.alpha); mm.beta.copy_(m0.beta)
        mlr.fit(mm, ftol=1e-10)
        res[f"mean_dm{phi:g}"] = mlr.heldout_ll(mm, Yho_o, wk)
        res[f"prob_dm{phi:g}"] = mlr.heldout_marginal_ll(mm, Yho_o, wk, phi=phi)
# warm start: MLR alpha (log shares at t0) and beta, mapped onto the augmented genotype set
a0 = np.full(len(inp.gids), -30.0)
a0[obs] = m0.alpha.detach().cpu().numpy()
b0 = np.zeros(inp.X.shape[1])
fi = {f: i for i, f in enumerate(inp.feat_ids)}
for j, f in enumerate(io.feat_ids):
    if f in fi:
        b0[fi[f]] = float(m0.beta[j])
fix = []
n0 = N0
if SCALE != "free":
    n0 = float(SCALE); fix.append("log_scale")
mu0 = lam_cal / GAMMA
mu0 /= HA1_MASS                         # the clock counts HA1 changes: mu x (antiGen's HA1 mass) = lam_cal / gamma
if FULLQ:
    fix.append("log_mu2")                   # no edge uses mu2 (one rate for every substitution)
if MU == "cal" or MU.startswith("x"):            # x<k>: mu fixed at k mu_cal (profile likelihood)
    mu0 *= float(MU[1:]) if MU.startswith("x") else 1.0
    fix.append("log_mu")
m = br.BranchingModel(inp, lq, lam=LAM, n0=n0, mu0=mu0, device=dev, alpha0=a0, beta0=b0,
                      phi0=None if PHI == "none" else float(PHI), fix=tuple(fix), latent=latent, ndiff=nd, founder=founder,
                      standing=E("STANDING", "0") == "1", pool=POOL, n_alt2=None if FULLQ else (N_ALT2 if POOL else None), cox=COX,
                      ages=AGES, fit_tau=E("STANDING", "0") == "agefit")
if E("INIT"):                           # warm start from another fit's state (continuation); mu stays as set here
    st = torch.load(f"logs/{E('INIT')}_{month}_{y}.pt")
    keep = {"log_mu"} if "log_mu" in fix else set()
    with torch.no_grad():
        for k, v in m.state_dict().items():
            if k in st and k not in keep:
                v.copy_(st[k].to(v.device))
    res["init"] = E("INIT")
if E("DUMP") == "1":                    # sizes for the MCMC scaling check (NOTES s225): filtered ZIG per state-week
    with torch.no_grad():
        f_ = m.fitness(); uc = m.uc(); la, lb, k, th = m.initial_state(); kd = torch.full_like(f_, m.gamma)
        P0, M_, Q_ = [], [], []
        for t_ in range(m.Y.shape[0]):
            b = m.gamma * torch.exp(f_ + uc[t_])
            imm = m._imm((la, lb, k, th), b) if m.cox else None
            iota = None if m.cox else m._inflow(torch.exp(lb) * k * th, b)
            la, lb, k, th, mean = br.zig_predict(la, lb, k, th, m.b_self(b), kd, iota, imm=imm)
            _, la, lb, k, th = br.zig_update(la, lb, k, th, m.Y[t_], m.Y[t_].sum() / mean.sum())
            P0.append(torch.exp(la)); M_.append(k * th); Q_.append(k * th + 4 * torch.sqrt(k) * th)
        st_ = lambda L_: torch.stack(L_).cpu().numpy()
        np.savez(f"logs/dump_{TAG}_{month}_{y}.npz", pi0=st_(P0), mpos=st_(M_), q4=st_(Q_), Y=m.Y.cpu().numpy(),
                 par=m.par.cpu().numpy(), has_par=m.has_par.cpu().numpy(), G=m.G, summary=json.dumps(m.summary(), default=float))
    print("DUMPED", flush=True); sys.exit(0)
t = time.time()
mlr.fit(m, ftol=1e-10)
mlr.fit(m, ftol=1e-10)                  # restart L-BFGS from its own optimum (resets the curvature memory)
res["fit_sec"] = round(time.time() - t, 1)
res["fit_msg"] = str(m.fit_result.message)[:40]
res["nit"] = int(m.fit_result.nit)
res["obj"] = float(m.smooth_loss().item() + LAM * float(m.beta.abs().sum()))
res["nll_per_seq"] = float(m.nll().item()) / m.N
res.update(m.summary())
res["mu_ha1_over_cal"] = res["mu"] * HA1_MASS / res["mu_cal"]     # HA1 mutant transmissions vs the clock
# scores over the observed genotypes: the model's own held-out predictive over all genotypes
# (latent ones have y = 0 in the held-out weeks too), and the mean score renormalised over observed
res["prob_bd"] = m.heldout_predictive(Yho)
res["prob_bd_obs"] = m.heldout_predictive(Yho, scored=obs)     # conditioned on the observed genotype set, as the MLR
fm = m.forecast_means(HO)[:, torch.as_tensor(obs, device=dev)]
ls = torch.log(fm.clamp(min=1e-300)) - torch.log(fm.sum(1, keepdim=True))
Yo = torch.as_tensor(Yho_o, dtype=torch.float64, device=dev)
res["mean_bd"] = float((Yo * ls).sum() / Yo.sum())
bf = np.zeros(len(io.feat_ids))
for j, f in enumerate(io.feat_ids):
    if f in fi:
        bf[j] = float(m.beta[fi[f]])
res["corr_beta_mlr"] = float(np.corrcoef(bf, m0.beta.detach().cpu().numpy())[0, 1]) if bf.std() > 0 else None
res["nnz_mlr"] = int((m0.beta != 0).sum())
torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, f"logs/{TAG}_{month}_{y}.pt")
res["sec"] = round(time.time() - T0, 1)
print("RES", json.dumps(res), flush=True)
