"""Stage 1 check for the birth-death-mutation-sampling model (antiGen NOTES s224).

One cutoff c, global pooled counts, one region. Fit on [c - 52, c - 8), forecast the held-out
last 8 weeks. Two scores per held-out sequence over the window genotypes:
  mean   sum y log E[share] (as mlr.heldout_ll): only the expected composition counts;
  prob   sum over genotypes of log p(y_g, held-out weeks | training data): the birth-death
         filter run on through the held-out weeks with parameters fixed; for the MLR the
         per-genotype marginals, binomial (multinomial, negbin shares) or beta-binomial
         (Dirichlet-multinomial). Fitted parameters are saved to logs/s1_<mo>_<y>_lam<lam>.pt. Compared at the same lasso lam: the MLR with multinomial, negative binomial
(r = 5, 20) and Dirichlet-multinomial (phi = 100, 1000) emissions (NOTES s208).
args: month year     env LAMS (default 1,3,10)
"""
import os, sys, json, time
import numpy as np, torch
torch.set_num_threads(1)
from antiGen.frequency import data as fd, mlr, forecast as fc, branching as br, likelihood as lk, kernel as kn
from antiGen.frequency.immunity import aa_np

month, y = int(sys.argv[1]), int(sys.argv[2])
LAMS = [float(v) for v in os.environ.get("LAMS", "1,3,10").split(",")]
Wd = "/home/ivan.specht/antiGen-data-revised/work/freq"
STORE = "/large_storage/hielab/ispecht/fitness-inference/endemic_series"
MASK = [p - 1 for p in (138, 156, 183, 186, 194, 219, 225, 226)]
W, HO, dev = 52, 8, "cuda"
gd = fd.load(f"{Wd}/h3n2-full", origin="2013-01-07")
c, tgt, season, _ = fc.season_target(gd, month, y)
date = f"{y}-{month:02d}-01"
S = kn.all_sequences(gd)
inp = mlr.window_inputs(gd, c - W, c - HO, None, MASK)
Yho = gd.counts[inp.gids][:, c - HO:c].toarray().T.astype(float)
wk = np.arange(W - HO, W)
# antiGen q of each window genotype's edge from its in-window parent (per-cutoff ensemble)
raw = lk.AntigenRaw(f"{STORE}/h3n2-{date}/valsel/antigen_vs_s*/fitness_*_best.pt", device=dev)
pl = inp.parent_local
has = np.flatnonzero(pl >= 0)
seq = torch.as_tensor(S[inp.gids], device=dev)
P = torch.cat([raw(seq[pl[has[i:i + 512]]]) for i in range(0, len(has), 512)]).cpu().numpy()
aa = aa_np(S[inp.gids][:, :kn.HA1_LEN])
lq = np.full(len(inp.gids), np.nan)
lq[has] = br.edge_logq(P, aa[pl[has]], aa[has])
del raw
torch.cuda.empty_cache()
info = dict(season=season, cutoff=date, G=int(len(inp.gids)), n_train=float(inp.Y.sum()), n_ho=float(Yho.sum()),
            edges_ha1=int(np.isfinite(lq).sum()), edges_other=int(((pl >= 0) & ~np.isfinite(lq)).sum()),
            no_parent=int((pl < 0).sum()))
print("SETUP", json.dumps(info), flush=True)
for lam in LAMS:
    res = dict(info, lam=lam)
    m0 = mlr.MLRModel(inp, lam=lam, device=dev)
    mlr.fit(m0, ftol=1e-10)
    res["mlr_multinomial"] = mlr.heldout_ll(m0, Yho, wk)
    res["prob_mlr_multinomial"] = mlr.heldout_marginal_ll(m0, Yho, wk)
    saved = dict(lq=lq, gids=inp.gids, mlr_multinomial={k_: v.detach().cpu() for k_, v in m0.state_dict().items()})
    for em, kw in (("negbin", dict(r=5.0)), ("negbin", dict(r=20.0)), ("dirmult", dict(phi=100.0)), ("dirmult", dict(phi=1000.0))):
        mm = mlr.MLRModel(inp, emission=em, lam=lam, device=dev, **kw)
        with torch.no_grad():
            mm.alpha.copy_(m0.alpha); mm.beta.copy_(m0.beta)
        mlr.fit(mm, ftol=1e-10)
        key = f"mlr_{em}_{list(kw.values())[0]:g}"
        res[key] = mlr.heldout_ll(mm, Yho, wk)
        res["prob_" + key] = mlr.heldout_marginal_ll(mm, Yho, wk, phi=kw.get("phi"))
        saved[key] = {k_: v.detach().cpu() for k_, v in mm.state_dict().items()}
    for n0 in (1e4, 1e6):
        t = time.time()
        m = br.BranchingModel(inp, lq, lam=lam, n0=n0, device=dev,
                              alpha0=np.log(n0) + m0.alpha.detach().cpu().numpy(), beta0=m0.beta.detach().cpu().numpy())
        mlr.fit(m, ftol=1e-10)
        res[f"bd_n0_{n0:g}"] = m.heldout_ll(Yho)
        res[f"prob_bd_n0_{n0:g}"] = m.heldout_predictive(Yho)
        res[f"obj_bd_n0_{n0:g}"] = float(m.smooth_loss().item() + lam * float(m.beta.abs().sum()))
        saved[f"bd_n0_{n0:g}"] = {k_: v.detach().cpu() for k_, v in m.state_dict().items()}
        res[f"bd_n0_{n0:g}_info"] = dict(sec=round(time.time() - t, 1), msg=str(m.fit_result.message)[:40], nit=int(m.fit_result.nit),
                                         N=float(m.alpha.exp().sum()), mu=float(m.log_mu.exp()), mu2=float(m.log_mu2.exp()),
                                         iota0=float(m.log_iota0.exp()), u_sd=float(m.uc().std()),
                                         nnz=int((m.beta != 0).sum()), nnz_mlr=int((m0.beta != 0).sum()),
                                         corr_beta=float(np.corrcoef(m.beta.detach().cpu().numpy(), m0.beta.detach().cpu().numpy())[0, 1]))
    torch.save(saved, f"logs/s1_{month}_{y}_lam{lam:g}.pt")
    print("RES", json.dumps(res), flush=True)
print("DONE")
