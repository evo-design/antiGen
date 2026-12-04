"""Run the regional MCMC (bd_reg.py) on a simulated data set and check calibration against the
truth (antiGen NOTES s226).

env: DATA (pickle from bd_reg simulators) or SIM (exact | tau) with SEED, W, F, N0, M, MU, NU,
     EFF, NEFF, AMP; INIT (truth | crude); PIN (sweeps with beta and u held), PSI0; SWEEPS, BURN, THIN,
     LOG, HMC_L, HMC_PER, KMAX, TAU0, UNSEEN (exact | taylor: no pools), DELTA, FIX (e.g. beta+u, or tau / lam+tau for a Gaussian prior on beta: held at the start), SAVE (npz of draws)
Prints a RES line: posterior means / 95% intervals against the truth for mu, nu, psi, u, beta,
coverage of the true counts by kind of state, and the sparsity read-out for beta.
"""
import os, sys, json, math, time, pickle
import numpy as np, torch
from bd_reg import crude_counts, init_rates, RegModel, RegSampler, simulate_reg_exact, simulate_reg_tau, F64

E = os.environ.get
dev = "cuda"
if E("DATA"):
    d = pickle.load(open(E("DATA"), "rb"))
else:
    sim = simulate_reg_exact if E("SIM", "exact") == "exact" else simulate_reg_tau
    d = sim(seed=int(E("SEED", "0")), W=int(E("W", "24")), F=int(E("F", "4")), N0=float(E("N0", "150")), M=int(E("M", "120")),
            mu=float(E("MU", "0.05")), nu=float(E("NU", "0.1")), eff=float(E("EFF", "0.15")), n_eff=int(E("NEFF", "6")),
            amp=float(E("AMP", "0.08")), D=int(E("D", "2")))
tr = d["truth"]
kw = dict(tau0=float(E("TAU0", "0.05")), unseen=E("UNSEEN") or None, delta=float(E("DELTA", "0.15")),
          s_psi=float(E("S_PSI")) if E("S_PSI") else None,
          psi_level=(math.log(float(E("PSI_LEVEL", "0.03"))), float(E("PSI_LEVEL_SD"))) if E("PSI_LEVEL_SD") else None)
kw.update(d.get("prior", {}))               # data simulated from the priors carry them (bd_reg_sbc_gen.py)
m = RegModel(d, device=dev, **kw)
print("states", m.S, "genotypes", m.G, "latent", int(np.asarray(d["latent"]).sum()), "seqs", float(np.asarray(d["Y"]).sum()),
      "features used", int((np.asarray(d["X"]).sum(0) > 0).sum()), flush=True)
rng = np.random.default_rng(int(E("SEED", "0")) + 1000)
P, R, W = m.P, m.R, m.W


def phi_from(beta, u, mu, nu, tau, psi=None):
    phi = torch.zeros(m.n_phi(), dtype=F64, device=dev)
    lam = 1.0
    lt = m.slab * lam / math.sqrt(m.slab ** 2 + tau ** 2 * lam ** 2)
    phi[:P] = torch.as_tensor(beta, device=dev) / (tau * lt)
    phi[2 * P] = math.log(tau)
    if "z" in tr and beta is tr["beta"]:     # prior draws carry their own horseshoe coordinates (an exact start)
        phi[:P] = torch.as_tensor(tr["z"], device=dev); phi[P:2 * P] = torch.log(torch.as_tensor(tr["l"], device=dev))
        phi[2 * P] = math.log(tr["tau"])
    phi[m.i_u:m.i_mu] = torch.as_tensor(np.asarray(u).reshape(-1), device=dev)
    phi[m.i_mu], phi[m.i_nu] = math.log(mu), math.log(nu)
    if m.unseen:
        phi[m.i_psi:] = torch.log(torch.as_tensor(np.asarray(psi, float).reshape(-1), device=dev))
    return phi


def crude_init():
    """A start that uses only the data. Each (genotype, region): y / psi0 smoothed over +-2
    weeks, held at >= 1 from its first to its last sequence in that region (0 outside), then on
    the latent grid by linear interpolation. A parent is at least 1 where a child first appears; founders start at their first-week value. Pools 0. psi0 = PSI0 (the scale is left
    to the sampler); theta at prior guesses (mu 0.02, nu 0.05, beta 0, u 0)."""
    G, T = m.G, m.T
    psi0 = float(E("PSI0", "0.03"))
    Ng = crude_counts(d["Y"], psi0, d["gpar"], d["depth"], d["founder"], m.D)
    N = np.concatenate([Ng.reshape(G * R, T + 1), np.zeros((G * R, T + 1))])[:m.S]
    psi = torch.full((R, W), psi0, dtype=F64, device=dev)
    return torch.as_tensor(N, dtype=F64, device=dev), phi_from(np.zeros(P), np.zeros((R, W)), 0.02, 0.05, m.tau0, psi.cpu().numpy()), psi


if E("INIT", "truth") == "truth":
    N0 = torch.as_tensor(np.asarray(d["N"])[:m.S], dtype=F64, device=dev)
    phi0 = phi_from(tr["beta"], tr["u"], tr["mu"], tr["nu"], m.tau0, tr["psi"])
    psi0 = torch.as_tensor(tr["psi"], dtype=F64, device=dev)
else:
    N0, phi0, psi0 = crude_init()
    phi0 = init_rates(m, N0, phi0)
    if m.unseen:
        psi0 = m.unpack(phi0)["psi"].detach()
smp = RegSampler(m, N0, phi0, psi0, rng, kmax=int(E("KMAX", "1024")))
smp.L = int(E("HMC_L", "20"))
for name in filter(None, E("FIX", "").split("+")):          # hold these at the start: beta (z, lambda, tau), u, mu, nu
    sl = dict(beta=slice(0, 2 * P + 1), lam=slice(P, 2 * P), tau=slice(2 * P, 2 * P + 1), u=slice(m.i_u, m.i_mu),
              mu=slice(m.i_mu, m.i_mu + 1), nu=slice(m.i_nu, m.i_nu + 1), psi=slice(m.i_psi, m.n_phi()))[name]
    smp.free[sl] = 0
sweeps, burn, thin, log_every = int(E("SWEEPS", "600")), int(E("BURN", "300")), int(E("THIN", "2")), int(E("LOG", "25"))
truthN = torch.as_tensor(np.asarray(d["N"])[:m.S], dtype=F64, device=dev)
psi_true = torch.as_tensor(tr["psi"], dtype=F64, device=dev)
lj_truth = m.logjoint(truthN, m.unpack(phi_from(tr["beta"], tr["u"], tr["mu"], tr["nu"], m.tau0, tr["psi"])), psi_true)
draws = dict(beta=[], u=[], mu=[], nu=[], psi=[], lj=[], Nsum=[], tau=[])
Yw = torch.as_tensor(np.asarray(d["Y"], float).sum(0), dtype=F64, device=dev)      # (R, W): psi/true below is sequence-weighted
Nd = []
free_all = smp.free.clone()
pin_mask = torch.zeros_like(free_all); pin_mask[m.i_mu] = 1; pin_mask[m.i_nu] = 1
if m.unseen:
    pin_mask[m.i_psi:] = 1
t0 = time.time()
smp.adapt_mass()                             # curvature mass at the start (no warm-up history yet)
for it in range(sweeps):
    smp.path_sweep()
    smp.psi_step()
    pin = int(E("PIN", "0"))                 # theta held at the start for the first PIN sweeps
    adapt = it < burn
    smp.free = free_all * (pin_mask if it < pin else 1)   # first PIN sweeps: beta and u held; mu, nu, psi move
    if True:
        for _ in range(int(E("HMC_PER", "1"))):
            smp.hmc_step(adapt=adapt)
    if it == pin and pin > 0:
        smp.adapt_mass()
    if adapt and (it - pin) in (40, 80, 140, 200, 260) and it < burn - 20:
        smp.adapt_mass()
    th = smp.theta()
    if it >= burn and it % thin == 0:
        for k in ("beta", "u", "mu", "nu"):
            draws[k].append(th[k].cpu().numpy().copy())
        draws["psi"].append(smp.psi.cpu().numpy().copy())
        draws["Nsum"].append(smp.N[:, m.obs_cols].view(-1, m.R, W).sum((0, 2)).cpu().numpy() if m.unseen else np.zeros(m.R))
        draws["tau"].append(float(torch.exp(th["et"])))
        Nd.append(smp.N[:, m.obs_cols].cpu().numpy().astype(np.float32))
    if it % log_every == 0 or it == sweeps - 1:
        lj = m.logjoint(smp.N, th, smp.psi)
        if it >= burn:
            draws["lj"].append(lj)
        a = smp.acc
        print(f"  it {it} mu/true {float(th['mu']) / tr['mu']:.3f} nu/true {float(th['nu']) / tr['nu']:.3f} "
              f"psi/true {float(((smp.psi / psi_true.view(R, W)) * Yw).sum() / Yw.sum()):.3f} N/true {float(smp.N.sum() / truthN.sum()):.3f} |beta| {float(th['beta'].abs().sum()):.3f} "
              f"u-rmse {float(((th['u'] - torch.as_tensor(tr['u'], device=dev)) ** 2).mean().sqrt()):.3f} logjoint {lj:.0f} "
              f"acc ffbs {a['ffbs'][0] / max(1, a['ffbs'][1]):.3f} binned {a['binned'][0]}/{a['binned'][1]} hmc {a['hmc'][0] / max(1, a['hmc'][1]):.2f} "
              f"eps {smp.eps:.4f} {time.time() - t0:.0f}s", flush=True)


def ci(x, q=(0.025, 0.975)):
    return np.quantile(x, q[0], axis=0), np.quantile(x, q[1], axis=0)


out = dict(init=E("INIT", "truth"), sweeps=sweeps, burn=burn, states=m.S, sec=round(time.time() - t0))
for k in ("mu", "nu"):
    x = np.asarray(draws[k]) / tr[k]
    out[k] = dict(mean=float(x.mean()), ci=[float(v) for v in ci(x)])
ps = np.asarray(draws["psi"]) / tr["psi"]
lo, hi = ci(ps)
out["psi"] = dict(mean=float(ps.mean()), cover95=float(((lo <= 1) & (hi >= 1)).mean()))
U = np.asarray(draws["u"]); lo, hi = ci(U)
out["u"] = dict(cover95=float(((lo <= tr["u"]) & (hi >= tr["u"])).mean()),
                rmse_post_mean=float(np.sqrt(((U.mean(0) - tr["u"]) ** 2).mean())), sd_true=float(tr["u"].std()))
Bt = tr["beta"]; Bd = np.asarray(draws["beta"]); lo, hi = ci(Bd)
used = np.asarray(d["X"]).sum(0) > 0
nz = Bt != 0
out["beta"] = dict(cover95_all=float(((lo <= Bt) & (hi >= Bt)).mean()),
                   cover95_used=float(((lo <= Bt) & (hi >= Bt))[used].mean()),
                   n_true_nonzero=int(nz.sum()), n_true_nonzero_used=int((nz & used).sum()),
                   true_nonzero=[dict(j=int(j), true=float(Bt[j]), mean=float(Bd[:, j].mean()), lo=float(lo[j]), hi=float(hi[j]),
                                      n_carriers=int((np.asarray(d["X"])[:, j] > 0).sum())) for j in np.flatnonzero(nz & used)],
                   excl0_true_nonzero=int(((lo > 0) | (hi < 0))[nz & used].sum()),
                   excl0_true_zero=int(((lo > 0) | (hi < 0))[~nz & used].sum()))
Ns = np.stack(Nd); lo, hi = np.quantile(Ns, [0.025, 0.975], axis=0)
truth = np.asarray(d["N"])[:m.S][:, m.obs_cols.cpu().numpy()]
inside = (truth >= lo) & (truth <= hi)
G, Rr = m.G, m.R
kind = m.kind.cpu().numpy(); g_ = m.g.cpu().numpy()
lat = np.asarray(d["latent"])[g_]; fo = np.asarray(d["founder"])[g_]
gpar = np.asarray(d["gpar"]); is_par = np.zeros(G, bool); is_par[gpar[gpar >= 0]] = True; ip = is_par[g_]
for name, sel in (("latent parents", (kind == 0) & ip & lat), ("sequenced parents", (kind == 0) & ip & ~lat & ~fo), ("founders", (kind == 0) & fo),
                  ("sequenced, no child", (kind == 0) & ~ip & ~lat & ~fo), ("pools", kind == 1)):
    if sel.any():
        out[f"cover95 {name}"] = (float(inside[sel].mean()), int(sel.sum()))
out["logjoint_post_mean"] = float(np.mean(draws["lj"])) if draws["lj"] else None
out["logjoint_truth"] = lj_truth
print("RES", json.dumps(out), flush=True)
if E("SAVE"):
    np.savez_compressed(E("SAVE"), beta=np.asarray(draws["beta"]), u=np.asarray(draws["u"]), mu=np.asarray(draws["mu"]),
                        nu=np.asarray(draws["nu"]), psi=np.asarray(draws["psi"]), Nsum=np.asarray(draws["Nsum"]), tau=np.asarray(draws["tau"]))
