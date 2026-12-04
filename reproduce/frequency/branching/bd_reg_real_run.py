"""Regional birth-death model with unseen subtrees (bd_reg.py, unseen='taylor') on real H3N2 data
from bd_reg_real.py (antiGen NOTES s226). Posterior summaries, no truth.

env: DATA (diag/real_<y>_<m>.pkl), PSI0 (0.02: starting sequencing fraction, split over bands so
     that the starting counts are proportional to the band weights), SWEEPS (600), BURN (300),
     THIN (2), LOG (10), PIN (30: beta and u held), HMC_L (20), TAU0 (0.05), SEED (0), SAVE (npz),
     SMOKE (1: two sweeps, timing only)
"""
import os, json, math, time, pickle
import numpy as np, torch
from bd_reg import crude_counts, init_rates, RegModel, RegSampler, F64

E = os.environ.get
dev = "cuda"
d = pickle.load(open(E("DATA"), "rb"))
m = RegModel(d, device=dev, tau0=float(E("TAU0", "0.05")), unseen="taylor",
             s_psi=float(E("S_PSI")) if E("S_PSI") else None,
             psi_level=(math.log(float(E("PSI_LEVEL", "0.03"))), float(E("PSI_LEVEL_SD"))) if E("PSI_LEVEL_SD") else None)
G, R, W, D, T, P = m.G, m.R, m.W, m.D, m.T, m.P
Y = np.asarray(d["Y"], float)
w = np.asarray(d["w"], float)
print("cutoff", d["meta"]["cutoff"], "states", m.S, "genotypes", G, "latent", int(np.asarray(d["latent"]).sum()),
      "seqs", int(Y.sum()), "features", P, flush=True)
rng = np.random.default_rng(int(E("SEED", "0")))


def crude_init():
    """y / psi smoothed over +-2 weeks, >= 1 from the first to the last sequence in each band,
    linear on the latent grid; ancestors >= children; founders start at their first value.
    psi[r] = PSI0 * (share of sequences in r) / w[r], so starting counts follow the weights."""
    psi_r = float(E("PSI0", "0.02")) * (Y.sum((0, 2)) / Y.sum()) / w
    psi = np.repeat(psi_r[:, None], W, 1)
    Ng = crude_counts(Y, psi, d["gpar"], d["depth"], d["founder"], D)
    phi = torch.zeros(m.n_phi(), dtype=F64, device=dev)
    lt = m.slab / math.sqrt(m.slab ** 2 + m.tau0 ** 2)
    phi[2 * P] = math.log(m.tau0)
    phi[m.i_mu], phi[m.i_nu] = math.log(0.02), math.log(0.05)
    phi[m.i_psi:] = torch.log(torch.as_tensor(psi.reshape(-1), device=dev))
    return torch.as_tensor(Ng.reshape(G * R, T + 1), dtype=F64, device=dev), phi, torch.as_tensor(psi, dtype=F64, device=dev)


N0, phi0, psi0 = crude_init()
phi0 = init_rates(m, N0, phi0)
psi0 = m.unpack(phi0)["psi"].detach()
print("start: mu", float(m.unpack(phi0)["mu"]), "nu", float(m.unpack(phi0)["nu"]), "psi by band", [round(float(v), 4) for v in psi0.mean(1)], flush=True)
smp = RegSampler(m, N0, phi0, psi0, rng)
smp.L = int(E("HMC_L", "20"))
sweeps, burn, thin, log_every, pin = (int(E("SWEEPS", "600")), int(E("BURN", "300")), int(E("THIN", "2")),
                                      int(E("LOG", "10")), int(E("PIN", "30")))
if E("SMOKE") == "1":
    sweeps, log_every = 2, 1
free_all = smp.free.clone()
pin_mask = torch.zeros_like(free_all); pin_mask[m.i_mu] = 1; pin_mask[m.i_nu] = 1
if m.unseen:
    pin_mask[m.i_psi:] = 1
t0 = time.time()
smp.adapt_mass()
print(f"mass adapted {time.time() - t0:.0f}s", flush=True)
draws = dict(beta=[], u=[], mu=[], nu=[], psi=[], lj=[], Ntot=[])
for it in range(sweeps):
    ts = time.time()
    smp.path_sweep()
    tp = time.time() - ts
    smp.free = free_all * (pin_mask if it < pin else 1)   # first PIN sweeps: beta and u held; mu, nu, psi move
    if True:
        smp.hmc_step(adapt=it < burn)
    if it == pin and pin > 0:
        smp.adapt_mass()
    if it < burn and (it - pin) in (40, 80, 140, 200) and it < burn - 20:
        smp.adapt_mass()
    th = smp.theta()
    if it >= burn and it % thin == 0:
        for k in ("beta", "u", "mu", "nu"):
            draws[k].append(th[k].cpu().numpy().copy())
        draws["psi"].append(smp.psi.cpu().numpy().copy())
        draws["Ntot"].append(smp.N[:, m.obs_cols].view(G, R, W).sum(0).cpu().numpy())
    if it % log_every == 0 or it == sweeps - 1:
        lj = m.logjoint(smp.N, th, smp.psi)
        if it >= burn:
            draws["lj"].append(lj)
        a = smp.acc
        Nt = smp.N[:, m.obs_cols].view(G, R, W).sum((0, 2)) / W
        print(f"  it {it} mu {float(th['mu']):.4f} nu {float(th['nu']):.4f} psi(band mean) {[round(float(v), 4) for v in smp.psi.mean(1)]} "
              f"N/week(band) {[int(v) for v in Nt]} |beta| {float(th['beta'].abs().sum()):.2f} logjoint {lj:.0f} "
              f"acc ffbs {a['ffbs'][0] / max(1, a['ffbs'][1]):.3f} binned {a['binned'][0]}/{a['binned'][1]} hmc {a['hmc'][0] / max(1, a['hmc'][1]):.2f} "
              f"eps {smp.eps:.4f} paths {tp:.1f}s total {time.time() - t0:.0f}s", flush=True)
if E("SMOKE") == "1":
    raise SystemExit


def ci(x):
    return [float(v) for v in np.quantile(x, [0.025, 0.975], axis=0)]


Bd = np.asarray(draws["beta"])
lo, hi = np.quantile(Bd, 0.025, 0), np.quantile(Bd, 0.975, 0)
names = d["meta"]["features"]
sig = np.flatnonzero((lo > 0) | (hi < 0))
order = sig[np.argsort(-np.abs(Bd.mean(0)[sig]))]
X = np.asarray(d["X"])
# mean fitness gain per substitution among unseen arrivals: sum_j q_j off_j / sum_j q_j, per genotype, averaged
Anew, Bold, Q0 = np.asarray(d["Anew"]), np.asarray(d["Bold"]), np.asarray(d["Q0"])
gain = ((Anew - Bold) @ Bd.T) / Q0[:, None]
out = dict(cutoff=d["meta"]["cutoff"], season=d["meta"]["season"], states=m.S, sweeps=sweeps, burn=burn,
           sec=round(time.time() - t0),
           mu=dict(mean=float(np.mean(draws["mu"])), ci=ci(np.asarray(draws["mu"]))),
           nu=dict(mean=float(np.mean(draws["nu"])), ci=ci(np.asarray(draws["nu"]))),
           psi_band_mean=[float(v) for v in np.asarray(draws["psi"]).mean((0, 2))],
           N_per_week_band=[float(v) for v in np.asarray(draws["Ntot"]).mean((0, 2))],
           u_band_mean=[float(v) for v in np.asarray(draws["u"]).mean((0, 2))],
           beta_nonzero=[dict(feature=names[j], mean=float(Bd[:, j].mean()), lo=float(lo[j]), hi=float(hi[j]),
                              carriers=int((X[:, j] > 0).sum())) for j in order[:40]],
           n_beta_excl0=int(len(sig)),
           gain_per_substitution=dict(mean=float(gain.mean()), ci=ci(gain.mean(0))),
           logjoint_post_mean=float(np.mean(draws["lj"])) if draws["lj"] else None)
print("RES", json.dumps(out), flush=True)
if E("SAVE"):
    np.savez_compressed(E("SAVE"), **{k: np.asarray(v) for k, v in draws.items()})
