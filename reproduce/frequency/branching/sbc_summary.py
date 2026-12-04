"""Calibration summary over the prior-drawn replicates (antiGen NOTES s226). For each scalar:
z = (truth - posterior mean) / posterior sd and the truth's posterior rank, per replicate; then
across replicates mean z (0 if calibrated), sd of z (about 1), and how often the truth is inside
the central 50 / 80 / 95% interval. A truth start is a posterior draw, so its chain is stationary
from sweep 0 if the sampler leaves the right posterior invariant: a mean z away from 0 there is
an implementation error (or an inference approximation), not convergence.
args: tag (default sbc), init (truth | crude), [first draw to use]"""
import sys, os, pickle, glob
import numpy as np
tag = sys.argv[1] if len(sys.argv) > 1 else "sbc"
init = sys.argv[2] if len(sys.argv) > 2 else "truth"
skip = int(sys.argv[3]) if len(sys.argv) > 3 else 0
rows, vec = {}, {k: [] for k in ("beta used", "u", "log psi")}
n = 0
for f in sorted(glob.glob(f"draws/{tag}/rep_*_{init}.npz"), key=lambda s: int(s.split("rep_")[1].split("_")[0])):
    i = int(f.split("rep_")[1].split("_")[0])
    z = np.load(f); d = pickle.load(open(f"diag/sbc/rep_{i}.pkl", "rb")); tr = d["truth"]
    G, R, W = np.asarray(d["Y"]).shape; D = d["D"]
    X = np.asarray(d["X"]); car = (X > 0).sum(0); used = car > 0
    bt = np.asarray(tr["beta"]); jc = int(np.argmax(car)); jb = int(np.argmax(np.abs(bt) * used))
    Nt = np.asarray(d["N"])[:G * R].reshape(G, R, -1)[:, :, D::D].sum((0, 2))
    lp = np.log(z["psi"][skip:]); lpt = np.log(np.asarray(tr["psi"]).reshape(R, W))
    q = {"log mu": (np.log(z["mu"][skip:]), np.log(tr["mu"])), "log nu": (np.log(z["nu"][skip:]), np.log(tr["nu"])),
         "log tau": (np.log(z["tau"][skip:]), np.log(tr["tau"])), "mean log psi": (lp.mean((1, 2)), lpt.mean()),
         "mean u": (z["u"][skip:].mean((1, 2)), np.asarray(tr["u"]).mean()), "u last week": (z["u"][skip:, :, -1].mean(1), np.asarray(tr["u"])[:, -1].mean()),
         "log N total": (np.log(z["Nsum"][skip:].sum(1)), np.log(Nt.sum())),
         "beta most carried": (z["beta"][skip:, jc], bt[jc]), "beta largest": (z["beta"][skip:, jb], bt[jb]),
         "mean fitness": ((z["beta"][skip:] @ X.T).mean(1), (X @ bt).mean())}
    for k, (dr, t) in q.items():
        sd = dr.std() + 1e-12
        rows.setdefault(k, []).append(((t - dr.mean()) / sd, (dr < t).mean()))
    for k, dr, t in (("beta used", z["beta"][skip:][:, used], bt[used]), ("u", z["u"][skip:].reshape(len(lp), -1), np.asarray(tr["u"]).reshape(-1)),
                     ("log psi", lp.reshape(len(lp), -1), lpt.reshape(-1))):
        lo, hi = np.quantile(dr, [0.025, 0.975], 0)
        vec[k].append(((lo <= t) & (t <= hi)).mean())
    n += 1
print(f"{tag} / {init} start: {n} replicates")
print(f"{'quantity':20s} {'mean z':>8s} {'se':>6s} {'sd z':>6s}   in 50%  in 80%  in 95%")
for k, v in rows.items():
    zz = np.array([a for a, _ in v]); rk = np.array([b for _, b in v])
    inside = lambda c: np.mean(np.abs(rk - 0.5) <= c / 2)
    print(f"{k:20s} {zz.mean():+8.2f} {zz.std() / np.sqrt(len(zz)):6.2f} {zz.std():6.2f}   {inside(0.5):6.2f}  {inside(0.8):6.2f}  {inside(0.95):6.2f}")
for k, v in vec.items():
    print(f"95% coverage, {k}: {np.mean(v):.3f}")
