"""Sampler drift diagnostic (antiGen NOTES s226): theta and psi held at truth, only the latent
counts move. Reports log-joint components and N/true by class of state every LOG sweeps.
args: data pickle, sweeps"""
import sys, math, pickle
import numpy as np, torch
from bd_reg import RegModel, RegSampler, F64
dev = "cuda"
d = pickle.load(open(sys.argv[1], "rb")); tr = d["truth"]
sweeps = int(sys.argv[2]) if len(sys.argv) > 2 else 40
free_psi = len(sys.argv) > 3 and sys.argv[3] == "psi"
m = RegModel(d, device=dev, unseen="taylor")
P = m.P
phi = torch.zeros(m.n_phi(), dtype=F64, device=dev)
lt = m.slab / math.sqrt(m.slab ** 2 + m.tau0 ** 2)
phi[:P] = torch.as_tensor(tr["beta"], device=dev) / (m.tau0 * lt); phi[2 * P] = math.log(m.tau0)
phi[m.i_u:m.i_mu] = torch.as_tensor(np.asarray(tr["u"]).reshape(-1), device=dev)
phi[m.i_mu], phi[m.i_nu] = math.log(tr["mu"]), math.log(tr["nu"])
phi[m.i_psi:] = torch.log(torch.as_tensor(np.asarray(tr["psi"], float).reshape(-1), device=dev))
Nt = torch.as_tensor(np.asarray(d["N"])[:m.S], dtype=F64, device=dev)
th = m.unpack(phi)
smp = RegSampler(m, Nt.clone(), phi, th["psi"].detach(), np.random.default_rng(0))
def parts(N):
    with torch.no_grad():
        b, lam, kd = m.rates(th); io = m.iota(N, th, b)
        rows = torch.arange(m.S, device=dev)
        tr_ = m.trans_rows(N, lam, kd, io, rows).sum(1)
        ob = m.obs(N, th["psi"]).sum(1); p0 = m.prior0(N)
        un = m.unseen_term(N, m.unseen_coef(th, th["psi"], b, kd)).sum(1)
        return tr_, ob, p0, un
mxT = Nt.max(1).values
cls = {"founder": m.founder, "latent": torch.as_tensor(np.repeat(np.asarray(d["latent"]), m.R), device=dev)[:m.S],
       "max<32": mxT < 32, "32-256": (mxT >= 32) & (mxT < 256), "256-1024": (mxT >= 256) & (mxT < 1024), ">=1024": mxT >= 1024}
dep = m.depth if torch.is_tensor(m.depth) else torch.as_tensor(m.depth, device=dev)
for k in range(4):
    cls[f"depth{k}"] = dep == k
cls["depth>=4"] = dep >= 4
if free_psi:
    smp.free = torch.zeros(m.n_phi(), dtype=F64, device=dev); smp.free[m.i_psi:] = 1
    smp.adapt_mass()
p_true = parts(Nt)
print("truth: trans %.0f obs %.0f p0 %.0f unseen %.0f" % tuple(float(x.sum()) for x in p_true), flush=True)
for it in range(sweeps):
    smp.path_sweep()
    if free_psi:
        for _ in range(3):
            smp.hmc_step(adapt=it < 30)
        th = smp.theta()
    if it % 10 == 9 or it == sweeps - 1:
        pc = parts(smp.N)
        print(f"it {it}: " + " ".join(f"{n} {float(a.sum() - b.sum()):+.0f}" for n, a, b in zip(("trans", "obs", "p0", "unseen"), pc, p_true)),
              f"| psi/true {float((th['psi'] / torch.as_tensor(np.asarray(tr['psi'], float), device=dev).view(m.R, m.W)).mean()):.3f} sumN/true {float(smp.N.sum() / Nt.sum()):.3f} acc {smp.acc}", flush=True)
        for n, msk in cls.items():
            if msk.any():
                dtr = float((pc[0] - p_true[0])[msk].sum()); dob = float((pc[1] - p_true[1])[msk].sum()); dun = float((pc[3] - p_true[3])[msk].sum())
                print(f"   {n:9s} n={int(msk.sum()):5d} N/true {float(smp.N[msk].sum() / Nt[msk].sum().clamp(min=1)):.3f}  dtrans {dtr:+.0f} dobs {dob:+.0f} dunseen {dun:+.0f}", flush=True)
