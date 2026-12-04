"""Checks of the unseen-subtree likelihood in bd_reg.py (antiGen NOTES s226).

1. taylor (quadratic in beta) against exact (every type) at the true beta, 2x and 0x
2. gradients of loglik_grad against central finite differences (beta, u, mu, nu, psi)
3. no-sample probability of one arrival against a Gillespie simulation of the subtree with
   births, recovery, migration between regions and Poisson sampling at week ends
4. a few sweeps: FFBS acceptance (the proposal carries the unseen potential exactly) and time
arg: data pickle (default diag/reg_exact_s3.pkl)
"""
import sys, math, time, pickle
import numpy as np, torch
from bd_reg import RegModel, RegSampler, F64

dev = "cuda"
d = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else "diag/reg_exact_s3.pkl", "rb"))
tr = d["truth"]


def true_phi(m):
    P = m.P
    tau = m.tau0
    lt = m.slab / math.sqrt(m.slab ** 2 + tau ** 2)
    phi = torch.zeros(m.n_phi(), dtype=F64, device=dev)
    phi[:P] = torch.as_tensor(tr["beta"], device=dev) / (tau * lt)
    phi[2 * P] = math.log(tau)
    phi[m.i_u:m.i_mu] = torch.as_tensor(np.asarray(tr["u"]).reshape(-1), device=dev)
    phi[m.i_mu], phi[m.i_nu] = math.log(tr["mu"]), math.log(tr["nu"])
    phi[m.i_psi:] = torch.log(torch.as_tensor(np.asarray(tr["psi"], float).reshape(-1), device=dev))
    return phi


res = {}
for mode in ("exact", "taylor"):
    m = RegModel(d, device=dev, unseen=mode)
    phi = true_phi(m)
    N = torch.as_tensor(np.asarray(d["N"])[:m.S], dtype=F64, device=dev)
    th = m.unpack(phi)
    for scale in (1.0, 2.0, 0.0):
        th2 = dict(th)
        th2["beta"] = th["beta"] * scale
        t = time.time()
        C = m.unseen_coef(th2, th["psi"])
        torch.cuda.synchronize()
        res[(mode, scale)] = (C, m.unseen_term(N, C).sum().item(), time.time() - t)
    if mode == "taylor":
        lp, g = m.loglik_grad(N, phi)
        for k in [int(np.flatnonzero(tr["beta"] != 0)[0]), 5, m.i_u + 7, m.i_mu, m.i_nu, m.i_psi + 3, m.i_psi + 40]:
            e = torch.zeros_like(phi)
            e[k] = 1e-5
            fd = (m.loglik_grad(N, phi + e)[0] - m.loglik_grad(N, phi - e)[0]) / 2e-5
            print(f"grad k={k}: autograd {float(g[k]):.5f}  fd {fd:.5f}", flush=True)
        mT, phiT, NT = m, phi, N
for scale in (1.0, 2.0, 0.0):
    Ce, te, se = res[("exact", scale)]
    Ct, tt, st = res[("taylor", scale)]
    print(f"beta x{scale}: unseen loglik exact {te:.3f} taylor {tt:.3f}  max|dC| {float((Ce - Ct).abs().max()):.2e}  "
          f"time exact {se:.2f}s taylor {st:.3f}s", flush=True)

# Gillespie: one arrival of a type with offset `off`, from genotype g0 in region r0, uniform in step t0
m = mT
th_ = m.unpack(phiT)
b, lam, kd = m.rates(th_)
g0, r0, t0, off = 3, 1, 10, 0.1
I = m._nosample(b, th_["nu"], th_["psi"], torch.full((m.G, 1), off, dtype=F64, device=dev))[g0, 0, r0, t0].item()
pbar = 1 - I / m.dt
bb = b.view(m.G, m.R, m.T)[g0].detach().cpu().numpy() * math.exp(off)
nu_ = float(th_["nu"])
Mm = m.M.cpu().numpy()
psi = th_["psi"].detach().cpu().numpy()
dt, T, R, gam = m.dt, m.T, m.R, m.gamma
rng = np.random.default_rng(1)
n_sim, unseen = 20000, 0
for _ in range(n_sim):
    tcur = (t0 + rng.random()) * dt
    n = np.zeros(R, int)
    n[r0] = 1
    seen = False
    while n.sum() > 0 and not seen:
        k = min(int(tcur / dt + 1e-12), T - 1)
        rates = np.concatenate([n * bb[:, k], n * gam, n * nu_])
        tot = rates.sum()
        tn = tcur + rng.exponential(1 / tot)
        if tn >= (k + 1) * dt:
            tcur = (k + 1) * dt
            if (k + 1) % m.D == 0 and rng.random() < 1 - math.exp(-(psi[:, k // m.D] * n).sum()):
                seen = True
            if k + 1 >= T:
                break
            continue
        tcur = tn
        e = rng.choice(3 * R, p=rates / tot)
        kind, r = divmod(e, R)
        if kind == 0:
            n[r] += 1
        elif kind == 1:
            n[r] -= 1
        else:
            n[r] -= 1
            n[rng.choice(R, p=Mm[r])] += 1
    unseen += not seen
p_mc = unseen / n_sim
print(f"no-sample prob (with migration), arrival in region {r0} step {t0}: formula {pbar:.4f}  "
      f"Monte Carlo {p_mc:.4f} +- {math.sqrt(p_mc * (1 - p_mc) / n_sim):.4f}", flush=True)

smp = RegSampler(m, NT, phiT, th_["psi"].detach(), np.random.default_rng(0))
t = time.time()
for it in range(3):
    smp.path_sweep()
    smp.hmc_step(adapt=True)
print("3 sweeps", round(time.time() - t, 1), "s; acc", smp.acc, "logjoint", m.logjoint(smp.N, smp.theta(), smp.psi), flush=True)
