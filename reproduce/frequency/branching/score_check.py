"""Complete-data check of the likelihood (antiGen NOTES s226): with the simulator's true counts,
where does log p(N, Y | theta) peak along log mu, log nu and a common shift of log psi?
No MCMC. args: data pickle, unseen mode (taylor | exact)"""
import sys, math, pickle
import numpy as np, torch
from bd_reg import RegModel, F64
dev = "cuda"
d = pickle.load(open(sys.argv[1], "rb")); tr = d["truth"]
m = RegModel(d, device=dev, unseen=sys.argv[2] if len(sys.argv) > 2 else "taylor")
P = m.P
phi = torch.zeros(m.n_phi(), dtype=F64, device=dev)
lt = m.slab / math.sqrt(m.slab ** 2 + m.tau0 ** 2)
phi[:P] = torch.as_tensor(tr["beta"], device=dev) / (m.tau0 * lt); phi[2 * P] = math.log(m.tau0)
phi[m.i_u:m.i_mu] = torch.as_tensor(np.asarray(tr["u"]).reshape(-1), device=dev)
phi[m.i_mu], phi[m.i_nu] = math.log(tr["mu"]), math.log(tr["nu"])
phi[m.i_psi:] = torch.log(torch.as_tensor(np.asarray(tr["psi"], float).reshape(-1), device=dev))
N = torch.as_tensor(np.asarray(d["N"])[:m.S], dtype=F64, device=dev)
def parts(ph):
    with torch.no_grad():
        th = m.unpack(ph)
        b, lam, kd = m.rates(th); io = m.iota(N, th, b)
        rows = torch.arange(m.S, device=dev)
        return np.array([float(m.trans_rows(N, lam, kd, io, rows).sum()), float(m.obs(N, th["psi"]).sum()),
                         float(m.unseen_term(N, m.unseen_coef(th, th["psi"], b, kd)).sum())])
base = parts(phi)
print("at truth: trans %.1f obs %.1f unseen %.1f" % tuple(base), flush=True)
dirs = {"log mu": [m.i_mu], "log nu": [m.i_nu], "log psi (all)": list(range(m.i_psi, m.i_psi + m.R * m.W))}
grid = [-0.4, -0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.3, 0.4]
for name, ix in dirs.items():
    rows_ = []
    for s in grid:
        ph = phi.clone(); ph[ix] += s
        rows_.append(parts(ph) - base)
    rows_ = np.array(rows_); tot = rows_.sum(1)
    x = np.array([grid[4], 0.0, grid[5]]); y = np.array([tot[4], 0.0, tot[5]])
    c2, c1, _ = np.polyfit(x, y, 2)
    print(f"{name}: score {c1:+.1f}  curvature {2 * c2:.1f}  -> peak at shift {-c1 / (2 * c2):+.4f} (x{math.exp(-c1 / (2 * c2)):.3f}), sd {1 / math.sqrt(-2 * c2):.4f}")
    print("   shift: " + " ".join(f"{s:+.2f}" for s in grid))
    for k, nm in enumerate(("trans", "obs", "unseen")):
        print(f"   {nm:7s}" + " ".join(f"{v:+.0f}" for v in rows_[:, k]))
