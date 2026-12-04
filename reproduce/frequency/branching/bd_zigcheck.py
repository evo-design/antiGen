"""Is the ZIG assumed density biased for small lineages? (antiGen NOTES s224)

Independent lineages start at 0; immigrants arrive at rate iota, each individual is born at
rate b and dies at rate gamma; y_t ~ Poisson(psi N_t) at each week's end (a mutant genotype's
life in the birth-death model, with iota standing for mu q b N_parent and psi for the
sampling fraction). Data are simulated from the exact one-week transition matrix
(expm of the truncated generator). The log-likelihood over a grid of (iota, psi) is computed
exactly (count-grid filter on 0..K) and with the model's ZIG filter; where each peaks is
compared with the truth.
args: none; env IOTA (0.02), PSI (0.015), B (= gamma), R (20000 lineages), T (44), K (2000), SEED
"""
import os, json
import numpy as np, torch
from antiGen.frequency import branching as br

E = os.environ.get
GAMMA = 7.0 / 3.0
IOTA, PSI, R, T, K = float(E("IOTA", "0.02")), float(E("PSI", "0.015")), int(E("R", "20000")), int(E("T", "44")), int(E("K", "2000"))
B = float(E("B", str(GAMMA)))
dev = "cuda"
F = torch.float64
rng = np.random.default_rng(int(E("SEED", "0")))


def week_matrix(iota):
    """(K+1, K+1) one-week transition of the birth-death-immigration process on 0..K
    (births out of K are blocked; the tail mass is checked separately)."""
    n = torch.arange(K + 1, dtype=F, device=dev)
    Q = torch.zeros(K + 1, K + 1, dtype=F, device=dev)
    up = B * n[:-1] + iota
    down = GAMMA * n[1:]
    Q[torch.arange(K), torch.arange(1, K + 1)] = up
    Q[torch.arange(1, K + 1), torch.arange(K)] = down
    Q -= torch.diag(Q.sum(1))
    return torch.linalg.matrix_exp(Q)


# simulate from the exact weekly transition
M0 = week_matrix(IOTA)
cdf = torch.cumsum(M0, 1).cpu().numpy()
N = np.zeros(R, np.int64)
Y = np.zeros((T, R))
for t in range(T):
    u = rng.random(R)
    N = np.minimum((cdf[N] < u[:, None]).sum(1), K)
    Y[t] = rng.poisson(PSI * N)
tail = float(N.max())
# lineages never sequenced share one likelihood: keep one of them with weight = their number
seen = Y.sum(0) > 0
Y = np.concatenate([Y[:, seen], np.zeros((T, 1))], 1)
wt = torch.as_tensor(np.r_[np.ones(seen.sum()), (~seen).sum()], dtype=F, device=dev)
R_all, R = R, Y.shape[1]
Yt = torch.as_tensor(Y, dtype=F, device=dev)
n = torch.arange(K + 1, dtype=F, device=dev)


def ll_exact(iota, psi, M=None):
    M = week_matrix(iota) if M is None else M
    p = torch.zeros(R, K + 1, dtype=F, device=dev); p[:, 0] = 1
    ll = 0.0
    lpsi = np.log(psi)
    for t in range(T):
        p = p @ M
        y = Yt[t][:, None]
        lw = y * (lpsi + torch.log(n.clamp(min=1e-300)))[None, :] - psi * n[None, :] - torch.lgamma(y + 1)
        lw = torch.where((n[None, :] == 0) & (y > 0), torch.full_like(lw, -torch.inf), lw)
        lw = torch.where((n[None, :] == 0) & (y == 0), torch.zeros_like(lw), lw)
        q = p * torch.exp(lw)
        s = q.sum(1)
        ll += float((wt * torch.log(s)).sum())
        p = q / s[:, None]
    return ll


def ll_zig(iota, psi):
    t64 = lambda v: torch.full((R,), float(v), dtype=F, device=dev)
    la, lb, k, th = t64(0.0), t64(br.NEG), t64(1.0), t64(1.0)
    ll = 0.0
    for t in range(T):
        la, lb, k, th, _ = br.zig_predict(la, lb, k, th, t64(B), t64(GAMMA), t64(iota))
        l, la, lb, k, th = br.zig_update(la, lb, k, th, Yt[t], t64(psi))
        ll += float((wt * l).sum())
    return ll


fac = np.exp(np.linspace(np.log(float(E("FMIN", "0.25"))), np.log(float(E("FMAX", "4"))), int(E("NG", "9"))))
out = dict(iota=IOTA, psi=PSI, b=B, R=R_all, T=T, K=K, max_N=tail, seen=int(seen.sum()), seqs=float(Y.sum()))
for name, fn in (("exact", ll_exact), ("zig", ll_zig)):
    S = np.zeros((len(fac), len(fac)))
    for i, fi in enumerate(fac):
        M = week_matrix(IOTA * fi) if name == "exact" else None
        for j, fj in enumerate(fac):
            S[i, j] = fn(IOTA * fi, PSI * fj, M) if name == "exact" else fn(IOTA * fi, PSI * fj)
    i, j = np.unravel_index(S.argmax(), S.shape)
    jt = int(np.argmin(np.abs(fac - 1)))
    out[name] = dict(iota_hat_over_true=float(fac[i]), psi_hat_over_true=float(fac[j]),
                     iota_hat_over_true_at_true_psi=float(fac[S[:, jt].argmax()]),
                     ll_at_truth=float(S[jt, jt]), ll_max=float(S.max()))
print("RES", json.dumps(out), flush=True)
