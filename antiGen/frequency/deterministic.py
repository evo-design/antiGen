"""The no-drift (large-N_e) limit of the frequency model (NOTES s203).

Conditional on N_e and the emergence times tau, genotype shares are deterministic:
genotype g enters at tau_g with share 1/N_e and is tilted by its fitness thereafter,

    x_g(t) ∝ (1/N_e) exp(G f_g (t - tau_g)),   renormalised over the genotypes alive at t,

so log x_g(t) = a_g + G f_g t - log Z(t): multinomial logistic regression whose slopes
are additive in (site, aa) features (f = features @ beta) and whose intercepts are
structured by (N_e, tau_g). There is no latent state, so the likelihood is exact:

  * emission: sequences per week ~ Multinomial(n_t, x(t));
  * emergence: introductions of g's mutation from its parent at rate
    theta x_parent(t) q_g per week (theta = mu N_e, q_g antiGen's probability of the
    mutation from the parent's sequence), the observed one the first of them; with no
    drift every introduction establishes, so
        log p(tau_g) = log theta + log x_parent(tau_g) + log q_g
                       - theta q_g int_{tau_parent}^{tau_g} x_parent(u) du;
  * beta: L1 penalty (lasso), smoothed as lasso * sum sqrt(beta^2 + eps^2) so Adam can
    optimise it (a proximal step does not mix with Adam's rescaled updates: the shrink
    lr * lasso swamps a normalised step of size lr and pins beta at 0).

N_e here is not a drift scale -- there is no drift -- but the founding size of a new
genotype, which with tau_g sets its intercept.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import data as fd

_F64 = torch.float64


# --------------------------------------------------------------------- antiGen q ----

def antigen_log_q(gd: fd.GenotypeData, checkpoints, device="cuda", batch=256, cache=None):
    """log q_g = log P_antiGen(g's mutation | parent's sequence), CV-averaged; root: 0.

    Scores every genotype that has children once (all models, mean probability).
    """
    if cache and Path(cache).exists():
        return np.load(cache)
    from antiGen.infer import score_batch
    from antiGen.models.factory import load_model
    parents = np.unique(gd.parent[1:])
    seqs = {}
    # Sequences by a DFS carrying the current sequence (sequence() walks the path).
    kids = gd.children()
    cur = list(gd.root_seq)
    stack = [(0, None)]
    while stack:
        g, undo = stack.pop()
        if g < 0:
            site, old = undo
            cur[site] = old
            continue
        if g > 0:
            site = int(gd.pos[g])
            stack.append((-1, (site, cur[site])))
            cur[site] = str(gd.to[g])
        if kids[g]:
            seqs[g] = "".join(cur)
        for c in kids[g]:
            stack.append((c, None))
    order = list(parents)
    probs_sum = None
    paths = sorted(glob.glob(checkpoints)) if isinstance(checkpoints, str) else list(checkpoints)
    for path in paths:
        model, _ = load_model(path, device=device)
        model.eval()
        aas = model.config.alphabet.amino_acids
        out = []
        for i in range(0, len(order), batch):
            chunk = [seqs[p] for p in order[i:i + batch]]
            out.append(score_batch(model, chunk, aas, device, drop_gap_stop=True))
        P = torch.cat(out).double()  # (n_parents, L, E)
        probs_sum = P if probs_sum is None else probs_sum + P
        del model
    P = probs_sum / len(paths)
    row = {p: i for i, p in enumerate(order)}
    aa_idx = {c: i for i, c in enumerate(aas)}
    logq = np.zeros(gd.G)
    for g in range(1, gd.G):
        logq[g] = math.log(max(P[row[int(gd.parent[g])], int(gd.pos[g]), aa_idx[str(gd.to[g])]].item(),
                               1e-30))
    if cache:
        np.save(cache, logq)
    return logq


# -------------------------------------------------------------------------- model ----

@dataclasses.dataclass
class Prepared:
    parent: torch.Tensor     # (G,) long, -1 at root
    depth_levels: list       # list of LongTensors: genotypes at each depth >= 1
    U: torch.Tensor          # (G,) upper bound on tau, weeks from origin
    logq: torch.Tensor       # (G,)
    X: "torch.sparse"        # (G, F) features
    obs_t: torch.Tensor
    obs_g: torch.Tensor
    obs_y: torch.Tensor
    T: int
    keep: np.ndarray         # original genotype ids kept
    feature_names: list


def prepare(gd: fd.GenotypeData, logq, device="cuda", end_week=None):
    """Drop backbone-only subtrees (no placed sequence below them) and move to device."""
    U_years = gd.subtree_first
    keep = np.flatnonzero(~np.isnan(U_years))
    remap = -np.ones(gd.G, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    parent = np.where(gd.parent[keep] >= 0, remap[np.maximum(gd.parent[keep], 0)], -1)
    assert (parent[1:] >= 0).all() and (parent[1:] < np.arange(1, len(keep))).all()
    # U_g: the end of the first week with a sequence anywhere in g's subtree, taken from
    # the counts themselves so tau_g can never fall after a week g is observed in. (A
    # genotype entering in week t is part of week t's population.)
    Cc = gd.counts[keep].tocsr()
    first_week = np.full(len(keep), np.inf)
    nz = np.diff(Cc.indptr) > 0
    first_week[nz] = [Cc.indices[Cc.indptr[i]:Cc.indptr[i + 1]].min() for i in np.flatnonzero(nz)]
    for g in range(len(keep) - 1, 0, -1):
        first_week[parent[g]] = min(first_week[parent[g]], first_week[g])
    U = first_week + 0.999
    depth = np.zeros(len(keep), dtype=np.int64)
    for g in range(1, len(keep)):
        depth[g] = depth[parent[g]] + 1
    levels = [torch.as_tensor(np.flatnonzero(depth == d), device=device)
              for d in range(1, depth.max() + 1)]
    C = gd.counts[keep].tocoo()
    t_mask = np.ones(len(C.data), dtype=bool) if end_week is None else C.col < end_week
    T = gd.T if end_week is None else min(gd.T, end_week)
    Xs = gd.features[keep].tocoo()
    X = torch.sparse_coo_tensor(np.vstack([Xs.row, Xs.col]), Xs.data.astype(np.float64),
                                size=Xs.shape, device=device).coalesce()
    return Prepared(
        parent=torch.as_tensor(parent, device=device),
        depth_levels=levels,
        U=torch.as_tensor(U, dtype=_F64, device=device),
        logq=torch.as_tensor(logq[keep], dtype=_F64, device=device),
        X=X,
        obs_t=torch.as_tensor(C.col[t_mask], device=device),
        obs_g=torch.as_tensor(C.row[t_mask], device=device),
        obs_y=torch.as_tensor(C.data[t_mask].astype(np.float64), device=device),
        T=T, keep=keep, feature_names=gd.feature_names)


class NoDriftModel(torch.nn.Module):
    def __init__(self, prep: Prepared, G_per_week=2.0, log_Ne=math.log(1e4),
                 log_theta=0.0, tau_init=0.9):
        super().__init__()
        self.p = prep
        self.Gw = G_per_week
        Gn = len(prep.parent)
        self.beta = torch.nn.Parameter(torch.zeros(prep.X.shape[1], dtype=_F64, device=prep.U.device))
        self.log_Ne = torch.nn.Parameter(torch.tensor(log_Ne, dtype=_F64, device=prep.U.device))
        self.log_theta = torch.nn.Parameter(torch.tensor(log_theta, dtype=_F64, device=prep.U.device))
        z0 = math.log(tau_init / (1 - tau_init))
        self.z = torch.nn.Parameter(torch.full((Gn,), z0, dtype=_F64, device=prep.U.device))

    def tau(self):
        """tau_0 = 0; tau_g = tau_parent + sigmoid(z_g) (U_g - tau_parent), by depth."""
        p = self.p
        tau = torch.zeros_like(p.U)
        s = torch.sigmoid(self.z)
        for lev in p.depth_levels:
            tp = tau[p.parent[lev]]
            span = (p.U[lev] - tp).clamp(min=0)
            tau = tau.index_put((lev,), tp + s[lev] * span)
        return tau

    def forward(self):
        p = self.p
        f = torch.sparse.mm(p.X, self.beta[:, None])[:, 0]  # (G,) per generation
        tau = self.tau()
        k = torch.floor(tau).long().clamp(max=p.T - 1)
        k[0] = -1  # the root is alive from the start
        log_inv_Ne = -self.log_Ne
        logu = torch.full_like(tau, -math.inf)
        logu = torch.where(torch.arange(len(tau), device=tau.device) == 0, torch.zeros_like(tau), logu)
        rows = []
        growth = self.Gw * f
        for t in range(p.T):
            enter = k == t
            entry = log_inv_Ne + growth * (t + 1 - tau)
            logu = torch.where(enter, entry, logu + growth)
            logu = logu - torch.logsumexp(logu, 0)
            rows.append(logu)
        LX = torch.stack(rows)  # (T, G) log shares at the end of each week
        ll_obs = (p.obs_y * LX[p.obs_t, p.obs_g]).sum()

        # Emergence-time likelihood, genotypes 1..G-1.
        g = torch.arange(1, len(tau), device=tau.device)
        par = p.parent[g]
        theta = torch.exp(self.log_theta)
        xs = torch.exp(LX)  # (T, G)
        cum = torch.cumsum(xs, 0)  # cum[t] = sum_{s<=t} x(s)

        def C(tq, cols):
            """int_0^tq x_cols(u) du with x piecewise constant on weeks (x(s) on [s, s+1))."""
            kk = torch.floor(tq).long().clamp(0, p.T - 1)
            before = torch.where(kk > 0, cum[(kk - 1).clamp(min=0), cols], torch.zeros_like(tq))
            return before + (tq - kk) * xs[kk, cols]

        kg = torch.floor(tau[g]).long().clamp(0, p.T - 1)
        log_x_par = LX[kg, par]
        integral = (C(tau[g], par) - C(tau[par], par)).clamp(min=0)
        ll_emerge = (self.log_theta + log_x_par + p.logq[g] - theta * torch.exp(p.logq[g]) * integral).sum()
        return ll_obs, ll_emerge, LX, tau, f


def fit(model: NoDriftModel, iters=600, lr=0.05, lasso=10.0, log_every=50, lr_beta=None,
        eps=1e-4, tol=1e-3, neutral=False):
    lr_beta = lr_beta or lr * 0.02
    if neutral:  # beta held at 0: the drift-free model with no selection, as a baseline
        model.beta.requires_grad_(False)
        lasso = 0.0
    opt = torch.optim.Adam(([] if neutral else [{"params": [model.beta], "lr": lr_beta}]) + [
        {"params": [model.log_Ne, model.log_theta], "lr": lr},
        {"params": [model.z], "lr": lr},
    ])
    hist = []
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad()
        ll_obs, ll_em, _, _, _ = model()
        pen_t = lasso * torch.sqrt(model.beta ** 2 + eps ** 2).sum()
        loss = -(ll_obs + ll_em) + pen_t
        loss.backward()
        opt.step()
        pen = pen_t.item()
        hist.append((it, ll_obs.item(), ll_em.item(), pen))
        if it % log_every == 0 or it == iters - 1:
            print(f"it {it:5d}  ll_obs {ll_obs.item():.1f}  ll_emerge {ll_em.item():.1f}  "
                  f"pen {pen:.1f}  N_e {math.exp(model.log_Ne.item()):.3g}  "
                  f"theta {math.exp(model.log_theta.item()):.3g}  "
                  f"|beta|>{tol:g}: {(model.beta.abs() > tol).sum().item()}  "
                  f"max|beta| {model.beta.abs().max().item():.3g}  {time.time() - t0:.0f}s", flush=True)
    return hist


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fit the no-drift frequency model (NOTES s203)")
    ap.add_argument("--build", required=True, help="antiGen-data dir with genotypes/tips/examples")
    ap.add_argument("--checkpoints", required=True, help="glob of antiGen checkpoints for q")
    ap.add_argument("--origin", default="2008-07-07")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--lasso", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--neutral", action="store_true", help="hold beta at 0 (no selection)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gd = fd.load(a.build, origin=a.origin)
    logq = antigen_log_q(gd, a.checkpoints, cache=str(out / "logq.npy"))
    prep = prepare(gd, logq)
    model = NoDriftModel(prep)
    hist = fit(model, iters=a.iters, lr=a.lr, lasso=a.lasso, neutral=a.neutral)
    with torch.no_grad():
        ll_obs, ll_em, LX, tau, f = model()
    torch.save({"beta": model.beta.detach().cpu(), "log_Ne": model.log_Ne.item(),
                "log_theta": model.log_theta.item(), "tau": tau.cpu(), "f": f.cpu(),
                "keep": prep.keep, "hist": hist, "args": vars(a)}, out / "fit.pt")
    beta = model.beta.detach().cpu().numpy()
    top = np.argsort(-np.abs(beta))[:40]
    with open(out / "summary.json", "w") as fh:
        json.dump({"ll_obs": ll_obs.item(), "ll_emerge": ll_em.item(),
                   "N_e": math.exp(model.log_Ne.item()), "theta": math.exp(model.log_theta.item()),
                   "beta_above_1e-3": int((np.abs(beta) > 1e-3).sum()),
                   "top_beta": [(prep.feature_names[j], float(beta[j])) for j in top]}, fh, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
