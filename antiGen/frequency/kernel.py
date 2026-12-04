"""Novel one-step genotypes for season-ahead forecasts (NOTES s210).

At the cutoff c, each parent p (an existing genotype carrying most of the predicted mass)
proposes children n = p + (site j, aa b) at HA1 sites; only HA1 enters the EMD, so HA2
substitutions would put mass on an identical haplotype. A child's log share follows its
parent, in every region:

    eta_{r,n}(t) = eta_{r,p}(c) + log q_p(j, b) + rho + (f_p + dbeta_n) * s * (t - c) / 52,

with q the mutation kernel (antiGen, or uniform as a control) renormalised over the
allowed candidates, rho one scalar (the log of the children's total mass relative to the
parent at c), and dbeta_n = beta(j, b) - beta(j, a_p) from the fitted site-aa
coefficients (0 for features the model never saw). Shares renormalise over existing and
novel genotypes together. Candidates may be restricted to codon-distance-1 substitutions
(`reach1`) and/or to "novel" states (aa b never observed at site j before the cutoff).
"""
from __future__ import annotations

import glob

import numpy as np
import torch

from . import pools as fp

HA1_LEN = 329
AAS = "ACDEFGHIKLMNPQRSTVWY"


def all_sequences(gd):
    """(G, L) uint8 amino-acid codes of every genotype."""
    return fp.site_matrix(gd.parent, gd.pos, gd.to, gd.root_seq, np.arange(len(gd.root_seq)))


def reach1_matrix():
    """(20, 20) bool: aa a -> b reachable by one nucleotide change in some codon of a."""
    from antiGen.models.codon_fitness_predictor import build_codon_lookup
    lk = build_codon_lookup(AAS, pseudocount=0.01)
    r = (lk > float(np.log(0.01)) + 1e-4).numpy()
    np.fill_diagonal(r, False)
    return r


class AntigenKernel:
    """Mean substitution probabilities of a checkpoint ensemble, cached by sequence."""

    def __init__(self, checkpoints, device="cuda", batch=128):
        from antiGen.models.factory import load_model
        paths = sorted(glob.glob(checkpoints)) if isinstance(checkpoints, str) else list(checkpoints)
        if not paths:
            raise FileNotFoundError(checkpoints)
        self.models = []
        for p in paths:
            m, _ = load_model(p, device=device)
            m.eval()
            self.models.append(m)
        self.aas = self.models[0].config.alphabet.amino_acids
        if self.aas != AAS:
            raise ValueError(f"alphabet {self.aas} != {AAS}")
        self.device, self.batch, self.cache = device, batch, {}

    def probs(self, seqs):
        """(n, L, 20) float64 numpy, mean over the ensemble of each model's substitution
        distribution (wild type 0, rows sum to 1 over (L, 20))."""
        from antiGen.infer import score_batch
        todo = [s for s in dict.fromkeys(seqs) if s not in self.cache]
        for i in range(0, len(todo), self.batch):
            chunk = todo[i:i + self.batch]
            acc = None
            for m in self.models:
                P = score_batch(m, chunk, self.aas, self.device, drop_gap_stop=True).double()
                acc = P if acc is None else acc + P
            acc = (acc / len(self.models)).numpy()
            for s, a in zip(chunk, acc):
                self.cache[s] = a
        return np.stack([self.cache[s] for s in seqs])


def candidate_mask(par_seq, reach1=None, seen=None, sites=HA1_LEN):
    """(P, sites, 20) bool of allowed substitutions for parent sequences (P, L) uint8.
    reach1: (20, 20) bool or None; seen: (sites, 20) bool of site-aa states observed before
    the cutoff (excluded when given)."""
    aidx = np.full(256, -1)
    for i, a in enumerate(AAS):
        aidx[ord(a)] = i
    cur = aidx[par_seq[:, :sites]]                                  # (P, sites), -1 = X/gap
    ok = np.ones((len(par_seq), sites, 20), bool)
    valid = cur >= 0
    ok &= valid[:, :, None]
    cc = np.where(valid, cur, 0)
    ok[np.arange(len(par_seq))[:, None], np.arange(sites)[None, :], cc] = False   # wild type
    if reach1 is not None:
        ok &= reach1[cc] & valid[:, :, None]
    if seen is not None:
        ok &= ~seen[None, :, :]
    return ok, cc


def seen_states(S, gids_before, sites=HA1_LEN):
    """(sites, 20) bool: aa b present at site j in any genotype of gids_before."""
    aidx = np.full(256, -1)
    for i, a in enumerate(AAS):
        aidx[ord(a)] = i
    A = aidx[S[gids_before, :sites]]
    out = np.zeros((sites, 20), bool)
    for j in range(sites):
        v = np.unique(A[:, j])
        out[j, v[v >= 0]] = True
    return out


def feature_lookup(model, root_seq, sites=HA1_LEN):
    """(sites, 20) beta of the site-aa feature (aa != root) in the fitted model, 0 where the
    feature is absent or masked."""
    b = (model.beta * model.fmask).detach().cpu().numpy()
    out = np.zeros((sites, 20))
    ai = {a: i for i, a in enumerate(AAS)}
    for k, n in enumerate(model.inp.feature_names):
        pos, aa = int(n[1:-1]), n[-1]
        if pos < sites and aa in ai:
            out[pos, ai[aa]] = b[k]
    return out


@torch.no_grad()
def forecast_with_novel(model, S, target, clim, cutoff, s, parents, logq, rho, beta_site,
                        keep_novel=4000, extra_df=None):
    """Per-region season distributions over existing + novel genotypes.

    parents: (P,) local indices into the model's genotypes; logq: (P, sites, 20) log kernel
    over the allowed candidates (-inf elsewhere), each row normalised over its allowed set;
    beta_site: (sites, 20) fitted feature coefficients; extra_df: optional (P, sites, 20)
    fitness increments added to the children (e.g. from the antiGen path score).
    Returns (old, new): per region, the season-averaged shares of the existing genotypes
    (G,) and of the children (P, sites * 20), summing to 1 together. Genotypes without
    explicit children carry their children's mass lumped on themselves.
    """
    dev = model.dev
    w0, w1 = target
    tw = torch.arange(w0 - model.inp.t0, w1 - model.inp.t0, dtype=torch.float64, device=dev)
    cr = cutoff - model.inp.t0
    tau = s * (tw - cr) / model.time_scale                                    # (T,)
    f = model.fitness()
    P = len(parents)
    pid = torch.as_tensor(parents, device=dev)
    sites = logq.shape[1]
    # dbeta of each candidate: beta(j, b) - beta(j, a_p)
    bs = torch.as_tensor(beta_site, device=dev)                               # (sites, 20)
    cur = torch.as_tensor(S_cur(S, model.inp.gids[parents], sites), device=dev)   # (P, sites)
    bcur = torch.gather(bs[None].expand(P, -1, -1), 2, cur[:, :, None]).squeeze(2)
    dB = bs[None] - bcur[:, :, None]                                          # (P, sites, 20)
    if extra_df is not None:          # e.g. gamma x the child's own path-score increment
        dB = dB + torch.as_tensor(extra_df, device=dev)
    lq = torch.as_tensor(logq, device=dev).reshape(P, -1)                     # (P, C)
    dB = dB.reshape(P, -1)
    okc = torch.isfinite(lq)
    out_old, out_new = [], []
    # genotypes without explicit children (non-parents, and parents with an empty candidate
    # set) keep their children's mass lumped on themselves: a factor 1 + e^rho, so that only
    # where the mass sits changes, not which genotypes it belongs to.
    lump = torch.zeros(model.G, dtype=torch.float64, device=dev)
    if np.isfinite(rho):
        lump += float(np.log1p(np.exp(rho)))
        has = okc.any(1)
        lump[pid[has]] = 0.0
    for r in range(model.R):
        e_c = model.alpha + model.delta[r] + f * (cr / model.time_scale) + lump  # (G,) at cutoff
        eta_old = e_c[None, :] + f[None, :] * tau[:, None]                     # (T, G)
        # novel: log weight (T, P, C) = e_c[p] + rho + lq + (f_p + dB) tau
        base = e_c[pid] - lump[pid] + rho                                       # (P,)
        lw = (base[None, :, None] + lq[None] + (f[pid][None, :, None] + dB[None]) * tau[:, None, None])
        lw = torch.where(okc[None], lw, torch.full_like(lw, -torch.inf))
        lZ = torch.logaddexp(torch.logsumexp(eta_old, 1), torch.logsumexp(lw.reshape(len(tau), -1), 1))
        wt = torch.as_tensor(clim[r], dtype=torch.float64, device=dev)
        wt = wt / wt.sum()
        old = (torch.exp(eta_old - lZ[:, None]) * wt[:, None]).sum(0)          # (G,)
        new = (torch.exp(lw - lZ[:, None, None]) * wt[:, None, None]).sum(0)   # (P, C)
        out_old.append(old)
        out_new.append(new)
    return out_old, out_new


def S_cur(S, gids, sites):
    """(P, sites) aa indices (0..19; X/gap mapped to 0) of genotypes gids."""
    aidx = np.full(256, 0)
    for i, a in enumerate(AAS):
        aidx[ord(a)] = i
    return aidx[S[gids, :sites]]


def path_scores(gd, S, K, gids, sites=None, min_date=None, control=None):
    """antiGen path score of each genotype in gids (NOTES s210): z-scored log q of every edge
    on its root-to-genotype path (log q of the edge's mutation given its parent's sequence,
    under kernel K), summed. Edges whose mutation is not an amino acid are skipped.
    Returns (A (len(gids),), per-edge dict child -> log q)."""
    anc = set()
    for g in gids:
        g = int(g)
        while g > 0 and g not in anc:
            anc.add(g)
            g = int(gd.parent[g])
    edges = np.array(sorted(anc))
    par = gd.parent[edges]
    up = np.unique(par)
    P = K.probs(["".join(map(chr, S[u])) for u in up])               # (U, L, 20)
    row = {int(u): i for i, u in enumerate(up)}
    ai = {a: i for i, a in enumerate(AAS)}
    lq = {}
    for e, u in zip(edges, par):
        b = ai.get(str(gd.to[e]))
        if b is None:
            continue
        lq[int(e)] = float(np.log(max(P[row[int(u)], int(gd.pos[e]), b], 1e-30)))
    v = np.array(list(lq.values()))
    mu, sd = v.mean(), v.std() + 1e-12
    path_scores.last_norm = (mu, sd)
    z = {e: (x - mu) / sd for e, x in lq.items()
         if min_date is None or gd.subtree_first[e] >= min_date}   # recent edges only
    if control == "shuffle":      # placebo: the same z values, permuted across edges
        keys = list(z)
        vals = np.random.default_rng(0).permutation([z[e] for e in keys])
        z = dict(zip(keys, vals))
    elif control == "depth":      # placebo: every edge counts 1 (path length)
        z = {e: 1.0 for e in z}
    memo = {0: 0.0}

    def score(g):
        path = []
        while g not in memo:
            path.append(g)
            g = int(gd.parent[g])
        acc = memo[g]
        for h in reversed(path):
            acc += z.get(h, 0.0)
            memo[h] = acc
        return memo[path[0]] if path else acc

    return np.array([score(int(g)) for g in gids]), lq
