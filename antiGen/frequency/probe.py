"""A linear fitness head on frozen antiGen embeddings, fitted inside the regional MLR
(NOTES s213).

antiGen maps a sequence to a d-dimensional embedding h_m(j | seq) per site j for each
ensemble member m, and its mutation head is one linear layer on it. The fitness head is a
second linear layer on the same embeddings (concatenated over the ensemble, each dimension
divided by its sd over the window's edges):

    phi(j, b | seq) = W_b . h(j | seq) + c_b,

the fitness effect (per year) of substituting amino acid b at site j of seq. A genotype's
fitness sums phi over the substitutions on its path from the root, each taken at its
parent's sequence:

    f_g = x_g . beta + sum_{e in path(g)} phi(j_e, b_e | seq(parent_e)) = x_g . beta + B_g . theta,

so the head enters the MLR as dense features B (G, 20 (D + 1)) with coefficients
theta = (W, c), ridge-penalised. antiGen itself is not trained. Edges at masked sites and
non-amino-acid edges are skipped (phi = 0 there, also for novel children).
"""
from __future__ import annotations

import numpy as np
import torch

from .kernel import AAS


def ancestor_edges(gd, gids):
    """Sorted array of every edge (child genotype id) on the root paths of gids."""
    anc = set()
    for g in gids:
        g = int(g)
        while g > 0 and g not in anc:
            anc.add(g)
            g = int(gd.parent[g])
    return np.array(sorted(anc))


@torch.no_grad()
def edge_embeddings(raw, gd, S, edges, mask_sites=(), batch=256):
    """Embeddings at each edge's site in its parent's sequence.

    Returns He (E', M*D) float32 torch, b (E',) long aa index, kept edge ids (E',)."""
    ai = {a: i for i, a in enumerate(AAS)}
    ms = set(int(j) for j in mask_sites)
    keep = [e for e in edges if str(gd.to[e]) in ai and int(gd.pos[e]) not in ms]
    keep = np.array(keep, dtype=np.int64)
    par = gd.parent[keep]
    up, inv = np.unique(par, return_inverse=True)
    pos = torch.as_tensor(gd.pos[keep].astype(np.int64), device=raw.device)
    inv_t = torch.as_tensor(inv, device=raw.device)
    out = torch.empty(len(keep), raw.width, device=raw.device)
    order = torch.argsort(inv_t)
    inv_s, pos_s = inv_t[order], pos[order]
    for i in range(0, len(up), batch):
        seqs = torch.as_tensor(S[up[i:i + batch]], device=raw.device)
        H = raw.embed(seqs)                                              # (n, L, M*D)
        a = int(torch.searchsorted(inv_s, i))
        b = int(torch.searchsorted(inv_s, i + batch))
        out[order[a:b]] = H[inv_s[a:b] - i, pos_s[a:b]]
    b = torch.as_tensor([ai[str(gd.to[e])] for e in keep], device=raw.device)
    return out, b, keep


def design(gd, gids, keep, He, b, scale):
    """B (G, 20 (D + 1)) float64 torch: per aa block, the sum over g's path edges with that
    target aa of [h_e / scale, 1]."""
    dev = He.device
    col = {int(e): i for i, e in enumerate(keep)}
    rows, cols = [], []
    for r, g in enumerate(gids):
        g = int(g)
        while g > 0:
            i = col.get(g)
            if i is not None:
                rows.append(r)
                cols.append(i)
            g = int(gd.parent[g])
    P = torch.sparse_coo_tensor(np.vstack([rows, cols]), np.ones(len(rows)), (len(gids), len(keep)),
                                dtype=torch.float64, device=dev).coalesce()
    D = He.shape[1]
    Hs = torch.cat([(He / scale).double(), torch.ones(len(He), 1, dtype=torch.float64, device=dev)], 1)
    B = torch.zeros(len(gids), 20, D + 1, dtype=torch.float64, device=dev)
    for a in range(20):
        sel = b == a
        if sel.any():
            V = torch.zeros(len(keep), D + 1, dtype=torch.float64, device=dev)
            V[sel] = Hs[sel]
            B[:, a] = torch.sparse.mm(P, V)
    return B.reshape(len(gids), -1)


def head_from_theta(theta, scale):
    """theta (20 (D + 1),) -> (W (20, D) acting on raw embeddings, c (20,))."""
    D = len(scale)
    t = theta.reshape(20, D + 1)
    return (t[:, :D] / scale[None, :]).float(), t[:, D].float()
