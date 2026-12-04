"""Cross-immunity with learned site weights (NOTES s222).

Distance from genotype g to a previously circulating HA1 class h, weighted per HA1 site:

    d_theta(g, h) = sum_j theta_j 1[g_j != h_j],   theta_j >= 0  (lasso; sites learned),

immunity against g at week t from the exposure m_h(t) (h's pooled share among sequences in
[t - lag - span, t - lag)):

    I_g(t) = sum_h m_h(t) exp(-d_theta(g, h))   in (0, 1],

and g's growth is f_g - C I_g(t). At theta = 0 every genotype has I = sum_h m_h, which
cancels in the softmax, so the term only acts through differences. With one-hot residues,
d_theta = (V_g theta) . V_h - (X_g theta) . X_h over the (site, aa) columns present among the
classes (V: residue known), so no (n, H, sites) tensor is ever built, and any query
sequence's distance is exact (a residue absent from every class cannot match one).

A substitution j: a -> b of g changes the immunity, with exposure frozen, by

    dI = (e^{-theta_j} - 1) S_{g,j,a} + (e^{theta_j} - 1) S_{g,j,b},
    S_{g,j,x} = sum_{h: h_j = x} m_h exp(-d_theta(g, h)),

which depends on g's whole background, so it is computed per current sequence (`step_delta`).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from .kernel import AAS, HA1_LEN

_F64 = torch.float64
_AIDX = np.full(256, -1, np.int64)
for _i, _a in enumerate(AAS):
    _AIDX[ord(_a)] = _i


def aa_np(seqs):
    """uint8 letters (n, L) -> int64 (n, L) aa indices, -1 for gaps / ambiguous."""
    return _AIDX[np.asarray(seqs, np.uint8)]


def ha1_classes(S_ha1, C):
    """Distinct HA1s and their weekly counts: (U (n_cls, 329) uint8, Kc (n_cls, T) csr,
    cls (G,) class of each genotype) from genotype sequences S_ha1 (G, 329) and counts C (G, T)."""
    U, cls = np.unique(S_ha1, axis=0, return_inverse=True)
    cls = np.asarray(cls).ravel()
    P = sp.csr_matrix((np.ones(len(cls)), (cls, np.arange(len(cls)))), shape=(len(U), len(cls)))
    return U, (P @ sp.csr_matrix(C)).tocsr(), cls


def exposure(Kc, weeks, lag=4, span=52, min_count=1):
    """Exposure shares m_h(t) for t in `weeks` (increasing ints): h's share of the sequences
    in [t - lag - span, t - lag). Returns (cls (H,) class ids with any count in the union of
    those intervals and >= min_count, M (H, len(weeks)) float64, columns summing to 1 or 0)."""
    weeks = np.asarray(weeks)
    lo, hi = int(weeks.min()) - lag - span, int(weeks.max()) - lag
    if lo < 0:
        raise ValueError("exposure interval starts before the data")
    sub = Kc[:, lo:hi].toarray()
    cls = np.flatnonzero(sub.sum(1) >= min_count)
    cs = np.concatenate([np.zeros((len(cls), 1)), np.cumsum(sub[cls], 1)], 1)    # cs[:, k] = sum of [lo, lo + k)
    a, b = weeks - lag - span - lo, weeks - lag - lo
    M = cs[:, b] - cs[:, a]
    tot = M.sum(0, keepdims=True)
    return cls, np.divide(M, tot, out=np.zeros_like(M), where=tot > 0)


class Kernel:
    """Cross-immunity kernel against a fixed set of exposure classes (HA1 aa indices
    (H, 329), -1 unknown). All methods take query aa indices (n, 329) long on device."""

    def __init__(self, cls_aa, device="cuda", dtype=_F64):
        cls_aa = np.asarray(cls_aa)
        self.dev, self.dtype = device, dtype
        H, L = cls_aa.shape
        rows, sites = np.nonzero(cls_aa >= 0)
        col = sites * 20 + cls_aa[rows, sites]
        self.cols = np.unique(col)                                    # (site, aa) present among classes
        cmap = -np.ones(L * 20, np.int64)
        cmap[self.cols] = np.arange(len(self.cols))
        self.cmap = torch.as_tensor(cmap, device=device)
        self.col_site = torch.as_tensor(self.cols // 20, device=device)
        self.Xh = torch.zeros(H, len(self.cols), dtype=dtype, device=device)
        self.Xh[torch.as_tensor(rows, device=device), torch.as_tensor(cmap[col], device=device)] = 1.0
        self.Vh = torch.as_tensor(cls_aa >= 0, dtype=dtype, device=device)          # (H, 329)
        self.H, self.L = H, L

    def _onehot(self, q):
        """q (n, 329) long -> (Xq (n, ncol), Vq (n, 329)) over the kernel's columns."""
        n = len(q)
        Vq = (q >= 0).to(self.dtype)
        c = torch.arange(self.L, device=q.device)[None, :] * 20 + q.clamp(min=0)
        ci = self.cmap[c]
        ok = (q >= 0) & (ci >= 0)
        Xq = torch.zeros(n, len(self.cols), dtype=self.dtype, device=q.device)
        r = torch.arange(n, device=q.device)[:, None].expand(-1, self.L)
        Xq[r[ok], ci[ok]] = 1.0
        return Xq, Vq

    def distance(self, theta, q):
        """(n, H) d_theta(q, h)."""
        Xq, Vq = self._onehot(q)
        theta = theta.to(self.dtype)
        return (Vq * theta[None]) @ self.Vh.T - (Xq * theta[self.col_site][None]) @ self.Xh.T

    def immunity(self, theta, q, M, chunk=4096):
        """(n, T) I = exp(-d) @ M for exposure shares M (H, T)."""
        return torch.cat([torch.exp(-self.distance(theta, q[i:i + chunk])) @ M
                          for i in range(0, len(q), chunk)])

    @torch.no_grad()
    def step_delta(self, theta, q, m, chunk=2048):
        """(n, 329, 20) dI of every substitution (j, b) of q (frozen exposure m (H,)); 0 at q's
        own residue and at unknown sites."""
        theta = theta.to(self.dtype)
        out = []
        et = torch.exp(-theta)[None, :, None]
        for i in range(0, len(q), chunk):
            qq = q[i:i + chunk]
            w = torch.exp(-self.distance(theta, qq)) * m[None, :]                  # (n, H)
            Sc = w @ self.Xh                                                        # (n, ncol)
            S = torch.zeros(len(qq), self.L * 20, dtype=self.dtype, device=qq.device)
            S[:, torch.as_tensor(self.cols, device=qq.device)] = Sc
            S = S.view(len(qq), self.L, 20)
            Sa = S.gather(2, qq.clamp(min=0)[:, :, None])                           # (n, 329, 1)
            dI = (et - 1.0) * Sa + (1.0 / et - 1.0) * S
            dI.scatter_(2, qq.clamp(min=0)[:, :, None], 0.0)
            dI = dI * (qq >= 0)[:, :, None]
            out.append(dI)
        return torch.cat(out)


class Immunity:
    """Training-side bundle for RegionalMLR: the kernel, the window genotypes' HA1s (deduped)
    and exposure shares at the window weeks t0..c (T + 1 columns; the last is the cutoff)."""

    def __init__(self, kernel, g_aa, g_map, M, C, lam, site_mask=(), time_scale=52.0):
        self.kernel = kernel
        self.g_aa = g_aa                     # (Gu, 329) long on device
        self.g_map = g_map                   # (G,) long: window genotype -> row of g_aa
        self.M = M                           # (H, T + 1) float64 on device
        self.C, self.lam = float(C), float(lam)
        self.fmask = np.ones(HA1_LEN)
        self.fmask[[j for j in site_mask if j < HA1_LEN]] = 0.0
        self.time_scale = time_scale

    def cumulative(self, theta):
        """(G, T + 1) J(t) = sum_{s < t} I(s) / time_scale, t = 0..T (J(0) = 0)."""
        I = self.kernel.immunity(theta, self.g_aa, self.M[:, :-1])                    # (Gu, T)
        J = torch.cat([torch.zeros_like(I[:, :1]), torch.cumsum(I, 1)], 1) / self.time_scale
        return J[self.g_map]

    @torch.no_grad()
    def at_cutoff(self, theta):
        """(G,) immunity I_g(c) with the exposure at the cutoff."""
        return self.kernel.immunity(theta, self.g_aa, self.M[:, -1:])[:, 0][self.g_map]


def build(gd_seqs_ha1, C_full, gids, t0, c, C, lam, site_mask=(), lag=4, span=52, device="cuda"):
    """Immunity bundle for a window [t0, c): gd_seqs_ha1 (G_full, 329) uint8 HA1 letters of every
    tree genotype, C_full (G_full, T) pooled weekly counts, gids the window genotypes.
    Returns (Immunity, info)."""
    U, Kc, _ = ha1_classes(gd_seqs_ha1, C_full)
    cls, M = exposure(Kc, np.arange(t0, c + 1), lag=lag, span=span)
    ker = Kernel(aa_np(U[cls]), device=device)
    g_u, g_map = np.unique(np.asarray(gd_seqs_ha1)[gids], axis=0, return_inverse=True)
    imm = Immunity(ker, torch.as_tensor(aa_np(g_u), device=device),
                   torch.as_tensor(np.asarray(g_map).ravel(), device=device),
                   torch.as_tensor(M, dtype=_F64, device=device), C, lam, site_mask)
    return imm, dict(n_exposure_classes=int(len(cls)), n_cols=int(len(ker.cols)), n_window_ha1=int(len(g_u)))
