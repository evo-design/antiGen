"""Log score of a season-ahead forecast over HA1 haplotypes, with novel genotypes up to K
substitutions from the window's genotypes (NOTES s212).

Forecast. In region r and target week t, genotype g of the fitted regional MLR carries
log mass a_rg(t) = e_rg(c) + f_g tau_t, with e_rg(c) its log share at the cutoff and
tau_t = s (t - c) / 52. A mutation path p = (m_1, ..., m_d) from g (HA1 substitutions,
each drawn from a kernel q over the sites and amino acids allowed at the current
sequence) adds

    d rho + sum_k log q(m_k | seq_{k-1}) + F_p tau_t,

where F_p is the path's fitness increment (sum over steps of beta(j, b) - beta(j, a); plus
gamma z(m_k) / sd(A) per step when the model carries the antiGen path score). Paths of
length 0..K are kept. Because q sums to 1 at every step, the normaliser is

    Z_r(t) = sum_g exp(a_rg(t)) sum_{d=0..K} e^{d rho} E_{g,d}(t),
    E_{g,d}(t) = E_{p ~ q, |p| = d}[exp(F_p tau_t)],

so E_{g,0} = 1, E_{g,1} is computed exactly, and E_{g,d >= 2} is estimated by sampling
paths from q (Monte Carlo); at s = 0 every E is 1 and Z is exact.

Score. The probability of target haplotype h sums the paths that end on h's HA1 from
every window genotype within K substitutions (each changed site once: minimal paths;
longer paths with a detour or a revert are dropped, which removes a factor of order
e^rho q per extra step). All d! orderings are summed exactly by a dynamic programme over
the 2^d subsets of h's substitutions. Week shares are averaged with the climatological
weights, regions are mixed as in the EMD targets, and the score is the target-weighted
mean of log P(h) over target haplotypes within K of the window (the rest are masked for
every method alike).
"""
from __future__ import annotations

import numpy as np
import torch

from .kernel import AAS, HA1_LEN

_AIDX = np.full(256, -1, np.int64)
for _i, _a in enumerate(AAS):
    _AIDX[ord(_a)] = _i
_ALET = torch.as_tensor(np.frombuffer(AAS.encode(), np.uint8).copy())


def aa_index(seqs):
    """uint8 letters (n, L) torch -> long (n, L) indices into AAS, -1 for anything else."""
    return torch.as_tensor(_AIDX, device=seqs.device)[seqs.long()]


class AntigenRaw:
    """Ensemble-mean antiGen substitution probabilities at the HA1 sites, kept on the GPU
    and not cached: (n, 329, 20) float32, the full-length distribution (wild type 0)
    restricted to HA1, not renormalised. Optionally also a linear fitness head on the
    concatenated per-site embeddings (NOTES s213; set_head)."""

    def __init__(self, checkpoints=None, device="cuda", batch=512, models=None, full=False):
        """full: keep every site (n, L, 20) instead of the HA1 sites (NOTES s224).
        checkpoints: glob or list of antiGen checkpoints; or models: any list of modules
        with forward(aa_idx) -> (n, L, 20) logits (e.g. the statistical baselines,
        stat_kernels.build; NOTES s214), averaged the same way."""
        if models is None:
            from .kernel import AntigenKernel
            models = AntigenKernel(checkpoints, device=device).models
        self.models, self.device, self.batch = list(models), device, batch
        self.sites = None if full else HA1_LEN
        self.width = sum(getattr(getattr(m, "output_proj", None), "in_features", 0) for m in self.models)
        self.calls = 0
        self.head = None

    def set_head(self, W, c, zero_sites=()):
        """W (20, M*D), c (20,): phi(j, b) = W_b . h(j) + c_b on raw embeddings; phi = 0 at
        zero_sites (e.g. masked egg-passage sites)."""
        z = torch.ones(HA1_LEN, 1, device=self.device)
        z[[j for j in zero_sites if j < HA1_LEN]] = 0.0
        self.head = (W.to(self.device), c.to(self.device), z)

    def _hidden(self, m, idx):
        x = m.aa_embedding(idx) + m.pos_encoding
        return m.transformer(x)

    @torch.no_grad()
    def embed(self, seqs):
        """(n, L, M*D) float32 per-site embeddings, concatenated over the ensemble."""
        idx = aa_index(seqs.to(self.device))
        return torch.cat([self._hidden(m, idx) for m in self.models], 2)

    @torch.no_grad()
    def probs_phi(self, seqs, want_phi=True):
        from antiGen.eval_utils import compute_probs
        idx_all = aa_index(seqs.to(self.device))
        if (idx_all < 0).any():
            raise ValueError("sequence outside the 20-letter alphabet")
        out, phis = [], []
        for i in range(0, len(idx_all), self.batch):
            idx = idx_all[i:i + self.batch]
            acc, hs = None, []
            for m in self.models:
                if want_phi and self.head is not None:
                    h = self._hidden(m, idx)
                    logits = m.output_proj(h)
                else:
                    logits = m(idx)
                p = compute_probs(logits.float(), None, idx)
                p = p.scatter(2, idx.unsqueeze(-1), 0.0)
                p = p / p.sum((1, 2), keepdim=True).clamp(min=1e-12)
                ps = p[:, :self.sites]
                acc = ps if acc is None else acc + ps
                if want_phi and self.head is not None:
                    hs.append(h[:, :HA1_LEN])
            out.append(acc / len(self.models))
            if hs:
                W, c, z = self.head
                phis.append((torch.cat(hs, 2) @ W.T + c[None, None, :]) * z[None])
        self.calls += len(idx_all)
        P = torch.cat(out) if out else torch.zeros(0, self.sites or seqs.shape[1], 20, device=self.device)
        phi = torch.cat(phis) if phis else None
        return P, phi

    def __call__(self, seqs):
        return self.probs_phi(seqs, want_phi=False)[0]


class StepTables:
    """log q and the fitness increment dF of every allowed HA1 substitution of a sequence.

    kernel: 'antigen' | 'antigen_nt1' | 'uniform' | 'uniform_nt1'
    beta_site: (329, 20) fitted site-aa coefficients (root-relative; 0 for the root aa and
    for unseen features). zcoef, z_mu, z_sd: the antiGen path-score term of each step,
    zcoef * (log p_antiGen(j, b) - z_mu) / z_sd (zcoef = gamma / sd(A); 0 for the plain
    regression). raw: AntigenRaw, needed for the antiGen kernels and when zcoef != 0.
    """

    def __init__(self, kernel, beta_site, raw=None, reach1=None, zcoef=0.0, z_mu=0.0, z_sd=1.0,
                 device="cuda", probe=False, imm_step=None):
        # imm_step: optional callable, aa indices (n, 329) long -> (n, 329, 20) fitness
        # increment of each substitution from cross-immunity (NOTES s222)
        self.imm_step = imm_step
        self.kernel, self.raw, self.zcoef, self.z_mu, self.z_sd = kernel, raw, float(zcoef), z_mu, z_sd
        self.probe = probe           # add raw's fitness head phi(j, b | seq) to dF (NOTES s213)
        self.beta = torch.as_tensor(beta_site, dtype=torch.float32, device=device)
        self.reach1 = None if reach1 is None else torch.as_tensor(reach1, device=device)
        self.device = device
        if (kernel.startswith("antigen") or self.zcoef != 0.0 or probe) and raw is None:
            raise ValueError("antiGen probabilities needed")
        if probe and raw.head is None:
            raise ValueError("raw has no fitness head")

    def allowed(self, cur):
        """cur (n, 329) long aa index -> (n, 329, 20) bool."""
        n = len(cur)
        valid = cur >= 0
        cc = cur.clamp(min=0)
        ok = valid[:, :, None].expand(n, HA1_LEN, 20).clone()
        ok.scatter_(2, cc[:, :, None], False)
        if self.kernel.endswith("nt1"):
            ok &= self.reach1[cc]
        return ok

    @torch.no_grad()
    def __call__(self, seqs):
        """seqs (n, L) uint8 on device -> lq (n, 329, 20) float32 (-inf where not allowed),
        dF (n, 329, 20) float32."""
        cur = aa_index(seqs[:, :HA1_LEN])
        ok = self.allowed(cur)
        P, phi = None, None
        if self.raw is not None and (self.kernel.startswith("antigen") or self.zcoef or self.probe):
            P, phi = self.raw.probs_phi(seqs, want_phi=self.probe)
        if self.kernel.startswith("antigen"):
            w = P * ok
        else:
            w = ok.float()
        lq = torch.log(w / w.sum((1, 2), keepdim=True).clamp(min=1e-30))
        lq = lq.masked_fill(~ok, -torch.inf)
        bcur = torch.gather(self.beta[None].expand(len(cur), -1, -1), 2, cur.clamp(min=0)[:, :, None])
        dF = self.beta[None] - bcur
        if self.zcoef:
            dF = dF + self.zcoef * (torch.log(P.clamp(min=1e-30)) - self.z_mu) / self.z_sd
        if self.probe:
            dF = dF + phi
        if self.imm_step is not None:
            dF = dF + self.imm_step(cur).to(dF.dtype)
        return lq, dF


def _apply(seqs, j, b):
    """seqs (n, L) uint8; set seqs[i, j_i] = AAS[b_i] (copy)."""
    out = seqs.clone()
    out[torch.arange(len(out), device=out.device), j] = _ALET.to(out.device)[b]
    return out


@torch.no_grad()
def sample_paths(par_seqs, n_per, K, tables, gen=None, chunk=8192):
    """Monte Carlo paths of K steps from each parent, each step drawn from q.

    par_seqs (G, L) uint8 on device; n_per (G,) int paths per parent. Returns owner (N,)
    long and F (N, K) float32, the cumulative fitness increment after 1..K steps."""
    dev = par_seqs.device
    owner = torch.repeat_interleave(torch.arange(len(par_seqs), device=dev),
                                    torch.as_tensor(n_per, device=dev))
    F = torch.zeros(len(owner), K, device=dev)
    for i in range(0, len(owner), chunk):
        o = owner[i:i + chunk]
        cur = par_seqs[o]
        acc = torch.zeros(len(o), device=dev)
        for k in range(K):
            lq, dF = tables(cur)
            flat = torch.exp(lq.reshape(len(o), -1))
            dead = flat.sum(1) <= 0
            flat[dead, 0] = 1.0                  # no allowed step: stays (cannot happen for real HA)
            c = torch.multinomial(flat, 1, generator=gen).squeeze(1)
            j, b = c // 20, c % 20
            acc = acc + dF.reshape(len(o), -1).gather(1, c[:, None]).squeeze(1)
            F[i:i + len(o), k] = acc
            cur = _apply(cur, j, b)
    return owner, F


def depth1_exact(lq1, dF1, tau):
    """log E_{g,1}(t) = log sum_c q_c exp(dF_c tau_t) exactly. lq1, dF1 (G, 329, 20); tau
    (T,) -> (G, T) float64."""
    lq = lq1.reshape(len(lq1), -1).double()
    dF = dF1.reshape(len(dF1), -1).double()
    out = []
    for t in tau.tolist():
        out.append(torch.logsumexp(lq + dF * t, 1))
    return torch.stack(out, 1)


def normaliser_logE(owner, F, G, tau, logE1=None):
    """(G, K+1, T) float64 log E_{g,d}(t): d = 0 is 0; d >= 1 the Monte Carlo log mean of
    exp(F_d tau_t) over each parent's paths, with d = 1 replaced by logE1 when given."""
    K = F.shape[1]
    T = len(tau)
    out = torch.zeros(G, K + 1, T, dtype=torch.float64, device=F.device)
    cnt = torch.bincount(owner, minlength=G).double()
    for d in range(K):
        x = F[:, d].double()[:, None] * tau[None, :]                        # (N, T)
        mx = torch.full((G, T), -torch.inf, dtype=torch.float64, device=F.device)
        mx = mx.scatter_reduce(0, owner[:, None].expand(-1, T), x, reduce="amax")
        s = torch.zeros(G, T, dtype=torch.float64, device=F.device)
        s.index_add_(0, owner, torch.exp(x - mx[owner]))
        out[:, d + 1] = mx + torch.log(s) - torch.log(cnt)[:, None]
    if logE1 is not None:
        out[:, 1] = logE1
    return out


@torch.no_grad()
def pair_transitions(par_seqs, pairs, tables, batch=2048, build=4096):
    """Per-step log q and dF along every minimal path of each (parent, target) pair.

    pairs: dict d -> (g (P,), sites (P, d), aas (P, d)) for d >= 1: parent index into
    par_seqs and the d substitutions (HA1 site, aa index) turning g's HA1 into the target's.
    Returns dict d -> (lq (P, 2^d, d), dF (P, 2^d, d)) float32: for subset mask m (bit k =
    substitution k already applied) and k not in m, the log q and dF of applying k next.
    Intermediate sequences are deduplicated across all pairs before the kernel is called."""
    dev = par_seqs.device
    L = par_seqs.shape[1]
    let = _ALET.to(dev)
    out, reqs, seqs_all = {}, [], []
    nrow = 0
    for d, (g, sites, aas) in pairs.items():
        P, nm = len(g), 1 << d
        masks = torch.arange(nm - 1, device=dev)
        bits = ((masks[:, None] >> torch.arange(d, device=dev)[None, :]) & 1).bool()   # (nm-1, d)
        for i in range(0, P, max(1, build // nm)):
            sl = slice(i, min(P, i + max(1, build // nm)))
            p = sl.stop - sl.start
            sq = par_seqs[g[sl]][:, None, :].expand(p, nm - 1, L).clone()
            for k in range(d):
                idx = sites[sl, k][:, None, None].expand(p, nm - 1, 1)
                col = sq.gather(2, idx).squeeze(2)
                new = torch.where(bits[:, k][None, :], let[aas[sl, k]][:, None].expand(p, nm - 1), col)
                sq.scatter_(2, idx, new[:, :, None])
            seqs_all.append(sq.reshape(-1, L))
            # requests: row of (pair, mask) in seqs_all, the substitution k, output slot
            pp = torch.arange(sl.start, sl.stop, device=dev)
            for k in range(d):
                free = ~bits[:, k]
                mm = masks[free]
                rr = nrow + (pp - sl.start)[:, None] * (nm - 1) + mm[None, :]
                reqs.append((d, k, pp[:, None].expand(-1, len(mm)).reshape(-1), mm.repeat(p),
                             rr.reshape(-1), sites[sl, k][:, None].expand(-1, len(mm)).reshape(-1),
                             aas[sl, k][:, None].expand(-1, len(mm)).reshape(-1)))
            nrow += p * (nm - 1)
        out[d] = (torch.full((P, nm, d), -torch.inf, device=dev), torch.zeros((P, nm, d), device=dev))
    if not seqs_all:
        return out
    uniq, inv = torch.unique(torch.cat(seqs_all), dim=0, return_inverse=True)
    del seqs_all
    # all requests, keyed by unique row
    rd = torch.cat([torch.full_like(r[2], r[0]) for r in reqs])
    rk = torch.cat([torch.full_like(r[2], r[1]) for r in reqs])
    rp = torch.cat([r[2] for r in reqs])
    rm = torch.cat([r[3] for r in reqs])
    ru = inv[torch.cat([r[4] for r in reqs])]
    rj = torch.cat([r[5] for r in reqs])
    rb = torch.cat([r[6] for r in reqs])
    order = torch.argsort(ru)
    rd, rk, rp, rm, ru, rj, rb = (x[order] for x in (rd, rk, rp, rm, ru, rj, rb))
    vq = torch.empty(len(ru), device=dev)
    vf = torch.empty(len(ru), device=dev)
    for u in range(0, len(uniq), batch):
        a = int(torch.searchsorted(ru, u))
        b = int(torch.searchsorted(ru, u + batch))
        if a == b:
            continue
        lq, dF = tables(uniq[u:u + batch])
        loc = ru[a:b] - u
        vq[a:b] = lq[loc, rj[a:b], rb[a:b]]
        vf[a:b] = dF[loc, rj[a:b], rb[a:b]]
    for d in out:
        sel = rd == d
        out[d][0][rp[sel], rm[sel], rk[sel]] = vq[sel]
        out[d][1][rp[sel], rm[sel], rk[sel]] = vf[sel]
    pair_transitions.last_unique = len(uniq)
    return out


def path_logW(lq, dF, tau):
    """log sum over all orderings of exp(sum log q + F tau_t), by a DP over subsets.
    lq, dF (P, 2^d, d); tau (T,) -> (P, T) float64."""
    P, nm, d = lq.shape
    T = len(tau)
    W = torch.full((P, nm, T), -torch.inf, dtype=torch.float64, device=lq.device)
    W[:, 0] = 0.0
    order = sorted(range(nm), key=lambda m: bin(m).count("1"))
    for m in order:
        if m == nm - 1:
            continue
        for k in range(d):
            if m >> k & 1:
                continue
            step = lq[:, m, k].double()[:, None] + dF[:, m, k].double()[:, None] * tau[None, :]
            W[:, m | (1 << k)] = torch.logaddexp(W[:, m | (1 << k)], W[:, m] + step)
    return W[:, nm - 1]


def find_pairs(par_ha1, tgt_ha1, K, max_par=16, extra=1):
    """Window genotypes within K HA1 substitutions of each target haplotype.

    par_ha1 (G, 329) uint8, tgt_ha1 (H, 329) uint8 (torch, same device). For each target
    keeps parents at its minimum distance dmin and at dmin + 1 .. dmin + extra (<= K), at
    most max_par per target, closest first (ties: lower index; the caller orders parents by
    mass). Returns dmin (H,), and lists (h, g, d)."""
    dev = par_ha1.device
    H = len(tgt_ha1)
    dmin = torch.empty(H, dtype=torch.long, device=dev)
    hs, gs, ds = [], [], []
    for i in range(0, H, 256):
        t = tgt_ha1[i:i + 256]
        D = (par_ha1[None] != t[:, None]).sum(2)                         # (h, G)
        dm = D.min(1).values
        dmin[i:i + len(t)] = dm
        lim = torch.clamp(dm + extra, max=K)
        okm = D <= lim[:, None]
        key = torch.where(okm, D * len(par_ha1) + torch.arange(len(par_ha1), device=dev)[None, :],
                          torch.full_like(D, 1 << 40))
        kk = min(max_par, len(par_ha1))
        top = torch.topk(key, kk, dim=1, largest=False)
        sel = top.values < (1 << 40)
        hh = torch.arange(i, i + len(t), device=dev)[:, None].expand(-1, kk)[sel]
        gg = top.indices[sel]
        hs.append(hh)
        gs.append(gg)
        ds.append(D[hh - i, gg])
    return dmin, torch.cat(hs), torch.cat(gs), torch.cat(ds)


def pair_substitutions(par_ha1, tgt_ha1, h, g, d):
    """Group pairs by d: dict d -> (idx into the pair list (P,), g (P,), sites (P, d), aas (P, d))."""
    out = {}
    for dd in torch.unique(d).tolist():
        if dd == 0:
            continue
        sel = torch.nonzero(d == dd).squeeze(1)
        diff = par_ha1[g[sel]] != tgt_ha1[h[sel]]                         # (P, 329)
        sites = torch.nonzero(diff)[:, 1].reshape(len(sel), dd)
        aas = aa_index(tgt_ha1[h[sel]].gather(1, sites))
        out[dd] = (sel, g[sel], sites, aas)
    return out


def clock_logw(lam, dt, K):
    """Log depth weights of a mutation clock (NOTES s216): d substitutions at lag dt weeks
    after the cutoff weigh (lam dt)^d / d!, so novel mass starts at 0 at the cutoff and
    grows. lam: substitutions per week (HA1, before the kernel picks where); dt (T,) weeks,
    clipped at 0. Returns (K+1, T) float64 (-inf for d >= 1 at dt = 0)."""
    dt = torch.as_tensor(dt, dtype=torch.float64).clamp(min=0)
    d = torch.arange(K + 1, dtype=torch.float64, device=dt.device)[:, None]
    x = torch.log(lam * dt)[None, :].expand(K + 1, -1)
    out = torch.where(d > 0, d * x, torch.zeros_like(x)) - torch.lgamma(d + 1)
    return out


def clock2_logw(lam, rho, dt, K):
    """Two-parameter clock (NOTES s216): the chance that a lineage has moved by lag dt is
    1 - exp(-lam dt), and where it has, its depth d >= 1 is geometric, prop. to e^{rho (d-1)}.
    Relative to depth 0 (weight 1): log w_d = log(e^{lam dt} - 1) + rho (d-1) - log sum_{j<K} e^{rho j}.
    This decouples how much new mass there is (lam) from how far it reaches (rho).
    Returns (K+1, T) float64."""
    dt = torch.as_tensor(dt, dtype=torch.float64).clamp(min=0)
    d = torch.arange(K + 1, dtype=torch.float64, device=dt.device)[:, None]
    lognorm = torch.logsumexp(torch.arange(K, dtype=torch.float64) * rho, 0).item()
    x = torch.log(torch.expm1(lam * dt))[None, :].expand(K + 1, -1)
    return torch.where(d > 0, x + rho * (d - 1) - lognorm, torch.zeros_like(x))


def fixed_share_logw(pi, rho, logE):
    """Per-parent log depth weights that fix each parent's new share at pi(t) (NOTES s221).

    pi (T,) the calibrated new share (newmass.calibrated_clock); rho the geometric depth
    profile among new genotypes; logE (G, K+1, T) the fitness-growth expectations. Relative to
    depth 0: log w_{g,d}(t) = logit pi(t) + rho (d-1) - log sum_{j>=1} e^{rho (j-1)} E_{g,j}(t),
    so parent g's descendants are new with share exactly pi(t), and fitness and the kernel
    only divide that share among new genotypes. Returns (G, K+1, T) float64."""
    G, K1, T = logE.shape
    pi = torch.as_tensor(pi, dtype=torch.float64, device=logE.device)
    d = torch.arange(K1, dtype=torch.float64, device=logE.device)
    prof = (rho * (d[1:] - 1))[None, :, None]                                 # (1, K, 1)
    lnorm = torch.logsumexp(prof + logE[:, 1:], 1)                            # (G, T)
    out = torch.zeros(G, K1, T, dtype=torch.float64, device=logE.device)
    out[:, 1:] = (torch.log(pi) - torch.log1p(-pi))[None, None, :] + prof - lnorm[:, None, :]
    return out


def depth_logw(rho, K, T, device):
    """(K+1, T) log weights per depth: from a scalar rho (d rho) or a precomputed table."""
    if torch.is_tensor(rho) and rho.dim() == 2:
        return rho[:K + 1].to(device=device, dtype=torch.float64)
    d = torch.arange(K + 1, dtype=torch.float64, device=device)[:, None]
    return (d * float(rho)).expand(K + 1, T)


def season_logprob(ec, f, tau, clim, pu, used, logE, pair_h, pair_g, pair_d, pair_lw, n_tgt,
                   rho, K):
    """log P(h) of each target haplotype under the season forecast.

    ec (R, G) log shares at the cutoff; f (G,) fitness per year; tau (T,); clim (R, T)
    normalised per region; pu weights of the regions `used`; logE (G, K0+1, T);
    pairs: h, g, d (Q,) and pair_lw (Q, T) the path log weights (0 for d = 0). Paths longer
    than K are dropped. rho: a float (log weight d rho for d substitutions, the same in every
    week), a (K0+1, T) tensor of log depth weights per week (e.g. `clock_logw`, NOTES s216), or
    a (G, K0+1, T) tensor per parent (`fixed_share_logw`, NOTES s221).
    Returns (n_tgt,) float64 (-inf for targets without a pair <= K)."""
    dvec = torch.arange(logE.shape[1], device=logE.device, dtype=torch.float64)
    keepd = (dvec <= K)
    if torch.is_tensor(rho) and rho.dim() == 3:                                     # per parent (G, K0+1, T)
        lw_g = rho.to(device=logE.device, dtype=torch.float64)
    else:
        lw_g = depth_logw(rho, logE.shape[1] - 1, logE.shape[2], logE.device)[None].expand(logE.shape[0], -1, -1)
    logM = torch.logsumexp(logE[:, keepd] + lw_g[:, keepd], 1)                      # (G, T)
    keep = pair_d <= K
    ph, pg, pd, plw = pair_h[keep], pair_g[keep], pair_d[keep], pair_lw[keep]
    P = torch.zeros(n_tgt, dtype=torch.float64, device=logE.device)
    for w, r in zip(pu, used):
        a = ec[r][:, None] + f[:, None] * tau[None, :]                    # (G, T)
        lZ = torch.logsumexp(a + logM, 0)                                 # (T,)
        lnum = a[pg] + lw_g[pg, pd] + plw - lZ[None, :]                   # (Q, T)
        x = torch.exp(lnum) * clim[r][None, :]
        P.index_add_(0, ph, w * x.sum(1))
    return torch.log(P)
