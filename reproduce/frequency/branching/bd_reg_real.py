"""Real H3N2 data for the regional birth-death model (bd_reg.py, unseen subtrees), one cutoff
(antiGen NOTES s226). Writes diag/real_<y>_<m>.pkl in the simulators' format, without a truth.

Window: weeks [c - W, c - HO) before the season's cutoff c (the last HO weeks are held out).
Regions: geo.REGIONS summed into the three climate bands (NH, TR, SH); population weights from
geo.weights("global") (5/12, 4/12, 3/12). Human sequences with a known region only.
Genotypes: every genotype with a sequence in the window in some band, plus chains of unsampled
ancestors (<= 3 steps) up to a window genotype (latent). No parent in the set -> founder; also
founders: genotypes sequenced in the first FOUND weeks.
Features: gd.features (site-aa relative to the root, 0-based site), columns that vary over the
genotypes, egg-passage sites masked (dropped).
antiGen q (full length, ensemble mean) for every kept genotype:
  q (G,)       edge q of each kept genotype from its parent (product over differing sites;
               median single-substitution q where the edge has no countable change)
  Q0 (G,)      q mass of the substitutions not taken by a kept single-substitution child
  Anew (G, P)  q mass of those substitutions that create feature p (fitness + beta_p)
  Bold (G, P)  q mass at the site of a feature p the genotype carries (fitness - beta_p)
  Kp (pairs)   (g, p_old, p_new, q): substitutions at a carried feature's site that create
               another feature (the cross term of the squared offset)
args: month year. env: W (52), HO (8), D (2), FOUND (8), SIZE_ONLY (1: print sizes and stop).
"""
import os, sys, glob, pickle, time
import numpy as np, torch
from antiGen.frequency import data as fd, forecast as fc, geo, kernel as kn, likelihood as lk
from antiGen.frequency.immunity import aa_np

month, y = int(sys.argv[1]), int(sys.argv[2])
E = os.environ.get
W, HO, D, FOUND = int(E("W", "52")), int(E("HO", "8")), int(E("D", "2")), int(E("FOUND", "8"))
Wd = "/home/ivan.specht/antiGen-data-revised/work/freq"
STORE = "/large_storage/hielab/ispecht/fitness-inference/endemic_series"
MASK = set(p - 1 for p in (138, 156, 183, 186, 194, 219, 225, 226))
BANDS = ["NH", "TR", "SH"]
t_start = time.time()
gd = fd.load(f"{Wd}/h3n2-full", origin="2013-01-07")
c, tgt, season, _ = fc.season_target(gd, month, y)
t0, t1 = c - W, c - HO
Wk = t1 - t0
Cr, rep = geo.regional_counts(gd, geo.load_meta(f"{Wd}/geo/gisaid_meta.tsv"))
Cb = [sum(M for M, r in zip(Cr, geo.REGIONS) if geo.BAND[r] == b) for b in BANDS]
w_reg = geo.weights("global")
w = np.array([sum(wi for wi, r in zip(w_reg, geo.REGIONS) if geo.BAND[r] == b) for b in BANDS])
win = [M[:, t0:t1].tocsr() for M in Cb]
tot = sum(np.asarray(M.sum(1)).ravel() for M in win)
seen = set(np.flatnonzero(tot > 0).tolist())
add = set()
for g in seen:
    a, chain = gd.parent[g], []
    while a >= 0 and a not in seen and len(chain) < 3:
        chain.append(a)
        a = gd.parent[a]
    if a >= 0 and a in seen:
        add.update(chain)
gids = np.array(sorted(seen | add))
G = len(gids)
loc = -np.ones(gd.G, np.int64)
loc[gids] = np.arange(G)
par = gd.parent[gids]
gpar = np.where(par >= 0, loc[np.maximum(par, 0)], -1)
depth = np.zeros(G, np.int64)
for g in range(G):                                      # depth along the kept tree
    k, a = 0, gpar[g]
    while a >= 0:
        k += 1
        a = gpar[a]
    depth[g] = k
Y = np.stack([M[gids].toarray().astype(float) for M in win], 1)            # (G, R, W)
latent = Y.sum((1, 2)) == 0
founder = (Y[:, :, :FOUND].sum((1, 2)) > 0) | (gpar < 0)
print(f"cutoff {y}-{month:02d}: season {season}, window weeks {Wk}, genotypes {G} (latent {int(latent.sum())}, "
      f"founders {int(founder.sum())}), sequences {int(Y.sum())} by band {Y.sum((0, 2)).astype(int).tolist()}, "
      f"max depth {depth.max()}", flush=True)
if E("SIZE_ONLY") == "1":
    sys.exit(0)
# features
Xf = gd.features[gids].tocsc()
nnz = np.diff(Xf.indptr)
names_all = gd.feature_names
keep = np.flatnonzero((nnz > 0) & (nnz < G) & np.array([int(n[1:-1]) not in MASK for n in names_all]))
X = Xf[:, keep].toarray().astype(float)
names = [names_all[j] for j in keep]
P_ = len(keep)
L = len(str(gd.root_seq))
feat_of = -np.ones((L, 20), np.int64)
fsite = np.array([int(n[1:-1]) for n in names])
faa = np.array([kn.AAS.index(n[-1]) for n in names])
feat_of[fsite, faa] = np.arange(P_)
print(f"features {P_} (masked egg sites dropped)", flush=True)
# antiGen q for every kept genotype
S = kn.all_sequences(gd)
aa = aa_np(S[gids])                                                         # (G, L), -1 unknown
date = f"{y}-{month:02d}-01"
raw = lk.AntigenRaw(f"{STORE}/h3n2-{date}/valsel/antigen_vs_s*/fitness_*_best.pt", device="cuda", full=True)
seq = torch.as_tensor(S[gids], device="cuda")
Pq = np.concatenate([raw(seq[i:i + 256]).cpu().numpy() for i in range(0, G, 256)])   # (G, L, 20) float32
del raw
torch.cuda.empty_cache()
print(f"antiGen q {Pq.shape}, mass per genotype {Pq.sum((1, 2)).mean():.3f} ({time.time() - t_start:.0f}s)", flush=True)
# edges
has = np.flatnonzero(gpar >= 0)
lq = np.full(G, np.nan)
nd = np.zeros(G, np.int64)
single = {}                                                                 # parent -> [(site, aa)] of kept single-substitution children
for ch in has:
    pa = gpar[ch]
    dif = np.flatnonzero((aa[pa] != aa[ch]) & (aa[pa] >= 0) & (aa[ch] >= 0))
    nd[ch] = len(dif)
    if len(dif):
        lq[ch] = float(np.log(np.maximum(Pq[pa, dif, aa[ch, dif]], 1e-30)).sum())
    if len(dif) == 1:
        single.setdefault(pa, []).append((int(dif[0]), int(aa[ch, dif[0]])))
noq = (gpar >= 0) & ~np.isfinite(lq)
lq[noq] = np.median(lq[(gpar >= 0) & np.isfinite(lq) & (nd == 1)])
q = np.where(gpar >= 0, np.exp(lq), 0.0)
# unseen-subtree matrices
for pa, lst in single.items():
    for (i, a) in lst:
        Pq[pa, i, a] = 0.0
Q0 = Pq.sum((1, 2)).astype(float)
Anew = Pq[:, fsite, faa].astype(float)                                      # (G, P)
Bold = np.zeros((G, P_))
kp_g, kp_o, kp_n, kp_q = [], [], [], []
by_site = {}
for p in range(P_):
    by_site.setdefault(int(fsite[p]), []).append(p)
for g in range(G):
    for p in np.flatnonzero(X[g] > 0):
        i = int(fsite[p])
        Bold[g, p] = float(Pq[g, i].sum())
        for p2 in by_site[i]:
            if p2 != p and Pq[g, i, faa[p2]] > 0:
                kp_g.append(g); kp_o.append(p); kp_n.append(p2); kp_q.append(float(Pq[g, i, faa[p2]]))
print(f"Q0 mean {Q0.mean():.3f}, Anew mass mean {Anew.sum(1).mean():.3f}, Bold mass mean {Bold.sum(1).mean():.3f}, "
      f"cross pairs {len(kp_q)}", flush=True)
d = dict(gpar=gpar, q=q, qpool=np.clip(1 - np.bincount(gpar[has], weights=q[has], minlength=G), 0, 1), X=X,
         founder=founder, depth=depth, Y=Y, w=w, D=D, latent=latent, truth=None,
         Q0=Q0, Anew=Anew, Bold=Bold, Kp=(np.array(kp_g), np.array(kp_o), np.array(kp_n), np.array(kp_q)),
         meta=dict(cutoff=date, season=season, t0=int(t0), t1=int(t1), bands=BANDS, gids=gids, features=names,
                   n_noq=int(noq.sum()), edges_multi=int((nd > 1).sum())))
out = f"{Wd}/branching/diag/real_{y}_{month:02d}.pkl"
pickle.dump(d, open(out, "wb"))
print("wrote", out, f"({time.time() - t_start:.0f}s)", flush=True)
