"""The genotype tree and its dated sequences, as arrays (NOTES s202).

Reads what `antigen place --out-genotypes --out-tips --out-examples` writes:

  genotypes.tsv  one row per genotype of the split mutation tree, the childless ones
                 included. ids are parent < child, and a genotype with children has
                 id == its EXAMPLE_ID.
  tips.tsv       one row per sequence: strain, date, genotype, how it got there
                 (attached / matched / backbone).
  examples.txt   only its first record is read, for the root sequence.

Backbone tips (the Nextstrain tree's own) are kept apart from the emission. They
are a curated subsample, and a strain can appear both as a backbone tip and as a
placed EPI_ISL record, so counting them would double-count it and bias the counts
toward what Nextstrain chose to show.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

AA20 = "ACDEFGHIKLMNPQRSTVWY"


@dataclasses.dataclass
class GenotypeData:
    parent: np.ndarray        # (G,) int64, -1 at the root
    pos: np.ndarray           # (G,) int32, 0-based site of the mutation from the parent; -1 at root
    frm: np.ndarray           # (G,) '<U1'
    to: np.ndarray            # (G,) '<U1'
    has_children: np.ndarray  # (G,) bool
    n_tips: np.ndarray        # (G,) placed (non-backbone) sequences
    first_tip: np.ndarray     # (G,) decimal year, nan if none
    subtree_first: np.ndarray  # (G,) earliest placed date in the subtree: the upper bound U_g
    backbone_date: np.ndarray  # (G,) Nextstrain num_date, a starting value only
    root_seq: str
    # Weekly emission data. Week k covers [origin + 7k, origin + 7k + 7) days.
    origin: dt.date
    counts: sp.csr_matrix     # (G, T) placed sequences of genotype g in week k
    n_week: np.ndarray        # (T,) placed sequences in week k, every genotype
    # Fitness features: (site, aa) pairs where the genotype's sequence differs from the
    # root's, as a sparse 0/1 incidence (G, F). Built from sequences, not path sums, so
    # a reversion or a second hit at one site is the sequence it actually is.
    features: sp.csr_matrix
    feature_names: list       # F entries, "<root_aa><pos><aa>" with pos 0-based
    tips: pd.DataFrame        # strain, date, genotype_id, how, week

    @property
    def G(self) -> int:
        return len(self.parent)

    @property
    def T(self) -> int:
        return len(self.n_week)

    def children(self) -> list:
        kids = [[] for _ in range(self.G)]
        for g, p in enumerate(self.parent):
            if p >= 0:
                kids[p].append(g)
        return kids

    def sequence(self, g: int) -> str:
        """g's full sequence: the root's with the path's mutations applied, in order."""
        path = []
        while g > 0:
            path.append(g)
            g = int(self.parent[g])
        s = list(self.root_seq)
        for h in reversed(path):
            s[self.pos[h]] = self.to[h]
        return "".join(s)

    def week_of(self, d) -> int:
        return (pd.Timestamp(d).date() - self.origin).days // 7


def read_root_sequence(examples_path) -> str:
    """The sequence of EXAMPLE_ID 0, which is the root genotype."""
    with open(examples_path) as f:
        lines = []
        for line in f:
            if line.strip() == "MUTATIONS_TO_CHILDREN:":
                break
            lines.append(line.rstrip("\n"))
    if not lines or not lines[0].startswith("EXAMPLE_ID: 0"):
        raise ValueError(f"{examples_path}: first record is not EXAMPLE_ID 0")
    return lines[-1]


def _read_genotypes(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", na_values=["NA"], keep_default_na=False,
                     dtype={"mutation": str, "parent_id": str})
    df = df.rename(columns={"#genotype_id": "genotype_id"})
    if not (df["genotype_id"].to_numpy() == np.arange(len(df))).all():
        raise ValueError(f"{path}: genotype ids are not 0..G-1 in order")
    return df


def load(build_dir, origin: str | dt.date = "2013-01-07", end: str | None = None,
         exclude_strain_pattern: str | None = None) -> GenotypeData:
    """Load a build directory holding genotypes.tsv, tips.tsv and examples.txt.

    origin: the first day of week 0 (a Monday by default). Placed sequences dated
        before it are dropped from the counts (they still bound τ through
        subtree_first). end: sequences on or after this date are dropped.
    exclude_strain_pattern: a regex; matching strains are dropped from the counts
        (the passage-site mask's '-egg' rule).
    """
    build_dir = Path(build_dir)
    gdf = _read_genotypes(build_dir / "genotypes.tsv")
    G = len(gdf)
    root_seq = read_root_sequence(build_dir / "examples.txt")

    parent = np.full(G, -1, dtype=np.int64)
    pos = np.full(G, -1, dtype=np.int32)
    frm = np.full(G, "", dtype="<U1")
    to = np.full(G, "", dtype="<U1")
    for i, (p, m) in enumerate(zip(gdf["parent_id"], gdf["mutation"])):
        if p == "None":
            if i != 0:
                raise ValueError("only genotype 0 may be the root")
            continue
        parent[i] = int(p)
        a, s, b = m.split(",")
        frm[i], pos[i], to[i] = a, int(s), b
    if (parent[1:] >= np.arange(1, G)).any():
        raise ValueError("genotype ids must satisfy parent < child")

    tips = pd.read_csv(build_dir / "tips.tsv", sep="\t", na_values=["NA"],
                       keep_default_na=False)
    tips = tips.rename(columns={"#strain": "strain"})
    placed = tips[tips["how"] != "backbone"].copy()
    placed["date"] = pd.to_datetime(placed["date"])
    origin = pd.Timestamp(origin).date()
    placed["week"] = (placed["date"].dt.date.map(lambda d: (d - origin).days)) // 7
    keep = placed["week"] >= 0
    if end is not None:
        keep &= placed["date"] < pd.Timestamp(end)
    if exclude_strain_pattern:
        keep &= ~placed["strain"].str.contains(exclude_strain_pattern, regex=True)
    placed = placed[keep]
    T = int(placed["week"].max()) + 1 if len(placed) else 0
    counts = sp.coo_matrix(
        (np.ones(len(placed), dtype=np.int32),
         (placed["genotype_id"].to_numpy(), placed["week"].to_numpy())),
        shape=(G, T)).tocsr()
    counts.sum_duplicates()
    n_week = np.asarray(counts.sum(axis=0)).ravel()

    features, names = _sequence_features(parent, pos, to, root_seq)
    return GenotypeData(
        parent=parent, pos=pos, frm=frm, to=to,
        has_children=gdf["has_children"].to_numpy().astype(bool),
        n_tips=gdf["n_tips"].to_numpy(),
        first_tip=gdf["first_tip"].to_numpy(dtype=float),
        subtree_first=gdf["subtree_first"].to_numpy(dtype=float),
        backbone_date=gdf["backbone_date"].to_numpy(dtype=float),
        root_seq=root_seq, origin=origin, counts=counts, n_week=n_week,
        features=features, feature_names=names, tips=placed.reset_index(drop=True))


def _sequence_features(parent, pos, to, root_seq):
    """Incidence of (site, aa) != root over genotypes, by a DFS carrying the diff."""
    G = len(parent)
    kids = [[] for _ in range(G)]
    for g in range(1, G):
        kids[parent[g]].append(g)
    index = {}
    rows, cols = [], []
    diff = {}  # site -> aa, where the current genotype differs from the root
    stack = [(0, None)]
    while stack:
        g, undo = stack.pop()
        if g < 0:  # exit marker: restore the site this genotype changed
            site, old = undo
            if old is None:
                diff.pop(site, None)
            else:
                diff[site] = old
            continue
        if g > 0:
            site, aa = int(pos[g]), str(to[g])
            old = diff.get(site)
            if aa == root_seq[site]:
                diff.pop(site, None)
            else:
                diff[site] = aa
            stack.append((-1, (site, old)))
        for site, aa in diff.items():
            key = (site, aa)
            j = index.setdefault(key, len(index))
            rows.append(g)
            cols.append(j)
        for c in kids[g]:
            stack.append((c, None))
    F = len(index)
    M = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(G, F))
    names = [None] * F
    for (site, aa), j in index.items():
        names[j] = f"{root_seq[site]}{site}{aa}"
    return M, names
