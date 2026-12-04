"""Geography of H3N2 sequences, for regional composition models (NOTES s209).

GISAID EpiFlu isolate metadata (`Location` = "Continent / Country / Subdivision", `Host`)
is joined to the build's tips on the EPI_ISL accession. Countries are grouped into 12
regions, each in one climate band, so hemisphere-specific targets are a choice of region
weights:

  NH  temperate: north_america, europe, china, japan_korea, west_asia
  TR  tropical:  south_asia, southeast_asia, africa, tropical_americas
  SH  temperate: oceania, south_america, southern_africa

Simplifications, deliberately coarse:
* Mexico is in north_america (its flu season follows the north).
* North Africa is in west_asia.
* Brazil is tropical_americas as a whole, although its south is temperate.
* Pacific islands are in southeast_asia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

REGIONS = ["north_america", "europe", "china", "japan_korea", "west_asia",
           "south_asia", "southeast_asia", "africa", "tropical_americas",
           "oceania", "south_america", "southern_africa"]
BAND = dict(north_america="NH", europe="NH", china="NH", japan_korea="NH", west_asia="NH",
            south_asia="TR", southeast_asia="TR", africa="TR", tropical_americas="TR",
            oceania="SH", south_america="SH", southern_africa="SH")

_COUNTRY = {
    "United States": "north_america", "Canada": "north_america", "Mexico": "north_america",
    "Bermuda": "north_america",
    "China": "china", "Hong Kong (SAR)": "china", "Macao": "china", "Taiwan": "china",
    "Japan": "japan_korea", "Korea, Republic of": "japan_korea", "Mongolia": "japan_korea",
    "Bangladesh": "south_asia", "India": "south_asia", "Bhutan": "south_asia",
    "Pakistan": "south_asia", "Maldives": "south_asia", "Nepal": "south_asia",
    "Sri Lanka": "south_asia", "Afghanistan": "south_asia",
    "Thailand": "southeast_asia", "Singapore": "southeast_asia",
    "Lao, People's Democratic Republic": "southeast_asia", "Vietnam": "southeast_asia",
    "Cambodia": "southeast_asia", "Malaysia": "southeast_asia", "Indonesia": "southeast_asia",
    "Philippines": "southeast_asia", "Myanmar": "southeast_asia", "Brunei": "southeast_asia",
    "Timor-Leste": "southeast_asia",
    "Australia": "oceania", "New Zealand": "oceania",
    "Chile": "south_america", "Argentina": "south_america", "Uruguay": "south_america",
    "Paraguay": "south_america",
    "South Africa": "southern_africa", "Kuils River": "southern_africa",
    "Cape Town": "southern_africa",
    "Tunisia": "west_asia", "Morocco": "west_asia", "Egypt": "west_asia",
    "Algeria": "west_asia", "Libyan Arab Jamahiriya": "west_asia",
}
_CONTINENT = {"Europe": "europe", "Asia": "west_asia", "Africa": "africa",
              "Sudan, South": "africa", "South America": "tropical_americas",
              "North America": "tropical_americas", "Oceania": "southeast_asia"}
HUMAN = {"Human"}


def region_of(location: str) -> str | None:
    parts = [p.strip() for p in str(location).split("/")]
    if len(parts) < 2 or not parts[1]:
        return None
    if parts[1] in _COUNTRY:
        return _COUNTRY[parts[1]]
    return _CONTINENT.get(parts[0])


def load_meta(path) -> pd.DataFrame:
    """strain, region, human (bool) from the converted EpiFlu table (geo/gisaid_meta.tsv)."""
    m = pd.read_csv(path, sep="\t", dtype=str, usecols=["Isolate_Id", "Location", "Host"]).fillna("")
    m = m.drop_duplicates("Isolate_Id")
    return pd.DataFrame(dict(strain=m.Isolate_Id.values,
                             region=[region_of(x) for x in m.Location.values],
                             human=m.Host.isin(HUMAN).values))


def regional_counts(gd, meta: pd.DataFrame, cap: int | None = None, seed: int = 0):
    """(R, G, T) counts as a list of csr matrices, one per REGIONS entry, from human
    sequences with a known region. With `cap`, each (region, calendar month) is thinned at
    random to at most `cap` sequences (the even subsampling of the flu-forecasting
    literature). Returns (counts, report dict)."""
    t = gd.tips.merge(meta, on="strain", how="left")
    human = t.human.fillna(False).astype(bool)
    keep = human & t.region.notna()
    rep = dict(tips=len(t), unmatched=int(t.human.isna().sum()),
               non_human=int((t.human == False).sum()),  # noqa: E712 (NaN is not False)
               no_region=int((human & t.region.isna()).sum()), kept=int(keep.sum()))
    t = t[keep]
    if cap is not None:
        rng = np.random.default_rng(seed)
        t = t.assign(_u=rng.random(len(t)), _m=t.date.astype(str).str[:7])
        t = t[t.groupby(["region", "_m"])._u.rank(method="first") <= cap]
        rep["after_cap"] = len(t)
    out = []
    for r in REGIONS:
        s = t[t.region == r]
        M = sp.coo_matrix((np.ones(len(s)), (s.genotype_id.values, s.week.values)),
                          shape=(gd.G, gd.T)).tocsr()
        M.sum_duplicates()
        out.append(M)
    rep["per_region"] = {r: int(M.sum()) for r, M in zip(REGIONS, out)}
    return out, rep


def weights(target: str) -> np.ndarray:
    """Region weights pi for a target population: 'global' (equal over all regions), or
    'NH' / 'SH' (equal over that band's temperate regions)."""
    if target == "global":
        w = np.ones(len(REGIONS))
    else:
        w = np.array([1.0 if BAND[r] == target else 0.0 for r in REGIONS])
    return w / w.sum()
