"""Extract within-study paired contrasts (each study = a small randomized field experiment).

A pair shares study, crop, all site covariates (climate + soil) and every management
variable except the one treatment of interest. lnRR = log(E_treated) - log(E_control).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import NUM_SITE

MGMT = ["Fert", "Place", "Till", "Split", "Nrate"]

# treatment definitions: (name, column, control level(s), treated level(s))
TREATMENTS = {
    "CRF": ("Fert", ["Urea"], ["CRF"]),
    "UI": ("Fert", ["Urea"], ["UI"]),
    "NI": ("Fert", ["Urea"], ["NI"]),
    "DI": ("Fert", ["Urea"], ["DI"]),
    "Manure": ("Fert", ["Urea"], ["Manure"]),
    "DeepPlace": ("Place", ["SBC"], ["DPM"]),
    "MixPlace": ("Place", ["SBC"], ["Mix"]),
    "NoTill": ("Till", ["CT"], ["NT"]),
}


def build_pairs(df: pd.DataFrame) -> pd.DataFrame:
    key_site = ["study", "Crop", "year"] + NUM_SITE
    rows = []
    for tname, (col, ctrl, trt) in TREATMENTS.items():
        others = [c for c in MGMT if c != col]
        keys = key_site + others
        c = df[df[col].isin(ctrl)].reset_index().rename(columns={"index": "idx_c"})
        t = df[df[col].isin(trt)].reset_index().rename(columns={"index": "idx_t"})
        m = c[keys + ["idx_c", "logE"]].merge(t[keys + ["idx_t", "logE"]], on=keys, suffixes=("_c", "_t"))
        if m.empty:
            continue
        m["treatment"] = tname
        m["lnRR"] = m["logE_t"] - m["logE_c"]
        rows.append(m)
    P = pd.concat(rows, ignore_index=True)
    # covariates for heterogeneity = control-row features (site + shared management)
    return P


def build_split_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Split application (single -> >=2 applications) with everything else equal."""
    key_site = ["study", "Crop", "year"] + NUM_SITE + ["Fert", "Place", "Till", "Nrate"]
    c = df[df.Split == 1].reset_index().rename(columns={"index": "idx_c"})
    t = df[df.Split >= 2].reset_index().rename(columns={"index": "idx_t"})
    m = c[key_site + ["idx_c", "logE"]].merge(t[key_site + ["idx_t", "logE"]], on=key_site, suffixes=("_c", "_t"))
    m["treatment"] = "Split"
    m["lnRR"] = m["logE_t"] - m["logE_c"]
    return m


def build_dose_series(df: pd.DataFrame, min_levels: int = 3) -> pd.DataFrame:
    """Within-study N-rate series (all else equal) with >= min_levels distinct N rates."""
    keys = ["study", "Crop", "year"] + NUM_SITE + ["Fert", "Place", "Till", "Split"]
    d = df.copy()
    d["series"] = d.groupby(keys, sort=False).ngroup()
    nlev = d.groupby("series")["Nrate"].transform("nunique")
    return d[nlev >= min_levels]


if __name__ == "__main__":
    from common import RESULTS, load_data

    df = load_data()
    P = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    summ = P.groupby("treatment").agg(pairs=("lnRR", "size"), studies=("study", "nunique"),
                                      mean_lnRR=("lnRR", "mean"), sd=("lnRR", "std"))
    summ["mean_pct"] = (np.exp(summ.mean_lnRR) - 1) * 100
    print(summ.round(3).to_string())
    S = build_dose_series(df)
    print("dose series:", S.series.nunique(), "studies:", S.study.nunique(), "rows:", len(S))
    P.to_csv(RESULTS / "within_study_pairs.csv", index=False)
