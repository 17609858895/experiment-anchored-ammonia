"""Joint study-cluster bootstrap (1,000 draws) of crop-level abatement fractions (Fig. 7 totals).

Each draw resamples studies with replacement, then
  * refits the Xu-style RF (Box-Cox EF target) on the resampled rows and evaluates the
    emission-weighted abatement on the fixed urea + surface baseline rows, and
  * refits the crop-specific contrast-graph potentials on the resampled within-site edges.
Both estimators see the same resample, so the RF-vs-EXACT difference keeps its pairing.
Lever definitions follow 17_extra_panels_data.crop_rf_abatement.
Output: results/fig_crop_abatement_boot.csv (one row per draw x crop). Run from scripts/.
"""
from __future__ import annotations

import importlib
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

from common import RESULTS, load_data

warnings.filterwarnings("ignore")
cg = importlib.import_module("14_contrast_graph")
xu = importlib.import_module("10_replicate_xu_rf")
BEST = dict(max_features=12, min_samples_leaf=1, max_depth=None)
SC = {"EEF": [("UOA", 0), ("CRF", 1)], "DPM": [("SBC", 0), ("DPM", 1)],
      "EEF+DPM": [("UOA", 0), ("CRF", 1), ("SBC", 0), ("DPM", 1)]}
W_EEF = {"CRF": 383, "UI": 186, "NI": 55, "DI": 35}
CROPS = ["Rice", "Wheat", "Maize"]
JOBS = 4


def rf_fractions(df, idx, X, base):
    d = df.loc[idx]
    pt = PowerTransformer(method="box-cox", standardize=False).fit(d[["EF"]].values)
    z = pt.transform(d[["EF"]].values).ravel()
    m = xu.make_rf(BEST, seed=2023, n_estimators=200, n_jobs=JOBS).fit(X.loc[idx].values, z)
    Xb = X.loc[base.index]
    o = {"base": xu.to_log_ef(pt, m.predict(Xb.values))}
    for k, sw in SC.items():
        Xs = Xb.copy()
        for c, v in sw:
            Xs[c] = v
        o[k] = xu.to_log_ef(pt, m.predict(Xs.values))
    E = base.Erate.values
    out = {}
    for crop in CROPS:
        msk = (base.Crop == crop).values
        for k in SC:
            out[(crop, k)] = 1 - (E[msk] * np.exp(o[k][msk] - o["base"][msk])).sum() / E[msk].sum()
    return out


def exact_fractions(Eb):
    out = {}
    for crop in CROPS:
        b = cg.fit_potentials(Eb[Eb.crop == crop])[0]
        eef = sum(b[k] * n for k, n in W_EEF.items()) / sum(W_EEF.values())
        out[(crop, "EEF")] = 1 - np.exp(eef)
        out[(crop, "DPM")] = 1 - np.exp(b["DPM"])
        out[(crop, "EEF+DPM")] = 1 - np.exp(eef + b["DPM"])
    return out


PARTS = [(200, 2027), (400, 5001), (400, 5002)]  # draws and random seed of each independent part


def part(n_draws, seed):
    rng = np.random.default_rng(seed)
    df = load_data()
    X = xu.xu_features(df)
    base = df[(df.Fert == "Urea") & (df.Place == "SBC")]
    E = pd.read_csv(RESULTS / "contrast_graph_edges.csv")
    E["crop"] = E.site.str.split("|").str[1]
    rows_by_study = {s: g.index.values for s, g in df.groupby("study")}
    edges_by_study = {s: g for s, g in E.groupby("study")}
    studies = np.array(sorted(rows_by_study))
    rows = []
    for k in range(n_draws):
        pick = rng.choice(studies, len(studies))
        idx = np.concatenate([rows_by_study[s] for s in pick])
        Eb = pd.concat([edges_by_study[s].assign(site=edges_by_study[s].site + f"#{j}")
                        for j, s in enumerate(pick) if s in edges_by_study], ignore_index=True)
        fr, fe = rf_fractions(df, idx, X, base), exact_fractions(Eb)
        for crop in CROPS:
            r = {"draw": k, "crop": crop}
            for lev in SC:
                r[f"xu_{lev}"] = fr[(crop, lev)]
                r[f"exact_{lev}"] = fe[(crop, lev)]
            rows.append(r)
        if k % 10 == 0:
            print(k, flush=True)
    return pd.DataFrame(rows)


def main():
    n, T = 0, []
    for draws, seed in PARTS:
        b = part(draws, seed)
        T.append(b.assign(draw=b.draw + n))
        n += draws
    B = pd.concat(T, ignore_index=True)
    B.to_csv(RESULTS / "fig_crop_abatement_boot.csv", index=False)
    q = B.groupby("crop")[[c for c in B.columns if c.startswith(("xu_", "exact_"))]].quantile([0.025, 0.5, 0.975])
    print(q.round(3).to_string())


if __name__ == "__main__":
    main()
