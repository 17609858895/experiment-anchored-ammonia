"""Does the published crop ranking of 'optimal management' potential survive experiment anchoring?

Xu et al. (2024) pick, per grid cell, the lowest-EF combination among 60 practices
(5 fertilizer types x 3 placements x 2 tillage x 2 application timings) predicted by their RF, with N input
fixed, and report potentials of rice 47 %, maize 27 %, wheat 26 %. We repeat the same optimisation on the
field sites themselves (current practice = urea + surface broadcast rows, their own tillage and timing;
emission-weighted by observed NH3), once with the Xu-style RF and once with EXACT potentials.

EXACT: crop-specific contrast-graph potentials; a crop x practice term supported by fewer than MIN_STUDIES
studies falls back to the all-crop potential. Variant 'pooled' uses all-crop potentials for every crop.
Fertilizer type EEF = CRF/UI/NI/DI mixture with the dataset weights (as in 17_extra_panels_data).
Application timing: 'Once' = 1 application; 'More' = max(current, 2) applications (log-split potential).

Usage: python 21_optimal_potential.py            point estimates -> results/optimal_potential.csv
       python 21_optimal_potential.py boot 200   joint study bootstrap -> results/optimal_potential_boot.csv
Run from scripts/.
"""
from __future__ import annotations

import importlib
import itertools
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

from common import RESULTS, load_data

warnings.filterwarnings("ignore")
cg = importlib.import_module("14_contrast_graph")
xu = importlib.import_module("10_replicate_xu_rf")
BEST = dict(max_features=12, min_samples_leaf=1, max_depth=None)
CROPS = ["Rice", "Wheat", "Maize"]
FTYPES = {"U": "UOA", "EEF": "CRF", "Manure": "manure", "AN": "AN", "Others": "others"}
NPS = ["SBC", "DPM", "Mix"]
COMBOS = list(itertools.product(FTYPES, NPS, [0, 1], [0, 1]))  # (ftype, placement, NT, More)
W_EEF = {"CRF": 383, "UI": 186, "NI": 55, "DI": 35}
MIN_STUDIES = 10
PUBLISHED = {"Rice": 0.47, "Wheat": 0.26, "Maize": 0.27}
# choice sets: Xu's full 60 combinations, and a well-supported core without ammonium nitrate (about 12 studies,
# none in rice) and the heterogeneous 'others' class (36 combinations)
CHOICE = {"all60": np.arange(len(COMBOS)),
          "core36": np.array([j for j, c in enumerate(COMBOS) if c[0] in ("U", "EEF", "Manure")])}


def label(c):
    ft, np_, nt, more = c
    return f"{ft}-{np_}-{'NT' if nt else 'CT'}-{'More' if more else 'Once'}"


def baseline_rows(df):
    return df[(df.Fert == "Urea") & (df.Place == "SBC")]


# ---------------------------------------------------------------- RF
def rf_deltas(models, Xb):
    """(rows x 60) predicted change in ln EF from current practice, averaged over fitted RFs."""
    blocks = []
    for ft, np_, nt, more in COMBOS:
        Xs = Xb.copy()
        for c in FTYPES.values():
            Xs[c] = 0.0
        Xs[FTYPES[ft]] = 1.0
        for c in NPS:
            Xs[c] = 0.0
        Xs[np_] = 1.0
        Xs["STP"], Xs["FAT"] = float(nt), float(more)
        blocks.append(Xs.values)
    S = np.vstack(blocks)
    D = 0
    for m, pt in models:
        L = xu.to_log_ef(pt, m.predict(S)).reshape(len(COMBOS), len(Xb)).T
        cur = xu.to_log_ef(pt, m.predict(Xb.values))
        D = D + (L - cur[:, None])
    return D / len(models)


def fit_rfs(df, idx, X, seeds, n_estimators):
    d = df.loc[idx]
    pt = PowerTransformer(method="box-cox", standardize=False).fit(d[["EF"]].values)
    z = pt.transform(d[["EF"]].values).ravel()
    return [(xu.make_rf(BEST, seed=s, n_estimators=n_estimators, n_jobs=16).fit(X.loc[idx].values, z), pt)
            for s in seeds]


# ---------------------------------------------------------------- EXACT
def crop_betas(E, support, pooled_only=False):
    pooled = cg.fit_potentials(E)[0]
    out = {}
    for crop in CROPS:
        b = pooled.copy() if pooled_only else cg.fit_potentials(E[E.crop == crop])[0]
        if not pooled_only:
            for d in cg.DIMS:
                if support.get((crop, d), 0) < MIN_STUDIES:
                    b[d] = pooled[d]
        out[crop] = b
    return out


def exact_deltas(b, rows):
    """(rows x 60) change in ln E from current practice under additive potentials b."""
    eef = sum(b[k] * n for k, n in W_EEF.items()) / sum(W_EEF.values())
    ft_eff = {"U": 0.0, "EEF": eef, "Manure": b["Manure"], "AN": b["AN"], "Others": b["Others"]}
    np_eff = {"SBC": 0.0, "DPM": b["DPM"], "Mix": b["Mix"]}
    k = rows.Split.clip(lower=1).values.astype(float)
    nt_cur = (rows.Till == "NT").values.astype(float)
    pl_cur = rows.Place.map(np_eff).values.astype(float)
    ft_cur = rows.Fert.map({"Urea": "U"}).map(ft_eff).values.astype(float)
    D = np.empty((len(rows), len(COMBOS)))
    for j, (ft, np_, nt, more) in enumerate(COMBOS):
        split_new = np.where(more, np.maximum(k, 2.0), 1.0)
        D[:, j] = (ft_eff[ft] - ft_cur) + (np_eff[np_] - pl_cur) + b["NT"] * (nt - nt_cur) \
            + b["logSplit"] * (np.log(split_new) - np.log(k))
    return D


# ---------------------------------------------------------------- shared
def potentials(D, rows, choice="core36"):
    """Emission-weighted potential per crop and the most common optimal combination."""
    out = {}
    cols = CHOICE[choice]
    D = D[:, cols]
    jmin = D.argmin(axis=1)
    f = np.exp(D[np.arange(len(D)), jmin])
    E = rows.Erate.values
    for crop in CROPS:
        m = (rows.Crop == crop).values
        top = pd.Series(jmin[m]).value_counts(normalize=True)
        out[crop] = {"potential": 1 - (E[m] * f[m]).sum() / E[m].sum(),
                     "top_combo": label(COMBOS[cols[top.index[0]]]), "top_share": float(top.iloc[0])}
    return out


def load_edges():
    E = pd.read_csv(RESULTS / "contrast_graph_edges.csv")
    E["crop"] = E.site.str.split("|").str[1]
    return E


def support_table(E):
    s = {}
    for crop in CROPS:
        Ec = E[E.crop == crop]
        for d in cg.DIMS:
            s[(crop, d)] = Ec[Ec[d].abs() > 1e-12].study.nunique()
    return s


def point():
    df = load_data()
    X = xu.xu_features(df)
    rows = baseline_rows(df)
    E = load_edges()
    sup = support_table(E)
    models = fit_rfs(df, df.index.values, X, seeds=range(2023, 2028), n_estimators=500)
    D = {"Xu-style RF": rf_deltas(models, X.loc[rows.index]),
         "EXACT": exact_deltas_by_crop(crop_betas(E, sup), rows),
         "EXACT (pooled)": exact_deltas_by_crop(crop_betas(E, sup, pooled_only=True), rows)}
    out = []
    for choice in CHOICE:
        for est, d in D.items():
            r = potentials(d, rows, choice)
            for crop in CROPS:
                out.append({"choice_set": choice, "estimator": est, "crop": crop, **r[crop]})
    for crop in CROPS:
        out.append({"choice_set": "published", "estimator": "Published (Xu et al. 2024)", "crop": crop,
                    "potential": PUBLISHED[crop]})
    P = pd.DataFrame(out)
    P.to_csv(RESULTS / "optimal_potential.csv", index=False)
    print(f"baseline rows: {len(rows)} ({rows.study.nunique()} studies)")
    print(P.round(3).to_string())
    low = {k: v for k, v in sup.items() if v < MIN_STUDIES}
    print("crop x practice terms using the all-crop potential:", low)


def exact_deltas_by_crop(betas, rows):
    D = np.empty((len(rows), len(COMBOS)))
    for crop in CROPS:
        m = (rows.Crop == crop).values
        D[m] = exact_deltas(betas[crop], rows[m])
    return D


def boot(n_draws):
    rng = np.random.default_rng(2028)
    df = load_data()
    X = xu.xu_features(df)
    rows = baseline_rows(df)
    E = load_edges()
    sup = support_table(E)
    rows_by_study = {s: g.index.values for s, g in df.groupby("study")}
    edges_by_study = {s: g for s, g in E.groupby("study")}
    studies = np.array(sorted(rows_by_study))
    out = []
    for k in range(n_draws):
        pick = rng.choice(studies, len(studies))
        idx = np.concatenate([rows_by_study[s] for s in pick])
        Eb = pd.concat([edges_by_study[s].assign(site=edges_by_study[s].site + f"#{j}")
                        for j, s in enumerate(pick) if s in edges_by_study], ignore_index=True)
        models = fit_rfs(df, idx, X, seeds=[2023], n_estimators=200)
        D = {"Xu-style RF": rf_deltas(models, X.loc[rows.index]),
             "EXACT": exact_deltas_by_crop(crop_betas(Eb, sup), rows),
             "EXACT (pooled)": exact_deltas_by_crop(crop_betas(Eb, sup, pooled_only=True), rows)}
        for choice in CHOICE:
            for est, d in D.items():
                r = potentials(d, rows, choice)
                for crop in CROPS:
                    out.append({"draw": k, "choice_set": choice, "estimator": est, "crop": crop,
                                "potential": r[crop]["potential"]})
        if k % 10 == 0:
            print(k, flush=True)
    B = pd.DataFrame(out)
    B.to_csv(RESULTS / "optimal_potential_boot.csv", index=False)
    W = B.pivot_table(index=["draw", "choice_set", "estimator"], columns="crop", values="potential").reset_index()
    for (choice, est), g in W.groupby(["choice_set", "estimator"]):
        q = g[CROPS].quantile([0.025, 0.5, 0.975]).round(3)
        print(choice, est, "\n", q.to_string())
        print(f"  P(rice > wheat) {np.mean(g.Rice > g.Wheat):.3f}  P(rice > maize) {np.mean(g.Rice > g.Maize):.3f}"
              f"  P(rice is top) {np.mean((g.Rice > g.Wheat) & (g.Rice > g.Maize)):.3f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "boot":
        boot(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    else:
        point()
