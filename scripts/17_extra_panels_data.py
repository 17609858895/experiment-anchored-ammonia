"""Temporal transfer, study design table and crop-specific abatement of the replicated forest.

1 temporal transfer: train on studies whose experiments started <= 2010, test on later studies (and reverse);
  effect recovery / correlations for the Xu-style RF, the pair anchor and the contrast graph.
2 UpSet table: which practice contrasts each study contains (within-study design structure).
3 crop-specific emission-weighted abatement of the Xu-style RF for EEF, deep placement and EEF + deep
  (all-data fit, as used for global mapping) -> used with crop-specific EXACT potentials for the map figure.
"""
from __future__ import annotations

import importlib
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

from common import RESULTS, load_data
from pairs import build_dose_series, build_pairs, build_split_pairs

warnings.filterwarnings("ignore")
cg = importlib.import_module("14_contrast_graph")
xu = importlib.import_module("10_replicate_xu_rf")
BEST = dict(max_features=12, min_samples_leaf=1, max_depth=None)


def recovery(q, pred):
    tm = q.groupby("treatment")[["lnRR", pred]].mean()
    return float((tm[pred] * tm.lnRR).sum() / (tm.lnRR ** 2).sum())


def temporal(df, P, E):
    st_year = df.groupby("study").year.min()
    rows = []
    for name, train_early in [("early->late", True), ("late->early", False)]:
        tr_st = set(st_year[st_year <= 2010].index) if train_early else set(st_year[st_year > 2010].index)
        te_st = set(st_year.index) - tr_st
        tr = np.where(df.study.isin(tr_st))[0]
        X = xu.xu_features(df)
        pt = PowerTransformer(method="box-cox", standardize=False).fit(df[["EF"]].values)
        z = pt.transform(df[["EF"]].values).ravel()
        m = xu.make_rf(BEST, n_jobs=8).fit(X.values[tr], z[tr])
        Pte = P[P.study.isin(te_st)].copy()
        Pte["xu_rf"] = xu.pair_effects(m, pt, X, Pte)
        Ptr = P[P.study.isin(tr_st)]
        anc = Ptr.groupby(["treatment", "study"]).lnRR.mean().groupby("treatment").mean()
        Pte["anchor"] = Pte.treatment.map(anc).fillna(0).values
        b, _ = cg.fit_potentials(E[E.study.isin(tr_st)])
        Pte["graph"] = [b[cg.TRT_DIM[t]] * (d if t == "Split" else 1.0) for t, d in zip(Pte.treatment, Pte.dlogsplit)]
        for mdl in ["xu_rf", "anchor", "graph"]:
            st = Pte.groupby(["study", "treatment"])[["lnRR", mdl]].mean()
            rows.append({"split": name, "model": mdl, "n_train_studies": len(tr_st), "n_test_studies": Pte.study.nunique(),
                         "n_pairs": len(Pte), "recovery": recovery(Pte, mdl),
                         "pair_r": np.corrcoef(Pte.lnRR, Pte[mdl])[0, 1], "study_r": np.corrcoef(st.lnRR, st[mdl])[0, 1]})
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "fig_temporal_transfer.csv", index=False)
    print(R.round(3).to_string())


def upset(df, P):
    S = build_dose_series(df)
    sets = {"N-rate series": set(S.study)}
    lab = {"UI": "Urease inh.", "CRF": "Controlled rel.", "Manure": "Manure", "DeepPlace": "Deep plac.",
           "MixPlace": "Mixed plac.", "Split": "Split appl.", "NoTill": "No-till", "NI": "Nitrif. inh.", "DI": "Double inh."}
    for t, l in lab.items():
        sets[l] = set(P[P.treatment == t].study)
    studies = sorted(set().union(*sets.values()))
    M = pd.DataFrame({k: [s in v for s in studies] for k, v in sets.items()}, index=studies)
    M.to_csv(RESULTS / "fig_upset_membership.csv")
    combo = M.apply(lambda r: "|".join([c for c in M.columns if r[c]]), axis=1).value_counts()
    print("studies with any within-study contrast:", len(studies))
    print(combo.head(12).to_string())


def crop_rf_abatement(df):
    X = xu.xu_features(df)
    pt = PowerTransformer(method="box-cox", standardize=False).fit(df[["EF"]].values)
    z = pt.transform(df[["EF"]].values).ravel()
    base = df[(df.Fert == "Urea") & (df.Place == "SBC")]
    Xb = X.loc[base.index]
    sc = {"EEF": [("UOA", 0), ("CRF", 1)], "DPM": [("SBC", 0), ("DPM", 1)],
          "EEF+DPM": [("UOA", 0), ("CRF", 1), ("SBC", 0), ("DPM", 1)]}
    acc = {k: [] for k in ["base"] + list(sc)}
    for seed in range(5):
        m = xu.make_rf(BEST, seed=2023 + seed, n_jobs=8).fit(X.values, z)
        acc["base"].append(xu.to_log_ef(pt, m.predict(Xb.values)))
        for k, sw in sc.items():
            Xs = Xb.copy()
            for c, v in sw:
                Xs[c] = v
            acc[k].append(xu.to_log_ef(pt, m.predict(Xs.values)))
    o = {k: np.mean(v, 0) for k, v in acc.items()}
    E = base.Erate.values
    rows = []
    cp = pd.read_csv(RESULTS / "fig_crop_potentials.csv")
    w = {"CRF": 383, "UI": 186, "NI": 55, "DI": 35}
    for crop in ["Rice", "Wheat", "Maize"]:
        msk = (base.Crop == crop).values
        r = {"crop": crop, "n_rows": int(msk.sum())}
        for k in sc:
            Ecf = E[msk] * np.exp(o[k][msk] - o["base"][msk])
            r[f"xu_{k}"] = 1 - Ecf.sum() / E[msk].sum()
        b = cp[cp.crop == crop].set_index("dim").beta
        eef = sum(b[k] * n for k, n in w.items()) / sum(w.values())
        r["exact_EEF"] = 1 - np.exp(eef)
        r["exact_DPM"] = 1 - np.exp(b["DPM"])
        r["exact_EEF+DPM"] = 1 - np.exp(eef + b["DPM"])
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "fig_crop_abatement.csv", index=False)
    print(R.round(3).to_string())


def main():
    df = load_data()
    P = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    P["dlogsplit"] = np.log(df.Split.values[P.idx_t]) - np.log(df.Split.values[P.idx_c])
    E = pd.read_csv(RESULTS / "contrast_graph_edges.csv")
    temporal(df, P, E)
    upset(df, P)
    crop_rf_abatement(df)


if __name__ == "__main__":
    main()
