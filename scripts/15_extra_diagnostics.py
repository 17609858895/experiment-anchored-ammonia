"""Study offsets, learning curves, choice among practices and SHAP importance.

B1  study offsets: what explains the non-transferable study-level offset (language, year, replicates, crop)?
B2  data efficiency: held-out pair accuracy vs number of training studies (RF, LightGBM, anchor, graph)
B3  decision regret: for held-out studies testing >= 2 alternatives, does the predicted best practice match?
B4  SHAP importance of the level learner vs experimental effect sizes ('importance != effect')
"""
from __future__ import annotations

import importlib
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor

from common import DATA, RESULTS, design_matrix, group_kfold, load_data
from pairs import build_pairs, build_split_pairs

warnings.filterwarnings("ignore")
cg = importlib.import_module("14_contrast_graph")


# ---------------------------------------------------------------- B1
def study_offsets(df):
    oof = pd.read_csv(RESULTS / "oof_grouped.csv")["LightGBM"].values  # out-of-study predictions
    raw = pd.read_excel(DATA, sheet_name="Supplementary Table 3")
    S = pd.DataFrame({"study": df.study, "resid": df.logE - oof, "lang": raw["Language"].values,
                      "year": df.year, "rep": raw["Replicates"].values, "crop": df.Crop})
    st = S.groupby("study").agg(offset=("resid", "mean"), lang=("lang", "first"), year=("year", "first"),
                                rep=("rep", "median"), crop=("crop", "first"), n=("resid", "size"))
    st["decade"] = (st.year // 10 * 10).clip(1980, 2010).astype(str)
    m = smf.wls("offset ~ C(lang) + C(decade) + np.log(rep) + C(crop)", st, weights=st.n).fit()
    print("B1 study offsets: share of offset variance explained by language/decade/replicates/crop "
          f"R2 = {m.rsquared:.3f}")
    print(m.params.round(3).to_string())
    print("offset by language:", st.groupby("lang").offset.mean().round(3).to_dict(),
          " by decade:", st.groupby("decade").offset.mean().round(3).to_dict())
    st.to_csv(RESULTS / "study_offsets.csv")
    pd.DataFrame({"param": m.params, "p": m.pvalues, "R2": m.rsquared}).to_csv(RESULTS / "study_offsets_model.csv")


# ---------------------------------------------------------------- B2
def lc_job(frac, seed, f, tr, te, df, X, P, E):
    rng = np.random.default_rng(1000 * seed + 17 * f + int(frac * 100))
    st_tr = np.unique(df.study.values[tr])
    keep = set(rng.choice(st_tr, max(5, int(frac * len(st_tr))), replace=False))
    trk = np.array([i for i in tr if df.study.values[i] in keep])
    st_te = set(df.study.values[te])
    Pte = P[P.study.isin(st_te)]
    out = {}
    y = df.logE.values
    for nm, mdl in [("RF", RandomForestRegressor(500, max_features=0.5, min_samples_leaf=2, n_jobs=1, random_state=seed)),
                    ("LightGBM", LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=24, subsample=0.8,
                                               subsample_freq=1, colsample_bytree=0.8, min_child_samples=10,
                                               reg_lambda=2.0, n_jobs=1, verbose=-1, random_state=seed))]:
        mdl.fit(X[trk], y[trk])
        p = np.full(len(y), np.nan)
        p[te] = mdl.predict(X[te])
        out[nm] = p[Pte.idx_t.values] - p[Pte.idx_c.values]
    Ptr = P[P.study.isin(keep)]
    anchor = Ptr.groupby(["treatment", "study"]).lnRR.mean().groupby("treatment").mean()
    out["Anchor"] = Pte.treatment.map(anchor).fillna(0).values
    b, _ = cg.fit_potentials(E[E.study.isin(keep)])
    out["Graph"] = np.array([b[cg.TRT_DIM[t]] * (d if t == "Split" else 1.0)
                             for t, d in zip(Pte.treatment, Pte.dlogsplit)])
    rows = []
    for nm, pr in out.items():
        q = pd.DataFrame({"study": Pte.study.values, "treatment": Pte.treatment.values, "obs": Pte.lnRR.values, "pred": pr})
        rows.append(q.assign(model=nm, frac=frac, seed=seed, fold=f, n_train_studies=len(keep)))
    return pd.concat(rows)


def learning_curves(df, P, E, n_jobs=8):
    X = design_matrix(df).values
    jobs = [(fr, s, f, tr, te) for fr in [0.2, 0.4, 0.6, 0.8, 1.0] for s in range(3)
            for f, (tr, te) in enumerate(group_kfold(df.study.values, 10, seed=s))]
    L = pd.concat(Parallel(n_jobs=n_jobs)(delayed(lc_job)(fr, s, f, tr, te, df, X, P, E) for fr, s, f, tr, te in jobs))
    L.to_csv(RESULTS / "learning_curve_pairs.csv", index=False)
    rows = []
    for (m, fr, s), q in L.groupby(["model", "frac", "seed"]):
        st = q.groupby(["study", "treatment"])[["obs", "pred"]].mean()
        tm = q.groupby("treatment")[["obs", "pred"]].mean()
        rows.append({"model": m, "frac": fr, "seed": s, "n_train_studies": q.n_train_studies.mean(),
                     "study_MAE": np.mean(np.abs(st.obs - st.pred)), "study_r": np.corrcoef(st.obs, st.pred)[0, 1],
                     "recovery": float((tm.pred * tm.obs).sum() / (tm.obs ** 2).sum())})
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "learning_curve_summary.csv", index=False)
    print("\nB2 learning curves (mean over seeds):")
    print(R.groupby(["model", "frac"])[["n_train_studies", "study_MAE", "study_r", "recovery"]].mean().round(3)
          .unstack(0).to_string())


# ---------------------------------------------------------------- B3
def decision_regret():
    B = pd.read_csv(RESULTS / "contrast_bench_pairs.csv").dropna()
    G = pd.read_csv(RESULTS / "contrast_graph_oos_pairs.csv")
    G = pd.concat([G.rename(columns={"graph": "pred"}).assign(model="Graph")[["model", "seed", "study", "treatment", "obs", "pred"]],
                   G.rename(columns={"anchor": "pred"}).assign(model="Anchor")[["model", "seed", "study", "treatment", "obs", "pred"]]])
    A = pd.concat([B[["model", "seed", "study", "treatment", "obs", "pred"]], G])
    A = A[A.treatment.isin(["UI", "CRF", "NI", "DI", "Manure", "DeepPlace", "MixPlace"])]  # abatement options
    st = A.groupby(["model", "seed", "study", "treatment"])[["obs", "pred"]].mean().reset_index()
    rows = []
    for (m, s, study), q in st.groupby(["model", "seed", "study"]):
        if len(q) < 2:
            continue
        chosen = q.loc[q.pred.idxmin()]
        best = q.obs.min()
        rows.append({"model": m, "seed": s, "study": study, "regret": chosen.obs - best,
                     "hit": float(chosen.obs == best), "n_options": len(q)})
        if m == "Graph":  # expected result of a random choice among the options of the study
            rows.append({"model": "Random choice", "seed": s, "study": study, "regret": q.obs.mean() - best,
                         "hit": 1 / len(q), "n_options": len(q)})
    R = pd.DataFrame(rows)
    S = R.groupby("model").agg(studies=("study", lambda x: x.nunique()), regret=("regret", "mean"),
                               hit_rate=("hit", "mean"))
    S["regret_pct_points"] = (1 - np.exp(-S.regret)) * 100
    print("\nB3 decision regret (held-out studies with >= 2 abatement options):")
    print(S.round(3).to_string())
    S.to_csv(RESULTS / "decision_regret.csv")


# ---------------------------------------------------------------- B4
def shap_vs_effect(df):
    import shap
    X = design_matrix(df)
    m = LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=24, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.8, min_child_samples=10, reg_lambda=2.0, verbose=-1, n_jobs=8).fit(X, df.logE)
    sv = shap.TreeExplainer(m).shap_values(X)
    imp = pd.Series(np.abs(sv).mean(0), index=X.columns)
    fam = {c: ("Fertilizer type" if c.startswith("Fert_") else "Placement" if c.startswith("Place_") else
               "Tillage" if c.startswith("Till_") else "Crop" if c.startswith("Crop_") else c) for c in X.columns}
    g = imp.groupby(fam).sum().sort_values(ascending=False)
    pd.DataFrame({"feature": imp.index, "mean_abs_shap": imp.values}).to_csv(RESULTS / "shap_lightgbm_features.csv", index=False)
    g.rename("mean_abs_shap").to_csv(RESULTS / "shap_lightgbm_families.csv")
    pot = pd.read_csv(RESULTS / "contrast_graph_potentials.csv", index_col=0)
    print("\nB4 grouped mean|SHAP| (LightGBM level learner):")
    print(g.round(3).to_string())
    print("experimental potentials |beta|:", pot.beta.abs().round(2).to_dict())


def main(n_jobs=8):
    df = load_data()
    P = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    P["dlogsplit"] = np.log(df.Split.values[P.idx_t]) - np.log(df.Split.values[P.idx_c])
    E = pd.read_csv(RESULTS / "contrast_graph_edges.csv")
    study_offsets(df)
    decision_regret()
    shap_vs_effect(df)
    learning_curves(df, P, E, n_jobs)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
