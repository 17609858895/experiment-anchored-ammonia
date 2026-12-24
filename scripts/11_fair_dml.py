"""Double/debiased machine learning (DML) for each fertilizer-management practice.

Estimators (study-grouped 5-fold cross-fitting, LightGBM nuisances, propensity trimming [0.05, 0.95]):
  PLR-DML   : partially linear model, constant effect theta = sum(y~ T~) / sum(T~^2)   (LinearDML)
  AIPW-DR   : doubly robust ATE; CATE = RF on the AIPW pseudo-outcome                    (DRLearner)
  R-forest  : R-learner with RF final stage                                              (CausalForestDML recipe)
  Mundlak-DML: PLR-DML whose nuisances also see study means of covariates and treatment
               (correlated-random-effects device: identification from within-study variation)
Diagnostics: overlap (share of rows trimmed), placebo treatment (permuted T), random common cause,
data-subset (80 % of studies) refutations. Out-of-study validity: outer study-grouped 10-fold x 3,
CATE predicted for held-out within-study pairs (same protocol as 03_contrast_benchmark.py).
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestRegressor

from common import RESULTS, design_matrix, group_kfold, load_data
from pairs import TREATMENTS, build_pairs, build_split_pairs
from vcboost import context_matrix

warnings.filterwarnings("ignore")
TRIM = (0.05, 0.95)


def practice_data(df, trt):
    if trt == "Split":
        sub, T, col = df, (df.Split >= 2).astype(int).values, "Split"
    else:
        col, ctrl, trl = TREATMENTS[trt]
        sub = df[df[col].isin(ctrl + trl)]
        T = sub[col].isin(trl).astype(int).values
    W = design_matrix(sub)
    W = W[[c for c in W.columns if not (c.startswith(col + "_") or c == col)]]
    return sub, T, W.values


def nuisances(y, T, XW, groups, seed, folds=5):
    my, mt = np.zeros(len(y)), np.zeros(len(y))
    mu1, mu0 = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in group_kfold(groups, folds, seed=seed + 11):
        reg = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10, verbose=-1, n_jobs=1)
        my[te] = LGBMRegressor(**reg).fit(XW[tr], y[tr]).predict(XW[te])
        if len(np.unique(T[tr])) < 2:
            mt[te] = T[tr].mean()
        else:
            mt[te] = LGBMClassifier(**reg).fit(XW[tr], T[tr]).predict_proba(XW[te])[:, 1]
        # outcome model with treatment as input (for AIPW)
        Xa = np.c_[XW[tr], T[tr]]
        m = LGBMRegressor(**reg).fit(Xa, y[tr])
        mu1[te] = m.predict(np.c_[XW[te], np.ones(len(te))])
        mu0[te] = m.predict(np.c_[XW[te], np.zeros(len(te))])
    return my, mt, mu1, mu0


def estimate(y, T, X, W, groups, seed=0, mundlak=False):
    XW = np.c_[X, W]
    if mundlak:
        gm = pd.DataFrame(np.c_[XW, T]).groupby(groups).transform("mean").values
        XW = np.c_[XW, gm]
    my, e, mu1, mu0 = nuisances(y, T, XW, groups, seed)
    keep = (e > TRIM[0]) & (e < TRIM[1])
    yr, tr = (y - my)[keep], (T - e)[keep]
    theta = float(np.sum(yr * tr) / np.sum(tr ** 2))
    ek = np.clip(e, *TRIM)
    psi = mu1 - mu0 + T * (y - mu1) / ek - (1 - T) * (y - mu0) / (1 - ek)
    ate_dr = float(np.mean(psi[keep]))
    out = {"PLR": theta, "AIPW": ate_dr, "trimmed_share": float(1 - keep.mean()), "n": len(y), "n_kept": int(keep.sum())}
    models = {}
    if keep.sum() >= 30:
        Xk = X[keep]
        rf_dr = RandomForestRegressor(300, min_samples_leaf=10, max_features=0.6, random_state=seed, n_jobs=1)
        models["AIPW-DR"] = rf_dr.fit(Xk, psi[keep])
        ok = np.abs(tr) > 0.02
        rf_r = RandomForestRegressor(300, min_samples_leaf=10, max_features=0.6, random_state=seed, n_jobs=1)
        models["R-forest"] = rf_r.fit(Xk[ok], (yr / tr)[ok], sample_weight=(tr ** 2)[ok])
    return out, models


def refutations(y, T, X, W, groups, base, seed=0):
    rng = np.random.default_rng(seed)
    pl, _ = estimate(y, rng.permutation(T), X, W, groups, seed)
    rc, _ = estimate(y, T, X, np.c_[W, rng.normal(size=len(y))], groups, seed)
    st = np.unique(groups)
    keep_st = rng.choice(st, int(0.8 * len(st)), replace=False)
    m = np.isin(groups, keep_st)
    ds, _ = estimate(y[m], T[m], X[m], W[m], groups[m], seed)
    return {"placebo_PLR": pl["PLR"], "rcc_PLR": rc["PLR"], "subset_PLR": ds["PLR"]}


def full_data_job(trt, seed):
    df = load_data()
    sub, T, W = practice_data(df, trt)
    X = context_matrix(sub)
    y, g = sub.logE.values, sub.study.values
    res = {"treatment": trt, "seed": seed, "n_treated": int(T.sum()), "n_studies_treated": int(sub.study[T == 1].nunique())}
    o, _ = estimate(y, T, X, W, g, seed)
    res.update(o)
    om, _ = estimate(y, T, X, W, g, seed, mundlak=True)
    res.update({"Mundlak_PLR": om["PLR"], "Mundlak_AIPW": om["AIPW"]})
    res.update(refutations(y, T, X, W, g, o, seed))
    return res


def oos_job(trt, seed, f, tr_st, te_st, pairs):
    df = load_data()
    sub, T, W = practice_data(df, trt)
    X = context_matrix(sub)
    m = sub.study.isin(tr_st).values
    Pt = pairs[(pairs.treatment == trt) & pairs.study.isin(te_st)]
    if len(Pt) == 0 or T[m].sum() < 10 or (1 - T[m]).sum() < 10:
        return pd.DataFrame()
    rows = []
    for mund in [False, True]:
        o, models = estimate(sub.logE.values[m], T[m], X[m], W[m], sub.study.values[m], seed, mundlak=mund)
        Xq = context_matrix(df.loc[Pt.idx_c.values])
        tag = "Mundlak-" if mund else ""
        rows.append(pd.DataFrame({"model": tag + "PLR-DML", "pred": o["PLR"]}, index=range(len(Pt))))
        for k, mdl in models.items():
            rows.append(pd.DataFrame({"model": tag + k, "pred": mdl.predict(Xq)}))
    R = pd.concat(rows, ignore_index=True)
    rep = pd.concat([Pt[["study", "treatment", "lnRR"]].reset_index(drop=True)] * (len(R) // len(Pt)), ignore_index=True)
    return pd.concat([rep, R], axis=1).assign(seed=seed, fold=f)


def main(n_jobs=8):
    df = load_data()
    pairs = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    trts = ["UI", "CRF", "Manure", "DeepPlace", "MixPlace", "Split", "NoTill", "NI", "DI"]
    full = Parallel(n_jobs=n_jobs)(delayed(full_data_job)(t, s) for t in trts for s in range(3))
    F = pd.DataFrame(full).groupby("treatment").mean(numeric_only=True)
    exp_ = pairs.groupby(["treatment", "study"]).lnRR.mean().groupby("treatment").mean().rename("experiment")
    F = F.join(exp_)
    F.to_csv(RESULTS / "fair_dml_full_data.csv")
    print(F[["n_treated", "n_studies_treated", "trimmed_share", "experiment", "PLR", "AIPW", "Mundlak_PLR",
             "placebo_PLR", "rcc_PLR", "subset_PLR"]].round(3).to_string(), flush=True)
    jobs = []
    for s in range(3):
        for f, (tr, te) in enumerate(group_kfold(df.study.values, 10, seed=s)):
            jobs += [(t, s, f, set(df.study.values[tr]), set(df.study.values[te])) for t in trts]
    O = pd.concat(Parallel(n_jobs=n_jobs)(delayed(oos_job)(t, s, f, a, b, pairs) for t, s, f, a, b in jobs),
                  ignore_index=True)
    O.to_csv(RESULTS / "fair_dml_oos_pairs.csv", index=False)
    rows = []
    for (mdl, s), q in O.dropna(subset=["pred"]).groupby(["model", "seed"]):
        tm = q.groupby("treatment")[["lnRR", "pred"]].mean()
        st = q.groupby(["study", "treatment"])[["lnRR", "pred"]].mean()
        rows.append({"model": mdl, "seed": s, "effect_recovery": float((tm.pred * tm.lnRR).sum() / (tm.lnRR ** 2).sum()),
                     "pair_r": np.corrcoef(q.lnRR, q.pred)[0, 1], "study_r": np.corrcoef(st.lnRR, st.pred)[0, 1],
                     "pair_MAE": np.mean(np.abs(q.lnRR - q.pred))})
    S = pd.DataFrame(rows).groupby("model").mean().drop(columns="seed")
    S.to_csv(RESULTS / "fair_dml_oos_summary.csv")
    print(S.round(3).to_string())
    print(O.groupby(["treatment", "model"]).pred.mean().unstack().round(2).join(
        O.groupby("treatment").lnRR.mean().rename("obs").round(2)).to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
