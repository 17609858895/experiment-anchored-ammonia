"""Out-of-study recovery of experimental contrasts.

For every study-grouped fold, models are trained on training studies only and asked to
reproduce, for held-out studies:
  (1) absolute log emissions (R2),
  (2) within-study management contrasts lnRR (paired, all else equal),
  (3) within-study N-rate elasticities (slope of log E on log N inside dose series).
Compared estimators
  * black-box S-learners (RF as in Xu et al. 2024, XGBoost, LightGBM): contrast = f(x_t) - f(x_c)
  * DML causal forest per practice (econml CausalForestDML, study-grouped cross-fitting)
  * pair meta-forest: RF trained only on training-study lnRR pairs (design-based, no outcome model)
  * varying-coefficient boosting (EA-VCBoost) and its ablation without study random effects
"""
from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from common import RESULTS, design_matrix, group_kfold, load_data, metrics
from pairs import TREATMENTS, build_dose_series, build_pairs, build_split_pairs
from drxgb import DRXGB
from vcboost import EAVCBoost, FERT_LEVELS, context_matrix, fe_prior, management_matrix

warnings.filterwarnings("ignore")
TAU_INDEX = {f: 2 + i for i, f in enumerate(FERT_LEVELS)}
TAU_INDEX.update({"DeepPlace": 2 + 7, "MixPlace": 2 + 8, "NoTill": 2 + 9, "Split": 2 + 10})
HEADCOL = {v: k for k, v in TAU_INDEX.items()}


def blackbox(name):
    if name == "RF":
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.5, n_jobs=1, random_state=0)
    if name == "XGBoost":
        return XGBRegressor(n_estimators=700, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=3, reg_lambda=2.0, n_jobs=1, random_state=0)
    if name == "LightGBM":
        return LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=24, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, min_child_samples=10, reg_lambda=2.0, n_jobs=1, verbose=-1,
                             random_state=0)
    raise KeyError(name)


def dml_rlearner(y, T, Xs, W, groups, seed=0):
    """Double ML R-learner with study-grouped cross-fitting and a random-forest final stage
    (the CausalForestDML recipe; implemented directly because econml 0.17 needs scikit-learn>=1.6)."""
    from lightgbm import LGBMClassifier
    XW = np.c_[Xs, W]
    yres, tres = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in group_kfold(groups, 5, seed=seed + 7):
        my = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=1).fit(XW[tr], y[tr])
        mt = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=1).fit(XW[tr], T[tr])
        yres[te] = y[te] - my.predict(XW[te])
        tres[te] = T[te] - np.clip(mt.predict_proba(XW[te])[:, 1], 0.02, 0.98)
    keep = np.abs(tres) > 1e-3
    final = RandomForestRegressor(n_estimators=400, min_samples_leaf=10, max_features=0.6, random_state=seed, n_jobs=1)
    final.fit(Xs[keep], (yres / tres)[keep], sample_weight=(tres ** 2)[keep])
    return final


def series_slopes(df_te, pred):
    out = {}
    for s, g in df_te.groupby("series"):
        out[s] = np.polyfit(g["logN"].values, pred[g.index.values], 1)[0]
    return out


def run_fold(fold_id, tr, te, df, X, Z, u, M, y, groups, pairs, series_df, seed):
    t0 = time.time()
    dtr = df.iloc[tr]
    te_set = set(np.unique(groups[te]))
    P = pairs[pairs.study.isin(te_set)]
    res_abs, res_pair, res_slope = {}, [], []
    # ---------------- black boxes (S-learners)
    preds = {}
    for nm in ["RF", "XGBoost", "LightGBM"]:
        m = blackbox(nm).fit(X[tr], y[tr])
        p_all = np.full(len(y), np.nan)
        p_all[te] = m.predict(X[te])
        preds[nm] = p_all
    # ---------------- DR-XGB (dose-structured, management inside a(z), b(z))
    Xn = design_matrix(df, drop_n=True).values
    b0_, _ = fe_prior(dtr)
    dr = DRXGB(b0=b0_, seed=seed).fit(Xn[tr], df.logN.values[tr], y[tr])
    p_all = np.full(len(y), np.nan)
    p_all[te] = dr.predict(Xn[te], df.logN.values[te])
    preds["DR-XGB"] = p_all
    a_, b_ = dr.params_(Xn)
    preds["DR-XGB_b"] = b_
    # ---------------- EA-VCBoost and ablation
    b0, t0p = fe_prior(dtr)
    for nm, re in [("EA-VCBoost", True), ("VCBoost-noRE", False)]:
        m = EAVCBoost(n_rounds=400, lr_a=0.06, random_effects=re, b0=b0, seed=seed).fit(Z[tr], u[tr], M[tr], y[tr], groups[tr], tau_prior=t0p)
        p_all = np.full(len(y), np.nan)
        p_all[te] = m.predict(Z[te], u[te], M[te])
        preds[nm] = p_all
        H = m.heads(Z)
        preds[nm + "_heads"] = H
    for nm, p in preds.items():
        if nm.endswith("_heads") or nm.endswith("_b"):
            continue
        res_abs[nm] = metrics(y[te], p[te])["R2"]
        # pair contrasts
        for _, r in P.iterrows():
            if nm in ("EA-VCBoost", "VCBoost-noRE"):
                H = preds[nm + "_heads"]
                k = TAU_INDEX[r.treatment]
                tau = H.iloc[int(r.idx_c), k]
                if r.treatment == "Split":
                    tau *= (np.log(df.Split.iloc[int(r.idx_t)]) - np.log(df.Split.iloc[int(r.idx_c)]))
                pr = tau
            else:
                pr = p[int(r.idx_t)] - p[int(r.idx_c)]
            res_pair.append({"model": nm, "study": r.study, "treatment": r.treatment, "obs": r.lnRR, "pred": pr})
        # dose slopes
        S = series_df[series_df.study.isin(te_set)]
        if len(S):
            if nm in ("EA-VCBoost", "VCBoost-noRE"):
                H = preds[nm + "_heads"]
                ps = S.groupby("series").apply(lambda g: H["b"].values[g.index.values].mean())
            elif nm == "DR-XGB":
                ps = S.groupby("series").apply(lambda g: preds["DR-XGB_b"][g.index.values].mean())
            else:
                ps = pd.Series(series_slopes(S, p))
            os_ = pd.Series(series_slopes(S, df["logE"].values))
            for s in os_.index:
                res_slope.append({"model": nm, "series": s, "study": S.loc[S.series == s, "study"].iloc[0],
                                  "obs": os_[s], "pred": ps[s]})
    # ---------------- pair meta-forest (design-only) + DML causal forest
    Ptr = pairs[~pairs.study.isin(te_set)]
    ctx_cols = ["Water", "Tem", "SOC", "TN", "pH", "BD", "Clay", "CEC", "Rice", "Wheat"]
    Zdf = pd.DataFrame(Z, columns=ctx_cols)
    for trt in P.treatment.unique():
        Pt_tr, Pt_te = Ptr[Ptr.treatment == trt], P[P.treatment == trt]
        if len(Pt_tr) >= 15:
            Xp = np.c_[Zdf.values[Pt_tr.idx_c.astype(int)], np.log(df.Nrate.values[Pt_tr.idx_c.astype(int)])]
            rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.6, random_state=0, n_jobs=1)
            w = 1.0 / Pt_tr.groupby("study").lnRR.transform("size").values  # each study equal weight
            rf.fit(Xp, Pt_tr.lnRR.values, sample_weight=w)
            Xq = np.c_[Zdf.values[Pt_te.idx_c.astype(int)], np.log(df.Nrate.values[Pt_te.idx_c.astype(int)])]
            pr = rf.predict(Xq)
        else:
            pr = np.full(len(Pt_te), Pt_tr.lnRR.mean() if len(Pt_tr) else 0.0)
        for (_, r), v in zip(Pt_te.iterrows(), pr):
            res_pair.append({"model": "PairForest", "study": r.study, "treatment": trt, "obs": r.lnRR, "pred": v})
        # DML causal forest (cross-study observational identification)
        if trt in TREATMENTS:
            col, ctrl, trtl = TREATMENTS[trt]
            sub = dtr[dtr[col].isin(ctrl + trtl)]
        else:  # Split
            col, sub = "Split", dtr
        try:
            T = (sub[col].isin(trtl)).astype(int).values if trt in TREATMENTS else (sub.Split >= 2).astype(int).values
            if T.sum() < 15 or (1 - T).sum() < 15:
                raise ValueError("too few treated")
            Xs = Zdf.values[sub.index.values]
            Wdf = design_matrix(sub)
            Wdf = Wdf[[c for c in Wdf.columns if not (c.startswith(col + "_") or c == col)]]
            tau = dml_rlearner(sub.logE.values, T, Xs, Wdf.values, sub.study.values, seed)
            pr = tau.predict(Zdf.values[Pt_te.idx_c.astype(int)])
        except ValueError:
            pr = np.full(len(Pt_te), np.nan)
        for (_, r), v in zip(Pt_te.iterrows(), pr):
            res_pair.append({"model": "DML-CF", "study": r.study, "treatment": trt, "obs": r.lnRR, "pred": v})
    print(f"fold {fold_id} seed {seed} done {time.time()-t0:.0f}s", flush=True)
    return res_abs, res_pair, res_slope


def main(n_repeats=3):
    df = load_data()
    X = design_matrix(df).values
    Z = context_matrix(df)
    u, M = management_matrix(df)
    y = df.logE.values
    groups = df.study.values
    pairs = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    series_df = build_dose_series(df)
    jobs = []
    for seed in range(n_repeats):
        for f, (tr, te) in enumerate(group_kfold(groups, 10, seed=seed)):
            jobs.append((f, tr, te, seed))
    out = Parallel(n_jobs=4)(delayed(run_fold)(f, tr, te, df, X, Z, u, M, y, groups, pairs, series_df, seed)
                               for f, tr, te, seed in jobs)
    A, Pp, Ss = [], [], []
    for (f, tr, te, seed), (ra, rp, rs) in zip(jobs, out):
        for k, v in ra.items():
            A.append({"seed": seed, "fold": f, "model": k, "R2_log": v})
        for r in rp:
            r["seed"] = seed
            Pp.append(r)
        for r in rs:
            r["seed"] = seed
            Ss.append(r)
    A, Pp, Ss = pd.DataFrame(A), pd.DataFrame(Pp), pd.DataFrame(Ss)
    A.to_csv(RESULTS / "contrast_bench_abs.csv", index=False)
    Pp.to_csv(RESULTS / "contrast_bench_pairs.csv", index=False)
    Ss.to_csv(RESULTS / "contrast_bench_slopes.csv", index=False)
    summarize(Pp, Ss)


def summarize(Pp=None, Ss=None):
    if Pp is None:
        Pp = pd.read_csv(RESULTS / "contrast_bench_pairs.csv")
        Ss = pd.read_csv(RESULTS / "contrast_bench_slopes.csv")
    rows = []
    for (m, s), g in Pp.dropna().groupby(["model", "seed"]):
        # study x treatment means (reduces plot-level noise)
        st = g.groupby(["study", "treatment"])[["obs", "pred"]].mean()
        rows.append({"model": m, "seed": s, "pair_MAE": np.mean(np.abs(g.obs - g.pred)),
                     "pair_r": np.corrcoef(g.obs, g.pred)[0, 1],
                     "study_r": np.corrcoef(st.obs, st.pred)[0, 1],
                     "study_MAE": np.mean(np.abs(st.obs - st.pred)),
                     "sign_agree": np.mean(np.sign(st.obs) == np.sign(st.pred))})
    T = pd.DataFrame(rows).groupby("model").mean().drop(columns="seed")
    print(T.round(3).to_string())
    per = (Pp.dropna().groupby(["model", "treatment"])
           .apply(lambda g: pd.Series({"n": len(g) / g.seed.nunique(), "obs_mean": g.obs.mean(), "pred_mean": g.pred.mean(),
                                       "MAE": np.mean(np.abs(g.obs - g.pred))})))
    print(per.round(3).unstack(0).to_string())
    sl = []
    for (m, s), g in Ss.groupby(["model", "seed"]):
        sl.append({"model": m, "seed": s, "slope_r": np.corrcoef(g.obs, g.pred)[0, 1],
                   "slope_MAE": np.mean(np.abs(g.obs - g.pred)), "pred_mean": g.pred.mean(), "obs_mean": g.obs.mean()})
    print(pd.DataFrame(sl).groupby("model").mean().drop(columns="seed").round(3).to_string())
    T.to_csv(RESULTS / "contrast_bench_summary.csv")
    per.to_csv(RESULTS / "contrast_bench_per_treatment.csv")
    pd.DataFrame(sl).to_csv(RESULTS / "contrast_bench_slope_summary.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
