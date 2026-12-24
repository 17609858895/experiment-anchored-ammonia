"""Replication of the Xu et al. (2024, Nature) random-forest pipeline, then tests of its
counterfactual management effects against held-out within-study experiments.

Replicated from github.com/Rickon566/Fertilizer-Management-for-Global-Ammonia-Emission-Reduction
(RF_Training.ipynb / RF_Predicting.ipynb):
  * target EF = Erate / Nrate, Box-Cox (PowerTransformer, standardize=False) fit on all rows
  * features: FAT (>=2 applications -> 1), STP (NT -> 1), Water, Tem, SOC, TN, pH, BD, Clay, CEC, Nrate,
    one-hot fertilizer {UOA(urea), others, CRF(=all EEF), manure, AN}, placement {SBC, Mix, DPM},
    crop {Rice, Wheat, Maize}; no scaling
  * RandomForestRegressor tuned by GridSearchCV(cv=10, random folds) over max_features / max_depth,
    min_samples_leaf=1, random_state=2023
  * prediction ensemble = 100 RFs on stratified bootstraps of all rows (stratified by fertilizer,
    placement, application times, tillage, crop)
  * mitigation scenarios = swapping fertilizer / placement / tillage / application inputs
Deviations (documented): coarser grid (compute), 300 trees during the search, the
1000-kg N cap is irrelevant here (max Nrate 624). The EEF subtypes are merged as in the original.
"""
from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import PowerTransformer
from sklearn.utils import resample

from common import RESULTS, group_kfold, load_data, metrics, random_kfold
from pairs import build_pairs, build_split_pairs

warnings.filterwarnings("ignore")
XU_FERT = {"Urea": "UOA", "CRF": "CRF", "UI": "CRF", "NI": "CRF", "DI": "CRF", "Manure": "manure", "AN": "AN",
           "Others": "others"}
X_COL = ["FAT", "STP", "Water", "Tem", "SOC", "TN", "pH", "BD", "Clay", "CEC", "Nrate",
         "UOA", "others", "CRF", "manure", "AN", "SBC", "Mix", "DPM", "Rice", "Wheat", "Maize"]


def xu_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(0.0, index=df.index, columns=X_COL)
    X["FAT"] = (df.Split >= 2).astype(float)
    X["STP"] = (df.Till == "NT").astype(float)
    for c in ["Water", "Tem", "SOC", "TN", "pH", "BD", "Clay", "CEC", "Nrate"]:
        X[c] = df[c].values
    fx = df.Fert.map(XU_FERT)
    for c in ["UOA", "others", "CRF", "manure", "AN"]:
        X[c] = (fx == c).astype(float)
    for c in ["SBC", "Mix", "DPM"]:
        X[c] = (df.Place == c).astype(float)
    for c in ["Rice", "Wheat", "Maize"]:
        X[c] = (df.Crop == c).astype(float)
    return X


def make_rf(best, seed=2023, n_estimators=500, n_jobs=1):
    return RandomForestRegressor(n_estimators=n_estimators, max_features=best["max_features"],
                                 min_samples_leaf=best["min_samples_leaf"], max_depth=best["max_depth"],
                                 random_state=seed, n_jobs=n_jobs)


def to_log_ef(pt, z):
    ef = pt.inverse_transform(np.asarray(z).reshape(-1, 1)).ravel()
    return np.log(np.clip(ef, 1e-5, None))


SWAPS = {  # pair treatment -> how the Xu feature vector of the control row is changed
    "UI": [("UOA", 0), ("CRF", 1)], "CRF": [("UOA", 0), ("CRF", 1)], "NI": [("UOA", 0), ("CRF", 1)],
    "DI": [("UOA", 0), ("CRF", 1)], "Manure": [("UOA", 0), ("manure", 1)],
    "DeepPlace": [("SBC", 0), ("DPM", 1)], "MixPlace": [("SBC", 0), ("Mix", 1)],
    "NoTill": [("STP", 1)], "Split": [("FAT", 1)],
}


def pair_effects(model, pt, X, P):
    """Model counterfactual lnRR for pairs: predict at the control row and at its swapped version."""
    Xc = X.loc[P.idx_c.values].copy()
    Xt = Xc.copy()
    for i, trt in enumerate(P.treatment.values):
        for c, v in SWAPS[trt]:
            Xt.iat[i, Xt.columns.get_loc(c)] = v
    return to_log_ef(pt, model.predict(Xt.values)) - to_log_ef(pt, model.predict(Xc.values))


def cv_job(best, pt, X, z, df, P, tr, te, seed):
    m = make_rf(best, seed=2023 + seed).fit(X.values[tr], z[tr])
    zp = m.predict(X.values[te])
    st = set(df.study.values[te])
    Pt = P[P.study.isin(st) & P.idx_c.isin(te) & P.idx_t.isin(te)]
    swap_eff = pair_effects(m, pt, X, Pt) if len(Pt) else np.array([])
    # direct contrast of the two observed rows (S-learner on actual rows)
    pos = pd.Series(np.arange(len(te)), index=te)
    row_eff = (to_log_ef(pt, zp[pos[Pt.idx_t].values]) - to_log_ef(pt, zp[pos[Pt.idx_c].values])) if len(Pt) else np.array([])
    return te, zp, Pt.assign(pred_swap=swap_eff, pred_rows=row_eff)


def summarize_pairs(Q, col):
    tm = Q.groupby("treatment")[["lnRR", col]].mean()
    st = Q.groupby(["study", "treatment"])[["lnRR", col]].mean()
    return {"effect_recovery": float((tm[col] * tm.lnRR).sum() / (tm.lnRR ** 2).sum()),
            "pair_r": float(np.corrcoef(Q.lnRR, Q[col])[0, 1]), "study_r": float(np.corrcoef(st.lnRR, st[col])[0, 1]),
            "pair_MAE": float(np.mean(np.abs(Q.lnRR - Q[col])))}


def main(n_jobs=8):
    t0 = time.time()
    df = load_data()
    X = xu_features(df)
    pt = PowerTransformer(method="box-cox", standardize=False).fit(df[["EF"]].values)
    z = pt.transform(df[["EF"]].values).ravel()
    P = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)

    # ---- 1. GridSearchCV exactly as in the original (random 10-fold), coarsened grid
    grid = {"n_estimators": [300], "random_state": [2023], "min_samples_leaf": [1],
            "max_features": [6, 9, 12, 15, 18, 21], "max_depth": [15, 25, None]}
    gs = GridSearchCV(RandomForestRegressor(), grid, cv=KFold(10, shuffle=True, random_state=2023), n_jobs=n_jobs)
    gs.fit(X.values, z)
    best = gs.best_params_
    print("best params:", best, "random-CV R2 (Box-Cox EF) = %.3f" % gs.best_score_, flush=True)

    # ---- 2. CV performance + held-out effects under random and study-grouped folds
    rows, effects = [], []
    for regime in ["random", "grouped"]:
        for s in range(3):
            splits = random_kfold(len(z), 10, s) if regime == "random" else group_kfold(df.study.values, 10, s)
            out = Parallel(n_jobs=n_jobs)(delayed(cv_job)(best, pt, X, z, df, P, tr, te, s) for tr, te in splits)
            oof = np.zeros(len(z))
            Q = []
            for te, zp, q in out:
                oof[te] = zp
                Q.append(q)
            Q = pd.concat(Q)
            lef = to_log_ef(pt, oof)
            logE_hat = lef + df.logN.values
            r = {"regime": regime, "seed": s, "R2_boxcoxEF": metrics(z, oof)["R2"],
                 "R2_EF": metrics(df.EF.values, np.exp(lef))["R2"], "R2_logE": metrics(df.logE.values, logE_hat)["R2"]}
            r.update({f"swap_{k}": v for k, v in summarize_pairs(Q, "pred_swap").items()})
            rows.append(r)
            effects.append(Q.assign(regime=regime, seed=s))
            print(regime, s, {k: round(v, 3) for k, v in r.items() if k not in ("regime", "seed")}, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "xu_rf_replication_cv.csv", index=False)
    E = pd.concat(effects)
    E.to_csv(RESULTS / "xu_rf_replication_pair_effects.csv", index=False)

    # ---- 3. 100-member stratified-bootstrap ensemble on all rows (as in the original) -> in-sample
    strat = df[["Fert", "Place", "Split", "Till", "Crop"]].astype(str).agg("|".join, axis=1)
    strat = strat.where(strat.map(strat.value_counts()) >= 2, "rare")
    base = df[(df.Fert == "Urea") & (df.Place == "SBC")]
    Xb = X.loc[base.index]
    scen = {"EEF": [("UOA", 0), ("CRF", 1)], "DeepPlace": [("SBC", 0), ("DPM", 1)],
            "MixPlace": [("SBC", 0), ("Mix", 1)], "Manure": [("UOA", 0), ("manure", 1)]}

    def member(i):
        idx = resample(np.arange(len(df)), replace=True, stratify=strat.values, random_state=i)
        m = make_rf(best, seed=best["random_state"]).fit(X.values[idx], z[idx])
        out = {"base": to_log_ef(pt, m.predict(Xb.values))}
        for k, sw in scen.items():
            Xs = Xb.copy()
            for c, v in sw:
                Xs[c] = v
            out[k] = to_log_ef(pt, m.predict(Xs.values))
        out["pairs"] = pair_effects(m, pt, X, P)
        return out

    members = Parallel(n_jobs=n_jobs)(delayed(member)(i) for i in range(5, 105))
    ens = {k: np.mean([mm[k] for mm in members], axis=0) for k in members[0]}
    mit = pd.DataFrame({k: (np.exp(ens[k] - ens["base"]) - 1) * 100 for k in scen}, index=base.index)
    mit.to_csv(RESULTS / "xu_rf_ensemble_mitigation_rows.csv")
    Pin = P.assign(pred_swap=ens["pairs"])
    ins = summarize_pairs(Pin, "pred_swap")
    # experiment reference: study-weighted pooled lnRR (EEF = all EEF subtypes vs urea)
    Pexp = P.assign(grp=P.treatment.replace({"UI": "EEF", "CRF": "EEF", "NI": "EEF", "DI": "EEF"}))
    exp_ = Pexp.groupby(["grp", "study"]).lnRR.mean().groupby("grp").mean()
    summ = pd.DataFrame({"XuRF_ensemble_insample_median_pct": mit.median(),
                         "experiment_pct": {k: (np.exp(exp_[k]) - 1) * 100 for k in scen}})
    print("\nin-sample 100-RF ensemble, pair effect metrics:", {k: round(v, 3) for k, v in ins.items()})
    print(summ.round(1).to_string())
    summ.to_csv(RESULTS / "xu_rf_ensemble_mitigation_median.csv")
    per = (pd.concat([E.groupby(["regime", "treatment"]).pred_swap.mean().unstack(0),
                      Pin.groupby("treatment").pred_swap.mean().rename("insample_ensemble"),
                      P.groupby("treatment").lnRR.mean().rename("observed")], axis=1))
    print(per.round(2).to_string())
    per.to_csv(RESULTS / "xu_rf_replication_per_treatment.csv")
    pd.Series({**best, "gs_random_cv_R2": gs.best_score_, **{f"insample_{k}": v for k, v in ins.items()}}).to_csv(
        RESULTS / "xu_rf_replication_best_params.csv")
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
