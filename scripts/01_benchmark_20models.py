"""Benchmark 20 regression algorithms + stacking for seasonal NH3 emission (Erate).

Two validation regimes:
  * random 10-fold (row-level; comparable to most published RF studies)
  * study-grouped 10-fold x 3 repeats (311 studies; tests transfer to new studies)
Target modelled on log scale; raw-scale metrics use exp(pred) * Duan smearing factor.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (BayesianRidge, ElasticNet, Lasso, LinearRegression, Ridge)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

from common import RESULTS, design_matrix, group_kfold, load_data, metrics, random_kfold

warnings.filterwarnings("ignore")


def S(m):
    return make_pipeline(StandardScaler(), m)


MODELS = {
    "OLS": S(LinearRegression()),
    "Ridge": S(Ridge(alpha=1.0)),
    "Lasso": S(Lasso(alpha=0.005, max_iter=20000)),
    "ElasticNet": S(ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000)),
    "BayesRidge": S(BayesianRidge()),
    "KNN": S(KNeighborsRegressor(n_neighbors=7, weights="distance")),
    "SVR": S(SVR(C=3.0, epsilon=0.05, gamma="scale")),
    "KRR": S(KernelRidge(alpha=0.3, kernel="rbf", gamma=0.05)),
    "GPR": S(GaussianProcessRegressor(ConstantKernel() * RBF(np.ones(1) * 3.0) + WhiteKernel(0.3),
                                      normalize_y=True, n_restarts_optimizer=0)),
    "DT": DecisionTreeRegressor(min_samples_leaf=8, random_state=0),
    "RF": RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.5, n_jobs=1, random_state=0),
    "ET": ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.7, n_jobs=1, random_state=0),
    "Bagging": BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=3), n_estimators=200, random_state=0),
    "AdaBoost": AdaBoostRegressor(DecisionTreeRegressor(max_depth=6), n_estimators=300, learning_rate=0.05, random_state=0),
    "GBDT": GradientBoostingRegressor(n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8, random_state=0),
    "HistGB": HistGradientBoostingRegressor(max_iter=600, learning_rate=0.04, max_leaf_nodes=24, l2_regularization=1.0, random_state=0),
    "XGBoost": XGBRegressor(n_estimators=700, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=3, reg_lambda=2.0, n_jobs=1, random_state=0),
    "LightGBM": LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=24, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, min_child_samples=10, reg_lambda=2.0, n_jobs=1, verbose=-1, random_state=0),
    "CatBoost": CatBoostRegressor(iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=3, verbose=0,
                                  thread_count=1, random_seed=0, allow_writing_files=False),
    "MLP": S(MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-3, learning_rate_init=2e-3, max_iter=800,
                          early_stopping=True, random_state=0)),
}
STACK_BASE = ["RF", "ET", "HistGB", "XGBoost", "LightGBM", "CatBoost", "SVR", "KRR", "KNN", "MLP"]


def fit_predict(name, Xtr, ytr, Xte):
    m = clone(MODELS[name])
    if name == "GPR":  # isotropic RBF keeps memory O(n^2) (ARD gradient needs n^2*d)
        k = ConstantKernel() * RBF(3.0, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(0.3)
        m.set_params(gaussianprocessregressor__kernel=k)
    m.fit(Xtr, ytr)
    return m.predict(Xte), m.predict(Xtr)


def run_fold(name, X, y, tr, te):
    p, ptr = fit_predict(name, X[tr], y[tr], X[te])
    return te, p, ptr, tr


def stack_fold(X, y, groups, tr, te, seed):
    """Proper nested stacking: inner grouped OOF -> non-negative linear meta-learner."""
    from scipy.optimize import nnls

    inner = group_kfold(groups[tr], 5, seed=seed + 100)
    Z = np.zeros((len(tr), len(STACK_BASE)))
    for itr, ite in inner:
        for j, nm in enumerate(STACK_BASE):
            Z[ite, j] = fit_predict(nm, X[tr][itr], y[tr][itr], X[tr][ite])[0]
    w, _ = nnls(np.c_[Z, np.ones(len(tr))], y[tr])
    Zte = np.column_stack([fit_predict(nm, X[tr], y[tr], X[te])[0] for nm in STACK_BASE])
    return te, np.c_[Zte, np.ones(len(te))] @ w, w


def evaluate(df, X, y, splits_list, regime):
    rows, oof_all = [], {}
    for name in MODELS:
        t0 = time.time()
        reps = []
        for r, splits in enumerate(splits_list):
            nj = 3 if name in ("GPR", "KRR") else 10
            out = Parallel(n_jobs=nj)(delayed(run_fold)(name, X, y, tr, te) for tr, te in splits)
            oof = np.zeros(len(y))
            tr_r2 = []
            for te, p, ptr, tr in out:
                oof[te] = p
                tr_r2.append(metrics(y[tr], ptr)["R2"])
            reps.append((oof, np.mean(tr_r2)))
        for r, (oof, trr2) in enumerate(reps):
            smear = np.mean(np.exp(y - oof))
            m_log = metrics(y, oof)
            m_raw = metrics(np.exp(y), np.exp(oof) * smear)
            rows.append({"regime": regime, "model": name, "repeat": r, "train_R2_log": trr2,
                         "R2_log": m_log["R2"], "RMSE_log": m_log["RMSE"],
                         "R2_raw": m_raw["R2"], "RMSE_raw": m_raw["RMSE"], "MAE_raw": m_raw["MAE"]})
        oof_all[name] = reps[0][0]
        print(f"[{regime}] {name:10s} R2_log={np.mean([r['R2_log'] for r in rows if r['model']==name]):.3f} "
              f"R2_raw={np.mean([r['R2_raw'] for r in rows if r['model']==name]):.3f} ({time.time()-t0:.0f}s)", flush=True)
    return rows, oof_all


def main():
    df = load_data()
    X = design_matrix(df).values
    y = df["logE"].values
    groups = df["study"].values

    rand_splits = [random_kfold(len(y), 10, seed=s) for s in range(3)]
    grp_splits = [group_kfold(groups, 10, seed=s) for s in range(3)]

    rows_r, oof_r = evaluate(df, X, y, rand_splits, "random")
    rows_g, oof_g = evaluate(df, X, y, grp_splits, "grouped")

    # stacking under both regimes
    for regime, splits_list in [("random", rand_splits), ("grouped", grp_splits)]:
        for r, splits in enumerate(splits_list):
            out = Parallel(n_jobs=4)(delayed(stack_fold)(X, y, groups, tr, te, r) for tr, te in splits)
            oof = np.zeros(len(y))
            W = []
            for te, p, w in out:
                oof[te] = p
                W.append(w)
            smear = np.mean(np.exp(y - oof))
            m_log, m_raw = metrics(y, oof), metrics(np.exp(y), np.exp(oof) * smear)
            row = {"regime": regime, "model": "Stacking", "repeat": r, "train_R2_log": np.nan,
                   "R2_log": m_log["R2"], "RMSE_log": m_log["RMSE"], "R2_raw": m_raw["R2"],
                   "RMSE_raw": m_raw["RMSE"], "MAE_raw": m_raw["MAE"]}
            (rows_r if regime == "random" else rows_g).append(row)
            if r == 0:
                (oof_r if regime == "random" else oof_g)["Stacking"] = oof
                pd.DataFrame(W, columns=STACK_BASE + ["intercept"]).to_csv(RESULTS / f"stack_weights_{regime}.csv", index=False)
            print(f"[{regime}] Stacking r{r} R2_log={m_log['R2']:.3f} R2_raw={m_raw['R2']:.3f}", flush=True)

    res = pd.DataFrame(rows_r + rows_g)
    res.to_csv(RESULTS / "benchmark_20models_all_repeats.csv", index=False)
    summ = res.groupby(["regime", "model"]).agg(["mean", "std"]).drop(columns="repeat")
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.to_csv(RESULTS / "benchmark_20models_summary.csv")
    pd.DataFrame(oof_r).assign(study=groups, logE=y).to_csv(RESULTS / "oof_random.csv", index=False)
    pd.DataFrame(oof_g).assign(study=groups, logE=y).to_csv(RESULTS / "oof_grouped.csv", index=False)
    piv = res.groupby(["model", "regime"])[["R2_log", "R2_raw"]].mean().unstack()
    print(piv.sort_values(("R2_log", "grouped"), ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
