"""Does the weak response of input swap come from the learner or from confounding by study?

A  Three learners (linear regression, random forest, LightGBM) are fitted to ln emission with and without the study
   means of all inputs as additional predictors. Study means absorb differences between studies, so the effect of a
   practice is learned from variation within studies. Withheld-study effect recovery is compared.
B  Accuracy for practice means of withheld studies, including the correlation within practices.
C  Difference in mean ln emission between placements in the raw data, by crop.
Outputs: results/confounding_*.csv. Run from scripts/.
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from common import RESULTS, design_matrix, group_kfold, load_data
from pairs import build_pairs, build_split_pairs

warnings.filterwarnings("ignore")


def learner(name, seed):
    if name == "Linear":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "RF":
        return RandomForestRegressor(500, min_samples_leaf=2, max_features=0.5, n_jobs=1, random_state=seed)
    return LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=24, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, min_child_samples=10, reg_lambda=2.0, n_jobs=1, verbose=-1, random_state=seed)


def job(name, means, seed, tr, te, df, X, P):
    Z = np.c_[X, pd.DataFrame(X).groupby(df.study.values).transform("mean").values] if means else X
    m = learner(name, seed).fit(Z[tr], df.logE.values[tr])
    Q = P[P.study.isin(set(df.study.values[te]))]
    pred = m.predict(Z[Q.idx_t.values]) - m.predict(Z[Q.idx_c.values])
    return pd.DataFrame({"learner": name, "study_means": means, "seed": seed, "study": Q.study.values,
                         "treatment": Q.treatment.values, "obs": Q.lnRR.values, "pred": pred})


def recovery(q):
    m = q.groupby("treatment")[["obs", "pred"]].mean()
    return (m.obs * m.pred).sum() / (m.obs ** 2).sum()


def accuracy(q):
    s = q.groupby(["treatment", "study"])[["obs", "pred"]].mean().reset_index()
    d = s[["obs", "pred"]] - s.groupby("treatment")[["obs", "pred"]].transform("mean")
    e = s.obs - s.pred
    return pd.Series({"recovery": recovery(q), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                      "study_r": np.corrcoef(s.obs, s.pred)[0, 1] if s.pred.std() > 0 else np.nan,
                      "within_practice_r": np.corrcoef(d.obs, d.pred)[0, 1] if d.pred.std() > 1e-6 else np.nan,
                      "skill": 1 - (e ** 2).sum() / (s.obs ** 2).sum()})


def main(n_jobs=4):
    df = load_data()
    X = design_matrix(df).values
    P = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    jobs = [(n, m, s, tr, te) for n in ["Linear", "RF", "LightGBM"] for m in [False, True] for s in range(3)
            for tr, te in group_kfold(df.study.values, 10, seed=s)]
    Q = pd.concat(Parallel(n_jobs=n_jobs)(delayed(job)(*j, df, X, P) for j in jobs), ignore_index=True)
    Q.to_csv(RESULTS / "confounding_pairs.csv", index=False)
    R = Q.groupby(["learner", "study_means", "seed"]).apply(accuracy).groupby(["learner", "study_means"]).mean()
    st = Q.study.unique()
    rng = np.random.default_rng(26)
    A = Q.groupby(["learner", "study_means", "study", "treatment"]).agg(o=("obs", "sum"), p=("pred", "sum"), n=("obs", "size")).reset_index()
    out = []
    for _ in range(500):
        c = A.study.map(pd.Series(rng.choice(st, len(st))).value_counts()).fillna(0).values
        T = A.assign(o=A.o * c, p=A.p * c, n=A.n * c).groupby(["learner", "study_means", "treatment"])[["o", "p", "n"]].sum()
        T = T[T.n > 0]
        o, p = T.o / T.n, T.p / T.n
        g = ["learner", "study_means"]
        out.append((o * p).groupby(g).sum() / (o ** 2).groupby(g).sum())
    bs = pd.concat(out, axis=1)
    R["lo"], R["hi"] = bs.quantile(.025, axis=1), bs.quantile(.975, axis=1)
    R.to_csv(RESULTS / "confounding_recovery.csv")
    print(R.round(3).to_string())
    for n in ["Linear", "RF", "LightGBM"]:
        d = bs.loc[(n, True)] - bs.loc[(n, False)]
        print(n, "difference", np.percentile(d, [2.5, 50, 97.5]).round(2))
    a = df.groupby(["Crop", "Place"]).logE.agg(["mean", "size"]).unstack(0)
    a.to_csv(RESULTS / "confounding_raw_placement.csv")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
