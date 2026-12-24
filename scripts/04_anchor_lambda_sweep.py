"""lambda sweep for within-site contrast-anchored boosting (AnchorXGB, AnchorDR).

Out-of-study (study-grouped 10-fold x 3) evaluation of
  (i) absolute log emission R2,
  (ii) recovery of held-out within-study management contrasts (lnRR, pairs),
  (iii) recovery of held-out within-study N-rate elasticities (dose series).
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from anchorboost import AnchorDR, AnchorXGB
from common import RESULTS, design_matrix, group_kfold, load_data, metrics
from pairs import build_dose_series, build_pairs, build_split_pairs
from vcboost import fe_prior

warnings.filterwarnings("ignore")
LAMS = [0.0, 1.0, 3.0, 10.0, 30.0]


def run(kind, lam, seed, f, tr, te, df, X, Xn, y, site, pairs, series_df):
    ln = df.logN.values
    if kind == "AnchorXGB":
        m = AnchorXGB(lam=lam, seed=seed).fit(X[tr], y[tr], site[tr])
        p = np.full(len(y), np.nan)
        p[te] = m.predict(X[te])
        bser = None
    else:
        b0, _ = fe_prior(df.iloc[tr])
        m = AnchorDR(lam=lam, b0=b0, seed=seed).fit(Xn[tr], ln[tr], y[tr], site[tr])
        p = np.full(len(y), np.nan)
        p[te] = m.predict(Xn[te], ln[te])
        bser = m.params_(Xn)[1]
    te_st = set(df.study.values[te])
    P = pairs[pairs.study.isin(te_st)]
    pr = p[P.idx_t.astype(int).values] - p[P.idx_c.astype(int).values]
    pair_rows = pd.DataFrame({"kind": kind, "lam": lam, "seed": seed, "study": P.study.values,
                              "treatment": P.treatment.values, "obs": P.lnRR.values, "pred": pr})
    S = series_df[series_df.study.isin(te_st)]
    sl = []
    for s, g in S.groupby("series"):
        idx = g.index.values
        obs = np.polyfit(ln[idx], y[idx], 1)[0]
        pred = np.polyfit(ln[idx], p[idx], 1)[0] if bser is None else bser[idx].mean()
        sl.append({"kind": kind, "lam": lam, "seed": seed, "series": s, "obs": obs, "pred": pred})
    return {"kind": kind, "lam": lam, "seed": seed, "fold": f, "te": te, "p": p[te]}, pair_rows, pd.DataFrame(sl)


def main():
    df = load_data()
    X = design_matrix(df).values
    Xn = design_matrix(df, drop_n=True).values
    y = df.logE.values
    site = df.site.values
    pairs = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    series_df = build_dose_series(df)
    jobs = [(k, lam, s, f, tr, te) for k in ["AnchorXGB", "AnchorDR"] for lam in LAMS for s in range(3)
            for f, (tr, te) in enumerate(group_kfold(df.study.values, 10, seed=s))]
    out = Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 6, verbose=0)(
        delayed(run)(k, lam, s, f, tr, te, df, X, Xn, y, site, pairs, series_df) for k, lam, s, f, tr, te in jobs)
    preds = {}
    PR, SL = [], []
    for a, pr, sl in out:
        key = (a["kind"], a["lam"], a["seed"])
        preds.setdefault(key, np.zeros(len(y)))[a["te"]] = a["p"]
        PR.append(pr)
        SL.append(sl)
    PR, SL = pd.concat(PR), pd.concat(SL)
    rows = []
    for (k, lam, s), oof in preds.items():
        pr = PR[(PR.kind == k) & (PR.lam == lam) & (PR.seed == s)]
        st = pr.groupby(["study", "treatment"])[["obs", "pred"]].mean()
        sl = SL[(SL.kind == k) & (SL.lam == lam) & (SL.seed == s)]
        rows.append({"kind": k, "lam": lam, "seed": s, "R2_log": metrics(y, oof)["R2"],
                     "pair_MAE": np.mean(np.abs(pr.obs - pr.pred)), "pair_r": np.corrcoef(pr.obs, pr.pred)[0, 1],
                     "study_r": np.corrcoef(st.obs, st.pred)[0, 1], "study_MAE": np.mean(np.abs(st.obs - st.pred)),
                     "slope_r": np.corrcoef(sl.obs, sl.pred)[0, 1], "slope_MAE": np.mean(np.abs(sl.obs - sl.pred))})
        pd.DataFrame({"oof": oof}).to_csv(RESULTS / f"oof_{k}_lam{lam:g}_s{s}.csv", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "anchor_lambda_sweep.csv", index=False)
    PR.to_csv(RESULTS / "anchor_lambda_pairs.csv", index=False)
    SL.to_csv(RESULTS / "anchor_lambda_slopes.csv", index=False)
    print(R.groupby(["kind", "lam"]).mean().drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    main()
