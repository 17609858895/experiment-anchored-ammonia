"""Transport-calibrated effect layer with study-level conformal intervals.

For practice k:  tau_k(z) = taubar_k + alpha_k * h_k(z)
  taubar_k : study-weighted mean within-study lnRR (experimental anchor)
  h_k      : random forest on pair deviations (lnRR - taubar_k), study-weighted
  alpha_k  : in [0, 1], chosen by inner study-grouped CV (alpha = 0 -> constant anchor,
             alpha = 1 -> full meta-forest); alpha_k is a 'transferable heterogeneity index'.
Uncertainty for an unseen study: split-conformal on inner out-of-fold study-level residuals
(exchangeable unit = study) -> 80 % / 90 % intervals and a conformal predictive probability of
a >= 30 % reduction. Everything is nested inside outer study-grouped 10-fold x 3 repeats.
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor

from common import RESULTS, group_kfold, load_data
from pairs import build_pairs, build_split_pairs
from vcboost import CONTEXT_NAMES, context_matrix

warnings.filterwarnings("ignore")
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
LN07 = np.log(0.7)


def features(df, P):
    Z = context_matrix(df.loc[P.idx_c.values])
    return np.c_[Z, np.log(df.Nrate.values[P.idx_c.values]), P.dlogsplit.values]


def anchor(P):
    return P.groupby("study").lnRR.mean().mean()


def fit_h(P, F, seed):
    w = 1.0 / P.groupby("study").lnRR.transform("size").values
    rf = RandomForestRegressor(300, min_samples_leaf=5, max_features=0.6, random_state=seed, n_jobs=1)
    return rf.fit(F, P.lnRR.values - anchor(P), sample_weight=w)


def study_level(P, pred):
    return pd.DataFrame({"study": P.study.values, "obs": P.lnRR.values, "pred": pred}).groupby("study").mean()


def practice_fold(Ptr, Ftr, Pte, Fte, seed):
    """Inner CV -> alpha, conformal scores; outer prediction for test pairs."""
    st = Ptr.study.values
    n_st = len(np.unique(st))
    inner = group_kfold(st, min(5, n_st), seed=seed + 31)
    oof = {a: np.zeros(len(Ptr)) for a in ALPHAS}
    for itr, ite in inner:
        A, Fa = Ptr.iloc[itr], Ftr[itr]
        tb = anchor(A)
        h = fit_h(A, Fa, seed).predict(Ftr[ite]) if A.study.nunique() >= 4 else np.zeros(len(ite))
        for a in ALPHAS:
            oof[a][ite] = tb + a * h
    err = {a: np.mean(np.abs(study_level(Ptr, oof[a]).pipe(lambda d: d.obs - d.pred))) for a in ALPHAS}
    a_best = min(err, key=err.get)
    scores = study_level(Ptr, oof[a_best]).pipe(lambda d: d.obs - d.pred).values  # signed study residuals
    tb = anchor(Ptr)
    h = fit_h(Ptr, Ftr, seed).predict(Fte) if n_st >= 4 else np.zeros(len(Fte))
    return a_best, tb + a_best * h, tb + 1.0 * h, np.full(len(Fte), tb), scores


def conformal(pred_study, scores, level):
    n = len(scores)
    q = np.quantile(np.abs(scores), min(1.0, np.ceil((n + 1) * level) / n), method="higher")
    return pred_study - q, pred_study + q


def outer_job(seed, f, tr_st, te_st, P, F):
    rows, alphas = [], []
    pooled_scores = []
    per = {}
    for trt in P.treatment.unique():
        mtr = (P.treatment == trt).values & P.study.isin(tr_st).values
        mte = (P.treatment == trt).values & P.study.isin(te_st).values
        if mte.sum() == 0 or P[mtr].study.nunique() < 3:
            continue
        a, pr, pr_full, pr_const, sc = practice_fold(P[mtr], F[mtr], P[mte], F[mte], seed)
        per[trt] = (mte, pr, pr_full, pr_const, sc)
        pooled_scores.append(sc)
        alphas.append({"seed": seed, "fold": f, "treatment": trt, "alpha": a})
    pooled_scores = np.concatenate(pooled_scores) if pooled_scores else np.array([0.0])
    for trt, (mte, pr, pr_full, pr_const, sc) in per.items():
        Pte = P[mte]
        S = pd.DataFrame({"study": Pte.study.values, "obs": Pte.lnRR.values, "pred": pr, "pred_full": pr_full,
                          "pred_const": pr_const}).groupby("study").mean()
        use = sc if len(sc) >= 15 else pooled_scores
        for lev in (0.8, 0.9):
            lo, hi = conformal(S.pred.values, use, lev)
            S[f"lo{int(lev*100)}"], S[f"hi{int(lev*100)}"] = lo, hi
        # conformal predictive probability of >= 30 % reduction
        S["p_red30"] = [np.mean(p + use < LN07) for p in S.pred.values]
        S["treatment"], S["seed"], S["fold"] = trt, seed, f
        rows.append(S.reset_index())
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(), pd.DataFrame(alphas)


def main(n_jobs=8):
    df = load_data()
    P = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    P["dlogsplit"] = np.log(df.Split.values[P.idx_t]) - np.log(df.Split.values[P.idx_c])
    F = features(df, P)
    jobs = []
    for s in range(3):
        for f, (tr, te) in enumerate(group_kfold(df.study.values, 10, seed=s)):
            jobs.append((s, f, set(df.study.values[tr]), set(df.study.values[te])))
    out = Parallel(n_jobs=n_jobs)(delayed(outer_job)(s, f, a, b, P, F) for s, f, a, b in jobs)
    S = pd.concat([o[0] for o in out], ignore_index=True)
    A = pd.concat([o[1] for o in out], ignore_index=True)
    S.to_csv(RESULTS / "effect_layer_conformal_studies.csv", index=False)
    A.to_csv(RESULTS / "effect_layer_alpha.csv", index=False)
    rows = []
    for s, q in S.groupby("seed"):
        r = {"seed": s}
        tm = q.groupby("treatment")[["obs", "pred", "pred_full", "pred_const"]].mean()
        for c in ["pred", "pred_full", "pred_const"]:
            r[f"{c}_study_r"] = np.corrcoef(q.obs, q[c])[0, 1]
            r[f"{c}_study_MAE"] = np.mean(np.abs(q.obs - q[c]))
            r[f"{c}_recovery"] = float((tm[c] * tm.obs).sum() / (tm.obs ** 2).sum())
        for lev in (80, 90):
            r[f"cover{lev}"] = np.mean((q.obs >= q[f"lo{lev}"]) & (q.obs <= q[f"hi{lev}"]))
            r[f"width{lev}"] = np.mean(q[f"hi{lev}"] - q[f"lo{lev}"])
        yb = (q.obs < LN07).astype(float)
        r["brier_p_red30"] = np.mean((q.p_red30 - yb) ** 2)
        r["brier_climatology"] = np.mean((yb.mean() - yb) ** 2)
        rows.append(r)
    R = pd.DataFrame(rows).mean().drop("seed")
    R.to_csv(RESULTS / "effect_layer_conformal_summary.csv")
    print(R.round(3).to_string())
    print("\nalpha_k (share of folds) by practice:")
    print(A.groupby("treatment").alpha.value_counts(normalize=True).unstack().fillna(0).round(2).to_string())
    print("\nper-practice coverage (90 %) and mean width:")
    print(S.assign(c90=(S.obs >= S.lo90) & (S.obs <= S.hi90), w90=S.hi90 - S.lo90)
          .groupby("treatment")[["c90", "w90"]].mean().round(2).to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
