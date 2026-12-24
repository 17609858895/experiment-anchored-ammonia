"""Effect-learner variants evaluated on held-out within-study contrasts (study-grouped 10-fold x 3).

EA-VCBoost (FE priors) vs EA-VCBoost (pair-mean priors) with different shrinkage strengths,
plus the design-only PairForest. All priors/estimators use training studies only.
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
from vcboost import CONTEXT_NAMES, EAVCBoost, FERT_LEVELS, context_matrix, fe_prior, management_matrix

warnings.filterwarnings("ignore")
HEAD_OF = {f: 2 + i for i, f in enumerate(FERT_LEVELS)}
HEAD_OF.update({"DeepPlace": 9, "MixPlace": 10, "NoTill": 11, "Split": 12})
TRT_OF_HEAD = {"CRF": 0, "UI": 1, "NI": 2, "DI": 3, "Manure": 4, "DeepPlace": 7, "MixPlace": 8, "NoTill": 9}


def pair_prior(pairs_tr, tau_fe):
    """Study-weighted mean lnRR per practice (design-cleanest); FE value where no pairs."""
    tau = tau_fe.copy()
    for trt, k in TRT_OF_HEAD.items():
        g = pairs_tr[pairs_tr.treatment == trt]
        if g.study.nunique() >= 3:
            tau[k] = g.groupby("study").lnRR.mean().mean()
    g = pairs_tr[pairs_tr.treatment == "Split"]
    if g.study.nunique() >= 3:
        tau[10] = (g.lnRR / g.dlogsplit).groupby(g.study).mean().mean()
    return tau


def tau_for_pairs(H, P, df):
    out = []
    for _, r in P.iterrows():
        v = H[int(r.idx_c), HEAD_OF[r.treatment]]
        if r.treatment == "Split":
            v *= r.dlogsplit
        out.append(v)
    return np.array(out)


def job(variant, seed, f, tr, te, df, Z, u, M, y, g, pairs):
    dtr = df.iloc[tr]
    st_te = set(df.study.values[te])
    Ptr, Pte = pairs[~pairs.study.isin(st_te)], pairs[pairs.study.isin(st_te)]
    b0, tfe = fe_prior(dtr)
    if variant == "PairForest":
        pr = np.zeros(len(Pte))
        for trt in Pte.treatment.unique():
            a, b = Ptr[Ptr.treatment == trt], Pte.treatment.values == trt
            q = Pte[b]
            if len(a) >= 15:
                Xa = np.c_[Z[a.idx_c.astype(int)], np.log(df.Nrate.values[a.idx_c.astype(int)])]
                rf = RandomForestRegressor(300, min_samples_leaf=5, max_features=0.6, random_state=seed, n_jobs=1)
                rf.fit(Xa, a.lnRR.values, sample_weight=1.0 / a.groupby("study").lnRR.transform("size").values)
                pr[b] = rf.predict(np.c_[Z[q.idx_c.astype(int)], np.log(df.Nrate.values[q.idx_c.astype(int)])])
            else:
                pr[b] = a.lnRR.mean() if len(a) else 0.0
    else:
        parts = variant.split("|")
        kind, lam = parts[0], parts[1]
        re = not (len(parts) > 2 and parts[2] == "noRE")
        prior = {"pairprior": lambda: pair_prior(Ptr, tfe), "fe": lambda: tfe, "zero": lambda: np.zeros_like(tfe)}[kind]()
        m = EAVCBoost(n_rounds=400, lr_a=0.06, lam_tau=float(lam), b0=b0, seed=seed, random_effects=re)
        m.fit(Z[tr], u[tr], M[tr], y[tr], g[tr], tau_prior=prior)
        H = m.heads(Z).values
        pr = tau_for_pairs(H, Pte, df)
    return pd.DataFrame({"variant": variant, "seed": seed, "study": Pte.study.values, "treatment": Pte.treatment.values,
                         "obs": Pte.lnRR.values, "pred": pr})


def main(n_jobs=4, variants=None, tag=""):
    df = load_data()
    Z, (u, M), y, g = context_matrix(df), management_matrix(df), df.logE.values, df.study.values
    pairs = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    pairs["dlogsplit"] = np.log(df.Split.values[pairs.idx_t.astype(int)]) - np.log(df.Split.values[pairs.idx_c.astype(int)])
    variants = variants or ["PairForest", "fe|0.025", "pairprior|0.025", "pairprior|0.1", "pairprior|0.4"]
    jobs = [(v, s, f, tr, te) for v in variants for s in range(3) for f, (tr, te) in enumerate(group_kfold(g, 10, s))]
    out = Parallel(n_jobs=n_jobs)(delayed(job)(v, s, f, tr, te, df, Z, u, M, y, g, pairs) for v, s, f, tr, te in jobs)
    PR = pd.concat(out, ignore_index=True)
    PR.to_csv(RESULTS / f"effect_learner_variants{tag}_pairs.csv", index=False)
    rows = []
    for (v, s), q in PR.groupby(["variant", "seed"]):
        st = q.groupby(["study", "treatment"])[["obs", "pred"]].mean()
        tm = q.groupby("treatment")[["obs", "pred"]].mean()
        rows.append({"variant": v, "seed": s, "pair_MAE": np.mean(np.abs(q.obs - q.pred)),
                     "pair_r": np.corrcoef(q.obs, q.pred)[0, 1], "study_r": np.corrcoef(st.obs, st.pred)[0, 1],
                     "study_MAE": np.mean(np.abs(st.obs - st.pred)),
                     "effect_recovery": float(np.sum(tm.pred * tm.obs) / np.sum(tm.obs ** 2))})
    R = pd.DataFrame(rows).groupby("variant").mean().drop(columns="seed")
    R.to_csv(RESULTS / f"effect_learner_variants{tag}_summary.csv")
    print(R.round(3).to_string())
    t = PR.groupby(["treatment", "variant"]).pred.mean().unstack().round(2)
    t.insert(0, "obs", PR.groupby("treatment").obs.mean().round(2))
    print(t.to_string())


if __name__ == "__main__":
    nj = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    if len(sys.argv) > 2:
        main(nj, sys.argv[2].split(","), "_" + sys.argv[3] if len(sys.argv) > 3 else "_extra")
    else:
        main(nj)
