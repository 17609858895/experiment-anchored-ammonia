"""Contrast-graph projection of within-site experiments (practice potentials + curl).

Every pair of observations inside one site (same study, crop, year, climate and soil) is an
edge of a contrast graph. Its log-emission difference is decomposed as
    dy_ij = (D_i - D_j) beta + r_ij,
D = management design (log N/N0, 7 fertilizer contrasts vs urea, deep/mixed placement vs surface,
no-till, log application number). The least-squares projection onto the gradient space gives
consistent 'practice potentials' beta (identical to the within-site fixed-effects / network
meta-analysis consistency model); r_ij is the non-additive ('curl') remainder: interactions,
inconsistency and noise. Gradient share = 1 - SS(r) / SS(dy).
Out-of-study tests (study-grouped 10-fold x 3):
  (i)  held-out single-factor pairs: graph potentials vs pairs-only anchor vs RF S-learner;
  (ii) held-out multi-factor contrasts: additive graph prediction vs observed (additivity test).
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd

from common import NUM_SITE, RESULTS, group_kfold, load_data
from pairs import build_pairs, build_split_pairs
from vcboost import FERT_LEVELS, management_matrix

warnings.filterwarnings("ignore")
DIMS = ["logN"] + FERT_LEVELS + ["DPM", "Mix", "NT", "logSplit"]
TRT_DIM = {"CRF": "CRF", "UI": "UI", "NI": "NI", "DI": "DI", "Manure": "Manure", "DeepPlace": "DPM",
           "MixPlace": "Mix", "NoTill": "NT", "Split": "logSplit"}


def site_key(df):
    return df[["study", "Crop", "year"] + NUM_SITE].astype(str).agg("|".join, axis=1)


def contrast_edges(df):
    u, M = management_matrix(df)
    D = np.c_[u, M]
    key = site_key(df).values
    rows = []
    for k, idx in pd.Series(np.arange(len(df))).groupby(key):
        idx = idx.values
        for i, j in itertools.combinations(idx, 2):
            d = D[i] - D[j]
            if np.abs(d).sum() < 1e-12:
                continue  # replicate rows of identical management: pure noise edge, skip
            rows.append((df.study.values[i], k, i, j, df.logE.values[i] - df.logE.values[j], *d))
    E = pd.DataFrame(rows, columns=["study", "site", "i", "j", "dy"] + DIMS)
    nz = (E[DIMS].abs() > 1e-12)
    E["n_factors"] = nz[[c for c in DIMS if c != "logN"]].sum(1) + nz["logN"].astype(int)
    return E


def fit_potentials(E, ridge=1e-3):
    """Weighted least squares; each site's edges share unit total weight (sites with many
    treatments do not dominate)."""
    w = 1.0 / E.groupby("site").dy.transform("size").values
    X, y = E[DIMS].values, E.dy.values
    A = X.T @ (X * w[:, None]) + ridge * np.eye(len(DIMS))
    beta = np.linalg.solve(A, X.T @ (y * w))
    r = y - X @ beta
    gshare = 1 - np.sum(w * r ** 2) / np.sum(w * y ** 2)
    return pd.Series(beta, index=DIMS), gshare


def boot_potentials(E, n=500, seed=0):
    rng = np.random.default_rng(seed)
    st = E.study.unique()
    g = {s: d for s, d in E.groupby("study")}
    B = []
    for _ in range(n):
        Eb = pd.concat([g[s].assign(site=g[s].site + f"#{k}") for k, s in enumerate(rng.choice(st, len(st)))],
                       ignore_index=True)
        B.append(fit_potentials(Eb)[0].values)
    return pd.DataFrame(B, columns=DIMS)


def main():
    df = load_data()
    E = contrast_edges(df)
    print(f"edges: {len(E)}  sites: {E.site.nunique()}  studies: {E.study.nunique()}")
    print("edges by number of differing factors:", E.n_factors.value_counts().sort_index().to_dict())
    beta, gs = fit_potentials(E)
    B = boot_potentials(E, n=300)
    pot = pd.DataFrame({"beta": beta, "lo": B.quantile(0.025), "hi": B.quantile(0.975)})
    pot["pct"] = (np.exp(pot.beta) - 1) * 100
    print("\npractice potentials (log-ratio vs urea/surface/CT/single; logN = N elasticity):")
    print(pot.round(3).to_string())
    print(f"gradient share (additive, consistent part of within-site variance) = {gs:.3f}")
    pot.to_csv(RESULTS / "contrast_graph_potentials.csv")
    E.to_csv(RESULTS / "contrast_graph_edges.csv", index=False)

    # network edge counts between practice levels (for the network figure)
    lv = df.Fert.astype(str) + "+" + df.Place.astype(str)
    net = []
    for _, r in E.iterrows():
        a, b = lv.iat[int(r.i)], lv.iat[int(r.j)]
        if a != b:
            net.append(tuple(sorted((a, b))))
    pd.Series(net).value_counts().rename_axis("edge").reset_index(name="n").to_csv(
        RESULTS / "contrast_graph_network_edges.csv", index=False)

    # ---------------- out-of-study validation
    P = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    P["dlogsplit"] = np.log(df.Split.values[P.idx_t]) - np.log(df.Split.values[P.idx_c])
    rows, multi = [], []
    for s in range(3):
        for f, (tr, te) in enumerate(group_kfold(df.study.values, 10, seed=s)):
            st_te = set(df.study.values[te])
            Etr = E[~E.study.isin(st_te)]
            b, _ = fit_potentials(Etr)
            Ptr, Pte = P[~P.study.isin(st_te)], P[P.study.isin(st_te)]
            for _, r in Pte.iterrows():
                g = b[TRT_DIM[r.treatment]] * (r.dlogsplit if r.treatment == "Split" else 1.0)
                a = Ptr[Ptr.treatment == r.treatment].groupby("study").lnRR.mean().mean()
                if r.treatment == "Split":
                    a = (Ptr[Ptr.treatment == "Split"].lnRR / Ptr[Ptr.treatment == "Split"].dlogsplit).groupby(
                        Ptr[Ptr.treatment == "Split"].study).mean().mean() * r.dlogsplit
                rows.append({"seed": s, "study": r.study, "treatment": r.treatment, "obs": r.lnRR,
                             "graph": g, "anchor": a})
            Ete = E[E.study.isin(st_te) & (E.n_factors >= 2)]
            if len(Ete):
                multi.append(pd.DataFrame({"seed": s, "study": Ete.study.values, "n_factors": Ete.n_factors.values,
                                           "obs": Ete.dy.values, "pred": Ete[DIMS].values @ b.values}))
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "contrast_graph_oos_pairs.csv", index=False)
    out = []
    for (s), q in R.groupby("seed"):
        st = q.groupby(["study", "treatment"])[["obs", "graph", "anchor"]].mean()
        for m in ["graph", "anchor"]:
            tm = q.groupby("treatment")[["obs", m]].mean()
            out.append({"seed": s, "model": m, "pair_r": np.corrcoef(q.obs, q[m])[0, 1],
                        "pair_MAE": np.mean(np.abs(q.obs - q[m])), "study_r": np.corrcoef(st.obs, st[m])[0, 1],
                        "study_MAE": np.mean(np.abs(st.obs - st[m])),
                        "recovery": float((tm[m] * tm.obs).sum() / (tm.obs ** 2).sum())})
    O = pd.DataFrame(out).groupby("model").mean().drop(columns="seed")
    print("\nheld-out single-factor pairs:\n", O.round(3).to_string())
    per = R.groupby("treatment").apply(lambda q: pd.Series({
        "n": len(q) / 3, "obs": q.obs.mean(), "graph": q.graph.mean(), "anchor": q.anchor.mean(),
        "MAE_graph": np.mean(np.abs(q.obs - q.graph)), "MAE_anchor": np.mean(np.abs(q.obs - q.anchor))}))
    print(per.round(3).to_string())
    per.to_csv(RESULTS / "contrast_graph_oos_per_treatment.csv")
    if multi:
        Mx = pd.concat(multi, ignore_index=True)
        Mx.to_csv(RESULTS / "contrast_graph_oos_multifactor.csv", index=False)
        sm = Mx.groupby("seed").apply(lambda q: pd.Series({
            "n": len(q), "r": np.corrcoef(q.obs, q.pred)[0, 1], "MAE": np.mean(np.abs(q.obs - q.pred)),
            "slope": np.polyfit(q.pred, q.obs, 1)[0],
            "R2": 1 - np.sum((q.obs - q.pred) ** 2) / np.sum((q.obs - q.obs.mean()) ** 2)})).mean()
        print("\nheld-out multi-factor contrasts (additivity test, out-of-study):\n", sm.round(3).to_string())
        sm.to_csv(RESULTS / "contrast_graph_oos_multifactor_summary.csv")


if __name__ == "__main__":
    main()
