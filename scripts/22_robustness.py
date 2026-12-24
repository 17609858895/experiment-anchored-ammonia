"""Robustness of the held-out effect recovery and of the abatement scenario.

A  recovery with study-bootstrap 95 % CI, under pair- and study-weighted means and without no-till
B  recovery by crop and leave-one-practice-out range
C  direct contrasts of the combined scenario (urea + surface vs EEF + deep) against the additive prediction
D  small-study check: practice means weighted by replicates, and effect against 1/sqrt(replicate-pairs)
Outputs: results/robust_*.csv. Run from scripts/.
"""
from __future__ import annotations

import importlib
import warnings

import numpy as np
import pandas as pd

from common import DATA, RESULTS, load_data
from pairs import build_pairs, build_split_pairs

warnings.filterwarnings("ignore")
cg = importlib.import_module("14_contrast_graph")
RNG = np.random.default_rng(22)


def recovery(q, w="pair", keep=None):
    if keep is not None:
        q = q[q.treatment.isin(keep)]
    if w == "study":
        q = q.groupby(["treatment", "study"])[["obs", "pred"]].mean().reset_index()
    m = q.groupby("treatment")[["obs", "pred"]].mean()
    return float((m.obs * m.pred).sum() / (m.obs ** 2).sum())


def heldout():
    X = pd.read_csv(RESULTS / "xu_rf_replication_pair_effects.csv")
    out = {f"Replicated RF ({r})": g.rename(columns={"lnRR": "obs", "pred_swap": "pred"}) for r, g in X.groupby("regime")}
    B = pd.read_csv(RESULTS / "contrast_bench_pairs.csv")
    for m in ["RF", "XGBoost", "LightGBM"]:
        out[m] = B[B.model == m]
    D = pd.read_csv(RESULTS / "fair_dml_oos_pairs.csv").rename(columns={"lnRR": "obs"})
    out["Linear DML"] = D[D.model == "PLR-DML"]
    out["Causal forest"] = D[D.model == "R-forest"]
    G = pd.read_csv(RESULTS / "contrast_graph_oos_pairs.csv")
    out["EXACT (paired)"] = G.rename(columns={"anchor": "pred"})
    out["EXACT (network)"] = G.rename(columns={"graph": "pred"})
    return {k: v[["seed", "study", "treatment", "obs", "pred"]].dropna() for k, v in out.items()}


def boot(H, n=500):
    """Study bootstrap; every estimator sees the same resampled studies."""
    st = np.array(sorted(set().union(*[set(v.study) for v in H.values()])))
    draws = [pd.Series(RNG.choice(st, len(st))).value_counts() for _ in range(n)]
    nt = [t for t in H["RF"].treatment.unique() if t != "NoTill"]
    rows, store = [], {}
    for k, q in H.items():
        # average repeats first: one prediction per pair and estimator
        agg = q.groupby(["study", "treatment"]).agg(so=("obs", "sum"), sp=("pred", "sum"), n=("obs", "size")).reset_index()
        for nm, kw in {"pair": dict(w="pair"), "study": dict(w="study"), "pair_noNT": dict(w="pair", keep=nt),
                       "study_noNT": dict(w="study", keep=nt)}.items():
            pt = np.mean([recovery(g, **kw) for _, g in q.groupby("seed")])
            a = agg if kw.get("keep") is None else agg[agg.treatment.isin(nt)]
            bs = []
            for d in draws:
                c = a.study.map(d).fillna(0).values
                if kw["w"] == "study":
                    o, p, w = a.so / a.n * c, a.sp / a.n * c, c
                else:
                    o, p, w = a.so * c, a.sp * c, a.n * c
                T = pd.DataFrame({"t": a.treatment.values, "o": np.asarray(o), "p": np.asarray(p), "w": np.asarray(w)}).groupby("t").sum()
                T = T[T.w > 0]
                mo, mp = T.o / T.w, T.p / T.w
                bs.append((mo * mp).sum() / (mo ** 2).sum())
            store[(k, nm)] = np.array(bs)
            rows.append({"estimator": k, "variant": nm, "recovery": pt, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    R = pd.DataFrame(rows)
    dif = []
    for nm in ["pair", "study", "pair_noNT", "study_noNT"]:
        for ref in ["EXACT (paired)", "EXACT (network)"]:
            for k in ["Replicated RF (grouped)", "LightGBM"]:
                d = store[(ref, nm)] - store[(k, nm)]
                dif.append({"variant": nm, "a": ref, "b": k, "diff": np.median(d), "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)})
    return R, pd.DataFrame(dif)


def main():
    df = load_data()
    raw = pd.read_excel(DATA, sheet_name="Supplementary Table 3")
    H = heldout()
    R, D = boot(H)
    R.to_csv(RESULTS / "robust_recovery.csv", index=False); D.to_csv(RESULTS / "robust_recovery_diff.csv", index=False)
    print(R.pivot(index="estimator", columns="variant", values="recovery").round(2).to_string())
    print(R.round(2).to_string()); print(D.round(2).to_string())
    # leave one practice out
    lo = []
    for k, q in H.items():
        v = {t: np.mean([recovery(g[g.treatment != t]) for _, g in q.groupby("seed")]) for t in q.treatment.unique()}
        lo.append({"estimator": k, "min": min(v.values()), "min_without": min(v, key=v.get), "max": max(v.values()), "max_without": max(v, key=v.get)})
    pd.DataFrame(lo).to_csv(RESULTS / "robust_leave_one_practice.csv", index=False); print(pd.DataFrame(lo).round(2).to_string())
    # B by crop
    crop = df.groupby("study").Crop.agg(lambda s: s.mode()[0])
    P = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    P["crop"] = df.Crop.values[P.idx_c]
    X = pd.read_csv(RESULTS / "xu_rf_replication_pair_effects.csv")
    X["crop"] = df.Crop.values[X.idx_c.astype(int)]
    G = pd.read_csv(RESULTS / "contrast_graph_oos_pairs.csv")
    rows = []
    key = ["study", "treatment"]
    for reg in ["grouped", "random"]:
        for (c, t), g in X[X.regime == reg].groupby(["crop", "treatment"]):
            s = g.groupby("study")[["lnRR", "pred_swap"]].mean()
            rows.append({"regime": reg, "crop": c, "treatment": t, "studies": len(s), "pairs": len(g) // g.seed.nunique(), "obs": s.lnRR.mean(), "rf": s.pred_swap.mean()})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "robust_by_crop.csv", index=False); print(C.round(2).to_string())
    # C direct combined contrasts
    EEF = ["CRF", "UI", "NI", "DI"]
    from common import NUM_SITE
    k = ["study", "Crop", "year"] + NUM_SITE + ["Till", "Split", "Nrate"]
    a = df[(df.Fert == "Urea") & (df.Place == "SBC")].reset_index()
    b = df[df.Fert.isin(EEF) & (df.Place == "DPM")].reset_index()
    m = a[k + ["index", "logE"]].merge(b[k + ["index", "logE", "Fert"]], on=k, suffixes=("_c", "_t"))
    m["obs"] = m.logE_t - m.logE_c
    beta = pd.read_csv(RESULTS / "contrast_graph_potentials.csv", index_col=0).beta
    m["add"] = m.Fert.map(beta) + beta["DPM"]
    print("direct EEF+deep vs urea+surface:", len(m), "pairs", m.study.nunique(), "studies")
    print(m.groupby(["study", "Crop", "Fert"])[["obs", "add"]].mean().round(2).to_string())
    # looser: any fertilizer/split, all else equal except N within site
    E = pd.read_csv(RESULTS / "contrast_graph_edges.csv")
    fi, pi = df.Fert.values, df.Place.values
    i, j = E.i.astype(int).values, E.j.astype(int).values
    t1 = np.isin(fi[i], EEF) & (pi[i] == "DPM") & (fi[j] == "Urea") & (pi[j] == "SBC")
    t2 = np.isin(fi[j], EEF) & (pi[j] == "DPM") & (fi[i] == "Urea") & (pi[i] == "SBC")
    sgn = np.where(t1, 1, np.where(t2, -1, 0))
    L = E[sgn != 0].copy(); s = sgn[sgn != 0]
    L["obs"] = L.dy * s; L["add"] = (L[cg.DIMS].values @ beta[cg.DIMS].values) * s
    # leave-study-out additive prediction
    L["loo"] = np.nan
    for st in L.study.unique():
        bb = cg.fit_potentials(E[E.study != st])[0]
        q = L.study == st
        L.loc[q, "loo"] = (L.loc[q, cg.DIMS].values @ bb.values) * np.where(t1, 1, np.where(t2, -1, 0))[sgn != 0][q.values]
    L["crop"] = L.site.str.split("|").str[1]
    S = L.groupby(["crop", "study"])[["obs", "add", "loo"]].mean().reset_index()
    n = L.groupby(["crop", "study"]).size().values; S["n"] = n
    S.to_csv(RESULTS / "robust_combined_scenario.csv", index=False)
    print("any EEF+deep vs urea+surface edges:", len(L), L.study.nunique()); print(S.round(2).to_string()); print(S[["obs", "add", "loo"]].mean())
    # D small-study
    P["rep"] = pd.to_numeric(raw["Replicates"], errors="coerce").values[P.idx_c]
    rows = []
    for t, g in P.groupby("treatment"):
        s = g.groupby("study").agg(m=("lnRR", "mean"), n=("lnRR", "size"), rep=("rep", "mean"))
        s["w"] = s.n * s.rep.fillna(3)
        x = 1 / np.sqrt(s.w); Xd = np.c_[np.ones(len(s)), x]
        co, *_ = np.linalg.lstsq(Xd * np.sqrt(s.w.values)[:, None], s.m.values * np.sqrt(s.w.values), rcond=None)
        bs = []
        for _ in range(500):
            q = s.sample(len(s), replace=True, random_state=int(RNG.integers(1e9)))
            Xq = np.c_[np.ones(len(q)), 1 / np.sqrt(q.w)]
            bs.append(np.linalg.lstsq(Xq * np.sqrt(q.w.values)[:, None], q.m.values * np.sqrt(q.w.values), rcond=None)[0])
        bs = np.array(bs)
        rows.append({"treatment": t, "studies": len(s), "equal_weight": s.m.mean(), "replicate_weight": np.average(s.m, weights=s.w),
                     "median": s.m.median(), "slope": co[1], "slope_lo": np.percentile(bs[:, 1], 2.5), "slope_hi": np.percentile(bs[:, 1], 97.5)})
    Q = pd.DataFrame(rows); Q.to_csv(RESULTS / "robust_small_study.csv", index=False); print(Q.round(2).to_string())


if __name__ == "__main__":
    main()
