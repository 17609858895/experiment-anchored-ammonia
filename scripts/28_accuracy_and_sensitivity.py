"""Accuracy for practice means of withheld studies, between-study gaps, additivity subsets, value of site-to-site
variation and interval widths.

Outputs: results/accuracy_study_level.csv, accuracy_differences.csv, between_study_gap.csv, additivity_subsets.csv,
heterogeneity_gain.csv, interval_width.csv,
robust_recovery_rest.csv, accuracy_crop_specific.csv. Run from scripts/.
"""
from __future__ import annotations

import importlib
import sys
import warnings

import numpy as np
import pandas as pd

from common import DATA, RESULTS, group_kfold, load_data

warnings.filterwarnings("ignore")
cg = importlib.import_module("14_contrast_graph")
DIMS = cg.DIMS
W_EEF = {"CRF": 383, "UI": 186, "NI": 55, "DI": 35}
DIM_OF = {"UI": "UI", "CRF": "CRF", "NI": "NI", "DI": "DI", "Manure": "Manure", "DeepPlace": "DPM", "MixPlace": "Mix"}


def rd(f, **k):
    return pd.read_csv(RESULTS / f"{f}.csv", **k)


def heldout():
    X = rd("xu_rf_replication_pair_effects").query("regime=='grouped'").rename(columns={"lnRR": "obs", "pred_swap": "pred"})
    B, G = rd("contrast_bench_pairs"), rd("contrast_graph_oos_pairs")
    H = {"Replicated RF": X, "RF": B[B.model == "RF"], "XGBoost": B[B.model == "XGBoost"], "LightGBM": B[B.model == "LightGBM"],
         "Paired-contrast forest": B[B.model == "PairForest"], "EXACT (paired)": G.rename(columns={"anchor": "pred"}),
         "EXACT (network)": G.rename(columns={"graph": "pred"})}
    return {k: v[["seed", "study", "treatment", "obs", "pred"]].dropna() for k, v in H.items()}


def accuracy(n_boot=1000):
    """Study-level errors. Within-practice r removes the mean of each practice from both sides."""
    H = heldout()
    rng = np.random.default_rng(28)
    st = np.array(sorted(set().union(*[set(v.study) for v in H.values()])))
    draws = np.array([np.bincount(rng.integers(0, len(st), len(st)), minlength=len(st)) for _ in range(n_boot)])
    pos = pd.Series(np.arange(len(st)), index=st)
    rows, store = [], {}
    for k, q in H.items():
        s = q.groupby(["seed", "treatment", "study"])[["obs", "pred"]].mean().reset_index()
        pt = []
        for _, z in s.groupby("seed"):
            d = z[["obs", "pred"]] - z.groupby("treatment")[["obs", "pred"]].transform("mean")
            e = z.obs - z.pred
            pt.append([e.abs().mean(), np.corrcoef(z.obs, z.pred)[0, 1], np.corrcoef(d.obs, d.pred)[0, 1],
                       1 - (e ** 2).sum() / (z.obs ** 2).sum()])
        c = draws[:, pos[s.study].values]
        o, p, tr = s.obs.values, s.pred.values, pd.get_dummies(s.treatment).values.astype(float)
        nt = c @ tr + 1e-12
        om, pm = (c * o) @ tr / nt, (c * p) @ tr / nt
        do, dp = o - om @ tr.T, p - pm @ tr.T
        mae = (c * np.abs(o - p)).sum(1) / c.sum(1)
        skill = 1 - (c * (o - p) ** 2).sum(1) / (c * o ** 2).sum(1)
        mo, mp = (c * o).sum(1) / c.sum(1), (c * p).sum(1) / c.sum(1)
        cor = lambda a, b: (c * a * b).sum(1) / np.sqrt((c * a ** 2).sum(1) * (c * b ** 2).sum(1))
        r = cor(o - mo[:, None], p - mp[:, None])
        rw = cor(do, dp)
        m = np.mean(pt, 0)
        row = {"estimator": k}
        for nm, v, b in zip(["MAE", "study_r", "within_practice_r", "skill"], m, [mae, r, rw, skill]):
            row.update({nm: v, nm + "_lo": np.percentile(b, 2.5), nm + "_hi": np.percentile(b, 97.5)})
        store[k] = dict(MAE=mae, study_r=r, within_practice_r=rw, skill=skill)
        rows.append(row)
    A = pd.DataFrame(rows)
    A.loc[A.estimator.str.startswith("EXACT"), [c for c in A if c.startswith("within")]] = np.nan  # constant effect per practice
    A.to_csv(RESULTS / "accuracy_study_level.csv", index=False)
    D = []
    for a, b in [("EXACT (paired)", "Replicated RF"), ("EXACT (paired)", "LightGBM"), ("LightGBM", "Replicated RF")]:
        for nm in ["MAE", "study_r", "skill"]:
            d = store[a][nm] - store[b][nm]
            D.append({"a": a, "b": b, "metric": nm, "diff": np.median(d), "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)})
    pd.DataFrame(D).to_csv(RESULTS / "accuracy_differences.csv", index=False)
    print(A.round(3).T.to_string()); print(pd.DataFrame(D).round(3).to_string())


def gap(df, E):
    """Difference between all observations with and without a practice, the within-site effect and the input swap of the forest."""
    X = rd("xu_rf_replication_pair_effects").query("regime=='grouped'")
    X["crop"] = df.Crop.values[X.idx_c]
    key = X.assign(k=X.lnRR.round(8)).drop_duplicates(["study", "treatment", "k"])[["study", "treatment", "k", "crop"]]
    L = {n: h.assign(k=h.obs.round(8)).merge(key, on=["study", "treatment", "k"]) for n, h in heldout().items() if n in ("RF", "LightGBM")}
    sm2 = lambda n, c, t: L[n][(L[n].crop == c) & (L[n].treatment == t)].groupby("study").pred.mean().mean()
    rows = []
    for c in ["Rice", "Wheat", "Maize"]:
        b = cg.fit_potentials(E[E.crop == c])[0]
        d = df[df.Crop == c]
        for t, k in DIM_OF.items():
            col, ref = ("Place", "SBC") if t in ("DeepPlace", "MixPlace") else ("Fert", "Urea")
            a, z = d[d[col] == k], d[d[col] == ref]
            q = X[(X.crop == c) & (X.treatment == t)]
            sm = q.groupby("study")[["lnRR", "pred_swap"]].mean().mean()
            rows.append({"crop": c, "treatment": t, "n_obs": len(a), "n_studies": a.study.nunique(), "gap_rows": a.logE.mean() - z.logE.mean(),
                         "gap_studies": a.groupby("study").logE.mean().mean() - z.groupby("study").logE.mean().mean(),
                         "within_site": b[k], "pair_studies": q.study.nunique(), "measured_pairs": sm.lnRR, "forest_withheld": sm.pred_swap,
                         "standard_rf_withheld": sm2("RF", c, t), "lightgbm_withheld": sm2("LightGBM", c, t)})
    G = pd.DataFrame(rows)
    G.to_csv(RESULTS / "between_study_gap.csv", index=False)
    print(G.round(2).to_string())
    g = G[G.pair_studies >= 3]
    for a in ["gap_rows", "gap_studies", "within_site"]:
        print(a, "r with forest", np.corrcoef(g[a], g.forest_withheld)[0, 1].round(2), "| r of (gap-within) with (forest-measured)",
              np.corrcoef(g[a] - g.within_site + 1e-9 * np.arange(len(g)), g.forest_withheld - g.measured_pairs)[0, 1].round(2), len(g))


def additivity(df, E, n_boot=1000):
    rows = []
    for s in range(3):
        for tr, te in group_kfold(df.study.values, 10, seed=s):
            S = set(df.study.values[te])
            b, _ = cg.fit_potentials(E[~E.study.isin(S)])
            q = E[E.study.isin(S) & (E.n_factors >= 2)].copy()
            q["pred"], q["seed"] = q[DIMS].values @ b.values, s
            rows.append(q)
    M = pd.concat(rows)
    h = M[DIMS].abs() > 1e-12
    fert, place = h[["UI", "CRF", "NI", "DI", "Manure", "AN", "Others"]].any(axis=1), h[["DPM", "Mix"]].any(axis=1)
    sub = {"All multi-factor contrasts": M.n_factors >= 2, "Same nitrogen rate": ~h.logN,
           "Fertilizer and placement only": ~h.logN & fert & place & ~h.NT & ~h.logSplit}
    rng = np.random.default_rng(29)
    out = []
    for n, k in sub.items():
        q = M[k]
        v = np.mean([[np.corrcoef(z.dy, z.pred)[0, 1], np.polyfit(z.pred, z.dy, 1)[0]] for _, z in q.groupby("seed")], 0)
        z = q[q.seed == 0]
        a = z.assign(n=1.0, xx=z.pred ** 2, xy=z.pred * z.dy).groupby("study")[["n", "pred", "dy", "xx", "xy"]].sum().values
        c = np.array([np.bincount(rng.integers(0, len(a), len(a)), minlength=len(a)) for _ in range(n_boot)]) @ a
        bs = (c[:, 4] - c[:, 1] * c[:, 2] / c[:, 0]) / (c[:, 3] - c[:, 1] ** 2 / c[:, 0])
        out.append({"subset": n, "contrasts": len(z), "studies": z.study.nunique(), "r": v[0], "slope": v[1],
                    "slope_lo": np.percentile(bs, 2.5), "slope_hi": np.percentile(bs, 97.5)})
    C = rd("robust_combined_scenario")
    b = [rng.choice(C.obs, len(C)).mean() for _ in range(5000)]
    out.append({"subset": "Deep-placed EEF against broadcast urea", "contrasts": 34, "studies": len(C), "measured": C.obs.mean(),
                "measured_lo": np.percentile(b, 2.5), "measured_hi": np.percentile(b, 97.5), "additive_without_these_studies": C.loo.mean()})
    A = pd.DataFrame(out)
    A.to_csv(RESULTS / "additivity_subsets.csv", index=False)
    print(A.round(2).to_string())


def heterogeneity(n_boot=2000):
    C = rd("effect_layer_conformal_studies")
    C["mean_only"], C["with_variation"] = (C.obs - C.pred_const).abs(), (C.obs - C.pred).abs()
    rng = np.random.default_rng(30)
    out = []
    for t, g in [("All practices", C)] + list(C.groupby("treatment")):
        s = g.groupby(["treatment", "study"])[["mean_only", "with_variation"]].mean()
        d = (s.with_variation - s.mean_only).values
        b = [rng.choice(d, len(d)).mean() for _ in range(n_boot)]
        out.append({"treatment": t, "n_studies": len(s), "mean_only": s.mean_only.mean(), "with_variation": s.with_variation.mean(),
                    "diff": d.mean(), "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})
    H = pd.DataFrame(out)
    H.to_csv(RESULTS / "heterogeneity_gain.csv", index=False)
    print(H.round(3).to_string())
    P = C.groupby("treatment")[["pred", "lo80", "hi80", "lo90", "hi90", "obs"]].mean()
    P["n_studies"] = C.groupby("treatment").study.nunique()
    P.to_csv(RESULTS / "interval_width.csv")
    print(((np.exp(P[["pred", "lo80", "hi80"]]) - 1) * 100).round(0).to_string())


def crop_specific(n_boot=1000):
    """Withheld-study test of the crop-specific network effects that enter the global scenario."""
    df = load_data()
    E = rd("contrast_graph_edges")
    E["crop"] = E.site.str.split("|").str[1]
    G = rd("contrast_graph_oos_pairs")
    P = pd.concat([importlib.import_module("pairs").build_pairs(df), importlib.import_module("pairs").build_split_pairs(df)], ignore_index=True)
    P["dls"] = np.log(df.Split.values[P.idx_t]) - np.log(df.Split.values[P.idx_c])
    P["crop"] = df.Crop.values[P.idx_c].astype(str)
    rows = []
    for s in range(3):
        for tr, te in group_kfold(df.study.values, 10, seed=s):
            out = set(df.study.values[te])
            tr_e, q = E[~E.study.isin(out)], P[P.study.isin(out)]
            allb = cg.fit_potentials(tr_e)[0]
            for c, qc in q.groupby("crop"):
                b = cg.fit_potentials(tr_e[tr_e.crop == c])[0]
                for r in qc.itertuples():
                    d = {**DIM_OF, "NoTill": "NT", "Split": "logSplit"}[r.treatment]
                    k = r.dls if r.treatment == "Split" else 1.0
                    seen = tr_e[(tr_e.crop == c) & (tr_e[d].abs() > 1e-9)].study.nunique()
                    rows.append({"seed": s, "study": r.study, "crop": c, "treatment": r.treatment, "obs": r.lnRR,
                                 "crop_specific": (b[d] if seen else allb[d]) * k, "all_crops": allb[d] * k})
    R = pd.DataFrame(rows)
    key = P.assign(k=P.lnRR.round(8)).drop_duplicates(["study", "treatment", "k"])[["study", "treatment", "k", "crop"]]
    H = heldout()
    M = {n: H[h].assign(k=H[h].obs.round(8)).merge(key, on=["study", "treatment", "k"]) for n, h in
         [("Replicated RF", "Replicated RF"), ("Standard RF", "RF"), ("LightGBM", "LightGBM")]}
    M["EXACT, crop-specific"] = R.rename(columns={"crop_specific": "pred"})
    M["EXACT, all crops"] = R.rename(columns={"all_crops": "pred"})
    st = np.array(sorted(R.study.unique()))
    rng = np.random.default_rng(29)
    W = np.vstack([np.ones(len(st))] + [np.bincount(rng.integers(0, len(st), len(st)), minlength=len(st)) for _ in range(n_boot)])
    pos = pd.Series(np.arange(len(st)), index=st)
    res = []
    sc = ["UI", "CRF", "NI", "DI", "DeepPlace"]
    scopes = [("All practices", lambda q: q), ("Scenario practices, all crops", lambda q: q[q.treatment.isin(sc)])] + [
        (f"Scenario practices, {c.lower()}", lambda q, c=c: q[(q.crop == c) & q.treatment.isin(sc)]) for c in ("Rice", "Wheat", "Maize")]
    col = "pred"
    for scope, take in scopes:
        for name, src in M.items():
            z = take(src)
            rec, mae = [], []
            for _, g in z.groupby("seed"):
                T = pd.get_dummies(g.treatment).values.astype(float)
                w = W[:, pos[g.study].values]
                den = w @ T
                mo = np.divide((w * g.obs.values) @ T, den, out=np.zeros_like(den), where=den > 0)
                mp = np.divide((w * g[col].values) @ T, den, out=np.zeros_like(den), where=den > 0)
                rec.append((mo * mp).sum(1) / (mo ** 2).sum(1))
                u = g.groupby(["study", "treatment"])[["obs", col]].mean().reset_index()
                wu = W[:, pos[u.study].values]
                mae.append((wu * np.abs(u.obs - u[col]).values).sum(1) / wu.sum(1))
            r, a = np.mean(rec, 0), np.mean(mae, 0)
            u = z.groupby(["seed", "study", "treatment"])[["obs", col]].mean()
            res.append({"scope": scope, "estimator": name, "studies": z.study.nunique(), "recovery": r[0], "lo": np.percentile(r[1:], 2.5), "hi": np.percentile(r[1:], 97.5),
                        "MAE": a[0], "study_r": np.corrcoef(u.obs, u[col])[0, 1]})
    T = pd.DataFrame(res)
    T.to_csv(RESULTS / "accuracy_crop_specific.csv", index=False)
    print(T.round(3).to_string())


def recovery_rest(n_boot=500):
    """Effect recovery under the four weightings for the estimators that 22_robustness.py does not cover."""
    B, D, V = rd("contrast_bench_pairs"), rd("fair_dml_oos_pairs").rename(columns={"lnRR": "obs"}), rd("effect_learner_variants_pairs")
    Q = rd("confounding_pairs")
    H = {"Dose-structured XGBoost": B[B.model == "DR-XGB"], "Paired-contrast forest": B[B.model == "PairForest"],
         "Varying-coefficient boosting": V[V.variant == "pairprior|0.4"], "AIPW": D[D.model == "AIPW-DR"], "Mundlak DML": D[D.model == "Mundlak-PLR-DML"],
         "Mundlak causal forest": D[D.model == "Mundlak-R-forest"], "Mundlak AIPW": D[D.model == "Mundlak-AIPW-DR"]}
    for n, lab in [("Linear", "Linear regression"), ("RF", "Standard RF"), ("LightGBM", "LightGBM")]:
        for f in (False, True):
            if n == "Linear" or f:
                H[lab + (" with study means" if f else "")] = Q[(Q.learner == n) & (Q.study_means == f)]
    rng = np.random.default_rng(31)
    rows = []
    for k, q in H.items():
        a = q.groupby(["seed", "study", "treatment"])[["obs", "pred"]].agg(["sum", "size"])
        a = pd.DataFrame({"o": a[("obs", "sum")], "p": a[("pred", "sum")], "n": a[("obs", "size")]}).reset_index()
        st = np.array(sorted(a.study.unique()))
        pos = pd.Series(np.arange(len(st)), index=st)
        c = np.vstack([np.ones(len(st))] + [np.bincount(rng.integers(0, len(st), len(st)), minlength=len(st)) for _ in range(n_boot)])
        for v in ("pair", "study", "pair_noNT", "study_noNT"):
            z = a[a.treatment != "NoTill"] if v.endswith("noNT") else a
            est = []
            for _, g in z.groupby("seed"):
                w = c[:, pos[g.study].values]
                o, p, n = (g.o / g.n, g.p / g.n, np.ones(len(g))) if v.startswith("study") else (g.o, g.p, g.n)
                tr = pd.get_dummies(g.treatment).values.astype(float)
                den = (w * np.asarray(n)) @ tr
                mo = np.divide((w * np.asarray(o)) @ tr, den, out=np.zeros_like(den), where=den > 0)
                mp = np.divide((w * np.asarray(p)) @ tr, den, out=np.zeros_like(den), where=den > 0)
                est.append((mo * mp).sum(1) / (mo ** 2).sum(1))
            e = np.mean(est, 0)
            rows.append({"estimator": k, "variant": v, "recovery": e[0], "lo": np.percentile(e[1:], 2.5), "hi": np.percentile(e[1:], 97.5)})
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "robust_recovery_rest.csv", index=False)
    print(R[R.variant == "pair"].round(2).to_string())


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    d = load_data()
    e = rd("contrast_graph_edges")
    e["crop"] = e.site.str.split("|").str[1]
    if part in ("all", "accuracy"):
        accuracy()
    if part in ("all", "gap"):
        gap(d, e)
    if part in ("all", "additivity"):
        additivity(d, e)
    if part in ("all", "heterogeneity"):
        heterogeneity()
    if part in ("all", "crop"):
        crop_specific()
    if part in ("all", "recovery"):
        recovery_rest()
