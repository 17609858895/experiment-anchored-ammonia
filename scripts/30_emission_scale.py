"""Practice effects on the emission scale and their use in the global scenario.

A mean log response ratio is a geometric mean: it describes a typical field. An amount of avoided emission depends on the
ratio of summed emissions, which differs when effects vary among studies. Here the network effects of EXACT are estimated
from all within-site contrasts by Poisson pseudo-maximum likelihood with one level per site (ppml.py), tested on withheld
studies through the reduction in summed emission, and used for the global scenario.

Run after 14, 17, 19, 21 and 27, before 18, 20, 23 and 29:
  python 30_emission_scale.py effects | abatement | optimal | means | withheld | combination | variants | all
Columns named exactlog_* keep the estimates based on mean log response ratios.
"""
from __future__ import annotations

import importlib
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import ppml
from common import DATA, RESULTS, group_kfold, load_data
from pairs import build_pairs, build_split_pairs
from vcboost import management_matrix

warnings.filterwarnings("ignore")
cg = importlib.import_module("14_contrast_graph")
DIMS = cg.DIMS
EEF = {"CRF": 383, "UI": 186, "NI": 55, "DI": 35}
DIM_OF = {"UI": "UI", "CRF": "CRF", "NI": "NI", "DI": "DI", "Manure": "Manure", "DeepPlace": "DPM", "MixPlace": "Mix"}
SC = [*EEF, "DeepPlace"]
CROPS = ["Rice", "Wheat", "Maize"]
LEVERS = ["EEF", "DPM", "EEF+DPM"]


class Data:
    def __init__(self):
        self.df = df = load_data()
        u, M = management_matrix(df)
        self.X, self.y = np.c_[u, M], np.exp(df.logE.values)
        self.site, self.study = cg.site_key(df).values, df.study.values
        self.crop = df.Crop.values.astype(str)
        E = pd.read_csv(RESULTS / "contrast_graph_edges.csv")
        E["crop"] = E.site.str.split("|").str[1]
        self.E, self.use = E, np.zeros(len(df), bool)
        self.use[np.unique(E[["i", "j"]].values.astype(int))] = True
        self.rows = {s: np.where(self.use & (self.study == s))[0] for s in np.unique(self.study)}

    def fit(self, k, site=None, y=None):
        return pd.Series(ppml.fit(self.X[k], self.y[k] if y is None else y, self.site[k] if site is None else site), index=DIMS)

    def fit_plots(self, k, rep, site=None):
        """Equal weight per field plot instead of equal weight per site; scaling a site's emissions scales its weight."""
        site = self.site[k] if site is None else site
        n = pd.Series(rep[k]).groupby(site).transform("sum").values
        return pd.Series(ppml.fit(self.X[k], self.y[k] * n, site, weight=rep[k]), index=DIMS)

    def sample(self, pick):
        """Row indices and site labels of a bootstrap sample of studies."""
        idx = [self.rows[s] for s in pick]
        lab = np.concatenate([[f"{v}#{j}" for v in self.site[i]] for j, i in enumerate(idx) if len(i)])
        return np.concatenate(idx), lab


def fractions(b, w=EEF):
    """Reduction in summed emission; emissions of the four product types add up, so their ratios are averaged."""
    e = sum(np.exp(b[k]) * n for k, n in w.items()) / sum(w.values())
    d = np.exp(b["DPM"])
    return {"EEF": 1 - e, "DPM": 1 - d, "EEF+DPM": 1 - e * d}


def boot_job(D, pick):
    k, lab = D.sample(pick)
    out = {"All": D.fit(k, lab)}
    for c in CROPS:
        m = D.crop[k] == c
        out[c] = D.fit(k[m], lab[m])
    return out


def picks_19():
    """The study samples drawn in 19_abatement_bootstrap.py, reproduced from its seeds."""
    b19 = importlib.import_module("19_abatement_bootstrap")
    studies = np.array(sorted(load_data().study.unique()))
    P = []
    for n, seed in b19.PARTS:
        rng = np.random.default_rng(seed)
        P += [rng.choice(studies, len(studies)) for _ in range(n)]
    return P


def effects(D):
    k = np.where(D.use)[0]
    pt = boot_job(D, np.unique(D.study))
    B = Parallel(n_jobs=6)(delayed(boot_job)(D, p) for p in picks_19())
    rows, frac = [], []
    for c in ["All", *CROPS]:
        Bc = pd.DataFrame([b[c] for b in B])
        sup = D.E if c == "All" else D.E[D.E.crop == c]
        for d in DIMS:
            n = sup[sup[d].abs() > 1e-9].study.nunique()
            rows.append({"crop": c, "dim": d, "beta": pt[c][d], "lo": Bc[d].quantile(.025), "hi": Bc[d].quantile(.975), "n_studies": n})
        frac += [{"draw": -1, "crop": c, **fractions(pt[c])}] + [{"draw": i, "crop": c, **fractions(b[c])} for i, b in enumerate(B)]
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "emission_scale_effects.csv", index=False)
    pd.DataFrame(frac).to_csv(RESULTS / "emission_scale_fractions.csv", index=False)
    print(T.assign(pct=(np.exp(T.beta) - 1) * 100).pivot(index="dim", columns="crop", values="pct").round(1).to_string())


def abatement(D):
    F = pd.read_csv(RESULTS / "emission_scale_fractions.csv")
    for f, on in [("fig_crop_abatement.csv", ["crop"]), ("fig_crop_abatement_boot.csv", ["draw", "crop"])]:
        A = pd.read_csv(RESULTS / f)
        for lv in LEVERS:
            if f"exactlog_{lv}" not in A:
                A[f"exactlog_{lv}"] = A[f"exact_{lv}"]
        z = F[F.draw == -1].drop(columns="draw") if on == ["crop"] else F[F.draw >= 0]
        A = A.drop(columns=[f"exact_{lv}" for lv in LEVERS]).merge(z.rename(columns={lv: f"exact_{lv}" for lv in LEVERS}), on=on, how="left")
        assert A[[f"exact_{lv}" for lv in LEVERS]].notna().all().all()
        A.to_csv(RESULTS / f, index=False)
    P = pd.read_csv(RESULTS / "fig_portfolio.csv")
    if "exactlog" not in P:
        P = P.rename(columns={"exact": "exactlog", "lo": "lolog", "hi": "hilog"})
    a = F[F.crop == "All"]
    E = pd.read_csv(RESULTS / "emission_scale_effects.csv").query("crop=='All'").set_index("dim").beta
    m = {"EEF": "EEF", "Deep placement": "DPM", "EEF + deep": "EEF+DPM"}
    for lab, lv in m.items():
        b = a[a.draw >= 0][lv]
        P.loc[P.lever == lab, ["exact", "lo", "hi"]] = 100 * a[a.draw < 0][lv].iloc[0], 100 * b.quantile(.025), 100 * b.quantile(.975)
    P.to_csv(RESULTS / "fig_portfolio.csv", index=False)
    print(P.round(1).to_string())
    print(pd.read_csv(RESULTS / "fig_crop_abatement.csv").round(3).T.to_string(), round(100 * (1 - np.exp(E.UI + E.DPM)), 1))


def optimal(D):
    """EXACT potentials of 21_optimal_potential.py on the emission scale, for the same bootstrap samples."""
    op = importlib.import_module("21_optimal_potential")
    rows = op.baseline_rows(D.df)
    sup = op.support_table(D.E)

    def deltas(b):
        z = {}
        for c in CROPS:
            x = b[c].copy()
            for d in DIMS:
                if sup.get((c, d), 0) < op.MIN_STUDIES:
                    x[d] = b["All"][d]
            z[c] = x
        return {"EXACT": op.exact_deltas_by_crop(z, rows), "EXACT (pooled)": op.exact_deltas_by_crop({c: b["All"] for c in CROPS}, rows)}

    def table(b, draw=None):
        out = []
        for est, d in deltas(b).items():
            for ch in op.CHOICE:
                r = op.potentials(d, rows, ch)
                out += [{"draw": draw, "choice_set": ch, "estimator": est, "crop": c, **r[c]} for c in CROPS]
        return pd.DataFrame(out)

    Q = pd.read_csv(RESULTS / "optimal_potential.csv")
    keep = Q[~Q.estimator.isin(["EXACT", "EXACT (pooled)"])]
    pd.concat([keep, table(boot_job(D, np.unique(D.study))).drop(columns="draw")]).to_csv(RESULTS / "optimal_potential.csv", index=False)
    B = pd.read_csv(RESULTS / "optimal_potential_boot.csv")
    rng, studies = np.random.default_rng(2028), np.array(sorted(D.df.study.unique()))
    P = [rng.choice(studies, len(studies)) for _ in range(B.draw.nunique())]
    N = pd.concat(Parallel(n_jobs=6)(delayed(lambda i, p: table(boot_job(D, p), i))(i, p) for i, p in enumerate(P)))
    B = pd.concat([B[~B.estimator.isin(["EXACT", "EXACT (pooled)"])], N[B.columns]])
    B.to_csv(RESULTS / "optimal_potential_boot.csv", index=False)
    print(pd.read_csv(RESULTS / "optimal_potential.csv").round(3).to_string())
    W = B.pivot_table(index=["draw", "choice_set", "estimator"], columns="crop", values="potential").reset_index()
    W["lead"] = W.Rice - (W.Wheat + W.Maize) / 2
    print(W.groupby(["choice_set", "estimator"]).lead.describe(percentiles=[.025, .5, .975]).round(3).to_string())


def pair_table(D):
    P = pd.concat([build_pairs(D.df), build_split_pairs(D.df)], ignore_index=True)
    P["Ec"], P["Et"], P["crop"], P["key"] = D.y[P.idx_c], D.y[P.idx_t], D.crop[P.idx_c], P.lnRR.round(8)
    return P


def means(D):
    """Three averages of the measured emission ratio of paired treatments, with every study weighted equally or by its emission."""
    P = pair_table(D)
    P["ratio"] = P.Et / P.Ec
    s = P.groupby(["treatment", "study"]).agg(Ec=("Ec", "mean"), Et=("Et", "mean"), l=("lnRR", "mean"), r=("ratio", "mean")).reset_index()
    T = pd.DataFrame([{"treatment": t, "studies": len(g), "geometric_mean_ratio": 1 - np.exp(g.l.mean()), "arithmetic_mean_ratio": 1 - g.r.mean(),
                       "summed_emission": 1 - g.Et.sum() / g.Ec.sum()} for t, g in s.groupby("treatment")])
    T.to_csv(RESULTS / "emission_scale_means.csv", index=False)
    print(T.round(3).to_string())


def withheld(D, n_boot=2000):
    """Reduction in the summed emission of withheld pairs, predicted and measured."""
    m28 = importlib.import_module("28_accuracy_and_sensitivity")
    P, H, rows = pair_table(D), m28.heldout(), []
    key = P.groupby(["study", "treatment", "key"]).agg(Ec=("Ec", "mean"), crop=("crop", "first")).reset_index()
    for s in range(3):
        for _, te in group_kfold(D.study, 10, seed=s):
            out = set(D.study[te])
            k = np.where(D.use & ~np.isin(D.study, list(out)))[0]
            e = D.E[~D.E.study.isin(out)]
            q = P[P.study.isin(out) & P.treatment.isin(SC)]
            allb, alll = D.fit(k), cg.fit_potentials(e)[0]
            for c, qc in q.groupby("crop"):
                kc, ec = k[D.crop[k] == c], e[e.crop == c]
                b, l = D.fit(kc), cg.fit_potentials(ec)[0]
                for r in qc.itertuples():
                    d = DIM_OF[r.treatment]
                    seen = ec[ec[d].abs() > 1e-9].study.nunique() > 0
                    rows.append((s, r.study, r.treatment, r.lnRR, (b if seen else allb)[d], (l if seen else alll)[d]))
    R = pd.DataFrame(rows, columns=["seed", "study", "treatment", "obs", "e", "l"])
    M = {n: H[h] for n, h in [("Replicated RF", "Replicated RF"), ("Standard RF", "RF"), ("XGBoost", "XGBoost"), ("LightGBM", "LightGBM")]}
    M["EXACT, crop-specific, mean log ratios"] = R.rename(columns={"l": "pred"})
    M["EXACT, crop-specific, emission scale"] = R.rename(columns={"e": "pred"})
    st = np.array(sorted(R.study.unique()))
    rng = np.random.default_rng(30)
    W = np.vstack([np.ones(len(st))] + [np.bincount(rng.integers(0, len(st), len(st)), minlength=len(st)) for _ in range(n_boot)])
    pos, res = pd.Series(np.arange(len(st)), index=st), []
    for name, q in M.items():
        z = q[q.treatment.isin(SC)].assign(key=lambda v: v.obs.round(8)).merge(key, on=["study", "treatment", "key"], how="left")
        assert z.Ec.notna().all(), name
        z["Et"], z["Ep"] = z.Ec * np.exp(z.obs), z.Ec * np.exp(z.pred)
        s = z.groupby(["treatment", "crop", "study"])[["Ec", "Et", "Ep"]].mean().reset_index()
        scopes = [("Scenario practices, all crops", s.index == s.index)] + [(f"Scenario practices, {c.lower()}", s.crop == c) for c in CROPS]
        scopes += [("Enhanced-efficiency fertilizers", s.treatment != "DeepPlace"), ("Deep placement", s.treatment == "DeepPlace")]
        for scope, k in scopes:
            v = s[k]
            A = W[:, pos[v.study].values] @ v[["Ec", "Et", "Ep"]].values
            ok = A[:, 0] > 0
            o, p = 1 - A[ok, 1] / A[ok, 0], 1 - A[ok, 2] / A[ok, 0]
            r = p / o
            res.append({"scope": scope, "estimator": name, "studies": v.study.nunique(), "measured": o[0], "predicted": p[0], "ratio": r[0],
                        "lo": np.percentile(r[1:], 2.5), "hi": np.percentile(r[1:], 97.5), "diff": p[0] - o[0],
                        "diff_lo": np.percentile(p[1:] - o[1:], 2.5), "diff_hi": np.percentile(p[1:] - o[1:], 97.5)})
    T = pd.DataFrame(res)
    T.to_csv(RESULTS / "emission_scale_withheld.csv", index=False)
    print(T.round(2).to_string())


def combination(D):
    """Studies that compared broadcast urea with deep-placed enhanced-efficiency fertilizer."""
    F, Pl, rows = D.df.Fert.values.astype(str), D.df.Place.values.astype(str), []
    for e in D.E.itertuples():
        for a, b in ((int(e.i), int(e.j)), (int(e.j), int(e.i))):
            if F[a] == "Urea" and Pl[a] == "SBC" and F[b] in EEF and Pl[b] == "DPM":
                rows.append((D.study[a], D.crop[a], a, b))
    R = pd.DataFrame(rows, columns=["study", "crop", "a", "b"])
    k = np.where(D.use & ~np.isin(D.study, R.study.unique()))[0]
    bt = D.fit(k)
    R["Ec"], R["Et"] = D.y[R.a], D.y[R.b]
    R["Ep"] = R.Ec * np.exp((D.X[R.b] - D.X[R.a]) @ bt.values)
    # the replicated forest with the same studies withheld (three partitions into ten folds)
    xu, m23 = importlib.import_module("10_replicate_xu_rf"), importlib.import_module("23_scenario_checks")
    from sklearn.preprocessing import PowerTransformer
    Xf = xu.xu_features(D.df)
    pt = PowerTransformer(method="box-cox", standardize=False).fit(D.df[["EF"]].values)
    z, preds = pt.transform(D.df[["EF"]].values).ravel(), []
    for seed in range(3):
        for tr, te in group_kfold(D.study, 10, seed=seed):
            q = R[R.study.isin(np.unique(D.study[te]))]
            if not len(q):
                continue
            m = xu.make_rf(m23.MAIN, seed=2023 + seed, n_estimators=300, n_jobs=6).fit(Xf.values[tr], z[tr])
            lnE = lambda k: xu.to_log_ef(pt, m.predict(Xf.values[k])) + np.log(D.df.Nrate.values[k])
            preds.append(pd.DataFrame({"k": q.index, "Ef": q.Ec.values * np.exp(lnE(q.b.values) - lnE(q.a.values))}))
    R["Ef"] = pd.concat(preds).groupby("k").Ef.mean()
    # recorded differences other than fertilizer and placement; both predictions take them into account
    X = D.X
    R["other"] = [bool(np.abs(X[i, [DIMS.index(d) for d in ("logN", "logSplit", "NT")]] - X[j, [DIMS.index(d) for d in ("logN", "logSplit", "NT")]]).max() > 1e-9) for i, j in zip(R.a, R.b)]
    s = R.groupby(["crop", "study"])[["Ec", "Et", "Ep", "Ef"]].mean()
    s["n"], s["n_other"] = R.groupby(["crop", "study"]).size(), R.groupby(["crop", "study"]).other.sum()
    m_ = R[~R.other].groupby("study")[["Ec", "Et", "Ep", "Ef"]].mean()
    print("only fertilizer and placement changed:", len(m_), "studies", (1 - m_.sum() / m_.Ec.sum()).round(3).to_dict(), "\n", m_.round(1).to_string())
    s.to_csv(RESULTS / "emission_scale_combination.csv")
    rng = np.random.default_rng(33)
    A = s[["Ec", "Et", "Ep", "Ef"]].values
    B = np.array([A[rng.integers(0, len(A), len(A))].sum(0) for _ in range(5000)])
    L = np.log(R[["Et", "Ep", "Ef"]].div(R.Ec, axis=0)).groupby(R.study).mean().mean()
    T = pd.DataFrame([{"quantity": n, "reduction_summed_emission": 1 - A[:, j].sum() / A[:, 0].sum(), "lo": np.percentile(1 - B[:, j] / B[:, 0], 2.5),
                       "hi": np.percentile(1 - B[:, j] / B[:, 0], 97.5), "reduction_mean_log_ratio": 1 - np.exp(L[k])}
                      for j, k, n in [(1, "Et", "Measured"), (2, "Ep", "EXACT, emission scale"), (3, "Ef", "Replicated RF")]])
    T.to_csv(RESULTS / "emission_scale_combination_summary.csv", index=False)
    print(s.round(1).to_string(), "\n", T.round(3).to_string())


def direct_fractions(P, min_studies=3):
    s = P[P.treatment.isin(SC)].groupby(["treatment", "crop", "study"])[["Ec", "Et"]].mean().reset_index()
    out = {}
    for c in CROPS:
        b = {}
        for t in SC:
            v = s[(s.treatment == t) & (s.crop == c)]
            v = v if len(v) >= min_studies else s[s.treatment == t]
            b[DIM_OF[t]] = np.log(v.Et.sum() / v.Ec.sum())
        out[c] = b
    return out


def variants(D):
    base = {"Rice": 4.3 * 0.411, "Wheat": 4.3 * 0.302, "Maize": 4.3 * 0.287}  # published totals of 2018, Tg N
    A = pd.read_csv(RESULTS / "fig_crop_abatement.csv").set_index("crop")
    rep = pd.to_numeric(pd.read_excel(DATA, sheet_name="Supplementary Table 3")["Replicates"], errors="coerce").values
    k = np.where(D.use)[0]
    by = {c: D.fit(k[D.crop[k] == c]) for c in CROPS}
    pooled, direct = D.fit(k), direct_fractions(pair_table(D))
    wrep = {c: D.fit_plots(k[D.crop[k] == c], rep) for c in CROPS}
    V = {"Main analysis": {c: fractions(by[c]) for c in CROPS},
         "Mean log ratios": {c: {"EEF+DPM": A.loc[c, "exactlog_EEF+DPM"]} for c in CROPS},
         "Equal weight per field plot": {c: fractions(wrep[c]) for c in CROPS},
         "One effect for all crops": {c: fractions(pooled) for c in CROPS},
         "Direct comparisons only": {c: fractions(direct[c]) for c in CROPS},
         "Equal weight per EEF type": {c: fractions(by[c], dict.fromkeys(EEF, 1)) for c in CROPS},
         "Controlled release only": {c: fractions(by[c], {"CRF": 1}) for c in CROPS}}
    rows = [{"variant": n, "crop": c, "exact_fraction": v[c]["EEF+DPM"], "credited_fraction": A.loc[c, "xu_EEF+DPM"], "base": base[c]}
            for n, v in V.items() for c in CROPS]
    L = pd.read_csv(RESULTS / "scenario_other_learners.csv").set_index(["learner", "crop"])
    for n in ["LightGBM", "RF"]:
        rows += [{"variant": "Input swap with " + ("LightGBM" if n == "LightGBM" else "standard RF"), "crop": c, "exact_fraction": A.loc[c, "exact_EEF+DPM"],
                  "credited_fraction": L.loc[(n, c), "EEF+DPM"], "base": base[c]} for c in CROPS]
    R = pd.DataFrame(rows)
    R["exact_Tg"], R["credited_Tg"] = R.exact_fraction * R.base, R.credited_fraction * R.base
    R["missed_Tg"] = R.exact_Tg - R.credited_Tg
    R.to_csv(RESULTS / "scenario_variants.csv", index=False)
    print(R.groupby("variant", sort=False)[["exact_Tg", "credited_Tg", "missed_Tg"]].sum().round(2).to_string())
    print(R.pivot(index="variant", columns="crop", values="missed_Tg").round(2).to_string())
    P = pair_table(D)
    n = P[P.treatment.isin(SC)].groupby(["treatment", "crop"]).study.nunique()
    Q = pd.DataFrame([{"crop": c, "treatment": t, "studies": n.get((t, c), 0), "reduction_summed_emission": 1 - np.exp(direct[c][DIM_OF[t]])} for c in CROPS for t in SC])
    Q.to_csv(RESULTS / "emission_scale_direct.csv", index=False)
    print(Q.round(3).to_string())


if __name__ == "__main__":
    D_ = Data()
    todo = sys.argv[1:] or ["all"]
    for f_ in [effects, abatement, optimal, means, withheld, combination, variants]:
        if f_.__name__ in todo or "all" in todo:
            print("==", f_.__name__, flush=True)
            f_(D_)
