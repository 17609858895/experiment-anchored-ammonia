"""Confidence intervals for the alternative global estimates and for the direct comparisons. Run from scripts/ after 30.

The 1,000 study samples are those of 19_abatement_bootstrap.py. In each sample the emission-scale effects are estimated in
every variant, LightGBM and the standard random forest are refitted to ln emission, and the direct comparisons are summed again.
Outputs: scenario_variants_boot.csv, scenario_variants_ci.csv, scenario_variants_combined_ci.csv, emission_scale_direct_ci.csv.
"""
from __future__ import annotations

import importlib
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import DATA, RESULTS, design_matrix, load_data

es = importlib.import_module("30_emission_scale")
ct = importlib.import_module("26_confounding_test")
CROPS, EEF, SC, DIM_OF = es.CROPS, es.EEF, es.SC, es.DIM_OF
BASE = {"Rice": 4.3 * 0.411, "Wheat": 4.3 * 0.302, "Maize": 4.3 * 0.287}


def credited(name, X, y, idx, b, E, crop):
    m = ct.learner(name, 0)
    if name == "RF":
        m.set_params(n_estimators=200)
    m.fit(X.values[idx], y[idx])
    p0, d = m.predict(X.values[b]), 0
    for f, w in EEF.items():
        Z = X.iloc[b].copy()
        Z["Fert_Urea"], Z[f"Fert_{f}"], Z["Place_SBC"], Z["Place_DPM"] = 0.0, 1.0, 0.0, 1.0
        d = d + w * (m.predict(Z.values) - p0)
    d = d / sum(EEF.values())
    return {c: 1 - (E * np.exp(d))[crop == c].sum() / E[crop == c].sum() for c in CROPS}


def direct(S, pick, few):
    """Reduction in summed emission of paired treatments by practice and crop; few lists cells estimated over all crops."""
    n = pd.Series(pick).value_counts()
    s = S.assign(w=S.study.map(n).fillna(0))
    s["c"], s["t"] = s.w * s.Ec, s.w * s.Et
    a = s.groupby(["treatment", "crop"])[["c", "t"]].sum()
    p = s.groupby("treatment")[["c", "t"]].sum()
    red = lambda v: 1 - v.t / v.c if v.c > 0 else np.nan
    cell = {(t, c): red(a.loc[(t, c)]) if (t, c) in a.index else np.nan for t in SC for c in CROPS}
    use = {(t, c): red(p.loc[t]) if (t, c) in few or not np.isfinite(cell[(t, c)]) else cell[(t, c)] for t in SC for c in CROPS}
    fr = {c: es.fractions({DIM_OF[t]: np.log(1 - use[(t, c)]) for t in SC})["EEF+DPM"] for c in CROPS}
    return cell, fr


def job(i, pick, D, X, y, b, E, crop, rep, S, few, rows_by_study):
    k, lab = D.sample(pick)
    m = {c: D.crop[k] == c for c in CROPS}
    by = {c: D.fit(k[m[c]], lab[m[c]]) for c in CROPS}
    pooled = D.fit(k, lab)
    wrep = {c: D.fit_plots(k[m[c]], rep, lab[m[c]]) for c in CROPS}
    cell, fr = direct(S, pick, few)
    f = lambda v, w=EEF: es.fractions(v, w)["EEF+DPM"]
    ex = {"Main analysis": {c: f(by[c]) for c in CROPS}, "Equal weight per field plot": {c: f(wrep[c]) for c in CROPS},
          "One effect for all crops": {c: f(pooled) for c in CROPS}, "Direct comparisons only": fr,
          "Equal weight per EEF type": {c: f(by[c], dict.fromkeys(EEF, 1)) for c in CROPS},
          "Controlled release only": {c: f(by[c], {"CRF": 1}) for c in CROPS}}
    idx = np.concatenate([rows_by_study[s] for s in pick])
    cr = {n: credited(l, X, y, idx, b, E, crop) for n, l in [("Input swap with LightGBM", "LightGBM"), ("Input swap with standard RF", "RF")]}
    out = [{"draw": i, "variant": n, "crop": c, "exact_fraction": v[c], "credited_fraction": np.nan} for n, v in ex.items() for c in CROPS]
    out += [{"draw": i, "variant": n, "crop": c, "exact_fraction": ex["Main analysis"][c], "credited_fraction": v[c]} for n, v in cr.items() for c in CROPS]
    return out, [{"draw": i, "treatment": t, "crop": c, "reduction": v} for (t, c), v in cell.items()]


def combine():
    """Every learner with every estimate of the experimental effects, from the saved samples."""
    B, V = pd.read_csv(RESULTS / "scenario_variants_boot.csv"), pd.read_csv(RESULTS / "scenario_variants.csv").set_index(["variant", "crop"])
    P, base, rows = B.pivot_table(index=["draw", "crop"], columns="variant", values=["exact_fraction", "credited_fraction"]), pd.Series(BASE), []
    w = P.index.get_level_values("crop").map(base).values
    for lab, l in {"Replicated RF": "Main analysis", "Standard RF": "Input swap with standard RF", "LightGBM": "Input swap with LightGBM"}.items():
        for e in [v for v in V.index.unique("variant") if not v.startswith("Input swap")]:
            d = ((P[("exact_fraction", e)] - P[("credited_fraction", l)]) * w).groupby(level="draw").sum(min_count=3)
            rows.append({"learner": lab, "estimate": e, "exact_Tg": V.loc[e].exact_Tg.sum(), "credited_Tg": V.loc[l].credited_Tg.sum(),
                         "missed_Tg": V.loc[e].exact_Tg.sum() - V.loc[l].credited_Tg.sum(), "lo": d.quantile(.025), "hi": d.quantile(.975)})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "scenario_variants_combined_ci.csv", index=False)
    print(C.round(2).to_string())


def main(draws=None):  # all 1,000 study samples unless a smaller number is given
    df, D = load_data(), es.Data()
    X, y = design_matrix(df), df.logE.values
    b = np.where((df.Fert == "Urea") & (df.Place == "SBC"))[0]
    rep = pd.to_numeric(pd.read_excel(DATA, sheet_name="Supplementary Table 3")["Replicates"], errors="coerce").values
    P = es.pair_table(D)
    S = P[P.treatment.isin(SC)].groupby(["treatment", "crop", "study"])[["Ec", "Et"]].mean().reset_index()
    n = S.groupby(["treatment", "crop"]).study.nunique()
    few = {(t, c) for t in SC for c in CROPS if n.get((t, c), 0) < 3}
    rows_by_study = {s: np.where(D.study == s)[0] for s in np.unique(D.study)}
    R = Parallel(n_jobs=12)(delayed(job)(i, p, D, X, y, b, df.Erate.values[b], D.crop[b], rep, S, few, rows_by_study) for i, p in enumerate(list(es.picks_19())[:draws]))
    B = pd.DataFrame([r for a, _ in R for r in a])
    A = pd.read_csv(RESULTS / "fig_crop_abatement_boot.csv")
    chk = B[B.variant == "Main analysis"].merge(A, on=["draw", "crop"])
    print("largest difference from 30:", np.abs(chk.exact_fraction - chk["exact_EEF+DPM"]).max())
    lg = A[["draw", "crop"]].assign(variant="Mean log ratios", exact_fraction=A["exactlog_EEF+DPM"], credited_fraction=np.nan)
    B = pd.concat([B, lg]).merge(A[["draw", "crop", "xu_EEF+DPM"]], on=["draw", "crop"])
    B["credited_fraction"] = B.credited_fraction.fillna(B["xu_EEF+DPM"])
    B["missed_Tg"] = (B.exact_fraction - B.credited_fraction) * B.crop.map(BASE)
    B.drop(columns="xu_EEF+DPM").to_csv(RESULTS / "scenario_variants_boot.csv", index=False)
    T = pd.concat([B.groupby(["draw", "variant"]).missed_Tg.sum().reset_index().assign(crop="Total"), B[["draw", "variant", "crop", "missed_Tg"]]])
    q = T.groupby(["variant", "crop"]).missed_Tg.quantile([.025, .5, .975]).unstack().rename(columns={.025: "lo", .5: "median", .975: "hi"})
    V = pd.read_csv(RESULTS / "scenario_variants.csv")
    q["missed_Tg"] = pd.concat([V.groupby("variant").missed_Tg.sum().to_frame().assign(crop="Total").set_index("crop", append=True).missed_Tg, V.set_index(["variant", "crop"]).missed_Tg])
    q.reset_index().to_csv(RESULTS / "scenario_variants_ci.csv", index=False)
    print(q.round(2).to_string())
    combine()
    C = pd.DataFrame([r for _, a in R for r in a]).groupby(["treatment", "crop"]).reduction.quantile([.025, .975]).unstack()
    Q = pd.read_csv(RESULTS / "emission_scale_direct.csv")
    Q["lo"], Q["hi"] = [C[k].reindex(pd.MultiIndex.from_frame(Q[["treatment", "crop"]])).values for k in (.025, .975)]
    red = S.groupby(["treatment", "crop"])[["Ec", "Et"]].sum()
    Q["reduction_direct"] = (1 - red.Et / red.Ec).reindex(pd.MultiIndex.from_frame(Q[["treatment", "crop"]])).values
    Q.to_csv(RESULTS / "emission_scale_direct_ci.csv", index=False)
    print(Q.round(3).to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
