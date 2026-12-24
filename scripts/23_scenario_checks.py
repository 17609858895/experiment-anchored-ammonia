"""Checks of the replicated forest and of the global scenario.

rf    : study-held-out recovery of the replicated forest under the published settings (500 trees, 11 features,
        boxplot outliers of EF removed) next to the settings used in the main analysis
combo : emission-weighted reduction of the forest between the published highest- and lowest-EF combinations
        (U-SBC-NT -> EEF-DPM-CT-Once), compared with the published global-mean EFs
adopt : missed abatement if only a share p of 2018 emissions comes from broadcast urea
radius: siting coverage against the distance threshold
Usage: python 23_scenario_checks.py rf|combo|adopt|radius. Run from scripts/.
"""
from __future__ import annotations

import importlib
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import PowerTransformer

from common import RESULTS, group_kfold, load_data
from pairs import build_pairs, build_split_pairs

warnings.filterwarnings("ignore")
xu = importlib.import_module("10_replicate_xu_rf")
MAIN = dict(max_features=12, min_samples_leaf=1, max_depth=None)
PUB = dict(max_features=11, min_samples_leaf=1, max_depth=None)


def rf():
    df = load_data(); X = xu.xu_features(df)
    P = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    q1, q3 = df.EF.quantile([.25, .75]); out = (df.EF > q3 + 1.5 * (q3 - q1)) | (df.EF < q1 - 1.5 * (q3 - q1))
    print("outliers", int(out.sum()), "kept", int((~out).sum()))
    pt = PowerTransformer(method="box-cox", standardize=False).fit(df[["EF"]].values)
    z = pt.transform(df[["EF"]].values).ravel()
    def job(best, drop, tr, te, s):
        if drop:
            tr = tr[~out.values[tr]]
        m = xu.make_rf(best, seed=2023 + s, n_estimators=500).fit(X.values[tr], z[tr])
        Pt = P[P.study.isin(set(df.study.values[te]))]
        return Pt.assign(pred=xu.pair_effects(m, pt, X, Pt), seed=s)
    rows = []
    for nm, best, drop in [("main", MAIN, False), ("published settings", PUB, False), ("published settings, outliers removed", PUB, True)]:
        R = pd.concat(Parallel(n_jobs=6)(delayed(job)(best, drop, tr, te, s) for s in range(3) for tr, te in group_kfold(df.study.values, 10, s)))
        for w in ["pair", "study"]:
            r = []
            for _, g in R.groupby("seed"):
                if w == "study":
                    g = g.groupby(["treatment", "study"])[["lnRR", "pred"]].mean().reset_index()
                t = g.groupby("treatment")[["lnRR", "pred"]].mean(); r.append((t.lnRR * t.pred).sum() / (t.lnRR ** 2).sum())
            rows.append({"setting": nm, "weight": w, "recovery": np.mean(r)}); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "robust_rf_settings.csv", index=False)


def combo():
    df = load_data(); X = xu.xu_features(df)
    pt = PowerTransformer(method="box-cox", standardize=False).fit(df[["EF"]].values)
    z = pt.transform(df[["EF"]].values).ravel()
    ms = [xu.make_rf(MAIN, seed=s, n_estimators=500, n_jobs=8).fit(X.values, z) for s in range(2023, 2026)]
    base = df[(df.Fert == "Urea") & (df.Place == "SBC")]
    def ef(over):
        Xs = X.loc[base.index].copy()
        for c in ["UOA", "others", "CRF", "manure", "AN", "SBC", "Mix", "DPM"]:
            Xs[c] = 0.0
        for c, v in over.items():
            Xs[c] = v
        return np.mean([np.exp(xu.to_log_ef(pt, m.predict(Xs.values))) for m in ms], 0)
    pub = {"Rice": (12.7, 3.4, 0), "Wheat": (7.6, 4.0, 1), "Maize": (9.9, 4.7, 1)}
    rows = []
    for c, (hi, lo, more) in pub.items():
        k = (base.Crop == c).values
        a = ef(dict(UOA=1, SBC=1, STP=1, FAT=more)); a0 = ef(dict(UOA=1, SBC=1, STP=0, FAT=more)); b = ef(dict(CRF=1, DPM=1, STP=0, FAT=0))
        rows.append({"crop": c, "published_high": hi, "published_low": lo, "published_reduction": 1 - lo / hi,
                     "rf_high": a[k].mean() * 100, "rf_high_CT": a0[k].mean() * 100, "rf_low": b[k].mean() * 100,
                     "rf_reduction": 1 - b[k].mean() / a[k].mean(), "rf_reduction_CT": 1 - b[k].mean() / a0[k].mean()})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "robust_published_combination.csv", index=False); print(R.round(3).to_string())


def adopt():
    T = pd.read_csv(RESULTS / "fig_area_totals.csv"); t = T[T.crop == "Total"].iloc[0]
    R = pd.DataFrame([{"share": p, "missed": p * t.missed_TgPub, "lo": p * t.missed_TgPub_lo, "hi": p * t.missed_TgPub_hi,
                       "rf": p * t.xu_abated_TgPub, "exact": p * t.exact_abated_TgPub} for p in np.arange(0.1, 1.01, 0.1)])
    R.to_csv(RESULTS / "robust_adoption_share.csv", index=False); print(R.round(2).to_string()); print(T.round(3).T.to_string())


def radius():
    S = pd.read_csv(RESULTS / "fig_sites.csv"); rng = np.random.default_rng(2)
    Z = np.c_[S.Tem, np.log1p(S.Water), S.pH, np.log1p(S.SOC), S.Clay]; Z = (Z - Z.mean(0)) / Z.std(0)
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)); rows = []
    for t in ["DeepPlace", "UI"]:
        have = S[f"exp_{t}"].values.astype(bool)
        for r in [0.5, 0.75, 1.0, 1.25, 1.5]:
            N = D <= r; cur = N[:, have].any(1); now = cur.mean(); cand = np.where(~have)[0]; g = cur.copy()
            for _ in range(20):
                c = cand[int((~g[:, None] & N[:, cand]).sum(0).argmax())]; g |= N[:, c]
            rn = [(cur | N[:, rng.choice(cand, 20, replace=False)].any(1)).mean() for _ in range(200)]
            rows.append({"practice": t, "radius": r, "now": now, "greedy20": g.mean(), "random20": np.median(rn)})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "robust_siting_radius.csv", index=False); print(R.round(3).to_string())


if __name__ == "__main__":
    {"rf": rf, "combo": combo, "adopt": adopt, "radius": radius}[sys.argv[1]]()
