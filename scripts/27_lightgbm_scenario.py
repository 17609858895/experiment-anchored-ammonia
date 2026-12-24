"""Abatement credited by other learners for the scenario of enhanced-efficiency fertilizer with deep placement.

LightGBM and the standard random forest are fitted to ln emission of all studies and asked for the change at the 653
observations of broadcast urea. The enhanced-efficiency fertilizer effect is the mean over the four product types,
weighted by their number of observations. Output: results/scenario_other_learners.csv. Run from scripts/.
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

from common import RESULTS, design_matrix, load_data

ct = importlib.import_module("26_confounding_test")
W = {"CRF": 383, "UI": 186, "NI": 55, "DI": 35}


def main():
    df = load_data()
    X = design_matrix(df)
    b = df[(df.Fert == "Urea") & (df.Place == "SBC")].index
    T = pd.read_csv(RESULTS / "fig_area_totals.csv").set_index("crop").base_TgPub
    E = df.Erate[b].values
    rows = []
    for name in ["LightGBM", "RF"]:
        acc = {}
        for s in range(3):
            m = ct.learner(name, s)
            if name == "RF":
                m.set_params(n_jobs=4)
            m.fit(X.values, df.logE.values)
            base = m.predict(X.loc[b].values)
            for lev in ["EEF", "DPM", "EEF+DPM"]:
                d = 0
                for f, w in (W.items() if "EEF" in lev else [(None, 1)]):
                    Z = X.loc[b].copy()
                    if f:
                        Z["Fert_Urea"], Z[f"Fert_{f}"] = 0.0, 1.0
                    if "DPM" in lev:
                        Z["Place_SBC"], Z["Place_DPM"] = 0.0, 1.0
                    d = d + w * (m.predict(Z.values) - base)
                acc.setdefault(lev, []).append(d / (sum(W.values()) if "EEF" in lev else 1))
        for c in ["Rice", "Wheat", "Maize"]:
            k = (df.Crop[b] == c).values
            r = {"learner": name, "crop": c}
            for lev, v in acc.items():
                r[lev] = 1 - (E[k] * np.exp(np.mean(v, 0)[k])).sum() / E[k].sum()
            r["abated_Tg"] = r["EEF+DPM"] * T[c]
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "scenario_other_learners.csv", index=False)
    print(R.round(3).to_string())
    print(R.groupby("learner").abated_Tg.sum().round(2))


if __name__ == "__main__":
    main()
