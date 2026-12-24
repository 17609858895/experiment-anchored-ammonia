"""Shared data loading, feature engineering and CV utilities.

Dataset: Xu et al. (2024) Nature 626:792-798, Supplementary Table 3 (Zenodo 10.5281/zenodo.10302502).
Unit of independence: study (column ``No.``; 311 studies, 2,775 observations).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Supplementary Table 3-use2775.xlsx"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

CAT = ["Fert", "Place", "Till", "Crop"]
NUM_SITE = ["Water", "Tem", "SOC", "TN", "pH", "BD", "Clay", "CEC"]
NUM_MGMT = ["Split", "Nrate"]
NUM = NUM_MGMT + NUM_SITE

FERT_MAP = {
    "U": "Urea",
    "EEF, controlled-release fertilizers": "CRF",
    "EEF, urease inhibitors": "UI",
    "EEF, nitrification inhibitors": "NI",
    "EEF, double inhibitors": "DI",
    "EEF, double inhibitors and controlled-release fertilizers": "DI",
    "Manure": "Manure",
    "AN": "AN",
    "Others": "Others",
}


def load_data() -> pd.DataFrame:
    raw = pd.read_excel(DATA, sheet_name="Supplementary Table 3")
    df = pd.DataFrame(
        {
            "study": raw["No."].astype(int),
            "year": raw["Year"].astype(str).str[:4].astype(int),
            "Fert": raw["Fertilizer type"].map(FERT_MAP),
            "Place": raw["Nitrogen placement"],
            "Till": raw["Soil tillage practices"],
            "Crop": raw["Crop type"],
            "Split": raw["Fertilizer application time"].astype(float),
            "Nrate": raw["Nrate"].astype(float),
            "Water": raw["Water input"].astype(float),
            "Tem": raw["Tem"].astype(float),
            "SOC": raw["SOC"].astype(float),
            "TN": raw["TN"].astype(float),
            "pH": raw["pH"].astype(float),
            "BD": raw["BD"].astype(float),
            "Clay": raw["Clay"].astype(float),
            "CEC": raw["CEC"].astype(float),
            "Erate": raw["Erate"].astype(float),
        }
    )
    assert df["Fert"].notna().all()
    df["logE"] = np.log(df["Erate"])
    df["logN"] = np.log(df["Nrate"])
    df["EF"] = df["Erate"] / df["Nrate"]
    # site = identical climate+soil+crop within a study
    site_key = df[["study", "Crop"] + NUM_SITE].astype(str).agg("|".join, axis=1)
    df["site"] = pd.factorize(site_key)[0]
    return df


def design_matrix(df: pd.DataFrame, log_skewed: bool = True, drop_n: bool = False) -> pd.DataFrame:
    """One-hot categorical + numeric features (log of right-skewed variables)."""
    X = df[NUM].copy()
    if log_skewed:
        for c in ["Nrate", "Water", "SOC", "TN", "CEC", "Split"]:
            X[c] = np.log1p(X[c])
    if drop_n:
        X = X.drop(columns=["Nrate"])
    dummies = pd.get_dummies(df[CAT], drop_first=False, dtype=float)
    return pd.concat([X, dummies], axis=1)


def group_kfold(groups: np.ndarray, n_splits: int = 10, seed: int = 0):
    """Shuffled group K-fold (study-level), balanced by row count."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    sizes = pd.Series(groups).value_counts()
    folds = [[] for _ in range(n_splits)]
    load = np.zeros(n_splits)
    for g in sorted(uniq, key=lambda g: -sizes[g] + rng.random() * 0.5):
        k = int(np.argmin(load))
        folds[k].append(g)
        load[k] += sizes[g]
    out = []
    for k in range(n_splits):
        te = np.isin(groups, folds[k])
        out.append((np.where(~te)[0], np.where(te)[0]))
    return out


def random_kfold(n: int, n_splits: int = 10, seed: int = 0):
    from sklearn.model_selection import KFold

    return list(KFold(n_splits, shuffle=True, random_state=seed).split(np.arange(n)))


def metrics(y, p):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    return {
        "R2": r2_score(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": mean_absolute_error(y, p),
    }
