"""Are management effects additive on the log scale (i.e. multiplicative on emissions)?

Uses within-study 2 x 2 factorial blocks (same study, crop, year, climate/soil and all other
management) and the interaction contrast
    I = (y[A1,B1] - y[A1,B0]) - (y[A0,B1] - y[A0,B0]),
plus N-rate x practice interactions from within-study dose series containing both levels.
Study-cluster bootstrap 95 % CI for the mean interaction.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from common import NUM_SITE, RESULTS, load_data

FACTORS = {
    "Fert": ("Urea", ["UI", "CRF", "NI", "DI", "Manure"]),
    "Place": ("SBC", ["DPM", "Mix"]),
    "SplitBin": (0, [1]),
    "Till": ("CT", ["NT"]),
}


def blocks(df, fa, fb):
    keys = ["study", "Crop", "year"] + NUM_SITE + ["Nrate"] + [f for f in ["Fert", "Place", "SplitBin", "Till"] if f not in (fa, fb)]
    a0, a1s = FACTORS[fa]
    b0, b1s = FACTORS[fb]
    out = []
    for key, g in df.groupby(keys):
        for a1, b1 in itertools.product(a1s, b1s):
            cell = {}
            for va, vb in [(a0, b0), (a0, b1), (a1, b0), (a1, b1)]:
                m = g[(g[fa] == va) & (g[fb] == vb)]
                if m.empty:
                    break
                cell[(va, vb)] = m.logE.mean()
            if len(cell) == 4:
                I = (cell[(a1, b1)] - cell[(a1, b0)]) - (cell[(a0, b1)] - cell[(a0, b0)])
                eA, eB = cell[(a1, b0)] - cell[(a0, b0)], cell[(a0, b1)] - cell[(a0, b0)]
                eAB = cell[(a1, b1)] - cell[(a0, b0)]
                out.append({"study": key[0], "A": f"{fa}:{a1}", "B": f"{fb}:{b1}", "I": I, "eA": eA, "eB": eB,
                            "eAB": eAB, "eAB_additive": eA + eB})
    return pd.DataFrame(out)


def boot_ci(d, col, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    st = d.study.unique()
    means = d.groupby("study")[col].mean()
    bs = [means.loc[rng.choice(st, len(st))].mean() for _ in range(n)]
    return means.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    df = load_data()
    df["SplitBin"] = (df.Split >= 2).astype(int)
    res = []
    for fa, fb in [("Fert", "Place"), ("Fert", "SplitBin"), ("Place", "SplitBin"), ("Fert", "Till"), ("Place", "Till")]:
        B = blocks(df, fa, fb)
        if B.empty:
            print(fa, "x", fb, ": no factorial blocks")
            continue
        for (a, b), g in B.groupby(["A", "B"]):
            m, lo, hi = boot_ci(g, "I")
            res.append({"A": a, "B": b, "blocks": len(g), "studies": g.study.nunique(), "mean_I": m, "lo": lo, "hi": hi,
                        "eA": g.eA.mean(), "eB": g.eB.mean(), "eAB_obs": g.eAB.mean(), "eAB_additive": g.eAB_additive.mean()})
        Ball = B.assign(pair=fa + "x" + fb)
        m, lo, hi = boot_ci(Ball, "I")
        res.append({"A": fa, "B": fb, "blocks": len(B), "studies": B.study.nunique(), "mean_I": m, "lo": lo, "hi": hi,
                    "eA": B.eA.mean(), "eB": B.eB.mean(), "eAB_obs": B.eAB.mean(), "eAB_additive": B.eAB_additive.mean()})
    R = pd.DataFrame(res)
    R.to_csv(RESULTS / "additivity_factorial.csv", index=False)
    print(R.round(3).to_string())

    # N-rate x practice: within-study, does the N elasticity differ between practice levels?
    keys = ["study", "Crop", "year"] + NUM_SITE + ["Till", "SplitBin"]
    rows = []
    for fac, (lev0, levs) in [("Fert", FACTORS["Fert"]), ("Place", FACTORS["Place"])]:
        other = "Place" if fac == "Fert" else "Fert"
        for key, g in df.groupby(keys + [other]):
            s0 = g[g[fac] == lev0]
            for l1 in levs:
                s1 = g[g[fac] == l1]
                if s0.Nrate.nunique() >= 2 and s1.Nrate.nunique() >= 2:
                    b0 = np.polyfit(s0.logN, s0.logE, 1)[0]
                    b1 = np.polyfit(s1.logN, s1.logE, 1)[0]
                    rows.append({"study": key[0], "practice": l1, "b_control": b0, "b_practice": b1, "db": b1 - b0})
    D = pd.DataFrame(rows)
    D.to_csv(RESULTS / "additivity_N_elasticity_by_practice.csv", index=False)
    if len(D):
        for p, g in D.groupby("practice"):
            m, lo, hi = boot_ci(g, "db")
            print(f"N elasticity change under {p}: {m:.2f} [{lo:.2f}, {hi:.2f}]  series={len(g)} studies={g.study.nunique()}")


if __name__ == "__main__":
    main()
