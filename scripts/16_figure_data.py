"""Derived tables shown in the figures (results/fig_*.csv).

1 experimental per-practice means (study-weighted) with study-bootstrap 95 % CI
2 crop-specific practice potentials from the contrast graph (bootstrap CI)
3 bootstrap draws of all-data potentials -> single/combined lever abatement intervals
4 urease-inhibitor effect vs soil pH (study-weighted fit, study-bootstrap band)
5 site table (climate space) and practice-network node/edge tables
6 trial-siting coverage in climate-soil space: existing experiments, greedy vs random additions
"""
from __future__ import annotations

import importlib
import warnings

import numpy as np
import pandas as pd

from common import NUM_SITE, RESULTS, load_data
from pairs import build_pairs, build_split_pairs

warnings.filterwarnings("ignore")
cg = importlib.import_module("14_contrast_graph")
RNG = np.random.default_rng(2026)
TRTS = ["UI", "DeepPlace", "MixPlace", "DI", "CRF", "Manure", "NI", "Split", "NoTill"]


def boot_mean(g, n=2000):
    st = g.groupby("study").lnRR.mean().values
    bs = [RNG.choice(st, len(st)).mean() for _ in range(n)]
    return st.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(st)


def main():
    df = load_data()
    P = pd.concat([build_pairs(df), build_split_pairs(df)], ignore_index=True)
    P["dlogsplit"] = np.log(df.Split.values[P.idx_t]) - np.log(df.Split.values[P.idx_c])

    # 1 experimental means
    rows = []
    for t in TRTS:
        g = P[P.treatment == t]
        m, lo, hi, ns = boot_mean(g)
        rows.append({"treatment": t, "mean": m, "lo": lo, "hi": hi, "n_studies": ns, "n_pairs": len(g)})
    pd.DataFrame(rows).to_csv(RESULTS / "fig_experiment_means.csv", index=False)

    # 2 crop-specific potentials
    E = pd.read_csv(RESULTS / "contrast_graph_edges.csv")
    E["crop"] = E.site.str.split("|").str[1]
    out = []
    for crop, Ec in E.groupby("crop"):
        b, gs = cg.fit_potentials(Ec)
        B = []
        st = Ec.study.unique()
        gd = {s: d for s, d in Ec.groupby("study")}
        for k in range(200):
            Eb = pd.concat([gd[s].assign(site=gd[s].site + f"#{j}") for j, s in enumerate(RNG.choice(st, len(st)))])
            B.append(cg.fit_potentials(Eb)[0].values)
        B = pd.DataFrame(B, columns=cg.DIMS)
        for d in cg.DIMS:
            sup = Ec[Ec[d].abs() > 1e-12]
            out.append({"crop": crop, "dim": d, "beta": b[d], "lo": B[d].quantile(0.025), "hi": B[d].quantile(0.975),
                        "n_edges": len(sup), "n_studies": sup.study.nunique(), "grad_share": gs})
    pd.DataFrame(out).to_csv(RESULTS / "fig_crop_potentials.csv", index=False)

    # 3 bootstrap draws for portfolio intervals
    st = E.study.unique()
    gd = {s: d for s, d in E.groupby("study")}
    B = []
    for k in range(300):
        Eb = pd.concat([gd[s].assign(site=gd[s].site + f"#{j}") for j, s in enumerate(RNG.choice(st, len(st)))])
        B.append(cg.fit_potentials(Eb)[0].values)
    B = pd.DataFrame(B, columns=cg.DIMS)
    B.to_csv(RESULTS / "fig_potential_bootstrap.csv", index=False)
    w = {"CRF": 383, "UI": 186, "NI": 55, "DI": 35}
    eef = sum(B[k] * n for k, n in w.items()) / sum(w.values())
    combos = {"EEF": eef, "Deep placement": B.DPM, "EEF + deep": eef + B.DPM, "UI + deep": B.UI + B.DPM,
              "UI + deep + N -20%": B.UI + B.DPM + B.logN * np.log(0.8)}
    port = pd.read_csv(RESULTS / "portfolio_abatement.csv").set_index("lever")
    xu = {"EEF": port.loc["EEF", "XuRF_weighted_abatement"], "Deep placement": port.loc["DPM", "XuRF_weighted_abatement"],
          "EEF + deep": port.loc["EEF+DPM", "XuRF_weighted_abatement"]}
    rows = []
    for k, v in combos.items():
        a = (1 - np.exp(v)) * 100
        rows.append({"lever": k, "exact": np.median(a), "lo": np.percentile(a, 2.5), "hi": np.percentile(a, 97.5),
                     "xu_rf": xu.get(k, np.nan)})
    pd.DataFrame(rows).to_csv(RESULTS / "fig_portfolio.csv", index=False)

    # 4 UI x pH
    U = P[P.treatment == "UI"].copy()
    U["pH"] = df.pH.values[U.idx_c]
    U["w"] = 1.0 / U.groupby("study").lnRR.transform("size")
    grid = np.linspace(U.pH.quantile(0.02), U.pH.quantile(0.98), 60)

    def fit(d):
        X = np.c_[np.ones(len(d)), d.pH.values]
        W = d.w.values
        beta = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (d.lnRR.values * W))
        return beta

    b = fit(U)
    stU = U.study.unique()
    gU = {s: d for s, d in U.groupby("study")}
    curves = []
    for k in range(1000):
        bb = fit(pd.concat([gU[s] for s in RNG.choice(stU, len(stU))]))
        curves.append(bb[0] + bb[1] * grid)
    curves = np.array(curves)
    pd.DataFrame({"pH": grid, "fit": b[0] + b[1] * grid, "lo": np.percentile(curves, 2.5, 0),
                  "hi": np.percentile(curves, 97.5, 0)}).to_csv(RESULTS / "fig_ui_ph_fit.csv", index=False)
    slopes = np.array([np.polyfit(grid, c, 1)[0] for c in curves])
    U[["study", "pH", "lnRR", "w"]].to_csv(RESULTS / "fig_ui_ph_points.csv", index=False)
    pd.Series({"slope": b[1], "slope_lo": np.percentile(slopes, 2.5), "slope_hi": np.percentile(slopes, 97.5),
               "n_pairs": len(U), "n_studies": len(stU)}).to_csv(RESULTS / "fig_ui_ph_stats.csv")

    # 5 site table + network
    key = df[["study", "Crop", "year"] + NUM_SITE].astype(str).agg("|".join, axis=1)
    df["sitekey"] = key
    S = df.groupby("sitekey").agg(study=("study", "first"), crop=("Crop", "first"), Tem=("Tem", "first"),
                                  Water=("Water", "first"), pH=("pH", "first"), SOC=("SOC", "first"),
                                  Clay=("Clay", "first"), n_obs=("logE", "size"), meanE=("Erate", "mean"))
    for t in ["UI", "DeepPlace"]:
        tested = set(df.sitekey.values[P[P.treatment == t].idx_c.values])
        S[f"exp_{t}"] = S.index.isin(tested)
    S.to_csv(RESULTS / "fig_sites.csv")
    lv = (df.Fert + "|" + df.Place)
    lv.value_counts().rename_axis("node").reset_index(name="n_obs").to_csv(RESULTS / "fig_network_nodes.csv", index=False)

    # 6 trial siting: coverage of sites within radius r of a site with a direct experiment
    Zs = np.c_[S.Tem, np.log1p(S.Water), S.pH, np.log1p(S.SOC), S.Clay]
    Zs = (Zs - Zs.mean(0)) / Zs.std(0)
    D = np.sqrt(((Zs[:, None, :] - Zs[None, :, :]) ** 2).sum(-1))
    r = 1.0
    cov_rows = []
    for t in ["DeepPlace", "UI"]:
        have = S[f"exp_{t}"].values.copy()
        covered = (D[:, have] <= r).any(1)
        base_cov = covered.mean()
        cand = np.where(~have)[0]
        # greedy
        cur = covered.copy()
        picks = []
        for step in range(30):
            gain = [(~cur & (D[:, c] <= r)).sum() for c in cand]
            c = cand[int(np.argmax(gain))]
            picks.append(c)
            cur = cur | (D[:, c] <= r)
            cand = cand[cand != c]
            cov_rows.append({"practice": t, "strategy": "Greedy coverage", "k": step + 1, "coverage": cur.mean()})
        S[f"greedy_{t}"] = False
        S.iloc[picks[:20], S.columns.get_loc(f"greedy_{t}")] = True
        # highest-emission-first
        cur = covered.copy()
        order = np.where(~have)[0][np.argsort(-S.meanE.values[~have])]
        for step, c in enumerate(order[:30]):
            cur = cur | (D[:, c] <= r)
            cov_rows.append({"practice": t, "strategy": "Highest emission first", "k": step + 1, "coverage": cur.mean()})
        # random
        rnd = []
        for d in range(200):
            cur = covered.copy()
            ordr = RNG.permutation(np.where(~have)[0])[:30]
            path = []
            for c in ordr:
                cur = cur | (D[:, c] <= r)
                path.append(cur.mean())
            rnd.append(path)
        rnd = np.array(rnd)
        for step in range(30):
            cov_rows.append({"practice": t, "strategy": "Random", "k": step + 1, "coverage": np.median(rnd[:, step]),
                             "lo": np.percentile(rnd[:, step], 2.5), "hi": np.percentile(rnd[:, step], 97.5)})
        cov_rows.append({"practice": t, "strategy": "Current", "k": 0, "coverage": base_cov})
        S[f"covered_{t}"] = covered
    pd.DataFrame(cov_rows).to_csv(RESULTS / "fig_trial_coverage.csv", index=False)
    S.to_csv(RESULTS / "fig_sites.csv")
    print(pd.read_csv(RESULTS / "fig_experiment_means.csv").round(3).to_string())
    print(pd.read_csv(RESULTS / "fig_portfolio.csv").round(1).to_string())
    print(pd.read_csv(RESULTS / "fig_ui_ph_stats.csv").to_string())
    C = pd.DataFrame(cov_rows)
    print(C[C.k.isin([0, 10, 20, 30])].round(3).to_string())
    cp = pd.read_csv(RESULTS / "fig_crop_potentials.csv")
    print(cp[cp.dim.isin(["logN", "UI", "DPM", "CRF", "Manure", "Mix"])].round(2).to_string())


if __name__ == "__main__":
    main()
