"""Main-text Figures 1-7 at printed size. Run from scripts/:  python generate_paper_figures.py [Fig01 ...]

FIG_DPI sets the resolution of the PNG files (default 600); FIG_COMBINED_ONLY=1 skips the separate panels.
"""
from __future__ import annotations

import ast
import sys

import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec as SubGS
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle, Wedge
from scipy.stats import gaussian_kde

import figs_extra as fx
import strips
from figkit import STYLE_COLORS
from mainkit import C, INK, MUTED, PAL, RES, W, compose, div_cmap, finish, note, seq_cmap

PRACT = {"UI": "Urease inhibitor", "DeepPlace": "Deep placement", "MixPlace": "Mixed placement", "DI": "Double inhibitor",
         "CRF": "Controlled release", "Manure": "Manure", "NI": "Nitrification inhibitor", "Split": "Split application", "NoTill": "No-till"}
ORDER = list(PRACT)
CROPS = ["Rice", "Wheat", "Maize"]
MARK = {"EXACT (paired)": "h", "EXACT (network)": "^"}  # the two versions of EXACT share a colour and differ in marker
EC = 0.5                                                # pt, outlines of bars and markers
ERR = dict(elinewidth=0.6, capsize=1.6, capthick=0.6)   # error bars


def pct(x):
    return (np.exp(x) - 1) * 100


def signed(v, unit=""):
    return f"{v:+.0f}{unit}".replace("-", "−") if round(v) else f"0{unit}"


def key(marker, color, label, ms=4.6):
    return Line2D([], [], marker=marker, ls="", color=color, mec=INK, mew=EC, ms=ms, label=label)


def swatch(color, label, **k):
    return Rectangle((0, 0), 1, 1, fc=color, ec=INK, lw=EC, label=label, **k)


def above(ax, ncol, x=0.5, y=1.0, **k):
    return ax.legend(loc="lower center", ncol=ncol, bbox_to_anchor=(x, y), **k)


def half_violin(ax, v, i, color, side, width, alpha=0.7, **k):
    for b in ax.violinplot([v], positions=[i], widths=width, showextrema=False, **k)["bodies"]:
        b.set(facecolor=color, edgecolor=INK, alpha=alpha, linewidth=EC)
        p = b.get_paths()[0].vertices
        p[:, 0] = np.clip(p[:, 0], *((i, np.inf) if side == "right" else (-np.inf, i)))


# ============================================================ Figure 1
def f1b(fig, spec):
    S = pd.read_csv(RES / "fig_sites.csv")
    g = SubGS(2, 2, subplot_spec=spec, width_ratios=[5, 0.9], height_ratios=[0.9, 5], wspace=0.03, hspace=0.03)
    ax = fig.add_subplot(g[1, 0])
    top, right = fig.add_subplot(g[0, 0], sharex=ax), fig.add_subplot(g[1, 1], sharey=ax)
    for crop in CROPS:
        s = S[S.crop == crop]
        ax.scatter(s.Tem, s.Water, s=2.2 + 1.1 * s.n_obs, color=C[crop], ec=INK, lw=0.25, alpha=0.85)
        gx, gy = np.linspace(s.Tem.min() - 3, s.Tem.max() + 3, 200), np.linspace(0, 3000, 200)
        top.fill_between(gx, gaussian_kde(s.Tem)(gx), color=C[crop], alpha=0.55, lw=0.5, ec=INK)
        right.fill_betweenx(gy, gaussian_kde(s.Water)(gy), color=C[crop], alpha=0.55, lw=0.5, ec=INK)
    finish(ax, "Mean air temperature (°C)", "Water input (mm)")
    ax.set_yticks([0, 1000, 2000, 3000])
    ax.set_yticklabels(["0", "1,000", "2,000", "3,000"])
    ax.set_xticks([0, 10, 20, 30])
    ax.set_ylim(-80, 4150)
    top.axis("off")
    right.axis("off")
    leg = [key("o", C[c], c) for c in CROPS] + [key("o", "white", f"{n} obs.", np.sqrt(2.2 + 1.1 * n)) for n in (2, 10, 30)]
    ax.legend(handles=leg, loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.6)


def f1c(fig, spec):
    ax = fig.add_subplot(spec)
    nodes, edges = pd.read_csv(RES / "fig_network_nodes.csv"), pd.read_csv(RES / "fig_network_edges_clean.csv")
    ferts, places = ["Urea", "UI", "CRF", "NI", "DI", "Manure", "AN", "Others"], ["SBC", "Mix", "DPM"]
    pos = {f"{f}|{p}": (i, j) for i, f in enumerate(ferts) for j, p in enumerate(places)}
    width = lambda n: 0.3 + 2.6 * np.sqrt(n / edges.n.max())
    for e in edges.itertuples():
        if e.a not in pos or e.b not in pos or e.n < 12:
            continue
        (x0, y0), (x1, y1) = pos[e.a], pos[e.b]
        rad = 0.35 if y0 == y1 and abs(x1 - x0) > 1 else (0.25 if x0 == x1 and abs(y1 - y0) > 1 else 0.0)
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-", connectionstyle=f"arc3,rad={rad}", lw=width(e.n),
                                     color=C["exact"], alpha=0.7, zorder=1))
    pc = {"SBC": PAL[5], "Mix": PAL[7], "DPM": PAL[1]}
    for nd in nodes.itertuples():
        if nd.node in pos:
            ax.scatter(*pos[nd.node], s=11 + 0.36 * nd.n_obs, color=pc[nd.node.split("|")[1]], ec=INK, lw=EC, zorder=3)
    finish(ax, "Fertilizer type", "Placement")
    ax.set_xticks(range(len(ferts)))
    ax.set_xticklabels(["Urea", "UI", "CRF", "NI", "DI", "Manure", "AN", "Other"])
    ax.set_yticks(range(3))
    ax.set_yticklabels(["Surface", "Mixed", "Deep"], rotation=90, va="center")
    ax.set_xlim(-0.8, len(ferts) - 0.4)
    ax.set_ylim(-0.75, 3.0)
    above(ax, 3, handlelength=1.8, handletextpad=0.7, handles=[Line2D([], [], color=C["exact"], lw=width(v), solid_capstyle="butt", label=l) for v, l in ((20, "20"), (200, "200"), (800, "800 contrasts"))])


def f1d(fig, spec):
    ax = fig.add_subplot(spec)
    icc, gsh = 0.564, 0.435
    segs = [("Between studies", icc, PAL[5]), ("Within studies, additive\npractice and N-rate effects", (1 - icc) * gsh, PAL[4]),
            ("Within studies, non-additive\neffects and noise", (1 - icc) * (1 - gsh), PAL[2])]
    start = 90
    for _, frac, col in segs:
        ax.add_patch(Wedge((0, 0), 1.0, start - 360 * frac, start, width=0.38, fc=col, ec="white", lw=1.2))
        mid = np.deg2rad(start - 180 * frac)
        ax.text(0.81 * np.cos(mid), 0.81 * np.sin(mid), f"{frac * 100:.0f}%", ha="center", va="center")
        start -= 360 * frac
    ax.text(0, 0, "ln E\nvariance", ha="center", va="center")
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=c, ec="white", label=l) for l, _, c in segs], loc="upper center",
              bbox_to_anchor=(0.5, -0.02), handlelength=1.2, labelspacing=0.45)


# ============================================================ Figure 2
def f2a(fig, spec):
    ax = fig.add_subplot(spec)
    B = pd.read_csv(RES / "benchmark_20models_all_repeats.csv").groupby(["model", "regime"]).R2_log.mean().unstack()
    xu = pd.read_csv(RES / "xu_rf_replication_cv.csv").groupby("regime").R2_logE.mean()
    B.loc["Replicated RF"] = [xu["grouped"], xu["random"]]
    B = B.rename(index={"RF": "Standard RF"}).sort_values("grouped")
    y = np.arange(len(B))
    ax.hlines(y, B.grouped, B.random, color=MUTED, lw=0.7, zorder=1)
    ax.scatter(B.random, y, s=16, color=C["random_cv"], ec=INK, lw=EC, zorder=2, label="Random folds")
    ax.scatter(B.grouped, y, s=16, color=C["heldout"], ec=INK, lw=EC, zorder=3, label="Withheld studies")
    ax.axvline(0, color=MUTED, lw=0.6, ls=":")
    finish(ax, "R² (ln emission)")
    ax.set_yticks(y)
    ax.set_yticklabels(B.index)
    ax.set_ylim(-0.6, len(B) - 0.4)
    ax.set_xlim(-0.25, 0.9)
    ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8])
    above(ax, 2, 0.32)


def f2b(fig, spec):
    g = SubGS(2, 1, subplot_spec=spec, height_ratios=[1.28, 1], hspace=0.34)
    ax, ad = fig.add_subplot(g[0, 0]), fig.add_subplot(g[1, 0])
    O, R = pd.read_csv(RES / "oof_grouped.csv"), pd.read_csv(RES / "oof_random.csv")
    y, p = O.logE.values, O.Stacking.values
    lim = [-1.5, 5.5]
    ax.hexbin(p, y, gridsize=(44, 22), cmap=seq_cmap(C["heldout"]), mincnt=1, bins="log", lw=0.1, edgecolors="white")
    ax.plot(lim, lim, ls="--", color=INK, lw=0.7)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    B = pd.read_csv(RES / "benchmark_20models_summary.csv").set_index(["regime", "model"]).loc[("grouped", "Stacking")]
    note(ax, 0.03, 0.98, f"Stacking, withheld studies\nR² = {B.R2_log_mean:.2f}, RMSE = {B.RMSE_log_mean:.2f}")
    finish(ax, "Predicted ln E", "Observed ln E", nx=4, ny=4)
    grid = np.linspace(-3.5, 3.5, 200)
    for res, col, lab in [(R.logE - R.Stacking, C["random_cv"], "Random folds"), (y - p, C["heldout"], "Withheld studies")]:
        ad.fill_between(grid, gaussian_kde(res)(grid), color=col, alpha=0.65, ec=INK, lw=0.5, label=lab)
    ad.axvline(0, color=INK, lw=0.6, ls="--")
    finish(ad, "Residual (ln E)", "Density", nx=4, ny=3)
    ad.set_xlim(-3.5, 3.5)
    ad.set_ylim(0, None)
    ad.legend(loc="upper left", handlelength=1.2)


def f2c(fig, spec):
    ax = fig.add_subplot(spec)
    F = pd.read_csv(RES / "fewshot_anchor.csv")
    for m, col, mk, lab in [("LightGBM", C["boost"], "o", "LightGBM"), ("DR-XGB", C["exact"], "s", "Dose-structured XGBoost")]:
        s = F[F.model == m].groupby("k").R2.agg(["mean", "std"])
        ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], color=col, alpha=0.3, lw=0)
        ax.plot(s.index, s["mean"], color=col, lw=1.1, marker=mk, ms=4, mec=INK, mew=EC, label=lab)
    ax.axhline(0.781, color=INK, ls="--", lw=0.6)
    ax.text(5.0, 0.795, "LightGBM, random folds", ha="right", va="bottom")
    finish(ax, "Local observations used", "R² (withheld study)", ny=4)
    ax.set_ylim(0.2, 0.89)
    ax.set_xticks(range(6))
    ax.legend(loc="lower right", handlelength=1.6)


def f2d(fig, spec):
    ax = fig.add_subplot(spec)
    S = pd.read_csv(RES / "study_offsets.csv")
    rng = np.random.default_rng(1)
    for i, crop in enumerate(CROPS):
        v = S[S.crop == crop].offset.values
        half_violin(ax, v, i, C[crop], "right", 0.8)
        ax.scatter(i - 0.18 + rng.uniform(-0.08, 0.08, len(v)), v, s=3.5, color=C[crop], ec=INK, lw=0.25, zorder=3)
        q = np.percentile(v, [25, 50, 75])
        ax.plot([i - 0.02] * 2, [q[0], q[2]], color=INK, lw=1.4)
        ax.scatter(i - 0.02, q[1], s=8, color="white", ec=INK, lw=EC, zorder=4)
    ax.axhline(0, color=MUTED, lw=0.6, ls=":")
    finish(ax, "Crop", "Study offset (ln E)", ny=5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(CROPS)


# ============================================================ Figure 3
def _study_mean(d, col):
    return d.groupby(["treatment", "study"])[col].mean().groupby("treatment").mean()


def method_effects():
    """Study-weighted mean effect of each practice in withheld studies, by estimator."""
    X = pd.read_csv(RES / "xu_rf_replication_pair_effects.csv")
    B = pd.read_csv(RES / "contrast_bench_pairs.csv")
    D = pd.read_csv(RES / "fair_dml_oos_pairs.csv")
    G = pd.read_csv(RES / "contrast_graph_oos_pairs.csv")
    return pd.DataFrame({"Replicated RF": _study_mean(X[X.regime == "grouped"], "pred_swap"), "LightGBM": _study_mean(B[B.model == "LightGBM"], "pred"),
                         "Linear DML": _study_mean(D[D.model == "PLR-DML"], "pred"), "EXACT (paired)": _study_mean(G, "anchor")})


def _recovery(d, obs="obs", pred="pred"):
    d = d.dropna(subset=[pred])
    vals = []
    for _, q in d.groupby("seed") if "seed" in d else [(0, d)]:
        tm = q.groupby("treatment")[[obs, pred]].mean()
        vals.append(float((tm[pred] * tm[obs]).sum() / (tm[obs] ** 2).sum()))
    return np.mean(vals)


def estimator_table():
    X = pd.read_csv(RES / "xu_rf_replication_pair_effects.csv")
    B = pd.read_csv(RES / "contrast_bench_pairs.csv")
    D = pd.read_csv(RES / "fair_dml_oos_pairs.csv")
    V = pd.read_csv(RES / "effect_learner_variants_pairs.csv")
    G = pd.read_csv(RES / "contrast_graph_oos_pairs.csv")
    rows = [("Replicated RF", "xu_rf", _recovery(X[X.regime == "grouped"], "lnRR", "pred_swap"))]
    rows += [(lab, role, _recovery(B[B.model == m])) for m, lab, role in
             [("RF", "Standard RF", "xu_rf"), ("XGBoost", "XGBoost", "boost"), ("LightGBM", "LightGBM", "boost"),
              ("DR-XGB", "Dose-structured XGB", "boost"), ("PairForest", "Paired-contrast forest", "anchor")]]
    rows += [(lab, "dml", _recovery(D[D.model == m], "lnRR", "pred")) for m, lab in
             [("PLR-DML", "Linear DML"), ("R-forest", "Causal-forest DML"), ("Mundlak-PLR-DML", "Mundlak DML")]]
    rows += [("Varying-coefficient boosting", "anchor", _recovery(V[V.variant == "pairprior|0.4"])),
             ("EXACT (network)", "exact", _recovery(G, "obs", "graph")), ("EXACT (paired)", "exact", _recovery(G, "obs", "anchor"))]
    return pd.DataFrame(rows, columns=["name", "role", "recovery"])


def f3b(fig, spec):
    ax = fig.add_subplot(spec)
    T = estimator_table().sort_values("recovery")
    y = np.arange(len(T))
    alias = {"Replicated RF": "Replicated RF (grouped)", "Standard RF": "RF", "Causal-forest DML": "Causal forest", "Dose-structured XGB": "Dose-structured XGBoost"}
    I = pd.concat([pd.read_csv(RES / f"{f}.csv") for f in ("robust_recovery", "robust_recovery_rest")]).query("variant == 'pair'").set_index("estimator")
    for i, r in enumerate(T.itertuples()):
        ci = I.loc[alias.get(r.name, r.name)]
        assert abs(ci.recovery - r.recovery) < 0.006, (r.name, ci.recovery, r.recovery)
        ax.plot([ci.lo * 100, ci.hi * 100], [i, i], color=INK, lw=0.6, zorder=1)
        ax.scatter(r.recovery * 100, i, s=18, color=C[r.role], ec=INK, lw=EC, zorder=3, marker=MARK.get(r.name, "o"))
        ax.text(145, i, f"{r.recovery * 100:.0f}", va="center", ha="right")
    ax.axvline(100, color=INK, ls="--", lw=0.6)
    X = pd.read_csv(RES / "xu_rf_replication_pair_effects.csv")
    k = int(np.flatnonzero(T.name.values == "Replicated RF")[0])
    ins = pd.read_csv(RES / "xu_rf_replication_best_params.csv", index_col=0).iloc[:, 0].astype(float)["insample_effect_recovery"]
    ax.scatter(_recovery(X[X.regime == "random"], "lnRR", "pred_swap") * 100, k, s=15, marker="D", color="white", ec=INK, lw=0.6, zorder=3)
    ax.scatter(ins * 100, k, s=16, marker="s", color="white", ec=INK, lw=0.6, zorder=3)
    finish(ax, "Effect recovery (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(T.name)
    ax.set_ylim(-0.6, len(T) - 0.4)
    ax.set_xlim(0, 146)
    ax.set_xticks([0, 50, 100])
    above(ax, 3, 0.0, handles=[key("o", C["xu_rf"], "Withheld"), key("D", "white", "Random folds", 3.8), key("s", "white", "In sample", 4)], columnspacing=0.7)


def f3c(fig, spec):
    ax = fig.add_subplot(spec)
    Ex = pd.read_csv(RES / "fig_experiment_means.csv").set_index("treatment").loc[ORDER]
    M = method_effects().loc[ORDER]
    y = np.arange(len(ORDER))[::-1]
    series = [("Experiment", C["observed"], "o"), ("Replicated RF", C["xu_rf"], "s"), ("LightGBM", C["boost"], "D"),
              ("Linear DML", C["dml"], "v"), ("EXACT (paired)", C["exact"], "h")]
    for (name, col, mk), o in zip(series, np.linspace(0.30, -0.30, len(series))):
        if name == "Experiment":
            ax.errorbar(Ex["mean"], y + o, xerr=[Ex["mean"] - Ex.lo, Ex.hi - Ex["mean"]], fmt="none", ecolor=INK, zorder=2, **ERR)
        ax.scatter(Ex["mean"] if name == "Experiment" else M[name], y + o, marker=mk, s=11, color=col, ec=INK, lw=EC, zorder=3)
    for k in y[:-1]:
        ax.axhline(k - 0.5, color=STYLE_COLORS["light"], lw=0.6, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.6, ls=":")
    finish(ax, "Change in emission (%)")
    ax.set_yticks(y)
    ax.set_yticklabels([PRACT[t] for t in ORDER])
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    ax.set_xlim(-1.45, 0.85)
    tk = [-70, -50, -25, 0, 100]
    ax.set_xticks([np.log1p(t / 100) for t in tk])
    ax.set_xticklabels([signed(t) for t in tk])
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, handles=[key(mk, col, n, 4.2) for n, col, mk in series], columnspacing=0.6, handletextpad=0.2)


def f3d(fig, spec):
    g = SubGS(1, 2, subplot_spec=spec, width_ratios=[1.1, 1], wspace=0.10)
    A = pd.read_csv(RES / "accuracy_study_level.csv").set_index("estimator")
    order = ["Replicated RF", "RF", "XGBoost", "LightGBM", "EXACT (paired)", "EXACT (network)", "Paired-contrast forest"]
    role = dict(zip(order, ["xu_rf", "xu_rf", "boost", "boost", "exact", "exact", "anchor"]))
    for k, (m, lab) in enumerate([("study_r", "r, all practices"), ("within_practice_r", "r within practices")]):
        ax = fig.add_subplot(g[0, k])
        for i, e in enumerate(order):
            r = A.loc[e]
            if np.isnan(r[m]):
                continue
            ax.plot([r[m + "_lo"], r[m + "_hi"]], [i, i], color=INK, lw=0.6, zorder=1)
            ax.scatter(r[m], i, s=18, color=C[role[e]], ec=INK, lw=EC, zorder=3, marker=MARK.get(e, {"xu_rf": "s", "boost": "D"}.get(role[e], "o")))
        if k:  # EXACT predicts one value per practice, so no correlation is defined
            ax.text(0.02, 4.5, "one value\nper practice", va="center", ha="center", zorder=4, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        ax.axvline(0, color=MUTED, ls=":", lw=0.6)
        finish(ax, lab)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([] if k else ["Standard RF" if o == "RF" else o for o in order])
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlim(*((-0.45, 0.5) if k else (-0.05, 0.75)))
        ax.set_xticks([-0.3, 0, 0.3] if k else [0, 0.3, 0.6])


def f3e(fig, spec):
    ax = fig.add_subplot(spec)
    T = pd.read_csv(RES / "fig_temporal_transfer.csv")
    splits = ["early->late", "late->early"]
    for j, (m, lab, col) in enumerate([("xu_rf", "Replicated RF", C["xu_rf"]), ("anchor", "EXACT (paired)", C["exact"]), ("graph", "EXACT (network)", C["exact"])]):
        v = [T[(T.split == s) & (T.model == m)].study_r.iloc[0] for s in splits]
        xs = np.arange(2) + (j - 1) * 0.28
        ax.bar(xs, v, width=0.28, color=col, ec=INK, lw=EC, label=lab, hatch="///" if m == "graph" else None)
        for a, b in zip(xs, v):
            ax.text(a, b + 0.015, f"{b:.2f}", ha="center", va="bottom")
    finish(ax, "Training → test studies", "r, all practices")
    ax.set_xticks(range(2))
    ax.set_xticklabels(["≤2010 → >2010", ">2010 → ≤2010"])
    ax.set_xlim(-0.52, 1.52)
    ax.set_ylim(0, 0.68)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.0), ncol=2, columnspacing=0.7)


def f3f(fig, spec):
    ax = fig.add_subplot(spec)
    R = pd.read_csv(RES / "xu_rf_ensemble_mitigation_rows.csv", index_col=0)
    Bt = pd.read_csv(RES / "fig_potential_bootstrap.csv")
    Ex = pd.read_csv(RES / "fig_experiment_means.csv").set_index("treatment")
    P = pd.read_csv(RES / "within_study_pairs.csv")
    w = {"CRF": 383, "UI": 186, "NI": 55, "DI": 35}
    eef = P[P.treatment.isin(w)].groupby("study").lnRR.mean()
    levers = [("EEF", "EEF", sum(Bt[k] * n for k, n in w.items()) / sum(w.values())), ("Deep placement", "DeepPlace", Bt.DPM),
              ("Mixed placement", "MixPlace", Bt.Mix), ("Manure", "Manure", Bt.Manure)]
    for i, (_, k, bt) in enumerate(levers):
        v = R[k].values
        half_violin(ax, v, i - 0.10, C["xu_rf"], "left", 0.62, 0.75)
        q = np.percentile(v, [25, 50, 75])
        ax.plot([i - 0.115] * 2, [q[0], q[2]], color=INK, lw=1.4)
        ax.scatter(i - 0.115, q[1], s=8, color="white", ec=INK, lw=EC, zorder=4)
        a = pct(bt.values)
        med = np.median(a)
        ax.errorbar(i + 0.07, med, yerr=[[med - np.percentile(a, 2.5)], [np.percentile(a, 97.5) - med]], fmt="^", color=C["exact"], mec=INK,
                    mew=EC, ms=5, ecolor=INK, zorder=5, **ERR)
        if k == "EEF":
            m = pct(eef.mean())
            lo, hi = np.percentile([pct(np.random.default_rng(s).choice(eef.values, len(eef)).mean()) for s in range(1000)], [2.5, 97.5])
        else:
            m, lo, hi = pct(Ex.loc[k, "mean"]), pct(Ex.loc[k, "lo"]), pct(Ex.loc[k, "hi"])
        ax.errorbar(i + 0.22, m, yerr=[[m - lo], [hi - m]], fmt="o", color=C["observed"], mec=INK, mew=EC, ms=4.4, ecolor=INK, zorder=5, **ERR)
    ax.axhline(0, color=MUTED, lw=0.6, ls=":")
    finish(ax, None, "Change in NH$_3$\nemission (%)")
    ax.set_xticks(range(4))
    ax.set_xticklabels([lv[0] for lv in levers])
    ax.set_xlim(-0.55, 3.45)
    ax.set_ylim(-97, 92)
    ax.set_yticks([-80, -40, 0, 40, 80])
    above(ax, 3, handles=[swatch(C["xu_rf"], "Replicated RF (653 observations)", alpha=0.75), key("^", C["exact"], "EXACT (network)", 5),
                          key("o", C["observed"], "Paired comparisons")], handlelength=1.3)


# ============================================================ Figure 4
def f4a(fig, spec):
    g = SubGS(1, 2, subplot_spec=spec, width_ratios=[1, 1.05], wspace=0.30)
    G = pd.read_csv(RES / "between_study_gap.csv")
    ax = fig.add_subplot(g[0, 0])
    d = G[G.treatment == "DeepPlace"].set_index("crop").loc[CROPS]
    ser = [("gap_studies", "Among studies", PAL[5]), ("within_site", "Within sites", C["observed"]), ("forest_withheld", "Replicated RF", C["xu_rf"])]
    for j, (k, lab, col) in enumerate(ser):
        v, x = pct(d[k].values), np.arange(3) + (j - 1) * 0.29
        ax.bar(x, v, width=0.29, color=col, ec=INK, lw=EC, label=lab)
        for a, b in zip(x, v):
            ax.text(a - 0.02, b - 1.5, signed(b), ha="center", va="top")
    finish(ax, None, "Effect of deep placement (%)")
    ax.set_xticks(range(3))
    ax.set_xticklabels(CROPS)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-80, 0)
    ax.set_yticks([-80, -60, -40, -20, 0])
    above(ax, 3, 0.51, handlelength=1.2, columnspacing=0.6)
    a2 = fig.add_subplot(g[0, 1])
    q = G[G.pair_studies >= 3]
    for c, mk in zip(CROPS, "osD"):
        z = q[q.crop == c]
        a2.scatter(z.gap_studies, z.forest_withheld, s=16, marker=mk, color=C[c], ec=INK, lw=EC, zorder=3)
    xs = np.array([q.gap_studies.min(), q.gap_studies.max()])
    a2.plot(xs, np.polyval(np.polyfit(q.gap_studies, q.forest_withheld, 1), xs), color=INK, lw=0.7, ls="--")
    two = q[(q.crop == "Rice") & q.treatment.isin(["UI", "DeepPlace"])]
    rest = q.drop(two.index)
    r1, r3 = (np.corrcoef(z.gap_studies, z.forest_withheld)[0, 1] for z in (q, rest))
    for r in two.itertuples():
        a2.annotate(PRACT[r.treatment], (r.gap_studies, r.forest_withheld), xytext=(1, -9), textcoords="offset points", va="center")
    note(a2, 0.02, 0.99, f"r = {r1:.2f}; {r3:.2f} without\nthe two labelled points")
    finish(a2, "Difference among studies (ln E)", "Replicated RF (ln E)", nx=4)
    a2.set_ylim(-0.75, 0.10)
    a2.set_yticks([-0.6, -0.4, -0.2, 0])
    above(a2, 3, handles=[key(m, C[c], c, 4.2) for c, m in zip(CROPS, "osD")])


def f4b(fig, spec):
    ax = fig.add_subplot(spec)
    R = pd.read_csv(RES / "confounding_recovery.csv").set_index(["learner", "study_means"])
    for i, (m, col) in enumerate([("Linear", C["dml"]), ("RF", C["xu_rf"]), ("LightGBM", C["boost"])]):
        for j, f in enumerate([False, True]):
            r = R.loc[(m, f)]
            x, v, lo, hi = i + (j - 0.5) * 0.4, r.recovery * 100, r.lo * 100, r.hi * 100
            ax.bar(x, v, width=0.4, color=col, ec=INK, lw=EC, hatch="///" if f else None)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, **ERR)
            ax.text(x, 3, f"{v:.0f}", ha="center", va="bottom", zorder=5, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.axhline(100, color=INK, ls="--", lw=0.6)
    finish(ax, None, "Effect recovery (%)")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Linear\nregression", "Standard RF", "LightGBM"])
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    above(ax, 2, handles=[swatch("white", "Inputs only"), swatch("white", "With study means", hatch="///")], handlelength=1.4)


def f4c(fig, spec):
    ax = fig.add_subplot(spec)
    V = pd.concat([pd.read_csv(RES / "effect_learner_variants_summary.csv"), pd.read_csv(RES / "effect_learner_variants_ablation_summary.csv")]).set_index("variant")
    for i, k in enumerate(["zero|0.4", "fe|0.4", "pairprior|0.4"]):
        v = V.loc[k, "effect_recovery"] * 100
        ax.bar(i, v, color=C["anchor"], ec=INK, lw=EC, width=0.6)
        ax.text(i, v + 1.5, f"{v:.0f}", ha="center", va="bottom")
    finish(ax, "Shrinkage target", "Effect recovery (%)")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Zero", "Within-study\nregression", "Paired\nmean"])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])


def f4d(fig, spec):
    g = SubGS(1, 2, subplot_spec=spec, wspace=0.24)
    L = pd.read_csv(RES / "learning_curve_summary.csv")
    for k, (metric, lab) in enumerate([("recovery", "Effect recovery (%)"), ("study_r", "r, all practices")]):
        ax = fig.add_subplot(g[0, k])
        f = 1 if k else 100
        for m, name, col, mk in [("RF", "Standard RF", C["xu_rf"], "s"), ("LightGBM", "LightGBM", C["boost"], "D"),
                                 ("Anchor", "EXACT (paired)", C["exact"], "h"), ("Graph", "EXACT (network)", C["exact"], "^")]:
            s = L[L.model == m].groupby("frac").agg(n=("n_train_studies", "mean"), mean=(metric, "mean"), lo=(metric, "min"), hi=(metric, "max"))
            ax.fill_between(s.n, s.lo * f, s.hi * f, color=col, alpha=0.3, lw=0)
            ax.plot(s.n, s["mean"] * f, ("--" if m == "Graph" else "-") + mk, color=col, mec=INK, mew=EC, ms=4.2, lw=1.1, label=name)
        finish(ax, "Training studies", lab)
        ax.set_ylim(*((0.2, 0.6) if k else (0, 95)))
        ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6] if k else [0, 25, 50, 75])
        ax.set_xticks([60, 120, 180, 240])
        if not k:
            above(ax, 4, 1.08, 1.02, handlelength=1.8)


# ============================================================ Figure 5
POT = {"UI": "Urease inhibitor", "DPM": "Deep placement", "DI": "Double inhibitor", "Mix": "Mixed placement", "CRF": "Controlled release",
       "Manure": "Manure", "NI": "Nitrification inhibitor", "NT": "No-till", "logSplit": "Split application"}


def _potentials():
    return pd.read_csv(RES / "contrast_graph_potentials.csv", index_col=0).loc[list(POT)].sort_values("beta", ascending=False)


def f5a(fig, spec):
    ax = fig.add_subplot(spec)
    P = _potentials()
    for i, r in enumerate(P.itertuples()):
        a, b, v = pct(r.lo), pct(r.hi), pct(r.beta)
        ax.plot([a, b], [i, i], color=INK, lw=0.7, zorder=1)
        ax.scatter(v, i, s=22, marker="^", color=C["exact"] if b < 0 else (C["xu_rf"] if a > 0 else C["anchor"]), ec=INK, lw=EC, zorder=3)
        ax.text(a - 4 if v < 0 else b + 4, i, signed(v, "%"), va="center", ha="right" if v < 0 else "left")
    ax.axvline(0, color=MUTED, ls=":", lw=0.6)
    finish(ax, "Practice effect on NH$_3$ (%)")
    ax.set_yticks(range(len(P)))
    ax.set_yticklabels([POT[k] for k in P.index])
    ax.set_ylim(-0.5, len(P) - 0.5)
    ax.set_xlim(-108, 118)
    ax.set_xticks([-100, -50, 0, 50, 100])


def f5b(fig, spec, labels=False):
    """Effects by crop; the rows follow panel a, whose labels they share."""
    ax = fig.add_subplot(spec)
    Cp = pd.read_csv(RES / "fig_crop_potentials.csv").set_index(["dim", "crop"])
    dims = list(_potentials().index)
    M = np.full((len(dims), 3), np.nan)
    for i, d in enumerate(dims):
        for j, c in enumerate(CROPS):
            r = Cp.loc[(d, c)] if (d, c) in Cp.index else None
            n = 0 if r is None else r.n_studies
            if n >= 3:
                M[i, j] = pct(r.beta)
                ax.text(j, i, signed(M[i, j]) + ("*" if r.hi < 0 or r.lo > 0 else ""), ha="center", va="center")
            else:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec=MUTED, hatch="////", lw=0))
                ax.text(j, i, "<3 studies" if n else "no contrasts", ha="center", va="center", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    im = ax.imshow(np.clip(M, -80, 80), cmap=div_cmap(), vmin=-80, vmax=80, aspect="auto", origin="lower")
    finish(ax)
    ax.set_xticks(range(3))
    ax.set_xticklabels(CROPS)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(dims)))
    ax.set_yticklabels([POT[d] for d in dims] if labels else [])
    ax.set_ylim(-0.5, len(dims) - 0.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, cax=ax.inset_axes([0.1, -0.075, 0.8, 0.035]), orientation="horizontal")
    cb.set_ticks([-80, -40, 0, 40, 80])
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=8, length=1.8, width=0.6, pad=1.2)
    cb.set_label("Practice effect (%)", labelpad=2)


def f5c(fig, spec):
    ax = fig.add_subplot(spec)
    P, F = pd.read_csv(RES / "fig_ui_ph_points.csv"), pd.read_csv(RES / "fig_ui_ph_fit.csv")
    S = pd.read_csv(RES / "fig_ui_ph_stats.csv", index_col=0).iloc[:, 0]
    ax.scatter(P.pH, P.lnRR, s=3 + 11 * P.w, color=C["observed"], ec=INK, lw=0.3, alpha=0.85, zorder=2)
    ax.fill_between(F.pH, F.lo, F.hi, color=C["exact"], alpha=0.3, lw=0)
    ax.plot(F.pH, F.fit, color=C["exact"], lw=1.4)
    ax.axhline(0, color=MUTED, ls=":", lw=0.6)
    note(ax, 0.02, 0.99, f"slope {S['slope']:.2f} ({S['slope_lo']:.2f} to {S['slope_hi']:.3f}) per pH unit\n".replace("-", "−")
         + f"{int(S['n_pairs'])} pairs, {int(S['n_studies'])} studies")
    ax.set_ylim(-3.9, 2.5)
    finish(ax, "Soil pH", "Urease-inhibitor effect (ln E)", nx=5, ny=5)


def f5d(fig, spec):
    ax = fig.add_subplot(spec)
    q = pd.read_csv(RES / "contrast_graph_oos_multifactor.csv").query("seed == 0")
    ax.hexbin(q.pred, q.obs, gridsize=(30, 17), cmap=seq_cmap(C["exact"]), mincnt=1, bins="log", lw=0.1, edgecolors="white", extent=(-3, 2.5, -4, 4.4))
    ax.plot([-3, 2.5], [-3, 2.5], ls="--", color=INK, lw=0.7)
    note(ax, 0.02, 0.99, f"{len(q):,} contrasts\nr = {np.corrcoef(q.obs, q.pred)[0, 1]:.2f}, slope = {np.polyfit(q.pred, q.obs, 1)[0]:.2f}")
    ax.set_xlim(-3, 2.5)
    ax.set_ylim(-4, 4.4)
    finish(ax, "Sum of single effects (ln E)", "Measured contrast (ln E)", nx=5, ny=4)


def f5e(fig, spec):
    ax = fig.add_subplot(spec)
    P, F = pd.read_csv(RES / "fig_portfolio.csv").iloc[:3], pd.read_csv(RES / "fig_portfolio_forest_ci.csv")
    assert list(P.lever) == list(F.lever)
    y = np.arange(3)[::-1]
    for d, m, lo, hi, col, lab in [(0.19, P.xu_rf, F.lo, F.hi, C["xu_rf"], "Replicated RF"), (-0.19, P.exact, P.lo, P.hi, C["exact"], "EXACT, emission scale")]:
        ax.barh(y + d, m, height=0.38, color=col, ec=INK, lw=EC, label=lab)
        ax.errorbar(m, y + d, xerr=[np.maximum(m - lo, 0), np.maximum(hi - m, 0)], fmt="none", ecolor=INK, **ERR)
        for a, b, h in zip(y + d, m, np.maximum(m, hi)):
            ax.text(h + 1, a, f"{b:.0f}", ha="left", va="center")
    finish(ax, "Reduction in summed emission (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(["EEF", "Deep placement", "EEF with deep\nplacement"])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-0.5, 2.5)
    ax.legend(loc="upper right", handlelength=1.3)


# ============================================================ Figure 6
def f6a(fig, spec):
    ax = fig.add_subplot(spec)
    S = pd.read_csv(RES / "effect_layer_conformal_studies.csv")
    T = pd.read_csv(RES / "interval_width.csv").set_index("treatment").loc[ORDER[::-1]]
    obs = S.groupby(["treatment", "study"]).obs.mean()
    p30 = S.groupby("treatment").p_red30.mean().mul(100)
    fill = seq_cmap(C["exact"])(0.45)
    rng = np.random.default_rng(5)
    for i, (t, r) in enumerate(T.iterrows()):
        ax.barh(i, r.hi80 - r.lo80, left=r.lo80, height=0.62, color=fill, ec=INK, lw=EC, zorder=1)
        o = obs.loc[t].values
        ax.scatter(o, i + rng.uniform(-0.18, 0.18, len(o)), s=5, color=C["observed"], ec=INK, lw=0.3, zorder=2)
        ax.scatter(r.pred, i, s=24, marker="h", color=C["exact"], ec=INK, lw=0.6, zorder=3)
        ax.text(2.72, i, f"{p30[t]:.0f}%", va="center", ha="right")
    ax.text(2.72, len(T) - 0.35, "P(cut ≥ 30%)", va="bottom", ha="right")
    ax.axvline(0, color=MUTED, ls=":", lw=0.6)
    finish(ax, "Change in emission in a new study (%)")
    ax.set_yticks(range(len(T)))
    ax.set_yticklabels([f"{PRACT[t]} ({int(n)})" for t, n in T.n_studies.items()])
    ax.set_ylim(-0.6, len(T) - 0.4)
    ax.set_xlim(-3.6, 2.75)
    tk = [-95, -80, -50, 0, 100, 300]
    ax.set_xticks([np.log1p(v / 100) for v in tk])
    ax.set_xticklabels([signed(v) for v in tk])
    above(ax, 3, 0.36, handles=[swatch(fill, "80% prediction interval"), key("h", C["exact"], "Predicted mean", 5), key("o", C["observed"], "Measured study mean", 3)],
          handlelength=1.3)


def f6b(fig, spec):
    ax = fig.add_subplot(spec)
    T = pd.read_csv(RES / "heterogeneity_gain.csv").set_index("treatment").loc[ORDER].sort_values("mean_only", ascending=False)
    y = np.arange(len(T))
    ax.hlines(y, T.mean_only, T.with_variation, color=MUTED, lw=0.8, zorder=1)
    ax.scatter(T.mean_only, y, s=17, marker="o", color=C["anchor"], ec=INK, lw=EC, zorder=3)
    ax.scatter(T.with_variation, y, s=17, marker="h", color=C["exact"], ec=INK, lw=EC, zorder=3)
    finish(ax, "Mean absolute error (ln E)")
    ax.set_yticks(y)
    ax.set_yticklabels([PRACT[t] for t in T.index])
    ax.set_ylim(-0.6, len(T) - 0.4)
    ax.set_xlim(0.1, 0.95)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8])
    above(ax, 2, 0.18, handles=[key("o", C["anchor"], "Mean effect"), key("h", C["exact"], "With site variation", 5)])


def f6c(fig, spec):
    ax = fig.add_subplot(spec)
    S = pd.read_csv(RES / "effect_layer_conformal_studies.csv")
    S = S.assign(c80=(S.obs >= S.lo80) & (S.obs <= S.hi80), c90=(S.obs >= S.lo90) & (S.obs <= S.hi90))
    T = S.groupby("treatment")[["c80", "c90"]].mean().mul(100).assign(n=S.groupby("treatment").study.nunique()).loc[ORDER].sort_values("c90")
    y = np.arange(len(T))
    d = np.where(T.c80 == T.c90, 0.2, 0)
    ax.hlines(y, T.c80, T.c90, color=MUTED, lw=0.7, zorder=1)
    ax.scatter(T.c80, y + d, s=16, color=C["anchor"], ec=INK, lw=EC, zorder=3)
    ax.scatter(T.c90, y - d, s=15, marker="D", color=C["exact"], ec=INK, lw=EC, zorder=3)
    for v in (80, 90):
        ax.axvline(v, color=INK, ls="--", lw=0.6)
    finish(ax, "Empirical coverage (%)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{PRACT[t]} ({n})" for t, n in T.n.items()])
    ax.set_ylim(-0.6, len(T) - 0.4)
    ax.set_xlim(55, 103)
    ax.set_xticks([60, 70, 80, 90, 100])
    above(ax, 2, 0.1, handles=[key("o", C["anchor"], "80% interval"), key("D", C["exact"], "90% interval", 4)])


def f6d(fig, spec):
    g = SubGS(2, 1, subplot_spec=spec, height_ratios=[4, 1], hspace=0.10)
    ax = fig.add_subplot(g[0, 0])
    ah = fig.add_subplot(g[1, 0], sharex=ax)
    S = pd.read_csv(RES / "effect_layer_conformal_studies.csv")
    S["hit"] = (S.obs < np.log(0.7)).astype(float)
    B = S.groupby(pd.cut(S.p_red30, np.linspace(0, 1, 8), include_lowest=True), observed=True).agg(p=("p_red30", "mean"), f=("hit", "mean"), n=("hit", "size"))
    ax.plot([0, 1], [0, 1], ls="--", color=INK, lw=0.7)
    ax.errorbar(B.p, B.f, yerr=1.96 * np.sqrt(B.f * (1 - B.f) / B.n), fmt="h-", color=C["exact"], mec=INK, mew=EC, ms=4.8, lw=1.1, ecolor=C["exact"], **ERR)
    note(ax, 0.03, 0.99, f"Brier score {np.mean((S.p_red30 - S.hit) ** 2):.3f}\nNo-skill score {np.mean((S.hit.mean() - S.hit) ** 2):.3f}")
    finish(ax, None, "Observed frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.tick_params(axis="x", labelbottom=False)
    ah.hist(S.p_red30, bins=np.linspace(0, 1, 15), color=C["anchor"], ec=INK, lw=EC)
    finish(ah, "Predicted P(cut ≥ 30%)", "n", ny=2)
    ah.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ah.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])


def f6e(fig, spec):
    ax = fig.add_subplot(spec)
    R = pd.read_csv(RES / "decision_regret.csv").set_index("model")
    rows = [("EXACT (network)", "Graph", C["exact"]), ("EXACT (paired)", "Anchor", C["exact"]), ("Paired-contrast forest", "PairForest", C["anchor"]),
            ("Standard RF", "RF", C["xu_rf"]), ("XGBoost", "XGBoost", C["boost"]), ("LightGBM", "LightGBM", C["boost"]),
            ("Causal-forest DML", "DML-CF", C["dml"]), ("Random choice", "Random choice", "white")]
    rows.sort(key=lambda r: R.loc[r[1], "hit_rate"])
    for i, (lab, k, col) in enumerate(rows):
        h = R.loc[k, "hit_rate"] * 100
        white = col == "white"
        ax.plot([0, h], [i, i], color=INK if white else col, lw=0.6 if white else 1.2, ls=":" if white else "-", zorder=1)
        ax.scatter(h, i, s=19, color=col, ec=INK, lw=EC, zorder=3, marker=MARK.get(lab, "o"))
        ax.text(h + 4, i, f"{h:.0f}%", va="center")
        ax.text(123, i, f"{R.loc[k, 'regret_pct_points']:.0f} pp", va="center", ha="right")
    ax.text(123, len(rows) - 0.35, "Regret", va="bottom", ha="right")
    finish(ax, "Best practice chosen (%)")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 124)
    ax.set_xticks([0, 25, 50, 75, 100])


# ============================================================ layouts: boxes (x, y, width, height) in mm
def fig1():
    E = pd.read_csv(RES / "contrast_graph_network_edges.csv")
    ab = E.edge.apply(ast.literal_eval)
    pd.DataFrame({"a": ab.str[0].str.replace("+", "|", regex=False), "b": ab.str[1].str.replace("+", "|", regex=False),
                  "n": E.n}).to_csv(RES / "fig_network_edges_clean.csv", index=False)
    return compose("Fig01", "data_framework", 170,
                   [("a", strips.f1a_iso, (0, 0, W, 38), {"drop": 1, "fixed": True}), ("b", f1b, (0, 40, 66, 54), {"drop": 1}),
                    ("c", f1c, (70, 40, 76, 54)), ("d", f1d, (0, 98, 42, 72), {"drop": 3, "rounds": 3}), ("e", fx.f1e_upset, (46, 98, 100, 72))])


def fig2():
    return compose("Fig02", "transfer_levels", 165,
                   [("a", f2a, (0, 0, 66, 107)), ("b", f2b, (70, 0, 76, 107), {"drop": 1}), ("c", f2c, (0, 111, 71, 54), {"drop": 1}),
                    ("d", f2d, (75, 111, 71, 54), {"drop": 1})], align=[("c", "d")])


def fig3():
    return compose("Fig03", "blackbox_attenuation", 165,
                   [("a", strips.f3a_iso, (0, 0, W, 31.5), {"drop": 1, "fixed": True}), ("b", f3b, (0, 33.5, 69, 54)), ("c", f3c, (72, 33.5, 74, 54)),
                    ("d", f3d, (0, 89.5, 81, 39), {"drop": 2}), ("e", f3e, (84, 89.5, 62, 39)), ("f", f3f, (0, 131, W, 34))],
                   align=[("b", "c"), ("d", "e")])


def fig4():
    return compose("Fig04", "identification_mechanism", 165,
                   [("a", f4a, (0, 0, W, 57)), ("b", f4b, (0, 60, 72, 52)), ("c", f4c, (76, 60, 70, 52)), ("d", f4d, (0, 115, W, 50))],
                   align=[("b", "c")])


def fig5():
    return compose("Fig05", "effects_heterogeneity", 164,
                   [("a", f5a, (0, 0, 86, 63), {"drop": 1}), ("b", f5b, (90, 0, 56, 63), {"drop": 0, "alone": lambda f, s: f5b(f, s, True), "alone_w": 86}),
                    ("c", f5c, (0, 67, 71, 56), {"drop": 1}), ("d", f5d, (75, 67, 71, 56), {"drop": 1}), ("e", f5e, (0, 127, W, 37), {"drop": 2})],
                   align=[("a", "b"), ("c", "d")])


def fig6():
    return compose("Fig06", "decision_uncertainty", 176,
                   [("a", f6a, (0, 0, W, 60)), ("b", f6b, (0, 63, 71, 53)), ("c", f6c, (74, 63, 72, 53)), ("d", f6d, (0, 120, 62, 56), {"drop": 1}),
                    ("e", f6e, (66, 120, 80, 56), {"drop": 1})], align=[("b", "c")])


def fig7():
    return compose("Fig07", "global_missed_mitigation", 176,
                   [("a", fx.f7a_map, (0, 0, W, 51), {"rounds": 3}), ("b", fx.f7b, (0, 54, 47, 22), {"rounds": 3}),
                    ("c", fx.f7c, (49.5, 54, 47, 22), {"rounds": 3}), ("d", fx.f7d, (99, 54, 47, 22), {"rounds": 3}),
                    ("e", fx.f7e_country, (0, 80, 66, 50), {"drop": 1}), ("f", fx.f7f_budget, (70, 80, 76, 50)),
                    ("g", fx.f7g_frac, (0, 134, W, 42))])


FIGS = {"Fig01": fig1, "Fig02": fig2, "Fig03": fig3, "Fig04": fig4, "Fig05": fig5, "Fig06": fig6, "Fig07": fig7}

if __name__ == "__main__":
    for k in sys.argv[1:] or list(FIGS):
        print(k, "->", FIGS[k]().name)
