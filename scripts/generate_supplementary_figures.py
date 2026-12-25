"""Supplementary Figures S1-S12 at printed size. Run from scripts/:  python generate_supplementary_figures.py [FigS01 ...]

FIG_DPI sets the resolution of the PNG files (default 600); FIG_COMBINED_ONLY=1 skips the separate panels.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde, norm

from common import load_data
from generate_paper_figures import CROPS, EC, ERR, MARK, ORDER, PRACT, above, key, swatch
from mainkit import C, INK, MUTED, PAL, RES, W, compose, finish

S = 20                                  # pt2, markers
REF = dict(color=INK, ls="--", lw=0.7)  # reference values
ZERO = dict(color=MUTED, ls=":", lw=0.7)
RF_LINE = dict(color=C["xu_rf"], ls=(0, (4, 2)), lw=1.4)


def dot(ax, x, y, color, marker="o", s=S, **k):
    return ax.scatter(x, y, s=s, marker=marker, color=color, ec=INK, **{"zorder": 3, "lw": EC, **k})


def at_right(ax, y, text):
    """A column of values to the right of the frame."""
    ax.text(1.02, y, text, transform=ax.get_yaxis_transform(), va="center", ha="left")


def bar_values(ax, xs, vs, pad, fmt="{:.0f}"):
    for x, v in zip(xs, vs):
        ax.text(x, v + pad, fmt.format(v), ha="center", va="bottom")


def heading(ax, text, clear=True, up=3):
    """Panel heading above the frame; without row labels it starts to the right of the panel letter."""
    ax.annotate(text, (0, 1), xycoords="axes fraction", xytext=(0 if clear else 10, up), textcoords="offset points", va="bottom")


def rows(ax, labels, show=True, pad=0.6):
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels if show else [])
    ax.set_ylim(-pad, len(labels) - 1 + pad)


# ============================================================ S1 study offsets; inputs used by the level learner
def s1_hist(fig, spec):
    ax = fig.add_subplot(spec)
    o = pd.read_csv(RES / "study_offsets.csv").offset.values
    ax.hist(o, bins=28, color=C["heldout"], ec=INK, lw=EC)
    ax.axvline(0, **REF)
    ax.set_ylim(0, 42)
    ax.set_xlim(-2.6, 2.6)
    ax.set_xticks([-2, -1, 0, 1, 2])
    lo, hi = np.exp(np.percentile(o, [16, 84]))
    ax.text(0.02, 0.99, f"s.d. = {o.std(ddof=1):.2f}\n16–84% range\n×{lo:.2f} to ×{hi:.2f}", transform=ax.transAxes, va="top")
    finish(ax, "Study offset (ln E)", "Number of studies", ny=4)


def s1_coef(fig, spec):
    ax = fig.add_subplot(spec)
    M = pd.read_csv(RES / "study_offsets_model.csv")
    M.columns = ["term", "coef", "p", "R2"]
    lab = {"C(lang)[T.English]": "English-language paper", "C(decade)[T.1990]": "1990s", "C(decade)[T.2000]": "2000s",
           "C(decade)[T.2010]": "2010s and later", "C(crop)[T.Rice]": "Rice", "C(crop)[T.Wheat]": "Wheat", "np.log(rep)": "ln(replicates)"}
    M = M[M.term.isin(list(lab))].set_index("term").loc[list(lab)[::-1]]
    se = (np.abs(M.coef) / norm.isf(M.p / 2)).values
    ax.errorbar(M.coef, range(len(M)), xerr=1.96 * se, fmt="none", ecolor=INK, **ERR)
    dot(ax, M.coef, range(len(M)), C["heldout"])
    ax.axvline(0, **ZERO)
    rows(ax, [lab[t] for t in M.index])
    finish(ax, "Coefficient on offset", nx=5)


def s1_shap(fig, spec):
    ax = fig.add_subplot(spec)
    D = pd.read_csv(RES / "shap_lightgbm_families.csv")
    D.columns = ["f", "v"]
    D = D.sort_values("v")
    lab = {"Nrate": "N rate", "Tem": "Air temperature", "Water": "Water input", "Clay": "Clay content", "TN": "Total N",
           "BD": "Bulk density", "pH": "Soil pH", "Split": "Split application"}
    managed = {"Nrate", "Fertilizer type", "Placement", "Split", "Tillage"}
    ax.barh(range(len(D)), D.v, color=[C["exact"] if f in managed else PAL[6] for f in D.f], ec=INK, lw=EC, height=0.7)
    rows(ax, [lab.get(f, f) for f in D.f])
    finish(ax, "Mean |SHAP| (ln E)", nx=5)
    ax.legend(handles=[swatch(C["exact"], "Management"), swatch(PAL[6], "Site")], loc="lower right")


# ============================================================ S2 replication of the published forest
def s2_settings(fig, spec):
    ax = fig.add_subplot(spec)
    R = pd.read_csv(RES / "robust_rf_settings.csv").set_index(["setting", "weight"]).recovery * 100
    sets = ["main", "published settings", "published settings, outliers removed"]
    x = np.arange(3)
    for d, w, lab, col in ((-0.19, "pair", "Pair weighted", C["xu_rf"]), (0.19, "study", "Study weighted", PAL[5])):
        v = [R[(s, w)] for s in sets]
        ax.bar(x + d, v, width=0.38, color=col, ec=INK, lw=EC, label=lab)
        bar_values(ax, x + d, v, 0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["Tuned\n(this study)", "Published\nsettings", "Published,\nno outliers"])
    ax.set_ylim(0, 40)
    finish(ax, None, "Effect recovery (%)", ny=4)
    above(ax, 2)


def s2_folds(fig, spec):
    ax = fig.add_subplot(spec)
    R = pd.read_csv(RES / "robust_same_pairs.csv").set_index("folds").recovery_mean_of_repeats
    ins = pd.read_csv(RES / "xu_rf_replication_best_params.csv", index_col=0).iloc[:, 0].astype(float)["insample_effect_recovery"]
    v = np.array([ins, R["random folds"], R["study-held-out folds, same pairs"], R["study-held-out folds, all pairs"]]) * 100
    ax.bar(range(4), v, color=[PAL[6], C["random_cv"], C["heldout"], C["heldout"]], ec=INK, lw=EC, width=0.62)
    bar_values(ax, range(4), v, 1.8)
    ax.axhline(100, **REF)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["In\nsample", "Random\nfolds", "Withheld,\nsame pairs", "Withheld,\nall pairs"])
    ax.set_ylim(0, 110)
    finish(ax, None, "Effect recovery (%)", ny=5)


def s2_combination(fig, spec):
    ax = fig.add_subplot(spec)
    P = pd.read_csv(RES / "robust_published_combination.csv").set_index("crop").loc[CROPS] * 1.0
    x = np.arange(3)
    for d, c, lab, col in ((-0.14, "published_reduction", "Published model", C["observed"]), (0.14, "rf_reduction", "Replicated RF", C["xu_rf"])):
        ax.bar(x + d, P[c] * 100, width=0.28, color=col, ec=INK, lw=EC, label=lab)
        bar_values(ax, x + d, P[c] * 100, 1.3)
    ax.set_xticks(x)
    ax.set_xticklabels(CROPS)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 85)
    finish(ax, None, "Emission-factor cut (%)", ny=4)
    ax.legend(loc="upper right")


# ============================================================ S3 recovery under other weightings
EST = [("Replicated RF (grouped)", "Replicated RF", "xu_rf"), ("RF", "Standard RF", "xu_rf"), ("XGBoost", "XGBoost", "boost"),
       ("LightGBM", "LightGBM", "boost"), ("Linear DML", "Linear DML", "dml"), ("Causal forest", "Causal-forest DML", "dml"),
       ("EXACT (network)", "EXACT (network)", "exact"), ("EXACT (paired)", "EXACT (paired)", "exact")]


def s3_weighting(variant, title, show):
    def f(fig, spec, show=show):
        ax = fig.add_subplot(spec)
        R = pd.read_csv(RES / "robust_recovery.csv")
        R = R[R.variant == variant].set_index("estimator")
        for i, (k, lab, role) in enumerate(EST):
            r = R.loc[k, ["lo", "hi", "recovery"]] * 100
            ax.plot([r.lo, r.hi], [i, i], color=INK, lw=0.7, zorder=1)
            dot(ax, r.recovery, i, C[role], MARK.get(lab, "o"), 24)
            at_right(ax, i, f"{r.recovery:.0f}")
        ax.axvline(100, **REF)
        rows(ax, [e[1] for e in EST], show)
        heading(ax, title, show)
        ax.set_xlim(0, 138)
        finish(ax, "Effect recovery (%)", nx=4)
    return f


def s3_leave_out(fig, spec, show=False):
    ax = fig.add_subplot(spec)
    R = pd.read_csv(RES / "robust_leave_one_practice.csv").set_index("estimator")
    F = pd.read_csv(RES / "robust_recovery.csv").query("variant == 'pair'").set_index("estimator").recovery
    for i, (k, _, role) in enumerate(EST):
        lo, hi = R.loc[k, "min"] * 100, R.loc[k, "max"] * 100
        ax.barh(i, hi - lo, left=lo, height=0.42, color=C[role], ec=INK, lw=EC, zorder=1)
        dot(ax, F[k] * 100, i, "white", s=16)
    ax.axvline(100, **REF)
    rows(ax, [e[1] for e in EST], show)
    heading(ax, "One practice left out", show)
    ax.set_xlim(-10, 110)
    finish(ax, "Recovery range (%)", nx=5)


# ============================================================ S4 overlap and causal estimators
def s4_overlap(fig, spec):
    ax = fig.add_subplot(spec)
    F = pd.read_csv(RES / "fair_dml_full_data.csv").set_index("treatment").loc[ORDER].sort_values("trimmed_share")
    v = F.trimmed_share.values * 100
    ax.barh(range(len(F)), v, color=C["dml"], ec=INK, lw=EC, height=0.68)
    for i, q in enumerate(v):
        at_right(ax, i, f"{q:.0f}%")
    rows(ax, [PRACT[t] for t in F.index])
    ax.set_xlim(0, 101)
    ax.set_xticks([0, 25, 50, 75, 100])
    finish(ax, "Observations outside overlap (%)")


def _recovery(d, obs, pred):
    vals = []
    for _, q in d.dropna(subset=[pred]).groupby("seed"):
        m = q.groupby("treatment")[[obs, pred]].mean()
        vals.append(float((m[pred] * m[obs]).sum() / (m[obs] ** 2).sum()))
    return np.mean(vals)


def s4_dml(fig, spec):
    ax = fig.add_subplot(spec)
    T = pd.read_csv(RES / "fair_dml_oos_summary.csv").set_index("model")
    G = pd.read_csv(RES / "contrast_graph_oos_pairs.csv")
    names = [("Linear DML", "PLR-DML"), ("AIPW (DR)", "AIPW-DR"), ("Causal forest", "R-forest"), ("Mundlak linear", "Mundlak-PLR-DML"),
             ("Mundlak AIPW", "Mundlak-AIPW-DR"), ("Mundlak forest", "Mundlak-R-forest")]
    vals = [(lab, T.loc[k, "effect_recovery"], T.loc[k, "pair_r"], C["dml"], "o") for lab, k in names]
    vals.append(("EXACT (paired)", _recovery(G, "obs", "anchor"), np.mean([np.corrcoef(q.obs, q.anchor)[0, 1] for _, q in G.groupby("seed")]), C["exact"], "h"))
    vals = vals[::-1]
    for i, (_, rec, r, col, mk) in enumerate(vals):
        ax.plot([r, rec], [i, i], color=MUTED, lw=0.7, zorder=1)
        dot(ax, rec, i, col, mk, 24)
        dot(ax, r, i, "white", "s", 17)
    ax.axvline(1, **REF)
    rows(ax, [v[0] for v in vals])
    ax.set_xlim(0, 1.45)
    ax.set_xticks([0, 0.4, 0.8, 1.2])
    finish(ax, "Score in withheld studies")
    above(ax, 2, x=0.4, handles=[key("o", C["dml"], "Effect recovery"), key("s", "white", "Pair correlation", 4.2)])


# ============================================================ S5 study weighting and replication
def s5_weights(fig, spec):
    ax = fig.add_subplot(spec)
    R = pd.read_csv(RES / "robust_small_study.csv").set_index("treatment").loc[ORDER[::-1]]
    y = np.arange(len(R))
    for c, lab, mk, col, d in (("equal_weight", "Equal study weights", "o", C["exact"], 0.22), ("replicate_weight", "Replicate weights", "s", PAL[6], 0),
                               ("median", "Median study", "D", PAL[2], -0.22)):
        dot(ax, R[c], y + d, col, mk, 15, label=lab)
    ax.axvline(0, **ZERO)
    rows(ax, [f"{PRACT[t]} ({int(n)})" for t, n in R.studies.items()])
    finish(ax, "Effect on ln E", nx=5)
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.0), ncol=3, columnspacing=0.7, handletextpad=0.1)


def s5_slope(fig, spec, show=False):
    ax = fig.add_subplot(spec)
    R = pd.read_csv(RES / "robust_small_study.csv").set_index("treatment").loc[ORDER[::-1]]
    y = np.arange(len(R))
    ax.errorbar(R.slope, y, xerr=[R.slope - R.slope_lo, R.slope_hi - R.slope], fmt="none", ecolor=INK, **ERR)
    dot(ax, R.slope, y, C["exact"])
    ax.axvline(0, **ZERO)
    rows(ax, [f"{PRACT[t]} ({int(n)})" for t, n in R.studies.items()], show)
    ax.set_xticks([-4, 0, 4, 8])
    finish(ax, "Slope on 1/√replicates")


# ============================================================ S6 additivity
def s6_elasticity(fig, spec):
    ax = fig.add_subplot(spec)
    R = pd.read_csv(RES / "additivity_N_elasticity_by_practice.csv")
    sty = [("Manure", "Manure", "o", PAL[2]), ("CRF", "Controlled release", "s", PAL[4]), ("UI", "Urease inhibitor", "D", PAL[0]),
           ("NI", "Nitrification inhibitor", "^", PAL[6]), ("DI", "Double inhibitor", "v", PAL[7]), ("DPM", "Deep placement", "h", PAL[1]),
           ("Mix", "Mixed placement", "P", PAL[5])]
    for p, lab, mk, col in sty:
        q = R[R.practice == p]
        dot(ax, q.b_control, q.b_practice, col, mk, 22, label=lab)
    x, y = (-0.1, 4.0), (-2.5, 6.3)
    assert R.b_control.between(*x).all() and R.b_practice.between(*y).all()
    ax.plot(x, x, zorder=1, **REF)
    ax.set_xlim(x)
    ax.set_ylim(y)
    ax.set_yticks([-2, 0, 2, 4, 6])
    finish(ax, "Elasticity without the practice", "Elasticity with the practice", nx=5)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), labelspacing=0.55, handletextpad=0.2)


def s6_joint(fig, spec):
    ax = fig.add_subplot(spec)
    F = pd.read_csv(RES / "additivity_factorial.csv").set_index(["A", "B"])
    lab = {("Fert:Manure", "Place:DPM"): "Manure × deep placement", ("Fert:DI", "SplitBin:1"): "Double inhibitor × split",
           ("Fert:NI", "SplitBin:1"): "Nitrification inhibitor × split", ("Fert:UI", "SplitBin:1"): "Urease inhibitor × split",
           ("Place:DPM", "SplitBin:1"): "Deep placement × split", ("Fert:UI", "Till:NT"): "Urease inhibitor × no-till",
           ("Place:Mix", "Till:NT"): "Mixed placement × no-till"}
    F = F.loc[list(lab)[::-1]]
    for i, r in enumerate(F.itertuples()):
        ax.plot([r.eAB_additive, r.eAB_obs], [i, i], color=MUTED, lw=0.7, zorder=1)
        dot(ax, r.eAB_additive, i, C["exact"], "h", 24)
        dot(ax, r.eAB_obs, i, C["observed"])
    ax.axvline(0, **ZERO)
    rows(ax, [f"{lab[k]} ({int(b)})" for k, b in F.blocks.items()])
    ax.set_xlim(-1.0, 0.4)
    finish(ax, "Joint effect on ln E", nx=7)
    above(ax, 2, handles=[key("o", C["observed"], "Observed"), key("h", C["exact"], "Sum of single effects", 5)])


# ============================================================ S7 effects by crop
def s7_crop(crop, show):
    def f(fig, spec, show=show):
        ax = fig.add_subplot(spec)
        R = pd.read_csv(RES / "robust_by_crop.csv")
        R = R[(R.regime == "grouped") & (R.crop == crop)].set_index("treatment")
        for i, t in enumerate(ORDER[::-1]):
            if t not in R.index:
                ax.text(-0.6, i, "no pairs", ha="center", va="center")
                continue
            r = R.loc[t]
            ax.plot([r.obs, r.rf], [i, i], color=MUTED, lw=0.7, zorder=1)
            dot(ax, r.obs, i, C["observed"])
            dot(ax, r.rf, i, C["xu_rf"], "s", 17)
            at_right(ax, i, f"{int(r.studies)}")
        ax.axvline(0, **ZERO)
        rows(ax, [PRACT[t] for t in ORDER[::-1]], show)
        ax.set_xlim(-1.25, 0.75)
        ax.set_xticks([-1, -0.5, 0, 0.5])
        finish(ax, "Effect on ln E")
        heading(ax, crop, show, up=13)
        if show:
            ax.legend(handles=[key("o", C["observed"], "Experiment"), key("s", C["xu_rf"], "Replicated RF", 4.2)], loc="lower right",
                      bbox_to_anchor=(1.02, 1.0), ncol=2)
    return f


def s7_share(fig, spec):
    ax = fig.add_subplot(spec)
    R = pd.read_csv(RES / "emission_scale_withheld.csv").set_index(["scope", "estimator"])
    ser = [("Replicated RF", C["xu_rf"], None, "Replicated RF"), ("LightGBM", C["boost"], None, "LightGBM"),
           ("EXACT, crop-specific, emission scale", C["exact"], None, "EXACT, emission scale"),
           ("EXACT, crop-specific, mean log ratios", C["exact"], "////", "EXACT, mean log ratios")]
    top = 0
    for j, (e, col, hatch, lab) in enumerate(ser):
        for i, c in enumerate(("all crops", "rice", "wheat", "maize")):
            r = R.loc[(f"Scenario practices, {c}", e), ["ratio", "lo", "hi"]].astype(float) * 100
            x = i + (j - 1.5) * 0.21
            ax.bar(x, r.ratio, width=0.21, color=col, ec=INK, lw=EC, hatch=hatch, label=lab if i == 0 else None)
            ax.errorbar(x, r.ratio, yerr=[[r.ratio - r.lo], [r.hi - r.ratio]], fmt="none", ecolor=INK, **ERR)
            ax.text(x, 5, f"{r.ratio:.0f}", ha="center", va="bottom", zorder=5, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
            top = max(top, r.hi)
    ax.axhline(100, **REF)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["All crops", "Rice", "Wheat", "Maize"])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 230)
    assert top < 230
    finish(ax, None, "Predicted share of the\nmeasured reduction (%)", ny=5)
    above(ax, 4)


# ============================================================ S8 sensitivity of the global scenario
TG, GG = "Abatement missed (Tg N yr$^{−1}$)", "Abatement missed (Gg N yr$^{−1}$)"


def s8_share(fig, spec):
    ax = fig.add_subplot(spec)
    A = pd.read_csv(RES / "robust_adoption_share.csv")
    ax.fill_between(A.share * 100, A.lo, A.hi, color=C["exact"], alpha=0.3, lw=0)
    ax.plot(A.share * 100, A.missed, "-h", color=C["exact"], mec=INK, mew=EC, ms=5, lw=1.4)
    for s in (0.5, 1.0):
        r = A.iloc[(A.share - s).abs().argmin()]
        ax.text(r.share * 100 - 2, r.missed + 0.05, f"{r.missed:.2f}", ha="right")
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 1.4)
    finish(ax, "Emission from broadcast urea (%)", TG, nx=5, ny=5)


def s8_scaling(fig, spec):
    ax = fig.add_subplot(spec)
    T = pd.read_csv(RES / "fig_area_totals.csv").set_index("crop").loc[CROPS]
    raw = T.missed_TgPub * T.base_Tg / T.base_TgPub
    sets = [("Crop totals\nmatched", T.missed_TgPub), ("Uniform\nscaling", raw * 4.3 / T.base_Tg.sum()), ("Unscaled", raw)]
    for i, (_, d) in enumerate(sets):
        b = 0
        for c in CROPS:
            ax.bar(i, d[c], bottom=b, color=C[c], ec=INK, lw=EC, width=0.6, label=c if i == 0 else None)
            b += d[c]
        ax.text(i, b + 0.02, f"{b:.2f}", ha="center", va="bottom")
    ax.set_xticks(range(3))
    ax.set_xticklabels([s[0] for s in sets])
    ax.set_ylim(0, 1.6)
    finish(ax, None, TG, ny=5)
    ax.legend(loc="upper left")


def _crop_bars(ax, V):
    left = np.zeros(len(V))
    for c in CROPS:
        ax.barh(range(len(V)), V[c], left=left, color=C[c], ec=INK, lw=EC, height=0.66, label=c)
        left += V[c].values
    return left


def s8_variants(fig, spec):
    ax = fig.add_subplot(spec)
    lab = {"Main analysis": "Main analysis", "Mean log ratios": "Mean log ratios", "Equal weight per field plot": "Equal plot weights",
           "One effect for all crops": "One effect, all crops", "Direct comparisons only": "Direct comparisons only",
           "Equal weight per EEF type": "Equal EEF weights", "Controlled release only": "Controlled release only",
           "Input swap with LightGBM": "LightGBM swap", "Input swap with standard RF": "Standard RF swap"}
    V = pd.read_csv(RES / "scenario_variants.csv").pivot_table(index="variant", columns="crop", values="missed_Tg", sort=False).loc[list(lab)[::-1]]
    v = _crop_bars(ax, V)
    Q = pd.read_csv(RES / "scenario_variants_ci.csv").query("crop == 'Total'").set_index("variant").loc[V.index]
    ax.errorbar(v, range(len(V)), xerr=[v - Q.lo.values, Q.hi.values - v], fmt="none", ecolor=INK, **ERR)
    for i, q in enumerate(v):
        at_right(ax, i, f"{q:.2f}")
    rows(ax, [lab[k] for k in V.index])
    ax.set_xlim(0, 1.7)
    ax.set_xticks([0, 0.4, 0.8, 1.2, 1.6])
    finish(ax, TG)
    above(ax, 3)


def s8_continent(fig, spec):
    ax = fig.add_subplot(spec)
    K = pd.read_csv(RES / "fig_area_continent.csv").pivot_table(index="continent", columns="crop", values="missed_Gg_pub", aggfunc="sum").fillna(0)
    K = K.loc[K.sum(axis=1).sort_values().index]
    K = K[K.sum(axis=1) > 1]
    v = _crop_bars(ax, K)
    for i, q in enumerate(v):
        ax.text(q + 4, i, f"{q:.0f}", va="center")
    rows(ax, list(K.index))
    ax.set_xlim(0, 435)
    finish(ax, GG, nx=5)
    ax.legend(loc="lower right")


# ============================================================ S9 lead of rice in the optimum
def _lead(choice, est):
    B = pd.read_csv(RES / "optimal_potential_boot.csv")
    B = B[(B.choice_set == choice) & (B.estimator == est)].pivot(index="draw", columns="crop", values="potential") * 100
    return B.Rice - (B.Wheat + B.Maize) / 2


def s9_lead(choice, title, show):
    def f(fig, spec, show=show):
        ax = fig.add_subplot(spec)
        a, b = _lead(choice, "Xu-style RF"), _lead(choice, "EXACT")
        x = np.linspace(-30, 45, 300)
        for y0, v, col in ((2, a, C["xu_rf"]), (1, b, C["exact"]), (0, a - b, PAL[6])):
            d = gaussian_kde(v)(x)
            ax.fill_between(x, y0, y0 + 0.62 * d / d.max(), color=col, ec=INK, lw=EC, alpha=0.85)
            q = np.percentile(v, [2.5, 50, 97.5])
            ax.plot(q[[0, 2]], [y0 - 0.08] * 2, color=INK, lw=1.0)
            dot(ax, q[1], y0 - 0.08, "white", s=14, zorder=4)
            ax.text(45, y0 + 0.66, f"{q[1]:.1f} [{q[0]:.1f}, {q[2]:.1f}]".replace("-", "−"), ha="right", va="center")
        ax.axvline(0, **REF)
        ax.set_yticks([0.25, 1.25, 2.25])
        ax.set_yticklabels(["Forest minus\nEXACT", "EXACT", "Replicated\nRF"] if show else [])
        ax.set_xlim(-30, 45)
        ax.set_ylim(-0.2, 2.85)
        ax.set_xticks([-20, 0, 20, 40])
        heading(ax, title, show)
        finish(ax, "Rice lead (percentage points)")
    return f


# ============================================================ S10 siting of additional trials
def s10_sites(fig, spec):
    ax = fig.add_subplot(spec)
    D = pd.read_csv(RES / "fig_sites.csv")
    cov, ex, gr = (D[f"{k}_DeepPlace"].astype(bool) for k in ("covered", "exp", "greedy"))
    dot(ax, D.Tem[~cov], D.Water[~cov], PAL[5], s=8, lw=0.3)
    dot(ax, D.Tem[cov], D.Water[cov], C["observed"], s=8, lw=0.3)
    ax.scatter(D.Tem[ex], D.Water[ex], s=20, marker="+", color=INK, lw=0.9, zorder=4)
    dot(ax, D.Tem[gr], D.Water[gr], "white", "*", 58, zorder=5, lw=0.7)
    ax.set_xlim(-6, 37)
    ax.set_ylim(-90, 3000)
    ax.set_yticks([0, 1000, 2000, 3000])
    ax.set_yticklabels(["0", "1,000", "2,000", "3,000"])
    finish(ax, "Mean air temperature (°C)", "Water input (mm)")
    ax.legend(handles=[key("o", PAL[5], "Not covered", 3.6), key("o", C["observed"], "Covered", 3.6),
                       Line2D([], [], marker="+", ls="", color=INK, mew=0.9, ms=4.6, label="Deep-placement trial"),
                       key("*", "white", "Top-20 new trials", 7.5)], loc="upper left", labelspacing=0.45)


def s10_curve(fig, spec):
    ax = fig.add_subplot(spec)
    Q = pd.read_csv(RES / "fig_trial_coverage.csv").query("practice == 'DeepPlace'")
    base = Q[Q.strategy == "Current"].coverage.iloc[0] * 100
    line = lambda q, c="coverage": (np.r_[0, q.k], np.r_[base, q[c] * 100])
    r, e, g = (Q[Q.strategy == s] for s in ("Random", "Highest emission first", "Greedy coverage"))
    ax.fill_between(line(r)[0], line(r, "lo")[1], line(r, "hi")[1], color=C["boost"], alpha=0.3, lw=0)
    ax.plot(*line(g), color=C["exact"], lw=1.6, label="Chosen for coverage")
    ax.plot(*line(r), color=C["boost"], lw=1.4, label="Random (95% range)")
    ax.plot(*line(e), color=C["xu_rf"], lw=1.4, ls="--", label="Highest emitters first")
    v20 = g[g.k == 20].coverage.iloc[0] * 100
    dot(ax, 20, v20, C["exact"], s=24, zorder=4)
    ax.text(20, v20 + 3, f"{v20:.0f}%", ha="center", va="bottom")
    ax.text(0.4, base - 3, f"now {base:.0f}%", va="top")
    ax.set_xlim(0, 30.2)
    ax.set_ylim(20, 95)
    ax.set_xticks([0, 10, 20, 30])
    finish(ax, "New deep-placement trials", "Sites covered (%)", ny=4)
    ax.legend(loc="lower right", handlelength=1.8)


def s10_radius(practice):
    def f(fig, spec):
        ax = fig.add_subplot(spec)
        R = pd.read_csv(RES / "robust_siting_radius.csv")
        R = R[R.practice == practice]
        for c, lab, col, mk in (("greedy20", "20 new, for coverage", C["exact"], "h"), ("random20", "20 new, at random", C["boost"], "D"),
                                ("now", "Existing trials", C["observed"], "o")):
            ax.plot(R.radius, R[c] * 100, "-" + mk, color=col, mec=INK, mew=EC, ms=4.6, lw=1.3, label=lab)
        ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5])
        ax.set_xticklabels(["0.5", "0.75", "1.0", "1.25", "1.5"])
        ax.set_ylim(0, 105)
        heading(ax, PRACT[practice])
        finish(ax, "Coverage radius (s.d.)", "Sites covered (%)", ny=5)
        ax.legend(loc="lower right", handlelength=1.4, bbox_to_anchor=(1.02, 0.0))
    return f


# ============================================================ S11 learner benchmark
def _bench():
    B = pd.read_csv(RES / "benchmark_20models_summary.csv")
    g = B[B.regime == "grouped"].set_index("model").sort_values("R2_log_mean")
    return g, B[B.regime == "random"].set_index("model").loc[g.index]


def s11_log(fig, spec):
    ax = fig.add_subplot(spec)
    g, _ = _bench()
    y = np.arange(len(g))
    ax.hlines(y, g.R2_log_mean, g.train_R2_log_mean.fillna(g.R2_log_mean), color=MUTED, lw=0.7, zorder=1)
    dot(ax, g.R2_log_mean, y, C["heldout"], label="Withheld studies")
    dot(ax, g.train_R2_log_mean, y, PAL[6], label="Training data")
    ax.axvline(0, **ZERO)
    rows(ax, list(g.index))
    ax.set_xlim(-0.25, 1.05)
    finish(ax, "R$^{2}$ (ln emission)", nx=5)
    above(ax, 2, x=0.4)


def s11_raw(fig, spec, show=False):
    ax = fig.add_subplot(spec)
    g, r = _bench()
    y, lo = np.arange(len(g)), -1.0
    out = (g.R2_raw_mean < lo).values
    v = np.clip(g.R2_raw_mean.values, lo, None)
    ax.hlines(y, v, r.R2_raw_mean, color=MUTED, lw=0.7, zorder=1)
    dot(ax, v[~out], y[~out], C["heldout"], label="Withheld studies")
    dot(ax, v[out], y[out], C["heldout"], "<", 24)
    for i in np.flatnonzero(out):
        ax.text(lo + 0.09, i, f"{g.R2_raw_mean.iloc[i]:.1f}".replace("-", "−"), va="center", bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
    dot(ax, r.R2_raw_mean, y, C["random_cv"], label="Random folds")
    ax.axvline(0, **ZERO)
    rows(ax, list(g.index), show)
    ax.set_xlim(-1.1, 1.0)
    finish(ax, "R$^{2}$ (emission)", nx=5)
    above(ax, 2)


def s11_stack(fig, spec):
    ax = fig.add_subplot(spec)
    D = pd.read_csv(RES / "stack_weights_grouped.csv").drop(columns="intercept")
    D = D.loc[:, D.sum() > 0]
    D = D.div(D.sum(axis=1), axis=0)
    cols = {"RF": PAL[0], "ET": PAL[5], "XGBoost": PAL[1], "LightGBM": PAL[3], "CatBoost": PAL[4], "KRR": PAL[6], "MLP": PAL[2]}
    b, x = np.zeros(len(D)), np.arange(len(D))
    for m in D.columns:
        ax.bar(x, D[m], bottom=b, color=cols[m], ec=INK, lw=EC, width=0.72, label=m)
        b += D[m].values
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{i + 1}" for i in x])
    ax.set_xlim(-0.55, len(D) - 0.45)
    ax.set_ylim(0, 1)
    finish(ax, "Fold of withheld studies", "Stacking weight")
    ax.set_yticks([0, 0.5, 1.0])
    above(ax, 7)


# ============================================================ S12 response to nitrogen rate
def s12_elasticity(fig, spec):
    from pairs import build_dose_series
    ax = fig.add_subplot(spec)
    D = build_dose_series(load_data())
    slope = D.groupby("series")[["logN", "logE"]].apply(lambda g: np.polyfit(g.logN, g.logE, 1)[0])
    crop_of = D.groupby("series").Crop.first()
    P = pd.read_csv(RES / "fig_crop_potentials.csv").query("dim == 'logN'").set_index("crop")
    lo, hi = -1.6, 3.6
    rng = np.random.default_rng(3)
    for i, crop in enumerate(CROPS):
        every = slope[crop_of == crop].values.astype(float)
        v = every[(every > lo + 0.2) & (every < hi - 0.2)]
        t = np.linspace(v.min(), v.max(), 200)
        d = gaussian_kde(v, bw_method=0.35)(t)
        ax.fill_betweenx(t, i, i + 0.4 * d / d.max(), color=C[crop], ec=INK, lw=EC, alpha=0.75)
        dot(ax, i - 0.2 + rng.uniform(-0.08, 0.08, len(v)), v, C[crop], s=6, lw=0.3)
        for q, edge, mk in ((every[every <= lo + 0.2], lo + 0.22, "v"), (every[every >= hi - 0.2], hi - 0.2, "^")):
            if len(q):  # series beyond the axis
                assert np.ptp(q) < 0.05
                dot(ax, i - 0.2, edge, C[crop], mk, 18)
                ax.text(i - 0.1, edge, f"{q.mean():.1f}".replace("-", "−") + (f" (n = {len(q)})" if len(q) > 1 else ""), va="center")
        r = P.loc[crop]
        ax.errorbar(i + 0.09, r.beta, yerr=[[r.beta - r.lo], [r.hi - r.beta]], fmt="h", color=C["exact"], mec=INK, mew=EC, ms=5.4, ecolor=INK, zorder=5, **ERR)
        ax.text(i + 0.17, r.beta, f"{r.beta:.2f}", va="center", ha="left", zorder=6, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax.axhline(1, zorder=1, **REF)
    ax.axhline(0.67, zorder=1, **RF_LINE)
    ax.set_xticks(range(3))
    ax.set_xticklabels(CROPS)
    ax.set_xlim(-0.42, 2.5)
    ax.set_ylim(lo, hi)
    ax.set_yticks([-1, 0, 1, 2, 3])
    finish(ax, None, "N-rate elasticity of NH$_{3}$")
    ax.legend(handles=[key("h", C["exact"], "EXACT (95% CI)", 5.4), key("o", "white", "Dose series", 3.2), Line2D([], [], label="Proportional (1)", **REF),
                       Line2D([], [], label="RF-implied (0.67)", **RF_LINE)], loc="lower center", ncol=2, bbox_to_anchor=(0.47, 1.0), handlelength=1.8)


def s12_response(fig, spec):
    ax = fig.add_subplot(spec)
    P = pd.read_csv(RES / "fig_crop_potentials.csv").query("dim == 'logN'").set_index("crop")
    r = np.linspace(0, 0.4, 60)
    cut = lambda b: (1 - (1 - r) ** b) * 100
    ax.plot(r * 100, r * 100, **REF)
    ax.plot(r * 100, cut(0.67), **RF_LINE)
    leg = []
    for crop, mk in (("Rice", "o"), ("Wheat", "s"), ("Maize", "D")):
        q = P.loc[crop]
        ax.fill_between(r * 100, cut(q.lo), cut(q.hi), color=C[crop], alpha=0.35, lw=0)
        ax.plot(r * 100, cut(q.beta), color=C[crop], lw=1.6)
        ax.plot(40, cut(q.beta)[-1], mk, color=C[crop], mec=INK, mew=EC, ms=4.6, clip_on=False, zorder=5)
        ax.text(42, cut(q.beta)[-1], f"{cut(q.beta)[-1]:.0f}%", va="center")
        leg.append(Line2D([], [], color=C[crop], lw=1.6, marker=mk, mec=INK, mew=EC, ms=4.4, label=crop))
    ax.set_xlim(0, 40.5)
    ax.set_ylim(0, 55)
    ax.set_xticks([0, 10, 20, 30, 40])
    finish(ax, "N-rate reduction (%)", "NH$_{3}$ cut (%)", ny=5)
    ax.legend(handles=leg + [Line2D([], [], label="Proportional", **REF), Line2D([], [], label="RF-implied", **RF_LINE)], loc="upper left", handlelength=1.8)


def alone(builder, w):
    """Options of a panel that shares the row labels of its neighbour: labels are drawn when it stands alone."""
    return {"alone": lambda f, s: builder(f, s, True), "alone_w": w}


FIGS = {
    "FigS01": ("offsets_attribution", 118, [("a", s1_hist, (0, 0, 62, 53)), ("b", s1_coef, (66, 0, 80, 53), {"drop": 3}), ("c", s1_shap, (0, 57, W, 61))], [("a", "b")]),
    "FigS02": ("forest_replication", 102, [("a", s2_settings, (0, 0, 66, 52)), ("b", s2_folds, (70, 0, 76, 52)), ("c", s2_combination, (0, 56, W, 46))], [("a", "b")]),
    "FigS03": ("recovery_robustness", 110, [
        ("a", s3_weighting("pair_noNT", "Pair weights, without no-till", True), (0, 0, 84, 53)),
        ("b", s3_weighting("study", "Study weights", False), (88, 0, 58, 53), alone(s3_weighting("study", "Study weights", False), 84)),
        ("c", s3_weighting("study_noNT", "Study weights, without no-till", True), (0, 57, 84, 53)), ("d", s3_leave_out, (88, 57, 58, 53), alone(s3_leave_out, 84))], [("a", "b"), ("c", "d")]),
    "FigS04": ("overlap_and_causal_estimators", 60, [("a", s4_overlap, (0, 0, 73, 60)), ("b", s4_dml, (77, 0, 69, 60))], [("a", "b")]),
    "FigS05": ("small_study_check", 66, [("a", s5_weights, (0, 0, 91, 66), {"drop": 1}), ("b", s5_slope, (95, 0, 51, 66), alone(s5_slope, 86))], [("a", "b")]),
    "FigS06": ("additivity", 116, [("a", s6_elasticity, (0, 0, W, 64)), ("b", s6_joint, (0, 68, W, 48))], []),
    "FigS07": ("effects_by_crop", 122, [
        ("a", s7_crop("Rice", True), (0, 0, 64, 62)), ("b", s7_crop("Wheat", False), (67, 0, 38, 62), alone(s7_crop("Wheat", False), 64)),
        ("c", s7_crop("Maize", False), (108, 0, 38, 62), alone(s7_crop("Maize", False), 64)), ("d", s7_share, (0, 66, W, 56), {"drop": 1})], [("a", "b", "c")]),
    "FigS08": ("global_sensitivity", 152, [("a", s8_share, (0, 0, 71, 52)), ("b", s8_scaling, (75, 0, 71, 52)), ("c", s8_variants, (0, 56, W, 54)),
                                           ("d", s8_continent, (0, 114, W, 38))], [("a", "b")]),
    "FigS09": ("crop_ranking", 66, [("a", s9_lead("core36", "36 combinations", True), (0, 0, 81, 66)),
                                    ("b", s9_lead("all60", "60 combinations", False), (85, 0, 61, 66), alone(s9_lead("all60", "60 combinations", False), 81))], [("a", "b")]),
    "FigS10": ("trial_siting", 164, [("a", s10_sites, (0, 0, W, 60)), ("b", s10_curve, (0, 64, W, 46)), ("c", s10_radius("DeepPlace"), (0, 114, 71, 50)),
                                     ("d", s10_radius("UI"), (75, 114, 71, 50))], [("c", "d")]),
    "FigS11": ("learner_benchmark", 144, [("a", s11_log, (0, 0, 80, 92)), ("b", s11_raw, (84, 0, 62, 92), alone(s11_raw, 80)), ("c", s11_stack, (0, 96, W, 48))], [("a", "b")]),
    "FigS12": ("nitrogen_rate", 68, [("a", s12_elasticity, (0, 0, 83, 68)), ("b", s12_response, (87, 0, 59, 68))], [("a", "b")]),
}

if __name__ == "__main__":
    for k in sys.argv[1:] or list(FIGS):
        stem, height, panels, align = FIGS[k]
        print(k, "->", compose(k, stem, height, panels, align).name)
