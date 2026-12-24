"""Collect the numerical results behind the figures in one workbook (Tables S1-S12). Run from scripts/."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side

from common import RESULTS as R

NAME = {"UI": "Urease inhibitor", "DeepPlace": "Deep placement", "MixPlace": "Mixed placement", "DI": "Double inhibitor",
        "CRF": "Controlled-release fertilizer", "Manure": "Manure", "NI": "Nitrification inhibitor",
        "Split": "Split application", "NoTill": "No-till"}
ORDER = list(NAME)
REF = {"DeepPlace": "Surface broadcast", "MixPlace": "Surface broadcast", "Split": "Single application", "NoTill": "Conventional tillage"}
CROPS = ["Rice", "Wheat", "Maize"]
pct = lambda x: (np.exp(x) - 1) * 100


def sm(df, obs, pred):
    return df.groupby(["treatment", "study"])[[obs, pred]].mean().groupby("treatment").mean()[pred]


def t1():
    m = pd.read_csv(R / "fig_experiment_means.csv").set_index("treatment")
    X = pd.read_csv(R / "xu_rf_replication_pair_effects.csv").query("regime == 'grouped'")
    B = pd.read_csv(R / "contrast_bench_pairs.csv")
    G = pd.read_csv(R / "contrast_graph_oos_pairs.csv")
    D = pd.read_csv(R / "fair_dml_oos_pairs.csv")
    cols = {"Replicated RF": sm(X, "lnRR", "pred_swap"), "Standard RF": sm(B[B.model == "RF"], "obs", "pred"),
            "XGBoost": sm(B[B.model == "XGBoost"], "obs", "pred"), "LightGBM": sm(B[B.model == "LightGBM"], "obs", "pred"),
            "Linear DML": sm(D[D.model == "PLR-DML"], "lnRR", "pred"),
            "EXACT (paired)": sm(G, "obs", "anchor"), "EXACT (network)": sm(G, "obs", "graph")}
    rows = []
    for t in ORDER:
        r = m.loc[t]
        rows.append([NAME[t], REF.get(t, "Urea"), int(r.n_pairs), int(r.n_studies), r["mean"], r.lo, r.hi, pct(r["mean"])]
                    + [c.get(t, np.nan) for c in cols.values()])
    h = ["Practice", "Reference", "Pairs", "Studies", "Measured effect (ln)", "95% CI, lower", "95% CI, upper", "Measured change (%)"]
    return h + [f"{c} (ln)" for c in cols], rows


SET = {"OLS": ("Ordinary least squares", "none"), "Ridge": ("Ridge regression", "penalty 1.0"),
       "Lasso": ("Lasso", "penalty 0.005"), "ElasticNet": ("Elastic net", "penalty 0.01, L1 ratio 0.5"),
       "BayesRidge": ("Bayesian ridge regression", "default priors"),
       "KNN": ("K-nearest neighbours", "7 neighbours, distance weights"),
       "SVR": ("Support-vector regression", "RBF kernel, C = 3, epsilon = 0.05"),
       "KRR": ("Kernel ridge regression", "RBF kernel, penalty 0.3, gamma 0.05"),
       "GPR": ("Gaussian process regression", "isotropic RBF kernel with white noise"),
       "DT": ("Decision tree", "at least 8 observations per leaf"),
       "RF": ("Standard random forest", "500 trees, at least 2 observations per leaf, half of the predictors per split"),
       "ET": ("Extremely randomized trees", "500 trees, at least 2 observations per leaf, 70% of the predictors per split"),
       "Bagging": ("Bagged trees", "200 trees, at least 3 observations per leaf"),
       "AdaBoost": ("AdaBoost", "300 trees of depth 6, learning rate 0.05"),
       "GBDT": ("Gradient-boosted decision trees", "600 trees of depth 4, learning rate 0.03, subsample 0.8"),
       "HistGB": ("Histogram-based gradient boosting", "600 iterations, learning rate 0.04, 24 leaves, L2 penalty 1"),
       "XGBoost": ("XGBoost", "700 trees of depth 5, learning rate 0.03, row and column subsample 0.8, L2 penalty 2"),
       "LightGBM": ("LightGBM", "700 trees with 24 leaves, learning rate 0.03, row and column subsample 0.8, L2 penalty 2"),
       "CatBoost": ("CatBoost", "1,200 trees of depth 6, learning rate 0.04, L2 penalty 3"),
       "MLP": ("Multilayer perceptron", "hidden layers of 128 and 64 units, early stopping"),
       "Stacking": ("Stacked ensemble", "non-negative weights for ten learners")}


def t2():
    B = pd.read_csv(R / "benchmark_20models_summary.csv")
    g, r = (B[B.regime == k].set_index("model") for k in ("grouped", "random"))
    rows = []
    for k in g.sort_values("R2_log_mean", ascending=False).index:
        n, s = SET[k]
        rows.append([k, n, s, g.train_R2_log_mean[k], g.R2_log_mean[k], r.R2_log_mean[k], g.R2_raw_mean[k], r.R2_raw_mean[k]])
    c = pd.read_csv(R / "xu_rf_replication_cv.csv").groupby("regime").R2_logE.mean()
    rows.insert(0, ["Replicated RF", "Replicated published random forest",
                    "300 trees, 12 predictors per split, unlimited depth, Box-Cox emission factor", np.nan, c["grouped"], c["random"], np.nan, np.nan])
    return ["Abbreviation", "Learner", "Settings", "R2, training data (ln)", "R2, withheld studies (ln)", "R2, random folds (ln)",
            "R2, withheld studies (kg N/ha)", "R2, random folds (kg N/ha)"], rows


def t3():
    D = pd.read_csv(R / "fair_dml_full_data.csv").set_index("treatment")
    rows = [[NAME[t], int(D.n_treated[t]), int(D.n_studies_treated[t]), D.trimmed_share[t] * 100, D.PLR[t], D.AIPW[t],
             D.Mundlak_PLR[t], D.Mundlak_AIPW[t], D.placebo_PLR[t], D.subset_PLR[t], D.experiment[t]] for t in ORDER]
    return ["Practice", "Observations with practice", "Studies with practice", "Outside overlap (%)", "Linear DML", "AIPW",
            "Mundlak linear DML", "Mundlak AIPW", "Linear DML, permuted practice", "Linear DML, 80% of studies", "Measured effect"], rows


def t4():
    Q = pd.concat([pd.read_csv(R / "robust_recovery.csv"), pd.read_csv(R / "robust_recovery_rest.csv")])
    A = pd.read_csv(R / "accuracy_study_level.csv").set_index("estimator")
    lab = {"Replicated RF (grouped)": "Replicated RF, withheld studies", "Replicated RF (random)": "Replicated RF, random folds",
           "RF": "Standard RF", "Standard RF with study means": "Standard RF with study means", "XGBoost": "XGBoost", "Dose-structured XGBoost": "Dose-structured XGBoost",
           "LightGBM": "LightGBM", "LightGBM with study means": "LightGBM with study means", "Linear regression": "Linear regression",
           "Linear regression with study means": "Linear regression with study means", "Linear DML": "Linear DML", "AIPW": "AIPW", "Causal forest": "Causal-forest DML",
           "Mundlak DML": "Mundlak DML", "Mundlak AIPW": "Mundlak AIPW", "Mundlak causal forest": "Mundlak causal forest",
           "Varying-coefficient boosting": "Varying-coefficient boosting", "Paired-contrast forest": "Paired-contrast forest",
           "EXACT (paired)": "EXACT (paired)", "EXACT (network)": "EXACT (network)"}
    rows = []
    for k, n in lab.items():
        q = Q[Q.estimator == k].set_index("variant")
        a = A.loc[k.replace(" (grouped)", "")] if k.replace(" (grouped)", "") in A.index else {}
        rows.append([n] + [v for s in ("pair", "study", "pair_noNT", "study_noNT") for v in (q.recovery[s] * 100, q.lo[s] * 100, q.hi[s] * 100)]
                    + [a.get(m + e, np.nan) for m in ("study_r", "within_practice_r", "MAE", "skill") for e in ("", "_lo", "_hi")])
    h = ["Estimator"]
    for s in ("Recovery, equal pair weight (%)", "Recovery, equal study weight (%)", "Recovery, equal pair weight, without no-till (%)",
              "Recovery, equal study weight, without no-till (%)", "Correlation of study means", "Correlation within practices", "Mean absolute error (ln)",
              "Reduction in squared error relative to no effect"):
        h += [s, "95% CI, lower", "95% CI, upper"]
    return h, rows


DIM = {"logN": "ln nitrogen rate (elasticity)", "UI": "Urease inhibitor", "DPM": "Deep placement", "Mix": "Mixed placement",
       "DI": "Double inhibitor", "CRF": "Controlled-release fertilizer", "Manure": "Manure", "NI": "Nitrification inhibitor",
       "NT": "No-till", "logSplit": "ln number of applications", "AN": "Ammonium nitrate", "Others": "Other fertilizers"}


def t5():
    P = pd.read_csv(R / "contrast_graph_potentials.csv", index_col=0)
    K = pd.read_csv(R / "fig_crop_potentials.csv")
    E = pd.read_csv(R / "contrast_graph_edges.csv")
    M = pd.read_csv(R / "emission_scale_effects.csv").set_index(["crop", "dim"])
    two = lambda d: np.log(2) if d.startswith("log") else 1  # numerical inputs: change per doubling
    em = lambda c, d: [pct(M.loc[(c, d), k] * two(d)) for k in ("beta", "lo", "hi")]
    Q = pd.read_csv(R / "emission_scale_direct_ci.csv").set_index(["crop", "treatment"])
    T = {"UI": "UI", "DPM": "DeepPlace", "DI": "DI", "CRF": "CRF", "NI": "NI"}
    di = lambda c, d: [-100 * Q.loc[(c, T[d]), k] for k in ("reduction_direct", "hi", "lo")] + [int(Q.loc[(c, T[d]), "studies"])] if d in T else [np.nan] * 4
    rows = []
    for d, n in DIM.items():
        e = E[E[d].abs() > 1e-12]
        rows.append(["All crops", n, P.beta[d], P.lo[d], P.hi[d], pct(P.beta[d] * two(d))] + em("All", d) + [len(e), e.study.nunique()] + [np.nan] * 4)
    for c in CROPS:
        k = K[K.crop == c].set_index("dim")
        for d, n in DIM.items():
            r = k.loc[d]
            ok = r.n_studies > 0
            rows.append([c, n] + ([r.beta, r.lo, r.hi, pct(r.beta * two(d))] + em(c, d) if ok else [np.nan] * 7) + [int(r.n_edges), int(r.n_studies)] + di(c, d))
    return ["Crop", "Practice", "Mean effect (ln)", "95% CI, lower", "95% CI, upper", "Mean effect (%)", "Change in summed emission (%)", "95% CI, lower", "95% CI, upper",
            "Contrasts", "Studies", "Change in summed emission, direct comparisons (%)", "95% CI, lower", "95% CI, upper", "Studies with direct comparisons"], rows


def t6():
    S = pd.read_csv(R / "effect_layer_conformal_studies.csv")
    A = pd.read_csv(R / "effect_layer_alpha.csv")
    rows = []
    for t in ORDER:
        q = S[S.treatment == t]
        a = A[A.treatment == t].alpha
        rows.append([NAME[t], q.study.nunique(), ((q.obs >= q.lo80) & (q.obs <= q.hi80)).mean() * 100, ((q.obs >= q.lo90) & (q.obs <= q.hi90)).mean() * 100,
                     (q.hi80 - q.lo80).mean(), (q.hi90 - q.lo90).mean(), q.p_red30.mean() * 100, (q.obs < np.log(0.7)).mean() * 100]
                    + [(a == v).mean() * 100 for v in (0, .25, .5, .75, 1)])
    return ["Practice", "Studies", "Coverage of 80% interval (%)", "Coverage of 90% interval (%)", "Mean width, 80% (ln)", "Mean width, 90% (ln)",
            "Predicted probability of a reduction of at least 30% (%)", "Observed frequency (%)", "Folds with alpha = 0 (%)", "alpha = 0.25 (%)",
            "alpha = 0.5 (%)", "alpha = 0.75 (%)", "alpha = 1 (%)"], rows


def t7():
    T = pd.read_csv(R / "fig_area_totals.csv").set_index("crop")
    G = pd.read_csv(R / "global_share.csv").set_index("crop")
    rows = []
    for c in CROPS + ["Total"]:
        r = T.loc[c]
        g = lambda k: [r[k + "_TgPub"] * 1000, r[k + "_TgPub_lo"] * 1000, r[k + "_TgPub_hi"] * 1000]
        rows.append(["Crop", c, r.harv_Mha, r.base_TgPub * 1000] + g("xu_abated") + g("exact_abated") + g("missed") + [G.share_credited_pct[c], G.share_lo[c], G.share_hi[c]])
    K = pd.read_csv(R / "fig_area_continent.csv").groupby("continent").missed_Gg_pub.sum().sort_values(ascending=False)
    rows += [["Continent", k] + [np.nan] * 8 + [v] + [np.nan] * 5 for k, v in K.items() if v >= 1]
    C = pd.read_csv(R / "fig_area_country.csv").groupby("country")[["base_Gg_pub", "missed_Gg_pub"]].sum().sort_values("missed_Gg_pub", ascending=False).head(30)
    rows += [["Country", k, np.nan, v.base_Gg_pub] + [np.nan] * 6 + [v.missed_Gg_pub] + [np.nan] * 5 for k, v in C.iterrows()]
    return ["Level", "Unit", "Harvested area (Mha)", "Emission in 2018 (Gg N/yr)", "Abatement, replicated RF (Gg N/yr)", "95% CI, lower", "95% CI, upper",
            "Abatement, EXACT (Gg N/yr)", "95% CI, lower", "95% CI, upper", "Missed abatement (Gg N/yr)", "95% CI, lower", "95% CI, upper", "Share credited by the RF (%)", "95% CI, lower", "95% CI, upper"], rows


def t8():
    O = pd.read_csv(R / "optimal_potential.csv")
    B = pd.read_csv(R / "optimal_potential_boot.csv")
    cs = {"core36": "36 combinations", "all60": "60 combinations", "published": "Published assessment"}
    es = {"Xu-style RF": "Replicated RF", "EXACT": "EXACT, crop-specific effects", "EXACT (pooled)": "EXACT, effects over all crops",
          "Published (Xu et al. 2024)": "Published random forest, all grid cells"}
    ft = {"EEF": "EEF", "U": "urea", "AN": "ammonium nitrate"}
    pl = {"DPM": "deep placement", "SBC": "surface broadcast", "Mix": "mixed placement"}
    rows = []
    for c in cs:
        for _, r in O[O.choice_set == c].iterrows():
            b = B[(B.choice_set == c) & (B.estimator == r.estimator) & (B.crop == r.crop)].potential * 100
            lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
            if isinstance(r.top_combo, str):
                f, p, t, s = r.top_combo.split("-")
                combo = f"{ft[f]}, {pl[p]}, {'no-till' if t == 'NT' else 'conventional tillage'}, {'single' if s == 'Once' else 'split'} application"
            else:
                combo = ""
            rows.append([cs[c], es[r.estimator], r.crop, r.potential * 100, lo, hi, combo, r.top_share * 100])
    return ["Choice set", "Estimator", "Crop", "Potential (%)", "95% CI, lower", "95% CI, upper", "Most frequent optimum", "Share of observations (%)"], rows


def t9():
    G = pd.read_csv(R / "between_study_gap.csv")
    return (["Crop", "Practice", "Observations with practice", "Studies with practice", "Difference among studies (ln)", "Effect within sites, network (ln)",
             "Studies with direct pairs", "Measured in pairs (ln)", "Replicated RF, withheld studies (ln)", "Standard RF, withheld studies (ln)", "LightGBM, withheld studies (ln)"],
            [[r.crop, NAME[r.treatment], r.n_obs, r.n_studies, r.gap_studies, r.within_site, r.pair_studies, r.measured_pairs, r.forest_withheld,
              r.standard_rf_withheld, r.lightgbm_withheld] for r in G.itertuples()])


def t10():
    A = pd.read_csv(R / "additivity_subsets.csv")
    rows = [[r.subset, r.contrasts, r.studies, r.r, r.slope, r.slope_lo, r.slope_hi, r.measured, r.measured_lo, r.measured_hi,
             r.additive_without_these_studies] for r in A.itertuples()]
    C = pd.read_csv(R / "emission_scale_combination_summary.csv").set_index("quantity")
    z = lambda q: [100 * C.loc[q, k] for k in ("reduction_summed_emission", "lo", "hi")]
    rows = [r + (z("Measured") + z("EXACT, emission scale")[:1] + z("Replicated RF") if "broadcast urea" in r[0].lower() else [np.nan] * 7) for r in rows]
    return ["Contrasts between observations that differ in several factors", "Contrasts", "Studies", "Correlation", "Slope", "95% CI, lower",
            "95% CI, upper", "Mean measured contrast (ln)", "95% CI, lower", "95% CI, upper", "Additive prediction from other studies (ln)",
            "Measured reduction in summed emission (%)", "95% CI, lower", "95% CI, upper", "Reduction predicted by EXACT, emission scale (%)",
            "Reduction predicted by replicated RF (%)", "95% CI, lower", "95% CI, upper"], rows


def t11():
    V = pd.read_csv(R / "scenario_variants.csv")
    K = pd.read_csv(R / "scenario_variants_ci.csv").query("crop == 'Total'").set_index("variant")
    J = pd.read_csv(R / "scenario_variants_combined_ci.csv").set_index(["learner", "estimate"])
    rows = []
    for v, g in V.groupby("variant", sort=False):
        g = g.set_index("crop")
        rows.append([v] + [g.loc[c, k] * 100 for k in ("exact_fraction", "credited_fraction") for c in CROPS] + [g.exact_Tg.sum(), g.credited_Tg.sum()] + [g.missed_Tg[c] for c in CROPS] + [g.missed_Tg.sum(), K.lo[v], K.hi[v]])
    G = V.set_index(["variant", "crop"])
    for m, v in (("LightGBM", "Input swap with LightGBM"), ("Standard RF", "Input swap with standard RF")):
        e, c = G.loc["Direct comparisons only"], G.loc[v]
        j = J.loc[(m, "Direct comparisons only")]
        rows.append([v + ", direct comparisons only"] + [e.exact_fraction[k] * 100 for k in CROPS] + [c.credited_fraction[k] * 100 for k in CROPS] + [j.exact_Tg, j.credited_Tg]
                    + [e.exact_Tg[k] - c.credited_Tg[k] for k in CROPS] + [j.missed_Tg, j.lo, j.hi])
    return (["Estimate"] + [f"{a}, {c.lower()} (%)" for a in ("Abatement from measured effects", "Abatement credited by input swap") for c in CROPS]
            + ["Abatement from measured effects (Tg N/yr)", "Abatement credited by input swap (Tg N/yr)"] + [f"Missed abatement, {c.lower()} (Tg N/yr)" for c in CROPS] + ["Missed abatement (Tg N/yr)", "95% CI, lower", "95% CI, upper"]), rows


def t12():
    A = pd.read_csv(R / "accuracy_crop_specific.csv").set_index(["scope", "estimator"])
    W = pd.read_csv(R / "emission_scale_withheld.csv")
    lab = {"Scenario practices, all crops": "EEF and deep placement, all crops", "Scenario practices, rice": "EEF and deep placement, rice",
           "Scenario practices, wheat": "EEF and deep placement, wheat", "Scenario practices, maize": "EEF and deep placement, maize",
           "Enhanced-efficiency fertilizers": "EEF, all crops", "Deep placement": "Deep placement, all crops"}
    est = {"Replicated RF": "Replicated RF", "Standard RF": "Standard RF", "LightGBM": "LightGBM", "EXACT, crop-specific, mean log ratios": "EXACT, crop-specific"}
    rows = []
    for k in lab:
        for r in W[W.scope == k].itertuples():
            a = A.loc[(k, est[r.estimator])] if r.estimator in est and (k, est[r.estimator]) in A.index else None
            rows.append([lab[k], r.estimator, int(r.studies), r.measured * 100, r.predicted * 100, r.ratio * 100, r.lo * 100, r.hi * 100]
                        + ([a.recovery * 100, a.lo * 100, a.hi * 100, a.MAE] if a is not None else [np.nan] * 4))
    return ["Practices and crops", "Estimator", "Studies", "Measured reduction in summed emission (%)", "Predicted reduction in summed emission (%)",
            "Predicted share of the measured reduction (%)", "95% CI, lower", "95% CI, upper", "Effect recovery (%)", "95% CI, lower", "95% CI, upper",
            "Mean absolute error (ln)"], rows


TAB = [
    ("Table S1", "Effect recovery and accuracy of all estimators in withheld studies.", t4,
     "CI, confidence interval from resampling of studies. RF, random forest; DML, double machine learning; AIPW, augmented inverse-propensity weighting."),
    ("Table S2", "Differences among studies, effects within sites and forest predictions.", t9,
     "The difference among studies is the mean ln emission of studies with the practice minus that of studies with its reference. RF, random forest."),
    ("Table S3", "Network effects over all crops and by crop.", t5,
     "Effects are relative to urea, surface broadcast, conventional tillage and a single application. Changes in summed emission are the emission-scale estimates used for global totals. Changes for nitrogen rate and number of applications refer to a doubling. Direct comparisons are paired treatments that differ in this practice only. Blank cells indicate that no contrast exists."),
    ("Table S4", "Additivity of practice effects in withheld studies.", t10,
     "The slope refers to the regression of measured contrasts on the sum of single effects. Reductions in summed emission are given for the five studies that compared broadcast urea with deep-placed enhanced-efficiency fertilizer (EEF), predicted without these studies. CI, confidence interval from resampling of studies."),
    ("Table S5", "Withheld-study test of the effects used in the global scenario.", t12,
     "EXACT refers to network effects by crop, estimated either from mean log ratios or on the emission scale. EEF, enhanced-efficiency fertilizer. CI, confidence interval from resampling of studies. RF, random forest."),
    ("Table S6", "Interval coverage and predicted probability of a reduction by practice.", t6,
     "Alpha is the weight given to modelled variation among sites. Values are averaged over withheld studies and three repeats."),
    ("Table S7", "Emission, credited abatement and missed abatement by crop, continent and country.", t7,
     "Scenario: enhanced-efficiency fertilizer with deep placement replaces broadcast urea on all fields. Countries are the 30 with the largest missed abatement."),
    ("Table S8", "Global abatement for alternative effect estimates and learners.", t11,
     "Scenario: enhanced-efficiency fertilizer (EEF) with deep placement on all fields. CI, confidence interval from 1,000 resamples of studies. RF, random forest."),
    ("Table S9", "Practices, references, paired comparisons and mean effects in withheld studies.", t1,
     "Effects are means over studies of the difference in ln emission. Predictions refer to studies withheld from training. RF, random forest; DML, double machine learning."),
    ("Table S10", "Learners, settings and predictive performance.", t2,
     "R2, coefficient of determination, averaged over three repeats of tenfold cross-validation. RBF, radial basis function."),
    ("Table S11", "Double machine-learning estimates, overlap and placebo tests by practice.", t3,
     "Effects are differences in ln emission estimated from all studies. AIPW, augmented inverse-propensity weighting."),
    ("Table S12", "Potential of optimal management by crop and choice set.", t8,
     "Potential is the emission-weighted reduction at 653 observations of broadcast urea. EEF, enhanced-efficiency fertilizer."),
]


def main(out):
    wb = Workbook()
    wb.remove(wb.active)
    F = lambda **k: Font(name="Times New Roman", size=11, color="FF000000", **k)
    thick, thin = Side(style="medium"), Side(style="thin")
    for name, title, fn, note in TAB:
        h, rows = fn()
        base = []  # a CI column takes the number format of the quantity it belongs to
        for v in h:
            base.append(base[-1] if "CI, " in v and base else v)
        ws = wb.create_sheet(name)
        ws["A1"] = f"{name}. {title}"
        ws["A1"].font = F(bold=True)
        for j, v in enumerate(h, 1):
            c = ws.cell(3, j, v)
            c.font = F(bold=True)
            c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="left" if j == 1 else "center")
            c.border = Border(top=thick, bottom=thin)
        for i, r in enumerate(rows, 4):
            for j, v in enumerate(r, 1):
                if isinstance(v, (float, np.floating)):
                    v = None if not np.isfinite(v) else float(v)
                elif isinstance(v, np.integer):
                    v = int(v)
                c = ws.cell(i, j, v)
                c.font = F()
                text = isinstance(v, str)
                c.alignment = Alignment(horizontal="left" if text else "center", vertical="center")
                if isinstance(v, float):
                    c.number_format = "0.00" if abs(v) < 10 and "(%)" not in base[j - 1] else "0.0"
                if "(Gg" in base[j - 1]:
                    c.number_format = "0"
                if i == len(rows) + 3:
                    c.border = Border(bottom=thick)
        n = ws.cell(len(rows) + 5, 1, "Note: " + note)
        n.font = F()
        for j, v in enumerate(h, 1):
            w = max([len(str(r[j - 1])) for r in rows if isinstance(r[j - 1], str)] + [0])
            ws.column_dimensions[ws.cell(3, j).column_letter].width = min(max(13, w * 0.95 + 2), 70)
        ws.row_dimensions[3].height = 62
        ws.freeze_panes = "B4"
        ws.sheet_view.showGridLines = False
        print(name, len(rows), "rows", len(h), "columns")
    wb.properties.creator = "Chong Liu"
    wb.properties.title = "Supplementary Tables"
    wb.save(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(R.parent / "tables" / "Supplementary_Tables.xlsx"))
