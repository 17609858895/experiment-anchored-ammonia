"""Panels of Fig. 1e (combinations of practices) and Fig. 7 (global maps and totals), drawn at printed size."""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.gridspec import GridSpecFromSubplotSpec as SubGS
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from figkit import ROOT, STYLE_COLORS
from mainkit import C, INK, MUTED, PAL, RES, finish

CROPS = ["Rice", "Wheat", "Maize"]
EC = 0.5  # pt, outlines of bars and markers


# ------------------------------------------------------------------ Fig. 1e
def f1e_upset(fig, spec):
    M = pd.read_csv(RES / "fig_upset_membership.csv", index_col=0).astype(bool)
    sets = M.sum().sort_values(ascending=True)
    combo = M.apply(lambda r: tuple(c for c in M.columns if r[c]), axis=1).value_counts().head(14)
    g = SubGS(3, 3, subplot_spec=spec, height_ratios=[1.0, 0.62, 2.35], width_ratios=[0.40, 0.62, 1.12], hspace=0.0, wspace=0.03)
    ab = fig.add_subplot(g[0:2, 2])
    am = fig.add_subplot(g[2, 2], sharex=ab)
    asz = fig.add_subplot(g[2, 0])
    an = fig.add_subplot(SubGS(1, 3, subplot_spec=g[0, 0:2], width_ratios=[0.30, 0.52, 0.18], wspace=0.0)[0, 1])
    x = np.arange(len(combo))
    ab.bar(x, combo.values, color=C["exact"], ec=INK, lw=EC, width=0.66)
    for xi, v in zip(x, combo.values):
        ab.text(xi, v + 1.0, str(v), ha="center", va="bottom")
    finish(ab, None, "Studies")
    ab.set_yticks([0, 20, 40])
    ab.set_ylim(0, 62)
    ab.tick_params(axis="x", bottom=False, labelbottom=False)
    ab.spines["bottom"].set_visible(False)
    full = {"N-rate series": "N rate", "Controlled rel.": "Controlled release", "Urease inh.": "Urease inhibitor",
            "Split appl.": "Split application", "Deep plac.": "Deep placement", "Nitrif. inh.": "Nitrification inhibitor",
            "Mixed plac.": "Mixed placement", "Double inh.": "Double inhibitor"}
    order = list(sets.index)
    yy = {s: i for i, s in enumerate(order)}
    for xi, cmb in enumerate(combo.index):
        am.scatter([xi] * len(order), range(len(order)), s=9, color=STYLE_COLORS["light"], ec=MUTED, lw=0.3, zorder=1)
        ys = sorted(yy[s] for s in cmb)
        if len(ys) > 1:
            am.plot([xi, xi], [ys[0], ys[-1]], color=INK, lw=1.0, zorder=2)
        am.scatter([xi] * len(ys), ys, s=12, color=INK, lw=0, zorder=3)
    am.set_ylim(-0.6, len(order) - 0.2)
    am.set_xticks([])
    am.set_yticks([])
    for sp in am.spines.values():
        sp.set_visible(False)
    asz.barh(range(len(order)), sets.values, color=C["observed"], ec=INK, lw=EC, height=0.64)
    asz.set_xlim(90, 0)
    asz.yaxis.tick_right()
    finish(asz, "Studies")
    asz.set_yticks(range(len(order)))
    asz.set_yticklabels([full.get(o, o) for o in order])
    asz.set_xticks([80, 40, 0])
    asz.tick_params(axis="y", left=False, right=False, labelleft=False, labelright=True, pad=2)
    asz.spines["left"].set_visible(False)
    asz.set_ylim(-0.6, len(order) - 0.2)
    E = pd.read_csv(RES / "contrast_graph_edges.csv").n_factors.value_counts().sort_index()
    v = [E.loc[1], E.loc[2], E.loc[3:].sum()]
    an.bar(range(3), v, color=C["anchor"], ec=INK, lw=EC, width=0.66)
    for i, q in enumerate(v):
        an.text(i, q + 90, f"{q:,}", ha="center", va="bottom")
    finish(an, "Factors differing", "Contrasts")
    an.set_xticks(range(3))
    an.set_xticklabels(["1", "2", "≥3"])
    an.set_yticks([0, 2000])
    an.set_yticklabels(["0", "2,000"])
    an.set_ylim(0, 3700)


# ------------------------------------------------------------------ Fig. 7 maps
MAP_CMAP = LinearSegmentedColormap.from_list("missed", ["#FFFFFF", PAL[0], PAL[4]])
NORM = PowerNorm(gamma=0.7, vmin=0, vmax=8)
DNORM = PowerNorm(gamma=0.5, vmin=0, vmax=300)
REGIONS = {"East Asia": (98, 128, 18, 42), "South Asia": (64, 94, 8, 32), "North America": (-104, -74, 28, 52)}
_CACHE = {}


def _land():
    if "land" not in _CACHE:
        _CACHE["land"] = gpd.read_file(ROOT / "data" / "basemap" / "ne_50m_land.geojson")
    return _CACHE["land"]


def _npz(name):
    if name not in _CACHE:
        _CACHE[name] = np.load(RES / name)
    return _CACHE[name]


def _map(ax, arr, extent=(-168, 180, -56, 74), land_lw=0.12, norm=None):
    land = _land()
    land.plot(ax=ax, color=STYLE_COLORS["light"], edgecolor=MUTED, linewidth=land_lw, zorder=1)
    im = ax.imshow(np.ma.masked_invalid(arr), extent=(-180, 180, -90, 90), cmap=MAP_CMAP, norm=norm or NORM, origin="upper", zorder=2,
                   interpolation="nearest")
    land.boundary.plot(ax=ax, color=MUTED, linewidth=land_lw, zorder=3)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set(xticks=[], yticks=[], xlabel="", ylabel="")
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def _colorbar(fig, ax, im, rect, ticks):
    cb = fig.colorbar(im, cax=ax.inset_axes(rect), orientation="horizontal")
    cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=8, length=1.8, width=0.6, pad=1.2, color=INK, labelcolor=INK)
    cb.outline.set_linewidth(0.5)
    return cb


def f7a_map(fig, spec):
    dens = _npz("fig_area_grids.npz")["missed_density_pub"]  # calibrated crop by crop to the published 2018 totals
    g = SubGS(1, 3, subplot_spec=spec, width_ratios=[107, 22, 16], wspace=0.0)
    ax = fig.add_subplot(g[0, 0])
    im = _map(ax, dens, norm=DNORM)
    ax.set_anchor("NW")
    for x0, x1, y0, y1 in REGIONS.values():
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=0.6, zorder=5))
    cb = _colorbar(fig, ax, im, [0.02, 0.33, 0.20, 0.04], [0, 50, 150, 300])
    cb.set_label("Abatement missed\n(kg N km$^{-2}$ yr$^{-1}$)", labelpad=1)
    L = pd.read_csv(RES / "fig_area_latitude.csv")
    mx = ax.inset_axes([1.01, 0, 0.11, 1])
    left = 0
    for crop in CROPS:
        q = L[L.crop == crop].set_index("lat").missed_Gg_pub
        mx.barh(q.index, q.values, height=1.9, left=left, color=C[crop], ec=INK, lw=0.15, label=crop)
        left = left + q.values
    mx.set_ylim(*ax.get_ylim())
    mx.set_xlim(0, np.ceil(left.max() / 20) * 20)
    mx.yaxis.tick_right()
    finish(mx, "Gg N yr$^{-1}$")
    mx.set_xticks([0, 30, 60])
    mx.yaxis.set_ticks_position("right")
    mx.spines["left"].set_visible(False)
    mx.spines["right"].set_visible(True)
    mx.spines["right"].set_linewidth(0.7)
    mx.spines["right"].set_color(INK)
    mx.set_yticks([-30, 0, 30, 60])
    mx.set_yticklabels(["30°S", "0°", "30°N", "60°N"])
    r = SubGS(3, 1, subplot_spec=g[0, 2], hspace=0.28)
    for i, (name, (x0, x1, y0, y1)) in enumerate(REGIONS.items()):
        a = fig.add_subplot(r[i, 0])
        _map(a, dens, extent=(x0, x1, y0, y1), land_lw=0.2, norm=DNORM)
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_color(INK)
            sp.set_linewidth(0.5)
        a.set_anchor("E")
        a.set_title(name, loc="right", pad=1.5)


def _crop_map(crop):
    def f(fig, spec):
        ax = fig.add_subplot(spec)
        im = _map(ax, _npz("fig_map_grids.npz")[f"missed_{crop}"], land_lw=0.08)
        ax.set_anchor("N")
        _colorbar(fig, ax, im, [0.01, 0.22, 0.19, 0.055], [0, 4, 8])  # the unit (kg N ha-1 yr-1) is given in the caption
        ab = pd.read_csv(RES / "fig_crop_abatement.csv").set_index("crop")
        ax.text(0.5, 1.02, f"{crop}: RF {ab.loc[crop, 'xu_EEF+DPM'] * 100:.0f}%, EXACT {ab.loc[crop, 'exact_EEF+DPM'] * 100:.0f}%",
                transform=ax.transAxes, va="bottom", ha="center")
    return f


f7b, f7c, f7d = (_crop_map(c) for c in CROPS)


def f7e_country(fig, spec):
    ax = fig.add_subplot(spec)
    Cc = pd.read_csv(RES / "fig_area_country.csv")
    tot = Cc.groupby("country").missed_Gg_pub.sum().sort_values(ascending=False)
    top = tot.head(10).index[::-1]
    y, left = np.arange(len(top)), np.zeros(len(top))
    for crop in CROPS:
        v = Cc[Cc.crop == crop].set_index("country").missed_Gg_pub.reindex(top).fillna(0).values
        ax.barh(y, v, left=left, height=0.68, color=C[crop], ec=INK, lw=EC, label=crop)
        left += v
    finish(ax, "Abatement missed (Gg N yr$^{-1}$)")
    ax.set_yticks(y)
    ax.set_yticklabels([{"United States of America": "USA"}.get(c, c) for c in top])
    ax.set_xlim(0, 200)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_ylim(-0.6, 9.6)
    ax.text(0.98, 0.42, f"Top 10: {tot.head(10).sum() / tot.sum() * 100:.0f}%\nof global total", transform=ax.transAxes, ha="right", va="bottom")
    ax.legend(loc="lower right", handlelength=1.3)


def f7f_budget(fig, spec):
    ax = fig.add_subplot(spec)
    T = pd.read_csv(RES / "fig_area_totals.csv").set_index("crop")
    rows, y = ["Total", "Maize", "Wheat", "Rice"], np.array([0, 1.25, 2.25, 3.25])
    for yi, r in zip(y, rows):
        b, xr, ex = T.loc[r, "base_TgPub"], T.loc[r, "xu_abated_TgPub"], T.loc[r, "exact_abated_TgPub"]
        for l, wd, c in ((0, xr, C["xu_rf"]), (xr, ex - xr, C["exact"]), (ex, b - ex, C["remaining"])):
            ax.barh(yi, wd, left=l, height=0.62, color=c, ec=INK, lw=EC)
        for key, xv in [("xu_abated_TgPub", xr), ("exact_abated_TgPub", ex)]:
            lo, hi = T.loc[r, key + "_lo"], T.loc[r, key + "_hi"]
            if np.isfinite(lo):
                ax.errorbar(xv, yi, xerr=[[max(xv - lo, 0)], [max(hi - xv, 0)]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6)
        ax.text(5.25, yi, f"{T.loc[r, 'missed_TgPub']:.2f}", va="center", ha="right")
    ax.axhline(0.625, color=MUTED, lw=0.5, ls=":")
    ax.text(5.25, 3.95, "Missed", va="center", ha="right")
    finish(ax, "NH$_3$ emission (Tg N yr$^{-1}$)")
    ax.set_yticks(y)
    ax.set_yticklabels(rows)
    ax.set_xlim(0, 5.3)
    ax.set_xticks(range(5))
    ax.set_ylim(-0.5, 4.25)
    leg = [Rectangle((0, 0), 1, 1, fc=C[k], ec=INK, lw=EC, label=l) for k, l in
           (("xu_rf", "Credited by replicated RF"), ("exact", "Missed by replicated RF"), ("remaining", "Remaining"))]
    ax.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.44, 1.0), ncol=2, handlelength=1.3)


def _lever_table():
    """Point estimates and 95 % bootstrap ranges (%) for each crop and lever, with the best of 36 combinations."""
    ab = pd.read_csv(RES / "fig_crop_abatement.csv").set_index("crop")
    Bl = pd.read_csv(RES / "fig_crop_abatement_boot.csv")
    op = pd.read_csv(RES / "optimal_potential.csv")
    op = op[op.choice_set == "core36"].set_index(["estimator", "crop"]).potential
    Bo = pd.read_csv(RES / "optimal_potential_boot.csv")
    Bo = Bo[Bo.choice_set == "core36"]
    rows = []
    for lever, key in [("EEF", "EEF"), ("Deep placement", "DPM"), ("EEF with deep placement", "EEF+DPM"), ("Optimal", None)]:
        for crop in CROPS:
            r = {"crop": crop, "group": lever}
            for est, col, name in [("xu", "xu", "Xu-style RF"), ("ex", "exact", "EXACT")]:
                if key:
                    v, b = ab.loc[crop, f"{col}_{key}"], Bl[Bl.crop == crop][f"{col}_{key}"]
                else:
                    v, b = op.loc[(name, crop)], Bo[(Bo.crop == crop) & (Bo.estimator == name)].potential
                r[est], r[est + "_lo"], r[est + "_hi"] = v * 100, b.quantile(0.025) * 100, b.quantile(0.975) * 100
            rows.append(r)
    return pd.DataFrame(rows)


def f7g_frac(fig, spec):
    ax = fig.add_subplot(spec)
    T = _lever_table()
    x = np.array([i + 0.7 * (i // 3) for i in range(len(T))])
    for xi, r in zip(x, T.itertuples()):
        for est, mk, s, d in [("xu", "s", 17, -0.17), ("ex", "h", 22, 0.17)]:
            v, lo, hi = getattr(r, est), getattr(r, est + "_lo"), getattr(r, est + "_hi")
            ax.errorbar(xi + d, v, yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=2)
            ax.scatter(xi + d, v, s=s, marker=mk, color=C["xu_rf" if est == "xu" else "exact"], ec=INK, lw=EC, zorder=3)
    for k in range(4):
        if k:
            ax.axvline(x[3 * k] - 0.85, color=MUTED, lw=0.5, ls=":")
        ax.text(x[3 * k + 1], 103, T.group[3 * k], ha="center", va="bottom")
    finish(ax, None, "Abatement (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(T.crop)
    ax.set_xlim(x[0] - 0.85, x[-1] + 0.85)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    leg = [Line2D([], [], marker="s", ls="", color=C["xu_rf"], mec=INK, mew=EC, ms=4.2, label="Replicated RF"),
           Line2D([], [], marker="h", ls="", color=C["exact"], mec=INK, mew=EC, ms=4.8, label="EXACT")]
    ax.legend(handles=leg, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.09))
