"""Area-weighted totals for Fig. 7: turn per-hectare maps into Tg N yr-1.

Area layer: CROPGRIDS v1.07 harvested area for 2020 (Tang et al. 2024, Sci. Data 11, 413;
doi:10.1038/s41597-024-03247-7; CC BY 4.0), 0.05 degree, files in data/CROPGRIDS/.
Per-hectare layers: Xu et al. 2024 NH3 emission per fertilized hectare in 2018 (Figure2d-f.tif),
already on the common 1/12 degree grid in results/fig_map_grids.npz (18_map_data.py).

Steps
1 conservative regrid of harvested area 0.05 deg -> 1/12 deg (split into 1-arcmin sub-cells, sum)
2 harvested area that falls in cells without a published per-hectare value receives the mean of the
  surrounding 1 deg window (then 3 deg, then the crop's global mean); coverage is reported
3 totals: baseline emission, abatement credited by the Xu-style RF and by EXACT for EEF + deep placement,
  and their difference ("missed"), per crop, continent, country and 2-degree latitude band
4 intervals: joint study-cluster bootstrap of the crop fractions (results/fig_crop_abatement_boot.csv)
5 calibration: masses are rescaled crop by crop to the published 2018 totals (Xu et al. 2024 main text:
  4.3 Tg N; rice 41.1 %, wheat 30.2 %, maize 28.7 %), because their totals use Ray et al. (2012) harvested
  grids and total N inputs (HaNi 2018) rather than CROPGRIDS area x per-hectare values; columns *_TgPub
Outputs: results/fig_area_totals.csv, fig_area_continent.csv, fig_area_country.csv, fig_area_latitude.csv,
results/fig_area_grids.npz. Run from scripts/.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from rasterio.transform import from_origin
from scipy.ndimage import uniform_filter

from common import RESULTS, ROOT

AREA_DIR = ROOT / "data" / "CROPGRIDS"
BASEMAP = ROOT / "data" / "basemap"
CROPS = ["Rice", "Wheat", "Maize"]
NX, NY = 4320, 2160
RES = 1 / 12
T_GLOBAL = from_origin(-180, 90, RES, RES)
LEVER = "EEF+DPM"
XU_TOTAL_TG = 4.3  # Xu et al. 2024 main text: 2018 total for the three crops, 4.3 +/- 1.0 Tg N yr-1
XU_CROP_SHARE = {"Rice": 0.411, "Wheat": 0.302, "Maize": 0.287}  # shares of the 2018 total, same source


def read_harvarea(crop):
    path = AREA_DIR / f"CROPGRIDSv1.07_{crop.lower()}.nc"
    with rasterio.open(f'netcdf:"{path.as_posix()}":harvarea') as s:
        a = s.read(1).astype(np.float64)
        t = s.transform
    assert abs(t.a - 0.05) < 1e-6 and abs(t.e + 0.05) < 1e-6 and abs(t.c + 180) < 1e-4 and abs(t.f - 90) < 1e-4, t
    a[~np.isfinite(a) | (a < 0) | (a > 1e6)] = 0.0
    return a


def to_5min(a):
    """Area-conserving 0.05 deg (3') -> 1/12 deg (5') via 1' sub-cells."""
    out = np.zeros((NY, NX))
    for i0 in range(0, a.shape[0], 300):
        up = np.repeat(np.repeat(a[i0:i0 + 300], 3, axis=0), 3, axis=1) / 9.0
        out[i0 * 3 // 5:(i0 + 300) * 3 // 5] = up.reshape(180, 5, NX, 5).sum(axis=(1, 3))
    return out


def local_mean(v, size):
    ok = np.isfinite(v)
    num = uniform_filter(np.where(ok, v, 0.0), size=size, mode="constant")
    den = uniform_filter(ok.astype(np.float64), size=size, mode="constant")
    with np.errstate(all="ignore"):
        return np.where(den > 1e-9, num / den, np.nan)


def fill_gaps(base, area):
    need = (area > 0) & ~np.isfinite(base)
    f = base.copy()
    for size in (13, 37):
        m = local_mean(base, size)
        sel = need & ~np.isfinite(f) & np.isfinite(m)
        f[sel] = m[sel]
    sel = need & ~np.isfinite(f)
    f[sel] = np.nanmean(base)
    return f


def cell_area_km2():
    edges = np.deg2rad(90 - np.arange(NY + 1) * RES)
    band = 6371.0088 ** 2 * np.deg2rad(RES) * (np.sin(edges[:-1]) - np.sin(edges[1:]))
    return np.repeat(band[:, None], NX, axis=1)


def _boot_intervals(T, bt, k):
    """Percentile intervals per crop and for the total, unscaled (_Tg) and crop-calibrated (_TgPub)."""
    Bt = pd.read_csv(RESULTS / "fig_crop_abatement_boot.csv")
    out = {}
    for suffix, scale in [("_Tg", {c: 1.0 for c in CROPS}), ("_TgPub", k)]:
        b = Bt.crop.map(bt) * Bt.crop.map(scale)
        Bt["xu"] = Bt[f"xu_{LEVER}"] * b
        Bt["ex"] = Bt[f"exact_{LEVER}"] * b
        Bt["miss"] = Bt.ex - Bt.xu
        for col, key in [("xu_abated", "xu"), ("exact_abated", "ex"), ("missed", "miss")]:
            q = Bt.groupby("crop")[key].quantile([0.025, 0.975]).unstack()
            tq = Bt.groupby("draw")[key].sum().quantile([0.025, 0.975])
            for crop in CROPS + ["Total"]:
                lo, hi = (q.loc[crop, 0.025], q.loc[crop, 0.975]) if crop != "Total" else (tq[0.025], tq[0.975])
                out[(crop, f"{col}{suffix}_lo")], out[(crop, f"{col}{suffix}_hi")] = lo, hi
    print(f"bootstrap draws: {Bt.draw.nunique()}")
    for (crop, col), v in out.items():
        T.loc[T.crop == crop, col] = v
    return T


def main():
    G = dict(np.load(RESULTS / "fig_map_grids.npz"))
    ab = pd.read_csv(RESULTS / "fig_crop_abatement.csv").set_index("crop")
    lat = 90 - (np.arange(NY) + 0.5) * RES
    out_grids, rows, mass, bmass = {}, [], {}, {}
    for crop in CROPS:
        a = read_harvarea(crop)
        A = to_5min(a)
        base = G[f"base_{crop}"].astype(np.float64)
        cov = A[np.isfinite(base)].sum() / A.sum()  # also an orientation check
        Bf = fill_gaps(base, A)
        e_cov, e_all = np.nansum(base * A) / 1e9, np.nansum(Bf * A) / 1e9
        fx, fe = ab.loc[crop, f"xu_{LEVER}"], ab.loc[crop, f"exact_{LEVER}"]
        rows.append({"crop": crop, "harv_Mha": A.sum() / 1e6, "area_coverage": cov, "base_Tg_covered": e_cov,
                     "base_Tg": e_all, "base_kgha_areaweighted": e_all * 1e9 / A.sum(), "f_xu": fx, "f_exact": fe})
        out_grids[f"area_{crop}"] = A.astype(np.float32)
        bmass[crop] = np.where(A > 0, Bf * A, 0.0)  # kg N per cell
        mass[crop] = bmass[crop] * (fe - fx)
        print(f"{crop}: area {a.sum()/1e6:.1f} Mha (5' {A.sum()/1e6:.1f}), coverage {cov:.3f}, "
              f"baseline {e_cov:.3f} Tg covered / {e_all:.3f} Tg gap-filled")
    T = pd.DataFrame(rows).set_index("crop")
    # calibration to the published 2018 budget, crop by crop (Xu et al. 2024: 4.3 Tg N; rice 41.1 %,
    # wheat 30.2 %, maize 28.7 %). Their totals use Ray et al. (2012) harvested grids and HaNi 2018 N inputs;
    # k_c rescales CROPGRIDS-weighted totals so each crop matches its published total.
    k = {c: XU_TOTAL_TG * XU_CROP_SHARE[c] / T.loc[c, "base_Tg"] for c in CROPS}
    T["k_pub"] = pd.Series(k)
    for sfx, sc in [("_Tg", {c: 1.0 for c in CROPS}), ("_TgPub", k)]:
        s = T.index.map(sc).values.astype(float)
        T[f"base{sfx}"] = T.base_Tg * s if sfx == "_TgPub" else T.base_Tg
        T[f"xu_abated{sfx}"] = T.f_xu * T.base_Tg * s
        T[f"exact_abated{sfx}"] = T.f_exact * T.base_Tg * s
        T[f"missed{sfx}"] = (T.f_exact - T.f_xu) * T.base_Tg * s
    T = T.reset_index()
    tot = {"crop": "Total", "harv_Mha": T.harv_Mha.sum()}
    for col in [c for c in T.columns if c.endswith(("_Tg", "_TgPub", "_Tg_covered"))]:
        tot[col] = T[col].sum()
    tot["base_kgha_areaweighted"] = tot["base_Tg"] * 1e9 / (tot["harv_Mha"] * 1e6)
    tot["f_xu"], tot["f_exact"] = tot["xu_abated_Tg"] / tot["base_Tg"], tot["exact_abated_Tg"] / tot["base_Tg"]
    T = pd.concat([T, pd.DataFrame([tot])], ignore_index=True)
    # sensitivity: one global factor instead of crop-specific factors
    T["missed_TgUniform"] = T.missed_Tg * XU_TOTAL_TG / tot["base_Tg"]
    if (RESULTS / "fig_crop_abatement_boot.csv").exists():
        T = _boot_intervals(T, T.set_index("crop").base_Tg.loc[CROPS], k)
    T.to_csv(RESULTS / "fig_area_totals.csv", index=False)
    print(T.round(3).set_index("crop").T.to_string())

    # density maps: kg N km-2 of grid cell (unscaled and calibrated)
    area_km2 = cell_area_km2()
    M = sum(mass.values())
    Mp = sum(mass[c] * k[c] for c in CROPS)
    out_grids["missed_density"] = np.where(M > 0, M / area_km2, np.nan).astype(np.float32)
    out_grids["missed_density_pub"] = np.where(Mp > 0, Mp / area_km2, np.nan).astype(np.float32)
    np.savez_compressed(RESULTS / "fig_area_grids.npz", **out_grids)

    # countries (Natural Earth 1:110m; coastal cells take the nearest country within ~1 degree)
    W = gpd.read_file(BASEMAP / "ne_110m_admin_0_countries.geojson")
    name_col = "NAME" if "NAME" in W.columns else "ADMIN"
    W = W[~W.CONTINENT.isin(["Antarctica", "Seven seas (open ocean)"])].reset_index(drop=True)
    cmask = features.rasterize(((g, i + 1) for i, g in enumerate(W.geometry)), out_shape=(NY, NX),
                               transform=T_GLOBAL, fill=0, dtype="int32")
    from scipy.ndimage import distance_transform_edt
    dist, (ii, jj) = distance_transform_edt(cmask == 0, return_indices=True)
    cnear = np.where((cmask == 0) & (dist <= 12), cmask[ii, jj], cmask)
    rows_c = []
    for crop in CROPS:
        sm = np.bincount(cnear.ravel(), weights=mass[crop].ravel(), minlength=len(W) + 1)
        sb = np.bincount(cnear.ravel(), weights=bmass[crop].ravel(), minlength=len(W) + 1)
        for i in range(1, len(W) + 1):
            if sb[i] > 0:
                rows_c.append({"crop": crop, "country": W.loc[i - 1, name_col],
                               "continent": W.loc[i - 1, "CONTINENT"], "missed_Gg": sm[i] / 1e6,
                               "missed_Gg_pub": sm[i] * k[crop] / 1e6, "base_Gg_pub": sb[i] * k[crop] / 1e6})
        print(f"{crop}: share of baseline assigned to a country {sb[1:].sum() / bmass[crop].sum():.3f}")
    Cc = pd.DataFrame(rows_c)
    Cc.to_csv(RESULTS / "fig_area_country.csv", index=False)
    Cc.groupby(["continent", "crop"])[["missed_Gg_pub", "base_Gg_pub"]].sum().reset_index().to_csv(
        RESULTS / "fig_area_continent.csv", index=False)
    # check against the published country pattern (China 33 %; China + India + USA 58 % of emissions)
    bc = Cc.groupby("country").base_Gg_pub.sum().sort_values(ascending=False)
    print(f"baseline share China {bc.get('China', 0) / bc.sum():.3f}; "
          f"China+India+USA {(bc.get('China', 0) + bc.get('India', 0) + bc.get('United States of America', 0)) / bc.sum():.3f}")
    top = Cc.groupby("country").missed_Gg_pub.sum().sort_values(ascending=False)
    print(top.head(10).round(1).to_string())
    print(f"missed: top-3 share {top.head(3).sum() / top.sum():.3f}; top-10 share {top.head(10).sum() / top.sum():.3f}")

    # latitude bands (2 degrees)
    rows_l = []
    for crop in CROPS:
        m = mass[crop].sum(axis=1)
        for lo in range(-46, 66, 2):
            sel = (lat >= lo) & (lat < lo + 2)
            rows_l.append({"crop": crop, "lat": lo + 1, "missed_Gg": m[sel].sum() / 1e6,
                           "missed_Gg_pub": m[sel].sum() * k[crop] / 1e6})
    pd.DataFrame(rows_l).to_csv(RESULTS / "fig_area_latitude.csv", index=False)


if __name__ == "__main__":
    main()
