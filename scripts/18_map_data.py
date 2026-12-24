"""Global map data for Fig. 7: abatement missed by black-box counterfactuals.

Baseline: published 2018 NH3 emission per fertilized hectare for rice, wheat and maize
(Xu et al. 2024, Zenodo 10.5281/zenodo.10302502, Figure2d-f.tif; CC-BY 4.0).
Lever: enhanced-efficiency fertilizer + deep placement replacing urea + surface application.
Abatement fraction per crop: Xu-style RF (emission-weighted, all-data fit) vs EXACT (crop-specific
contrast-graph potentials), from results/fig_crop_abatement.csv.
missed (kg N ha-1) = baseline x (f_EXACT - f_RF)   per crop and grid cell.
Outputs: results/fig_map_grids.npz (common 1/12 degree grid), results/fig_map_continents.csv,
results/fig_map_latitude.csv. Run from scripts/.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from rasterio.transform import from_origin

from common import RESULTS, ROOT

MAPS = ROOT / "data" / "maps"
BASEMAP = ROOT / "data" / "basemap"
FILES = {"Rice": "Figure2d.tif", "Wheat": "Figure2e.tif", "Maize": "Figure2f.tif"}
RES_DEG = 1 / 12
NX, NY = 4320, 2160
T_GLOBAL = from_origin(-180, 90, RES_DEG, RES_DEG)


def load_common(path):
    G = np.full((NY, NX), np.nan, dtype=np.float32)
    with rasterio.open(path) as r:
        a = r.read(1).astype(np.float32)
        a[a == r.nodata] = np.nan
        x0, y0 = r.transform.c, r.transform.f
        c0, r0 = int(round((x0 + 180) / RES_DEG)), int(round((90 - y0) / RES_DEG))
        h, w = a.shape
        G[r0:r0 + h, c0:c0 + w] = a
    return G


def main():
    ab = pd.read_csv(RESULTS / "fig_crop_abatement.csv").set_index("crop")
    grids = {}
    for crop, f in FILES.items():
        base = load_common(MAPS / f)
        d = ab.loc[crop, "exact_EEF+DPM"] - ab.loc[crop, "xu_EEF+DPM"]
        grids[f"base_{crop}"] = base
        grids[f"missed_{crop}"] = base * d
        grids[f"xu_{crop}"] = base * ab.loc[crop, "xu_EEF+DPM"]
        grids[f"exact_{crop}"] = base * ab.loc[crop, "exact_EEF+DPM"]
    stack = np.stack([grids[f"missed_{c}"] for c in FILES])
    with np.errstate(all="ignore"):
        grids["missed_mean"] = np.nanmean(stack, axis=0)
        grids["n_crops"] = np.sum(~np.isnan(stack), axis=0).astype(np.int8)
    np.savez_compressed(RESULTS / "fig_map_grids.npz", **grids)

    # continents
    W = gpd.read_file(BASEMAP / "ne_110m_admin_0_countries.geojson")
    conts = [c for c in W.CONTINENT.unique() if c not in ("Antarctica", "Seven seas (open ocean)")]
    code = {c: i + 1 for i, c in enumerate(conts)}
    cmask = features.rasterize(((g, code[c]) for g, c in zip(W.geometry, W.CONTINENT) if c in code),
                               out_shape=(NY, NX), transform=T_GLOBAL, fill=0, dtype="int16")
    rows = []
    for crop in FILES:
        m, b, x, e = (grids[f"missed_{crop}"], grids[f"base_{crop}"], grids[f"xu_{crop}"], grids[f"exact_{crop}"])
        for c, k in code.items():
            sel = (cmask == k) & ~np.isnan(m)
            if sel.sum() < 200:
                continue
            rows.append({"crop": crop, "continent": c, "cells": int(sel.sum()), "base": float(np.mean(b[sel])),
                         "xu_abated": float(np.mean(x[sel])), "exact_abated": float(np.mean(e[sel])),
                         "missed": float(np.mean(m[sel]))})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "fig_map_continents.csv", index=False)
    print(C.round(2).to_string())

    # latitude profiles (2-degree bands)
    lat = 90 - (np.arange(NY) + 0.5) * RES_DEG
    rows = []
    for crop in FILES:
        m = grids[f"missed_{crop}"]
        for lo in range(-40, 66, 2):
            sel = (lat >= lo) & (lat < lo + 2)
            v = m[sel]
            v = v[~np.isnan(v)]
            if v.size > 50:
                rows.append({"crop": crop, "lat": lo + 1, "mean": float(v.mean()), "p25": float(np.percentile(v, 25)),
                             "p75": float(np.percentile(v, 75)), "cells": int(v.size)})
    pd.DataFrame(rows).to_csv(RESULTS / "fig_map_latitude.csv", index=False)
    for crop in FILES:
        v = grids[f"missed_{crop}"]
        print(crop, "cells", int(np.sum(~np.isnan(v))), "mean missed kg N/ha", round(float(np.nanmean(v)), 2),
              "p95", round(float(np.nanpercentile(v, 95)), 2))


if __name__ == "__main__":
    main()
