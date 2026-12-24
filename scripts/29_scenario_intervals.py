"""Two small additions to the scenario results. Run from scripts/ after 20 and 30.

1. 95% CI of the abatement predicted by the replicated forest over the three crops, from the joint
   bootstrap in fig_crop_abatement_boot.csv (crops weighted by measured emission of the baseline rows).
2. Share of the experiment-based abatement that the forest credits, with its interval from the same samples.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import RESULTS, load_data

CROPS = ["Rice", "Wheat", "Maize"]
LEVER = {"EEF": "EEF", "Deep placement": "DPM", "EEF + deep": "EEF+DPM"}


def main():
    df = load_data()
    base = df[(df.Fert == "Urea") & (df.Place == "SBC")]
    w = base.groupby("Crop").Erate.sum().loc[CROPS]
    w = w / w.sum()
    B = pd.read_csv(RESULTS / "fig_crop_abatement_boot.csv")
    P = pd.read_csv(RESULTS / "fig_portfolio.csv").set_index("lever")
    rows = []
    for lab, k in LEVER.items():
        v = B.pivot(index="draw", columns="crop", values=f"xu_{k}")[CROPS].mul(w.values).sum(axis=1) * 100
        rows.append(dict(lever=lab, forest=P.xu_rf[lab], lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), boot_median=v.median()))
    pd.DataFrame(rows).to_csv(RESULTS / "fig_portfolio_forest_ci.csv", index=False)
    print(pd.DataFrame(rows).round(1).to_string(), "\n", w.round(3).to_dict())

    K = pd.read_csv(RESULTS / "fig_area_totals.csv").set_index("crop")
    out = pd.DataFrame(dict(forest_reduction_pct=K.xu_abated_TgPub / K.base_TgPub * 100, exact_reduction_pct=K.exact_abated_TgPub / K.base_TgPub * 100,
                            missed_pct=K.missed_TgPub / K.base_TgPub * 100, share_credited_pct=K.xu_abated_TgPub / K.exact_abated_TgPub * 100))
    b = B.assign(x=B["xu_EEF+DPM"] * B.crop.map(K.base_TgPub), e=B["exact_EEF+DPM"] * B.crop.map(K.base_TgPub))
    t = pd.concat([b[["draw", "crop", "x", "e"]], b.groupby("draw")[["x", "e"]].sum().reset_index().assign(crop="Total")])
    q = (t.x / t.e * 100).groupby(t.crop).quantile([.025, .975]).unstack()
    out["share_lo"], out["share_hi"] = q[.025], q[.975]
    out.to_csv(RESULTS / "global_share.csv")
    print(out.round(1).to_string())


if __name__ == "__main__":
    main()
