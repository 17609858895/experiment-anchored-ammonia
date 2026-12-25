"""Palette, colour roles and paths shared by the figure scripts."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"

PAL = ("#DF9E9B", "#99BADF", "#D8E7CA", "#99CDCE", "#999ACD", "#FFD0E9", "#F6D58B", "#C7A3CC")
STYLE_COLORS = {"ink": "#30343B", "muted": "#6F7782", "light": "#F3F5F7"}
INK, MUTED = STYLE_COLORS["ink"], STYLE_COLORS["muted"]
C = {  # fixed roles shared by all figures
    "xu_rf": PAL[0], "boost": PAL[1], "dml": PAL[6], "anchor": PAL[7], "exact": PAL[4], "observed": PAL[3],
    "random_cv": PAL[5], "heldout": PAL[1], "remaining": PAL[1],
    "Rice": PAL[3], "Wheat": PAL[6], "Maize": PAL[2],
}


def seq_cmap(color, name="seq"):
    return LinearSegmentedColormap.from_list(name, ["#FFFFFF", color])


def div_cmap():
    return LinearSegmentedColormap.from_list("div", [PAL[1], "#FFFFFF", PAL[0]])
