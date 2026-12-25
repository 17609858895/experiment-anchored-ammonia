"""Illustrated isometric schematic strips for Fig. 1a and Fig. 3a, drawn at printed size (one unit is about 24 mm)."""
from __future__ import annotations

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

import isoicons as ic
from mainkit import INK, MUTED, PAL

LINE = 0.145  # height of one text line in data units


def _frame(ax, n, y0, y1):
    ax.set_xlim(0, n)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box", anchor="N")
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.0, y0), n, y1 - y0, boxstyle="round,pad=0.0,rounding_size=0.05", fc="#F7F7FB", ec="none", zorder=0))


def _lines(ax, x, lines, head=2):
    """Step name (`head` lines) and, in grey, its details."""
    for k, s in enumerate(lines):
        ax.text(x, -0.05 - k * LINE - 0.03 * (k >= head), s, ha="center", va="top", color=INK if k < head else MUTED, zorder=9)


def _tiles(ax, x0, side=False):
    """Six study tiles and, at their right, an empty tile for the withheld study."""
    for k in range(6):
        i, j = k % 3, k // 3
        ic.box(ax, i * 1.22, (1 - j) * 1.22, 0, 1, 1, 0.24, PAL[3], x0, 0.10, 0.115, zo=2 + j - 0.1 * i)
    q = lambda a, b, c: ic.iso(a, b, c, x0 + 0.45, 0.17, 0.115)
    ax.add_patch(Polygon([q(0, 0, 0.3), q(1, 0, 0.3), q(1, 1, 0.3), q(0, 1, 0.3)], closed=True, fc="white", ec=INK, lw=0.7, ls="--", zorder=6))
    if side:
        ax.text(x0 + 0.59, 0.30, "withheld", ha="left", va="center", zorder=9)
    else:
        ax.text(x0 + 0.40, 0.46, "withheld", ha="center", va="bottom", zorder=9)


def _two_plots(ax, x, heights=(0.24, 0.09), dx=0.215):
    for sgn, h, lab in ((-1, heights[0], "surface"), (1, heights[1], "deep")):
        top = ic.field(ax, x + sgn * dx, 0.17, 0.16)
        ic.plume(ax, top[0], top[1] + 0.02, h, PAL[0], label=False)
        ax.text(top[0], 0.135, lab, ha="center", va="top", zorder=9)


def f1a_iso(fig, spec):
    ax = fig.add_subplot(spec)
    _frame(ax, 6, -0.05 - 4 * LINE - 0.06, 0.76)
    # 1 field studies: three plots
    for dx, dy, kind, h, lab in [(-0.02, 0.20, "upland", 0.12, False), (-0.18, 0.01, "upland", 0.15, False), (0.14, -0.03, "paddy", 0.2, True)]:
        top = ic.field(ax, 0.5 + dx, 0.05 + dy, 0.17, kind=kind)
        ic.plume(ax, top[0], top[1] + 0.02, h, PAL[0], label=False)
        if lab:
            ax.text(top[0] + 0.07, top[1] + h + 0.05, "NH$_3$", ha="center", va="bottom", zorder=9)
    _lines(ax, 0.5, ["Field", "studies", "311 studies", "2,775 obs."])
    # 2 emission models: stacked layers
    ic.layers(ax, 1.5, 0.03, 0.17, [PAL[1], PAL[3], PAL[0]])
    ax.add_patch(FancyArrowPatch((1.5, 0.43), (1.5, 0.6), arrowstyle="-|>", mutation_scale=6, lw=0.8, color=INK, zorder=9))
    ax.text(1.5, 0.61, "ln E", ha="center", va="bottom", zorder=9)
    _lines(ax, 1.5, ["Emission", "models", "random forest", "20 learners"])
    # 3 within-site contrast
    _two_plots(ax, 2.5, (0.22, 0.09), 0.2)
    ax.text(2.5, 0.63, "Δ ln E", ha="center", va="bottom", zorder=9)
    _lines(ax, 2.5, ["Within-site", "contrasts", "4,896 contrasts", "563 sites"])
    # 4 test on withheld studies
    _tiles(ax, 3.32)
    _lines(ax, 3.5, ["Test on", "withheld studies", "1,015 pairs", "160 studies"])
    # 5 practice effects
    p = lambda a, b: ic.iso(a, b, 0, 4.5, 0.05, 0.22)
    ic.poly(ax, [p(-0.1, -0.1), p(1.1, -0.1), p(1.1, 1.1), p(-0.1, 1.1)], ic.tint(PAL[4], 0.78), lw=1.0, z=1)
    ic.network(ax, 4.5, 0.32, 0.24)
    _lines(ax, 4.5, ["Practice", "effects", "EXACT", "intervals"])
    # 6 global abatement
    ic.globe(ax, 5.5, 0.32, 0.25)
    _lines(ax, 5.5, ["Global", "abatement", "rice, wheat", "and maize"])
    for k in range(5):
        ic.strip_arrow(ax, k + 0.90 - 0.02 * (k == 2) + 0.03 * (k == 3), k + 1.10 - 0.02 * (k == 2), 0.32)


def f3a_iso(fig, spec):
    ax = fig.add_subplot(spec)
    _frame(ax, 6, -0.05 - 3 * LINE - 0.08, 0.69)
    # (i) input swap: one fitted model evaluated with two inputs
    ic.box(ax, 0, 0, 0, 1, 1, 0.9, PAL[0], 0.98, 0.06, 0.19)
    ax.text(0.98, 0.50, "f(x)", ha="center", va="bottom", zorder=9)
    for y, lab in [(0.40, "surface"), (0.18, "deep")]:
        ax.text(0.60, y, lab, ha="right", va="center", zorder=9)
        ax.add_patch(FancyArrowPatch((0.62, y), (0.79, y), arrowstyle="-|>", mutation_scale=6, lw=0.8, color=INK, zorder=9))
    for k, h in enumerate([0.32, 0.27]):
        ax.add_patch(FancyBboxPatch((1.25 + 0.11 * k, 0.09), 0.09, h, boxstyle="square,pad=0", fc=[PAL[5], PAL[1]][k], ec=INK, lw=0.5, zorder=9))
    ax.text(1.35, 0.44, "≈", ha="center", va="bottom", zorder=9)
    # (ii) within-site experiment
    _two_plots(ax, 3.0, (0.24, 0.09), 0.24)
    ax.text(3.24, 0.53, "−59%", ha="center", va="bottom", zorder=9)
    # (iii) test on withheld studies
    _tiles(ax, 4.80, side=True)
    ax.text(4.80, 0.52, "training studies", ha="center", va="bottom", zorder=9)
    for x, t, a, b in [(1.0, "Input swap", "one fitted model, two inputs", r"$\mathit{p}$ = f($\mathit{x}$′) − f($\mathit{x}$)"),
                       (3.0, "Within-site experiment", "paired plots, same site", r"$\mathit{o}$ = ln $\mathit{E}_{deep}$ − ln $\mathit{E}_{surface}$"),
                       (5.0, "Test on withheld studies", "1,015 pairs, 160 studies", r"recovery = Σ$\mathit{\bar{p}\,\bar{o}}$ / Σ$\mathit{\bar{o}}^2$")]:
        _lines(ax, x, [t, a], head=1)
        ax.text(x, -0.05 - 2 * LINE - 0.17, b, ha="center", va="baseline", zorder=9)
    ax.add_patch(FancyArrowPatch((1.72, 0.30), (2.2, 0.30), arrowstyle="<|-|>", mutation_scale=9, lw=1.0, color=INK, zorder=8))
    ic.strip_arrow(ax, 3.75, 4.20, 0.30)
