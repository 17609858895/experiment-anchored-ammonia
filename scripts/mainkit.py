"""Layout kit for the main-text figures, drawn at printed size (146 mm wide, Arial 8 pt, regular weight).

A panel builder has the signature builder(fig, spec) and draws inside the SubplotSpec `spec`. Panel boxes are
given in millimetres from the top-left corner. The same builder renders the figure and, on its own canvas, the
separate panel.
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import _mathtext
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

from figkit import C, FIG, INK, MUTED, PAL, RES, div_cmap, seq_cmap  # noqa: F401

W = 146.0   # mm, width of the figure in the manuscript
FS = 8.0    # pt, all text
LETTER = 10.0  # pt, panel letters
LW = 0.7    # pt, axes and ticks
MARGIN = 0.8  # mm, kept free along the edges
IN = 1 / 25.4
DPI = int(os.environ.get("FIG_DPI", "600"))


_mathtext.FontConstantsBase.sup1 = 0.42  # superscripts closer to the text line than the default


def setup():
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "Arial", "font.size": FS, "font.weight": "normal", "text.color": INK,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial",
        "axes.unicode_minus": True, "axes.labelsize": FS, "axes.titlesize": FS, "axes.labelweight": "normal",
        "axes.titleweight": "normal", "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": LW,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "xtick.color": INK, "ytick.color": INK, "legend.fontsize": FS,
        "legend.frameon": False, "legend.handlelength": 1.0, "legend.handleheight": 0.7, "legend.handletextpad": 0.4, "legend.columnspacing": 1.0, "legend.labelspacing": 0.3,
        "legend.borderaxespad": 0.2, "legend.borderpad": 0.1, "hatch.linewidth": 0.5, "pdf.fonttype": 42,
        "figure.dpi": 160})


def finish(ax, xlabel=None, ylabel=None, nx=None, ny=None):
    """Open axes with visible ticks; nx and ny set the largest number of intervals on numeric axes."""
    ax.grid(False)
    for s, on in (("top", False), ("right", False), ("left", True), ("bottom", True)):
        ax.spines[s].set_visible(on)
        ax.spines[s].set_linewidth(LW)
        ax.spines[s].set_color(INK)
    ax.tick_params(which="major", direction="out", length=2.4, width=LW, pad=1.8, labelsize=FS, color=INK, labelcolor=INK)
    if nx:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=nx))
    if ny:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=ny))
    if xlabel is not None:
        ax.set_xlabel(xlabel, labelpad=2.5)
    if ylabel is not None:
        ax.set_ylabel(ylabel, labelpad=2.5)


def note(ax, x, y, s, **kw):
    """Text on a white box inside the axes (axes coordinates)."""
    kw = {"ha": "left", "va": "top", **kw}
    ax.text(x, y, s, transform=ax.transAxes, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=8, **kw)


def _fit(fig, gs, axes, box, H, w, rounds):
    x, y, bw, bh = box
    tgt = np.array([x / w, 1 - (y + bh) / H, (x + bw) / w, 1 - y / H])
    cur = np.array([gs.left, gs.bottom, gs.right, gs.top], float)
    for _ in range(rounds):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        bbs = [b for b in (a.get_tightbbox(r) for a in axes if a.get_visible()) if b is not None]
        bb = Bbox.union(bbs).transformed(fig.transFigure.inverted())
        cur = cur + (tgt - np.array([bb.x0, bb.y0, bb.x1, bb.y1]))
        gs.update(left=cur[0], bottom=cur[1], right=cur[2], top=cur[3])


def _draw(w, H, panels, align=(), letters=True):
    fig = plt.figure(figsize=(w * IN, H * IN))
    fx, fy = (w - 2 * MARGIN) / w, (H - 2 * MARGIN) / H
    panels = [(p[0], p[1], (MARGIN + p[2][0] * fx, MARGIN + p[2][1] * fy, p[2][2] * fx, p[2][3] * fy), *p[3:]) for p in panels]
    specs = {}
    for lt, builder, (x, y, bw, bh), *opt in panels:
        o = opt[0] if opt else {}
        gs = GridSpec(1, 1, figure=fig, left=(x + 12) / w, right=(x + bw - 1) / w, bottom=1 - (y + bh - 9) / H, top=1 - (y + 2) / H)
        drop = o.get("drop", 0.0) if letters else 0.0  # strip kept free for the letter, mm
        if o.get("fixed"):  # axes without outside labels take the box as it is
            gs.update(left=x / w, right=(x + bw) / w, top=1 - (y + drop) / H, bottom=1 - (y + bh) / H)
            builder(fig, gs[0, 0])
            specs[lt] = gs
            if letters:
                fig.text(x / w, 1 - y / H, lt, fontsize=LETTER, ha="left", va="top")
            continue
        n0 = len(fig.axes)
        builder(fig, gs[0, 0])
        _fit(fig, gs, fig.axes[n0:], (x, y + drop, bw, bh - drop), H, w, o.get("rounds", 5))
        specs[lt] = gs
        if letters:
            fig.text(x / w, 1 - y / H, lt, fontsize=LETTER, ha="left", va="top")
    for group in align if letters else ():  # common frame height within a row
        top, bottom = min(specs[k].top for k in group), max(specs[k].bottom for k in group)
        for k in group:
            specs[k].update(top=top, bottom=bottom)
    return fig


def _save(fig, stem):
    fig.savefig(f"{stem}.png", dpi=DPI, facecolor="white", metadata={"Software": None})
    fig.savefig(f"{stem}.pdf", facecolor="white", metadata={"Creator": None, "Producer": None}, dpi=DPI)
    plt.close(fig)


def compose(fig_id, name, H, panels, align=()):
    """panels: list of (letter, builder, (x, y, w, h) in mm[, options]); H: height of the figure in mm."""
    setup()
    folder = FIG / f"{fig_id}_{name}"
    sub = folder / "subfigures"
    sub.mkdir(parents=True, exist_ok=True)
    for old in [*folder.glob("*.p[nd][gf]"), *sub.glob("*.p[nd][gf]")]:
        old.unlink()
    _save(_draw(W, H, panels, align), folder / f"{fig_id}_{name}")
    if os.environ.get("FIG_COMBINED_ONLY"):
        return folder
    lines = ["# Subfigures", "", "Each panel is drawn on its own canvas by the builder used for the combined figure.", ""]
    for lt, builder, (x, y, bw, bh), *opt in panels:
        o = dict(opt[0]) if opt else {}
        b, bw = o.get("alone", builder), o.get("alone_w", bw)
        _save(_draw(bw + 2, bh + 2, [(lt, b, (1, 1, bw, bh), o)], letters=False), sub / f"{fig_id}_{name}_{lt}")
        lines.append(f"- {lt}: `{fig_id}_{name}_{lt}.png`, `{fig_id}_{name}_{lt}.pdf`")
    (sub / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder
