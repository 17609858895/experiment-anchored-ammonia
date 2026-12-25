"""Isometric vector illustrations for schematic strips (matplotlib polygons; palette tints only).

All scenes draw into a data-coordinate axes; iso() maps 3-D grid coordinates to the page.
Tints (colour mixed toward white) shade the faces of solids; they are illustration fills, not data series.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, Polygon

from figkit import INK, PAL

K = 0.45  # line widths and arrow heads at printed size

C30, S30 = np.cos(np.pi / 6), np.sin(np.pi / 6)


def tint(c, f):
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * f)


def iso(x, y, z, ox=0.0, oy=0.0, s=1.0):
    return ox + s * (x - y) * C30, oy + s * ((x + y) * S30 + z)


def poly(ax, pts, fc, ec=INK, lw=1.0, z=2, alpha=1.0):
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw * K, zorder=z, alpha=alpha, joinstyle="round"))


def box(ax, x, y, z, dx, dy, dz, color, ox, oy, s, lw=1.0, zo=2):
    P = lambda a, b, c: iso(a, b, c, ox, oy, s)
    top = [P(x, y, z + dz), P(x + dx, y, z + dz), P(x + dx, y + dy, z + dz), P(x, y + dy, z + dz)]
    front_r = [P(x, y, z), P(x + dx, y, z), P(x + dx, y, z + dz), P(x, y, z + dz)]      # visible y-min face
    front_l = [P(x, y, z), P(x, y + dy, z), P(x, y + dy, z + dz), P(x, y, z + dz)]      # visible x-min face
    poly(ax, front_l, tint(color, 0.15), lw=lw, z=zo)
    poly(ax, front_r, tint(color, 0.45), lw=lw, z=zo)
    poly(ax, top, tint(color, 0.0), lw=lw, z=zo + 0.1)
    return P(x + dx / 2, y + dy / 2, z + dz)


def crop_rows(ax, x, y, z, dx, dy, ox, oy, s, n=4, color=PAL[2], zo=3):
    for k in range(n):
        yy = y + (k + 0.5) * dy / n
        a, b = iso(x + 0.08 * dx, yy, z, ox, oy, s), iso(x + 0.92 * dx, yy, z, ox, oy, s)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=tint(INK, 0.55), lw=1.2 * K, solid_capstyle="round", zorder=zo)
        for t in np.linspace(0.15, 0.85, 4):
            px, py = iso(x + t * dx, yy, z, ox, oy, s)
            ax.plot([px, px], [py, py + 0.06 * s], color=tint(INK, 0.3), lw=1.0 * K, zorder=zo + 0.1)
            ax.add_patch(Circle((px, py + 0.09 * s), 0.055 * s, fc=color, ec=INK, lw=0.7 * K, zorder=zo + 0.2))


def plume(ax, cx, cy, h, color, zo=6, n=3, label=True, fs=8):
    for k in range(n):
        xs = cx + (k - (n - 1) / 2) * 0.16 * h
        t = np.linspace(0, 1, 40)
        ax.plot(xs + 0.06 * h * np.sin(t * 2 * np.pi * 1.5), cy + t * h, color=color, lw=2.2 * K, zorder=zo,
                solid_capstyle="round")
        ax.add_patch(FancyArrowPatch((xs + 0.06 * h * np.sin(2 * np.pi * 1.5 * 0.97), cy + 0.97 * h),
                                     (xs + 0.06 * h * np.sin(2 * np.pi * 1.5), cy + 1.05 * h), arrowstyle="-|>",
                                     mutation_scale=9 * K, color=color, lw=1.6 * K, zorder=zo))
    if label:
        ax.text(cx, cy + 1.16 * h, "NH$_3$", ha="center", va="bottom", fontsize=fs, color=INK, zorder=zo)


def field(ax, ox, oy, s, kind="upland", color=None):
    """One plot slab: soil body + crop rows (upland) or water surface (paddy)."""
    soil = PAL[6]
    th = 0.32
    top = box(ax, 0, 0, 0, 1.0, 1.0, th, soil, ox, oy, s)
    if kind == "paddy":
        P = lambda a, b, c: iso(a, b, c, ox, oy, s)
        poly(ax, [P(0.06, 0.06, th + 0.001), P(0.94, 0.06, th + 0.001), P(0.94, 0.94, th + 0.001),
                  P(0.06, 0.94, th + 0.001)], tint(PAL[3], 0.05), lw=0.8, z=3)
        crop_rows(ax, 0, 0, th, 1.0, 1.0, ox, oy, s, n=3, color=PAL[2], zo=4)
    else:
        crop_rows(ax, 0, 0, th, 1.0, 1.0, ox, oy, s, n=4, color=color or PAL[2], zo=4)
    return top


def network(ax, cx, cy, r, seed=3):
    rng = np.random.default_rng(seed)
    ang = np.linspace(0, 2 * np.pi, 7)[:-1] + 0.3
    pts = np.c_[cx + r * np.cos(ang), cy + 0.62 * r * np.sin(ang)]
    pts = np.vstack([pts, [cx, cy]])
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (6, 0), (6, 2), (6, 4), (1, 4), (2, 5)]
    for a, b in edges:
        ax.plot(*pts[[a, b]].T, color=tint(PAL[4], 0.0), lw=(1.0 + 2.5 * rng.random()) * K, zorder=3, alpha=0.9)
    cols = [PAL[0], PAL[1], PAL[3], PAL[4], PAL[6], PAL[7], PAL[5]]
    for p, c in zip(pts, cols):
        ax.add_patch(Circle(p, 0.075 * r, fc=c, ec=INK, lw=1.0 * K, zorder=4))


def bars3d(ax, ox, oy, s, heights, colors):
    for k, (h, c) in enumerate(zip(heights, colors)):
        box(ax, k * 0.42, 0, 0, 0.3, 0.3, h, c, ox, oy, s, zo=2 + k * 0.01)


def layers(ax, ox, oy, s, colors):
    for k, c in enumerate(colors):
        box(ax, 0, 0, k * 0.32, 1.1, 1.1, 0.16, c, ox, oy, s, zo=2 + k)


def globe(ax, cx, cy, r):
    ax.add_patch(Circle((cx, cy), r, fc=tint(PAL[1], 0.55), ec=INK, lw=1.2 * K, zorder=2))
    for k in np.linspace(-0.6, 0.6, 3):
        w = np.sqrt(1 - k ** 2)
        t = np.linspace(0, 2 * np.pi, 80)
        ax.plot(cx + r * w * np.cos(t), cy + r * k + 0.18 * r * w * np.sin(t), color=tint(INK, 0.45), lw=0.8 * K, zorder=3)
    for k in [-0.5, 0, 0.5]:
        t = np.linspace(-np.pi / 2, np.pi / 2, 60)
        ax.plot(cx + r * k * np.cos(t) + 0 * t, cy + r * np.sin(t), color=tint(INK, 0.45), lw=0.8 * K, zorder=3)
    for (px, py), c in zip([(-0.35, 0.25), (0.3, 0.35), (0.15, -0.3), (-0.25, -0.35)], [PAL[0], PAL[4], PAL[6], PAL[3]]):
        ax.add_patch(Circle((cx + px * r, cy + py * r), 0.1 * r, fc=c, ec=INK, lw=0.9 * K, zorder=4))


def fan(ax, x0, y0, L, w, color):
    xs = np.linspace(x0, x0 + L, 50)
    for f, a in [(1.0, 0.18), (0.66, 0.28), (0.33, 0.4)]:
        ww = f * w * (xs - x0) / L
        ax.fill_between(xs, y0 - ww, y0 + ww, color=color, alpha=a, lw=0, zorder=3)
    ax.plot([x0, x0 + L], [y0, y0], ls="--", color=INK, lw=1.3 * K, zorder=4)
    ax.add_patch(Circle((x0, y0), 0.05 * L, fc=PAL[3], ec=INK, lw=1.0 * K, zorder=5))


def strip_arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=22 * K, lw=2.2 * K, color=INK, zorder=8))
