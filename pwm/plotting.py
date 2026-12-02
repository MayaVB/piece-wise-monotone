"""Shared publication style and plotting helpers.

Colors follow the validated reference categorical palette, used in fixed slot
order (never cycled); sequential = one blue ramp; gridlines are solid hairlines.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
# direction encoding (always paired with a text label): decreasing = blue, increasing = orange
DIR_COLOR = {-1: SERIES[0], 1: SERIES[1]}
DIR_LABEL = {-1: "decreasing", 1: "increasing"}


def apply_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "lines.linewidth": 1.8,
        "lines.markersize": 4,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, path, formats=("pdf", "png")):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for f in formats:
        fig.savefig(path.with_suffix("." + f))
    plt.close(fig)


def shade_segments(ax, grid, seg, alpha=0.07, label_y=0.98, fontsize=7.5, labels=True):
    """Background spans per monotone segment, colored + labeled by direction."""
    m = len(grid)
    dl = (grid[-1] - grid[0]) / max(m - 1, 1)
    for k, (s, e, d) in enumerate(seg.segments):
        lo = grid[s] - (dl / 2 if s > 0 else 0)
        hi = grid[e] + (dl / 2 if e < m - 1 else 0)
        ax.axvspan(lo, hi, color=DIR_COLOR[d], alpha=alpha, lw=0, zorder=0)
        if labels:
            ax.text(0.5 * (lo + hi), label_y, ("↓ " if d == -1 else "↑ ") + DIR_LABEL[d],
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=fontsize, color=INK2)


def mark_turning_points(ax, seg, fmt="{:.3f}", fontsize=7.5, y_text=None):
    if seg.K <= 1:
        return
    lam = seg.turning_lambda
    for k, (x, t) in enumerate(zip(lam, seg.turning_type)):
        lo, hi = seg.turning_block[k]
        y = seg.fit[int(round(seg.turning_idx[k]))]
        ax.axvline(x, color=INK2, lw=0.8, zorder=1)
        ax.plot([x], [y], "o", color=INK, ms=5, zorder=5, mec="white", mew=1.0)
        ax.annotate(("min" if t == -1 else "max") + " λ=" + fmt.format(x), (x, y),
                    xytext=(4, -12 if t == -1 else 6), textcoords="offset points", fontsize=fontsize, color=INK)


def plot_curve_fit(ax, grid, curve, seg, band=None, straightened=None, raw_label="empirical risk",
                   show_shading=True, raw_color=INK2, band_label=None, extra_bands=()):
    """extra_bands: iterable of (Band, label, alpha) drawn under the main band."""
    if show_shading:
        shade_segments(ax, grid, seg)
    for b, lab, a in extra_bands:
        ax.fill_between(grid, b.lower, b.upper, color=SERIES[0], alpha=a, lw=0, label=lab)
    if band is not None:
        ax.fill_between(grid, band.lower, band.upper, color=SERIES[0], alpha=0.15, lw=0,
                        label=band_label or f"{band.level:.0%} simultaneous band")
    ax.plot(grid, seg.fit, color=SERIES[0], lw=1.8, label=f"piecewise-monotone fit (K={seg.K})", zorder=3)
    ax.plot(grid, curve, "o", color=raw_color, ms=1.6, mew=0, label=raw_label, zorder=4)
    if straightened is not None:
        ax.plot(grid, straightened, color=SERIES[2], lw=1.2, label="min-K curve inside band", zorder=3)
    mark_turning_points(ax, seg)
