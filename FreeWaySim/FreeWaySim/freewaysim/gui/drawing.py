"""Matplotlib drawing helpers shared by the main window and the freeway editor."""
from __future__ import annotations

import math

import numpy as np
from matplotlib.patches import Polygon, Rectangle

from . import theme


def state_colors(dens, flows, crit, cap, ratio=(0.95, 0.95)):
    """get_color_grade.m: green / yellow / orange / red per cell, using the critical
    densities and capacities of the active traffic model."""
    out = []
    for d, f, rc, F in zip(dens, flows, crit, cap):
        if d <= rc:
            out.append(theme.FREE if f <= ratio[0] * F else theme.FREE_NEAR)
        else:
            out.append(theme.CONG if f <= ratio[1] * F else theme.CONG_NEAR)
    return out


def xlims(cells):
    a, b = cells[0].PMstart, cells[-1].PMend
    return (min(a, b), max(a, b))


def draw_road_strip(ax, cells, colors=None, sel_or=None, sel_fr=None, incidents=()):
    """Freeway strip under the main plots: one block per cell, height ~ lanes.
    Cells listed in `incidents` (active capacity events) are cross-hatched."""
    ax.clear()
    maxl = max(math.ceil(c.lanes) for c in cells)
    for i, c in enumerate(cells):
        x0, x1 = sorted((c.PMstart, c.PMend))
        h = 0.8 * c.lanes / maxl
        col = colors[i] if colors else "#D5D9D7"
        ax.add_patch(Rectangle((x0, 0.5 - h / 2), x1 - x0, h, facecolor=col,
                               edgecolor="white", linewidth=1.2))
        if i in incidents:
            ax.add_patch(Rectangle((x0, 0.5 - h / 2), x1 - x0, h, facecolor="none",
                                   edgecolor=theme.ASPHALT, hatch="xxx", linewidth=0))
        if c.has_onramp:
            ax.plot([c.PMstart], [0.5 - h / 2 - 0.08], marker="^", ms=4,
                    color=theme.BAR_FLOW, alpha=0.55)
        if c.has_offramp:
            ax.plot([c.PMend], [0.5 - h / 2 - 0.08], marker="v", ms=4,
                    color=theme.BAR_FRFLOW, alpha=0.7)
    if sel_or is not None and 0 <= sel_or < len(cells):
        ax.plot([cells[sel_or].PMstart], [0.97], marker="v", ms=9,
                color=theme.BAR_FLOW, clip_on=False)
    if sel_fr is not None and 0 <= sel_fr < len(cells):
        ax.plot([cells[sel_fr].PMend], [0.97], marker="^", ms=9,
                color=theme.BAR_BETA, clip_on=False)
    ax.set_xlim(*xlims(cells))
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)


def draw_freeway_layout(ax, cells, selected=None):
    """Sketch of lanes and ramps for the freeway editor (plot_freeway.m)."""
    ax.clear()
    if not cells:
        return
    maxl = max(math.ceil(c.lanes) for c in cells)
    minlen = min(c.length for c in cells)
    for i, c in enumerate(cells):
        x0, x1 = sorted((c.PMstart, c.PMend))
        full, aux = int(math.floor(c.lanes + 1e-9)), c.lanes - math.floor(c.lanes + 1e-9)
        if selected == i:
            ax.add_patch(Rectangle((x0, -2.6), x1 - x0, maxl + 3.4,
                                   facecolor=theme.LANE_YELLOW, alpha=0.35, edgecolor="none"))
        ax.add_patch(Rectangle((x0, 0), x1 - x0, full, facecolor=theme.ASPHALT,
                               edgecolor="white", linewidth=1))
        if aux > 0:
            ax.add_patch(Rectangle((x0, full), x1 - x0, max(aux, 0.3) / 0.3 * 0.6,
                                   facecolor="#8A9196", edgecolor="white", linewidth=1))
        for k in range(1, full):
            ax.plot([x0, x1], [k, k], color="white", lw=0.6, ls=(0, (4, 4)))
        ax.text((x0 + x1) / 2, maxl + 0.25, str(i + 1), ha="center", va="bottom",
                fontsize=7, color=theme.MUTED)
        w = minlen / 6
        d = 1 if c.PMend >= c.PMstart else -1
        if c.has_onramp:
            xs = c.PMstart
            ax.add_patch(Polygon([(xs, 0), (xs + d * w * 1.6, 0), (xs + d * w * 0.4, -2),
                                  (xs - d * w * 0.8, -2)], closed=True,
                                 facecolor=theme.BAR_FLOW, edgecolor="none"))
        if c.has_offramp:
            xe = c.PMend
            ax.add_patch(Polygon([(xe, 0), (xe - d * w * 1.6, 0), (xe - d * w * 0.4, -2),
                                  (xe + d * w * 0.8, -2)], closed=True,
                                 facecolor=theme.BAR_FRFLOW, edgecolor="none"))
    ax.set_xlim(*xlims(cells))
    ax.set_ylim(-2.8, maxl + 1.2)
    ax.set_yticks([])
    ax.set_xlabel("Post mile", fontsize=9)
    ax.tick_params(labelsize=8)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)


def cell_edges(cells):
    return np.array([c.PMstart for c in cells] + [cells[-1].PMend])


def cell_mids(cells):
    return np.array([(c.PMstart + c.PMend) / 2 for c in cells])
