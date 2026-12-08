"""
Plot saved simulation results (ports of plotsim.m and plotsim3.m).

    from freewaysim.plotsim import plotsim, plotsim3
    plotsim("mysim.npz", "speed")            # time-space contour
    plotsim("mysim.npz", "vht")              # aggregate over time
    plotsim("mysim.npz", "flow", cells=[3, 4, 5], color="k")   # 1-based cells
    plotsim3("mysim.npz", "density")         # 3-D surface
"""
from __future__ import annotations

import numpy as np

QTY = {  # name -> (history attribute, label, colormap)
    "density": ("density", "Density (vpm)", "turbo"),
    "flow": ("flow", "Flow (vph)", "viridis"),
    "speed": ("speed", "Speed (mph)", "RdYlGn"),
    "demand": ("demand", "On-ramp demand (vph)", "viridis"),
    "orflow": ("orflow", "On-ramp flow (vph)", "viridis"),
    "queue": ("orqueue", "Queue size (veh)", "magma_r"),
    "frflow": ("frflow", "Off-ramp flow (vph)", "viridis"),
    "beta": ("frbeta", "Off-ramp split ratio", "cividis"),
    "vht": ("vht", "VHT", "magma_r"),
    "vmt": ("vmt", "VMT", "viridis"),
    "delay": ("delay", "Delay (veh·h)", "magma_r"),
    "ploss": ("ploss", "Productivity loss (lane·mi·h)", "magma_r"),
}
AGG = {"vht": "tvh", "vmt": "tvm", "delay": "cdelay", "ploss": "cploss"}


def _sim(src):
    if isinstance(src, str):
        from .config_io import load_simulation
        return load_simulation(src)
    return src


def plotsim(src, quantity, cells=None, color="b", show=True):
    import matplotlib.pyplot as plt
    sim = _sim(src)
    h, q = sim.history, quantity.lower()
    t = np.asarray(h.time_min)
    per = f"per {60 * sim.plot_period * sim.TS:.3g} min"
    if q == "ttime":
        plt.figure()
        plt.plot(t, h.traveltime, color=color, lw=2)
        plt.xlabel("Time (min)")
        plt.ylabel("Travel time (min)")
        plt.title(sim.cfg.freeway)
    elif q not in QTY:
        raise ValueError(f"Unknown quantity '{quantity}'. Use one of: ttime, {', '.join(QTY)}")
    elif cells is None and q in AGG:
        plt.figure()
        plt.plot(t, h.array(AGG[q]), color=color, lw=2)
        plt.xlabel("Time (min)")
        plt.ylabel(f"{QTY[q][1]} {per}")
        plt.title(sim.cfg.freeway)
    elif cells is None:
        attr, label, cmap = QTY[q]
        plt.figure()
        pm = sim.cfg.pm_data()
        te = np.append(t, t[-1] + (t[-1] - t[-2] if len(t) > 1 else 1))
        m = plt.pcolormesh(pm, te, h.array(attr), cmap=cmap, shading="flat")
        plt.colorbar(m, label=label)
        plt.xlabel("Post mile")
        plt.ylabel("Time (min)")
        plt.title(f"{sim.cfg.freeway}: {label.split(' (')[0]} time contour")
    else:
        attr, label, _ = QTY[q]
        data = h.array(attr)
        for cn in np.atleast_1d(cells):
            if not 1 <= cn <= data.shape[1]:
                print(f"plotsim: skipping invalid cell number {cn}")
                continue
            plt.figure(f"Cell {cn}")
            plt.plot(t, data[:, cn - 1], color=color, lw=2)
            plt.xlabel("Time (min)")
            plt.ylabel(label if q not in AGG else f"{label} {per}")
            plt.title(f"Cell {cn}")
    if show:
        plt.show()


def plotsim3(src, quantity, show=True):
    import matplotlib.pyplot as plt
    sim = _sim(src)
    q = quantity.lower()
    if q not in QTY:
        raise ValueError(f"Unknown quantity '{quantity}'.")
    attr, label, cmap = QTY[q]
    h = sim.history
    pm = sim.cfg.pm_data()
    mids = (pm[:-1] + pm[1:]) / 2
    X, Y = np.meshgrid(mids, np.asarray(h.time_min))
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, h.array(attr), cmap=cmap, linewidth=0, antialiased=True)
    ax.set_xlabel("Post mile")
    ax.set_ylabel("Time (min)")
    ax.set_zlabel(label)
    ax.set_title(f"{sim.cfg.freeway}: {label.split(' (')[0]}")
    if show:
        plt.show()
