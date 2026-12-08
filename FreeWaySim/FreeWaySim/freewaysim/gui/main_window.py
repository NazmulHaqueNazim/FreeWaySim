"""FreeWaySim main window (Python counterpart of CTMSIM ctmGUI.m)."""
from __future__ import annotations

import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .. import __version__, config_io
from ..engine import CellParams, Simulator
from ..model import Config, sample_config
from ..speed_models import MODELS
from . import dialogs, theme
from .drawing import cell_edges, cell_mids, draw_road_strip, state_colors, xlims
from .table_editor import copy_cell_values, fit_to_screen

VIEWS = [("flow_density", "Flows and densities"),
         ("flow_speed", "Flows and speeds"),
         ("onramp", "On-ramp demands, flows and queues"),
         ("offramp", "Off-ramp flows and split ratios"),
         ("vht_vmt", "VHT, delay and VMT")]
AGGS = [("traveltime", "Travel time", "Travel time (min)"),
        ("tvh", "Vehicle hours traveled", "VHT (veh·h)"),
        ("tvm", "Vehicle miles traveled", "VMT (veh·mi)"),
        ("cdelay", "Delay", "Delay (veh·h)"),
        ("cploss", "Productivity loss", "Prod. loss (lane·mi·h)")]
CFG_TYPES = [("FreeWaySim configuration", "*.json *.mat"), ("JSON", "*.json"),
             ("MATLAB", "*.mat"), ("All files", "*.*")]
SIM_TYPES = [("FreeWaySim simulation", "*.npz")]


def _steps(edges, vals):
    """Coordinates for a piecewise-constant line over cells."""
    xs = np.repeat(edges, 2)[1:-1]
    ys = np.repeat(vals, 2)
    return xs, ys


def _legend(ax):
    """Framed legend with head-room above the tallest bar."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(0, max(hi, 1e-9) * 1.32)
    ax.legend(fontsize=7, loc="upper right", ncol=3, frameon=True, framealpha=0.9,
              edgecolor="none")


def _style(ax, small=False):
    ax.grid(True, alpha=0.25, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7 if small else 8)


class CTMSimApp:
    def __init__(self, master=None, config: Config = None, path: str = None):
        if master is None:
            self.win = tk.Tk()
            theme.apply(self.win)
        else:
            self.win = tk.Toplevel(master)
        self.win.title("FreeWaySim")
        fit_to_screen(self.win, 1240, 860)
        self.win.minsize(900, 620)
        self.win.configure(background=theme.CONCRETE)

        self.cfg = config if config is not None else sample_config()
        self.path = path
        self.sim = Simulator(self.cfg)
        self.running = False
        self.saved = True
        self._after = None
        self._updating = False
        self._aw = None

        self.view = tk.StringVar(value="flow_density")
        self.contours = tk.BooleanVar(value=False)
        self.agg = tk.StringVar(value="traveltime")
        self.model = tk.StringVar(value=self.cfg.speedModel)
        self.traffic = tk.StringVar(value=self.cfg.model)
        self.auto = {k: tk.BooleanVar(value=v) for k, v in self.sim.flags.items()}

        self._build_menu()
        self._build_header()
        self._build_bottom()          # packed at the bottom first so it is never clipped
        self._build_plots()
        self._apply_config_to_ui()
        self.win.protocol("WM_DELETE_WINDOW", self._exit)
        self.win.bind_all("<Control-o>", lambda e: self._open_config())
        self.win.bind_all("<Control-s>", lambda e: self._save_simulation())

    @property
    def cells(self):
        return self.cfg.cells

    # ================================================================ UI
    def _build_menu(self):
        m = tk.Menu(self.win)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="New demo freeway", command=self._new_demo)
        f.add_command(label="Open configuration…", accelerator="Ctrl+O", command=self._open_config)
        f.add_command(label="Save configuration as…", command=self._save_config)
        f.add_separator()
        f.add_command(label="Load simulation…", command=self._load_simulation)
        f.add_command(label="Save simulation…", accelerator="Ctrl+S", command=self._save_simulation)
        f.add_command(label="Export results to MATLAB (.mat)…", command=self._export_mat)
        f.add_command(label="Export results to CSV…", command=self._export_csv)
        f.add_separator()
        f.add_command(label="Exit", command=self._exit)
        m.add_cascade(label="File", menu=f)

        e = tk.Menu(m, tearoff=0)
        e.add_command(label="Settings…", command=self._edit_settings)
        e.add_command(label="Fundamental diagrams…", command=self._edit_fd)
        e.add_command(label="Demand and off-ramp profiles…", command=self._edit_profiles)
        e.add_command(label="Ramp data and initial densities…", command=self._edit_ramp_data)
        e.add_separator()
        e.add_command(label="On-ramp parameters…", command=self._edit_or_params)
        e.add_command(label="On-ramp controllers…", command=self._edit_controllers)
        e.add_command(label="Off-ramp parameters…", command=self._edit_fr_params)
        e.add_command(label="Incidents and capacity events…", command=self._edit_events)
        e.add_command(label="Variable speed limits (METANET)…", command=self._edit_vsl)
        e.add_separator()
        e.add_command(label="Freeway editor…", command=self._edit_freeway)
        m.add_cascade(label="Edit", menu=e)

        v = tk.Menu(m, tearoff=0)
        for key, label in VIEWS:
            v.add_radiobutton(label=label, value=key, variable=self.view,
                              command=self._redraw)
        v.add_separator()
        v.add_checkbutton(label="Time-series contours", variable=self.contours,
                          command=self._relayout)
        v.add_separator()
        for key, label, _ in AGGS:
            v.add_radiobutton(label=f"Aggregate: {label}", value=key, variable=self.agg,
                              command=self._draw_agg)
        m.add_cascade(label="View", menu=v)

        a = tk.Menu(m, tearoff=0)
        self.auto_menu = a
        a.add_checkbutton(label="On-ramp demand profile", variable=self.auto["auto_demand"],
                          command=self._auto_changed)
        a.add_checkbutton(label="On-ramp control", variable=self.auto["auto_control"],
                          command=self._auto_changed)
        a.add_checkbutton(label="On-ramp queue control", variable=self.auto["queue_control"],
                          command=self._auto_changed)
        a.add_separator()
        a.add_checkbutton(label="Off-ramp split-ratio profile", variable=self.auto["auto_beta"],
                          command=lambda: self._auto_changed("auto_beta"))
        a.add_checkbutton(label="Off-ramp flow profile", variable=self.auto["auto_frflow"],
                          command=lambda: self._auto_changed("auto_frflow"))
        m.add_cascade(label="Auto", menu=a)

        mo = tk.Menu(m, tearoff=0)
        mo.add_radiobutton(label="Cell Transmission Model (CTM)", value="ctm",
                           variable=self.traffic, command=self._traffic_model_changed)
        mo.add_radiobutton(label="METANET (second-order)", value="metanet",
                           variable=self.traffic, command=self._traffic_model_changed)
        mo.add_separator()
        mo.add_command(label="METANET parameters…", command=self._edit_metanet)
        mo.add_separator()
        for mod in MODELS.values():
            mo.add_radiobutton(label=f"CTM speeds: {mod.label}", value=mod.name,
                               variable=self.model, command=self._model_changed)
        m.add_cascade(label="Model", menu=mo)

        an = tk.Menu(m, tearoff=0)
        an.add_command(label="Performance report", command=lambda: self._analysis("performance"))
        an.add_command(label="Run diagnostics", command=lambda: self._analysis("diagnostics"))
        an.add_command(label="Scenario comparison", command=lambda: self._analysis("scenarios"))
        an.add_command(label="Compare with field data", command=lambda: self._analysis("field"))
        an.add_separator()
        an.add_command(label="Verification benchmarks", command=lambda: self._analysis("benchmarks"))
        m.add_cascade(label="Analysis", menu=an)

        h = tk.Menu(m, tearoff=0)
        h.add_command(label="Quick start", command=self._quick_start)
        h.add_command(label="User guide (PDF)", command=self._user_guide)
        h.add_separator()
        h.add_command(label="About FreeWaySim", command=self._about)
        m.add_cascade(label="Help", menu=h)
        self.win.config(menu=m)

    def _build_header(self):
        bar = ttk.Frame(self.win, style="Sign.TFrame", padding=(16, 8))
        bar.pack(fill="x")
        self.title_lbl = ttk.Label(bar, style="SignTitle.TLabel")
        self.title_lbl.pack(side="left")
        self.dir_lbl = ttk.Label(bar, style="SignTitle.TLabel")
        self.dir_lbl.pack(side="left", padx=(14, 0))
        right = ttk.Frame(bar, style="Sign.TFrame")
        right.pack(side="right")
        self.clock = ttk.Label(right, style="SignClock.TLabel", text="00:00")
        self.clock.pack(side="right")
        self.meta = ttk.Label(right, style="SignSmall.TLabel", justify="right")
        self.meta.pack(side="right", padx=(0, 14))

    def _build_plots(self):
        box = ttk.Frame(self.win, style="Concrete.TFrame", padding=(10, 8, 10, 0))
        box.pack(fill="both", expand=True)
        inner = ttk.Frame(box)
        inner.pack(fill="both", expand=True)
        self.fig = Figure(figsize=(10, 5.2), dpi=90)
        self.canvas = FigureCanvasTkAgg(self.fig, master=inner)
        tb = NavigationToolbar2Tk(self.canvas, inner, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._layout_figure()

    def _build_bottom(self):
        row = ttk.Frame(self.win, style="Concrete.TFrame", padding=(10, 8))
        row.pack(side="bottom", fill="x")
        aggf = ttk.Frame(row, padding=4)
        aggf.pack(side="left", fill="y")
        self.afig = Figure(figsize=(3.7, 2.15), dpi=90)
        self.aax = self.afig.add_subplot(111)
        self.acanvas = FigureCanvasTkAgg(self.afig, master=aggf)
        self.acanvas.get_tk_widget().pack(fill="both", expand=True)

        # on-ramps
        orf = ttk.LabelFrame(row, text="On-ramps", padding=8)
        orf.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.or_list = self._listbox(orf)
        self.or_list.bind("<<ListboxSelect>>", lambda e: self._or_selected())
        ctl = ttk.Frame(orf)
        ctl.pack(fill="x", pady=(6, 0))
        ttk.Label(ctl, text="Flow (vph)").pack(side="left")
        self.or_val = tk.StringVar()
        self.or_entry = ttk.Entry(ctl, textvariable=self.or_val, width=9)
        self.or_entry.pack(side="left", padx=6)
        self.or_entry.bind("<Return>", lambda e: self._or_entry())
        self.or_scale = ttk.Scale(ctl, from_=0, to=1, command=self._or_scale)
        self.or_scale.pack(side="left", fill="x", expand=True)
        self.or_hint = ttk.Label(orf, style="Muted.TLabel")
        self.or_hint.pack(anchor="w")

        # off-ramps
        frf = ttk.LabelFrame(row, text="Off-ramps", padding=8)
        frf.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.fr_list = self._listbox(frf)
        self.fr_list.bind("<<ListboxSelect>>", lambda e: self._fr_selected())
        ctl = ttk.Frame(frf)
        ctl.pack(fill="x", pady=(6, 0))
        ttk.Label(ctl, text="Split ratio").pack(side="left")
        self.fr_val = tk.StringVar()
        self.fr_entry = ttk.Entry(ctl, textvariable=self.fr_val, width=9)
        self.fr_entry.pack(side="left", padx=6)
        self.fr_entry.bind("<Return>", lambda e: self._fr_entry())
        self.fr_scale = ttk.Scale(ctl, from_=0, to=1, command=self._fr_scale)
        self.fr_scale.pack(side="left", fill="x", expand=True)
        self.fr_hint = ttk.Label(frf, style="Muted.TLabel")
        self.fr_hint.pack(anchor="w")

        # run controls
        btn = ttk.Frame(row, padding=(10, 4, 2, 4))
        btn.pack(side="left", fill="y")
        self.run_btn = ttk.Button(btn, text="Run", style="Primary.TButton", command=self._run)
        self.run_btn.pack(fill="x", pady=2)
        self.step_btn = ttk.Button(btn, text="Step", command=self._step_once)
        self.step_btn.pack(fill="x", pady=2)
        self.stop_btn = ttk.Button(btn, text="Stop", style="Stop.TButton", command=self._stop)
        self.stop_btn.pack(fill="x", pady=2)
        self.clear_btn = ttk.Button(btn, text="Clear", command=self._clear)
        self.clear_btn.pack(fill="x", pady=2)
        self.status = ttk.Label(btn, style="Muted.TLabel", wraplength=130, justify="left")
        self.status.pack(fill="x", pady=(6, 0))

    def _listbox(self, parent):
        fr = ttk.Frame(parent)
        fr.pack(fill="both", expand=True)
        lb = tk.Listbox(fr, height=6, exportselection=False, activestyle="none",
                        highlightthickness=0, borderwidth=1, relief="solid",
                        selectbackground="#CFE6DA", selectforeground=theme.ASPHALT)
        sb = ttk.Scrollbar(fr, orient="vertical", command=lb.yview)
        lb.configure(yscrollcommand=sb.set)
        lb.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        return lb

    # ========================================================== layout
    def _layout_figure(self):
        fig = self.fig
        fig.clear()
        kw = dict(left=0.07, top=0.97, bottom=0.115, hspace=0.14)
        if self.contours.get():
            gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.2], width_ratios=[1, 0.018],
                                  right=0.93, wspace=0.03, **kw)
            self.cax = (fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]))
        else:
            gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.2], right=0.985, **kw)
            self.cax = None
        self.ax_top = fig.add_subplot(gs[0, 0])
        self.ax_bot = fig.add_subplot(gs[1, 0], sharex=self.ax_top)
        self.ax_road = fig.add_subplot(gs[2, 0], sharex=self.ax_top)

    def _relayout(self):
        self._layout_figure()
        self._redraw()

    # ========================================================== drawing
    def _redraw(self):
        self._draw_main()
        self._draw_agg()
        self._update_header()
        self._refresh_ramp_values()

    def _draw_main(self):
        h, cells = self.sim.history, self.cells
        for ax in (self.ax_top, self.ax_bot):
            ax.clear()
        if self.cax:
            for c in self.cax:
                c.clear()
        view = self.view.get()
        if self.contours.get():
            self._draw_contours(view)
        else:
            self._draw_profiles(view)
        colors = None
        if len(h):
            colors = state_colors(h.density[-1], h.flow[-1], self.sim.critical_densities(),
                                  self.sim.capacities(), self.cfg.yoColorRatio)
        sel_or = self._or_index()
        sel_fr = self._fr_index()
        draw_road_strip(self.ax_road, cells, colors,
                        sel_or if sel_or is not None and 0 <= sel_or < len(cells) else None,
                        sel_fr, [int(e["cell"]) - 1 for e in self.sim.active_events()])
        self.ax_road.set_xlabel("Post mile", fontsize=9)
        self.ax_road.tick_params(labelsize=8)
        for ax in (self.ax_top, self.ax_bot):
            ax.set_xlim(*xlims(cells))
            ax.tick_params(labelbottom=False)
        self.canvas.draw_idle()

    def _draw_profiles(self, view):
        h, cells, sim = self.sim.history, self.cells, self.sim
        E, M = cell_edges(cells), cell_mids(cells)
        L = np.array([c.length for c in cells])
        P = sim._apply_events(CellParams(cells))
        top, bot = self.ax_top, self.ax_bot
        last = (lambda q: getattr(h, q)[-1]) if len(h) else None
        per = f"per {sim.plot_period * sim.TS * 60:.3g} min"

        if view in ("flow_density", "flow_speed"):
            top.plot(*_steps(E, sim.capacities(with_events=True)), color=theme.LINE_LIMIT, lw=1.2,
                     label="Capacity")
            if last:
                fl = last("flow")
                out = last("speed")[-1] * last("density")[-1]
                top.plot(E, np.append(fl, out), "-o", color=theme.LINE_FLOW, ms=3.5, lw=1.4,
                         label="Mainline flow")
            top.set_ylabel("Flow (vph)", fontsize=9)
            top.set_ylim(bottom=0)
            if view == "flow_density":
                bot.plot(*_steps(E, sim.critical_densities()), color=theme.LINE_LIMIT, lw=1.2,
                         label="Critical density")
                if last:
                    bot.plot(M, last("density"), "-o", color=theme.LINE_DENSITY, ms=3.5, lw=1.4)
                bot.set_ylabel("Density (vpm)", fontsize=9)
            else:
                vf = sim.free_speeds()
                bot.plot(*_steps(E, vf), color=theme.LINE_LIMIT, lw=1.2, label="Free-flow speed")
                vsl = sim.active_vsl() if sim.is_metanet else None
                if vsl is not None:
                    bot.plot(*_steps(E, np.where(np.isfinite(vsl), vsl, np.nan)),
                             color=theme.CONG_NEAR, ls="--", lw=1.6, label="Speed limit")
                    bot.legend(fontsize=7, loc="lower right", frameon=False)
                if last:
                    bot.plot(M, last("speed"), "-o", color=theme.LINE_DENSITY, ms=3.5, lw=1.4)
                bot.set_ylabel("Speed (mph)", fontsize=9)
            bot.set_ylim(bottom=0)
        elif view == "onramp":
            W = 0.86 * L
            if last:
                top.bar(M, last("demand"), width=W, color=theme.BAR_DEMAND, label="Demand")
                top.bar(M, last("orflow"), width=0.5 * W, color=theme.BAR_FLOW, label="Flow")
                bot.bar(M, last("orqueue"), width=W, color=theme.BAR_QUEUE, label="Queue")
            q = np.where(P.has_or, P.ORqsize, np.nan)
            bot.plot(M, q, "_", color=theme.ASPHALT, ms=14, mew=1.6, label="Max queue")
            top.set_ylabel("On-ramp (vph)", fontsize=9)
            bot.set_ylabel("Queue (veh)", fontsize=9)
            _legend(top)
            _legend(bot)
        elif view == "offramp":
            W = 0.86 * L
            if last:
                top.bar(M, last("frflow"), width=W, color=theme.BAR_FRFLOW)
                bot.bar(M, last("frbeta"), width=W, color=theme.BAR_BETA)
            top.set_ylabel("Off-ramp flow (vph)", fontsize=9)
            bot.set_ylabel("Split ratio", fontsize=9)
        else:  # vht_vmt
            W = 0.86 * L
            mx = sim.capacities() * L * sim.plot_period * sim.TS
            bot.bar(M, mx, width=W, facecolor="none", edgecolor=theme.MUTED, lw=1,
                    label="Max VMT (at capacity)")
            if last:
                top.bar(M, last("vht"), width=W, color=theme.BAR_VHT, label="VHT")
                top.bar(M, last("delay"), width=W, color=theme.BAR_DELAY, label="Delay portion")
                bot.bar(M, last("vmt"), width=0.7 * W, color=theme.BAR_VMT, label="VMT")
            top.set_ylabel(f"VHT {per}", fontsize=9)
            bot.set_ylabel(f"VMT {per}", fontsize=9)
            _legend(top)
            _legend(bot)
        for ax in (top, bot):
            _style(ax)
            ax.set_ylim(bottom=0)

    def _draw_contours(self, view):
        h, cells = self.sim.history, self.cells
        pairs = {"flow_density": (("flow", "Flow (vph)", "viridis"),
                                  ("density", "Density (vpm)", "turbo")),
                 "flow_speed": (("flow", "Flow (vph)", "viridis"),
                                ("speed", "Speed (mph)", "RdYlGn")),
                 "onramp": (("orflow", "On-ramp flow (vph)", "viridis"),
                            ("orqueue", "Queue (veh)", "magma_r")),
                 "offramp": (("frflow", "Off-ramp flow (vph)", "viridis"),
                             ("frbeta", "Split ratio", "cividis")),
                 "vht_vmt": (("vht", "VHT", "magma_r"), ("vmt", "VMT", "viridis"))}[view]
        E = cell_edges(cells)
        for ax, cax, (q, label, cmap) in zip((self.ax_top, self.ax_bot), self.cax, pairs):
            _style(ax)
            ax.grid(False)
            ax.set_ylabel("Time (h)", fontsize=9)
            if len(h) < 2:
                cax.set_axis_off()
                continue
            t = np.asarray(h.time_min) / 60.0
            dt = t[-1] - t[-2]
            te = np.append(t, t[-1] + dt)
            data = h.array(q)
            mesh = ax.pcolormesh(E, te, data, cmap=matplotlib.colormaps[cmap], shading="flat")
            cax.set_axis_on()
            cb = self.fig.colorbar(mesh, cax=cax)
            cb.set_label(label, fontsize=8)
            cb.ax.tick_params(labelsize=7)
            ax.set_ylim(te[0], te[-1])

    def _draw_agg(self):
        ax, h = self.aax, self.sim.history
        ax.clear()
        key = self.agg.get()
        label = dict((k, l) for k, _, l in AGGS)[key]
        if len(h):
            t = np.asarray(h.time_min) / 60.0
            y = h.array(key)
            ax.plot(t, y, color=theme.CONG if key == "traveltime" else theme.SIGN_GREEN, lw=1.5)
        if key == "traveltime":
            fftt = 60.0 * float(np.sum(np.array([c.length for c in self.cells]) /
                                       self.sim.free_speeds()))
            ax.axhline(fftt, color=theme.MUTED, lw=1, ls="--")
        ax.set_xlabel("Time (h)", fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        _style(ax, small=True)
        self.afig.tight_layout(pad=0.6)
        self.acanvas.draw_idle()

    def _update_header(self):
        sim = self.sim
        self.title_lbl.configure(text=self.cfg.freeway)
        inc = self.cells[-1].PMend >= self.cells[0].PMstart
        self.dir_lbl.configure(text="→" if inc else "←")
        hh, mm = divmod(int(round(sim.time_h * 60)), 60)
        self.clock.configure(text=f"{hh:02d}:{mm:02d}")
        self.meta.configure(text=f"step {max(sim.time_step, 0):,}   Δt {sim.TS * 3600:.3g} s"
                                 f"\n{len(self.cells)} cells, {sim.model_label}")

    # ========================================================== ramps
    def _populate_lists(self):
        self.or_list.delete(0, "end")
        self.or_list.insert("end", "In-flow (mainline demand)")
        for i, c in enumerate(self.cells):
            self.or_list.insert("end", f"{i + 1}  {c.ORname}" if c.has_onramp
                                else f"{i + 1}  (no on-ramp)")
        self.or_list.insert("end", "Out-flow (downstream capacity)")
        self.fr_list.delete(0, "end")
        for i, c in enumerate(self.cells):
            self.fr_list.insert("end", f"{i + 1}  {c.FRname}" if c.has_offramp
                                else f"{i + 1}  (no off-ramp)")
        self.or_list.selection_set(0)
        first_fr = next((i for i, c in enumerate(self.cells) if c.has_offramp), 0)
        self.fr_list.selection_set(first_fr)
        self.fr_list.see(first_fr)
        self._or_selected(redraw=False)
        self._fr_selected(redraw=False)

    def _or_index(self):
        s = self.or_list.curselection()
        return (s[0] - 1) if s else -1           # -1 in-flow, N out-flow

    def _fr_index(self):
        s = self.fr_list.curselection()
        return s[0] if s else None

    def _or_target(self):
        k, N = self._or_index(), len(self.cells)
        maxf = max(c.FDfmax for c in self.cells)
        if k < 0:
            return "inflow", self.sim.inflow, maxf, True
        if k >= N:
            return "outflow", self.sim.outflow, maxf, True
        c = self.cells[k]
        return "cell", c.ORflow, max(c.ORfmax, 1.0), c.has_onramp

    def _set_entry(self, var, entry, value, enabled):
        if self.win.focus_get() is not entry:
            var.set("" if value is None else f"{value:.5g}")
        entry.configure(state="normal" if enabled else "disabled")

    def _or_selected(self, redraw=True):
        kind, val, hi, ok = self._or_target()
        self._updating = True
        self.or_scale.configure(to=hi)
        self.or_scale.set(val if ok else 0)
        self.or_scale.state(["!disabled"] if ok else ["disabled"])
        self._set_entry(self.or_val, self.or_entry, val if ok else None, ok)
        self._updating = False
        self._ramp_hints()
        if redraw:
            self._draw_main()

    def _fr_selected(self, redraw=True):
        i = self._fr_index()
        if i is None:
            return
        c = self.cells[i]
        self._updating = True
        self.fr_scale.set(c.FRbeta if c.has_offramp else 0)
        self.fr_scale.state(["!disabled"] if c.has_offramp else ["disabled"])
        self._set_entry(self.fr_val, self.fr_entry, c.FRbeta if c.has_offramp else None,
                        c.has_offramp)
        self._updating = False
        self._ramp_hints()
        if redraw:
            self._draw_main()

    def _ramp_hints(self):
        f = self.sim.flags
        prof = f["auto_demand"] and self.cfg.demandProfile is not None
        self.or_hint.configure(text="Values follow the demand profile (Auto menu)." if prof
                               else "Edit a value and press Enter, or drag the slider.")
        bprof = (f["auto_beta"] and self.cfg.betaProfile is not None) or \
                (f["auto_frflow"] and self.cfg.frflowProfile is not None)
        self.fr_hint.configure(text="Values follow the off-ramp profile (Auto menu)." if bprof
                               else "Edit a value and press Enter, or drag the slider.")

    def _apply_or(self, v):
        kind, _, hi, ok = self._or_target()
        if not ok:
            return
        v = max(0.0, v)
        if kind == "inflow":
            self.sim.inflow = v
        elif kind == "outflow":
            self.sim.outflow = v
        else:
            self.cells[self._or_index()].ORflow = min(v, hi)
        self.saved = False

    def _or_entry(self):
        try:
            self._apply_or(float(self.or_val.get()))
        except ValueError:
            self.win.bell()
        self._or_selected(redraw=False)

    def _or_scale(self, val):
        if not self._updating:
            self._apply_or(float(val))
            self.or_val.set(f"{float(val):.5g}")

    def _apply_fr(self, v):
        i = self._fr_index()
        if i is None or not self.cells[i].has_offramp:
            return
        self.cells[i].FRbeta = min(max(v, 0.0), 1.0)
        self.saved = False

    def _fr_entry(self):
        try:
            self._apply_fr(float(self.fr_val.get()))
        except ValueError:
            self.win.bell()
        self._fr_selected(redraw=False)

    def _fr_scale(self, val):
        if not self._updating:
            self._apply_fr(float(val))
            self.fr_val.set(f"{float(val):.4g}")

    def _refresh_ramp_values(self):
        self._or_selected(redraw=False)
        self._fr_selected(redraw=False)

    # ========================================================== auto menu
    def _auto_changed(self, which=None):
        a, cfg = self.auto, self.cfg
        if which == "auto_beta" and a["auto_beta"].get():
            a["auto_frflow"].set(False)
        if which == "auto_frflow" and a["auto_frflow"].get():
            a["auto_beta"].set(False)
        if not a["auto_demand"].get():
            a["auto_control"].set(False)
        if not a["auto_control"].get():
            a["queue_control"].set(False)
        for k, var in a.items():
            self.sim.flags[k] = bool(var.get())
        self._sync_auto_menu()
        self._ramp_hints()

    def _sync_auto_menu(self):
        a, cfg, m = self.auto, self.cfg, self.auto_menu
        st = lambda ok: "normal" if ok else "disabled"    # noqa: E731
        m.entryconfig(0, state=st(cfg.demandProfile is not None))
        m.entryconfig(1, state=st(a["auto_demand"].get() and cfg.demandProfile is not None))
        m.entryconfig(2, state=st(a["auto_control"].get()))
        m.entryconfig(4, state=st(cfg.betaProfile is not None))
        m.entryconfig(5, state=st(cfg.frflowProfile is not None))

    def _model_changed(self):
        self.cfg.speedModel = self.model.get()
        self.sim.update_timing()
        self.saved = False
        self._redraw()

    # ========================================================== run loop
    def _set_running(self, running, status=""):
        self.running = running
        self.run_btn.state(["disabled"] if running else ["!disabled"])
        self.step_btn.state(["disabled"] if running else ["!disabled"])
        self.stop_btn.state(["!disabled"] if running else ["disabled"])
        self.status.configure(text=status or ("Running" if running else "Stopped"))

    def _limit_reached(self):
        return self.sim.time_h >= self.cfg.maxSimTime - 1e-12

    def _run(self):
        if self.running:
            return
        if self._limit_reached():
            messagebox.showinfo("Time limit reached",
                                f"The simulation reached {self.cfg.maxSimTime:g} h. Press Clear "
                                "to start over or raise the limit in Edit > Settings.",
                                parent=self.win)
            return
        self.sim.profile_finished = False
        self.saved = False
        self._set_running(True)
        self._tick()

    def _advance(self, budget_s):
        t_end = time.perf_counter() + budget_s
        while True:
            rec = self.sim.step()
            if rec or self.sim.profile_finished or self._limit_reached():
                return rec
            if time.perf_counter() > t_end:
                return False

    def _tick(self):
        if not self.running:
            return
        try:
            rec = self._advance(0.25)
        except Exception as exc:                          # noqa: BLE001
            self._set_running(False, "Stopped by an error")
            messagebox.showerror("Simulation error", f"{type(exc).__name__}: {exc}",
                                 parent=self.win)
            raise
        if rec:
            self._redraw()
        else:
            self._update_header()
        if self.sim.profile_finished:
            self._set_running(False, "Demand profile finished")
            self._redraw()
            return
        if self._limit_reached():
            self._set_running(False, f"Reached {self.cfg.maxSimTime:g} h")
            self._redraw()
            return
        delay = int(self.cfg.timeout * 1000) if rec else 1
        self._after = self.win.after(max(delay, 1), self._tick)

    def _step_once(self):
        if self.running:
            return
        self.saved = False
        self._advance(5.0)
        self._redraw()
        self.status.configure(text="Stopped")

    def _stop(self):
        if self._after is not None:
            self.win.after_cancel(self._after)
            self._after = None
        if self.running:
            self._set_running(False, "Stopped")

    def _clear(self):
        if self.running:
            self.sim.clear_history()          # keep state, drop history (as in CTMSIM)
        else:
            self.sim.reset()
            self.status.configure(text="Ready")
        self._redraw()

    def _require_stopped(self):
        if self.running:
            messagebox.showinfo("Simulation running", "Stop the simulation first.",
                                parent=self.win)
            return False
        return True

    # ========================================================== editors
    def _cells_changed(self, ramp_values=False):
        self.sim.update_timing()
        if ramp_values:
            self.sim.snapshot_ramp_values()
        self.saved = False
        self._populate_lists()
        self._redraw()

    def _edit_settings(self):
        if not self._require_stopped():
            return
        dialogs.SettingsDialog(self.win, self.cfg, self.sim.cfl_limit(), on_ok=self._settings_ok)

    def _settings_ok(self):
        self.model.set(self.cfg.speedModel)
        self.sim.update_timing()
        self.saved = False
        self._redraw()

    def _edit_fd(self):
        if self._require_stopped():
            dialogs.fundamental_diagram_dialog(
                self.win, self.cells,
                lambda cells, ex: (copy_cell_values(self.cells, cells), self._cells_changed()))

    def _edit_ramp_data(self):
        if not self._require_stopped():
            return

        def ok(cells, ex):
            copy_cell_values(self.cells, cells)
            self.sim.inflow, self.sim.outflow = ex["inflow"], ex["outflow"]
            self.cfg.initialDensities = ex["initialDensities"]
            self._cells_changed(ramp_values=True)
            if not self.sim.started:
                self.sim.reset()
                self._redraw()
        init = self.cfg.initialDensities or [c.FDrhocrit for c in self.cells]
        dialogs.ramp_data_dialog(self.win, self.cells, self.sim.inflow, self.sim.outflow, ok,
                                 initial=init)

    def _edit_profiles(self):
        if not self._require_stopped():
            return

        def changed():
            self.sim.update_timing()
            for k, attr in (("auto_demand", "demandProfile"), ("auto_beta", "betaProfile"),
                            ("auto_frflow", "frflowProfile")):
                if getattr(self.cfg, attr) is None:
                    self.auto[k].set(False)
            if self.cfg.demandProfile is not None and not self.sim.started:
                self.auto["auto_demand"].set(True)
            self._auto_changed()
            self.saved = False
        dialogs.ProfilesDialog(self.win, self.cfg, changed)

    def _edit_or_params(self):
        if self._require_stopped():
            dialogs.onramp_params_dialog(
                self.win, self.cells,
                lambda cells, ex: (copy_cell_values(self.cells, cells), self._cells_changed()))

    def _edit_fr_params(self):
        if self._require_stopped():
            dialogs.offramp_params_dialog(
                self.win, self.cells,
                lambda cells, ex: (copy_cell_values(self.cells, cells), self._cells_changed()))

    def _edit_controllers(self):
        if self._require_stopped():
            dialogs.ControllerDialog(
                self.win, self.cells,
                lambda cells: (copy_cell_values(self.cells, cells), self._cells_changed()))

    def _traffic_model_changed(self):
        new = self.traffic.get()
        if new == self.cfg.model:
            return
        if self.running:
            self.traffic.set(self.cfg.model)
            messagebox.showinfo("Simulation running", "Stop the simulation first.",
                                parent=self.win)
            return
        if len(self.sim.history) > 1 and not messagebox.askyesno(
                "Switch traffic model", "Switching the model restarts the simulation from "
                "time 0. Save it first if you need it. Switch now?", parent=self.win):
            self.traffic.set(self.cfg.model)
            return
        self.cfg.model = new
        self.sim.reset()
        self.saved = False
        self._set_running(False, "Ready")
        self._redraw()

    def _edit_metanet(self):
        if not self._require_stopped():
            return

        def ok(m):
            self.cfg.metanet = m
            self.saved = False
            if self.sim.is_metanet and not self.sim.started:
                self.sim.reset()
            else:
                self.sim.update_timing()
            self._redraw()
        dialogs.MetanetDialog(self.win, self.cfg, ok)

    def _edit_vsl(self):
        if not self._require_stopped():
            return

        def ok(rows):
            self.cfg.vsl = rows
            self.saved = False
            self._redraw()
        dialogs.VSLDialog(self.win, self.cfg, ok)

    def _edit_events(self):
        if not self._require_stopped():
            return

        def ok(events):
            self.cfg.events = events
            self.saved = False
            self._redraw()
        dialogs.EventsDialog(self.win, self.cfg, ok)

    def _analysis(self, tab):
        from .analysis_window import AnalysisWindow
        if self._aw is None or not self._aw.win.winfo_exists():
            self._aw = AnalysisWindow(self, tab)
        else:
            self._aw.show(tab)

    def _quick_start(self):
        from .help_window import show_markdown
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        show_markdown(self.win, "FreeWaySim quick start", os.path.join(root, "README.md"))

    def _user_guide(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        pdf = os.path.join(root, "docs", "FreeWaySim_User_Guide.pdf")
        if os.path.exists(pdf):
            import webbrowser
            webbrowser.open(f"file://{pdf}")
        else:
            messagebox.showinfo(
                "User guide",
                "The full walkthrough is the 'FreeWaySim User Guide' document. Export it to "
                f"PDF and save it as\n{pdf}\nto open it from here. Help > Quick start covers "
                "the essentials.", parent=self.win)

    def _edit_freeway(self):
        if not self._require_stopped():
            return
        from .fwconfig import FreewayEditor
        FreewayEditor(master=self.win, config=self._config_snapshot(), path=self.path,
                      on_use=lambda cfg: self._set_config(cfg, self.path, ask=False))

    # ========================================================== files
    def _config_snapshot(self) -> Config:
        """Configuration as it stands at the start of a run (initial ramp values)."""
        cfg = self.cfg.copy()
        for c, f, b in zip(cfg.cells, self.sim.initial_orflows, self.sim.initial_betas):
            c.ORflow, c.FRbeta = f, b
        cfg.inflow, cfg.outflow = self.sim.inflow, self.sim.outflow
        return cfg

    def _confirm_discard(self):
        if self.saved or not len(self.sim.history):
            return True
        ans = messagebox.askyesnocancel("Save simulation?",
                                        "Save the current simulation before continuing?",
                                        parent=self.win)
        if ans is None:
            return False
        if ans:
            return self._save_simulation()
        return True

    def _set_config(self, cfg, path, ask=True, sim=None):
        self._stop()
        if ask and not self._confirm_discard():
            return
        self.cfg, self.path = cfg, path
        self.sim = sim if sim is not None else Simulator(cfg)
        for k, var in self.auto.items():
            var.set(self.sim.flags[k])
        self.model.set(cfg.speedModel)
        self.traffic.set(cfg.model)
        self.saved = sim is not None
        self._apply_config_to_ui()

    def _apply_config_to_ui(self):
        self._populate_lists()
        self._sync_auto_menu()
        self._set_running(False, "Ready" if not len(self.sim.history) else "Stopped")
        name = os.path.basename(self.path) if self.path else self.cfg.freeway
        self.win.title(f"FreeWaySim  {name}")
        self._layout_figure()
        self._redraw()

    def _new_demo(self):
        self._set_config(sample_config(), None)

    def _open_config(self):
        if not self._require_stopped():
            return
        p = filedialog.askopenfilename(parent=self.win, filetypes=CFG_TYPES)
        if not p:
            return
        try:
            cfg = config_io.load_config(p)
        except Exception as exc:                          # noqa: BLE001
            messagebox.showerror("Cannot open configuration", str(exc), parent=self.win)
            return
        self._set_config(cfg, p)

    def _save_config(self):
        p = filedialog.asksaveasfilename(parent=self.win, defaultextension=".json",
                                         filetypes=CFG_TYPES)
        if p:
            try:
                config_io.save_config(self._config_snapshot(), p)
                self.path = p
            except Exception as exc:                      # noqa: BLE001
                messagebox.showerror("Cannot save configuration", str(exc), parent=self.win)

    def _save_simulation(self):
        if not self._require_stopped():
            return False
        p = filedialog.asksaveasfilename(parent=self.win, defaultextension=".npz",
                                         filetypes=SIM_TYPES)
        if not p:
            return False
        config_io.save_simulation(self.sim, p)
        self.saved = True
        return True

    def _load_simulation(self):
        if not self._require_stopped():
            return
        p = filedialog.askopenfilename(parent=self.win, filetypes=SIM_TYPES)
        if not p:
            return
        try:
            sim = config_io.load_simulation(p)
        except Exception as exc:                          # noqa: BLE001
            messagebox.showerror("Cannot load simulation", str(exc), parent=self.win)
            return
        self._set_config(sim.cfg, p, sim=sim)

    def _export_mat(self):
        if not len(self.sim.history):
            messagebox.showinfo("Nothing to export", "Run the simulation first.", parent=self.win)
            return
        p = filedialog.asksaveasfilename(parent=self.win, defaultextension=".mat",
                                         filetypes=[("MATLAB", "*.mat")])
        if p:
            config_io.export_results_mat(self.sim, p)

    def _export_csv(self):
        if not len(self.sim.history):
            messagebox.showinfo("Nothing to export", "Run the simulation first.", parent=self.win)
            return
        d = filedialog.askdirectory(parent=self.win, title="Folder for CSV files")
        if d:
            config_io.export_results_csv(self.sim, d)

    def _about(self):
        messagebox.showinfo(
            "About FreeWaySim",
            f"FreeWaySim {__version__}\n\nMacroscopic freeway simulator based on the "
            "Asymmetric Cell Transmission Model.\n\nIts simulation engine is a verified "
            "Python port of CTMSIM by Alex Kurzhanskiy (UC Berkeley, TOPL project) and "
            "reproduces the MATLAB code to machine precision; see README.md for the few "
            "deliberate differences.", parent=self.win)

    def _exit(self):
        self._stop()
        if not self._confirm_discard():
            return
        self.win.destroy()

    def mainloop(self):
        self.win.mainloop()
