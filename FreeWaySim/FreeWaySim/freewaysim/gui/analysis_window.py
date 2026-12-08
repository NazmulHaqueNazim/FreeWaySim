"""Analysis window: performance report, diagnostics, scenarios, field data, benchmarks."""
from __future__ import annotations

import copy
import os
import tkinter as tk
from tkinter import font as tkfont
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .. import analysis, benchmarks, config_io, observed
from .. import controllers as ctl
from . import theme
from .table_editor import fit_to_screen, place_over

TABS = ("performance", "diagnostics", "scenarios", "field", "benchmarks")
LEVEL = {"ok": ("✓", theme.FREE), "info": ("i", theme.LINE_DENSITY),
         "warn": ("!", theme.CONG_NEAR), "fail": ("✗", theme.CONG)}
SCEN_COLORS = ["#22272B", "#2363B5", "#C8323B", "#3BA55C", "#8E44AD", "#EE7B30", "#17A2B8"]


def _fmt(v):
    if isinstance(v, str):
        return v
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}"


def _tree(parent, cols, widths, height=8, anchors=None):
    fr = ttk.Frame(parent)
    t = ttk.Treeview(fr, columns=cols, show="headings", height=height)
    for i, (c, w) in enumerate(zip(cols, widths)):
        t.heading(c, text=c)
        t.column(c, width=w, anchor=(anchors[i] if anchors else ("w" if i == 0 else "e")),
                 stretch=i == len(cols) - 1)
    sb = ttk.Scrollbar(fr, orient="vertical", command=t.yview)
    t.configure(yscrollcommand=sb.set)
    t.pack(side="left", fill="both", expand=True)
    sb.pack(side="left", fill="y")
    return fr, t


def _figure(parent, size=(6.2, 5.0)):
    fig = Figure(figsize=size, dpi=90)
    cv = FigureCanvasTkAgg(fig, master=parent)
    cv.get_tk_widget().pack(fill="both", expand=True)
    return fig, cv


def _style(ax):
    ax.grid(True, alpha=0.25, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


class AnalysisWindow:
    def __init__(self, app, tab="performance"):
        self.app = app
        self.win = tk.Toplevel(app.win)
        self.win.title("FreeWaySim analysis")
        self.win.configure(background=theme.PANEL)
        fit_to_screen(self.win, 1200, 780)
        self.scenarios = []          # (name, Simulator)
        self.obs = None
        self.nb = ttk.Notebook(self.win)
        self.nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.pages = {}
        for key, label, build in (("performance", "Performance", self._build_perf),
                                  ("diagnostics", "Diagnostics", self._build_diag),
                                  ("scenarios", "Scenarios", self._build_scen),
                                  ("field", "Field data", self._build_field),
                                  ("benchmarks", "Verification benchmarks", self._build_bench)):
            f = ttk.Frame(self.nb, padding=10)
            self.nb.add(f, text=label)
            self.pages[key] = f
            build(f)
        self.nb.bind("<<NotebookTabChanged>>", lambda e: self._refresh_current())
        self.show(tab)

    @property
    def sim(self):
        return self.app.sim

    def show(self, tab):
        self.nb.select(TABS.index(tab))
        self._refresh_current()
        self.win.lift()

    def _refresh_current(self):
        key = TABS[self.nb.index(self.nb.select())]
        if key == "performance":
            self._refresh_perf()
        elif key == "diagnostics":
            self._refresh_diag()

    # ======================================================= performance
    def _build_perf(self, f):
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        ttk.Label(bar, text="Measures for the current run, from its recorded history.",
                  style="Muted.TLabel").pack(side="left")
        ttk.Button(bar, text="Export report (CSV)…", command=self._export_report).pack(side="right")
        ttk.Button(bar, text="Refresh", command=self._refresh_perf).pack(side="right", padx=6)
        body = ttk.Frame(f)
        body.pack(fill="both", expand=True, pady=(8, 0))
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        fr, self.perf_tree = _tree(left, ("Measure", "Value", "Unit", "Note"),
                                   (250, 110, 80, 200), height=15, anchors=("w", "e", "w", "w"))
        fr.pack(fill="both", expand=True)
        ttk.Label(left, text="Active bottlenecks (congestion upstream, free flow downstream)"
                  ).pack(anchor="w", pady=(10, 2))
        fr, self.bn_tree = _tree(left, ("Post mile", "Cells", "Active (h)", "First – last",
                                        "Discharge (vph)", "% of capacity", "Likely cause"),
                                 (70, 60, 70, 100, 100, 90, 260), height=5,
                                 anchors=("e", "center", "e", "center", "e", "e", "w"))
        fr.pack(fill="both", expand=True)
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))
        self.perf_fig, self.perf_cv = _figure(right, (5.4, 5.2))

    def _refresh_perf(self):
        sim = self.sim
        for t in (self.perf_tree, self.bn_tree):
            t.delete(*t.get_children())
        self.perf_fig.clear()
        rows = analysis.performance_summary(sim)
        if not rows:
            self.perf_tree.insert("", "end", values=("Run the simulation first.", "", "", ""))
            self.perf_cv.draw_idle()
            return
        for m, v, u, n in rows:
            self.perf_tree.insert("", "end", values=(m, _fmt(v), u, n))
        bns = analysis.find_bottlenecks(sim)
        for b in bns:
            self.bn_tree.insert("", "end", values=(
                f"{b['boundary_pm']:.2f}", f"{b['upstream_cell']}|{b['downstream_cell']}",
                f"{b['active_hours']:.2f}", f"{b['first']} – {b['last']}",
                f"{b['mean_discharge_vph']:,.0f}", f"{100 * b['discharge_over_capacity']:.0f}%",
                b["cause"]))
        if not bns:
            self.bn_tree.insert("", "end", values=("", "", "", "", "", "", "No active bottleneck"))
        cells = analysis.per_cell_table(sim)
        x = np.array([(c["pm_start"] + c["pm_end"]) / 2 for c in cells])
        wdt = 0.85 * np.array([abs(c["pm_end"] - c["pm_start"]) for c in cells])
        ax1 = self.perf_fig.add_subplot(211)
        ax1.bar(x, [c["delay_vh"] for c in cells], width=wdt, color=theme.BAR_DELAY)
        ax1.set_ylabel("Delay (veh·h)", fontsize=9)
        ax1.set_title("Where delay occurs", fontsize=10, loc="left")
        ax2 = self.perf_fig.add_subplot(212, sharex=ax1)
        ax2.bar(x, [c["hours_congested"] for c in cells], width=wdt, color=theme.CONG)
        ax2.set_ylabel("Hours congested", fontsize=9)
        ax2.set_xlabel("Post mile", fontsize=9)
        for ax in (ax1, ax2):
            _style(ax)
            for b in bns:
                ax.axvline(b["boundary_pm"], color=theme.ASPHALT, ls="--", lw=1)
        if bns:
            ax1.text(bns[0]["boundary_pm"], ax1.get_ylim()[1] * 0.95, " bottleneck",
                     fontsize=8, va="top", color=theme.ASPHALT)
        self.perf_fig.tight_layout()
        self.perf_cv.draw_idle()

    def _export_report(self):
        if not len(self.sim.history):
            return
        p = filedialog.asksaveasfilename(parent=self.win, defaultextension=".csv",
                                         filetypes=[("CSV", "*.csv")])
        if p:
            analysis.export_report_csv(self.sim, p)

    # ======================================================= diagnostics
    def _build_diag(self, f):
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        ttk.Label(bar, text="Checks that this run is physically and numerically sound, and "
                            "flags setup problems that distort results.",
                  style="Muted.TLabel").pack(side="left")
        ttk.Button(bar, text="Check again", command=self._refresh_diag).pack(side="right")
        self.diag = tk.Text(f, wrap="word", relief="flat", background="white", padx=14,
                            pady=10, height=20)
        self.diag.pack(fill="both", expand=True, pady=(8, 0))
        base = tkfont.nametofont("TkDefaultFont").cget("family")
        self.diag.configure(font=(base, 10))
        for lvl, (_, col) in LEVEL.items():
            self.diag.tag_configure(lvl, foreground=col, font=(base, 13, "bold"))
        self.diag.tag_configure("title", font=(base, 11, "bold"))
        self.diag.tag_configure("detail", lmargin1=28, lmargin2=28, spacing3=10)

    def _refresh_diag(self):
        t = self.diag
        t.configure(state="normal")
        t.delete("1.0", "end")
        for fnd in analysis.diagnostics(self.sim):
            sym, _ = LEVEL[fnd.level]
            t.insert("end", f" {sym}  ", fnd.level)
            t.insert("end", fnd.title + "\n", "title")
            t.insert("end", fnd.detail + "\n", "detail")
        t.configure(state="disabled")

    # ======================================================= scenarios
    def _build_scen(self, f):
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        for text, cmd in (("Add current run", self._add_current),
                          ("Add saved simulation…", self._add_saved),
                          ("Quick what-if…", self._what_if_dialog),
                          ("Remove selected", self._remove_scen),
                          ("Export CSV…", self._export_scen)):
            ttk.Button(bar, text=text, command=cmd).pack(side="left", padx=(0, 6))
        ttk.Label(f, text="The first scenario is the base; others show their change from it. "
                          "Compare runs over the same period.",
                  style="Muted.TLabel").pack(anchor="w", pady=(6, 0))
        body = ttk.Frame(f)
        body.pack(fill="both", expand=True, pady=(6, 0))
        self.scen_holder = ttk.Frame(body)
        self.scen_holder.pack(side="left", fill="both", expand=True)
        self.scen_tree = None
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))
        self.scen_fig, self.scen_cv = _figure(right, (5.2, 5.2))
        self._refresh_scen()

    def _snapshot(self, sim):
        s = copy.deepcopy(sim)
        s.ctx.sim = s
        return s

    def _add_current(self):
        if not len(self.sim.history):
            messagebox.showinfo("Nothing to add", "Run the simulation first.", parent=self.win)
            return
        name = f"Run {len(self.scenarios) + 1}"
        self.scenarios.append((name, self._snapshot(self.sim)))
        self._refresh_scen()

    def _add_saved(self):
        paths = filedialog.askopenfilenames(parent=self.win,
                                            filetypes=[("FreeWaySim simulation", "*.npz")])
        for p in paths:
            try:
                self.scenarios.append((os.path.splitext(os.path.basename(p))[0],
                                       config_io.load_simulation(p)))
            except Exception as exc:                       # noqa: BLE001
                messagebox.showerror("Cannot load", f"{p}\n{exc}", parent=self.win)
        self._refresh_scen()

    def _remove_scen(self):
        if self.scen_tree is None:
            return
        sel = self.scen_tree.focus()
        cols = self.scen_tree["columns"][2:]
        name = getattr(self, "_scen_col_selected", None)
        if name in cols:
            self.scenarios = [s for s in self.scenarios if s[0] != name]
        elif self.scenarios:
            self.scenarios.pop()
        self._refresh_scen()

    def _export_scen(self):
        if len(self.scenarios) < 1:
            return
        p = filedialog.asksaveasfilename(parent=self.win, defaultextension=".csv",
                                         filetypes=[("CSV", "*.csv")])
        if p:
            analysis.export_scenarios_csv(self.scenarios, p)

    def _what_if_dialog(self):
        d = tk.Toplevel(self.win)
        d.title("Quick what-if run")
        d.transient(self.win)
        f = ttk.Frame(d, padding=14)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Runs a copy of the current freeway over its whole demand profile "
                          "(or up to the stop time) with these changes. Your configuration "
                          "is not modified.", wraplength=380, justify="left",
                  style="Muted.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
        name = tk.StringVar(value=f"What-if {len(self.scenarios) + 1}")
        ml = tk.StringVar(value="as configured")
        qc = tk.StringVar(value="as configured")
        fac = tk.StringVar(value="1.0")
        mdl = tk.StringVar(value="as configured")
        rows = [("Scenario name", ttk.Entry(f, textvariable=name, width=24)),
                ("Mainline controller on every on-ramp",
                 ttk.Combobox(f, textvariable=ml, state="readonly", width=22,
                              values=["as configured", "none"] + ctl.mainline_names())),
                ("Queue controller on every on-ramp",
                 ttk.Combobox(f, textvariable=qc, state="readonly", width=22,
                              values=["as configured", "none"] + ctl.queue_names())),
                ("Demand multiplier", ttk.Entry(f, textvariable=fac, width=10)),
                ("Traffic model", ttk.Combobox(f, textvariable=mdl, state="readonly", width=22,
                                               values=["as configured", "CTM", "METANET"]))]
        for r, (lbl, w) in enumerate(rows, start=1):
            ttk.Label(f, text=lbl).grid(row=r, column=0, sticky="w", pady=4)
            w.grid(row=r, column=1, sticky="w", padx=(10, 0), pady=4)

        def run():
            try:
                factor = float(fac.get())
                assert factor > 0
            except (ValueError, AssertionError):
                messagebox.showerror("Invalid value", "The demand multiplier must be a positive "
                                     "number, for example 1.1 for 10% more demand.", parent=d)
                return
            d.configure(cursor="watch")
            d.update()
            try:
                cfg = self.app._config_snapshot()
                s = analysis.what_if(cfg, ml.get(), qc.get(), factor,
                                     model={"CTM": "ctm", "METANET": "metanet"}.get(mdl.get(),
                                                                                    "as configured"))
            except Exception as exc:                       # noqa: BLE001
                d.configure(cursor="")
                messagebox.showerror("What-if failed", str(exc), parent=d)
                return
            self.scenarios.append((name.get().strip() or "What-if", s))
            d.destroy()
            self._refresh_scen()
        b = ttk.Frame(f)
        b.grid(row=7, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(b, text="Cancel", command=d.destroy).pack(side="left", padx=6)
        ttk.Button(b, text="Run", style="Primary.TButton", command=run).pack(side="left")
        place_over(d, self.win)
        d.grab_set()

    def _refresh_scen(self):
        for w in self.scen_holder.winfo_children():
            w.destroy()
        names = [n for n, _ in self.scenarios]
        cols = ("Measure", "Unit") + tuple(names)
        fr, t = _tree(self.scen_holder, cols, (170, 70) + (125,) * len(names), height=14,
                      anchors=("w", "w") + ("e",) * len(names))
        fr.pack(fill="both", expand=True)
        self.scen_tree = t

        def pick(e):
            col = t.identify_column(e.x)
            k = int(col[1:]) - 1 if col else -1
            self._scen_col_selected = cols[k] if k >= 2 else None
        t.bind("<Button-1>", pick)
        if not self.scenarios:
            t.insert("", "end", values=("Add the current run, a saved simulation or a "
                                        "what-if run to start.", ""))
        else:
            for label, unit, vals, pct in analysis.compare_scenarios(self.scenarios):
                cells = [_fmt(vals[0])] + [
                    f"{_fmt(v)}  ({p:+.1f}%)" if np.isfinite(p) else _fmt(v)
                    for v, p in zip(vals[1:], pct[1:])]
                t.insert("", "end", values=(label, unit, *cells))
        ttk.Label(self.scen_holder, text="Click a scenario's column, then Remove selected to "
                                         "drop it.", style="Muted.TLabel").pack(anchor="w")
        self.scen_fig.clear()
        if self.scenarios:
            ax = self.scen_fig.add_subplot(211)
            for k, (n, s) in enumerate(self.scenarios):
                ax.plot(np.asarray(s.history.time_min) / 60, s.history.traveltime,
                        color=SCEN_COLORS[k % len(SCEN_COLORS)], lw=1.4, label=n)
            ax.set_ylabel("Travel time (min)", fontsize=9)
            ax.set_xlabel("Time (h)", fontsize=9)
            ax.legend(fontsize=7, frameon=False)
            _style(ax)
            ax2 = self.scen_fig.add_subplot(212)
            k = [analysis.scenario_kpis(s) for _, s in self.scenarios]
            x = np.arange(len(k))
            fw = [max(v["delay"] - v["queue_vh"], 0) for v in k]
            qv = [min(v["queue_vh"], v["delay"]) for v in k]
            ax2.bar(x, fw, color=theme.BAR_DELAY, label="Freeway delay")
            ax2.bar(x, qv, bottom=fw, color=theme.BAR_QUEUE, label="Waiting at ramps")
            ax2.set_xticks(x)
            ax2.set_xticklabels(names, fontsize=8, rotation=15)
            ax2.set_ylabel("Total delay (veh·h)", fontsize=9)
            ax2.legend(fontsize=7, frameon=False)
            _style(ax2)
            self.scen_fig.tight_layout()
        self.scen_cv.draw_idle()

    # ======================================================= field data
    def _build_field(self, f):
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        ttk.Button(bar, text="Load measurements (CSV)…", command=self._load_obs).pack(side="left")
        ttk.Button(bar, text="Write blank template…", command=self._template).pack(side="left",
                                                                                  padx=6)
        ttk.Label(bar, text="Quantity in the file").pack(side="left", padx=(12, 4))
        self.obs_q = tk.StringVar(value="speed")
        cb = ttk.Combobox(bar, textvariable=self.obs_q, state="readonly", width=9,
                          values=["speed", "flow", "density"])
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self._compare())
        ttk.Button(bar, text="Compare", style="Primary.TButton",
                   command=self._compare).pack(side="left", padx=8)
        ttk.Button(bar, text="Auto-calibrate METANET…",
                   command=self._autocal_dialog).pack(side="left")
        self.obs_lbl = ttk.Label(f, text="No measurements loaded. Try examples/"
                                         "demo_field_speed.csv with the demo freeway.",
                                 style="Muted.TLabel")
        self.obs_lbl.pack(anchor="w", pady=(6, 0))
        body = ttk.Frame(f)
        body.pack(fill="both", expand=True, pady=(6, 0))
        self.obs_txt = tk.Text(body, wrap="word", width=46, relief="flat", background="white",
                               padx=12, pady=10)
        self.obs_txt.pack(side="left", fill="y")
        base = tkfont.nametofont("TkDefaultFont").cget("family")
        self.obs_txt.configure(font=(base, 10))
        for lvl, (_, col) in LEVEL.items():
            self.obs_txt.tag_configure(lvl, foreground=col, font=(base, 12, "bold"))
        self.obs_txt.tag_configure("title", font=(base, 11, "bold"), spacing1=6)
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))
        self.obs_fig, self.obs_cv = _figure(right, (6.4, 5.0))

    def _load_obs(self):
        p = filedialog.askopenfilename(parent=self.win, filetypes=[("CSV", "*.csv")])
        if not p:
            return
        try:
            self.obs = observed.load_observed(p)
        except Exception as exc:                           # noqa: BLE001
            messagebox.showerror("Cannot read measurements", str(exc), parent=self.win)
            return
        name = os.path.basename(p).lower()
        for q in ("speed", "flow", "density"):
            if q in name:
                self.obs_q.set(q)
        what = (f"{self.obs.values.shape[1]} cells, {len(self.obs.time_h)} times"
                if self.obs.kind == "cells" else f"hourly totals: {', '.join(self.obs.columns)}")
        self.obs_lbl.configure(text=f"{os.path.basename(p)}: {what}")
        self._compare()

    def _template(self):
        p = filedialog.asksaveasfilename(parent=self.win, defaultextension=".csv",
                                         initialfile="field_speed.csv",
                                         filetypes=[("CSV", "*.csv")])
        if p:
            observed.write_template(self.sim, p)
            messagebox.showinfo("Template written",
                                "Fill one column per cell with measured values (leave gaps "
                                "blank) and keep the time_min column.", parent=self.win)

    def _compare(self):
        t = self.obs_txt
        t.configure(state="normal")
        t.delete("1.0", "end")
        self.obs_fig.clear()
        if self.obs is None:
            t.insert("end", "Load a measurements file first.")
        elif not len(self.sim.history):
            t.insert("end", "Run the simulation over the measured period first.")
        elif self.obs.kind == "cells":
            try:
                m, O, S = observed.compare_cells(self.sim, self.obs, self.obs_q.get())
            except Exception as exc:                       # noqa: BLE001
                t.insert("end", str(exc))
            else:
                self._show_cells(m, O, S)
        else:
            self._show_hourly(observed.compare_hourly(self.sim, self.obs))
        t.configure(state="disabled")
        self.obs_cv.draw_idle()

    def _show_cells(self, m, O, S):
        t = self.obs_txt
        t.insert("end", f"{m['quantity'].capitalize()}: model against field\n", "title")
        for lvl, text in observed.verdict(m):
            t.insert("end", f" {LEVEL[lvl][0]}  ", lvl)
            t.insert("end", text + "\n")
        t.insert("end", "\nStatistics\n", "title")
        for k, lbl in (("rmse", "RMSE"), ("mae", "Mean absolute error"), ("bias", "Bias"),
                       ("mape", "Mean absolute % error"), ("obs_mean", "Field mean"),
                       ("sim_mean", "Model mean")):
            unit = "%" if k == "mape" else m["unit"]
            t.insert("end", f"{lbl}: {m[k]:,.2f} {unit}\n")
        t.insert("end", "\nIf the model is off, adjust capacities near the bottlenecks, "
                        "free-flow speeds, demand or split ratios, re-run, and compare again.")
        n = O.shape[1]
        cells = self.sim.cells[:n]
        E = np.array([c.PMstart for c in cells] + [cells[-1].PMend])
        th = self.obs.time_h
        te = np.append(th, th[-1] + (th[-1] - th[-2] if len(th) > 1 else 1 / 12))
        q = m["quantity"]
        cmap = {"speed": "RdYlGn", "flow": "viridis", "density": "turbo"}[q]
        vmin, vmax = np.nanpercentile(np.r_[O.ravel(), S.ravel()], [1, 99])
        axs = self.obs_fig.subplots(1, 3, sharey=True)
        for ax, data, title in ((axs[0], O, "Field"), (axs[1], S, "Model")):
            mesh = ax.pcolormesh(E, te, np.ma.masked_invalid(data),
                                 cmap=matplotlib.colormaps[cmap], vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=10)
        self.obs_fig.colorbar(mesh, ax=axs[:2], label=f"{q} ({m['unit']})", shrink=0.9)
        D = S - O
        lim = np.nanpercentile(np.abs(D), 98) or 1
        mesh = axs[2].pcolormesh(E, te, np.ma.masked_invalid(D), cmap="RdBu_r", vmin=-lim,
                                 vmax=lim)
        axs[2].set_title("Model − field", fontsize=10)
        self.obs_fig.colorbar(mesh, ax=axs[2], shrink=0.9)
        axs[0].set_ylabel("Time (h)", fontsize=9)
        for ax in axs:
            ax.set_xlabel("Post mile", fontsize=8)
            ax.tick_params(labelsize=7)

    def _show_hourly(self, res):
        t = self.obs_txt
        t.insert("end", "Network totals per hour\n", "title")
        for k, r in res.items():
            lvl = "ok" if abs(r["diff_pct"]) <= 10 else "warn"
            t.insert("end", f" {LEVEL[lvl][0]}  ", lvl)
            t.insert("end", f"{k.upper()}: model {r['total_sim']:,.0f} against field "
                            f"{r['total_obs']:,.0f} ({r['diff_pct']:+.1f}%), R² {r['r2']:.2f}\n")
        t.insert("end", "\nA common target is daily totals within about 10% and the hourly "
                        "shape matching (R² near 1).")
        axs = self.obs_fig.subplots(len(res), 1, sharex=True, squeeze=False)[:, 0]
        for ax, (k, r) in zip(axs, res.items()):
            ax.plot(r["hours"] + 0.5, r["obs"], "o-", color=theme.MUTED, ms=3, label="Field")
            ax.plot(r["hours"] + 0.5, r["sim"], "-", color=theme.SIGN_GREEN, lw=1.8, label="Model")
            ax.set_ylabel(k.upper(), fontsize=9)
            _style(ax)
        axs[0].legend(fontsize=8, frameon=False)
        axs[-1].set_xlabel("Hour", fontsize=9)
        self.obs_fig.tight_layout()

    # ======================================================= auto-calibration
    def _autocal_dialog(self):
        import queue
        import threading
        from .. import calibration as cal
        if self.obs is None or self.obs.kind != "cells":
            messagebox.showinfo("Load measurements first",
                                "Load a per-cell speed, flow or density file, then calibrate.",
                                parent=self.win)
            return
        d = tk.Toplevel(self.win)
        d.title("Auto-calibrate METANET")
        d.transient(self.win)
        f = ttk.Frame(d, padding=14)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Adjusts METANET parameters to minimise the squared difference "
                          "between simulated and measured "
                          f"{self.obs_q.get()} (the output-error method of METANET's "
                          "validation procedure). Each step runs the whole simulation, so "
                          "this takes from under a minute to a few minutes.",
                  wraplength=430, justify="left", style="Muted.TLabel").pack(anchor="w")
        box = ttk.LabelFrame(f, text="Parameters to calibrate", padding=8)
        box.pack(fill="x", pady=8)
        chk = {}
        for k, (label, unit, lo, hi) in cal.PARAMS.items():
            v = tk.BooleanVar(value=k in cal.DEFAULT_KEYS)
            ttk.Checkbutton(box, text=f"{label}  ({lo:g}–{hi:g} {unit})", variable=v).pack(anchor="w")
            chk[k] = v
        row = ttk.Frame(f)
        row.pack(fill="x")
        ttk.Label(row, text="Compare up to (hours)").pack(side="left")
        until = tk.StringVar(value=f"{float(np.nanmax(self.obs.time_h)):g}")
        ttk.Entry(row, textvariable=until, width=7).pack(side="left", padx=6)
        ttk.Label(row, text="Max simulations").pack(side="left", padx=(12, 0))
        nmax = tk.StringVar(value="120")
        ttk.Entry(row, textvariable=nmax, width=6).pack(side="left", padx=6)
        status = ttk.Label(f, text="", style="Muted.TLabel")
        status.pack(anchor="w", pady=(8, 0))
        out = tk.Text(f, height=10, width=60, relief="flat", background="white")
        out.pack(fill="both", expand=True, pady=(6, 0))
        btn = ttk.Frame(f)
        btn.pack(fill="x", pady=(8, 0))
        apply_b = ttk.Button(btn, text="Apply to configuration", state="disabled")
        apply_b.pack(side="right")
        run_b = ttk.Button(btn, text="Run", style="Primary.TButton")
        run_b.pack(side="right", padx=6)
        ttk.Button(btn, text="Close", command=d.destroy).pack(side="left")
        q = queue.Queue()
        result = {}

        def worker(keys, uh, mx, cfg, flags, obs, quantity):
            try:
                r = cal.calibrate_metanet(cfg, [(obs, quantity, 1.0)], keys, flags=flags,
                                          until_h=uh, max_evals=mx,
                                          progress=lambda n, c: q.put(("p", n, c)))
                q.put(("done", r))
            except Exception as exc:                  # noqa: BLE001
                q.put(("err", str(exc)))

        def poll():
            try:
                while True:
                    msg = q.get_nowait()
                    if msg[0] == "p":
                        status.configure(text=f"Simulation {msg[1]}: cost {msg[2]:,.1f}")
                    elif msg[0] == "err":
                        status.configure(text="Stopped by an error.")
                        out.insert("end", msg[1])
                        run_b.state(["!disabled"])
                        return
                    else:
                        r = msg[1]
                        result["r"] = r
                        status.configure(text=f"Done: {r['evaluations']} simulations in "
                                              f"{r['seconds']:.0f} s.")
                        unit = {"speed": "mph", "flow": "vph", "density": "vpm"}
                        for k2, v in r["rmse_before"].items():
                            out.insert("end", f"{k2} RMSE: {v:.2f} → {r['rmse_after'][k2]:.2f} "
                                              f"{unit.get(k2, '')}\n\n")
                        for k2 in r["keys"]:
                            lab, un = cal.PARAMS[k2][0], cal.PARAMS[k2][1]
                            out.insert("end", f"{lab}: {r['start'][k2]:.3g} → "
                                              f"{r['result'][k2]:.3g} {un}\n")
                        if r["at_bound"]:
                            out.insert("end", "\nAt a bound (consider widening it or fixing "
                                              "it): " + ", ".join(r["at_bound"]) + "\n")
                        apply_b.state(["!disabled"])
                        run_b.state(["!disabled"])
                        return
            except queue.Empty:
                pass
            d.after(250, poll)

        def run():
            keys = [k for k, v in chk.items() if v.get()]
            try:
                uh, mx = float(until.get()), int(nmax.get())
                assert keys and uh > 0 and mx > 0
            except (ValueError, AssertionError):
                messagebox.showerror("Invalid settings", "Tick at least one parameter and enter "
                                     "positive numbers.", parent=d)
                return
            out.delete("1.0", "end")
            run_b.state(["disabled"])
            apply_b.state(["disabled"])
            status.configure(text="Starting…")
            threading.Thread(target=worker, daemon=True,
                             args=(keys, uh, mx, self.app._config_snapshot(),
                                   dict(self.app.sim.flags), self.obs, self.obs_q.get())).start()
            d.after(250, poll)

        def apply():
            r = result.get("r")
            if not r:
                return
            app = self.app
            app.cfg.metanet = r["metanet"]
            app.cfg.model = "metanet"
            app.traffic.set("metanet")
            app.sim.reset()
            app.saved = False
            app._set_running(False, "Ready")
            app._redraw()
            messagebox.showinfo("Applied", "The calibrated METANET parameters are now in the "
                                "configuration and METANET is selected. Run the simulation and "
                                "compare again.", parent=d)
        run_b.configure(command=run)
        apply_b.configure(command=apply)
        place_over(d, self.win)

    # ======================================================= benchmarks
    def _build_bench(self, f):
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        ttk.Button(bar, text="Run benchmarks", style="Primary.TButton",
                   command=self._run_bench).pack(side="left")
        self.bench_lbl = ttk.Label(bar, text="Small test freeways whose correct answers are "
                                             "known from traffic-flow theory, for the CTM and "
                                             "METANET. Takes about ten seconds.",
                                   style="Muted.TLabel")
        self.bench_lbl.pack(side="left", padx=10)
        fr, self.bench_tree = _tree(f, ("Benchmark", "Measure", "Expected", "Simulated", "Error",
                                        "Result"), (180, 330, 100, 100, 100, 70), height=16,
                                 anchors=("w", "w", "e", "e", "e", "center"))
        fr.pack(fill="both", expand=True, pady=(8, 0))
        self.bench_tree.tag_configure("fail", foreground=theme.CONG)
        self.bench_tree.bind("<<TreeviewSelect>>", self._bench_theory)
        self.bench_theory = ttk.Label(f, text="Select a row to see what it tests.",
                                      wraplength=1000, justify="left")
        self.bench_theory.pack(anchor="w", pady=(8, 0))

    def _run_bench(self):
        self.win.configure(cursor="watch")
        self.bench_lbl.configure(text="Running…")
        self.win.update()

        def prog(k, n, name):
            self.bench_lbl.configure(text=f"Running {k + 1} of {n}…")
            self.win.update()
        try:
            checks = benchmarks.run_benchmarks(prog)
        finally:
            self.win.configure(cursor="")
        t = self.bench_tree
        t.delete(*t.get_children())
        for c in checks:
            t.insert("", "end", values=(c.benchmark, c.measure, f"{c.expected:,.4g} {c.unit}",
                                        f"{c.simulated:,.4g} {c.unit}", c.error_text,
                                        "pass" if c.passed else "FAIL"),
                     tags=() if c.passed else ("fail",))
        n = sum(c.passed for c in checks)
        self.bench_lbl.configure(text=f"{n} of {len(checks)} checks passed.")

    def _bench_theory(self, _e=None):
        s = self.bench_tree.selection()
        if s:
            name = self.bench_tree.item(s[0], "values")[0]
            self.bench_theory.configure(text=f"{name}: {benchmarks.THEORY.get(name, '')}")
