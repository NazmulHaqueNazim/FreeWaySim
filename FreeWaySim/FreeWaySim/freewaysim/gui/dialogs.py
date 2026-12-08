"""Editor windows called from the Edit menu (ports of fdGUI, rdGUI, orpGUI,
frpGUI, ctrlGUI, prmGUI and iofpGUI)."""
from __future__ import annotations

import copy
import tkinter as tk

import numpy as np
from tkinter import filedialog, messagebox, ttk

from .. import controllers as ctl
from ..speed_models import MODELS
from . import theme
from .table_editor import (CellTableDialog, Col, EditableTree, copy_cell_values, field_col,
                           place_over)


def _has_or(c):
    return c.has_onramp


def _has_fr(c):
    return c.has_offramp


# ------------------------------------------------------ fundamental diagram
def _set_rc(c, v):
    if not 0 < v < c.FDrhojam:
        raise ValueError("Critical density must be positive and below jam density.")
    c.FDrhocrit = v


def _set_rj(c, v):
    if v <= c.FDrhocrit:
        raise ValueError("Jam density must exceed critical density.")
    c.FDrhojam = v


def _set_v(c, v):
    if v <= 0:
        raise ValueError("Free-flow speed must be positive.")
    _set_rc(c, c.FDfmax / v)


def _set_w(c, w):
    if w <= 0:
        raise ValueError("Congestion wave speed must be positive.")
    c.FDrhojam = c.FDrhocrit + c.FDfmax / w


def _set_F(c, F):
    if F <= 0:
        raise ValueError("Capacity must be positive.")
    c.FDfmax = F


def plot_fd(fig, c, i):
    ax = fig.add_subplot(111)
    ax.plot([0, c.FDrhocrit], [0, c.FDfmax], color=theme.FREE, lw=2.5)
    ax.plot([c.FDrhocrit, c.FDrhojam], [c.FDfmax, 0], color=theme.CONG, lw=2.5)
    ax.plot([c.FDrhocrit], [c.FDfmax], "o", color=theme.ASPHALT)
    ax.set_title(f"Cell {i + 1}: {c.lanes:g} lanes", fontsize=10)
    ax.set_xlabel("Density (vpm)", fontsize=9)
    ax.set_ylabel("Flow (vph)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_xlim(0, c.FDrhojam * 1.05)
    ax.set_ylim(0, c.FDfmax * 1.15)
    ax.text(c.FDrhocrit * 0.6, c.FDfmax * 0.12, f"v = {c.vf:.1f} mph", fontsize=8,
            color=theme.FREE, ha="left")
    ax.text(c.FDrhocrit + 0.55 * (c.FDrhojam - c.FDrhocrit), c.FDfmax * 0.62,
            f"w = {c.w:.1f} mph", fontsize=8, color=theme.CONG, ha="left")
    fig.tight_layout()


def fundamental_diagram_dialog(master, cells, on_ok):
    cols = [
        field_col("lanes", "Lanes", 60, editable=False),
        Col("length", "Length (mi)", 85, get=lambda c: c.length),
        Col("FDfmax", "Capacity (vph)", 105, get=lambda c: c.FDfmax, set=_set_F),
        Col("FDrhocrit", "Crit. density", 95, get=lambda c: c.FDrhocrit, set=_set_rc),
        Col("FDrhojam", "Jam density", 95, get=lambda c: c.FDrhojam, set=_set_rj),
        Col("vf", "Free-flow v (mph)", 130, get=lambda c: c.vf, set=_set_v),
        Col("w", "Wave w (mph)", 110, get=lambda c: c.w, set=_set_w),
    ]
    CellTableDialog(master, "Fundamental diagrams", cells, cols, on_ok,
                    note="Values are totals for the cell, not per lane. Editing the "
                         "free-flow speed moves the critical density; editing the wave "
                         "speed moves the jam density (capacity stays fixed).",
                    side_plot=plot_fd)


# --------------------------------------------------------------- ramp data
def ramp_data_dialog(master, cells, inflow, outflow, on_ok, initial=None):
    def set_orflow(c, v):
        c.ORflow = min(v, c.ORfmax)

    init = {}                                     # cell name -> initial density

    def get_init(c):
        return init.get(id(c), c.FDrhocrit)

    def set_init(c, v):
        if v > c.FDrhojam:
            raise ValueError("Initial density cannot exceed the jam density.")
        init[id(c)] = v

    cols = [
        Col("ORflow", "On-ramp flow (vph)", 140, get=lambda c: c.ORflow,
            set=set_orflow, applies=_has_or),
        field_col("FRbeta", "Off-ramp split ratio", 140, applies=_has_fr, hi=1.0),
        Col("init", "Initial density (vpm)", 150, get=get_init, set=set_init, lo=0.0),
    ]

    def extra(frame):
        vi, vo = tk.StringVar(value=f"{inflow:.6g}"), tk.StringVar(value=f"{outflow:.6g}")
        ttk.Label(frame, text="Mainline in-flow (vph)").pack(side="left")
        ttk.Entry(frame, textvariable=vi, width=10).pack(side="left", padx=(6, 18))
        ttk.Label(frame, text="Downstream out-flow capacity (vph)").pack(side="left")
        ttk.Entry(frame, textvariable=vo, width=10).pack(side="left", padx=6)

        def num(var, label):
            def get():
                try:
                    return max(0.0, float(var.get()))
                except ValueError:
                    raise ValueError(f"{label} must be a number.")
            return get
        return {"inflow": num(vi, "In-flow"), "outflow": num(vo, "Out-flow"),
                "initialDensities": lambda: [get_init(c) for c in dlg.cells]}

    dlg = CellTableDialog(master, "Ramp data and initial densities", cells, cols, on_ok,
                          extra_builder=extra,
                          note="Manual on-ramp flows and split ratios, used when no profile is "
                               "switched on in the Auto menu. Initial densities are the state "
                               "at the start of a run (after Clear).")
    for c, d in zip(dlg.cells, initial if initial is not None else [None] * len(cells)):
        if d is not None:
            init[id(c)] = float(d)
    dlg.table.refresh()


def onramp_params_dialog(master, cells, on_ok):
    cols = [
        field_col("ORlanes", "Lanes", 60, applies=_has_or),
        field_col("ORfmax", "Capacity (vph)", 110, applies=_has_or),
        field_col("ORqsize", "Max queue (veh)", 115, applies=_has_or),
        field_col("ORknob", "Demand coefficient", 130, applies=_has_or),
        field_col("ORgamma", "Blending γ", 90, applies=_has_or, hi=1.0),
        field_col("ORxi", "Allocation ξ", 90, applies=_has_or, hi=1.0),
    ]
    CellTableDialog(master, "On-ramp parameters", cells, cols, on_ok, apply_all=True,
                    note="Demand coefficient scales the demand profile without changing it. "
                         "Max queue is only used by queue controllers. γ: how much on-ramp "
                         "flow competes with upstream mainline flow; ξ: share of free space "
                         "available to on-ramp vehicles.")


def offramp_params_dialog(master, cells, on_ok):
    cols = [
        field_col("FRlanes", "Lanes", 60, applies=_has_fr),
        field_col("FRfmax", "Capacity (vph)", 110, applies=_has_fr),
        field_col("FRknob", "Flow coefficient", 120, applies=_has_fr),
    ]
    CellTableDialog(master, "Off-ramp parameters", cells, cols, on_ok, apply_all=True,
                    note="Flow coefficient scales the split-ratio or off-ramp flow profile "
                         "without changing it.")


# ---------------------------------------------------------------- settings
class SettingsDialog(tk.Toplevel):
    def __init__(self, master, cfg, cfl_limit_h, on_ok):
        super().__init__(master)
        self.title("Simulation settings")
        self.transient(master)
        self.configure(background=theme.PANEL)
        self.cfg, self.on_ok = cfg, on_ok
        f = ttk.Frame(self, padding=14)
        f.pack(fill="both", expand=True)
        self.vars = {}
        rows = [
            ("TS", "Sampling period Δt (seconds)", cfg.TS * 3600,
             f"Stability limit for this freeway: {cfl_limit_h * 3600:.2f} s"),
            ("plotTS", "Record and plot every (minutes)", cfg.plotTS * 60,
             "History is stored at this interval; VHT and VMT are summed over it."),
            ("timeout", "Pause between screen refreshes (seconds)", cfg.timeout,
             "0 runs as fast as possible."),
            ("maxSimTime", "Stop after simulated time (hours)", cfg.maxSimTime, ""),
            ("ifKnob", "Mainline demand coefficient", cfg.ifKnob,
             "Multiplies the in-flow column of the demand profile."),
            ("ofKnob", "Downstream capacity coefficient", cfg.ofKnob,
             "Multiplies the out-flow column of the demand profile."),
        ]
        for r, (key, label, val, hint) in enumerate(rows):
            ttk.Label(f, text=label).grid(row=2 * r, column=0, sticky="w", pady=(6, 0))
            v = tk.StringVar(value=f"{val:.6g}")
            ttk.Entry(f, textvariable=v, width=12).grid(row=2 * r, column=1, sticky="e",
                                                        pady=(6, 0), padx=(12, 0))
            if hint:
                ttk.Label(f, text=hint, style="Muted.TLabel").grid(row=2 * r + 1, column=0,
                                                                   columnspan=2, sticky="w")
            self.vars[key] = v
        r = 2 * len(rows)
        ttk.Label(f, text="CTM speed model").grid(row=r, column=0, sticky="w", pady=(12, 0))
        self.model = tk.StringVar(value=cfg.speedModel)
        mf = ttk.Frame(f)
        mf.grid(row=r + 1, column=0, columnspan=2, sticky="w")
        for m in MODELS.values():
            ttk.Radiobutton(mf, text=m.label, value=m.name,
                            variable=self.model).pack(anchor="w")
        self.legacy = tk.BooleanVar(value=cfg.legacyControllerTiming)
        ttk.Checkbutton(f, text="Reproduce MATLAB controller timing (counter-order bug "
                                "in auto_control.m)", variable=self.legacy
                        ).grid(row=r + 2, column=0, columnspan=2, sticky="w", pady=(10, 0))
        b = ttk.Frame(f)
        b.grid(row=r + 3, column=0, columnspan=2, sticky="e", pady=(14, 0))
        ttk.Button(b, text="Cancel", command=self.destroy).pack(side="left", padx=6)
        ttk.Button(b, text="OK", style="Primary.TButton", command=self._ok).pack(side="left")
        place_over(self, master)
        self.grab_set()

    def _ok(self):
        try:
            v = {k: float(s.get()) for k, s in self.vars.items()}
        except ValueError:
            messagebox.showerror("Invalid value", "All settings must be numbers.", parent=self)
            return
        if v["TS"] <= 0 or v["plotTS"] <= 0 or v["timeout"] < 0 or v["maxSimTime"] <= 0:
            messagebox.showerror("Invalid value", "Periods must be positive.", parent=self)
            return
        if v["plotTS"] * 60 < v["TS"]:
            messagebox.showerror("Invalid value",
                                 "The plotting period cannot be shorter than Δt.", parent=self)
            return
        c = self.cfg
        c.TS, c.plotTS = v["TS"] / 3600, v["plotTS"] / 60
        c.timeout, c.maxSimTime = v["timeout"], v["maxSimTime"]
        c.ifKnob, c.ofKnob = max(0.0, v["ifKnob"]), max(0.0, v["ofKnob"])
        c.speedModel = self.model.get()
        c.legacyControllerTiming = bool(self.legacy.get())
        self.on_ok()
        self.destroy()


# ------------------------------------------------------------- controllers
class _Param:
    """Row object for the controller-parameter table."""

    def __init__(self, store, key):
        self.store, self.key = store, key


def _fmt_param(v):
    if isinstance(v, (list, tuple)):
        return ", ".join(f"{x:g}" for x in v)
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def _parse_param(old, text):
    parts = [p for p in text.replace(";", ",").split(",") if p.strip()]
    vals = [float(p) for p in parts]
    if isinstance(old, (list, tuple)) or len(vals) > 1:
        return vals
    if not vals:
        raise ValueError("Enter a number.")
    return vals[0]


class ControllerDialog(tk.Toplevel):
    """Assign mainline and queue controllers to on-ramps (port of ctrlGUI)."""

    def __init__(self, master, cells, on_ok):
        super().__init__(master)
        self.title("On-ramp controllers")
        self.transient(master)
        self.configure(background=theme.PANEL)
        self.on_ok = on_ok
        self.cells = [c.copy() for c in cells]
        self.ramps = [i for i, c in enumerate(self.cells) if c.has_onramp]
        if not self.ramps:
            messagebox.showinfo("No on-ramps", "This freeway has no on-ramps.", parent=master)
            self.destroy()
            return
        f = ttk.Frame(self, padding=12)
        f.pack(fill="both", expand=True)
        left = ttk.Frame(f)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="On-ramps").pack(anchor="w")
        self.lst = tk.Listbox(left, height=16, width=28, exportselection=False,
                              activestyle="none", highlightthickness=0,
                              selectbackground="#CFE6DA", selectforeground=theme.ASPHALT)
        for i in self.ramps:
            self.lst.insert("end", f"Cell {i + 1}  {self.cells[i].ORname}")
        self.lst.pack(fill="y", expand=True)
        self.lst.bind("<<ListboxSelect>>", lambda e: self._show())

        right = ttk.Frame(f)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))
        b = ttk.Frame(right)
        b.pack(fill="x", side="bottom")
        ttk.Button(b, text="OK", style="Primary.TButton", command=self._ok).pack(side="right")
        ttk.Button(b, text="Cancel", command=self.destroy).pack(side="right", padx=6)
        self.ml_var, self.q_var = tk.StringVar(), tk.StringVar()
        self.ml_tab = self._ctrl_block(right, "Mainline controller", self.ml_var,
                                       ["None"] + ctl.mainline_names(), "mainline")
        self.q_tab = self._ctrl_block(right, "Queue controller", self.q_var,
                                      ["None"] + ctl.queue_names(), "queue")
        ttk.Label(right, text="TS is the controller period (hours), Cmin / Cmax bound the "
                              "metering rate (vph). Double-click a value to edit it.",
                  style="Muted.TLabel", wraplength=420, justify="left").pack(anchor="w", pady=6)
        self.lst.selection_set(0)
        self._show()
        place_over(self, master)
        self.grab_set()

    def _ctrl_block(self, parent, title, var, names, kind):
        box = ttk.LabelFrame(parent, text=title, padding=8)
        box.pack(fill="both", expand=True, pady=(0, 8))
        top = ttk.Frame(box)
        top.pack(fill="x")
        cb = ttk.Combobox(top, textvariable=var, values=names, state="readonly", width=22)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self._choose(kind))
        ttk.Button(top, text="Apply to all on-ramps",
                   command=lambda: self._apply_all(kind)).pack(side="right")
        rows = []
        cols = [Col("value", "Value", 200, kind="str",
                    get=lambda p: _fmt_param(p.store[p.key]),
                    set=lambda p, t: p.store.__setitem__(p.key, _parse_param(p.store[p.key], t)))]
        tab = EditableTree(box, cols, rows, lambda i, p: p.key, height=5)
        tab.tree.heading("_row", text="Parameter")
        tab.pack(fill="both", expand=True, pady=(6, 0))
        return tab

    def _current(self):
        s = self.lst.curselection()
        return self.cells[self.ramps[s[0] if s else 0]]

    def _show(self):
        c = self._current()
        for kind, var, tab, attr in (("mainline", self.ml_var, self.ml_tab, "ORmlcontroller"),
                                     ("queue", self.q_var, self.q_tab, "ORqcontroller")):
            d = getattr(c, attr)
            var.set(d["name"] if d else "None")
            tab.rows[:] = [_Param(d, k) for k in d if k != "name"] if d else []
            tab.refresh(keep=False)

    def _choose(self, kind):
        c = self._current()
        name = (self.ml_var if kind == "mainline" else self.q_var).get()
        d = None if name == "None" else ctl.default_params(name, kind)
        setattr(c, "ORmlcontroller" if kind == "mainline" else "ORqcontroller", d)
        self._show()

    def _apply_all(self, kind):
        attr = "ORmlcontroller" if kind == "mainline" else "ORqcontroller"
        src = getattr(self._current(), attr)
        for i in self.ramps:
            setattr(self.cells[i], attr, copy.deepcopy(src))

    def _ok(self):
        self.on_ok(self.cells)
        self.destroy()


__all__ = ["fundamental_diagram_dialog", "ramp_data_dialog", "onramp_params_dialog",
           "offramp_params_dialog", "SettingsDialog", "ControllerDialog", "EventsDialog",
           "ProfilesDialog", "copy_cell_values"]


# ------------------------------------------------------- incidents / events
def _hhmm(h):
    hh, mm = divmod(int(round(h * 60)), 60)
    return f"{hh:02d}:{mm:02d}"


def _parse_time(text):
    text = text.strip()
    if ":" in text:
        hh, mm = text.split(":", 1)
        v = int(hh) + int(mm) / 60
    else:
        v = float(text)
    if v < 0:
        raise ValueError("Times cannot be negative.")
    return v


class _EventRow:
    def __init__(self, d):
        self.cell = int(d.get("cell", 1))
        self.start = float(d.get("start", 7.0))
        self.end = float(d.get("end", 8.0))
        self.capacityFactor = float(d.get("capacityFactor", 0.5))
        self.label = str(d.get("label", ""))

    def as_dict(self):
        return {"cell": self.cell, "start": self.start, "end": self.end,
                "capacityFactor": self.capacityFactor, "label": self.label}


class EventsDialog(tk.Toplevel):
    """Incidents and other temporary capacity reductions."""

    def __init__(self, master, cfg, on_ok):
        super().__init__(master)
        self.title("Incidents and capacity events")
        self.transient(master)
        self.configure(background=theme.PANEL)
        self.cfg, self.on_ok = cfg, on_ok
        N = len(cfg.cells)
        self.rows = [_EventRow(e) for e in (cfg.events or [])]

        def set_cell(r, t):
            v = int(float(t))
            if not 1 <= v <= N:
                raise ValueError(f"Cell must be between 1 and {N}.")
            r.cell = v

        def set_time(attr):
            def f(r, t):
                setattr(r, attr, _parse_time(t))
            return f

        def set_fac(r, t):
            v = float(t)
            if not 0 <= v <= 1:
                raise ValueError("Capacity kept must be between 0 and 1.")
            r.capacityFactor = v

        cols = [Col("cell", "Cell", 60, kind="str", get=lambda r: str(r.cell), set=set_cell),
                Col("start", "Starts", 80, kind="str", get=lambda r: _hhmm(r.start),
                    set=set_time("start")),
                Col("end", "Ends", 80, kind="str", get=lambda r: _hhmm(r.end),
                    set=set_time("end")),
                Col("capacityFactor", "Capacity kept", 110, kind="str",
                    get=lambda r: f"{r.capacityFactor:.0%}", set=set_fac),
                Col("label", "Description", 260, kind="str", get=lambda r: r.label,
                    set=lambda r, t: setattr(r, "label", t))]
        f = ttk.Frame(self, padding=12)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Each event lowers one cell's capacity between two times, for "
                          "example capacity kept 0.5 (50%) for two of four lanes blocked. "
                          "Free-flow and wave speeds stay the same. Enter times as 08:30 or "
                          "8.5; capacity kept as 0.5.", style="Muted.TLabel",
                  wraplength=620, justify="left").pack(anchor="w", pady=(0, 8))
        self.table = EditableTree(f, cols, self.rows, lambda i, r: f"Event {i + 1}", height=7,
                                  label_width=80)
        self.table.tree.heading("_row", text="")
        self.table.pack(fill="both", expand=True)
        b = ttk.Frame(f)
        b.pack(fill="x", pady=(10, 0))
        ttk.Button(b, text="Add event", command=self._add).pack(side="left")
        ttk.Button(b, text="Delete event", command=self._delete).pack(side="left", padx=6)
        ttk.Button(b, text="OK", style="Primary.TButton", command=self._ok).pack(side="right")
        ttk.Button(b, text="Cancel", command=self.destroy).pack(side="right", padx=6)
        place_over(self, master)
        self.grab_set()

    def _add(self):
        self.rows.append(_EventRow({"cell": max(1, len(self.cfg.cells) // 2), "start": 7.5,
                                    "end": 8.0, "capacityFactor": 0.5,
                                    "label": "Lane-blocking incident"}))
        self.table.refresh(keep=False)
        self.table.select(len(self.rows) - 1)

    def _delete(self):
        i = self.table.selected_index()
        if i is not None and self.rows:
            del self.rows[i]
            self.table.refresh(keep=False)

    def _ok(self):
        for k, r in enumerate(self.rows):
            if r.end <= r.start:
                messagebox.showerror("Invalid event", f"Event {k + 1} must end after it starts.",
                                     parent=self)
                return
        self.on_ok([r.as_dict() for r in self.rows])
        self.destroy()


# ------------------------------------------------------------- profiles
class ProfilesDialog(tk.Toplevel):
    """Import and export demand, split-ratio and off-ramp-flow profiles as CSV."""
    LABELS = {"demand": "Demand profile (inflow, on-ramps, outflow)",
              "beta": "Off-ramp split-ratio profile",
              "frflow": "Off-ramp flow profile"}

    def __init__(self, master, cfg, on_change):
        from ..config_io import PROFILE_KINDS
        super().__init__(master)
        self.title("Demand and off-ramp profiles")
        self.transient(master)
        self.configure(background=theme.PANEL)
        self.cfg, self.on_change, self.kinds = cfg, on_change, PROFILE_KINDS
        f = ttk.Frame(self, padding=14)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Export a profile (or a blank template) to CSV, edit it in a "
                          "spreadsheet, and import it back. Values are vehicles per hour, or "
                          "fractions for split ratios. The first column is the time in "
                          "minutes.", style="Muted.TLabel", wraplength=600,
                  justify="left").grid(row=0, column=0, columnspan=6, sticky="w", pady=(0, 10))
        self.status, self.interval = {}, {}
        for r, kind in enumerate(PROFILE_KINDS, start=1):
            ttk.Label(f, text=self.LABELS[kind]).grid(row=2 * r - 1, column=0, sticky="w",
                                                      pady=(8, 0))
            st = ttk.Label(f, style="Muted.TLabel")
            st.grid(row=2 * r, column=0, sticky="w")
            self.status[kind] = st
            ttk.Label(f, text="every").grid(row=2 * r - 1, column=1, padx=(12, 2))
            iv = tk.StringVar()
            ttk.Entry(f, textvariable=iv, width=5).grid(row=2 * r - 1, column=2)
            ttk.Label(f, text="min").grid(row=2 * r - 1, column=3, padx=(2, 10))
            self.interval[kind] = iv
            for c, (txt, cmd) in enumerate((("Import CSV…", self._import),
                                            ("Export CSV…", self._export),
                                            ("Remove", self._remove)), start=4):
                ttk.Button(f, text=txt, command=lambda k=kind, fn=cmd: fn(k)).grid(
                    row=2 * r - 1, column=c, padx=2)
        ttk.Button(f, text="Close", style="Primary.TButton", command=self.destroy).grid(
            row=10, column=0, columnspan=8, sticky="e", pady=(14, 0))
        self._refresh()
        place_over(self, master)
        self.grab_set()

    def _refresh(self):
        for kind, (attr, ts) in self.kinds.items():
            a = getattr(self.cfg, attr)
            step = getattr(self.cfg, ts)
            self.interval[kind].set(f"{step * 60:g}")
            if a is None:
                self.status[kind].configure(text="None loaded")
            else:
                txt = f"{a.shape[0]} rows, {a.shape[0] * step:.1f} h"
                if kind == "demand":
                    txt += f"; peak inflow {a[:, 0].max():,.0f} vph"
                self.status[kind].configure(text=txt)

    def _minutes(self, kind):
        try:
            v = float(self.interval[kind].get())
            assert v > 0
            return v
        except (ValueError, AssertionError):
            raise ValueError("The interval must be a positive number of minutes.")

    def _import(self, kind):
        from ..config_io import load_profile_csv
        p = filedialog.askopenfilename(parent=self, filetypes=[("CSV", "*.csv")])
        if not p:
            return
        try:
            arr, interval = load_profile_csv(p, kind, len(self.cfg.cells))
            minutes = interval * 60 if interval else self._minutes(kind)
        except ValueError as exc:
            messagebox.showerror("Cannot import profile", str(exc), parent=self)
            return
        attr, ts = self.kinds[kind]
        setattr(self.cfg, attr, arr)
        setattr(self.cfg, ts, minutes / 60)
        self._refresh()
        self.on_change()

    def _export(self, kind):
        from ..config_io import save_profile_csv
        attr, ts = self.kinds[kind]
        try:
            minutes = self._minutes(kind)
        except ValueError as exc:
            messagebox.showerror("Invalid interval", str(exc), parent=self)
            return
        p = filedialog.asksaveasfilename(parent=self, defaultextension=".csv",
                                         initialfile=f"{kind}_profile.csv",
                                         filetypes=[("CSV", "*.csv")])
        if p:
            save_profile_csv(p, kind, getattr(self.cfg, attr), minutes / 60,
                             len(self.cfg.cells), outflow=self.cfg.cells[-1].FDfmax)

    def _remove(self, kind):
        attr, _ = self.kinds[kind]
        setattr(self.cfg, attr, None)
        self._refresh()
        self.on_change()


# ------------------------------------------------------------- METANET
class MetanetDialog(tk.Toplevel):
    """METANET parameters, presets, calibrated-set import and FD comparison."""
    FIELDS = ("tau_s", "nu", "kappa", "delta", "phi", "a", "rhomax", "vmin", "alpha_vsl")

    def __init__(self, master, cfg, on_ok):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        from .. import metanet as mnet
        super().__init__(master)
        self.mnet, self.cfg, self.on_ok = mnet, cfg, on_ok
        self.title("METANET parameters")
        self.transient(master)
        self.configure(background=theme.PANEL)
        self.m = mnet.normalize(copy.deepcopy(cfg.metanet))
        f = ttk.Frame(self, padding=12)
        f.pack(fill="both", expand=True)
        left = ttk.Frame(f)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Units as in the METANET literature; FreeWaySim converts them. "
                             "Per-cell values (from a calibrated set) show their average; "
                             "typing a new value replaces them with one value.",
                  style="Muted.TLabel", wraplength=380, justify="left").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self.vars, self.shown = {}, {}
        for r, k in enumerate(self.FIELDS + ("vfree", "rhocrit"), start=1):
            label, unit = mnet.LABELS[k]
            ttk.Label(left, text=label).grid(row=r, column=0, sticky="w", pady=2)
            v = tk.StringVar()
            e = ttk.Entry(left, textvariable=v, width=10)
            e.grid(row=r, column=1, padx=6)
            e.bind("<FocusOut>", lambda _e: self._plot())
            e.bind("<Return>", lambda _e: self._plot())
            ttk.Label(left, text=unit, style="Muted.TLabel").grid(row=r, column=2, sticky="w")
            self.vars[k] = v
        r = len(self.FIELDS) + 3
        ttk.Label(left, text="Fundamental diagram").grid(row=r, column=0, sticky="w", pady=(10, 0))
        self.fd = tk.StringVar(value=self.m["fd"])
        ttk.Radiobutton(left, text="Derive v_f and capacity from each cell (matches the CTM)",
                        value="derive", variable=self.fd, command=self._fd_mode).grid(
            row=r + 1, column=0, columnspan=3, sticky="w")
        ttk.Radiobutton(left, text="Use the free-flow speed and critical density above",
                        value="explicit", variable=self.fd, command=self._fd_mode).grid(
            row=r + 2, column=0, columnspan=3, sticky="w")
        b = ttk.Frame(left)
        b.grid(row=r + 3, column=0, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Label(b, text="Load preset").pack(anchor="w")
        self.preset = tk.StringVar(value="")
        cb = ttk.Combobox(b, textvariable=self.preset, values=list(mnet.PRESETS), width=44,
                          state="readonly")
        cb.pack(anchor="w")
        cb.bind("<<ComboboxSelected>>", lambda e: self._load(mnet.PRESETS[self.preset.get()]))
        bb = ttk.Frame(left)
        bb.grid(row=r + 4, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Button(bb, text="Import calibrated set (.npy folder)…",
                   command=self._import).pack(side="left")
        ttk.Button(bb, text="Clear per-cell values", command=self._clear_cells).pack(
            side="left", padx=6)
        self.info = ttk.Label(left, style="Muted.TLabel", wraplength=380, justify="left")
        self.info.grid(row=r + 5, column=0, columnspan=3, sticky="w", pady=(6, 0))

        right = ttk.Frame(f)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))
        top = ttk.Frame(right)
        top.pack(fill="x")
        ttk.Label(top, text="Compare diagrams for cell").pack(side="left")
        self.cell = tk.IntVar(value=1)
        sp = ttk.Spinbox(top, from_=1, to=len(cfg.cells), textvariable=self.cell, width=5,
                         command=self._plot)
        sp.pack(side="left", padx=6)
        sp.bind("<Return>", lambda e: self._plot())
        self.fig = Figure(figsize=(4.6, 3.6), dpi=90)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.cap = ttk.Label(right, style="Muted.TLabel", wraplength=420, justify="left")
        self.cap.pack(anchor="w")
        bt = ttk.Frame(right)
        bt.pack(fill="x", side="bottom", pady=(10, 0))
        ttk.Button(bt, text="OK", style="Primary.TButton", command=self._ok).pack(side="right")
        ttk.Button(bt, text="Cancel", command=self.destroy).pack(side="right", padx=6)
        self._show()
        place_over(self, master)
        self.grab_set()

    def _fmt(self, v):
        if isinstance(v, (list, tuple)):
            return f"{float(np.mean(v)):.6g}"
        return f"{float(v):.6g}"

    def _show(self):
        for k, var in self.vars.items():
            txt = self._fmt(self.m[k])
            var.set(txt)
            self.shown[k] = txt
        self.fd.set(self.m["fd"])
        per = [k for k in self.mnet.PER_CELL if isinstance(self.m[k], (list, tuple))]
        self.info.configure(text=("Per-cell values loaded for: " + ", ".join(per)) if per else
                            "One value for every cell.")
        self._fd_mode()

    def _fd_mode(self):
        st = "normal" if self.fd.get() == "explicit" else "disabled"
        for w in self.children.values():
            pass
        self._plot()

    def _read(self, strict=False):
        m = copy.deepcopy(self.m)
        for k, var in self.vars.items():
            txt = var.get().strip()
            if txt == self.shown.get(k) and isinstance(m[k], (list, tuple)):
                continue                         # untouched per-cell values
            try:
                m[k] = float(txt)
            except ValueError:
                if strict:
                    raise ValueError(f"{self.mnet.LABELS[k][0]} must be a number.")
        m["fd"] = self.fd.get()
        if strict:
            if float(np.min(m["tau_s"])) <= 0 or float(np.min(m["a"])) <= 0:
                raise ValueError("τ and a must be positive.")
            if float(np.max(m["rhocrit"])) >= m["rhomax"]:
                raise ValueError("ρmax must exceed the critical density.")
        return m

    def _plot(self):
        try:
            m = self._read()
            i = min(max(int(self.cell.get()), 1), len(self.cfg.cells)) - 1
            mn = self.mnet.MNParams(m, self.cfg.cells)
        except Exception:                             # noqa: BLE001
            return
        c = self.cfg.cells[i]
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        rho = np.linspace(0, c.FDrhojam * 1.15, 300)
        ax.plot([0, c.FDrhocrit, c.FDrhojam], [0, c.FDfmax, 0], color=theme.MUTED, lw=2,
                label="CTM (triangular)")
        q = rho * mn.vf[i] * np.exp(-((rho / mn.lanes_nom[i] / mn.rc[i]) ** mn.a[i]) / mn.a[i])
        ax.plot(rho, q, color=theme.SIGN_GREEN, lw=2.2, label="METANET (eq. 11.4)")
        ax.axvline(mn.crit[i], color=theme.SIGN_GREEN, ls=":", lw=1)
        ax.set_xlabel("Density (vpm, whole cell)", fontsize=9)
        ax.set_ylabel("Flow (vph)", fontsize=9)
        ax.set_title(f"Cell {i + 1}: {c.lanes:g} lanes", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.25)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        km = self.mnet.KM
        self.cap.configure(text=(
            f"METANET: capacity {mn.cap[i]:,.0f} vph, free-flow speed {mn.vf[i]:.1f} mph "
            f"({mn.vf[i] * km:.0f} km/h), critical density {mn.rc[i]:.1f} vpm per lane "
            f"({mn.rc[i] / km:.1f} veh/km/lane). CTM: capacity {c.FDfmax:,.0f} vph, critical "
            f"density {c.FDrhocrit / c.lanes:.1f} vpm per lane."))

    def _load(self, preset):
        self.m = self.mnet.normalize(copy.deepcopy(preset))
        self._show()

    def _import(self):
        d = filedialog.askdirectory(parent=self, title="Folder with tau.npy, K.npy, …")
        if not d:
            return
        try:
            upd, found = self.mnet.import_npy_folder(d, len(self.cfg.cells))
        except Exception as exc:                      # noqa: BLE001
            messagebox.showerror("Cannot import", str(exc), parent=self)
            return
        self.m.update(upd)
        self._show()
        messagebox.showinfo("Imported", "Loaded " + ", ".join(f + ".npy" for f in found) +
                            ". The fundamental diagram now uses these values (explicit mode).",
                            parent=self)

    def _clear_cells(self):
        for k in self.mnet.PER_CELL:
            if isinstance(self.m[k], (list, tuple)):
                self.m[k] = float(np.mean(self.m[k]))
        self._show()

    def _ok(self):
        try:
            m = self._read(strict=True)
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc), parent=self)
            return
        self.on_ok(m)
        self.destroy()


class VSLDialog(EventsDialog):
    """Variable speed limits (used by METANET)."""

    def __init__(self, master, cfg, on_ok):
        tk.Toplevel.__init__(self, master)
        self.title("Variable speed limits")
        self.transient(master)
        self.configure(background=theme.PANEL)
        self.cfg, self.on_ok = cfg, on_ok
        N = len(cfg.cells)
        self.rows = [_VslRow(e) for e in (cfg.vsl or [])]

        def cell_setter(attr):
            def f(r, t):
                v = int(float(t))
                if not 1 <= v <= N:
                    raise ValueError(f"Cell must be between 1 and {N}.")
                setattr(r, attr, v)
            return f

        def set_time(attr):
            def f(r, t):
                setattr(r, attr, _parse_time(t))
            return f

        def set_speed(r, t):
            v = float(t)
            if v <= 0:
                raise ValueError("The limit must be positive.")
            r.speed = v

        cols = [Col("first", "From cell", 80, kind="str", get=lambda r: str(r.first),
                    set=cell_setter("first")),
                Col("last", "To cell", 80, kind="str", get=lambda r: str(r.last),
                    set=cell_setter("last")),
                Col("start", "Starts", 80, kind="str", get=lambda r: _hhmm(r.start),
                    set=set_time("start")),
                Col("end", "Ends", 80, kind="str", get=lambda r: _hhmm(r.end),
                    set=set_time("end")),
                Col("speed", "Limit (mph)", 100, kind="str",
                    get=lambda r: f"{r.speed:g}  ({r.speed * 1.609344:.0f} km/h)", set=set_speed)]
        f = ttk.Frame(self, padding=12)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Each limit caps the desired speed V(ρ) of METANET on a range of cells "
                          "between two times (V ← min(V, (1+α)·limit), with α in METANET "
                          "parameters). CTM runs ignore these limits.", style="Muted.TLabel",
                  wraplength=620, justify="left").pack(anchor="w", pady=(0, 8))
        self.table = EditableTree(f, cols, self.rows, lambda i, r: f"Limit {i + 1}", height=7,
                                  label_width=80)
        self.table.tree.heading("_row", text="")
        self.table.pack(fill="both", expand=True)
        b = ttk.Frame(f)
        b.pack(fill="x", pady=(10, 0))
        ttk.Button(b, text="Add limit", command=self._add).pack(side="left")
        ttk.Button(b, text="Delete limit", command=self._delete).pack(side="left", padx=6)
        ttk.Button(b, text="OK", style="Primary.TButton", command=self._ok).pack(side="right")
        ttk.Button(b, text="Cancel", command=self.destroy).pack(side="right", padx=6)
        place_over(self, master)
        self.grab_set()

    def _add(self):
        n = len(self.cfg.cells)
        self.rows.append(_VslRow({"first": max(1, n // 2 - 2), "last": max(1, n // 2 + 2),
                                  "start": 7.0, "end": 9.0, "speed": 50.0}))
        self.table.refresh(keep=False)
        self.table.select(len(self.rows) - 1)

    def _ok(self):
        for k, r in enumerate(self.rows):
            if r.end <= r.start or r.last < r.first:
                messagebox.showerror("Invalid limit", f"Limit {k + 1}: check its cells and "
                                     "times.", parent=self)
                return
        self.on_ok([r.as_dict() for r in self.rows])
        self.destroy()


class _VslRow:
    def __init__(self, d):
        self.first, self.last = int(d.get("first", 1)), int(d.get("last", 1))
        self.start, self.end = float(d.get("start", 7.0)), float(d.get("end", 9.0))
        self.speed = float(d.get("speed", 50.0))

    def as_dict(self):
        return {"first": self.first, "last": self.last, "start": self.start,
                "end": self.end, "speed": self.speed}
