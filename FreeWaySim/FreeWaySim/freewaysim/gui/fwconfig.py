"""Freeway configuration editor (Python counterpart of fwconfig.m)."""
from __future__ import annotations

import os
import tkinter as tk

import numpy as np
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .. import config_io
from ..model import Cell, Config, assign_pm, make_cell
from . import theme
from .dialogs import _set_F, _set_rc, _set_rj
from .drawing import draw_freeway_layout
from .table_editor import Col, EditableTree, field_col, fit_to_screen

FILETYPES = [("FreeWaySim configuration", "*.json *.mat"), ("JSON", "*.json"),
             ("MATLAB", "*.mat"), ("All files", "*.*")]


def _set_or_name(c, name):
    if not name:
        c.ORname = ""
        c.ORlanes = c.ORfmax = c.ORqsize = c.ORflow = 0.0
        c.ORgamma = c.ORxi = c.ORknob = 0.0
        c.ORmlcontroller = c.ORqcontroller = None
        return
    if not c.has_onramp:
        c.ORlanes, c.ORfmax, c.ORqsize = 1.0, 1500.0, 100.0
        c.ORgamma = c.ORxi = c.ORknob = 1.0
    c.ORname = name


def _set_fr_name(c, name):
    if not name:
        c.FRname = ""
        c.FRlanes = c.FRfmax = c.FRbeta = c.FRknob = 0.0
        return
    if not c.has_offramp:
        c.FRlanes, c.FRfmax, c.FRbeta, c.FRknob = 1.0, 1500.0, 0.1, 1.0
    c.FRname = name


class FreewayEditor:
    def __init__(self, master=None, config: Config = None, path=None, on_use=None):
        self.standalone = master is None
        if self.standalone:
            self.win = tk.Tk()
            theme.apply(self.win)
        else:
            self.win = tk.Toplevel(master)
            self.win.transient(master)
        self.win.title("FreeWaySim freeway editor")
        self.win.configure(background=theme.PANEL)
        fit_to_screen(self.win, 1220, 760)
        self.on_use, self.path = on_use, path
        self.cfg = config.copy() if config is not None else Config(
            cells=[make_cell(0.5, 4)], freeway="New freeway")
        self.cells = self.cfg.cells
        self.direction = 1 if self.cells[0].PMend >= self.cells[0].PMstart else -1
        self.dirty = False
        self._build()
        self._redraw()
        self.win.protocol("WM_DELETE_WINDOW", self._close)

    # ---------------------------------------------------------------- UI
    def _build(self):
        w = self.win
        top = ttk.Frame(w, padding=(12, 10, 12, 4))
        top.pack(fill="x")
        ttk.Label(top, text="Freeway name").pack(side="left")
        self.name = tk.StringVar(value=self.cfg.freeway)
        e = ttk.Entry(top, textvariable=self.name, width=28)
        e.pack(side="left", padx=(6, 18))
        e.bind("<FocusOut>", lambda _e: self._mark())
        ttk.Label(top, text="Start post mile").pack(side="left")
        self.pm0 = tk.StringVar(value=f"{self.cells[0].PMstart:g}")
        pe = ttk.Entry(top, textvariable=self.pm0, width=8)
        pe.pack(side="left", padx=(6, 18))
        pe.bind("<Return>", lambda _e: self._renumber())
        pe.bind("<FocusOut>", lambda _e: self._renumber())
        ttk.Label(top, text="Traffic moves toward").pack(side="left")
        self.dir = tk.StringVar(value="increasing post miles" if self.direction > 0
                                else "decreasing post miles")
        cb = ttk.Combobox(top, textvariable=self.dir, state="readonly", width=22,
                          values=["increasing post miles", "decreasing post miles"])
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._renumber())

        self.fig = Figure(figsize=(10, 1.9), dpi=90)
        self.ax = self.fig.add_axes([0.03, 0.28, 0.95, 0.68])
        self.canvas = FigureCanvasTkAgg(self.fig, master=w)
        self.canvas.get_tk_widget().pack(fill="x", padx=12)

        bot = ttk.Frame(w, padding=12)
        bot.pack(side="bottom", fill="x")
        self._build_bottom(bot)
        mid = ttk.Frame(w, padding=(12, 6))
        mid.pack(fill="both", expand=True)
        has_or = lambda c: c.has_onramp          # noqa: E731
        has_fr = lambda c: c.has_offramp         # noqa: E731

        def set_len(c, v):
            if v <= 0:
                raise ValueError("Cell length must be positive.")
            c.PMend = c.PMstart + self.direction * v
            self._renumber(redraw=False)

        cols = [
            Col("length", "Length (mi)", 85, get=lambda c: c.length, set=set_len),
            field_col("lanes", "Lanes", 60, lo=0.3, hi=12),
            Col("FDfmax", "Capacity", 80, get=lambda c: c.FDfmax, set=_set_F),
            Col("FDrhocrit", "Crit. dens.", 80, get=lambda c: c.FDrhocrit, set=_set_rc),
            Col("FDrhojam", "Jam dens.", 80, get=lambda c: c.FDrhojam, set=_set_rj),
            Col("ORname", "On-ramp", 120, kind="str", get=lambda c: c.ORname, set=_set_or_name),
            field_col("ORlanes", "OR lanes", 70, applies=has_or),
            field_col("ORfmax", "OR capacity", 90, applies=has_or),
            field_col("ORqsize", "OR queue", 75, applies=has_or),
            Col("FRname", "Off-ramp", 120, kind="str", get=lambda c: c.FRname, set=_set_fr_name),
            field_col("FRlanes", "FR lanes", 70, applies=has_fr),
            field_col("FRfmax", "FR capacity", 90, applies=has_fr),
            field_col("FRbeta", "Split ratio", 80, applies=has_fr, hi=1.0),
        ]
        side = ttk.Frame(mid, padding=(12, 0, 0, 0))
        side.pack(side="right", fill="y")
        self.table = EditableTree(mid, cols, self.cells, lambda i, c: f"{i + 1}",
                                  on_change=lambda i: self._changed(),
                                  on_select=lambda i: self._redraw(table=False), height=12,
                                  label_width=56)
        self.table.pack(side="left", fill="both", expand=True)
        for text, cmd in (("Add cell after", self._add), ("Duplicate cell", self._dup),
                          ("Delete cell", self._delete), ("Move up", lambda: self._move(-1)),
                          ("Move down", lambda: self._move(1))):
            ttk.Button(side, text=text, command=cmd).pack(fill="x", pady=2)
        box = ttk.LabelFrame(side, text="Per-lane values", padding=8)
        box.pack(fill="x", pady=(12, 0))
        self.per_lane = {}
        for k, (lbl, v) in {"fmax": ("Capacity (vphpl)", 2000), "rhoc": ("Crit. density (vpmpl)", 31),
                            "rhoj": ("Jam density (vpmpl)", 160)}.items():
            ttk.Label(box, text=lbl).pack(anchor="w")
            var = tk.StringVar(value=str(v))
            ttk.Entry(box, textvariable=var, width=10).pack(anchor="w", pady=(0, 4))
            self.per_lane[k] = var
        ttk.Button(box, text="Apply to selected cell",
                   command=self._apply_per_lane).pack(fill="x", pady=(4, 0))
        ttk.Label(box, text="New cells also use these.", style="Muted.TLabel").pack(anchor="w")

    def _build_bottom(self, bot):
        ttk.Label(bot, text="Double-click a value to edit it. Type a ramp name to add a ramp; "
                            "clear the name to remove it.", style="Muted.TLabel",
                  wraplength=520, justify="left").pack(side="left")
        if self.on_use is not None:
            ttk.Button(bot, text="Use in simulator", style="Primary.TButton",
                       command=self._use).pack(side="right")
        else:
            ttk.Button(bot, text="Open in simulator", style="Primary.TButton",
                       command=self._launch).pack(side="right")
        ttk.Button(bot, text="Save as…", command=self._save).pack(side="right", padx=6)
        ttk.Button(bot, text="Open…", command=self._open).pack(side="right")

    # ----------------------------------------------------------- actions
    def _mark(self):
        self.dirty = True

    def _changed(self):
        self._mark()
        self._redraw(table=False)

    def _renumber(self, redraw=True):
        try:
            pm0 = float(self.pm0.get())
        except ValueError:
            pm0 = self.cells[0].PMstart
        self.direction = 1 if self.dir.get().startswith("increasing") else -1
        assign_pm(self.cells, pm0, self.direction)
        self._mark()
        if redraw:
            self._redraw()

    def _sel(self):
        i = self.table.selected_index()
        return 0 if i is None else i

    def _per_lane_cell(self, lanes, length=0.5):
        try:
            f, rc, rj = (float(self.per_lane[k].get()) for k in ("fmax", "rhoc", "rhoj"))
        except ValueError:
            raise ValueError("Per-lane values must be numbers.")
        if not 0 < rc < rj or f <= 0:
            raise ValueError("Need capacity > 0 and 0 < critical < jam density.")
        return make_cell(length, lanes, 0.0, self.direction, f, rc, rj)

    def _add(self):
        i = self._sel()
        try:
            c = self._per_lane_cell(self.cells[i].lanes, self.cells[i].length)
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc), parent=self.win)
            return
        self.cells.insert(i + 1, c)
        self._prof_insert(i + 1, src=None, ref=i)
        self._after_structure(i + 1)

    def _dup(self):
        i = self._sel()
        self.cells.insert(i + 1, self.cells[i].copy())
        self._prof_insert(i + 1, src=i, ref=i)
        self._after_structure(i + 1)

    def _delete(self):
        if len(self.cells) == 1:
            self.win.bell()
            return
        i = self._sel()
        del self.cells[i]
        self._prof_delete(i)
        self._after_structure(min(i, len(self.cells) - 1))

    def _move(self, d):
        i = self._sel()
        j = i + d
        if 0 <= j < len(self.cells):
            self.cells[i], self.cells[j] = self.cells[j], self.cells[i]
            self._prof_swap(i, j)
            self._after_structure(j)

    # --- keep demand / split-ratio / off-ramp-flow profiles in step with cells
    def _profiles(self, n_before):
        """(name, array, column offset) for every profile that fits n_before cells."""
        out = []
        p = self.cfg.demandProfile
        if p is not None and p.shape[1] == n_before + 2:
            out.append(("demandProfile", p, 1))
        for k in ("betaProfile", "frflowProfile"):
            p = getattr(self.cfg, k)
            if p is not None and p.shape[1] in (n_before, n_before + 2):
                out.append((k, p, 1 if p.shape[1] == n_before + 2 else 0))
        return out

    def _prof_insert(self, j, src, ref):
        n_before = len(self.cells) - 1
        for k, p, off in self._profiles(n_before):
            col = p[:, src + off] if src is not None else np.zeros(p.shape[0])
            setattr(self.cfg, k, np.insert(p, j + off, col, axis=1))
        d = self.cfg.initialDensities
        if d is not None and len(d) == n_before:
            d = list(d)
            d.insert(j, d[ref] if d else 0.0)
            self.cfg.initialDensities = d

    def _prof_delete(self, j):
        n_before = len(self.cells) + 1
        for k, p, off in self._profiles(n_before):
            setattr(self.cfg, k, np.delete(p, j + off, axis=1))
        d = self.cfg.initialDensities
        if d is not None and len(d) == n_before:
            self.cfg.initialDensities = [x for k, x in enumerate(d) if k != j]

    def _prof_swap(self, i, j):
        n = len(self.cells)
        for k, p, off in self._profiles(n):
            p = p.copy()
            p[:, [i + off, j + off]] = p[:, [j + off, i + off]]
            setattr(self.cfg, k, p)
        d = self.cfg.initialDensities
        if d is not None and len(d) == n:
            d = list(d)
            d[i], d[j] = d[j], d[i]
            self.cfg.initialDensities = d

    def _apply_per_lane(self):
        i = self._sel()
        try:
            c = self._per_lane_cell(self.cells[i].lanes)
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc), parent=self.win)
            return
        self.cells[i].FDfmax, self.cells[i].FDrhocrit, self.cells[i].FDrhojam = \
            c.FDfmax, c.FDrhocrit, c.FDrhojam
        self._after_structure(i)

    def _after_structure(self, sel):
        self._renumber(redraw=False)
        self.table.refresh(keep=False)
        self.table.select(sel)
        self._redraw(table=False)

    def _redraw(self, table=True):
        if table:
            self.table.refresh()
        draw_freeway_layout(self.ax, self.cells, self.table.selected_index())
        self.canvas.draw_idle()

    def _finalize(self) -> Config:
        """Return a consistent Config (drops profiles that no longer fit)."""
        cfg = self.cfg
        cfg.freeway = self.name.get().strip() or "Freeway"
        N, dropped = len(self.cells), []
        if cfg.demandProfile is not None and cfg.demandProfile.shape[1] != N + 2:
            cfg.demandProfile = None
            dropped.append("demand profile")
        for k in ("betaProfile", "frflowProfile"):
            p = getattr(cfg, k)
            if p is not None and p.shape[1] not in (N, N + 2):
                setattr(cfg, k, None)
                dropped.append(k)
        for k, v in list(cfg.metanet.items()):
            if isinstance(v, (list, tuple)) and len(v) not in (1, N):
                cfg.metanet[k] = float(np.mean(v))
                dropped.append(f"per-cell METANET {k} (now its average)")
        if cfg.initialDensities is not None and len(cfg.initialDensities) != N:
            cfg.initialDensities = None
            dropped.append("initial densities")
        if dropped:
            messagebox.showwarning(
                "Profiles removed",
                "The number of cells changed, so these no longer fit and were removed: "
                + ", ".join(dropped) + ".", parent=self.win)
        config_io.validate_config(cfg)
        return cfg

    def _save(self):
        try:
            cfg = self._finalize()
        except ValueError as exc:
            messagebox.showerror("Cannot save", str(exc), parent=self.win)
            return
        p = filedialog.asksaveasfilename(parent=self.win, defaultextension=".json",
                                         filetypes=FILETYPES,
                                         initialfile=os.path.basename(self.path or "freeway.json"))
        if p:
            config_io.save_config(cfg, p)
            self.path, self.dirty = p, False

    def _open(self):
        if self.dirty and not messagebox.askyesno(
                "Discard changes?", "Discard unsaved changes to this freeway?", parent=self.win):
            return
        p = filedialog.askopenfilename(parent=self.win, filetypes=FILETYPES)
        if not p:
            return
        try:
            cfg = config_io.load_config(p)
        except Exception as exc:                       # noqa: BLE001
            messagebox.showerror("Cannot open", str(exc), parent=self.win)
            return
        self.cfg, self.cells, self.path = cfg, cfg.cells, p
        self.table.rows = self.cells
        self.name.set(cfg.freeway)
        self.pm0.set(f"{self.cells[0].PMstart:g}")
        self.direction = 1 if self.cells[0].PMend >= self.cells[0].PMstart else -1
        self.dir.set("increasing post miles" if self.direction > 0 else "decreasing post miles")
        self.dirty = False
        self._redraw()

    def _use(self):
        try:
            cfg = self._finalize()
        except ValueError as exc:
            messagebox.showerror("Invalid freeway", str(exc), parent=self.win)
            return
        self.on_use(cfg)
        self.win.destroy()

    def _launch(self):
        try:
            cfg = self._finalize()
        except ValueError as exc:
            messagebox.showerror("Invalid freeway", str(exc), parent=self.win)
            return
        from .main_window import CTMSimApp
        CTMSimApp(master=self.win, config=cfg.copy(), path=self.path)

    def _close(self):
        if self.dirty and not messagebox.askyesno(
                "Close editor?", "Close without saving your changes?", parent=self.win):
            return
        self.win.destroy()

    def mainloop(self):
        self.win.mainloop()
