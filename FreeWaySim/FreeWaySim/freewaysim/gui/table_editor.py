"""Spreadsheet-like table used by all per-cell editors (double-click to edit)."""
from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, ttk
from typing import Callable, Optional

from . import theme


@dataclass
class Col:
    key: str
    label: str
    width: int = 90
    get: Optional[Callable] = None          # row object -> value
    set: Optional[Callable] = None          # (row object, value) -> None
    applies: Callable = lambda row: True    # is this value meaningful for row?
    kind: str = "float"                     # "float" | "str"
    fmt: str = "{:.5g}"
    lo: Optional[float] = None
    hi: Optional[float] = None

    @property
    def editable(self):
        return self.set is not None

    def show(self, row):
        if not self.applies(row):
            return "—"
        v = self.get(row)
        if self.kind == "str":
            return str(v or "")
        try:
            return self.fmt.format(v)
        except (TypeError, ValueError):
            return str(v)

    def parse(self, text):
        if self.kind == "str":
            return text.strip()
        v = float(text)
        if self.lo is not None and v < self.lo:
            raise ValueError(f"{self.label} must be at least {self.lo:g}.")
        if self.hi is not None and v > self.hi:
            raise ValueError(f"{self.label} must be at most {self.hi:g}.")
        return v


def field_col(key, label, width=90, applies=lambda c: True, lo=0.0, hi=None,
              kind="float", fmt="{:.5g}", editable=True):
    """Column bound directly to an attribute of the row object."""
    return Col(key, label, width,
               get=lambda c, k=key: getattr(c, k),
               set=(lambda c, v, k=key: setattr(c, k, v)) if editable else None,
               applies=applies, kind=kind, fmt=fmt, lo=lo, hi=hi)


class EditableTree(ttk.Frame):
    """Treeview whose cells can be edited in place."""

    def __init__(self, master, columns, rows, row_label, on_change=None,
                 on_select=None, height=12, label_width=150):
        super().__init__(master)
        self.columns, self.rows, self.row_label = columns, rows, row_label
        self.on_change, self.on_select = on_change, on_select
        keys = ["_row"] + [c.key for c in columns]
        self.tree = ttk.Treeview(self, columns=keys, show="headings",
                                 height=height, selectmode="browse")
        self.tree.heading("_row", text="Cell")
        self.tree.column("_row", width=label_width, anchor="w", stretch=False)
        for c in columns:
            self.tree.heading(c.key, text=c.label)
            self.tree.column(c.key, width=c.width, anchor="e" if c.kind != "str" else "w",
                             stretch=False)
        ys = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        xs = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.tree.tag_configure("odd", background="#F7F8F7")
        self.tree.bind("<Double-1>", self._begin_edit)
        self.tree.bind("<Return>", self._begin_edit_keyboard)
        self.tree.bind("<<TreeviewSelect>>", self._selected)
        self._editor = None
        self.refresh()

    # ------------------------------------------------------------------
    def refresh(self, keep=True):
        sel = self.selected_index() if keep else None
        self.tree.delete(*self.tree.get_children())
        for i, r in enumerate(self.rows):
            vals = [self.row_label(i, r)] + [c.show(r) for c in self.columns]
            self.tree.insert("", "end", iid=str(i), values=vals,
                             tags=("odd",) if i % 2 else ())
        if self.rows:
            self.select(sel if sel is not None and sel < len(self.rows) else 0)

    def select(self, i):
        self.tree.selection_set(str(i))
        self.tree.see(str(i))

    def selected_index(self):
        s = self.tree.selection()
        return int(s[0]) if s else None

    def _selected(self, _e=None):
        if self.on_select and self.selected_index() is not None:
            self.on_select(self.selected_index())

    # ------------------------------------------------------------ editing
    def _begin_edit_keyboard(self, _e):
        i = self.selected_index()
        if i is None:
            return
        for k, c in enumerate(self.columns):
            if c.editable and c.applies(self.rows[i]):
                self._open_editor(i, k)
                return

    def _begin_edit(self, event):
        if self.tree.identify("region", event.x, event.y) != "cell":
            return
        iid = self.tree.identify_row(event.y)
        col = int(self.tree.identify_column(event.x)[1:]) - 2   # skip "_row"
        if not iid or col < 0:
            return
        self._open_editor(int(iid), col)

    def _open_editor(self, i, k):
        c, row = self.columns[k], self.rows[i]
        if not c.editable:
            self.bell()
            return
        if not c.applies(row) and c.kind != "str":
            self.bell()
            return
        self._close_editor()
        bbox = self.tree.bbox(str(i), c.key)
        if not bbox:
            return
        x, y, w, h = bbox
        e = ttk.Entry(self.tree)
        cur = c.get(row)
        e.insert(0, "" if cur is None else (str(cur) if c.kind == "str" else f"{cur:.10g}"))
        e.select_range(0, "end")
        e.place(x=x, y=y, width=max(w, 70), height=h)
        e.focus_set()
        e.bind("<Return>", lambda _e: self._commit(i, k))
        e.bind("<KP_Enter>", lambda _e: self._commit(i, k))
        e.bind("<Tab>", lambda _e: self._commit(i, k, advance=True))
        e.bind("<Escape>", lambda _e: self._close_editor())
        e.bind("<FocusOut>", lambda _e: self._commit(i, k, quiet=True))
        self._editor = e

    def _close_editor(self):
        if self._editor is not None:
            ed, self._editor = self._editor, None
            ed.destroy()
            self.tree.focus_set()

    def _commit(self, i, k, advance=False, quiet=False):
        if self._editor is None:
            return "break"
        c, row = self.columns[k], self.rows[i]
        text = self._editor.get()
        try:
            c.set(row, c.parse(text))
        except ValueError as exc:
            if quiet:
                self._close_editor()
            else:
                self.bell()
                messagebox.showerror("Invalid value", str(exc) if str(exc) and
                                     not str(exc).startswith("could not") else
                                     f"'{text}' is not a valid number.", parent=self)
            return "break"
        self._close_editor()
        self.refresh()
        if self.on_change:
            self.on_change(i)
        if advance:
            for k2 in range(k + 1, len(self.columns)):
                if self.columns[k2].editable and self.columns[k2].applies(row):
                    self._open_editor(i, k2)
                    break
        return "break"


def fit_to_screen(win, width, height):
    """Size a window to (width, height) but never larger than the screen."""
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    w, h = min(width, sw - 40), min(height, sh - 90)
    win.geometry(f"{w}x{h}+{max((sw - w) // 2, 0)}+{max((sh - h) // 3, 0)}")


def place_over(win, master):
    """Centre a dialog over its parent window."""
    win.update_idletasks()
    try:
        mx, my = master.winfo_rootx(), master.winfo_rooty()
        mw, mh = master.winfo_width(), master.winfo_height()
    except Exception:                                  # noqa: BLE001
        return
    w, h = win.winfo_reqwidth(), win.winfo_reqheight()
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    x = min(max(mx + (mw - w) // 2, 0), max(sw - w, 0))
    y = min(max(my + (mh - h) // 3, 0), max(sh - h - 40, 0))
    win.geometry(f"+{x}+{y}")


def copy_cell_values(dst_cells, src_cells):
    """Copy every field from working copies back into the live cells."""
    for d, s in zip(dst_cells, src_cells):
        for k, v in s.to_dict().items():
            setattr(d, k, v)


class CellTableDialog(tk.Toplevel):
    """Generic per-cell editor: table + optional side plot + OK/Cancel."""

    def __init__(self, master, title, cells, columns, on_ok, note="",
                 apply_all=False, side_plot=None, extra_builder=None):
        super().__init__(master)
        self.title(title)
        self.configure(background=theme.PANEL)
        self.transient(master)
        self.cells = [c.copy() for c in cells]
        self.columns, self.on_ok = columns, on_ok
        self.side_plot = side_plot
        self.extra = {}

        body = ttk.Frame(self, padding=12)
        body.pack(fill="both", expand=True)
        if note:
            ttk.Label(body, text=note, style="Muted.TLabel", wraplength=760,
                      justify="left").pack(anchor="w", pady=(0, 8))
        mid = ttk.Frame(body)
        mid.pack(fill="both", expand=True)

        def label(i, c):
            names = [n for n in (c.ORname, c.FRname) if n]
            return f"{i + 1}" + (f"  {' / '.join(dict.fromkeys(names))}" if names else "")

        self.table = EditableTree(mid, columns, self.cells, label,
                                  on_change=self._changed, on_select=self._selected,
                                  height=min(16, max(6, len(cells))))
        self.table.pack(side="left", fill="both", expand=True)
        if side_plot is not None:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
            self.fig = Figure(figsize=(3.6, 3.0), dpi=90)
            self.canvas = FigureCanvasTkAgg(self.fig, master=mid)
            self.canvas.get_tk_widget().pack(side="left", fill="both", padx=(10, 0))

        if extra_builder is not None:
            ex = ttk.Frame(body)
            ex.pack(fill="x", pady=(10, 0))
            self.extra = extra_builder(ex)

        ttk.Label(body, text="Double-click a value (or press Enter) to edit it.",
                  style="Muted.TLabel").pack(anchor="w", pady=(6, 0))
        btns = ttk.Frame(body)
        btns.pack(fill="x", pady=(10, 0))
        if apply_all:
            ttk.Button(btns, text="Copy selected row to all ramps",
                       command=self._apply_all).pack(side="left")
        ttk.Button(btns, text="OK", style="Primary.TButton",
                   command=self._ok).pack(side="right")
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="right", padx=6)
        self._selected(0)
        place_over(self, master)
        self.grab_set()

    def _changed(self, i):
        self._selected(i)

    def _selected(self, i):
        if self.side_plot is not None and i is not None and i < len(self.cells):
            self.fig.clear()
            self.side_plot(self.fig, self.cells[i], i)
            self.canvas.draw_idle()

    def _apply_all(self):
        i = self.table.selected_index()
        if i is None:
            return
        src = self.cells[i]
        for k, c in enumerate(self.cells):
            for col in self.columns:
                if col.editable and col.kind != "str" and col.applies(c) and col.applies(src):
                    col.set(c, col.get(src))
        self.table.refresh()

    def _ok(self):
        try:
            extra = {k: f() for k, f in self.extra.items()}
            self.on_ok(self.cells, extra)
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc), parent=self)
            return
        self.destroy()
