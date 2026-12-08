"""Simple viewer for the bundled Markdown help (README.md)."""
from __future__ import annotations

import re
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from . import theme
from .table_editor import fit_to_screen


def show_markdown(master, title, path):
    win = tk.Toplevel(master)
    win.title(title)
    fit_to_screen(win, 860, 760)
    txt = tk.Text(win, wrap="word", relief="flat", background="white", padx=22, pady=16)
    sb = ttk.Scrollbar(win, orient="vertical", command=txt.yview)
    txt.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    txt.pack(fill="both", expand=True)
    base = tkfont.nametofont("TkDefaultFont").cget("family")
    txt.configure(font=(base, 10))
    txt.tag_configure("h1", font=(base, 18, "bold"), foreground=theme.SIGN_GREEN, spacing3=8)
    txt.tag_configure("h2", font=(base, 14, "bold"), spacing1=12, spacing3=4)
    txt.tag_configure("h3", font=(base, 12, "bold"), spacing1=8, spacing3=2)
    txt.tag_configure("code", font=("Courier", 10), background="#F2F4F3", lmargin1=12,
                      lmargin2=12)
    txt.tag_configure("bullet", lmargin1=12, lmargin2=28)
    txt.tag_configure("bold", font=(base, 10, "bold"))
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        lines = [f"Help file not found: {path}"]
    in_code = False
    for line in lines:
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code or line.startswith("|"):
            txt.insert("end", line + "\n", "code")
        elif line.startswith("### "):
            txt.insert("end", line[4:] + "\n", "h3")
        elif line.startswith("## "):
            txt.insert("end", line[3:] + "\n", "h2")
        elif line.startswith("# "):
            txt.insert("end", line[2:] + "\n", "h1")
        else:
            tag = "bullet" if re.match(r"^\s*([-*]|\d+\.)\s", line) else ()
            if tag:
                line = re.sub(r"^(\s*)[-*]\s", r"\1•  ", line)
            for k, part in enumerate(re.split(r"\*\*(.+?)\*\*", line.replace("`", ""))):
                txt.insert("end", part, ("bold", tag) if k % 2 else tag)
            txt.insert("end", "\n", tag)
    txt.configure(state="disabled")
    return win
