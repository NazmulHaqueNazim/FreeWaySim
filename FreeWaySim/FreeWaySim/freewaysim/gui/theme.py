"""
Visual identity for the FreeWaySim GUI.

The header is styled like a freeway guide sign (sign green, white type); the
road strip under the plots uses the familiar congestion colours of traffic maps.
Everything else stays quiet so the data carries the screen.
"""
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

SIGN_GREEN = "#0E6B47"      # guide-sign green: header, primary action
SIGN_GREEN_DARK = "#0A5236"
CONCRETE = "#E4E7E5"        # window background
PANEL = "#F4F5F4"           # panels and dialogs
ASPHALT = "#33383D"         # road surface, primary text
MUTED = "#6B7378"           # secondary text, disabled values
LANE_YELLOW = "#F2C230"     # selection highlight

FREE = "#3BA55C"            # free flow
FREE_NEAR = "#F2C230"       # free flow near capacity
CONG_NEAR = "#EE7B30"       # congested, near capacity
CONG = "#C8323B"            # congested

LINE_FLOW = "#22272B"
LINE_DENSITY = "#2363B5"
LINE_LIMIT = "#C8323B"
BAR_DEMAND = "#F2C230"
BAR_FLOW = "#2363B5"
BAR_QUEUE = "#8E44AD"
BAR_FRFLOW = "#3BA55C"
BAR_BETA = "#17A2B8"
BAR_DELAY = "#8B1E2D"
BAR_VHT = "#C98A93"
BAR_VMT = "#7A3FB0"


def apply(root: tk.Misc):
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    base = tkfont.nametofont("TkDefaultFont")
    size = max(base.cget("size"), 10)
    base.configure(size=size)
    for name in ("TkTextFont", "TkMenuFont", "TkHeadingFont"):
        try:
            tkfont.nametofont(name).configure(size=size)
        except tk.TclError:
            pass
    fam = base.cget("family")
    root.option_add("*Font", base)
    root.configure(background=CONCRETE)

    style.configure(".", background=PANEL, foreground=ASPHALT)
    style.configure("TFrame", background=PANEL)
    style.configure("Concrete.TFrame", background=CONCRETE)
    style.configure("TLabel", background=PANEL, foreground=ASPHALT)
    style.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
    style.configure("TLabelframe", background=PANEL)
    style.configure("TLabelframe.Label", background=PANEL, foreground=ASPHALT,
                    font=(fam, size, "bold"))
    style.configure("TCheckbutton", background=PANEL)
    style.configure("TRadiobutton", background=PANEL)

    style.configure("Sign.TFrame", background=SIGN_GREEN)
    style.configure("SignTitle.TLabel", background=SIGN_GREEN, foreground="white",
                    font=(fam, size + 6, "bold"))
    style.configure("SignClock.TLabel", background=SIGN_GREEN, foreground="white",
                    font=(fam, size + 6, "bold"))
    style.configure("SignSmall.TLabel", background=SIGN_GREEN, foreground="#CFE6DA",
                    font=(fam, size - 1))

    style.configure("Primary.TButton", background=SIGN_GREEN, foreground="white",
                    bordercolor=SIGN_GREEN_DARK, padding=(14, 5), font=(fam, size, "bold"))
    style.map("Primary.TButton",
              background=[("disabled", "#9DB8AC"), ("active", SIGN_GREEN_DARK)],
              foreground=[("disabled", "#EEF3F0")])
    style.configure("Stop.TButton", padding=(14, 5))
    style.map("Stop.TButton", foreground=[("!disabled", CONG)])
    style.configure("TButton", padding=(10, 4))

    style.configure("Treeview", rowheight=int(size * 2.3), background="white",
                    fieldbackground="white")
    style.configure("Treeview.Heading", font=(fam, size - 1, "bold"))
    style.map("Treeview", background=[("selected", "#CFE6DA")],
              foreground=[("selected", ASPHALT)])
    return style
