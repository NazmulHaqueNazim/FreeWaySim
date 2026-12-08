"""
FreeWaySim launcher.  Open this file in IDLE and press F5.

To start with your own configuration, set CONFIG below to a .json or a MATLAB
.mat config file (the same files `ctmsim myconfig` used), or use
File > Open configuration in the window.
"""
import os
import sys

CONFIG = None          # e.g. r"C:\work\i210\i210_config.mat"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if sys.platform.startswith("win"):           # crisp text on high-DPI screens
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

from freewaysim.config_io import load_config      # noqa: E402
from freewaysim.gui.main_window import CTMSimApp  # noqa: E402

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else CONFIG
    cfg = load_config(path) if path else None
    CTMSimApp(config=cfg, path=path).mainloop()
