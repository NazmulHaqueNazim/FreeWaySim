"""
Freeway configuration editor (fwconfig).  Open in IDLE and press F5.
Set CONFIG to edit an existing .json/.mat configuration, or leave it as None
to start a new freeway.
"""
import os
import sys

CONFIG = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from freewaysim.config_io import load_config      # noqa: E402
from freewaysim.gui.fwconfig import FreewayEditor  # noqa: E402

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else CONFIG
    FreewayEditor(config=load_config(path) if path else None, path=path).mainloop()
