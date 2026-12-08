"""
Batch-mode example (no GUI).  Open in IDLE and press F5.

Runs a configuration for its whole demand profile, saves the results and
draws a few plots, like `ctmsim myconfig 1` followed by plotsim in MATLAB.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))

from freewaysim import run_batch                    # noqa: E402
from freewaysim.plotsim import plotsim              # noqa: E402

CONFIG = os.path.join(HERE, "examples", "demo_freeway.json")

if __name__ == "__main__":
    out = os.path.join(HERE, "examples", "demo_freeway_data.npz")
    sim = run_batch(CONFIG, data_file=out, control=False)
    plotsim(out, "speed", show=False)
    plotsim(out, "vht", show=False)
    plotsim(out, "ttime")                       # last call shows all figures
