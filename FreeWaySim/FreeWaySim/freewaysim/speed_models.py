"""
Speed models used by the mainline-flow computation.

"standard"   : w and v come from each cell's triangular fundamental diagram
               (w = Fmax/(rho_jam - rho_crit), v = Fmax/rho_crit), as in the
               original CTMSIM.

"calibrated" : port of your BackWave.m / FreeFlow.m.  In your modified
               simulation_step.m these are called as
                   w = BackWave(densities_out(i), i+1)
                   v = FreeFlow(densities_out(i-1), i)     % for cell i-1
               so "link" = (1-based cell number) + 1.  Links 2..5 therefore map
               to cells 1..4.  For links you have not calibrated the MATLAB
               `otherwise` branch returned w = 0 (which blocks all flow into
               that cell); here the cell's FD value is used instead.

Edit backwave_calibrated / freeflow_calibrated to re-calibrate.
"""
from __future__ import annotations

import numpy as np


def backwave_calibrated(rho: float, link: int):
    """Density-dependent congestion-wave speed (mph). None = not calibrated."""
    if link == 1:
        return 20.0
    if link == 2:
        rho = min(rho, 800.0)
        w = -0.126 * rho + 36.274
        return abs(min(-18.0, w))
    if link == 3:
        rho = min(rho, 1164.0)
        w = -0.079 * rho + 31.50
        return abs(min(-15.75, w))
    if link == 4:
        rho = min(rho, 964.0)
        w = -0.147 * rho + 39.05
        return abs(min(-22.32, w))
    if link == 5:
        return 20.0
    return None


def freeflow_calibrated(rho: float, link: int):
    """Free-flow speed (mph) per link. None = not calibrated."""
    table = {1: 30.0, 2: 55.44, 3: 40.0, 4: 40.0, 5: 30.0}
    return table.get(link)


class StandardModel:
    name = "standard"
    label = "Standard triangular FD"

    def backwave(self, P, dens):
        return P.w

    def freeflow(self, P, dens):
        return P.vf

    def max_freeflow(self, P):
        return P.vf


class CalibratedModel:
    name = "calibrated"
    label = "Calibrated (BackWave / FreeFlow)"

    def backwave(self, P, dens):
        out = P.w.copy()
        for i in range(len(out)):
            v = backwave_calibrated(float(dens[i]), i + 2)
            if v is not None:
                out[i] = v
        return out

    def freeflow(self, P, dens):
        out = P.vf.copy()
        for i in range(len(out)):
            v = freeflow_calibrated(float(dens[i]), i + 2)
            if v is not None:
                out[i] = v
        return out

    def max_freeflow(self, P):
        # used for the CFL time-step limit
        return np.maximum(P.vf, self.freeflow(P, np.zeros(len(P.vf))))


MODELS = {"standard": StandardModel(), "calibrated": CalibratedModel()}


def get_model(name: str):
    return MODELS.get(name, MODELS["standard"])
