"""
Freeway data model for FreeWaySim.

Field names deliberately mirror the MATLAB `celldata` structure and the
configuration-file variables described in Appendix A of the CTMSIM
documentation (Kurzhanskiy, UCB/EECS-2007-148), so MATLAB code and Python
code can be read side by side.

Units (same as CTMSIM): miles, hours, vehicles per hour (vph),
vehicles per mile (vpm).  All fundamental-diagram values are TOTAL for the
cell, not per lane.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, fields
from typing import Optional

import numpy as np

EPS = np.finfo(float).eps

from .metanet import DEFAULTS as _MN_DEFAULTS  # noqa: E402


@dataclass
class Cell:
    """One freeway cell (one element of MATLAB `celldata`)."""
    PMstart: float = 0.0
    PMend: float = 0.5
    lanes: float = 4.0
    FDfmax: float = 8000.0       # capacity (vph)
    FDrhocrit: float = 124.0     # critical density (vpm)
    FDrhojam: float = 640.0      # jam density (vpm)
    # on-ramp
    ORname: str = ""
    ORlanes: float = 0.0
    ORflow: float = 0.0
    ORfmax: float = 0.0
    ORqsize: float = 0.0
    ORgamma: float = 0.0
    ORxi: float = 0.0
    ORknob: float = 0.0
    ORmlcontroller: Optional[dict] = None
    ORqcontroller: Optional[dict] = None
    # off-ramp
    FRname: str = ""
    FRlanes: float = 0.0
    FRbeta: float = 0.0
    FRfmax: float = 0.0
    FRknob: float = 0.0

    def __post_init__(self):
        for f in fields(self):
            if f.type in ("float", float):
                setattr(self, f.name, float(getattr(self, f.name)))
        self.ORname = str(self.ORname or "")
        self.FRname = str(self.FRname or "")

    # ---- derived quantities -------------------------------------------
    @property
    def length(self) -> float:
        return abs(self.PMend - self.PMstart)

    @property
    def has_onramp(self) -> bool:
        return bool(self.ORname)

    @property
    def has_offramp(self) -> bool:
        return bool(self.FRname)

    @property
    def vf(self) -> float:
        """Free-flow speed implied by the triangular FD (mph)."""
        return self.FDfmax / self.FDrhocrit

    @property
    def w(self) -> float:
        """Congestion-wave speed implied by the triangular FD (mph)."""
        return self.FDfmax / (self.FDrhojam - self.FDrhocrit)

    # ---- (de)serialisation --------------------------------------------
    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["ORmlcontroller"] = copy.deepcopy(self.ORmlcontroller)
        d["ORqcontroller"] = copy.deepcopy(self.ORqcontroller)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Cell":
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in known}
        for k in ("ORname", "FRname"):
            kw[k] = str(kw.get(k) or "")
        for k in ("ORmlcontroller", "ORqcontroller"):
            kw[k] = copy.deepcopy(kw.get(k)) or None
        return cls(**kw)

    def copy(self) -> "Cell":
        return Cell.from_dict(self.to_dict())


def _arr_or_none(x):
    if x is None:
        return None
    a = np.atleast_2d(np.asarray(x, dtype=float))
    return a if a.size else None


@dataclass
class Config:
    """A CTMSIM configuration (the contents of a MATLAB config .mat file)."""
    cells: list = field(default_factory=list)
    freeway: str = "Freeway XYZ"
    TS: float = 1.0                  # requested sampling period (h); clipped by CFL
    plotTS: float = 1.0 / 60.0       # plotting/recording period (h)
    timeout: float = 0.0             # pause between GUI refreshes (s)
    taxislim: int = 100
    yoColorRatio: tuple = (0.95, 0.95)
    initialDensities: Optional[list] = None
    inflow: Optional[float] = None
    outflow: Optional[float] = None
    ifKnob: float = 1.0
    ofKnob: float = 1.0
    demandProfile: Optional[np.ndarray] = None   # K x (N+2): [inflow, OR demands, outflow]
    demandTS: float = 1.0 / 12.0
    betaProfile: Optional[np.ndarray] = None     # K x N
    betaTS: float = 1.0 / 12.0
    frflowProfile: Optional[np.ndarray] = None   # K x N
    frflowTS: float = 1.0 / 12.0
    maxSimStep: float = math.inf
    maxSimTime: float = 24.0
    dataFile: str = ""
    speedModel: str = "standard"     # "standard" or "calibrated"
    legacyControllerTiming: bool = False  # reproduce auto_control.m counter-order bug
    events: list = field(default_factory=list)  # [{"cell", "start", "end", "capacityFactor", "label"}]
    model: str = "ctm"               # traffic model: "ctm" or "metanet"
    metanet: dict = field(default_factory=lambda: dict(_MN_DEFAULTS))
    vsl: list = field(default_factory=list)     # [{"first", "last", "start", "end", "speed" (mph)}]

    def __post_init__(self):
        self.demandProfile = _arr_or_none(self.demandProfile)
        self.betaProfile = _arr_or_none(self.betaProfile)
        self.frflowProfile = _arr_or_none(self.frflowProfile)

    @property
    def N(self) -> int:
        return len(self.cells)

    def pm_data(self) -> np.ndarray:
        """Cell boundaries in post miles (N+1 values), like get_pm_data.m."""
        return np.array([c.PMstart for c in self.cells] + [self.cells[-1].PMend])

    def copy(self) -> "Config":
        c = copy.copy(self)
        c.cells = [cell.copy() for cell in self.cells]
        for k in ("demandProfile", "betaProfile", "frflowProfile"):
            v = getattr(self, k)
            setattr(c, k, None if v is None else v.copy())
        if self.initialDensities is not None:
            c.initialDensities = list(self.initialDensities)
        c.events = [dict(e) for e in (self.events or [])]
        c.metanet = copy.deepcopy(self.metanet)
        c.vsl = [dict(e) for e in (self.vsl or [])]
        return c


def assign_pm(cells, pmstart: float, direction: int):
    """Re-number post miles from `pmstart` (direction +1 = L->R, -1 = R->L)."""
    pm = pmstart
    for c in cells:
        L = c.length
        c.PMstart = pm
        c.PMend = pm + direction * L
        pm = c.PMend
    return cells


def make_cell(length, lanes, pmstart=0.0, direction=1,
              fmax_lane=2000.0, rhoc_lane=31.0, rhoj_lane=160.0,
              onramp=None, offramp=None) -> Cell:
    """Convenience constructor using per-lane FD values (like fwconfig)."""
    c = Cell(PMstart=pmstart, PMend=pmstart + direction * length, lanes=lanes,
             FDfmax=fmax_lane * lanes, FDrhocrit=rhoc_lane * lanes,
             FDrhojam=rhoj_lane * lanes)
    if onramp:
        c.ORname = onramp
        c.ORlanes = 1.0
        c.ORfmax = 1500.0
        c.ORqsize = 100.0
        c.ORgamma = 1.0
        c.ORxi = 1.0
        c.ORknob = 1.0
    if offramp:
        c.FRname = offramp
        c.FRlanes = 1.0
        c.FRfmax = 1500.0
        c.FRbeta = 0.1
        c.FRknob = 1.0
    return c


def sample_config() -> Config:
    """
    A 20-cell demo freeway (10 miles) with five on-ramps, four off-ramps and a
    lane drop (4 -> 3 lanes) that becomes an active bottleneck in the AM and
    PM peaks.  Includes a 24-hour, 5-minute demand profile.  The upstream
    section is long enough for the peak queues to fit.
    """
    layout = [  # (length mi, lanes, on-ramp, off-ramp)
        (0.5, 4, None, None),
        (0.5, 4, None, None),
        (0.5, 4, None, "Cedar Ave"),
        (0.5, 4, "Cedar Ave", None),
        (0.5, 4, None, None),
        (0.5, 4, None, None),
        (0.5, 4, None, None),
        (0.5, 4, None, None),
        (0.5, 4, None, None),
        (0.5, 4, "Maple Ave", None),
        (0.5, 4, None, "Oak St"),
        (0.5, 4, "Oak St", None),
        (0.5, 4, None, None),
        (0.5, 4, "Pine Blvd", "Pine Blvd"),
        (0.5, 4, None, None),
        (0.5, 3, None, None),           # lane drop: bottleneck
        (0.5, 3, None, "Elm Rd"),
        (0.5, 3, "Elm Rd", None),
        (0.5, 4, None, None),
        (0.5, 4, None, None),
    ]
    cells, pm = [], 10.0
    for L, lanes, onr, offr in layout:
        c = make_cell(L, lanes, pmstart=pm, onramp=onr, offramp=offr)
        cells.append(c)
        pm = c.PMend

    # 24 h demand profile at 5-minute resolution
    t = (np.arange(288) + 0.5) / 12.0          # hours
    am = np.exp(-0.5 * ((t - 8.0) / 1.1) ** 2)
    pm_ = np.exp(-0.5 * ((t - 17.5) / 1.4) ** 2)
    base = 0.15 + 0.25 * np.clip(np.sin(np.pi * (t - 5) / 18), 0, None)
    N = len(cells)
    prof = np.zeros((288, N + 2))
    prof[:, 0] = 7000 * base + 3900 * am + 3300 * pm_          # mainline inflow
    ramp_scale = {3: 0.6, 9: 1.0, 11: 0.9, 13: 0.8, 17: 0.7}
    for i, s in ramp_scale.items():
        prof[:, i + 1] = s * (300 * base / 0.4 + 700 * am + 650 * pm_)
    prof[:, -1] = 8000.0                                        # downstream capacity

    return Config(cells=cells, freeway="Demo Freeway (east)", TS=25 / 3600,
                  plotTS=5 / 60, timeout=0.0, demandProfile=prof,
                  demandTS=1 / 12, inflow=prof[0, 0], outflow=8000.0,
                  initialDensities=[0.4 * c.FDrhocrit for c in cells])
