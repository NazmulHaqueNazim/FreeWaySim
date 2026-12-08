"""
CTMSIM simulation engine (Asymmetric Cell Transmission Model).

Ports of: simulation_step.m, simulation_step_2.m, get_rbflow(_2).m,
adjust_or_demands.m, adjust_or_flow_limits.m, adjust_or_flows.m,
adjust_or_data.m, adjust_fr_split_ratios.m, adjust_fr_flows.m,
set_or_flows.m, set_fr_split_ratios.m, auto_control.m and the main loop of
ctmGUI.m / ctmBATCH.m.

Conventions (same as MATLAB):
    flows[i]   = mainline flow ENTERING cell i (flows[0] comes from `inflow`)
    frflows[i] = off-ramp flow leaving cell i
    orflows[i] = on-ramp flow entering cell i
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import controllers as ctl
from . import metanet as mnet
from .model import EPS, Config
from .speed_models import get_model

QUANTITIES = ("density", "flow", "speed", "demand", "orflow", "orqueue",
              "frflow", "frbeta", "vht", "vmt", "delay", "ploss")
AGGREGATES = ("traveltime", "tvh", "tvm", "cdelay", "cploss", "unserved", "mlqueue")
CUM_KEYS = ("entered_mainline", "entered_ramps", "exited_offramps", "exited_downstream",
            "storage_error", "mainline_demand", "mainline_accepted", "ramp_demand",
            "queue_vh", "sim_hours", "storage_start", "ramp_released")


class CellParams:
    """Snapshot of cell parameters as numpy arrays (built once per step)."""
    _FIELDS = ("lanes", "FDfmax", "FDrhocrit", "FDrhojam", "ORflow", "ORfmax",
               "ORqsize", "ORgamma", "ORxi", "ORknob", "ORlanes", "FRbeta",
               "FRfmax", "FRknob")

    def __init__(self, cells):
        for f in self._FIELDS:
            setattr(self, f, np.array([getattr(c, f) for c in cells], float))
        self.l = np.array([c.length for c in cells], float)
        self.has_or = np.array([c.has_onramp for c in cells])
        self.has_fr = np.array([c.has_offramp for c in cells])
        self.F, self.rc, self.rj = self.FDfmax, self.FDrhocrit, self.FDrhojam
        self.gamma, self.xi, self.beta = self.ORgamma, self.ORxi, self.FRbeta
        self.vf = self.F / self.rc
        self.w = self.F / (self.rj - self.rc)
        self.F_nom = self.F.copy()      # nominal capacity (incidents only lower self.F)


def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / np.where(b != 0, b, 1.0), 0.0)


# ----------------------------------------------------------- adjust_* ports
def adjust_or_demands(demands, P):
    return np.where(P.has_or, np.maximum(0.0, P.ORknob * demands), 0.0)


def adjust_or_flow_limits(dens, P, ts):
    dn = P.xi * (P.rj - dens) * (P.l / ts)
    return np.minimum(dn, P.ORfmax)


def adjust_or_flows(dens, orflows, P, ts):
    dn = P.xi * (P.rj - dens) * (P.l / ts)
    return np.minimum(np.minimum(dn, P.ORfmax), orflows)


def adjust_or_data(demands, orflows, orqueues, ts):
    f = np.minimum(orflows, demands + orqueues / ts)
    q = np.maximum(0.0, orqueues + (demands - f) * ts)
    return f, q


def adjust_fr_split_ratios(betas, P):
    return np.where(P.has_fr, np.clip(P.FRknob * betas, 0.0, 1.0), 0.0)


def adjust_fr_flows(dens, frflows, P, ts):
    f = (P.vf / P.l) * (dens * P.l + P.gamma * P.ORflow * ts)
    f = np.where(P.has_fr, f, 0.0)
    return np.minimum(np.minimum(P.FRfmax, P.FRknob * frflows), f)


def set_or_flows(cells, flows):
    for c, f in zip(cells, flows):
        c.ORflow = float(f) if (c.has_onramp and f >= 0) else 0.0


def set_fr_split_ratios(cells, betas):
    for c, b in zip(cells, betas):
        c.FRbeta = float(b) if (c.has_offramp and 0.0 <= b <= 1.0) else 0.0


# ------------------------------------------------------ boundary outflows
def rbflow(density, orflow, P, outflow, ts):
    """get_rbflow.m: flow leaving the last cell (mainline + off-ramp)."""
    l, v, b = P.l[-1], P.vf[-1], P.beta[-1]
    n = density * l
    r = P.gamma[-1] * orflow * ts
    ml = min((1 - b) * (v / l) * (n + r), outflow)
    fr = b / (1 - b) * ml if b < 1 else (v / l) * (n + r)
    fr = min(fr, P.FRfmax[-1])
    if b > 0:
        ml = (1 - b) / b * fr
    return ml + fr


def rbflow_2(density, orflow, frflow, P, outflow, ts):
    """get_rbflow_2.m: last-cell outflow when off-ramp flow is prescribed."""
    l, v = P.l[-1], P.vf[-1]
    n = density * l
    r = P.gamma[-1] * orflow * ts
    ml = max(0.0, min((v / l) * (n + r) - frflow, outflow))
    return ml + frflow


# ----------------------------------------------------------- one time step
@dataclass
class StepResult:
    densities: np.ndarray
    flows: np.ndarray
    frflows: np.ndarray     # step 1: computed off-ramp flows; step 2: input
    frbetas: np.ndarray     # step 2: computed split ratios; step 1: current
    speeds: np.ndarray
    vht: np.ndarray
    vmt: np.ndarray
    ploss: np.ndarray
    tt: float
    vin: float = 0.0        # veh/h entering the mainline in the density update
    vout: float = 0.0       # veh/h leaving the mainline in the density update
    vin_main: float = 0.0   # part of vin entering at the upstream end
    vout_ramps: float = 0.0 # part of vout leaving by off-ramps (cells 1..N-1)
    mlqueue: float = 0.0    # METANET: vehicles waiting at the upstream end


def _finish(P, model, dens, fl, out_last, outflow_cells, orqueues, ts):
    """Speeds, VMT, travel time, VHT and productivity loss (shared)."""
    l = P.l
    vcap = model.freeflow(P, dens)
    sp = np.where(dens <= 1e-7, vcap, _safe_div(outflow_cells, dens))
    # As in simulation_step.m: speeds are capped at v_f except in the last
    # cell, whose speed is (outflow / density) uncapped.
    sp[:-1] = np.minimum(sp[:-1], vcap[:-1])
    vmt = dens * l * ts * sp
    with np.errstate(divide="ignore"):
        tt = float(np.sum(60.0 * l / sp))
    vht = (dens * l + orqueues) * ts
    ploss = np.where(dens > P.rc, l * (1 - fl / P.F_nom) * ts, 0.0)
    return sp, vmt, tt, vht, ploss


def simulation_step(P, model, densities, orflows, orqueues, flows, frflows,
                    inflow, outflow, ts, sstep) -> StepResult:
    """Port of simulation_step.m (off-ramp flows computed from split ratios)."""
    N, l = len(P.l), P.l
    vin = vout = vin_main = vout_ramps = 0.0
    if sstep < 0:
        dens = densities.copy()
    else:
        qi = flows + orflows
        qo = np.empty(N)
        qo[:-1] = flows[1:] + frflows[:-1]
        qo[-1] = rbflow(densities[-1], orflows[-1], P, outflow, ts)
        dens = np.maximum(0.0, np.minimum(densities + (ts / l) * (qi - qo), P.rj))
        vin, vout = float(flows[0] + orflows.sum()), float(frflows[:-1].sum() + qo[-1])
        vin_main, vout_ramps = float(flows[0]), float(frflows[:-1].sum())

    # mainline flows
    w = model.backwave(P, dens)
    v = model.freeflow(P, dens)
    n = dens * l
    gr = P.gamma * P.ORflow * ts
    val2 = np.maximum(0.0, (w / l) * (P.rj * l - (n + gr)))
    val2 = np.minimum(val2, P.F)
    val1 = np.concatenate(([P.F[0]], P.F[:-1]))
    b = P.beta
    val3 = np.concatenate(([inflow], (1 - b[:-1]) * (v[:-1] / l[:-1]) * (n[:-1] + gr[:-1])))
    fl = np.minimum(np.minimum(val1, val2), val3)
    bu = b[:-1]
    mid = (bu > 0) & (bu < 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        over = mid & ((bu / (1 - bu)) * fl[1:] > P.FRfmax[:-1])
        cap = (1 - bu) / bu * P.FRfmax[:-1]
    fl[1:] = np.where(over, cap, fl[1:])
    fl[1:] = np.where(bu >= 1, 0.0, fl[1:])

    # off-ramp flows
    frf = np.zeros(N)
    lt1 = bu < 1
    with np.errstate(divide="ignore", invalid="ignore"):
        f_lt = bu / (1 - bu) * fl[1:]
    f_eq = np.minimum((P.vf[:-1] / l[:-1]) * (n[:-1] + gr[:-1]), P.FRfmax[:-1])
    frf[:-1] = np.where(lt1, f_lt, f_eq)
    qo_last = rbflow(dens[-1], P.ORflow[-1], P, outflow, ts)
    frf[-1] = min(b[-1] * qo_last, P.FRfmax[-1])

    out_cells = np.empty(N)
    out_cells[:-1] = fl[1:] + frf[:-1]
    out_cells[-1] = qo_last
    sp, vmt, tt, vht, ploss = _finish(P, model, dens, fl, qo_last, out_cells, orqueues, ts)
    return StepResult(dens, fl, frf, b.copy(), sp, vht, vmt, ploss, tt, vin, vout,
                      vin_main, vout_ramps)


def simulation_step_2(P, model, densities, orflows, orqueues, flows, frflows,
                      inflow, outflow, ts, sstep) -> StepResult:
    """Port of simulation_step_2.m (off-ramp flows prescribed, betas computed)."""
    N, l = len(P.l), P.l
    vin = vout = vin_main = vout_ramps = 0.0
    if sstep < 0:
        dens = densities.copy()
    else:
        qi = flows + orflows
        qo = np.empty(N)
        qo[:-1] = flows[1:] + frflows[:-1]
        qo[-1] = rbflow_2(densities[-1], orflows[-1], frflows[-1], P, outflow, ts)
        dens = np.maximum(0.0, np.minimum(densities + (ts / l) * (qi - qo), P.rj))
        vin, vout = float(flows[0] + orflows.sum()), float(frflows[:-1].sum() + qo[-1])
        vin_main, vout_ramps = float(flows[0]), float(frflows[:-1].sum())

    w = model.backwave(P, dens)
    v = model.freeflow(P, dens)
    n = dens * l
    gr = P.gamma * P.ORflow * ts
    val2 = np.maximum(0.0, (w / l) * (P.rj * l - (n + gr)))
    val1 = np.concatenate(([P.F[0]], P.F[:-1]))
    val3 = np.concatenate(([inflow], np.maximum(
        0.0, (v[:-1] / l[:-1]) * (n[:-1] + gr[:-1]) - frflows[:-1])))
    fl = np.minimum(np.minimum(val1, val2), val3)

    frb = np.zeros(N)
    frb[:-1] = _safe_div(frflows[:-1], fl[1:] + frflows[:-1])
    qo_last = rbflow_2(dens[-1], P.ORflow[-1], frflows[-1], P, outflow, ts)
    frb[-1] = frflows[-1] / qo_last if qo_last > 0 else 0.0

    out_cells = np.empty(N)
    out_cells[:-1] = fl[1:] + frflows[:-1]
    out_cells[-1] = qo_last
    sp, vmt, tt, vht, ploss = _finish(P, model, dens, fl, qo_last, out_cells, orqueues, ts)
    return StepResult(dens, fl, frflows.copy(), frb, sp, vht, vmt, ploss, tt, vin, vout,
                      vin_main, vout_ramps)


# ------------------------------------------------------------------ history
@dataclass
class History:
    time_min: list = field(default_factory=list)
    density: list = field(default_factory=list)
    flow: list = field(default_factory=list)
    speed: list = field(default_factory=list)
    demand: list = field(default_factory=list)
    orflow: list = field(default_factory=list)
    orqueue: list = field(default_factory=list)
    frflow: list = field(default_factory=list)
    frbeta: list = field(default_factory=list)
    vht: list = field(default_factory=list)
    vmt: list = field(default_factory=list)
    delay: list = field(default_factory=list)
    ploss: list = field(default_factory=list)
    traveltime: list = field(default_factory=list)
    tvh: list = field(default_factory=list)
    tvm: list = field(default_factory=list)
    cdelay: list = field(default_factory=list)
    cploss: list = field(default_factory=list)
    unserved: list = field(default_factory=list)   # mainline demand turned away (veh)
    mlqueue: list = field(default_factory=list)    # METANET upstream origin queue (veh)

    def __len__(self):
        return len(self.time_min)

    def array(self, name) -> np.ndarray:
        """Per-cell quantity as (T x N) array, or aggregate as (T,) array."""
        data = getattr(self, name)
        if name in QUANTITIES:
            return np.array(data) if data else np.zeros((0, 0))
        return np.array(data, dtype=float)

    def clear(self, keep_last=False):
        for k in self.__dataclass_fields__:
            lst = getattr(self, k)
            setattr(self, k, lst[-1:] if keep_last else [])


# ---------------------------------------------------------------- simulator
class Simulator:
    """Holds the simulation state and advances it one time step at a time."""

    def __init__(self, config: Config):
        self.cfg = config
        self.cells = config.cells
        has_d = config.demandProfile is not None
        self.flags = {
            "auto_demand": has_d,
            "auto_control": False,
            "queue_control": False,
            "auto_beta": False,
            "auto_frflow": False,
        }
        self.inflow = config.inflow if config.inflow is not None else self.cells[0].FDfmax
        self.outflow = config.outflow if config.outflow is not None else self.cells[-1].FDfmax
        self.mn_down_density = None      # optional hook: f(time_step) -> veh/mi/lane
        self._arrays = None
        self.snapshot_ramp_values()
        self.reset()

    # ------------------------------------------------------------ models
    @property
    def is_metanet(self):
        return self.cfg.model == "metanet"

    @property
    def model_label(self):
        if self.is_metanet:
            return "METANET"
        return "CTM, calibrated speeds" if self.cfg.speedModel == "calibrated" else "CTM"

    def _lane_factor(self):
        f = np.ones(len(self.cells))
        for e in self.active_events():
            f[int(e["cell"]) - 1] = max(0.0, float(e["capacityFactor"]))
        return f

    def mn_params(self):
        return mnet.MNParams(self.cfg.metanet, self.cells, self._lane_factor())

    def _model_arrays(self, mn=None):
        if self.is_metanet:
            mn = mn or self.mn_params()
            return {"crit": mn.crit, "cap": mn.cap, "jam": mn.jam, "vf": mn.vf,
                    "w": mn.cap / np.maximum(mn.jam - mn.crit, 1e-9)}
        c = self.cells
        return {"crit": np.array([x.FDrhocrit for x in c]), "cap": np.array([x.FDfmax for x in c]),
                "jam": np.array([x.FDrhojam for x in c]), "vf": np.array([x.vf for x in c]),
                "w": np.array([x.w for x in c])}

    def critical_densities(self):
        return self._model_arrays()["crit"]

    def capacities(self, with_events=False):
        if self.is_metanet:
            mn = self.mn_params()
            return mn.cap_lane * (mn.lanes if with_events else mn.lanes_nom)
        if with_events:
            return self._apply_events(CellParams(self.cells)).F
        return np.array([x.FDfmax for x in self.cells])

    def free_speeds(self):
        if self.is_metanet:
            return self.mn_params().vf
        P = CellParams(self.cells)
        return self.model.freeflow(P, np.asarray(self.densities))

    def jam_densities(self):
        return self._model_arrays()["jam"]

    def active_vsl(self, t_h=None):
        """Speed limit per cell (mph, inf where none) for METANET, or None."""
        t = self.time_h if t_h is None else t_h
        lim, found = np.full(len(self.cells), np.inf), False
        for e in self.cfg.vsl or []:
            if e["start"] <= t < e["end"]:
                a, b = max(1, int(e["first"])), min(len(self.cells), int(e["last"]))
                lim[a - 1:b] = np.minimum(lim[a - 1:b], float(e["speed"]))
                found = True
        return lim if found else None

    # ------------------------------------------------------------ timing
    @property
    def model(self):
        return get_model(self.cfg.speedModel)

    def cfl_limit(self) -> float:
        """Largest stable TS: min(cell length) / max(free-flow speed), as in ctmGUI.m.
        For METANET also no longer than the relaxation time tau."""
        P = CellParams(self.cells)
        if self.is_metanet:
            mn = mnet.MNParams(self.cfg.metanet, self.cells)
            return float(min(np.min(P.l) / np.max(mn.vf), np.min(mn.tau))) - EPS
        return float(np.min(P.l) / np.max(self.model.max_freeflow(P))) - EPS

    def update_timing(self):
        cfg = self.cfg
        self.TS = min(cfg.TS, self.cfl_limit())
        if self.is_metanet:                  # a step that divides the profile interval
            base = cfg.demandTS if cfg.demandProfile is not None else cfg.plotTS
            self.TS = base / math.ceil(base / self.TS - 1e-9)
        self.plot_period = max(int(round(cfg.plotTS / self.TS)), 1)
        self.demand_period = max(int(round(cfg.demandTS / self.TS)), 1)
        self.beta_period = max(int(round(cfg.betaTS / self.TS)), 1)
        self.frflow_period = max(int(round(cfg.frflowTS / self.TS)), 1)
        self.ctrl_periods = np.ones(len(self.cells), dtype=int)
        for i, c in enumerate(self.cells):
            m = c.ORmlcontroller
            if m and "TS" in m:
                self.ctrl_periods[i] = max(1, int(round(float(m["TS"]) / self.TS)))

    # ------------------------------------------------------------- state
    def snapshot_ramp_values(self):
        """Remember on-ramp flows / split ratios that CLEAR restores."""
        self.initial_orflows = [c.ORflow for c in self.cells]
        self.initial_betas = [c.FRbeta for c in self.cells]

    def reset(self):
        """Start from initial conditions (CLEAR while stopped)."""
        N = len(self.cells)
        for c, f, b in zip(self.cells, self.initial_orflows, self.initial_betas):
            c.ORflow, c.FRbeta = f, b
        init = self.cfg.initialDensities
        self.densities = (np.array(init, float) if init is not None
                          else np.array([c.FDrhocrit for c in self.cells]))
        self.orflows = np.array([c.ORfmax for c in self.cells], float)
        self.orflows_prev = self.orflows.copy()
        self.orqueues = np.zeros(N)
        self.flows = np.zeros(N)
        self.frflows = np.zeros(N)
        self.frbetas = np.array([c.FRbeta for c in self.cells], float)
        self.speeds = np.zeros(N)
        self.demands = np.zeros(N)
        self.ctrl_counts = np.zeros(N, dtype=int)
        self.time_step = -1
        self.time_h = 0.0
        self.count = -1
        self.acc = {k: np.zeros(N) for k in ("vht", "vmt", "ploss")}
        self.acc_unserved = 0.0
        self.cum = {k: 0.0 for k in CUM_KEYS}
        self.cum["storage_start"] = float(np.sum(self.densities *
                                                 np.array([c.length for c in self.cells])))
        self.demand_index = self.demand_count = 0
        self.beta_index = self.beta_count = 0
        self.frflow_index = self.frflow_count = 0
        self.profile_finished = False
        self.ctx = ctl.ControllerContext(self)
        self.history = History()
        self.last_tt = 0.0
        self.mlqueue = 0.0
        self.update_timing()
        if self.is_metanet:                  # start in equilibrium with the densities
            self.speeds = self.mn_params().equilibrium_speed(self.densities)

    def clear_history(self):
        """CLEAR pressed while running: drop history, keep current state."""
        self.history.clear(keep_last=True)

    @property
    def started(self):
        return self.time_step >= 0

    # ------------------------------------------------- profile bookkeeping
    def _advance_profile(self, name, K, period):
        idx = getattr(self, f"{name}_index")
        cnt = getattr(self, f"{name}_count")
        if cnt == 0:
            idx += 1
            if idx > K:
                idx = 1
                self.profile_finished = True
        if cnt + 1 == period:
            cnt = -1
        cnt += 1
        setattr(self, f"{name}_index", idx)
        setattr(self, f"{name}_count", cnt)
        return idx - 1

    # ----------------------------------------------------------- events
    def active_events(self, t_h=None):
        """Incidents / capacity events active at time t_h (default: now)."""
        t = self.time_h if t_h is None else t_h
        return [e for e in (self.cfg.events or [])
                if e["start"] <= t < e["end"] and 1 <= int(e["cell"]) <= len(self.cells)]

    def _apply_events(self, P):
        """Lower capacity on cells with an active event (v and w stay nominal)."""
        for e in self.active_events():
            i = int(e["cell"]) - 1
            P.F[i] = P.F_nom[i] * max(0.0, float(e["capacityFactor"]))
        return P

    # ----------------------------------------------------- auto control
    def _auto_control(self, demands):
        """Port of auto_control.m (counters kept in cell order)."""
        cells, ts = self.cells, self.TS
        new = self.orflows.copy()
        for i in range(len(cells) - 1, -1, -1):      # downstream to upstream
            c = cells[i]
            if not c.has_onramp:
                self.ctrl_counts[i] = 0
                continue
            if self.ctrl_counts[i] == 0:
                mlc = c.ORmlcontroller
                if not mlc:
                    new[i] = c.ORfmax
                else:
                    f = ctl.lookup(mlc["name"], "mainline")
                    new = np.asarray(f(self.densities, new, cells, ts, i, self.ctx), float)
                qc = c.ORqcontroller
                if self.flags["queue_control"] and qc:
                    f = ctl.lookup(qc["name"], "queue")
                    qf = np.asarray(f(demands, new, self.orqueues, cells, ts, i, self.ctx), float)
                else:
                    qf = new
                new = np.maximum(new, qf)
            nxt = self.ctrl_counts[i] + 1
            self.ctrl_counts[i] = 0 if nxt == self.ctrl_periods[i] else nxt
        if self.cfg.legacyControllerTiming:
            # auto_control.m builds new_counts from downstream to upstream and
            # returns it unreversed, so counters land on the wrong cells.
            self.ctrl_counts = self.ctrl_counts[::-1].copy()
        if not self.ctx.state.get("nodelete"):
            self.ctx.state.clear()
        return new

    # -------------------------------------------------------------- step
    def step(self) -> bool:
        """Advance one time step.  Returns True if a record was stored."""
        cfg, cells, ts, N = self.cfg, self.cells, self.TS, len(self.cells)
        if self.count + 1 == self.plot_period:
            self.count = -1
        self.count += 1
        P = self._apply_events(CellParams(cells))
        mn = self.mn_params() if self.is_metanet else None
        self._arrays = self._model_arrays(mn)

        # on-ramp demands, flows and queues
        dp = cfg.demandProfile
        if self.flags["auto_demand"] and dp is not None:
            k = self._advance_profile("demand", dp.shape[0], self.demand_period)
            row = dp[k]
            self.inflow = cfg.ifKnob * row[0]
            self.outflow = cfg.ofKnob * row[-1]
            demands = adjust_or_demands(row[1:N + 1], P)
            if self.flags["auto_control"]:
                orflows = self._auto_control(demands)
            elif mn is not None:
                orflows = mnet.ramp_supply(mn, self.densities, P.ORfmax)
            else:
                orflows = adjust_or_flow_limits(self.densities, P, ts)
        else:
            demands = P.ORflow.copy()
            orflows = demands.copy()
        if mn is not None:
            orflows = np.minimum(np.minimum(orflows, P.ORfmax),
                                 mnet.ramp_supply(mn, self.densities, P.ORfmax))
        else:
            orflows = adjust_or_flows(self.densities, orflows, P, ts)
        orflows, self.orqueues = adjust_or_data(demands, orflows, self.orqueues, ts)
        set_or_flows(cells, orflows)
        if self.time_step == -1:
            self.orflows_prev = orflows.copy()

        # off-ramp split ratios
        bp = cfg.betaProfile
        if self.flags["auto_beta"] and bp is not None:
            k = self._advance_profile("beta", bp.shape[0], self.beta_period)
            row = bp[k]
            row = row[1:N + 1] if row.size == N + 2 else row[:N]
            set_fr_split_ratios(cells, adjust_fr_split_ratios(row, P))
        else:
            set_fr_split_ratios(cells, [c.FRbeta for c in cells])
        P = self._apply_events(CellParams(cells))

        fp = cfg.frflowProfile
        use_fr = self.flags["auto_frflow"] and fp is not None
        if use_fr:
            k = self._advance_profile("frflow", fp.shape[0], self.frflow_period)
            row = fp[k]
            row = row[1:N + 1] if row.size == N + 2 else row[:N]
            frflows = adjust_fr_flows(self.densities, row, P, ts)
        if mn is not None:
            if use_fr:                      # prescribed exit flows -> split ratios
                q_now = self.densities * self.speeds
                b = np.where(P.has_fr, np.clip(frflows / np.maximum(q_now, 1e-9), 0, 1), 0)
                set_fr_split_ratios(cells, b)
                P = self._apply_events(CellParams(cells))
            res = self._metanet_core(P, mn, orflows, ts)
            frflows = res.frflows
        elif use_fr:
            res = simulation_step_2(P, self.model, self.densities, self.orflows_prev,
                                    self.orqueues, self.flows, frflows, self.inflow,
                                    self.outflow, ts, self.time_step)
            set_fr_split_ratios(cells, res.frbetas)
        else:
            res = simulation_step(P, self.model, self.densities, self.orflows_prev,
                                  self.orqueues, self.flows, self.frflows, self.inflow,
                                  self.outflow, ts, self.time_step)
            frflows = res.frflows

        self.cum["ramp_demand"] += float(np.sum(demands)) * ts
        self.cum["ramp_released"] += float(np.sum(orflows)) * ts
        if self.time_step >= 0:                       # exact vehicle accounting
            c = self.cum
            stored_before = float(np.sum(self.densities * P.l))
            stored_after = float(np.sum(res.densities * P.l))
            c["entered_mainline"] += res.vin_main * ts
            c["entered_ramps"] += (res.vin - res.vin_main) * ts
            c["exited_offramps"] += res.vout_ramps * ts
            c["exited_downstream"] += (res.vout - res.vout_ramps) * ts
            c["storage_error"] += stored_after - stored_before - (res.vin - res.vout) * ts
            c["mainline_demand"] += self.inflow * ts
            c["mainline_accepted"] += (res.vin_main if mn is not None
                                       else min(self.inflow, res.flows[0])) * ts
            c["queue_vh"] += (float(np.sum(self.orqueues)) + res.mlqueue) * ts
            c["sim_hours"] += ts
            if mn is None:
                self.acc_unserved += max(self.inflow - res.flows[0], 0.0) * ts
        self.densities, self.flows, self.speeds = res.densities, res.flows, res.speeds
        if mn is not None:
            self.mlqueue = res.mlqueue
        self.frflows = frflows
        self.frbetas = np.nan_to_num(res.frbetas)
        self.orflows_prev = orflows.copy()
        self.orflows = orflows
        self.demands = demands
        self.last_tt = res.tt

        # VHT, VMT, productivity loss accumulated over the plotting period
        if self.time_step >= 0:
            self.acc["vht"] += res.vht
            self.acc["vmt"] += res.vmt
            self.acc["ploss"] += res.ploss
        else:
            self.acc["vht"] = self.plot_period * res.vht
            self.acc["vmt"] = self.plot_period * res.vmt
            self.acc["ploss"] = self.plot_period * res.ploss

        self.time_step += 1
        if self.time_step > 0:
            self.time_h += ts
        if self.count > 0:
            return False
        self._record()
        return True

    def _metanet_core(self, P, mn, r, ts):
        """One METANET update packaged like a CTM StepResult."""
        N, beta = len(self.cells), P.beta
        if self.mn_down_density is not None:
            dl = float(self.mn_down_density(self.time_step))
        elif self.outflow < mn.cap_lane[-1] * mn.lanes[-1] * (1 - 1e-9):
            dl = mn.congested_density_lane(N - 1, self.outflow)
        else:
            dl = self.densities[-1] / mn.lanes[-1]          # free outflow
        out = mnet.step(mn, self.densities, self.speeds, r, beta, self.inflow, self.mlqueue,
                        dl, ts, self.active_vsl())
        if self.time_step < 0:                  # first call records the initial state
            rho, v, mlq = self.densities.copy(), self.speeds.copy(), self.mlqueue
            vin = vout = vin_main = vout_ramps = 0.0
        else:
            rho, v, mlq = out["rho"], out["v"], out["mlqueue"]
            vin, vout, vin_main, vout_ramps = out["vin"], out["vout"], out["q0"], out["vout_ramps"]
        l = mn.l
        q = rho * v
        flows = np.concatenate(([out["q0"]], (1 - beta[:-1]) * q[:-1]))
        vht = (rho * l + self.orqueues) * ts
        vht[0] += mlq * ts
        vmt = rho * l * v * ts
        with np.errstate(divide="ignore"):
            tt = float(np.sum(60.0 * l / v))
        ploss = np.where(rho > mn.crit, l * (1 - flows / mn.cap) * ts, 0.0)
        return StepResult(rho, flows, beta * q, beta.copy(), v, vht, vmt, ploss, tt, vin, vout,
                          vin_main, vout_ramps, mlq)

    def _record(self):
        h, a = self.history, self.acc
        vf = self.mn_params().vf if self.is_metanet else CellParams(self.cells).vf
        delay = np.maximum(a["vht"] - a["vmt"] / vf, 0.0)
        h.time_min.append(self.time_h * 60.0)
        h.density.append(self.densities.copy())
        h.flow.append(self.flows.copy())
        h.speed.append(self.speeds.copy())
        h.demand.append(np.asarray(self.demands, float).copy())
        h.orflow.append(self.orflows.copy())
        h.orqueue.append(self.orqueues.copy())
        h.frflow.append(np.asarray(self.frflows, float).copy())
        h.frbeta.append(self.frbetas.copy())
        h.vht.append(a["vht"].copy())
        h.vmt.append(a["vmt"].copy())
        h.delay.append(delay)
        h.ploss.append(a["ploss"].copy())
        h.traveltime.append(self.last_tt)
        h.tvh.append(float(a["vht"].sum()))
        h.tvm.append(float(a["vmt"].sum()))
        h.cdelay.append(float(delay.sum()))
        h.cploss.append(float(a["ploss"].sum()))
        h.unserved.append(self.acc_unserved)
        h.mlqueue.append(self.mlqueue)
        self.acc_unserved = 0.0
        for k in a:
            a[k] = np.zeros(len(self.cells))

    # -------------------------------------------------------- batch run
    def run(self, max_time_h=None, max_steps=None, progress=None):
        """Run until the profile ends or limits are hit (ctmBATCH loop)."""
        cfg = self.cfg
        max_time_h = cfg.maxSimTime if max_time_h is None else max_time_h
        max_steps = cfg.maxSimStep if max_steps is None else max_steps
        while (self.time_step <= max_steps and self.time_step * self.TS <= max_time_h
               and not self.profile_finished):
            rec = self.step()
            if rec and progress is not None:
                progress(self)
        return self.history
