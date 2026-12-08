"""
On-ramp controllers (ports of controller_*.m).

Adding your own controller (the Python equivalent of editing ormlclist.mat):

    from freewaysim.controllers import mainline_controller

    @mainline_controller("Xyz", TS=1/120, Cmin=0.0, Cmax=5000.0, gain=0.5)
    def controller_xyz(densities, flows, cells, ts, idx, ctx):
        new = flows.copy()
        p = cells[idx].ORmlcontroller          # dict with your parameters
        ...
        new[idx] = ...
        return new

Put it in this file or in my_controllers.py (imported automatically).  It then
appears in Edit > On-ramp controllers.  Queue controllers use
@queue_controller and the signature
    (demands, orflows, orqueues, cells, ts, idx, ctx).

Arguments match the MATLAB functions, with 0-based `idx`.  `cells[i]` has the
same field names as MATLAB celldata(i).  `ctx` gives access to persistent
controller state (ctx.state, a dict that survives between time steps) and to
recorded history (ctx.recorded_density(k)).

Default parameter values marked "assumed" were not in the MATLAB sources you
shared (the struct defaults lived in ormlclist.mat); tune them for your site.
"""
from __future__ import annotations

import numpy as np

MAINLINE = {}   # lower-case name -> (display name, function, defaults)
QUEUE = {}


def mainline_controller(name, **defaults):
    defaults.setdefault("TS", 1 / 120)
    defaults.setdefault("Cmin", 0.0)
    defaults.setdefault("Cmax", 5000.0)

    def deco(func):
        MAINLINE[name.lower()] = (name, func, defaults)
        return func
    return deco


def queue_controller(name, **defaults):
    def deco(func):
        QUEUE[name.lower()] = (name, func, defaults)
        return func
    return deco


def mainline_names():
    return [v[0] for v in MAINLINE.values()]


def queue_names():
    return [v[0] for v in QUEUE.values()]


def default_params(name, kind="mainline"):
    reg = MAINLINE if kind == "mainline" else QUEUE
    entry = reg.get(str(name).lower())
    if entry is None:
        return None
    d = {"name": entry[0]}
    d.update({k: (list(v) if isinstance(v, (list, tuple)) else v)
              for k, v in entry[2].items()})
    return d


def lookup(name, kind="mainline"):
    reg = MAINLINE if kind == "mainline" else QUEUE
    entry = reg.get(str(name).lower())
    if entry is None:
        raise KeyError(f"No {kind} controller named '{name}'. "
                       f"Known: {[v[0] for v in reg.values()]}")
    return entry[1]


class ControllerContext:
    """State shared between controller calls (replaces global CTMSIM_ORC)."""

    def __init__(self, simulator=None):
        self.sim = simulator
        self.state = {}

    # Fundamental-diagram values of the active traffic model (CTM: the cell's
    # triangular diagram; METANET: its exponential diagram).  Use these in
    # controllers instead of cells[i].FDrhocrit so they work with both models.
    def _v(self, key, i, attr):
        a = getattr(self.sim, "_arrays", None) if self.sim is not None else None
        if a is not None:
            return float(a[key][i])
        return float(getattr(self.sim.cells[i], attr))

    def crit(self, i):
        return self._v("crit", i, "FDrhocrit")

    def cap(self, i):
        return self._v("cap", i, "FDfmax")

    def jam(self, i):
        return self._v("jam", i, "FDrhojam")

    def vf(self, i):
        return self._v("vf", i, "vf")

    def w(self, i):
        return self._v("w", i, "w")

    def recorded_density(self, k=-1):
        """k-th recorded density vector (like g_ctmGUI.densityData(:, end+1+k))."""
        if self.sim is None:
            return None
        hist = self.sim.history.density
        if len(hist) >= -k:
            return hist[k]
        return None


def _clamp(f, p):
    f = min(f, p.get("Cmax", np.inf))
    return max(f, p.get("Cmin", 0.0), 0.0)


# ------------------------------------------------------------------ mainline
@mainline_controller("ALINEA", K=0.01, upstream=0)          # K assumed
def controller_alinea(densities, flows, cells, ts, idx, ctx):
    new = flows.copy()
    p = cells[idx].ORmlcontroller
    i = idx - 1 if (p.get("upstream", 0) > 0 and idx > 0) else idx
    o_d = ctx.crit(i)                 # desired occupancy (density)
    o_a = densities[i]                # actual
    f = flows[idx] + p["K"] * (o_d - o_a) / ts
    new[idx] = _clamp(f, p)
    return new


@mainline_controller("CP", upstream=0)
def controller_cp(densities, flows, cells, ts, idx, ctx):
    """'Proportional in congestion' controller."""
    new = flows.copy()
    p = cells[idx].ORmlcontroller
    i = idx - 1 if (p.get("upstream", 0) > 0 and idx > 0) else idx
    c = (ctx.jam(i) - densities[i]) / (ctx.jam(i) - ctx.crit(i))
    f = cells[idx].ORfmax * min(1.0, c)
    new[idx] = _clamp(f, p)
    return new


@mainline_controller("IRM", ratio=0.97)
def controller_irm(densities, flows, cells, ts, idx, ctx):
    """'Ideal' ramp metering, eq. (4.18)."""
    new = flows.copy()
    p = cells[idx].ORmlcontroller
    L = cells[idx].length
    nc = p["ratio"] * ctx.crit(idx) * L
    n = densities[idx] * L
    new[idx] = _clamp((nc - n) / ts, p)
    return new


@mainline_controller("MIRM", ratio=0.97)
def controller_mirm(densities, flows, cells, ts, idx, ctx):
    """Modified IRM: accounts for downstream capacity and the off-ramp."""
    new = flows.copy()
    p = cells[idx].ORmlcontroller
    c = cells[idx]
    L = c.length
    f1 = (p["ratio"] * ctx.crit(idx) * L - densities[idx] * L) / ts
    N = len(cells)
    if idx < N - 1 and ctx.crit(idx + 1) >= densities[idx + 1]:
        if c.FRbeta < 1:
            if c.FRbeta < 1e-7:
                F = ctx.cap(idx + 1)
            else:
                b = (1 - c.FRbeta) / c.FRbeta
                F = min(ctx.cap(idx + 1), b * c.FRfmax)
            f2 = F / (1 - c.FRbeta) - ctx.cap(idx)
        else:
            f2 = c.FRfmax - ctx.cap(idx)
    else:
        f2 = 0.0
    f = max(0.0, f1, f2, f1 + f2)
    f = min(f, p.get("Cmax", np.inf))
    new[idx] = max(f, p.get("Cmin", 0.0))
    return new


@mainline_controller("LQI", Q=1.0, R=[1e-4, 1e-4])            # Q, R assumed
def controller_lqi(densities, flows, cells, ts, idx, ctx):
    """LQ-integral controller (needs scipy for the Riccati equation)."""
    from scipy.linalg import solve_discrete_are
    new = flows.copy()
    p = cells[idx].ORmlcontroller
    c = cells[idx]
    per = max(1, int(round(p["TS"] / ts)))
    L = c.length
    R = np.atleast_1d(np.asarray(p["R"], dtype=float))
    if densities[idx] > ctx.crit(idx):
        a = 1 - ts * (ctx.w(idx) / L)
        r = R[1] if R.size > 1 else R[0]
    else:
        a = 1 - ts * (ctx.vf(idx) / L)
        r = R[0]
    A = np.array([[1.0, a], [0.0, a]])
    B = np.array([[ts / L], [ts / L]])
    Q = np.array([[float(p["Q"]), 0.0], [0.0, 0.0]])
    T1 = np.linalg.matrix_power(A, per - 1)
    T2 = np.zeros((2, 2))
    for k in range(per - 1):                      # polyvalm(ones(p-1,1), A)
        T2 += np.linalg.matrix_power(A, k)
    Ap, Bp = T1 @ A, T1 @ B
    Qp = (T1 + T2).T @ Q @ (T1 + T2)
    Rp = np.array([[r]]) + B.T @ T2.T @ Q @ T2 @ B
    Sp = A.T @ T2.T @ Q @ T2 @ B
    try:
        X = solve_discrete_are(Ap, Bp, Qp, Rp, s=Sp)
        G = np.linalg.solve(Bp.T @ X @ Bp + Rp, Bp.T @ X @ Ap + Sp.T)
    except Exception:
        return new                                  # keep previous flow
    prev = ctx.recorded_density(-2)
    d1 = densities[idx] if prev is None else prev[idx]
    d2, dc = densities[idx], ctx.crit(idx)
    f = flows[idx] - float((G @ np.array([d2 - dc, d2 - d1])).ravel()[0])
    new[idx] = _clamp(f, p)
    return new


@mainline_controller("SWARM2B")
def controller_swarm2b(densities, flows, cells, ts, idx, ctx):
    new = flows.copy()
    p = cells[idx].ORmlcontroller
    L = cells[idx].length
    f1 = (ctx.crit(idx) * L - densities[idx] * L) / ts
    f = max(0.0, f1)
    f = max(f, p.get("Cmin", 0.0))
    new[idx] = min(f, p.get("Cmax", np.inf))
    return new


@mainline_controller("SWARM1", Tp=10, zone=1, phi=1.0, psy=0.5)  # assumed
def controller_swarm1(densities, flows, cells, ts, idx, ctx):
    """SWARM 1 with a linear-regression density forecast (1 step ahead)."""
    S = ctx.state
    new = flows.copy()
    p = cells[idx].ORmlcontroller
    if "swarm1_denhistory" not in S:                 # first invocation
        S["nodelete"] = True
        S["swarm1_denhistory"] = [np.array(densities, float)]
        S["swarm1_currcell"] = idx
        S["swarm1_Tp"] = max(2, int(round(p["Tp"])))
        return new
    if idx >= S["swarm1_currcell"]:                  # most downstream on-ramp
        S["swarm1_denhistory"].append(np.array(densities, float))
        S["swarm1_Tp"] = max(2, int(round(p["Tp"])))
    K, Tp = len(S["swarm1_denhistory"]), S["swarm1_Tp"]
    if K < Tp:
        S["swarm1_currcell"] = idx
        return new
    if idx >= S["swarm1_currcell"]:
        S["swarm1_denhistory"] = S["swarm1_denhistory"][-Tp:]
        rho = np.column_stack(S["swarm1_denhistory"])          # N x Tp
        tt = np.arange(1, Tp + 1)
        nom = Tp * (rho @ tt) - rho.sum(axis=1) * tt.sum()
        dnom = Tp * np.sum(tt ** 2) - tt.sum() ** 2
        S["swarm1_fdensities"] = np.asarray(densities) + nom / dnom
        S["swarm1_zone"] = p["zone"]
        S["swarm1_zonelen"] = 0.0
        Rex = 0.0
    else:
        Rex = S.get("swarm1_Rex", 0.0)
        if S["swarm1_zone"] != p["zone"]:            # entering a new zone
            Rex = max(S.get("swarm1_psy", p["psy"]), 0.0) * Rex
            S["swarm1_zonelen"] = 0.0
            S["swarm1_zone"] = p["zone"]
    i, nv, Ltot = idx, 0.0, 0.0
    while i >= 0 and (i == idx or not cells[i].has_onramp):
        L = cells[i].length
        nv += S["swarm1_fdensities"][i] * L - ctx.crit(i) * L
        Ltot += L
        i -= 1
    fdes = flows[idx] - nv / ts - Rex / ts
    f = max(0.0, fdes, p.get("Cmin", 0.0))
    f = min(f, p.get("Cmax", np.inf))
    new[idx] = f
    S["swarm1_Rex"] = p["phi"] * f - fdes
    S["swarm1_psy"] = p["psy"]
    S["swarm1_zonelen"] += Ltot
    S["swarm1_currcell"] = idx
    return new


@mainline_controller("SWARM", Tp=10, zone=1, phi=1.0, psy=0.5)   # assumed
def controller_swarm(densities, flows, cells, ts, idx, ctx):
    """SWARM1 + SWARM2B, most restrictive wins."""
    f1 = controller_swarm1(densities, flows, cells, ts, idx, ctx)
    f2 = controller_swarm2b(densities, flows, cells, ts, idx, ctx)
    new = flows.copy()
    new[idx] = min(f1[idx], f2[idx])
    return new


# --------------------------------------------------------------------- queue
@queue_controller("Q_OVERRIDE", delta=200.0)                 # delta assumed
def controller_q_override(demands, orflows, orqueues, cells, ts, idx, ctx):
    new = orflows.copy()
    c = cells[idx]
    if orqueues[idx] > c.ORqsize:
        new[idx] = c.ORflow + c.ORqcontroller["delta"] * c.ORlanes
    return new


@queue_controller("Q_PROPORTIONAL", Kp=0.1)                   # Kp assumed
def controller_q_proportional(demands, orflows, orqueues, cells, ts, idx, ctx):
    new = orflows.copy()
    c = cells[idx]
    overflow = orqueues[idx] - c.ORqsize
    new[idx] = max(0.0, (c.ORqcontroller["Kp"] / ts) * overflow + demands[idx])
    return new


# user plug-ins ------------------------------------------------------------
import importlib.util as _ilu                # optional my_controllers.py on sys.path
if _ilu.find_spec("my_controllers") is not None:
    import my_controllers  # noqa: F401,E402
