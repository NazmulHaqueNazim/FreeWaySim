"""
METANET second-order macroscopic model for FreeWaySim.

Equations follow Papageorgiou, Papamichail, Messmer & Wang (2010), "Traffic
Simulation with METANET", ch. 11 of Fundamentals of Traffic Simulation, and
the macroscopic-simulation reader, ch. 15:

  density      rho_i(k+1) = rho_i(k) + T/L_i [q_in,i(k) + r_i(k) - q_i(k)]   (11.1)
  flow         q_i(k) = rho_i(k) v_i(k)              (total density)          (11.2)
  speed        v_i(k+1) = v_i + T/tau [V(rho_i) - v_i]                         (11.3)
                          + T/L_i v_i (v_i-1 - v_i)
                          - nu T/(tau L_i) (rho_i+1 - rho_i)/(rho_i + kappa)
                          - delta T r_i v_i / (L_i lam_i (rho_i + kappa))     (15.7, merging)
                          - phi T dlam rho_i v_i^2 / (L_i lam_i rho_cr)        (15.8, lane drop)
  speed-density V(rho) = v_f exp[-(1/a)(rho/rho_cr)^a]                         (11.4)
  origin queue  w(k+1) = w + T (d - q_o),  q_o = min(d + w/T,
                         Q_o min(1, (rho_max - rho_1)/(rho_max - rho_cr)))   (11.8-11.12)
  off-ramps     segment outflow q_i splits: beta_i q_i leaves, (1-beta_i) q_i
                continues (node equations 11.13-11.14)
  VSL           V <- min(V, (1 + alpha) v_VSL)

Densities in the speed terms are per lane; the state is total density, as in
the CTM part of FreeWaySim.  Parameters are entered in metric units as in the
literature and converted here to miles and hours.
"""
from __future__ import annotations

import math
import os

import numpy as np

KM = 1.609344          # km per mile

DEFAULTS = {
    "tau_s": 18.0,      # relaxation time (s)
    "nu": 60.0,         # anticipation (km^2/h)
    "kappa": 40.0,      # veh/km/lane
    "delta": 0.0122,    # merging term (dimensionless)
    "phi": 0.0,         # lane-drop term (dimensionless); 0 switches it off
    "a": 1.867,         # speed-density exponent
    "rhomax": 180.0,    # maximum density, veh/km/lane
    "vmin": 7.0,        # speed floor, km/h
    "alpha_vsl": 0.0,   # VSL non-compliance (0 = drivers obey exactly)
    "fd": "derive",     # "derive": v_f and capacity from each cell; "explicit": below
    "vfree": 102.0,     # km/h (explicit mode; scalar or one value per cell)
    "rhocrit": 33.5,    # veh/km/lane (explicit mode; scalar or one value per cell)
}

PRESETS = {
    "Literature values (Kotsialos et al. 2002; Hegyi et al. 2005)": dict(DEFAULTS),
    "metanet-calibration defaults (param_loader.py)": dict(
        DEFAULTS, nu=30.0, kappa=40.0, tau_s=18.0, a=1.4, vfree=120.0, rhocrit=37.45,
        delta=0.0, phi=0.0, fd="explicit"),
}

PER_CELL = ("tau_s", "nu", "kappa", "a", "vfree", "rhocrit")
LABELS = {
    "tau_s": ("Relaxation time τ", "s"), "nu": ("Anticipation ν", "km²/h"),
    "kappa": ("Anticipation constant κ", "veh/km/lane"), "delta": ("Merging term δ", ""),
    "phi": ("Lane-drop term φ", ""), "a": ("Speed–density exponent a", ""),
    "rhomax": ("Maximum density ρmax", "veh/km/lane"), "vmin": ("Minimum speed", "km/h"),
    "alpha_vsl": ("VSL non-compliance α", ""), "vfree": ("Free-flow speed v_f", "km/h"),
    "rhocrit": ("Critical density ρcr", "veh/km/lane"),
}


def normalize(m):
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (m or {}).items() if k in DEFAULTS})
    return out


def _arr(v, N):
    a = np.atleast_1d(np.asarray(v, dtype=float)).ravel()
    if a.size == N:
        return a.copy()
    return np.full(N, float(a.mean()))


class MNParams:
    """Per-cell METANET parameters in internal units (miles, hours, veh/mi)."""

    def __init__(self, metanet, cells, lane_factor=None):
        m = normalize(metanet)
        N = len(cells)
        self.N = N
        self.l = np.array([c.length for c in cells], float)
        self.lanes_nom = np.array([c.lanes for c in cells], float)
        f = np.ones(N) if lane_factor is None else np.asarray(lane_factor, float)
        self.lanes = np.maximum(self.lanes_nom * f, 1e-6)
        self.a = _arr(m["a"], N)
        self.tau = _arr(m["tau_s"], N) / 3600.0
        self.nu = _arr(m["nu"], N) / KM ** 2
        self.kappa = _arr(m["kappa"], N) * KM
        self.rhomax = _arr(m["rhomax"], N) * KM
        self.vmin = float(m["vmin"]) / KM
        self.delta = float(m["delta"])
        self.phi = float(m["phi"])
        self.alpha = float(m["alpha_vsl"])
        if m["fd"] == "explicit":
            self.vf = _arr(m["vfree"], N) / KM
            self.rc = _arr(m["rhocrit"], N) * KM
        else:                                    # match each cell's v_f and capacity
            F = np.array([c.FDfmax for c in cells], float)
            self.vf = F / np.array([c.FDrhocrit for c in cells], float)
            self.rc = (F / self.lanes_nom) * np.exp(1.0 / self.a) / self.vf
        self.cap_lane = self.vf * self.rc * np.exp(-1.0 / self.a)
        self.cap = self.cap_lane * self.lanes_nom          # nominal capacity (vph)
        self.crit = self.rc * self.lanes_nom               # total critical density
        self.jam = self.rhomax * self.lanes_nom

    def V(self, rho_lane):
        return self.vf * np.exp(-((np.maximum(rho_lane, 0.0) / self.rc) ** self.a) / self.a)

    def equilibrium_speed(self, rho_total):
        return self.V(np.asarray(rho_total, float) / self.lanes)

    def congested_density_lane(self, i, flow):
        """Per-lane density on the congested branch where lam*rho*V(rho) = flow."""
        lo, hi = self.rc[i], self.rhomax[i]
        lam = self.lanes[i]

        def q(r):
            return lam * r * self.vf[i] * math.exp(-((r / self.rc[i]) ** self.a[i]) / self.a[i])
        if flow >= q(lo):
            return lo
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if q(mid) > flow:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def free_density_lane(self, i, flow):
        """Per-lane density on the free-flow branch where lam*rho*V(rho) = flow."""
        lo, hi = 0.0, self.rc[i]
        lam = self.lanes[i]
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if lam * mid * self.vf[i] * math.exp(-((mid / self.rc[i]) ** self.a[i]) / self.a[i]) < flow:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def ramp_supply(mn, rho, ramp_capacity):
    """On-ramp maximum outflow (11.12) for the cell each ramp enters."""
    rl = rho / mn.lanes
    frac = np.clip((mn.rhomax - rl) / (mn.rhomax - mn.rc), 0.0, 1.0)
    return ramp_capacity * frac


def step(mn, rho, v, r, beta, inflow, mlqueue, down_lane, ts, vsl=None):
    """
    One METANET update from k to k+1.

    rho, v     total density (veh/mi) and mean speed (mph) per cell at k
    r          on-ramp flows entering each cell during k (vph)
    beta       off-ramp split ratios (fraction of each cell's outflow)
    inflow     mainline demand at the upstream end (vph)
    mlqueue    vehicles waiting at the upstream end (mainline origin queue)
    down_lane  per-lane density downstream of the last cell (boundary)
    vsl        speed limit per cell (mph, inf where none) or None
    Returns a dict with the new state and the flows used.
    """
    l, lam = mn.l, mn.lanes
    rl = rho / lam
    q = rho * v                                         # outflow of each cell
    frac0 = min(1.0, max(0.0, (mn.rhomax[0] - rl[0]) / (mn.rhomax[0] - mn.rc[0])))
    q0 = max(0.0, min(inflow + mlqueue / ts, mn.cap_lane[0] * lam[0] * frac0))
    qin = np.empty_like(q)
    qin[0] = q0
    qin[1:] = (1.0 - beta[:-1]) * q[:-1]
    rho_new = rho + (ts / l) * (qin + r - q)
    rho_clip = np.clip(rho_new, 0.0, mn.rhomax * lam)

    Vd = mn.V(rl)
    if vsl is not None:
        Vd = np.minimum(Vd, (1.0 + mn.alpha) * vsl)
    v_up = np.concatenate(([v[0]], v[:-1]))
    rl_next = np.concatenate((rl[1:], [down_lane]))
    v_new = (v + (ts / mn.tau) * (Vd - v)
             + (ts / l) * v * (v_up - v)
             - (mn.nu * ts) / (mn.tau * l) * (rl_next - rl) / (rl + mn.kappa))
    if mn.delta:
        v_new -= mn.delta * ts * r * v / (l * lam * (rl + mn.kappa))
    if mn.phi:
        dlam = np.zeros_like(v)
        dlam[:-1] = np.maximum(mn.lanes_nom[:-1] - mn.lanes_nom[1:], 0.0)
        v_new -= mn.phi * ts * dlam * rl * v ** 2 / (l * lam * mn.rc)
    v_new = np.maximum(v_new, mn.vmin)
    return {
        "rho": rho_clip, "v": v_new, "q": q, "q0": q0, "qin": qin,
        "mlqueue": max(0.0, mlqueue + ts * (inflow - q0)),
        "vin": float(q0 + r.sum()),
        "vout": float(np.sum(beta[:-1] * q[:-1]) + q[-1]),
        "vout_ramps": float(np.sum(beta[:-1] * q[:-1])),
    }


def import_npy_folder(folder, N):
    """
    Read a calibrated parameter set saved as .npy files, in the layout of
    metanet-calibration's param_loader.py: tau.npy (hours), K.npy (veh/km/lane),
    eta_high.npy (km^2/h), rho_crit.npy (veh/km/lane), v_free.npy (km/h), a.npy.
    Each file holds one value or one per cell.  Returns a metanet dict update.
    """
    names = {"tau": "tau_s", "K": "kappa", "eta_high": "nu", "rho_crit": "rhocrit",
             "v_free": "vfree", "a": "a"}
    out, found = {}, []
    for f, key in names.items():
        p = os.path.join(folder, f + ".npy")
        if not os.path.exists(p):
            continue
        a = np.load(p).astype(float).ravel()
        if a.size not in (1, N):
            raise ValueError(f"{f}.npy has {a.size} values; expected 1 or {N} (one per cell).")
        if f == "tau":
            a = a * 3600.0                     # hours -> seconds
        out[key] = float(a[0]) if a.size == 1 else a.tolist()
        found.append(f)
    if not found:
        raise ValueError("No METANET parameter files (tau.npy, K.npy, eta_high.npy, "
                         "rho_crit.npy, v_free.npy, a.npy) found in that folder.")
    if "vfree" in out or "rhocrit" in out:
        out["fd"] = "explicit"
    return out, found
