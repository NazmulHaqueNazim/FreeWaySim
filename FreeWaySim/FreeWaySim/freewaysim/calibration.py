"""
Automatic calibration of METANET parameters against field measurements.

This is the output-error method of Papageorgiou et al. (2010, section 11.5):
choose parameters p within physically sensible bounds to minimise

    J(p) = sum_k || y(k) - y_m(k) ||^2_Q                              (11.25)

where y are simulated speeds and/or flows and y_m the measurements.  Each
evaluation runs the full simulation, and scipy's bounded least-squares solver
(trust-region reflective, finite-difference Jacobian) updates p.  It needs no
Pyomo or IPOPT, so it runs from IDLE.

The fundamental diagram is switched to "explicit" mode during calibration
(one free-flow speed and one critical density for the whole freeway); the
demand, ramp data and control settings of the configuration are kept.
"""
from __future__ import annotations

import time

import numpy as np

from .engine import Simulator
from .metanet import KM, MNParams, normalize
from .observed import sim_at

PARAMS = {   # key: (label, unit, lower, upper)
    "vfree": ("Free-flow speed v_f", "km/h", 60.0, 140.0),
    "rhocrit": ("Critical density ρcr", "veh/km/lane", 15.0, 80.0),
    "a": ("Speed–density exponent a", "", 0.6, 4.0),
    "tau_s": ("Relaxation time τ", "s", 10.0, 60.0),
    "nu": ("Anticipation ν", "km²/h", 10.0, 90.0),
    "kappa": ("Anticipation constant κ", "veh/km/lane", 5.0, 80.0),
    "delta": ("Merging term δ", "", 0.0, 0.1),
}
DEFAULT_KEYS = ("vfree", "rhocrit", "a", "nu", "kappa")


def _explicit_start(cfg):
    m = normalize(cfg.metanet)
    if m["fd"] != "explicit":
        mn = MNParams(m, cfg.cells)
        m["vfree"] = float(np.mean(mn.vf * KM))
        m["rhocrit"] = float(np.mean(mn.rc / KM))
        m["fd"] = "explicit"
    return m


def _run(cfg, m, flags, until_h):
    c = cfg.copy()
    c.model = "metanet"
    c.metanet = m
    sim = Simulator(c)
    sim.flags.update(flags or {})
    sim.run(max_time_h=until_h)
    return sim


def _residuals(sim, observations, until_h):
    res = []
    for obs, quantity, weight in observations:
        n = min(obs.values.shape[1], len(sim.cells))
        S = sim_at(sim, quantity, obs.time_h)[:, :n]
        O = obs.values[:, :n]
        ok = np.isfinite(O) & np.isfinite(S) & (obs.time_h[:, None] <= until_h)
        scale = float(np.nanstd(O[ok])) if ok.any() else 1.0
        res.append(weight * (S - O)[ok] / max(scale, 1e-9))
    return np.concatenate(res) if res else np.zeros(1)


def _rmse(sim, observations, until_h):
    out = {}
    for obs, quantity, _ in observations:
        n = min(obs.values.shape[1], len(sim.cells))
        S = sim_at(sim, quantity, obs.time_h)[:, :n]
        O = obs.values[:, :n]
        ok = np.isfinite(O) & np.isfinite(S) & (obs.time_h[:, None] <= until_h)
        out[quantity] = float(np.sqrt(np.mean((S - O)[ok] ** 2))) if ok.any() else np.nan
    return out


def calibrate_metanet(cfg, observations, keys=DEFAULT_KEYS, flags=None, until_h=None,
                      max_evals=120, progress=None):
    """
    cfg           Config to calibrate (not modified)
    observations  list of (Observed, quantity, weight); quantity "speed", "flow" or "density"
    keys          parameters to calibrate (see PARAMS)
    flags         simulator Auto flags to use (e.g. the GUI's), default: demand profile on
    until_h       simulate and compare up to this time (default: last measurement)
    progress      optional callback(n_evaluations, cost)
    Returns a dict with the calibrated metanet settings and before/after statistics.
    """
    from scipy.optimize import least_squares
    t0 = time.time()
    keys = list(keys)
    m0 = _explicit_start(cfg)
    if until_h is None:
        until_h = float(max(np.nanmax(o.time_h) for o, _, _ in observations))
    if flags is None:
        flags = {"auto_demand": cfg.demandProfile is not None}
    lo = np.array([PARAMS[k][2] for k in keys])
    hi = np.array([PARAMS[k][3] for k in keys])
    x0 = np.clip([float(np.mean(m0[k])) for k in keys], lo, hi)
    count = {"n": 0}

    def to_m(x):
        m = dict(m0)
        m.update({k: float(v) for k, v in zip(keys, x)})
        return m

    def fun(x):
        sim = _run(cfg, to_m(x), flags, until_h)
        r = _residuals(sim, observations, until_h)
        count["n"] += 1
        if progress:
            progress(count["n"], float(0.5 * np.sum(r ** 2)))
        return r

    sim0 = _run(cfg, to_m(x0), flags, until_h)
    before = _rmse(sim0, observations, until_h)
    cost0 = float(0.5 * np.sum(_residuals(sim0, observations, until_h) ** 2))
    sol = least_squares(fun, x0, bounds=(lo, hi), x_scale=hi - lo, diff_step=0.01,
                        max_nfev=max_evals, method="trf")
    m_best = to_m(sol.x)
    sim1 = _run(cfg, m_best, flags, until_h)
    after = _rmse(sim1, observations, until_h)
    return {"keys": keys, "start": dict(zip(keys, x0.tolist())),
            "result": dict(zip(keys, sol.x.tolist())), "metanet": m_best,
            "rmse_before": before, "rmse_after": after, "cost_before": cost0,
            "cost_after": float(sol.cost), "evaluations": count["n"] + 2,
            "message": sol.message, "seconds": time.time() - t0, "until_h": until_h,
            "at_bound": [k for k, v, a, b in zip(keys, sol.x, lo, hi)
                         if abs(v - a) < 1e-6 * (b - a) or abs(v - b) < 1e-6 * (b - a)]}
