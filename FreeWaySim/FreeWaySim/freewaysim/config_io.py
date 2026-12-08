"""
Reading and writing configurations and simulation results.

* .json  native FreeWaySim configuration (same variable names as Appendix A)
* .mat   MATLAB CTMSIM configuration files (import and export; needs scipy)
* .npz   saved simulation (state + history), can be resumed
* results can be exported to a MATLAB .mat laid out like `ctmGUI_data`
  (so the original plotsim.m / plotsim3.m / plot_compare.m work on it) or to CSV
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import fields

import numpy as np

from . import controllers as ctl
from .model import Cell, Config

_SCALARS = ("freeway", "TS", "plotTS", "timeout", "taxislim", "inflow", "outflow",
            "ifKnob", "ofKnob", "demandTS", "betaTS", "frflowTS", "maxSimStep",
            "maxSimTime", "dataFile", "speedModel", "legacyControllerTiming", "model")
_ARRAYS = ("demandProfile", "betaProfile", "frflowProfile")


# =================================================================== JSON
def _num(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isinf(v):
        return None
    return v


def config_to_dict(cfg: Config) -> dict:
    d = {k: _num(getattr(cfg, k)) for k in _SCALARS}
    d["yoColorRatio"] = list(cfg.yoColorRatio)
    d["initialDensities"] = (None if cfg.initialDensities is None
                             else [float(x) for x in cfg.initialDensities])
    for k in _ARRAYS:
        v = getattr(cfg, k)
        d[k] = None if v is None else np.asarray(v).tolist()
    d["celldata"] = [c.to_dict() for c in cfg.cells]
    d["events"] = [dict(e) for e in (cfg.events or [])]
    d["metanet"] = {k: (list(map(float, v)) if isinstance(v, (list, tuple, np.ndarray)) else v)
                    for k, v in cfg.metanet.items()}
    d["vsl"] = [dict(e) for e in (cfg.vsl or [])]
    return d


def config_from_dict(d: dict) -> Config:
    cells = [Cell.from_dict(c) for c in d["celldata"]]
    kw = {}
    for k in _SCALARS:
        if k in d and d[k] is not None:
            kw[k] = d[k]
    if d.get("maxSimStep") is None:
        kw["maxSimStep"] = math.inf
    if d.get("yoColorRatio") is not None:
        kw["yoColorRatio"] = tuple(np.atleast_1d(d["yoColorRatio"]).tolist() * 2)[:2]
    if d.get("initialDensities") is not None:
        kw["initialDensities"] = list(np.atleast_1d(d["initialDensities"]).astype(float))
    for k in _ARRAYS:
        if d.get(k) is not None:
            kw[k] = np.atleast_2d(np.asarray(d[k], dtype=float))
    kw["events"] = [{"cell": int(e["cell"]), "start": float(e["start"]), "end": float(e["end"]),
                     "capacityFactor": float(e.get("capacityFactor", 0.5)),
                     "label": str(e.get("label", ""))} for e in (d.get("events") or [])]
    from .metanet import normalize as _mn_norm
    kw["metanet"] = _mn_norm(d.get("metanet"))
    kw["vsl"] = [{"first": int(e["first"]), "last": int(e["last"]), "start": float(e["start"]),
                  "end": float(e["end"]), "speed": float(e["speed"])} for e in (d.get("vsl") or [])]
    cfg = Config(cells=cells, **kw)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config):
    N = cfg.N
    if N == 0:
        raise ValueError("Configuration has no cells.")
    for i, c in enumerate(cfg.cells):
        if c.length <= 0:
            raise ValueError(f"Cell {i + 1} has zero length.")
        if not (0 < c.FDrhocrit < c.FDrhojam):
            raise ValueError(f"Cell {i + 1}: need 0 < critical density < jam density.")
    if cfg.initialDensities is not None and len(cfg.initialDensities) != N:
        raise ValueError(f"initialDensities has {len(cfg.initialDensities)} values, "
                         f"expected {N}.")
    p = cfg.demandProfile
    if p is not None and p.shape[1] != N + 2:
        if p.shape[0] == N + 2:                       # stored transposed
            cfg.demandProfile = p.T.copy()
        else:
            raise ValueError(f"demandProfile must be K x {N + 2} "
                             f"([inflow, {N} on-ramps, outflow]); got {p.shape}.")
    for k in ("betaProfile", "frflowProfile"):
        p = getattr(cfg, k)
        if p is not None and p.shape[1] not in (N, N + 2):
            if p.shape[0] in (N, N + 2):
                setattr(cfg, k, p.T.copy())
            else:
                raise ValueError(f"{k} must be K x {N}; got {p.shape}.")


def save_config_json(cfg: Config, path: str):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(config_to_dict(cfg), fh, indent=1)


def load_config_json(path: str) -> Config:
    with open(path, encoding="utf-8") as fh:
        return config_from_dict(json.load(fh))


# ==================================================================== .mat
def _from_mat(v):
    """Convert scipy.io.loadmat objects into plain Python values."""
    from scipy.io.matlab import mat_struct
    if isinstance(v, mat_struct):
        return {k: _from_mat(getattr(v, k)) for k in v._fieldnames}
    if isinstance(v, np.ndarray):
        if v.size == 0:
            return None
        if v.dtype.kind in "US":
            return str(v.squeeze())
        if v.dtype == object:
            return [_from_mat(x) for x in v.ravel()]
        return v.astype(float).tolist() if v.size > 1 else float(v.ravel()[0])
    if isinstance(v, (np.floating, np.integer)):
        return float(v)
    if isinstance(v, bytes):
        return v.decode()
    return v


def _controller_from_mat(v):
    d = _from_mat(v)
    if not isinstance(d, dict) or not d.get("name"):
        return None
    d.pop("id", None)
    return d


def load_mat_config(path: str) -> Config:
    from scipy.io import loadmat
    m = loadmat(path, squeeze_me=True, struct_as_record=False, chars_as_strings=True)
    if "celldata" not in m:
        raise ValueError(f"{os.path.basename(path)} has no 'celldata' variable.")
    raw = np.atleast_1d(m["celldata"])
    cells = []
    for s in raw:
        d = {}
        for f in fields(Cell):
            if not hasattr(s, f.name):
                continue
            v = getattr(s, f.name)
            if f.name in ("ORmlcontroller", "ORqcontroller"):
                d[f.name] = _controller_from_mat(v)
            elif f.name in ("ORname", "FRname"):
                val = _from_mat(v)
                d[f.name] = val if isinstance(val, str) else ""
            else:
                val = _from_mat(v)
                d[f.name] = 0.0 if val is None else float(np.atleast_1d(val)[0])
        cells.append(Cell.from_dict(d))
    d = {"celldata": [c.to_dict() for c in cells]}
    for k in _SCALARS + _ARRAYS + ("initialDensities", "yoColorRatio"):
        if k in m:
            val = m[k]
            if k in _ARRAYS:
                d[k] = None if np.size(val) == 0 else np.atleast_2d(np.asarray(val, float))
            elif k in ("initialDensities", "yoColorRatio"):
                d[k] = np.atleast_1d(np.asarray(val, float)).tolist()
            else:
                d[k] = _from_mat(val)
    if isinstance(d.get("maxSimStep"), float) and math.isinf(d["maxSimStep"]):
        d["maxSimStep"] = None
    return config_from_dict(d)


def _controller_to_mat(c, kind):
    if not c:
        return np.zeros((0, 0))
    names = ctl.mainline_names() if kind == "mainline" else ctl.queue_names()
    lower = [n.lower() for n in names]
    out = {"id": float(lower.index(c["name"].lower()) + 2) if c["name"].lower() in lower else 0.0,
           "name": c["name"]}
    for k, v in c.items():
        if k not in ("id", "name"):
            out[k] = np.asarray(v, dtype=float) if isinstance(v, (list, tuple)) else v
    return out


def cells_to_mat_struct(cells):
    names = [f.name for f in fields(Cell)]
    arr = np.zeros((1, len(cells)), dtype=[(n, object) for n in names])
    for j, c in enumerate(cells):
        for n in names:
            v = getattr(c, n)
            if n == "ORmlcontroller":
                v = _controller_to_mat(v, "mainline")
            elif n == "ORqcontroller":
                v = _controller_to_mat(v, "queue")
            elif n in ("ORname", "FRname"):
                v = v or ""
            else:
                v = float(v)          # MATLAB must see doubles, never int64
            arr[0, j][n] = v
    return arr


def save_mat_config(cfg: Config, path: str):
    """Write a MATLAB CTMSIM configuration file (controller ids are best effort)."""
    from scipy.io import savemat
    out = {"celldata": cells_to_mat_struct(cfg.cells)}
    for k in _SCALARS:
        v = getattr(cfg, k)
        if v is not None and k not in ("speedModel", "legacyControllerTiming", "model"):
            out[k] = v if isinstance(v, str) else float(v)
    out["taxislim"] = float(cfg.taxislim)
    out["yoColorRatio"] = np.asarray(cfg.yoColorRatio, float)
    if cfg.initialDensities is not None:
        out["initialDensities"] = np.asarray(cfg.initialDensities, float).reshape(-1, 1)
    for k in _ARRAYS:
        v = getattr(cfg, k)
        if v is not None:
            out[k] = np.asarray(v, float)
    savemat(path, out, format="5")


# ============================================================ dispatching
def load_config(path: str) -> Config:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mat":
        return load_mat_config(path)
    if ext == ".npz":
        return load_simulation_config(path)
    return load_config_json(path)


def save_config(cfg: Config, path: str):
    if os.path.splitext(path)[1].lower() == ".mat":
        save_mat_config(cfg, path)
    else:
        save_config_json(cfg, path)


# ============================================================ simulations
_STATE_ARRAYS = ("densities", "orflows", "orflows_prev", "orqueues", "flows",
                 "frflows", "frbetas", "speeds", "demands", "ctrl_counts")
_STATE_SCALARS = ("time_step", "time_h", "count", "demand_index", "demand_count",
                  "beta_index", "beta_count", "frflow_index", "frflow_count",
                  "inflow", "outflow", "last_tt", "profile_finished", "mlqueue")


def save_simulation(sim, path: str):
    """Save configuration, full state and history so the run can be resumed."""
    from .engine import AGGREGATES, QUANTITIES
    arrays = {f"hist_{q}": sim.history.array(q) for q in QUANTITIES + AGGREGATES}
    arrays["hist_time_min"] = np.asarray(sim.history.time_min, float)
    for k in _STATE_ARRAYS:
        arrays[f"state_{k}"] = np.asarray(getattr(sim, k))
    for k, v in sim.acc.items():
        arrays[f"acc_{k}"] = v
    state = {k: (bool(getattr(sim, k)) if k == "profile_finished" else float(getattr(sim, k)))
             for k in _STATE_SCALARS}
    state["flags"] = sim.flags
    state["cum"] = sim.cum
    state["acc_unserved"] = sim.acc_unserved
    state["initial_orflows"] = list(map(float, sim.initial_orflows))
    state["initial_betas"] = list(map(float, sim.initial_betas))
    np.savez_compressed(path, config_json=json.dumps(config_to_dict(sim.cfg)),
                        state_json=json.dumps(state), **arrays)


def load_simulation_config(path: str) -> Config:
    with np.load(path, allow_pickle=False) as z:
        return config_from_dict(json.loads(str(z["config_json"])))


def load_simulation(path: str):
    """Recreate a Simulator (with history) from a .npz saved by save_simulation."""
    from .engine import AGGREGATES, QUANTITIES, Simulator
    with np.load(path, allow_pickle=False) as z:
        cfg = config_from_dict(json.loads(str(z["config_json"])))
        state = json.loads(str(z["state_json"]))
        sim = Simulator(cfg)
        sim.initial_orflows = state.pop("initial_orflows")
        sim.initial_betas = state.pop("initial_betas")
        sim.flags.update(state.pop("flags"))
        sim.cum.update(state.pop("cum", {}))
        sim.acc_unserved = float(state.pop("acc_unserved", 0.0))
        for k, v in state.items():
            if k in ("time_step", "count", "demand_index", "demand_count", "beta_index",
                     "beta_count", "frflow_index", "frflow_count"):
                v = int(v)
            setattr(sim, k, v)
        for k in _STATE_ARRAYS:
            setattr(sim, k, np.array(z[f"state_{k}"]))
        for k in sim.acc:
            sim.acc[k] = np.array(z[f"acc_{k}"])
        h = sim.history
        h.time_min = list(z["hist_time_min"])
        for q in QUANTITIES:
            a = z[f"hist_{q}"]
            setattr(h, q, [row.copy() for row in a] if a.size else [])
        for q in AGGREGATES:
            if f"hist_{q}" in z:
                setattr(h, q, list(z[f"hist_{q}"]))
    sim.update_timing()
    return sim


# =============================================================== exports
_MAT_NAMES = {"density": "densityData", "flow": "flowData", "speed": "speedData",
              "demand": "demandData", "orflow": "orflowData", "orqueue": "orqueueData",
              "frflow": "frflowData", "frbeta": "frbetaData", "vht": "vhtData",
              "vmt": "vmtData", "delay": "delayData", "ploss": "plossData"}
_MAT_AGG = {"traveltime": "traveltimeData", "tvh": "tvhData", "tvm": "tvmData",
            "cdelay": "cdelayData", "cploss": "cplossData"}


def export_results_mat(sim, path: str):
    """Write a MATLAB file with a `ctmGUI_data` struct like CTMSIM saves.

    Per-cell arrays are (N+1) x T with the last row duplicated, exactly as
    ctmGUI.m stores them for pcolor, so plotsim.m / plotsim3.m work unchanged.
    """
    from scipy.io import savemat
    h = sim.history
    s = {"freeway": sim.cfg.freeway, "TS": sim.TS, "plotPeriod": float(sim.plot_period),
         "timeMinutes": np.asarray(h.time_min, float).reshape(1, -1),
         "pmData": sim.cfg.pm_data().reshape(1, -1), "numColors": 1024.0,
         "cellData": cells_to_mat_struct(sim.cells)}
    for q, name in _MAT_NAMES.items():
        a = h.array(q)
        if a.size:
            a = a.T
            a = np.vstack([a, a[-1:]])
        s[name] = a
    for q, name in _MAT_AGG.items():
        s[name] = h.array(q).reshape(1, -1)
    import matplotlib
    jet = matplotlib.colormaps["jet"](np.linspace(0, 1, 1024))[:, :3]
    for k in ("densityCMF", "flowCMF", "speedCMF", "orflowCMF", "orqueueCMF",
              "frflowCMF", "frbetaCMF"):
        s[k] = jet
    savemat(path, {"ctmGUI_data": s}, format="5")


def export_results_csv(sim, folder: str):
    """One CSV per quantity: rows = time, columns = cells."""
    from .engine import AGGREGATES, QUANTITIES
    os.makedirs(folder, exist_ok=True)
    h = sim.history
    t = np.asarray(h.time_min, float)
    header = "time_min," + ",".join(f"cell{i + 1}" for i in range(len(sim.cells)))
    for q in QUANTITIES:
        a = h.array(q)
        if a.size:
            np.savetxt(os.path.join(folder, f"{q}.csv"), np.column_stack([t, a]),
                       delimiter=",", header=header, comments="", fmt="%.6g")
    agg = np.column_stack([t] + [h.array(q) for q in AGGREGATES])
    np.savetxt(os.path.join(folder, "aggregates.csv"), agg, delimiter=",",
               header="time_min," + ",".join(AGGREGATES), comments="", fmt="%.6g")
    return folder


# ============================================================ profiles CSV
PROFILE_KINDS = {"demand": ("demandProfile", "demandTS"),
                 "beta": ("betaProfile", "betaTS"),
                 "frflow": ("frflowProfile", "frflowTS")}


def profile_header(kind, N):
    cells = [f"cell{i + 1}" for i in range(N)]
    return ["time_min"] + (["inflow"] + cells + ["outflow"] if kind == "demand" else cells)


def save_profile_csv(path, kind, arr, interval_h, N, hours=24.0, outflow=8000.0):
    """Write a profile as CSV (a zero template when arr is None) for editing in Excel.
    A demand template's outflow column is pre-filled with `outflow` (vph)."""
    import csv
    width = N + 2 if kind == "demand" else N
    if arr is None:
        K = int(round(hours / interval_h))
        arr = np.zeros((K, width))
        if kind == "demand":
            arr[:, -1] = outflow
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(profile_header(kind, N))
        for k, row in enumerate(np.atleast_2d(arr)):
            vals = ["" if not np.isfinite(v) else f"{v:.6g}" for v in row[:width]]
            w.writerow([f"{k * interval_h * 60:g}"] + vals)


def load_profile_csv(path, kind, N):
    """Read a profile CSV.  Returns (array, interval_h or None)."""
    import csv
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
    if not rows:
        raise ValueError("The file is empty.")
    head = [h.strip().lower() for h in rows[0]]
    has_header = any(h and not h.replace(".", "", 1).replace("-", "", 1).isdigit() for h in head)
    data = rows[1:] if has_header else rows
    t = None
    if has_header and head[0] in ("time_min", "time", "minute", "minutes", "time_h", "hour"):
        t = np.array([float(r[0]) for r in data])
        if head[0] in ("time_h", "hour"):
            t = t * 60
        data = [r[1:] for r in data]
    try:
        arr = np.array([[float(c) if c.strip() else 0.0 for c in r] for r in data])
    except ValueError as exc:
        raise ValueError(f"Non-numeric value in the profile: {exc}")
    width = N + 2 if kind == "demand" else N
    if arr.ndim != 2 or arr.shape[1] != width:
        what = ("inflow, one column per cell, outflow" if kind == "demand"
                else "one column per cell")
        raise ValueError(f"Expected {width} value columns ({what}) for {N} cells; "
                         f"found {arr.shape[1] if arr.ndim == 2 else 0}.")
    if (arr < 0).any():
        raise ValueError("Profiles cannot contain negative values.")
    if kind == "demand" and not (arr[:, -1] > 0).any():
        raise ValueError("The outflow column (last) is empty or zero, which would stop all "
                         "traffic leaving the freeway. Enter the downstream capacity in vph.")
    if kind == "beta" and (arr > 1).any():
        raise ValueError("Split ratios must be between 0 and 1.")
    interval = None
    if t is not None and len(t) > 1:
        d = np.diff(t)
        if np.allclose(d, d[0]) and d[0] > 0:
            interval = d[0] / 60.0
    return arr, interval
