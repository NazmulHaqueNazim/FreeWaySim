"""
Compare a simulation with field measurements (calibration and validation).

Two CSV layouts are accepted (a header row is required):

1. Per cell, one file per quantity (speed, flow or density) - the same layout
   as File > Export results to CSV:
       time_min, cell1, cell2, ..., cellN
   Blank cells mean "no data".  `time_h` may be used instead of `time_min`.

2. Network totals per hour (like CTMSIM's plot_compare.m with PeMS):
       hour, vht, vmt, delay, ploss          (any subset of the four)
   `hour` is the start of each hour (0-23).

Rules of thumb used for the pass marks (FHWA Traffic Analysis Toolbox Vol. III
and the UK DMRB): hourly flows with GEH < 5 at 85% or more of locations;
speeds within about 10% (RMSE well under 10 mph on freeways); congestion in the
right place at the right time.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field

import numpy as np

AGG_COLS = {"vht": "tvh", "vmt": "tvm", "delay": "cdelay", "ploss": "cploss"}


@dataclass
class Observed:
    kind: str                      # "cells" or "hourly"
    time_h: np.ndarray             # observation times (hours)
    values: np.ndarray = None      # T x N for "cells"
    columns: dict = field(default_factory=dict)   # hourly: name -> array
    path: str = ""


def load_observed(path) -> Observed:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        raise ValueError("The file needs a header row and at least one data row.")
    head = [h.strip().lower() for h in rows[0]]
    data = rows[1:]

    def col(j):
        out = []
        for r in data:
            v = r[j].strip() if j < len(r) else ""
            out.append(float(v) if v not in ("", "nan", "NaN", "NA") else np.nan)
        return np.array(out)

    cell_cols = [j for j, h in enumerate(head) if h.startswith("cell")]
    if cell_cols:
        if "time_min" in head:
            t = col(head.index("time_min")) / 60.0
        elif "time_h" in head:
            t = col(head.index("time_h"))
        else:
            raise ValueError("Per-cell files need a 'time_min' or 'time_h' first column.")
        order = sorted(cell_cols, key=lambda j: int("".join(ch for ch in head[j] if ch.isdigit())))
        return Observed("cells", t, np.column_stack([col(j) for j in order]), path=path)
    if "hour" in head:
        t = col(head.index("hour"))
        cols = {k: col(head.index(k)) for k in AGG_COLS if k in head}
        if not cols:
            raise ValueError("Hourly files need at least one of: vht, vmt, delay, ploss.")
        return Observed("hourly", t, columns=cols, path=path)
    raise ValueError("Unrecognised layout. Use 'time_min, cell1..cellN' or "
                     "'hour, vht, vmt, delay, ploss'.")


def _r2(obs, sim):
    ss = np.sum((obs - obs.mean()) ** 2)
    return float(1 - np.sum((sim - obs) ** 2) / ss) if ss > 0 else np.nan


def sim_at(sim, quantity, times_h):
    """Simulated per-cell quantity interpolated to the observation times."""
    h = sim.history
    t = np.asarray(h.time_min) / 60.0
    A = h.array(quantity)
    return np.column_stack([np.interp(times_h, t, A[:, i], left=np.nan, right=np.nan)
                            for i in range(A.shape[1])])


def compare_cells(sim, obs: Observed, quantity):
    """Metrics for a per-cell quantity: 'speed', 'flow' or 'density'."""
    n = min(obs.values.shape[1], len(sim.cells))
    S = sim_at(sim, quantity, obs.time_h)[:, :n]
    O = obs.values[:, :n]
    ok = np.isfinite(S) & np.isfinite(O)
    if ok.sum() < 3:
        raise ValueError("Too few overlapping data points; check the time column and cell count.")
    o, s = O[ok], S[ok]
    unit = {"speed": "mph", "flow": "vph", "density": "vpm"}[quantity]
    m = {"quantity": quantity, "unit": unit, "points": int(ok.sum()),
         "rmse": float(np.sqrt(np.mean((s - o) ** 2))), "mae": float(np.mean(np.abs(s - o))),
         "bias": float(np.mean(s - o)), "r2": _r2(o, s),
         "mape": float(np.mean(np.abs(s - o)[o > 1] / o[o > 1]) * 100) if (o > 1).any() else np.nan,
         "obs_mean": float(o.mean()), "sim_mean": float(s.mean())}
    if quantity == "flow":                       # GEH on hourly averages per cell
        hrs = np.floor(obs.time_h).astype(int)
        geh = []
        for hr in np.unique(hrs):
            sel = hrs == hr
            for i in range(n):
                oo, ss = O[sel, i], S[sel, i]
                g = np.isfinite(oo) & np.isfinite(ss)
                if g.any():
                    M, C = ss[g].mean(), oo[g].mean()
                    if M + C > 0:
                        geh.append(np.sqrt(2 * (M - C) ** 2 / (M + C)))
        geh = np.array(geh)
        m["geh_below_5_pct"] = float(100 * np.mean(geh < 5)) if geh.size else np.nan
    if quantity == "speed":                      # congestion where and when?
        vf = sim.free_speeds()[:n]
        oc, sc = O < 0.75 * vf, S < 0.75 * vf
        m["congestion_match_pct"] = float(100 * np.mean((oc == sc)[ok]))
        m["congested_obs_pct"] = float(100 * np.mean(oc[ok]))
        m["congested_sim_pct"] = float(100 * np.mean(sc[ok]))
    return m, O, S


def verdict(m):
    """Plain-language reading of the metrics against common targets."""
    out = []
    if m["quantity"] == "speed":
        good = m["rmse"] <= 7
        out.append(("ok" if good else "warn",
                    f"Speed RMSE {m['rmse']:.1f} mph (target: below about 7 mph)."))
        if abs(m["bias"]) < 0.05:
            m["bias"] = 0.0
        side = ("no systematic difference from the field" if abs(m["bias"]) < 0.5 else
                f"the model is {'faster' if m['bias'] > 0 else 'slower'} than the field on average")
        out.append(("ok" if abs(m["bias"]) <= 3 else "warn",
                    f"Bias {m['bias']:+.1f} mph: {side}."))
        out.append(("ok" if m["congestion_match_pct"] >= 85 else "warn",
                    f"Congested or not, the model agrees with the field at "
                    f"{m['congestion_match_pct']:.0f}% of cell-times (target 85%+). Field "
                    f"congested {m['congested_obs_pct']:.0f}%, model {m['congested_sim_pct']:.0f}%."))
    elif m["quantity"] == "flow":
        out.append(("ok" if m.get("geh_below_5_pct", 0) >= 85 else "warn",
                    f"GEH below 5 for {m.get('geh_below_5_pct', np.nan):.0f}% of hourly "
                    f"cell flows (target 85%+)."))
        out.append(("ok" if abs(m["bias"]) <= 0.05 * m["obs_mean"] else "warn",
                    f"Bias {m['bias']:+,.0f} vph ({100 * m['bias'] / max(m['obs_mean'], 1):+.1f}% "
                    f"of the mean)."))
    else:
        out.append(("ok" if abs(m["bias"]) <= 0.1 * m["obs_mean"] else "warn",
                    f"Density RMSE {m['rmse']:.1f} vpm, bias {m['bias']:+.1f} vpm."))
    out.append(("info", f"R² = {m['r2']:.2f} over {m['points']:,} points."))
    return out


def sim_hourly(sim):
    """Simulated network totals per hour (records assigned by their midpoint)."""
    h = sim.history
    t = np.asarray(h.time_min) / 60.0
    per = sim.plot_period * sim.TS
    hrs = np.floor(np.maximum(t - per / 2, 0) + 1e-9).astype(int)
    out = {}
    for k, attr in AGG_COLS.items():
        a = h.array(attr)
        out[k] = np.bincount(hrs, weights=a, minlength=hrs.max() + 1)
    return np.arange(hrs.max() + 1), out


def compare_hourly(sim, obs: Observed):
    hours, simv = sim_hourly(sim)
    res = {}
    for k, o in obs.columns.items():
        idx = obs.time_h.astype(int)
        sel = (idx >= 0) & (idx < len(hours)) & np.isfinite(o)
        s = simv[k][idx[sel]]
        oo = o[sel]
        res[k] = {"hours": idx[sel], "obs": oo, "sim": s,
                  "total_obs": float(oo.sum()), "total_sim": float(s.sum()),
                  "diff_pct": float(100 * (s.sum() - oo.sum()) / max(oo.sum(), 1e-9)),
                  "r2": _r2(oo, s)}
    return res


def write_template(sim_or_cfg, path, interval_min=5, hours=24):
    """Empty per-cell CSV (time_min + one column per cell) to fill with field data."""
    cells = getattr(sim_or_cfg, "cells")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time_min"] + [f"cell{i + 1}" for i in range(len(cells))])
        for t in range(0, hours * 60 + 1, interval_min):
            w.writerow([t] + [""] * len(cells))


def write_cells_csv(path, time_h, values):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time_min"] + [f"cell{i + 1}" for i in range(values.shape[1])])
        for t, row in zip(time_h, values):
            w.writerow([f"{60 * t:g}"] + ["" if not np.isfinite(v) else f"{v:.2f}" for v in row])
