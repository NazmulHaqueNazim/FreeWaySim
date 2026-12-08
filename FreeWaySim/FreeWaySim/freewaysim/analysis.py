"""
Analysis of a finished (or paused) simulation.

performance_summary(sim)  network measures of effectiveness (MOEs)
per_cell_table(sim)       the same measures cell by cell
find_bottlenecks(sim)     active bottlenecks: where, how long, discharge, likely cause
diagnostics(sim)          checks that the run is physically and numerically sound,
                          with plain-language warnings about setup problems
scenario_kpis / compare_scenarios / what_if   before-and-after comparisons
"""
from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np

from . import controllers as ctl
from .engine import CellParams, Simulator


def _period_h(sim):
    return sim.plot_period * sim.TS


def _hhmm(hours):
    h, m = divmod(int(round(max(hours, 0.0) * 60)), 60)
    return f"{h:02d}:{m:02d}"


# ------------------------------------------------------------- summary
def performance_summary(sim):
    """List of (measure, value, unit, note) for the whole run."""
    h = sim.history
    if len(h) == 0:
        return []
    cells = sim.cells
    P = CellParams(cells)
    crit, vfree = sim.critical_densities(), sim.free_speeds()
    per = _period_h(sim)
    t = np.asarray(h.time_min) / 60
    vht, vmt = float(np.sum(h.tvh)), float(np.sum(h.tvm))
    qvh = sim.cum.get("queue_vh", 0.0)
    delay, ploss = float(np.sum(h.cdelay)), float(np.sum(h.cploss))
    tt = np.asarray(h.traveltime, float)
    fftt = 60.0 * float(np.sum(P.l / vfree))
    D = h.array("density")
    cong = D > crit
    Q = h.array("orqueue")
    unserved = float(np.sum(h.unserved))
    demand = sim.cum.get("mainline_demand", 0.0)
    rows = [
        ("Simulated period", f"{_hhmm(t[0])} to {_hhmm(t[-1])}", "", f"{t[-1] - t[0]:.2f} h"),
        ("Vehicle miles traveled (VMT)", vmt, "veh·mi", ""),
        ("Vehicle hours traveled (VHT)", vht, "veh·h", "includes on-ramp queues"),
        ("  of which waiting in on-ramp queues", qvh, "veh·h", ""),
        ("Total delay", delay, "veh·h", "VHT minus VMT at free-flow speed"),
        ("Average mainline speed", vmt / max(vht - qvh, 1e-9), "mph", "VMT / mainline VHT"),
        ("Productivity loss", ploss, "lane·mi·h", "capacity lost in congestion"),
        ("Free-flow travel time", fftt, "min", "end to end"),
        ("Average travel time", float(np.nanmean(np.where(np.isfinite(tt), tt, np.nan))), "min", ""),
        ("Peak travel time", float(np.nanmax(np.where(np.isfinite(tt), tt, np.nan))), "min",
         f"at {_hhmm(t[int(np.nanargmax(np.where(np.isfinite(tt), tt, np.nan)))])}"),
        ("Congested cell-hours", float(cong.sum() * per), "cell·h", "cells above critical density"),
        ("Congested lane-mile-hours", float((cong * (P.l * P.lanes)).sum() * per), "lane·mi·h", ""),
    ]
    if cong.any():
        k = np.where(cong.any(axis=1))[0]
        rows.append(("Congestion first / last seen", f"{_hhmm(t[k[0]])} / {_hhmm(t[k[-1]])}", "", ""))
    if Q.size and Q.max() > 0:
        i = int(np.unravel_index(np.argmax(Q), Q.shape)[1])
        k = int(np.unravel_index(np.argmax(Q), Q.shape)[0])
        rows.append(("Longest on-ramp queue", float(Q.max()), "veh",
                     f"{cells[i].ORname or f'cell {i + 1}'} at {_hhmm(t[k])}"))
    if sim.is_metanet:
        mq = np.asarray(h.mlqueue, float)
        rows.append(("Peak queue at the upstream end", float(mq.max()) if mq.size else 0.0,
                     "veh", "METANET stores mainline demand that cannot enter"))
    else:
        rows.append(("Mainline demand turned away", unserved, "veh",
                     f"{100 * unserved / demand:.2f}% of demand" if demand > 0 else ""))
    rows.insert(1, ("Traffic model", sim.model_label, "", ""))
    return rows


def per_cell_table(sim):
    """One dict per cell with the main measures."""
    h = sim.history
    if len(h) == 0:
        return []
    cells, P, per = sim.cells, CellParams(sim.cells), _period_h(sim)
    crit, cap = sim.critical_densities(), sim.capacities()
    D, Fl, S = h.array("density"), h.array("flow"), h.array("speed")
    VHT, VMT, DL, Q = h.array("vht"), h.array("vmt"), h.array("delay"), h.array("orqueue")
    out = []
    for i, c in enumerate(cells):
        out.append({
            "cell": i + 1, "pm_start": c.PMstart, "pm_end": c.PMend, "lanes": c.lanes,
            "capacity_vph": float(cap[i]),
            "hours_congested": float((D[:, i] > crit[i]).sum() * per),
            "max_density_over_critical": float(D[:, i].max() / crit[i]),
            "min_speed_mph": float(S[:, i].min()),
            "max_flow_over_capacity": float(Fl[:, i].max() / cap[i]),
            "vmt": float(VMT[:, i].sum()), "vht": float(VHT[:, i].sum()),
            "delay_vh": float(DL[:, i].sum()),
            "max_queue_veh": float(Q[:, i].max()) if c.has_onramp else None,
            "onramp": c.ORname, "offramp": c.FRname,
        })
    return out


# --------------------------------------------------------- bottlenecks
def find_bottlenecks(sim, min_hours=None):
    """Boundaries where congested traffic upstream meets free flow downstream."""
    h = sim.history
    if len(h) < 2:
        return []
    cells, per = sim.cells, _period_h(sim)
    min_hours = per if min_hours is None else min_hours
    t = np.asarray(h.time_min) / 60
    D, Fl = h.array("density"), h.array("flow")
    rc, capv = sim.critical_densities(), sim.capacities()
    cong = D > rc
    found = []
    for i in range(1, len(cells)):
        active = cong[:, i - 1] & ~cong[:, i]
        hours = active.sum() * per
        if hours < min_hours:
            continue
        up, dn = cells[i - 1], cells[i]
        q = Fl[active, i]
        limit = min(capv[i - 1], capv[i])
        causes = []
        if dn.lanes < up.lanes:
            causes.append(f"lane drop ({up.lanes:g} to {dn.lanes:g} lanes)")
        elif capv[i] < capv[i - 1]:
            causes.append("lower capacity downstream")
        if up.has_onramp and q.mean() >= 0.98 * capv[i - 1]:
            causes.append(f"{up.ORname} merging into a {up.lanes:g}-lane cell at capacity")
        if dn.has_onramp:
            causes.append(f"merge from {dn.ORname}")
        if up.has_offramp and up.FRbeta > 0 and up.FRfmax > 0:
            fr = h.array("frflow")[:, i - 1]
            if np.any(fr[active] >= 0.999 * up.FRfmax):
                causes.append(f"off-ramp {up.FRname} at capacity")
        for e in sim.cfg.events or []:
            if int(e["cell"]) - 1 in (i - 1, i):
                causes.append(f"incident: {e.get('label') or 'capacity event'}")
        if not causes:
            causes.append(f"section at capacity ({limit:,.0f} vph); queue from the "
                          f"downstream bottleneck" if q.mean() >= 0.98 * limit else
                          "reduced discharge below capacity (queue from downstream)")
        idx = np.where(active)[0]
        found.append({
            "boundary_pm": up.PMend, "upstream_cell": i, "downstream_cell": i + 1,
            "active_hours": float(hours), "first": _hhmm(t[idx[0]]), "last": _hhmm(t[idx[-1]]),
            "mean_discharge_vph": float(q.mean()),
            "discharge_over_capacity": float(q.mean() / limit),
            "cause": "; ".join(dict.fromkeys(causes)),
        })
    found.sort(key=lambda b: -b["active_hours"])
    return found


# --------------------------------------------------------- diagnostics
@dataclass
class Finding:
    level: str        # "ok", "info", "warn", "fail"
    title: str
    detail: str


def diagnostics(sim):
    """Checks that the run is sound, with warnings about likely setup problems."""
    out = []
    h, cells, cfg, cm = sim.history, sim.cells, sim.cfg, sim.cum
    P = CellParams(cells)
    crit, capv, vfree = sim.critical_densities(), sim.capacities(), sim.free_speeds()
    if len(h) == 0:
        return [Finding("info", "No results yet", "Run the simulation, then check again.")]

    # 1. conservation
    stored = float(np.sum(sim.densities * P.l))
    tin = cm["entered_mainline"] + cm["entered_ramps"]
    tout = cm["exited_offramps"] + cm["exited_downstream"]
    gap = cm["storage_start"] + tin - tout - stored
    qgap = cm["ramp_demand"] - cm["ramp_released"] - float(np.sum(sim.orqueues))
    tol = 1e-6 * max(1.0, tin)
    out.append(Finding("ok" if abs(gap) <= tol and abs(qgap) <= tol else "fail",
                       "Vehicle conservation",
                       f"{tin:,.0f} vehicles entered and {tout:,.0f} left; with {stored:,.0f} "
                       f"now on the freeway the books balance to {abs(gap):.1e} vehicles "
                       f"(ramp queues to {abs(qgap):.1e})."))

    # 2. physical bounds
    D, Fl, S = h.array("density"), h.array("flow"), h.array("speed")
    bad = []
    jam = sim.jam_densities()
    if (D < -1e-9).any() or (D > jam + 1e-6).any():
        bad.append("density outside 0 to jam density")
    if not sim.is_metanet:     # METANET flows and speeds may overshoot briefly by design
        if (Fl > P.F_nom * (1 + 1e-9)).any():
            bad.append("flow above capacity")
        if (S[:, :-1] > vfree[:-1] + 1e-6).any():
            bad.append("speed above free-flow speed")
    B = h.array("frbeta")
    if (B < -1e-9).any() or (B > 1 + 1e-9).any():
        bad.append("split ratio outside 0 to 1")
    out.append(Finding("fail" if bad else "ok", "Physical limits",
                       "Violated: " + ", ".join(bad) + "." if bad else
                       "Densities, flows, speeds and split ratios stayed within their limits."))

    # 3. numerical resolution
    courant = vfree * sim.TS / P.l
    if sim.is_metanet:
        tau = sim.mn_params().tau
        if sim.TS > tau.min() * (1 + 1e-9):
            out.append(Finding("fail", "Time step longer than the relaxation time",
                               f"METANET needs Δt ≤ τ ({3600 * tau.min():.0f} s)."))
    if courant.max() > 1 + 1e-9:
        out.append(Finding("fail", "Time step too long",
                           f"Courant number up to {courant.max():.2f}; it must not exceed 1."))
    elif courant.min() < 0.5:
        i = int(np.argmin(courant))
        out.append(Finding(
            "info", "Numerical spreading",
            f"In cell {i + 1} a vehicle crosses only {courant.min():.0%} of the cell per time "
            f"step, so the model smears traffic fronts (for example the end of a clearing "
            f"queue) over more cells than reality. Totals stay valid; for sharper fronts use a "
            f"time step closer to "
            f"{3600 * sim.cfl_limit():.1f} s or cells of more even length."))
    else:
        out.append(Finding("ok", "Time step",
                           f"Courant numbers {courant.min():.2f} to {courant.max():.2f} "
                           f"(stable and accurate between 0.5 and 1)."))

    # 4. boundaries
    unserved = float(np.sum(h.unserved))
    mq = np.asarray(h.mlqueue, float)
    if sim.is_metanet and mq.size and mq.max() > 0.5:
        out.append(Finding(
            "warn", "Vehicles waited at the upstream end",
            f"The mainline origin queue peaked at {mq.max():,.0f} vehicles because the first "
            f"cell could not take all the demand. METANET keeps them (their waiting time is in "
            f"VHT), but the real queue would be on the freeway upstream. Extend the freeway "
            f"upstream until it fits."))
    elif sim.is_metanet:
        out.append(Finding("ok", "Upstream boundary", "All mainline demand entered without "
                                                      "waiting."))
    elif unserved > 0.5:
        out.append(Finding(
            "warn", "Demand turned away at the upstream end",
            f"{unserved:,.0f} vehicles ({100 * unserved / max(cm['mainline_demand'], 1):.1f}% "
            f"of mainline demand) could not enter because the first cell was full or at "
            f"capacity. The model "
            f"does not hold them in a queue, so VHT and delay are underestimated. Extend the "
            f"freeway upstream until the queue fits."))
    else:
        out.append(Finding("ok", "Upstream boundary", "All mainline demand entered the freeway."))
    if (D[:, -1] > crit[-1]).any():
        hrs = (D[:, -1] > crit[-1]).sum() * _period_h(sim)
        out.append(Finding(
            "warn", "Congestion at the downstream end",
            f"The last cell was congested for {hrs:.2f} h. Unless that is real, the out-flow "
            f"capacity (last column of the demand profile, or Ramp data) is too low and is "
            f"creating an artificial bottleneck."))

    # 5. parameter plausibility (per lane)
    lanes = np.maximum(P.lanes, 1e-9)
    checks = [("Capacity", P.F_nom / lanes, 1500, 2600, "vph per lane"),
              ("Free-flow speed", P.vf, 40, 85, "mph"),
              ("Congestion wave speed", P.w, 7, 25, "mph"),
              ("Jam density", P.rj / lanes, 110, 260, "vpm per lane")]
    msgs = []
    for name, val, lo, hi, unit in checks:
        idx = np.where((val < lo) | (val > hi))[0]
        if idx.size:
            msgs.append(f"{name} outside the usual {lo}-{hi} {unit} in cells "
                        f"{', '.join(str(i + 1) for i in idx[:8])}{'…' if idx.size > 8 else ''}")
    out.append(Finding("warn" if msgs else "ok", "Fundamental-diagram values",
                       "; ".join(msgs) + ". Check units: values are totals for the cell."
                       if msgs else "Capacities, speeds and densities are in typical ranges."))

    # 6. ramps
    Q = h.array("orqueue")
    over = [(c.ORname or f"cell {i + 1}", Q[:, i].max(), c.ORqsize)
            for i, c in enumerate(cells) if c.has_onramp and c.ORqsize > 0
            and Q[:, i].max() > c.ORqsize]
    if over:
        out.append(Finding("warn", "On-ramp queues exceed ramp storage",
                           "; ".join(f"{n}: {q:,.0f} veh against {s:,.0f}" for n, q, s in over[:6])
                           + ". In reality these queues would back onto local streets."))
    F = h.array("frflow")
    full = [c.FRname for i, c in enumerate(cells) if c.has_offramp and c.FRfmax > 0
            and (F[:, i] >= 0.999 * c.FRfmax).any()]
    if full:
        out.append(Finding("info", "Off-ramps at capacity",
                           f"{', '.join(full[:6])} reached capacity; this holds back mainline "
                           f"traffic, which is correct only if the exit really is that limited."))

    # 7. severity
    tt = np.asarray(h.traveltime, float)
    fftt = 60.0 * float(np.sum(P.l / vfree))
    peak = float(np.nanmax(np.where(np.isfinite(tt), tt, np.nan)))
    if peak > 4 * fftt:
        out.append(Finding("warn", "Very severe congestion",
                           f"Peak travel time {peak:.1f} min is {peak / fftt:.1f} times free "
                           f"flow. That is plausible during a major incident; otherwise check "
                           f"demand units (vph) and capacities."))
    if not sim.is_metanet and cfg.speedModel == "calibrated" and len(cells) > 4:
        out.append(Finding("info", "Calibrated speed model",
                           "Only cells 1 to 4 (links 2 to 5) have calibrated speeds; the rest "
                           "use their fundamental-diagram values."))
    return out


# ----------------------------------------------------------- scenarios
KPI_LABELS = [("vmt", "VMT", "veh·mi"), ("vht", "VHT", "veh·h"), ("delay", "Delay", "veh·h"),
              ("queue_vh", "Ramp-queue hours", "veh·h"), ("speed", "Average speed", "mph"),
              ("ploss", "Productivity loss", "lane·mi·h"), ("tt_mean", "Average travel time", "min"),
              ("tt_peak", "Peak travel time", "min"), ("max_queue", "Longest ramp queue", "veh"),
              ("cong_h", "Congested cell-hours", "cell·h"), ("unserved", "Demand turned away", "veh"),
              ("mlqueue", "Peak upstream queue", "veh")]


def scenario_kpis(sim):
    h = sim.history
    P = CellParams(sim.cells)
    tt = np.asarray(h.traveltime, float)
    tt = tt[np.isfinite(tt)]
    vht, vmt, qvh = float(np.sum(h.tvh)), float(np.sum(h.tvm)), sim.cum.get("queue_vh", 0.0)
    Q = h.array("orqueue")
    return {"vmt": vmt, "vht": vht, "delay": float(np.sum(h.cdelay)), "queue_vh": qvh,
            "speed": vmt / max(vht - qvh, 1e-9), "ploss": float(np.sum(h.cploss)),
            "tt_mean": float(tt.mean()) if tt.size else np.nan,
            "tt_peak": float(tt.max()) if tt.size else np.nan,
            "max_queue": float(Q.max()) if Q.size else 0.0,
            "cong_h": float((h.array("density") > sim.critical_densities()).sum() * _period_h(sim)),
            "unserved": float(np.sum(h.unserved)),
            "mlqueue": float(np.max(h.mlqueue)) if len(h.mlqueue) else 0.0}


def compare_scenarios(named):
    """named: list of (name, sim). Returns rows of (label, unit, [values], [pct vs first])."""
    k = [scenario_kpis(s) for _, s in named]
    rows = []
    for key, label, unit in KPI_LABELS:
        vals = [x[key] for x in k]
        base = vals[0] if vals else np.nan
        pct = [np.nan if (not np.isfinite(base) or abs(base) < 1e-9) else 100 * (v - base) / base
               for v in vals]
        rows.append((label, unit, vals, pct))
    return rows


def export_scenarios_csv(named, path):
    rows = compare_scenarios(named)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        names = [n for n, _ in named]
        w.writerow(["measure", "unit"] + names + [f"{n} vs {names[0]} (%)" for n in names[1:]])
        for label, unit, vals, pct in rows:
            w.writerow([label, unit] + [f"{v:.6g}" for v in vals] + [f"{p:.2f}" for p in pct[1:]])


def what_if(cfg, controller="as configured", queue_controller="as configured",
            demand_factor=1.0, until_h=None, model="as configured"):
    """Run a copy of `cfg` with a strategy applied to every on-ramp; returns the Simulator.
    model: "as configured", "ctm" or "metanet"."""
    c = cfg.copy()
    if model in ("ctm", "metanet"):
        c.model = model
    if controller != "as configured":
        for cell in c.cells:
            if cell.has_onramp:
                cell.ORmlcontroller = (None if controller == "none"
                                       else ctl.default_params(controller, "mainline"))
    if queue_controller != "as configured":
        for cell in c.cells:
            if cell.has_onramp:
                cell.ORqcontroller = (None if queue_controller == "none"
                                      else ctl.default_params(queue_controller, "queue"))
    if c.demandProfile is not None and demand_factor != 1.0:
        c.demandProfile = c.demandProfile.copy()
        c.demandProfile[:, :-1] *= demand_factor
    if demand_factor != 1.0:
        if c.inflow is not None:
            c.inflow *= demand_factor
        for cell in c.cells:
            cell.ORflow *= demand_factor
    sim = Simulator(c)
    has_d = c.demandProfile is not None
    uses_ml = any(cell.ORmlcontroller for cell in c.cells if cell.has_onramp)
    uses_q = any(cell.ORqcontroller for cell in c.cells if cell.has_onramp)
    sim.flags.update(auto_demand=has_d, auto_control=has_d and (uses_ml or uses_q),
                     queue_control=has_d and uses_q)
    sim.run(max_time_h=c.maxSimTime if until_h is None else until_h)
    return sim


def export_report_csv(sim, path):
    """Performance summary, bottlenecks and per-cell table in one CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Performance summary"])
        w.writerow(["measure", "value", "unit", "note"])
        for m, v, u, n in performance_summary(sim):
            w.writerow([m.strip(), f"{v:.6g}" if isinstance(v, float) else v, u, n])
        w.writerow([])
        w.writerow(["Active bottlenecks"])
        b = find_bottlenecks(sim)
        if b:
            w.writerow(list(b[0].keys()))
            for r in b:
                w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in r.values()])
        w.writerow([])
        w.writerow(["Per cell"])
        rows = per_cell_table(sim)
        if rows:
            w.writerow(list(rows[0].keys()))
            for r in rows:
                w.writerow(["" if v is None else (f"{v:.6g}" if isinstance(v, float) else v)
                            for v in r.values()])
