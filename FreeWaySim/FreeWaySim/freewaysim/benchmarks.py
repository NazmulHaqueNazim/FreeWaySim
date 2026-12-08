"""
Verification benchmarks: small freeways whose correct answer is known from
traffic-flow theory (LWR kinematic waves, triangular fundamental diagram).

Each benchmark builds a test freeway, runs FreeWaySim and compares measured
values with the analytical ones.  Passing all of them shows the model
conserves vehicles, discharges bottlenecks at capacity, forms queues at the
right density, propagates them at the right shock-wave speed, and handles
ramps and incidents as the theory predicts.

    from freewaysim.benchmarks import run_benchmarks, print_report
    print_report(run_benchmarks())
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import controllers as ctl
from .engine import Simulator
from .metanet import MNParams
from .model import Config, make_cell, sample_config

F_LANE, RC_LANE, RJ_LANE = 2000.0, 31.0, 160.0
V = F_LANE / RC_LANE                       # 64.52 mph
W = F_LANE / (RJ_LANE - RC_LANE)           # 15.50 mph
TS = 5 / 3600


@dataclass
class Check:
    benchmark: str
    measure: str
    expected: float
    simulated: float
    unit: str
    tol_pct: float
    abs_tol: float = None       # used instead of tol_pct when the expected value is 0

    @property
    def error_pct(self):
        return 100.0 * abs(self.simulated - self.expected) / max(abs(self.expected), 1e-9)

    @property
    def error_text(self):
        if self.abs_tol is not None:
            return f"{abs(self.simulated - self.expected):.1e} {self.unit}"
        return f"{self.error_pct:.3f}%"

    @property
    def passed(self):
        if self.abs_tol is not None:
            return abs(self.simulated - self.expected) <= self.abs_tol
        return self.error_pct <= self.tol_pct


THEORY = {
    "CTM: Free-flow steady state":
        "Constant demand q below capacity. Every cell must carry q, at density q/v and "
        "speed v, and travel time must equal length / v.",
    "CTM: Bottleneck and queue":
        "A lane drop (4 to 3 lanes) with demand above the 3-lane capacity. The bottleneck "
        "must discharge exactly its capacity; the queue upstream must sit on the congested "
        "branch of the 4-lane diagram, rho = rho_jam - q_b / w; and the queue tail must "
        "move upstream at the shock-wave speed u = (q_up - q_b) / (rho_up - rho_queue).",
    "CTM: On-ramp queue growth":
        "On-ramp demand d above ramp capacity R. The ramp must release R and its queue must "
        "grow at d - R vehicles per hour.",
    "CTM: Off-ramp split":
        "An off-ramp with split ratio beta in free flow. It must take beta of the cell's "
        "outflow; the rest continues downstream.",
    "CTM: Incident capacity drop":
        "A cell's capacity is halved for 36 minutes. While the incident lasts, the cell "
        "must discharge half its capacity; after it clears, the queue must discharge at "
        "full capacity.",
    "CTM: Vehicle conservation":
        "A full day on the demo freeway with ramp metering and queue control. Vehicles "
        "entering minus vehicles leaving must equal the change in vehicles stored, on the "
        "freeway and in on-ramp queues, to rounding error.",
}


def _line(n, lanes, length=0.25):
    cells, pm = [], 0.0
    for i in range(n):
        c = make_cell(length, lanes(i) if callable(lanes) else lanes, pmstart=pm,
                      fmax_lane=F_LANE, rhoc_lane=RC_LANE, rhoj_lane=RJ_LANE)
        cells.append(c)
        pm = c.PMend
    return cells


def _sim(cfg, record_every_step=True):
    cfg.TS = TS
    if record_every_step:
        cfg.plotTS = TS
    return Simulator(cfg)


def _run_until(sim, hours):
    while sim.time_h < hours - 1e-12:
        sim.step()


def bench_free_flow():
    q = 5000.0
    cells = _line(20, 4)
    cfg = Config(cells=cells, inflow=q, outflow=8000.0,
                 initialDensities=[q / V] * 20, freeway="Free flow")
    sim = _sim(cfg)
    _run_until(sim, 1.0)
    h = sim.history
    fl, de, sp = h.flow[-1], h.density[-1], h.speed[-1]
    L = sum(c.length for c in cells)
    name = "CTM: Free-flow steady state"
    return [Check(name, "Lowest cell flow", q, float(fl.min()), "vph", 0.1),
            Check(name, "Highest cell flow", q, float(fl.max()), "vph", 0.1),
            Check(name, "Density (cell 10)", q / V, float(de[9]), "vpm", 0.1),
            Check(name, "Speed (cell 10)", V, float(sp[9]), "mph", 0.1),
            Check(name, "Travel time", 60 * L / V, float(h.traveltime[-1]), "min", 0.5)]


def bench_bottleneck():
    q_up, n, nb = 7000.0, 30, 22                  # cells 23-30 have 3 lanes
    cells = _line(n, lambda i: 3 if i >= nb else 4)
    qb = 3 * F_LANE
    init = [q_up / V if i < nb else qb / V for i in range(n)]
    cfg = Config(cells=cells, inflow=q_up, outflow=8000.0, initialDensities=init,
                 freeway="Bottleneck")
    sim = _sim(cfg)
    _run_until(sim, 0.6)
    h = sim.history
    t = np.asarray(h.time_min) / 60
    D = h.array("density")
    Fl = h.array("flow")
    rho_up, rho_q = q_up / V, 4 * RJ_LANE - qb / W
    late = t >= 0.4
    discharge = float(Fl[late, nb].mean())
    queue_density = float(D[-1, 14:19].mean())          # cells 15-19, inside the queue
    mid = 0.5 * (rho_up + rho_q)
    times, pos = [], []
    for i in range(9, 20):                              # cells 10-20: when the tail passes
        k = np.argmax(D[:, i] > mid)
        if D[k, i] > mid:
            times.append(t[k])
            pos.append(0.5 * (cells[i].PMstart + cells[i].PMend))
    u_sim = float(np.polyfit(times, pos, 1)[0])
    u_th = (q_up - qb) / (rho_up - rho_q)
    name = "CTM: Bottleneck and queue"
    return [Check(name, "Bottleneck discharge", qb, discharge, "vph", 0.5),
            Check(name, "Queue density", rho_q, queue_density, "vpm", 1.0),
            Check(name, "Queue tail speed", u_th, u_sim, "mph", 10.0)]


def bench_onramp_queue():
    cells = _line(10, 4)
    c = cells[3]
    c.ORname, c.ORlanes, c.ORfmax, c.ORqsize = "Test ramp", 1.0, 600.0, 1e6
    c.ORgamma = c.ORxi = c.ORknob = 1.0
    d, K = 900.0, 24
    prof = np.zeros((K, 12))
    prof[:, 0], prof[:, 4], prof[:, -1] = 3000.0, d, 8000.0
    cfg = Config(cells=cells, demandProfile=prof, demandTS=1 / 12, outflow=8000.0,
                 initialDensities=[3000 / V] * 10, freeway="On-ramp queue")
    sim = _sim(cfg, record_every_step=False)
    _run_until(sim, 1.0)
    name = "CTM: On-ramp queue growth"
    return [Check(name, "Ramp flow", 600.0, float(sim.orflows[3]), "vph", 0.1),
            Check(name, "Queue after 1 h", (d - 600.0) * 1.0, float(sim.orqueues[3]), "veh", 1.0)]


def bench_offramp():
    q, beta = 5000.0, 0.2
    cells = _line(10, 4)
    c = cells[4]
    c.FRname, c.FRlanes, c.FRfmax, c.FRbeta, c.FRknob = "Test exit", 2.0, 3000.0, beta, 1.0
    init = [q / V if i <= 4 else q * (1 - beta) / V for i in range(10)]
    cfg = Config(cells=cells, inflow=q, outflow=8000.0, initialDensities=init,
                 freeway="Off-ramp")
    sim = _sim(cfg)
    _run_until(sim, 1.0)
    h = sim.history
    name = "CTM: Off-ramp split"
    return [Check(name, "Off-ramp flow", beta * q, float(h.frflow[-1][4]), "vph", 0.1),
            Check(name, "Mainline flow after exit", (1 - beta) * q, float(h.flow[-1][5]),
                  "vph", 0.1)]


def bench_incident():
    q = 6000.0
    cells = _line(20, 4)
    cfg = Config(cells=cells, inflow=q, outflow=8000.0, initialDensities=[q / V] * 20,
                 freeway="Incident",
                 events=[{"cell": 12, "start": 0.2, "end": 0.8, "capacityFactor": 0.5,
                          "label": "test"}])
    sim = _sim(cfg)
    _run_until(sim, 0.95)
    h = sim.history
    t = np.asarray(h.time_min) / 60
    Fl = h.array("flow")
    during = (t > 0.5) & (t < 0.78)
    after = (t > 0.85) & (t < 0.95)
    name = "CTM: Incident capacity drop"
    return [Check(name, "Discharge during incident", 0.5 * 8000, float(Fl[during, 12].mean()),
                  "vph", 0.5),
            Check(name, "Queue discharge after clearance", 8000.0,
                  float(Fl[after, 12].mean()), "vph", 1.0)]


def bench_conservation():
    cfg = sample_config()
    for c in cfg.cells:
        if c.has_onramp:
            c.ORmlcontroller = ctl.default_params("ALINEA")
            c.ORqcontroller = ctl.default_params("Q_OVERRIDE")
            c.ORqsize = 40.0
    sim = Simulator(cfg)
    sim.flags.update(auto_control=True, queue_control=True)
    sim.run()
    cm, L = sim.cum, np.array([c.length for c in cfg.cells])
    stored_end = float(np.sum(sim.densities * L))
    total_in = cm["entered_mainline"] + cm["entered_ramps"]
    out = cm["exited_offramps"] + cm["exited_downstream"]
    fw_gap = cm["storage_start"] + total_in - out - stored_end
    q_gap = cm["ramp_demand"] - cm["ramp_released"] - float(sim.orqueues.sum())
    name = "CTM: Vehicle conservation"
    return [Check(name, f"Freeway imbalance ({total_in:,.0f} veh entered)", 0.0, fw_gap,
                  "veh", 0, abs_tol=1e-4),
            Check(name, f"Ramp-queue imbalance ({cm['ramp_demand']:,.0f} veh arrived)", 0.0,
                  q_gap, "veh", 0, abs_tol=1e-4)]


THEORY.update({
    "METANET: Free-flow steady state":
        "Constant demand q below capacity, starting away from equilibrium. The model must "
        "settle where every segment carries q at the free-branch density solving "
        "lam rho V(rho) = q, with speed V(rho) from eq. (11.4).",
    "METANET: On-ramp queue growth":
        "On-ramp demand d above ramp capacity Q_o with an uncongested mainline. The origin "
        "model (11.8-11.12) must release Q_o and the queue must grow at d - Q_o.",
    "METANET: Off-ramp split":
        "Node equations (11.13-11.14): an off-ramp with turning rate beta takes beta of the "
        "segment outflow and the rest continues.",
    "METANET: Variable speed limit":
        "A 40 mph limit on cells 3-18 in light traffic. Deep inside the zone the speed must "
        "settle at the limit and the density at q / 40. Near the zone's ends convection and "
        "anticipation keep speeds a little above the limit, as METANET intends.",
    "METANET: Bottleneck discharge":
        "A lane drop with demand above the downstream capacity. Unlike the CTM, a second-order "
        "model may discharge somewhat below capacity once a queue forms (capacity drop); this "
        "check accepts up to 12%.",
    "METANET: Vehicle conservation":
        "A full day on the demo freeway with METANET, ramp metering, queue control, an "
        "incident and a variable speed limit: vehicles in minus vehicles out must equal the "
        "change in vehicles stored.",
})


def _mn_cfg(cells, **kw):
    return Config(cells=cells, model="metanet", **kw)


def bench_mn_free_flow():
    q = 5000.0
    cells = _line(20, 4)
    mn = MNParams(None, cells)
    rho_eq = mn.free_density_lane(0, q) * 4
    v_eq = float(mn.equilibrium_speed(np.array([rho_eq]))[0])
    cfg = _mn_cfg(cells, inflow=q, outflow=8000.0, initialDensities=[0.6 * rho_eq] * 20)
    sim = _sim(cfg)
    _run_until(sim, 2.0)
    h = sim.history
    fl, de, sp = h.flow[-1], h.density[-1], h.speed[-1]
    L = sum(c.length for c in cells)
    name = "METANET: Free-flow steady state"
    return [Check(name, "Lowest segment inflow", q, float(fl.min()), "vph", 0.1),
            Check(name, "Highest segment inflow", q, float(fl.max()), "vph", 0.1),
            Check(name, "Density (cell 10)", rho_eq, float(de[9]), "vpm", 0.1),
            Check(name, "Speed (cell 10)", v_eq, float(sp[9]), "mph", 0.1),
            Check(name, "Travel time", 60 * L / v_eq, float(h.traveltime[-1]), "min", 0.5)]


def bench_mn_onramp_queue():
    cells = _line(10, 4)
    c = cells[3]
    c.ORname, c.ORlanes, c.ORfmax, c.ORqsize = "Test ramp", 1.0, 600.0, 1e6
    c.ORgamma = c.ORxi = c.ORknob = 1.0
    prof = np.zeros((24, 12))
    prof[:, 0], prof[:, 4], prof[:, -1] = 3000.0, 900.0, 8000.0
    cfg = _mn_cfg(cells, demandProfile=prof, demandTS=1 / 12, outflow=8000.0,
                  initialDensities=[3000 / V] * 10)
    sim = _sim(cfg, record_every_step=False)
    _run_until(sim, 1.0)
    name = "METANET: On-ramp queue growth"
    return [Check(name, "Ramp flow", 600.0, float(sim.orflows[3]), "vph", 0.1),
            Check(name, "Queue after 1 h", 300.0, float(sim.orqueues[3]), "veh", 1.5)]


def bench_mn_offramp():
    q, beta = 5000.0, 0.2
    cells = _line(10, 4)
    c = cells[4]
    c.FRname, c.FRlanes, c.FRfmax, c.FRbeta, c.FRknob = "Test exit", 2.0, 3000.0, beta, 1.0
    cfg = _mn_cfg(cells, inflow=q, outflow=8000.0, initialDensities=[60.0] * 10)
    sim = _sim(cfg)
    _run_until(sim, 2.0)
    h = sim.history
    name = "METANET: Off-ramp split"
    return [Check(name, "Off-ramp flow", beta * q, float(h.frflow[-1][4]), "vph", 0.1),
            Check(name, "Mainline flow after exit", (1 - beta) * q, float(h.flow[-1][5]),
                  "vph", 0.1)]


def bench_mn_vsl():
    q, lim = 5000.0, 40.0
    cells = _line(20, 4)
    cfg = _mn_cfg(cells, inflow=q, outflow=8000.0, initialDensities=[80.0] * 20,
                  vsl=[{"first": 3, "last": 18, "start": 0.0, "end": 99.0, "speed": lim}])
    sim = _sim(cfg)
    _run_until(sim, 2.0)
    h = sim.history
    name = "METANET: Variable speed limit"
    return [Check(name, "Speed inside the zone (cell 10)", lim, float(h.speed[-1][9]), "mph", 0.1),
            Check(name, "Density inside the zone (cell 10)", q / lim, float(h.density[-1][9]),
                  "vpm", 0.1)]


def bench_mn_bottleneck():
    q_up, n, nb = 7000.0, 30, 22
    cells = _line(n, lambda i: 3 if i >= nb else 4)
    cfg = _mn_cfg(cells, inflow=q_up, outflow=8000.0, initialDensities=[100.0] * n)
    sim = _sim(cfg)
    _run_until(sim, 0.6)
    h = sim.history
    t = np.asarray(h.time_min) / 60
    disc = float(h.array("flow")[t >= 0.4, nb].mean())
    return [Check("METANET: Bottleneck discharge", "Discharge into the 3-lane section",
                  3 * F_LANE, disc, "vph", 12.0)]


def bench_mn_conservation():
    cfg = sample_config()
    cfg.model = "metanet"
    for c in cfg.cells:
        if c.has_onramp:
            c.ORmlcontroller = ctl.default_params("ALINEA")
            c.ORqcontroller = ctl.default_params("Q_OVERRIDE")
            c.ORqsize = 40.0
    cfg.events = [{"cell": 13, "start": 16.0, "end": 16.75, "capacityFactor": 0.5,
                   "label": "test"}]
    cfg.vsl = [{"first": 8, "last": 12, "start": 7.0, "end": 9.5, "speed": 45.0}]
    sim = Simulator(cfg)
    sim.flags.update(auto_control=True, queue_control=True)
    sim.run()
    cm, L = sim.cum, np.array([c.length for c in cfg.cells])
    total_in = cm["entered_mainline"] + cm["entered_ramps"]
    fw_gap = (cm["storage_start"] + total_in - cm["exited_offramps"] - cm["exited_downstream"]
              - float(np.sum(sim.densities * L)))
    q_gap = cm["ramp_demand"] - cm["ramp_released"] - float(sim.orqueues.sum())
    name = "METANET: Vehicle conservation"
    return [Check(name, f"Freeway imbalance ({total_in:,.0f} veh entered)", 0.0, fw_gap,
                  "veh", 0, abs_tol=1e-4),
            Check(name, f"Ramp-queue imbalance ({cm['ramp_demand']:,.0f} veh arrived)", 0.0,
                  q_gap, "veh", 0, abs_tol=1e-4)]


BENCHMARKS = [bench_free_flow, bench_bottleneck, bench_onramp_queue, bench_offramp,
              bench_incident, bench_conservation,
              bench_mn_free_flow, bench_mn_onramp_queue, bench_mn_offramp, bench_mn_vsl,
              bench_mn_bottleneck, bench_mn_conservation]


def run_benchmarks(progress=None):
    checks = []
    for k, b in enumerate(BENCHMARKS):
        if progress:
            progress(k, len(BENCHMARKS), b.__name__)
        checks += b()
    return checks


def print_report(checks):
    print(f"{'Benchmark':40s} {'Measure':44s} {'Expected':>11s} {'Simulated':>11s} "
          f"{'Error':>9s}  Result")
    for c in checks:
        print(f"{c.benchmark:40s} {c.measure:44s} {c.expected:11.4g} {c.simulated:11.4g} "
              f"{c.error_text:>9s}  {'pass' if c.passed else 'FAIL'}")
    n = sum(c.passed for c in checks)
    print(f"\n{n} of {len(checks)} checks passed.")
    return n == len(checks)
