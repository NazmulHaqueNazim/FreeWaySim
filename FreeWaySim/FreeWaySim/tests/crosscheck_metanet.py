"""
Cross-check FreeWaySim's METANET engine against the reference implementation
`tests/reference/metanet_dynamics.py` (metanet-calibration package).

Both run the same freeway (lane drop 3 -> 2 -> 3), the same parameters and the
same boundary data (upstream demand, downstream density with a congestion
pulse that spills back).  The reference is run in its `real_data` mode, where
the first segment receives the demand directly, because its origin-queue
inflow is never updated.  Merging and lane-drop terms are off and there are
no ramps, since the reference has neither in the same form.

Expected result: densities and speeds agree to rounding error (about 1e-12).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "reference"))

import metanet_dynamics as ref                      # noqa: E402
from freewaysim.engine import Simulator             # noqa: E402
from freewaysim.metanet import KM                   # noqa: E402
from freewaysim.model import Cell, Config           # noqa: E402

N, L_KM, T_H, STEPS = 12, 0.5, 10 / 3600, 1080      # 3 hours at 10 s
LANES = [3, 3, 3, 3, 3, 3, 2, 2, 3, 3, 3, 3]
P = dict(tau=18 / 3600, K=40.0, eta_high=30.0, rho_crit=37.45, v_free=120.0, a=1.4)


def boundary():
    t = np.arange(STEPS) * T_H
    demand = 2500 + 2800 * np.exp(-0.5 * ((t - 1.2) / 0.5) ** 2)          # veh/h
    down = 3 * (25 + 60 * np.exp(-0.5 * ((t - 1.8) / 0.25) ** 2))         # veh/km (total)
    return demand, down


def run_reference(demand, down, rho0, v0):
    params = {k: np.full(N, v) for k, v in P.items()}
    params.update(beta=np.zeros(N), r=np.zeros(N), q_capacity=np.full(N, 2200.0))
    rho, v, q, _ = ref.run_metanet_sim(T_H, L_KM, (rho0, v0, 0.0, 0.0), demand, down, params,
                                       lanes={i: LANES[i] for i in range(N)},
                                       plotting=True, real_data=True)
    return rho, v                                                         # (STEPS+1) x N


def run_freewaysim(demand, down, rho0, v0):
    cells, pm = [], 0.0
    for lam in LANES:
        c = Cell(PMstart=pm, PMend=pm + L_KM / KM, lanes=lam, FDfmax=2200 * lam,
                 FDrhocrit=30 * lam, FDrhojam=160 * lam)
        cells.append(c)
        pm = c.PMend
    # FreeWaySim (like CTMSIM) records the initial state on its first call, which
    # consumes one profile row; update k then uses row k+1.
    prof = np.zeros((STEPS + 1, N + 2))
    prof[:, 0] = np.concatenate(([demand[0]], demand))
    prof[:, -1] = 1e9
    cfg = Config(cells=cells, TS=T_H, plotTS=T_H, demandProfile=prof, demandTS=T_H,
                 initialDensities=list(rho0 * KM), model="metanet",
                 metanet=dict(fd="explicit", vfree=P["v_free"], rhocrit=P["rho_crit"], a=P["a"],
                              tau_s=P["tau"] * 3600, nu=P["eta_high"], kappa=P["K"],
                              delta=0.0, phi=0.0, vmin=1e-4, rhomax=1e6))
    sim = Simulator(cfg)
    assert abs(sim.TS - T_H) < 1e-15
    sim.speeds = v0 / KM
    sim.mn_down_density = lambda k: down[k] / LANES[-1] * KM
    for _ in range(STEPS + 1):
        sim.step()
    h = sim.history
    return np.array(h.density) / KM, np.array(h.speed) * KM


def main():
    demand, down = boundary()
    rho0 = np.array([3 * 22.0] * N)
    rho0[6:8] = 2 * 22.0
    v0 = np.full(N, 100.0)
    r_rho, r_v = run_reference(demand, down, rho0, v0)
    f_rho, f_v = run_freewaysim(demand, down, rho0, v0)
    er = np.max(np.abs(r_rho - f_rho) / (1 + np.abs(r_rho)))
    ev = np.max(np.abs(r_v - f_v) / (1 + np.abs(r_v)))
    lane = r_rho / np.array(LANES)
    print(f"Density: worst relative difference {er:.1e}")
    print(f"Speed:   worst relative difference {ev:.1e}")
    print(f"(peak per-lane density {lane.max():.1f} veh/km, lowest speed {r_v.min():.1f} km/h: "
          f"the downstream pulse congests the freeway)")
    ok = er < 1e-9 and ev < 1e-9
    print("AGREE" if ok else "DIFFER")
    return ok


if __name__ == "__main__":
    main()
