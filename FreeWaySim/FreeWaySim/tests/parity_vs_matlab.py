"""
Check the Python engine against your original MATLAB CTMSIM code.

Needs GNU Octave (octave-cli) or MATLAB on the PATH.  Set MATLAB_DIR to the
folder with your CTMSIM .m files (simulation_step.m, auto_control.m,
controller_*.m, BackWave.m, ...), then run this file (F5 in IDLE).

Every scenario should report a worst relative error around 1e-15.
"""
import copy
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

MATLAB_DIR = os.environ.get("CTMSIM_MATLAB_DIR", r"")   # <- your CTMSIM MATLAB folder
ENGINE = "octave"         # "octave" or "matlab"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from freewaysim import controllers as ctl                     # noqa: E402
from freewaysim.config_io import save_mat_config              # noqa: E402
from freewaysim.engine import Simulator                       # noqa: E402
from freewaysim.model import Cell, Config, sample_config      # noqa: E402

FLAGS = ("auto_demand", "auto_control", "queue_control", "auto_beta", "auto_frflow")


def _m(path):
    return path.replace("\\", "/")


def run_reference(cfg, flags, nsteps, calibrated):
    from scipy.io import loadmat
    tmp = tempfile.mkdtemp()
    cfgf, outf = os.path.join(tmp, "cfg.mat"), os.path.join(tmp, "out.mat")
    save_mat_config(cfg, cfgf)
    harness = os.path.join(HERE, "matlab")
    # addpath prepends: the last folder added wins name clashes (BackWave/FreeFlow)
    paths = [harness, MATLAB_DIR] if calibrated else [MATLAB_DIR, harness, os.path.join(harness, "std")]
    cmd = "".join(f"addpath('{_m(p)}'); " for p in paths)
    cmd += f"ref_run('{_m(cfgf)}', '{_m(outf)}', {nsteps}, [{' '.join(str(int(f)) for f in flags)}]);"
    exe = (["octave-cli", "--no-gui", "-q", "--eval", cmd] if ENGINE == "octave"
           else ["matlab", "-batch", cmd])
    r = subprocess.run(exe, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    out = loadmat(outf)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def run_python(cfg, flags, nsteps):
    cfg = cfg.copy()
    cfg.plotTS = cfg.TS                      # record every step
    sim = Simulator(cfg)
    sim.flags.update({k: bool(f) for k, f in zip(FLAGS, flags)})
    for _ in range(nsteps):
        sim.step()
    h = sim.history
    names = {"dens": "density", "flows": "flow", "speeds": "speed", "orflows": "orflow",
             "orqueues": "orqueue", "frflows": "frflow", "frbetas": "frbeta", "vht": "vht",
             "vmt": "vmt", "ploss": "ploss", "demands": "demand"}
    out = {k: h.array(v).T for k, v in names.items()}
    out["tt"] = h.array("traveltime")[None, :]
    return out


def compare(name, cfg, flags, nsteps, calibrated=False):
    R = run_reference(cfg, flags, nsteps, calibrated)
    P = run_python(cfg, flags, nsteps)
    worst = max(float(np.max(np.abs(np.asarray(R[k], float) - P[k]) / (1 + np.abs(R[k]))))
                for k in P)
    print(f"{name:44s} worst relative error {worst:.1e}")
    return worst


def peak_cfg():
    cfg = sample_config()
    cfg.demandProfile = cfg.demandProfile[84:].copy()          # from 07:00
    cfg.demandProfile[:, 1:-1] *= 1.3
    cfg.initialDensities = [(1.6 if 3 <= i <= 6 else 0.8) * c.FDrhocrit
                            for i, c in enumerate(cfg.cells)]
    return cfg


def main():
    if not MATLAB_DIR or not os.path.isdir(MATLAB_DIR):
        sys.exit("Set MATLAB_DIR at the top of this file to your CTMSIM MATLAB folder.")
    res = [compare("demand profile, no control", peak_cfg(), [1, 0, 0, 0, 0], 2500)]
    cfg = peak_cfg()
    names = ["ALINEA", "IRM", "MIRM", "CP"]
    for i, c in enumerate([c for c in cfg.cells if c.has_onramp]):
        c.ORmlcontroller = ctl.default_params(names[i % 4])
        c.ORmlcontroller["TS"] = cfg.TS
        c.ORqcontroller = ctl.default_params("Q_OVERRIDE" if i % 2 else "Q_PROPORTIONAL")
        c.ORqsize = 15.0
    res.append(compare("ALINEA/IRM/MIRM/CP + queue control", cfg, [1, 1, 1, 0, 0], 2500))
    cfg2 = copy.deepcopy(cfg)
    cfg2.legacyControllerTiming = True
    for c in cfg2.cells:
        if c.has_onramp:
            c.ORmlcontroller = ctl.default_params("IRM")         # 30 s period
    res.append(compare("IRM, 30 s period, legacy timing", cfg2, [1, 1, 0, 0, 0], 800))
    cfg = peak_cfg()
    K, N = cfg.demandProfile.shape[0], cfg.N
    t = np.linspace(0, 3, K)[:, None]
    cfg.betaProfile = np.clip(0.08 + 0.06 * np.sin(t + np.arange(N)), 0, 1)
    res.append(compare("split-ratio profile", cfg, [1, 0, 0, 1, 0], 2000))
    cfg = peak_cfg()
    cfg.frflowProfile = 400 + 300 * np.abs(np.sin(t + np.arange(N)))
    res.append(compare("off-ramp flow profile (simulation_step_2)", cfg, [1, 0, 0, 0, 1], 2000))
    cfg = peak_cfg()
    for c in cfg.cells:
        if c.has_onramp:
            c.ORflow = 900.0
    cfg.inflow, cfg.outflow = 6500.0, 7000.0
    res.append(compare("manual on-ramp flows", cfg, [0, 0, 0, 0, 0], 1500))
    # calibrated BackWave.m / FreeFlow.m on 4 cells (links 2..5)
    cells, pm = [], 0.0
    for i, (L, F, rc, rj) in enumerate([(0.6, 8000, 145, 800), (0.5, 7800, 150, 1164),
                                        (0.55, 7600, 160, 964), (0.6, 8000, 140, 900)]):
        c = Cell(PMstart=pm, PMend=pm + L, lanes=4, FDfmax=F, FDrhocrit=rc, FDrhojam=rj)
        pm += L
        if i in (1, 2):
            c.ORname, c.ORlanes, c.ORfmax, c.ORqsize = f"OR{i}", 1.0, 1500.0, 50.0
            c.ORgamma = c.ORxi = c.ORknob = 1.0
        if i == 2:
            c.FRname, c.FRlanes, c.FRfmax, c.FRbeta, c.FRknob = "FR", 1.0, 1500.0, 0.12, 1.0
        cells.append(c)
    k = np.linspace(0, 1, 40)
    prof = np.column_stack([6000 + 2500 * np.sin(np.pi * k), 0 * k, 900 + 300 * k,
                            800 + 200 * k, 0 * k, 6500 - 1500 * k])
    cfgF = Config(cells=cells, TS=2 / 3600, demandProfile=prof, demandTS=1 / 120,
                  initialDensities=[200.0, 300.0, 250.0, 150.0], speedModel="calibrated")
    res.append(compare("calibrated BackWave/FreeFlow", cfgF, [1, 0, 0, 0, 0], 1500,
                       calibrated=True))
    print("ALL MATCH" if max(res) < 1e-9 else "MISMATCH - see above")


if __name__ == "__main__":
    main()
