"""Batch mode (Python counterpart of `ctmsim cfg 1` / ctmBATCH.m)."""
from __future__ import annotations

import os

from .config_io import export_results_mat, load_config, save_simulation
from .engine import Simulator


def run_batch(config, data_file=None, control=True, queue_control=True,
              beta_profile=True, frflow_profile=True, max_time_h=None, verbose=True,
              model=None):
    """
    Run a configuration without the GUI and save the result.

    config      path to a .json/.mat configuration, or a Config object
    data_file   where to save; .npz (resumable, for plotsim) or .mat (MATLAB
                ctmGUI_data layout).  Default: config.dataFile or <config>_data.npz
    As in ctmBATCH.m, on-ramp and queue control are on whenever a demand
    profile exists, and any split-ratio / off-ramp-flow profile is applied.
    Returns the Simulator (its .history holds all recorded data).
    """
    path = config if isinstance(config, str) else None
    cfg = load_config(config) if path else config
    if model in ("ctm", "metanet"):
        cfg.model = model
    sim = Simulator(cfg)
    has_d = cfg.demandProfile is not None
    sim.flags.update(auto_demand=has_d, auto_control=has_d and control,
                     queue_control=has_d and control and queue_control,
                     auto_beta=cfg.betaProfile is not None and beta_profile,
                     auto_frflow=cfg.frflowProfile is not None and frflow_profile)
    if sim.flags["auto_beta"] and sim.flags["auto_frflow"]:
        sim.flags["auto_beta"] = False

    def progress(s):
        if verbose and len(s.history) % 12 == 0:
            print(f"  t = {s.time_h:6.2f} h   travel time {s.history.traveltime[-1]:6.2f} min")

    if verbose:
        print(f"Running '{cfg.freeway}' with {sim.model_label}: {cfg.N} cells, "
              f"dt = {sim.TS * 3600:.3g} s")
    sim.run(max_time_h=max_time_h, progress=progress)

    if data_file is None:
        data_file = cfg.dataFile or (os.path.splitext(path)[0] + "_data.npz" if path
                                     else "freewaysim_data.npz")
    if data_file.lower().endswith(".mat"):
        export_results_mat(sim, data_file)
    else:
        save_simulation(sim, data_file)
    if verbose:
        h = sim.history
        print(f"Done: {len(h)} records.  VHT {sum(h.tvh):,.0f} veh·h, "
              f"VMT {sum(h.tvm):,.0f} veh·mi, delay {sum(h.cdelay):,.0f} veh·h")
        print(f"Saved to {os.path.abspath(data_file)}")
    return sim
