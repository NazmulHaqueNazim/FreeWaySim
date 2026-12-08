# FreeWaySim

FreeWaySim simulates traffic on a freeway with either of two macroscopic models,
chosen from the Model menu:

- **CTM**: the Asymmetric Cell Transmission Model of CTMSIM (Kurzhanskiy, UC
  Berkeley). It is first-order, with a triangular fundamental diagram, and the
  Python engine reproduces the MATLAB code to machine precision.
- **METANET**: the second-order model of Messmer and Papageorgiou (1990), as
  set out in Papageorgiou et al. (2010, ch. 11). It has speed dynamics, an
  exponential speed–density relation, origin queues, merging and lane-drop
  terms, and variable speed limits.

Both use the same freeway, demand profiles, ramp controllers, incidents and
analysis tools, so the two models can be compared directly.

The full walkthrough is the separate **FreeWaySim User Guide**. Export it to
PDF as `docs/FreeWaySim_User_Guide.pdf` and Help > User guide will open it.

## Setup

1. Install Python 3.8 or newer from python.org; it includes IDLE.
2. Run `pip install numpy matplotlib scipy` once.
3. In IDLE, open `run_freewaysim.py` and press F5.

| Launcher | Opens |
|---|---|
| `run_freewaysim.py` | The simulator |
| `run_freeway_editor.py` | The freeway editor on its own |
| `run_benchmarks.py` | Verification benchmarks for both models |
| `run_batch_example.py` | A full-day run without the GUI, plus plots |

## A ten-minute tour

1. Press **Run** (CTM). Around 07:40 the road strip turns red upstream of the
   lane drop at post mile 17.5.
2. **Model > METANET (second-order)**, then Clear and Run. Speed profiles are
   smoother, and queues form and dissolve more gradually.
3. **Edit > Variable speed limits** adds a limit (for example 50 mph from 07:00
   to 09:00); View > Flows and speeds shows it as an orange dashed line.
4. **Analysis > Scenario comparison**: Add current run, then Quick what-if with
   Traffic model = CTM to compare the two models side by side.
5. **Analysis > Run diagnostics** checks the run, and **Analysis > Verification
   benchmarks** runs 30 textbook checks for both models.
6. **Analysis > Compare with field data**: load
   `examples/demo_field_speed.csv`, then press **Auto-calibrate METANET** to fit
   METANET's parameters to the measurements.

## Choosing a model

| | CTM | METANET |
|---|---|---|
| Speed | Follows density instantly | Has its own dynamics: relaxation, convection, anticipation |
| Fundamental diagram | Triangle (capacity, critical and jam density) | Exponential curve V(ρ) = v_f exp(−(ρ/ρcr)^a / a) |
| Queue discharge | Exactly at capacity | Can fall below capacity (capacity drop) |
| Demand that cannot enter | Lost (diagnostics warn) | Waits in an upstream origin queue |
| Variable speed limits | Not modelled | Built in |
| Parameters | 3 per cell | 3 per cell plus τ, ν, κ, δ, φ |
| Time step | ≤ shortest cell / fastest free-flow speed | Also ≤ τ (18 s by default) |

By default METANET derives each cell's free-flow speed and capacity from the
cell's CTM diagram, so both models see the same road. Model > METANET
parameters shows the two diagrams side by side. It can also import a
calibrated parameter set saved as `.npy` files in the metanet-calibration
layout (`tau.npy`, `K.npy`, `eta_high.npy`, `rho_crit.npy`, `v_free.npy`,
`a.npy`).

## Verification

- **CTM against MATLAB CTMSIM**: `tests/parity_vs_matlab.py` matches the
  original code to about 1e-16 in every quantity.
- **METANET against the metanet-calibration reference code**:
  `tests/crosscheck_metanet.py` matches `metanet_dynamics.py` to about 1e-15 in
  density and speed. The test includes a lane drop and congestion spilling back
  from downstream.
- **Benchmarks** (30 checks): free-flow equilibria, bottleneck discharge, queue
  density and shock-wave speed (CTM), ramp queue growth, off-ramp splits,
  incidents, a speed-limit zone (METANET) and vehicle conservation for both
  models. All pass.
- **Calibration**: on synthetic data, auto-calibration recovers METANET's
  free-flow speed, critical density and exponent to within 2%, and reduces
  the speed error to the noise level.

## What the cross-checks found

In the MATLAB CTMSIM code, fixed in FreeWaySim:

- controller counters were applied to the wrong cells;
- `BackWave.m` returned zero wave speed for uncalibrated links;
- profile periods used the raw time step;
- VHT and VMT were double-counted on resume.

In the METANET Python code (metanet-calibration):

- The origin inflow is never updated (`origin_flow_dynamics_MN` is unused).
  Outside `real_data` mode the inflow therefore stays at its initial value.
- Off-ramps use `outflow/(1−β)` rather than the node equations (11.13–11.14).
  FreeWaySim follows the chapter.
- The merging and lane-drop terms are not included; FreeWaySim adds them.
- In `metanet_param_fit`, `q_pred` is not tied to ρ·v, so the flow term of the
  loss has no effect.

## Files

```
run_*.py                  launchers for IDLE
my_controllers.py         your own ramp controllers
freewaysim/engine.py      simulation loop, CTM (port of simulation_step.m), accounting
freewaysim/metanet.py     METANET equations, parameters, presets, .npy import
freewaysim/calibration.py automatic METANET calibration (output-error method)
freewaysim/analysis.py    performance, bottlenecks, diagnostics, scenarios
freewaysim/observed.py    field-data comparison
freewaysim/benchmarks.py  verification benchmarks
freewaysim/gui/           windows and editors
examples/                 demo freeway and demo field data
tests/                    MATLAB parity test, METANET cross-check (reference code included)
```
