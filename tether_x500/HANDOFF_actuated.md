# Handoff: actuated drone + moving base (work in progress)

Read this first when picking the work up in a new session.

## The request

1. Actuate the X500 and the base. The base moves in 3D with **prescribed position and velocity**.
   The drone is driven by **rotor thrust and torque**.
2. Control the drone with a **standard PX4-style controller** that **does not know about the tether**.
3. Use a **fixed 10 m tether**. Base and drone track prescribed paths on **rough terrain**:
   straight, serpentine, circle and figure eight. The paths are chosen so the tether is excited
   (the base–drone distance crosses 10 m).
4. Run each path on the full model **with damping and drag** and with **no damping at all**.
5. Plot the **tension at the base and at the drone separately**, plus other informative plots.
6. Add the results to the report as a **new chapter**, in the same detail as Chapter 1.

## What is done (all in `tether_x500/`)

| File | Purpose |
|---|---|
| `px4_control.py` | PX4 v1.14-style stack in JAX with default gains (see below) |
| `freeflight.py` | X500 without a tether under the same controller; checks the controller and gives the no-tether tracking baseline |
| `lgvi_actuated.py` | LGVI of `lgvi_tether.py` with a moving base and rotor forces |
| `paths_actuated.py` | Terrain, time warp, the four paths and the catenary starting shape |
| `run_actuated.py` | Runs one case and saves `results_actuated/<path>_<damped/undamped>.npz` |
| `run_all_actuated.sh` | Starts all 8 runs in parallel |
| `report/chapter_act_methods.tex` | Chapter 2, methods part (drafted) |
| `report/make_figures_act.py` | All Chapter 2 figures and `figures/stats_act.json`; tested on data from before the fix |
| `report/references.bib` | Adds `px4src`, `px4docs`, `brescianini2013`, `irvine1981` |

### `px4_control.py`

- Loops: position P and velocity PID at 100 Hz, quaternion attitude P with yaw weight at 250 Hz,
  rate PID at 1 kHz.
- Normalized allocation, with sequential desaturation (airmode off).
- First-order motor lag: 12.5 ms up, 25 ms down.
- X500 values: T_max = 8.549 N per rotor, km = 0.016.
- Scaling: unit roll or pitch torque = 4.21 N·m, unit yaw torque = 0.547 N·m, full collective thrust = 34.2 N.
- The hover thrust is set from the drone's mass alone (0.592).

### `freeflight.py` checks

- Step of (2, −1, −1) m: about 13 % overshoot and up to 17° tilt.
- Circle at 2.4 m/s: 0.27 m RMS tracking error.

### `lgvi_actuated.py`

- **Base:** the guide-way node follows the base, q0(t_k) = p_b(t_k).
- **Force on the base:** the residual of the q0 equation divided by h (the constraint impulse).
- **End tensions:** the axial force at the outermost Gauss points, 2.3 cm from each end.
- **Rotors:** thrust and torque enter as a midpoint force field, the same way as the drag.
- **Work bookkeeping:** W_act (rotors) and W_base (base).
- **Unknowns:** 126 per step.
- **Damping switch:** the undamped runs set the damper force N_d = 0 and the air density to 0.

### `paths_actuated.py`

- Terrain: three plane waves of 7, 4 and 2.5 cm amplitude.
- Time warp: hold for 1 s, then a 3 s quintic speed ramp.
- Base–drone distance range for each path:

| Path | Distance range |
|---|---|
| Straight | 8.24–10.34 m |
| Serpentine | 9.57–10.21 m |
| Circle | 8.10–10.24 m |
| Figure eight | 8.12–10.31 m |

## The fix made just before stopping

The drone-end and base-end tension used to be EA(‖d_0‖ − 1), from the **nodal tangent**. That is
not reliable. When an end element crumples, the nodal tangent drifts with no force behind it; one
run read 14.5 kN there while the largest Gauss-point tension in the whole cable was 1.1 kN.

It now uses the **outermost Gauss-point axial force** (`ends` in `nc_fields`). The figure script also
replaces the node-located samples of the tension along the cable with neighbouring interior values.
Both changes are in the code. The methods text describes them.

## Status (2026-12-07): done

- All 8 runs were re-run with the fixed end-tension code (all completed, 20 s each). The results are in
  `results_actuated/`, which git ignores: regenerate them with `./run_all_actuated.sh`.
- The figures and `report/figures/stats_act.json` were regenerated and reviewed. Additions:
  - `fig_act_ground` (ground clearance and slack share);
  - force peaks with the capped Newton steps left out (`*_ok`).
- `report/chapter_act_results.tex` is written and included in `main.tex`. The report builds to 71 pages
  with no warnings.

### Main findings

- **Damping and drag:** they cut the end loads by a factor of 3–22.
- **Damped peaks:**
  - Drone end: 151 N on the straight path, 5–21 N on the other paths.
  - Base, straight path: 194 N with the capped steps left out.
- **Undamped loads:** they grow over the run. Two causes:
  - axial ringing from the unstretched initial catenary;
  - energy that the base puts in.
  The undamped peaks are 1091 N (straight) and 460 N (serpentine), at t > 17 s.
- **Tracking:** RMS error 0.20–0.28 m with the tether, against 0.01–0.03 m without it. On the straight
  path the reference is beyond the controller even without a tether.
- **Ground:** the cable passes through the ground on the straight path (−19 cm) and the circle (−28 cm).
  Ground contact is not modelled.
- **Newton cap:** the damped straight run hits the cap 3 times. The energy error jumps there, to 3.3 J at
  the third one, and the base-end spikes in those intervals are not reliable.

### Possible follow-ups

- Static pre-tensioned initial state.
- Ground contact.
- Mesh and time-step refinement.
- Longer undamped runs.
- Why the damper makes crushed elements hard for Newton.
