# Lagrangian Covector Fluid with Free Surface

Official code for **Lagrangian Covector Fluid with Free Surface** (SIGGRAPH 2024 Conference Papers)
by Zhiqi Li, Barnabás Börcsök, Duowen Chen, Yutong Sun, Bo Zhu and Greg Turk.

[Paper](https://arxiv.org/abs/2405.09801) · [Project page](https://zhiqili-cg.github.io/CovectorFluidFreeSurface/) · [Video](https://www.youtube.com/watch?v=MCa_CwekSAM)

A particle fluid solver on Voronoi diagrams. Velocity is carried as a covector along particle trajectories with
long-range flow maps in the fluid interior, and coupled to a short-range projection near the free surface.

## Install

Tested with Python 3.10 and an NVIDIA GPU (Taichi CUDA backend).

```
git clone https://github.com/ZhiqiLi-CG/LagrangiaCovector.git
cd LagrangiaCovector
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the tested versions: taichi 1.4.1, numpy 1.26.4, scipy 1.15.3, pyevtk 1.7.0, meshio 5.3.5,
matplotlib 3.10.9. No data files are needed; every example is generated from its configuration.

## Quick start

```
python run.py taylor_green --frames 20
python tools/render.py output/taylor_green renders/taylor_green --every 5
```

This runs the smallest example (156k particles) for 20 frames and writes vorticity images to `renders/taylor_green/`.
Add `--cpu` to `run.py` to run without a GPU (slow).

## Examples

```
python run.py <example> [--frames N] [--output DIR] [--cpu]
```

Without `--frames`, each example runs for the number of frames in the table. Output goes to `output/<example>/`
unless `--output` is given.

| Command | Paper | Particles | Frames |
| --- | --- | --- | --- |
| `python run.py leapfrog` | Fig. 6 (bottom), 2D leapfrogging vortex pairs, our method | 480k | 450 |
| `python run.py leapfrog_ppm` | Fig. 6 (top), same with the power-particle baseline | 480k | 450 |
| `python run.py taylor_vortices` | Fig. 16 (right), two Taylor vortices, our method | 360k | 300 |
| `python run.py taylor_vortices_ppm` | Fig. 16 (left), same with the power-particle baseline | 360k | 300 |
| `python run.py taylor_green` | Fig. 10 (b), Taylor-Green vortices, our method | 156k | 800 |
| `python run.py taylor_green_ppm` | Fig. 10 (a), same with the power-particle baseline | 156k | 800 |
| `python run.py karman_vortex_street` | Fig. 15, Kármán vortex street behind a cylinder | 381k | 2300 |
| `python run.py moving_rotating_board` | Fig. 5, 2D board moving across the domain while flapping | 150k | 2000 |
| `python run.py dam_break` | Fig. 8, 3D dam break | 184k | 600 |
| `python run.py single_sink` | Fig. 12, 3D tank draining through one hole with an initial vortex | 173k | 160 |
| `python run.py double_sink` | Fig. 13 and 17, 3D tank with two counter-rotating sinks | 316k | 335 |
| `python run.py rotating_board` | Fig. 9, 3D board rotating in shallow water | 178k | 1000 |
| `python run.py wave_generator` | Fig. 14, 3D waves pushed against cylindrical pillars | 403k | 900 |
| `python run.py drop_impact` | Fig. 11 (right), 2D drop falling into still water, with the free-surface treatment | 15k | 60 |
| `python run.py drop_impact_no_surface_treatment` | Fig. 11 (left), same with the treatment switched off (`surface_thick` -1) | 15k | 8 |

`python run.py -h` lists the examples. The Voronoi diagram is rebuilt on the CPU (SciPy/Qhull) in every substep and
dominates the run time.

Without the free-surface treatment the surface of the drop breaks into spikes on impact and the simulation becomes
unstable, so `drop_impact_no_surface_treatment` stops at frame 8.

The convergence plot of Fig. 7 (conjugate-gradient iterations of the pressure projection in the leapfrog example, with
and without subtracting the accumulated pressure gradient) is drawn from the recorded residuals:

```
python tools/figures/fig7_convergence.py fig7.png
```

To print such residuals for any example, set `debug` to 1 in its configuration: the solver then prints the average
divergence before and after every projection and the residual of every conjugate-gradient iteration.
`boundary_set_manual` 1 projects the long-range velocity without subtracting the accumulated pressure gradient.

## Output

One `frame_XXXXXX.vtu` file per frame, readable by ParaView, Houdini and `meshio`. Point data:

| Field | Meaning |
| --- | --- |
| `velocity`, `v_scalar` | velocity and its magnitude |
| `curl` (2D), `curl_vector` (3D) | vorticity |
| `is_dynamic` | particle type: 1 fluid, 2 air (ghost particles around the free surface), 0 moving solid, 3 static solid, 4 unused |
| `volume`, `div`, `curvature`, `norm` | Voronoi cell volume, velocity divergence, free-surface curvature and normal |

To get images:

```
python tools/render.py output/leapfrog renders/leapfrog --every 20 --vmax 3000
python tools/render.py output/dam_break renders/dam_break --every 10 --elev 32 --azim 220
```

2D runs are drawn as vorticity images (blue negative, red positive, solids black; `--vmax` sets the colour range,
`--xlim`/`--ylim` crop). 3D runs are drawn as shaded particles coloured by speed, with the tank walls that face the
camera removed (`--elev`/`--azim` set the camera).

## Parameters

Each example is a scene file `examples/scenes/<scene>.py` (initial velocity, motion of solids, particle removal) and a
configuration `examples/configs/<example>.json`. The keys that matter:

| Key | Meaning |
| --- | --- |
| `particleRadius` | half the particle spacing |
| `timeStepSize` | time between output frames; split into substeps by the CFL number `cfl` |
| `flowmap_length` | substeps between re-initialisations of the long-range flow map |
| `surface_thick` | particle layers below the free surface that use the short-range map; -1 switches the free-surface treatment off |
| `boundary_set_manual` | 0 subtracts the accumulated pressure gradient before the projection (our method), 1 does not |
| `debug` | 1 prints the divergence and the conjugate-gradient residuals of every projection |
| `compare_experiment` | 1 runs the power-particle baseline instead of the covector flow map |
| `gravitation` | gravity vector |
| `ghost_point_*` | sampling of air particles around the free surface |
| `FluidBlocks` | axis-aligned particle blocks; the scene file decides which block is fluid, static solid or moving solid |

## Layout

```
run.py                     entry point and the list of examples
examples/scenes/           scene definitions
examples/configs/          one configuration per example
particle/                  particle storage, neighbour search, air particle sampling
solver/particle_solver/    time stepping: covector advection, forces, projection, position correction
solver/advection_solver/   flow-map Jacobians along particle trajectories
solver/math_solver/        Voronoi diagram and the discrete gradient, divergence and Laplace operators
solver/divergence_free_solver/  pressure projection (conjugate gradient)
solver/force_solver/       gravity
solver/position_correct_solver/  particle redistribution
peripheral/                frame loop and .vtu writer
tools/render.py            images from .vtu frames
tools/figures/             plot scripts with recorded data
```

## Citation

```
@inproceedings{li2024lagrangian,
  title     = {Lagrangian Covector Fluid with Free Surface},
  author    = {Li, Zhiqi and B{\"o}rcs{\"o}k, Barnab{\'a}s and Chen, Duowen and Sun, Yutong and Zhu, Bo and Turk, Greg},
  booktitle = {ACM SIGGRAPH 2024 Conference Papers},
  year      = {2024},
  doi       = {10.1145/3641519.3657514}
}
```
