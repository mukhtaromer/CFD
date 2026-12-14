# CFD and Numerical Methods

Simulation and numerical-methods work in fluid mechanics and heat transfer:
OpenFOAM cases, finite-difference solvers written from scratch in Python,
and an exterior-ballistics simulator.

| Folder | What it is | Main result |
|---|---|---|
| [`Cavity/`](Cavity/) | OpenFOAM: lid-driven cavity flow | [`OpenFoamcases.pdf`](OpenFoamcases.pdf) |
| [`Cylinder/`](Cylinder/) | OpenFOAM: flow around a cylinder | [`OpenFoamcases.pdf`](OpenFoamcases.pdf) |
| [`airFoil2D/`](airFoil2D/) | OpenFOAM: 2D flow around an airfoil | [`OpenFoamcases.pdf`](OpenFoamcases.pdf) |
| [`FiniteDifferences/`](FiniteDifferences/) | Finite-difference solvers in Python | [`Heat_eq_1D.pdf`](FiniteDifferences/Heat_eq_1D.pdf) |
| [`ballistic_trajectory/`](ballistic_trajectory/) | Projectile trajectories with air resistance in Python | [`ballistics_report.pdf`](ballistic_trajectory/report/ballistics_report.pdf) |

## OpenFOAM cases

[`OpenFoamcases.pdf`](OpenFoamcases.pdf) contains the results for the three cases:

- **Cavity**: lid-driven cavity flow
- **Cylinder**: flow around a cylinder
- **airFoil2D**: 2D airfoil flow

`Cylinder/` and `airFoil2D/` are complete OpenFOAM case directories (`0/`, `constant/`, `system/` and results).
`Cavity/` holds several variants of the cavity case: `coarse`, `Fine`, `Grade` (graded mesh), `HighRe` and `veryhighRe`.

## Finite differences

Python solvers for model PDEs, using explicit time marching or sparse linear systems:

| Script | Problem |
|---|---|
| `fin_solver.py`, `fin_error_study.py` | 1D heat equation in a fin, with an error/convergence study. The results are in `Heat_eq_1D.pdf` |
| `Diffusion_1D.py` | 1D diffusion equation, FTCS scheme |
| `Burgers_1D.py` | 1D viscous Burgers' equation, explicit time marching |
| `Laplace_2D.py` | 2D Laplace equation (steady temperature), 5-point stencil |
| `Poisson_2D_nonlinear.py` | Nonlinear Poisson equation u_xx + u_yy + u² = −1 |

## Ballistic trajectory

A point-mass exterior-ballistics simulator built in five stages: vacuum, constant drag,
Mach-dependent drag (G7), the ISA standard atmosphere, and wind, Earth's rotation and range extension.
Every stage is checked against an exact solution or a physical limit.
See [`ballistic_trajectory/README.md`](ballistic_trajectory/README.md) for how to run it,
and the [report](ballistic_trajectory/report/ballistics_report.pdf) for equations and results.

---

Mukhtar Omer, MSc student in Mechanical Engineering, NTNU.
See also my [CAD repository](https://github.com/mukhtaromer/CAD).
