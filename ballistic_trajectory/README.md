# Ballistic Trajectory with Air Resistance

A point-mass exterior-ballistics simulator in Python. It is built in five stages, from the textbook parabola to a 155 mm-class shell in the standard atmosphere with wind, Earth's rotation and range extension. Every stage is checked against an exact solution or a physical limit.

**Full write-up:** [`report/ballistics_report.pdf`](report/ballistics_report.pdf) (10 pages: equations, results, checks, limitations)

![Maximum range in constant air and in the ISA](figures/s4_max_range_vs_v0.png)

## Stages

| Stage                  | Physics                                                                    | Key result                                                                                  |
| ---------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| 1. Vacuum              | Gravity only                                                               | Own RK4 reproduces the exact range to ~1e-12 m; maximum at 45°                              |
| 2. Constant drag       | Drag ∝ ρ C_D A V², steel sphere                                            | Range drops to 38 % of vacuum; best elevation 37.9°; exact terminal velocity 94.4 m/s       |
| 3. Mach-dependent drag | G7 drag function, 155 mm shell at Mach 2.35                                | A constant subsonic C_D overestimates range by 55 %                                         |
| 4. Standard atmosphere | ISA (1976), 0–85 km                                                        | Steep shots into thin air fly about 3× farther at 1700 m/s; best elevation rises to ~56°    |
| 5. Extensions          | Wind, Coriolis (Raufoss, 60.7° N), rocket assist, base bleed, fire control | 10 m/s cross wind: 379 m drift; Coriolis: 70–100 m to the right; rocket assist: +24 % range |

## Verification

The checks from the project plan are automated in `tests/test_checks.py`:

- vacuum range against `v0² sin 2θ / g` (own RK4 and SciPy)
- fall from rest against the exact `v_t tanh(g t / v_t)`
- same ballistic coefficient `m/(C_D A)` gives the same trajectory
- RK4 shows fourth-order convergence (observed order 4.02)
- ISA temperature and pressure against the standard tables
- G7 interpolation and the direction of the Coriolis drift

![RK4 convergence](figures/s2_rk4_convergence.png)

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py        # all stages: figures/ and results/ (about 10 s)
.venv/bin/python -m pytest         # 11 verification tests
cd report && latexmk -pdf ballistics_report.tex
```

A single stage runs with `python -m stages.stage3_mach`, for example.

## Structure

```
ballistics/     model (equations of motion), atmosphere (ISA), drag (G7), own RK4 integrator
stages/         one script per stage; each saves figures and results
tests/          verification checks
figures/        generated plots (PDF + PNG)
results/        results.json and values.tex (numbers used in the report)
report/         LaTeX report; every number comes from results/values.tex
```

## Model limitations

Point mass, so no spin drift or yaw. The G7 drag curve with form factor 1 stands in for a real shell. Flat Earth with constant g, except for the Coriolis term. The rocket-assist and base-bleed parameters are illustrative assumptions, not product data.

## Background

Main reference: R. L. McCoy, _Modern Exterior Ballistics_.
