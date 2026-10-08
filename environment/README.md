# Environment

## Versions

| Component | Version |
|---|---|
| Python | 3.11 (archived fits: 3.11.15 and 3.11.16) |
| PySR | 2.3.0 |
| SymbolicRegression.jl | 2.4.1 |
| Julia | 1.13.0 |
| libroadrunner | 2.10.0 |
| python-libsbml | 5.21.1 |
| numpy / scipy / sympy | 2.4.6 / 1.17.1 / 1.14.0 |

`requirements.txt` pins every package of the environment that produced the archived outputs. Each
fit records its versions in `run_meta.json` (`versions`: python, numpy, pysr, julia,
SymbolicRegression_jl).

## Setup

From the archive root:

```bash
uv venv --python 3.11
uv pip install -r environment/requirements.txt
.venv/bin/python -c "import pysr; pysr.install()"
```

The last command installs Julia and the Julia packages that PySR uses (juliacall/juliapkg). Without
`uv`, `python3.11 -m venv .venv` followed by `.venv/bin/pip install -r environment/requirements.txt`
gives the same package set. All commands in this archive run from the archive root with
`.venv/bin/python`; project code runs as `.venv/bin/python -m srcontrol.<module>`.

## Process rules

- roadrunner (SBML simulation) and PySR (Julia through juliacall) cannot share a Python process:
  their JIT compilers conflict. Simulation and fitting run in separate processes and exchange data
  through files under `runs/`.
- With libroadrunner 2.10.0, using an integrator after its `RoadRunner` object has been freed
  ends the process with a segmentation fault; the simulation code keeps the `RoadRunner` object
  alive for as long as its integrator is used.
- The first PySR fit in a process compiles Julia code (minutes). `scripts/fit_unit.py` runs both
  fit groups of a unit in one process for this reason.
- `PYTHON_JULIACALL_THREADS` sets the number of Julia threads (`scripts/fit_unit.py --threads`).
  The archived fits ran with 30 threads (10 for the local fits listed in
  `scripts/fit-plans/local-fits.jsonl`). Long fits set `JULIA_NUM_GC_THREADS=1`.
- PySR is not bit-reproducible at a fixed `random_state`, and the search configuration
  (`runs/g4/configs/c13.json`) gives each equation a fixed 180 s budget, so a re-run fit differs
  from the archived fit; the difference depends on thread count and processor speed.
- Scoring, threshold calibration and the gap analysis use sympy, numpy and scipy only and do not
  import PySR or roadrunner.
