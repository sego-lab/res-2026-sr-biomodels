# Clot study: the published TEG model and alternative models found by symbolic regression

The study takes a published model of clot-strength development in plasma and the authors' own
records of ten donors, and asks two things.

- **Part 1, the published model.** Does the published model, integrated from the published
  per-donor parameters, reproduce the records; are those parameters recovered by fitting the
  records de novo; and does PySR recover the published equation from the data?
- **Part 2, alternative models.** Which structurally different ordinary differential equations,
  found by PySR from the same records, describe the records about as well as the published model
  does, with their coefficients fitted per donor as the published model's are; which of them hold
  across donors; and what published experimental evidence supports or contradicts the mechanisms
  they assert?

**Results in brief.**

- *Part 1.* With the published parameters the model reproduces all ten records (R-squared 0.998294
  to 0.999899 under this study's conventions; 0.997607 to 0.998948 under the authors' evaluation),
  and fitting the records de novo returns k1 and k2 within 1.5 per cent of the published values and
  k3 within 13 per cent. Given a thrombin column delayed by a scanned delay, PySR returns exactly the
  published equation from the model's own output on 10 of 10 donors (9 of 10 at the TEG resolution),
  and from the measured records on 3 of 10.
- *Part 2.* 200 PySR runs returned 464 distinct structures. Refitted per donor, 250 hold across
  donors (about as accurate as the published model on at least 6 of 10) and 225 on all ten: the
  records do not determine the mechanism. Three structures with three coefficients per donor, as
  many as the published model's parameters, hold on all ten: v' = c0 v + c1 y + c2 y v,
  v' = c0 + c1 v + c2 y v and v' = c0 + c1 v + c2 y^2 v (R-squared 0.988747 to 0.999818 against
  0.998294 to 0.999899 for the published model). All three assert self-accelerating clot stiffening
  that the clot already formed shuts off, with no delay and no thrombin input, and keep the same
  coefficient signs on every donor; they also reproduce the published model's own output
  (R-squared 0.9919 or more). Structures with thrombin terms hold as well, but for 168 of 187 the
  same structure without them holds too, and none of the 19 that need thrombin keeps one sign on
  its coefficients across donors.
- *Literature.* Every element of the three candidates has supporting published reports: thrombin
  feedback activation of factors V, VIII and XI; fibrin-accelerated factor XIII activation and
  fibrinopeptide B release; continued fibrin formation by clot-bound thrombin; thrombin
  sequestration by fibrin and fibrinogen-limited clot strength; lag phases produced by fibrin
  assembly kinetics. The reading is contested on one element, that stiffening after initiation does
  not follow the thrombin time course, which these records cannot decide.
- *Figure.* `uv run figures/mpl/make_figures.py --only clot` draws each donor's record, the
  published model and the three candidates refitted to that donor (`figures/mpl/out/clot_donor_fits`).

## Data

Ghetmiri DE, Venturi AJ, Cohen MJ, Menezes AA. Quick model-based viscoelastic clot strength
predictions from blood protein concentrations for cybermedical coagulation control. *Nat Commun*
2024;15:314. [doi:10.1038/s41467-023-44231-w](https://doi.org/10.1038/s41467-023-44231-w), PMID
38182562. Data from the authors' repository
<https://github.com/SYBORGS-Lab/Viscoelastic-Clot-Model> at commit
`ae94fddcc718e7e3e67a0148eefe66df09ddfe29` (2023-09-30, the repository head when retrieved on
2026-10-15). Licence stated in the repository README: "©Copyright 2023 University of Florida
Research Foundation, Inc. All Commercial Rights Reserved." The workbook is kept unmodified in
`data/source/` for research use.

`Dataset7.xlsx` holds ten normal-donor plasma samples, written by `scripts/fetch_data.py` as one CSV
per sheet (cell by cell, no header promoted, numbers as stored):

| Sheet | Content |
| --- | --- |
| `CATData` | time (min), 179 samples from 2/3 to 60 min at 1/3 min; the calibrated automated thrombogram (CAT) thrombin curve u (nM) of donors 1 to 10 |
| `TEGData` | the same times; TEG amplitude y (mm) of donors 1 to 10. Every value is a multiple of 1/64 mm; the first sample is 0.25 mm for every donor |
| `Fits` | one row per donor: k1, k2, k3 (columns 1 to 3); column 4 equals -1/k3 for all ten donors, which fixes the column order; column 5 is read by no published script and is not used |
| `Factor` | seven protein concentrations per donor; not used |

The publication's script `TEG_Plasma_model_Validation5normal.m` builds, per donor,
`tf(k1, [k3 1 0], 'InputDelay', k2)`, that is k3 y'' + y' = k1 u(t - k2): an input delay k2, a
first-order lag k3 and an integrator, with u linear in the drive and no dependence of the rate on y.

## Environment

The analysis scripts need Python 3.11 with the packages pinned in `requirements.txt` (PySR 1.5.10,
numpy 2.4.6, scipy 1.17.1, sympy 1.14.0). PySR runs SymbolicRegression.jl 1.11.3 through
juliacall/PythonCall 0.9.26 on Julia 1.12.6. From the archive root:

```bash
uv venv --python 3.11 .venv-clot
uv pip install --python .venv-clot/bin/python -r hypotheses/clot/requirements.txt
.venv-clot/bin/python -c "import pysr"       # first import installs Julia and the Julia packages
```

On first import juliapkg installs the newest Julia that PySR 1.5.10 accepts; to use Julia 1.12.6, as
the stored runs did, point `PYTHON_JULIAPKG_EXE` at a Julia 1.12.6 executable before the first
import. `JULIA_DEPOT_PATH` selects where Julia packages are installed (default `~/.julia`). The
figure is drawn with the archive's figure environment (`pyproject.toml`, `uv run`), not this one.

## Commands

From the archive root, with `<py>` the interpreter above. Wall-clock times are those of the stored
run on a 10-core arm64 Mac; step 2 ran while the PySR arms occupied 5 cores.

| Step | Command | Writes | Time |
| --- | --- | --- | --- |
| 1 | `python hypotheses/clot/scripts/fetch_data.py` | `data/source/` (workbook, CSVs, `MANIFEST.json`) | < 1 min |
| 2 | `<py> hypotheses/clot/scripts/published_model.py` | `data/published_model.json` | 11 min |
| 3 | `<py> hypotheses/clot/scripts/run_pysr.py discovery --seeds 20 --workers 5` | `data/pysr_discovery.json`, 200 runs | 3 min |
| 4 | `<py> hypotheses/clot/scripts/run_pysr.py delay --workers 5` | `data/pysr_delay.json`, 750 runs | 9 min |
| 5 | `<py> hypotheses/clot/scripts/delay_recovery.py` | `data/delay_recovery.json` | 5 min |
| 6 | `<py> hypotheses/clot/scripts/structures.py` | `data/structures.json` | 13 s |
| 7 | `<py> hypotheses/clot/scripts/refit.py --workers 8` | `data/refits.json` | 58 min |
| 8 | `<py> hypotheses/clot/scripts/summarize.py` | `data/summary.json`, `data/donor_fits.json` | 5 s |
| 9 | `<py> hypotheses/clot/scripts/write_literature.py` | `data/literature.json` | < 1 min |
| 10 | `uv run figures/mpl/make_figures.py --only clot` | `figures/mpl/out/clot_donor_fits.{png,svg}` | < 1 min |

`fetch_data.py` uses the standard library only and accepts `--from-file` to convert a local copy
of the workbook after checking its sha256. `run_pysr.py` appends each run to
`data/.work-<arm>/worker-<k>.jsonl` and resumes an interrupted arm from there; the work directory
is removed once the arm is merged. The stored `refits.json` was written in three invocations,
`refit.py` (first two passes, 44 min), `refit.py --reuse` (nested pass, 12 min) and
`refit.py --reductions-only` (2 min); a single `refit.py` run performs all three. Every PySR run is
serial and uses PySR's deterministic mode with `random_state` set, and repeats exactly: a run
re-executed in a new process returned an identical front (`discovery-d07-s05`, 14 members). The
refits are deterministic except for the starts that stop at the 20 s time budget (counted in
`refits.json`), whose result depends on the machine's speed.

## Methods

### Conventions shared by every model

Every model is written y' = v, v' = f(y, v, u(t)) and integrated from the first sample,
t0 = 2/3 min, with y(t0) = 0.25 mm (the first measured amplitude of every donor) and v(t0) = 0, over
the donor's own CAT curve. u is interpolated linearly between samples and is 0 before t0, so a
delayed input u(t - tau) is 0 for t < t0 + tau. Integration: LSODA (scipy `odeint`), step at most
1/3 min, rtol = atol = 1e-8 for every reported trajectory. A model's fit to a donor is
R-squared = 1 - SSE/SST over the 179 samples of the donor's TEG record.

**About as accurate as the published model** (adequate on a donor): R-squared at least the
published model's R-squared on that donor, under the same conventions, minus 0.05. **Holds across
donors**: adequate on at least 6 of the 10 donors with its coefficients fitted to each donor's
record separately, which is the freedom the published model has (k1, k2, k3 per donor). N is the
number of donors on which a structure is adequate.

### Part 1: the published model

1. `published_model.py` integrates the published k1, k2, k3 under two conventions: *authors*, as the
   publication's script evaluates the model (lsim of the delayed transfer function on
   T = linspace(0, 60, 179) from the zero state, with the CAT samples placed on T and the result
   compared index by index with the TEG samples, `RSquaredValue.m`); and *common*, the conventions
   above, used for every comparison in this study.
2. It re-estimates k1, k2, k3 de novo under each convention by least squares on the trajectory.
   The output is linear in k1, so k1 is solved in closed form on a grid of k2 (0 to 30 min, step
   0.25 min) by k3 (60 values from 0.5 to 30 min, log-spaced); the three are then refined together
   from the best grid point. No published value is used as a start.
3. PySR has no delay operator. The delay arm of `run_pysr.py` therefore gives the search a thrombin
   column shifted by tau = 0, 1, ..., 24 min, one run per delay, on three records per donor: the
   published model's own output (*synthetic*), the same rounded to the TEG resolution of 1/64 mm
   (*synthetic_q*), and the measured record. `delay_recovery.py` asks, for each record, at which
   delays the front contains exactly the published structure, v' = c1 u(t - tau) + c2 v
   (c1 = k1/k3, c2 = -1/k3); takes the delay where that member has the lowest loss (tau*); converts
   its coefficients to k1, k3; and refines k1, k2, k3 from there by least squares on the trajectory.

### Part 2: alternative models

1. **Discovery** (`run_pysr.py discovery`). For each donor, v is the central-difference estimate of
   dy/dt (numpy `gradient`, second order, one-sided at the ends) and the target is the
   central-difference estimate of dv/dt; the features are y, v and the measured thrombin curve u.
   y' = v holds by construction of v and is not searched. PySR settings for every run: binary
   operators + - *, no unary operators, maxsize 30, 31 populations, parsimony 0, 20 iterations, and
   PySR 1.5.10 defaults otherwise (population size 27, 380 cycles per iteration, float32, BFGS
   constant optimisation); serial and deterministic, `random_state` = seed. 20 seeds per donor,
   200 runs. The whole Pareto front of each run is kept.
2. **Structures** (`structures.py`). Each front member is expanded into a polynomial in y, v, u
   (exact, since the operators are + - *). Its term structure is its set of monomials, and
   structures are deduplicated across runs. Each member is also integrated with its discovered
   coefficients on its own donor and scored (adequacy as discovered).
3. **Classes.** A monomial y^a v^b u^d of v' belongs to one of six term families, and a structure's
   class is the set of families it contains:

   | Family | Monomials | Reading |
   | --- | --- | --- |
   | constant | 1 | constant acceleration independent of the clot and of thrombin: growth can start from rest |
   | rate | v, v^2, ... | dependence on the current stiffening rate: + v self-acceleration, - v first-order relaxation (the published lag) |
   | amplitude | y, y^2, ... | dependence on the amount of clot already formed |
   | amplitude*rate | y v, y v^2, y^2 v, ... | the clot already formed changes the rate dependence; - y v: growth shut off by the clot itself |
   | thrombin | u, u^2, ... | direct drive by the measured thrombin curve (the published model's drive, there delayed) |
   | thrombin*state | u v, u y, ... | thrombin modulating the state-dependent terms |

   A structure whose every term carries v is *inert*: v = 0 is invariant, so a record that starts
   at rest stays at y = 0.25 mm for every coefficient set.
4. **Per-donor refit** (`refit.py`). Every structure is refitted to every donor's record by least
   squares on the integrated trajectory (Levenberg-Marquardt, Jacobian from forward sensitivities,
   at most 200 evaluations and 20 s per start), from the derivative fit (linear least squares of the
   donor's estimated acceleration on the monomials), from the discovered coefficients, and, for
   donors still below the bar, from the best donor's refitted coefficients. A third pass restarts a
   structure from the solution of any sub-structure that fits a donor better, with zeros for the
   extra terms (kept if the optimiser ends lower): a structure can always reproduce its own
   sub-structures, so this pass removes local-optimum failures. Inert structures are scored without
   fitting. Last, every holding structure that carries thrombin terms is compared with the same
   structure without them, refitted the same way where PySR did not return it.
5. **Summary** (`summarize.py`). The holding set is described by its minimal members (holding
   structures with no holding sub-structure) and by whether a structure keeps the sign of every
   coefficient on all donors where it is adequate, which is required for it to assert one mechanism
   on every donor. Counts are also given at the stricter margin 0.01. The candidates are the
   structures with the largest N that have the fewest terms, ordered by mean R-squared. For each
   candidate: coefficient signs, the conditioning of its estimate on each donor, and its fit to
   each donor's synthetic record (whether it reproduces the published model's own output).
6. **Literature** (`write_literature.py`). The terms of each candidate are read as mechanisms
   (elements E1 to E8 below), and PubMed was searched for reports supporting or contradicting each
   element.

## Results

### Part 1: the published model

**The published model is reproduced.** With the published k1, k2, k3 the model gives R-squared
0.997607 to 0.998948 under the authors' evaluation and 0.998294 to 0.999899 under the common
conventions (`data/published_model.json`). Least squares from a grid start returns k1 within
-0.79 to +1.12 per cent and k2 within -0.17 to +0.15 min of the published values, and k3 within
-3.9 to +12.9 per cent (common conventions; under the authors' evaluation -1.26 to +0.37 per cent,
-0.08 to +0.23 min and +0.1 to +16.2 per cent), with R-squared at most 0.0002 above that of the
published parameters (0.0010 under the authors' evaluation). The published parameters are
therefore near-optimal least-squares fits; k3 is the least constrained of the three.

| Donor | k1 | k2 (min) | k3 (min) | R² authors | R² common | k1 | k2 (min) | k3 (min) | R² common |
| -: | -: | -: | -: | -: | -: | -: | -: | -: | -: |
| | **published** | | | | | **re-estimated** | | | |
| 1 | 0.035647 | 19.421 | 8.452 | 0.998948 | 0.999899 | 0.035485 | 19.491 | 8.406 | 0.999954 |
| 2 | 0.031948 | 15.420 | 2.842 | 0.998227 | 0.998715 | 0.032306 | 15.250 | 3.208 | 0.998910 |
| 3 | 0.027077 | 10.152 | 8.446 | 0.998910 | 0.999633 | 0.026939 | 10.244 | 8.379 | 0.999716 |
| 4 | 0.030989 | 17.107 | 8.702 | 0.998206 | 0.998994 | 0.030834 | 17.199 | 8.672 | 0.999094 |
| 5 | 0.039905 | 19.880 | 9.736 | 0.997958 | 0.999101 | 0.039612 | 19.985 | 9.618 | 0.999194 |
| 6 | 0.042473 | 8.595 | 2.962 | 0.998574 | 0.999187 | 0.042263 | 8.724 | 2.846 | 0.999268 |
| 7 | 0.033952 | 10.536 | 3.112 | 0.997607 | 0.998294 | 0.033816 | 10.539 | 3.158 | 0.998374 |
| 8 | 0.031205 | 8.992 | 2.716 | 0.998041 | 0.998644 | 0.031084 | 9.028 | 2.698 | 0.998701 |
| 9 | 0.027113 | 11.177 | 5.004 | 0.998856 | 0.999393 | 0.026897 | 11.322 | 4.902 | 0.999589 |
| 10 | 0.028550 | 16.274 | 4.039 | 0.998799 | 0.999607 | 0.028347 | 16.407 | 3.944 | 0.999739 |

**PySR recovers the published structure from the model's own output, not from the measured
records.** Given the thrombin column shifted by a scanned delay (`data/delay_recovery.json`):

| Record | Front holds exactly v' = c1 u(t - tau) + c2 v, with k3 = -1/c2 > 0 | Its rank by PySR score at tau* | abs(tau* - k2) | k1, k2, k3 refined from it, largest deviation from published |
| --- | --- | --- | --- | --- |
| synthetic (published model's output) | 10 of 10 donors | 1st on all 10 | 0.01 to 0.58 min | below 0.001 per cent |
| synthetic, rounded to 1/64 mm | 9 of 10 (not donor 7) | 1st on 8, 7th on 1 | 0.01 to 0.58 min | 0.041 per cent |
| measured | 3 of 10 (donors 1, 3, 9) | 1st on 1, 2nd on 2 | 0.18 to 0.85 min | 1.32 per cent |

On the measured records the published structure appears with a positive time constant on three
donors only, and on those it refines to within 1.32 per cent of the published k1, k2, k3. On
donors 4, 8 and 10 it appears with c2 > 0 (a growing, not relaxing, rate; no valid k3), and on
donors 2, 5, 6 and 7 it is not on the front at any delay. Rounding to the TEG resolution alone
loses it on one donor of ten. The measured records depart from the published model's trajectory
by 0.26 to 1.15 mm RMS (largest single departure 0.76 to 2.88 mm), 16 to 74 times the 1/64 mm
resolution; the three donors where the structure is recovered are three of the four with the
smallest departures (0.26, 0.44 and 0.37 mm RMS; donor 10, at 0.34 mm, is the exception).
Differentiated twice, these departures dominate the acceleration the search fits, and on seven
donors other structures fit it better than the published one.

**A delay-free structure reproduces the delayed model's output.** At tau = 0 (no delay), front
members refitted to the synthetic records reach R-squared 0.9996 to 1.0000 on six of ten donors
(donors 1 to 5 and 10, e.g. `1 + v + y + v**2 + y*v`); on donors 6 to 9 the tau = 0 fronts held
no structure that leaves rest and refits above 0.75. Part 2 tests this directly for the candidate
structures.

### Part 2: alternative models

**Discovery.** The 200 runs (10 donors by 20 seeds, median 3.5 s per run) returned 2348 front
members and 464 distinct term structures in 26 classes; 209 structures are inert and 344 carry
the thrombin column (`data/structures.json`). Integrated with the coefficients PySR fitted to the
estimated acceleration, 17 structures (6 classes) reach the published accuracy on their own donor,
on donors 1, 2, 9 and 10 only.

**Refitted per donor, nearly every structure that can leave rest holds** (`data/refits.json`,
`data/summary.json`). Of the 255 structures that are not inert, 250 hold across donors and 225 are
adequate on all ten (donor count N: 211 structures at 0, 1 at 1, 2 at 5, 1 at 6, 7 at 7, 5 at 8,
12 at 9, 225 at 10). At the stricter margin of 0.01, 236 hold and 197 reach all ten. Adequacy as
discovered does not predict this: the 17 structures adequate as discovered have mean N 10.0, the
other non-inert structures 9.6. Each donor's record is described about as well as by the published
model by 235 to 252 structures in 16 to 19 classes. These records do not determine the mechanism.

**References.** The published structure without its delay, v' = c1 u + c2 v, refitted per donor,
holds on no donor (R-squared 0.900 to 0.942). With a constant added, v' = c0 + c1 u + c2 v, it
reaches the 0.05 bar on 7 donors (R-squared 0.945 to 0.979) and the 0.01 bar on none: the 0.05
margin admits coarse models, which is why counts at 0.01 are reported alongside. The candidates
below are within 0.0103 of the published R-squared on every donor.

**Minimal holding structures.** A structure that contains a holding structure holds as well (with
the extra coefficients at zero; the refit's nested pass makes this exact, 4 structure-donor pairs
excepted, none of which changes adequacy), so the holding set is described by its minimal members:
holding structures with no holding sub-structure. Every holding structure contains at least one of
these 20:

| Structure | v' terms | N (0.05) | N (0.01) | Thrombin | Same signs on all donors | Holding structures containing it |
| --- | --- | -: | -: | --- | --- | -: |
| S0014 | `1 + v + y**2*v` | 10 | 9 | no | yes | 44 |
| S0015 | `1 + v + y*v` | 10 | 10 | no | yes | 143 |
| S0023 | `v + y + y*v` | 10 | 10 | no | yes | 81 |
| S0066 | `1 + v**2 + y*v + v**3` | 10 | 10 | no | yes | 26 |
| S0016 | `1 + v + y*v**2` | 7 | 3 | no | yes | 81 |
| S0024 | `v + y + y*v**2` | 7 | 3 | no | yes | 70 |
| S0068 | `1 + v*u + y**2*v + y*v**3*u` | 10 | 9 | yes | no | 2 |
| S0069 | `1 + v*u + y**2*v + y*v*u` | 10 | 10 | yes | no | 18 |
| S0073 | `v + u + y*v + y*u` | 10 | 9 | yes | no | 12 |
| S0052 | `1 + v + v**2 + v*u` | 9 | 6 | yes | no | 36 |
| S0168 | `1 + y*v + y**2*v + v*u**2 + y*v**2*u` | 9 | 9 | yes | no | 3 |
| S0306 | `y + u + y*v + v*u + y*u + y*v*u` | 9 | 7 | yes | no | 5 |
| S0318 | `1 + v + v*u + y**2*v**2 + y**3*v + y**2*v**2*u + y**3*v*u` | 9 | 9 | yes | no | 1 |
| S0305 | `y + u + y*v + v*u + y**2*u + y**2*v*u` | 8 | 6 | yes | no | 1 |
| S0334 | `1 + y*v**2 + v**2*u + v**4 + y*v**3 + v**3*u + v**5` | 8 | 7 | yes | no | 0 |
| S0385 | `v + v**2 + y*v + v*u + y*u + v**2*u + y*v*u + y**2*u` | 8 | 6 | yes | no | 1 |
| S0271 | `1 + v**2 + v*u + y**2*v + y*v**2*u + y**2*v*u` | 7 | 6 | yes | no | 1 |
| S0422 | `y + u + v**2 + y*v + v*u + v**3 + y*v**2 + v**2*u + v**4` | 7 | 4 | yes | no | 1 |
| S0461 | `y + u + y*v + y**2 + v*u + y*v**2 + y**2*v + v**2*u + y*v*u + y**2*v**2 + y**3*v + y*v**2*u + y**3*v**2` | 7 | 6 | yes | no | 0 |
| S0017 | `1 + y*v + v*u` | 6 | 3 | yes | no | 88 |

The six thrombin-free minimal structures share one design: a seed (a constant, or a positive term
in y), self-acceleration (a positive term in v or v^2) and a shut-off by the clot already formed (a
negative term in y v, y^2 v or y v^2). Each keeps the same coefficient signs on every donor, so each
asserts one mechanism on all ten. None of the 14 minimal structures carrying thrombin does.

**The candidates.** The structures with N = 10 and the fewest terms have three terms, as many
coefficients per donor as the published model has parameters (`summary.json -> alternatives ->
candidates`; drawn in `figures/mpl/out/clot_donor_fits.png`):

| Structure | v' | R-squared, 10 donors | Largest shortfall from published | N (0.01) | Signs | Plateau / final amplitude | Condition number |
| --- | --- | --- | -: | -: | --- | --- | --- |
| S0023 | c0 v + c1 y + c2 y v | 0.995838 to 0.999818 | 0.0038 | 10 | +, +, - | 0.78 to 0.97 | 26 to 79 |
| S0015 | c0 + c1 v + c2 y v | 0.993230 to 0.999255 | 0.0058 | 10 | +, +, - | 0.95 to 1.00 | 47 to 113 |
| S0014 | c0 + c1 v + c2 y^2 v | 0.988747 to 0.998270 | 0.0102 | 9 | +, +, - | 0.92 to 0.98 | 19 to 48 |

S0023 fits donors 2, 5 and 7 better than the published model does, and S0015 donors 2 and 7. In
each, v' integrates once to a logistic law for y with a slow drift; for S0015,
v = c0 (t - t0) + c1 (y - y0) + (c2/2)(y^2 - y0^2). The plateau column is the amplitude at which
self-acceleration and shut-off balance in that law (-2 c0/c2 for S0023, -2 c1/c2 for S0015,
(-3 c1/c2)^(1/2) for S0014) divided by the donor's final measured amplitude: the shut-off
coefficient is set by where each donor's clot stops, the acceleration coefficient by how fast it
gets there, and the 8.6 to 19.9 min offset that the published model produces with a delay is the
lag phase of self-accelerating growth. Per-donor coefficients:

| Donor | S0023 c(v) | c(y) | c(y*v) | R² | S0015 c(1) | c(v) | c(y*v) | R² | S0014 c(1) | c(v) | c(y**2*v) | R² | R² published |
| -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: |
| 1 | 0.2805 | 0.001803 | -0.01049 | 0.997753 | 0.0006109 | 0.2691 | -0.009114 | 0.996148 | 0.002618 | 0.1827 | -0.0001633 | 0.992563 | 0.999899 |
| 2 | 0.387 | 0.001136 | -0.01132 | 0.999818 | 0.0005021 | 0.3598 | -0.009982 | 0.999255 | 0.002842 | 0.2456 | -0.000145 | 0.998029 | 0.998715 |
| 3 | 0.3586 | 0.004305 | -0.0165 | 0.995838 | 0.008592 | 0.2273 | -0.008526 | 0.997836 | 0.01966 | 0.1382 | -0.0001566 | 0.995726 | 0.999633 |
| 4 | 0.2527 | 0.002336 | -0.01317 | 0.996015 | 0.000754 | 0.2436 | -0.01106 | 0.993230 | 0.002734 | 0.1631 | -0.0002645 | 0.988747 | 0.998994 |
| 5 | 0.2621 | 0.001692 | -0.01197 | 0.999149 | 0.000625 | 0.2481 | -0.01025 | 0.998367 | 0.0024 | 0.1679 | -0.000225 | 0.995706 | 0.999101 |
| 6 | 0.5242 | 0.002138 | -0.02137 | 0.998434 | 0.003489 | 0.392 | -0.0147 | 0.998623 | 0.01218 | 0.2565 | -0.0002803 | 0.996986 | 0.999187 |
| 7 | 0.4934 | 0.001484 | -0.02098 | 0.999418 | 0.001265 | 0.4158 | -0.01663 | 0.999178 | 0.005466 | 0.2804 | -0.000345 | 0.998270 | 0.998294 |
| 8 | 0.5677 | 0.001855 | -0.01879 | 0.997813 | 0.001538 | 0.4807 | -0.01485 | 0.995891 | 0.007711 | 0.3222 | -0.0002359 | 0.993268 | 0.998644 |
| 9 | 0.3495 | 0.001945 | -0.02283 | 0.998897 | 0.001173 | 0.3004 | -0.01774 | 0.997504 | 0.004032 | 0.1982 | -0.000539 | 0.994999 | 0.999393 |
| 10 | 0.3237 | 0.000658 | -0.01737 | 0.999360 | 0.0002018 | 0.3153 | -0.01637 | 0.999093 | 0.00114 | 0.2142 | -0.0004459 | 0.997160 | 0.999607 |

Units: v' in mm/min^2, so c(1) in mm/min^2, c(v) in 1/min, c(y) in 1/min^2, c(y*v) in 1/(mm min) and
c(y**2*v) in 1/(mm^2 min).

**Identifiability.** 179 samples for three coefficients (59.7 per coefficient). The condition
number of each donor's trajectory sensitivities, scaled by the coefficient magnitudes, is 19 to 113;
the coefficients are strongly correlated (largest absolute correlation 0.81 to 0.99) but determined.
The records cannot separate the candidates from one another or from the published model: refitted
to the published model's own output (the synthetic records of part 1), S0023, S0015 and S0014
reach R-squared 0.9959 to 0.9990, 0.9957 to 0.9987 and 0.9919 to 0.9969 on every donor. A TEG record
alone, even noise-free, does not distinguish a delayed linear drive by thrombin from delay-free,
self-accelerating, self-limited growth.

**Thrombin.** 187 of the 250 holding structures carry thrombin terms. For 168 of them the same
structure without its thrombin terms holds as well (`refits.json -> structures` where it was
discovered, `-> reductions` where it was not); over these 168, the largest gain in R-squared that
the thrombin terms bring on any donor has a median of 0.0039. 19 need thrombin: without it 17 fail
and 2 cannot leave rest (thrombin seeds the growth, as in `v + u + y*v + y*u`). In none of the 19
do all coefficients keep one sign across donors, and in 18 the thrombin coefficients themselves
change sign between donors. Over all 187, the thrombin coefficients keep one sign in 6, each
through a single term (v^2 u^2, y v^2 u^2 or y v^3 u^2).
Structures that read the thrombin curve fit the records, but they do not assert one thrombin
mechanism across donors.

**What would separate them.** A perturbation of thrombin in the same donor's plasma after
initiation (an inhibitor or added thrombin at several times), which separates structures that read
u from those that do not; a measurement of the fibrin formation rate independent of TEG amplitude,
so that v is not a numerical derivative; and graded fibrinogen, which the shut-off coefficient of
the candidates should follow.

## Literature evidence

`data/literature.json`, from PubMed (records and abstracts retrieved 2026-10-15; quotations are
verbatim from the abstracts). Each candidate's terms are read as mechanism elements:

| Element | Claim | Supporting | Contradicting (C) or qualifying (Q) |
| --- | --- | --- | --- |
| E1 | growth starts from rest at a slow, nearly constant rate (constant term) | Brummel 2002; Mann 2003 | none found |
| E2 | the stiffening rate accelerates itself (+ v) | Gailani 1991; Mann 2003; Greenberg 1985; Ruf 1988 | Ryan 1999 (Q); Zhu 2016 (Q) |
| E3 | the clot already formed drives further fibrin formation (+ y) | Weitz 1990 | Crossen 2023 (Q) |
| E4 | the clot already formed shuts its growth off (- y v, - y^2 v) | de Bosch 2002; Mosesson 2003; Stief 2007; Zhu 2016; Naski 1991; Glidden 2000 | Kelchtermans 2016 (C) |
| E5 | no transport delay: the offset is a lag phase of assembly | Weisel 1992; Mann 2003 | none found |
| E6 | the trajectory does not follow the measured thrombin time course | Mann 2003; Brummel 2002; Schmidt 2019 | Wolberg 2005 (C); Wolberg 2007 (C); Ryan 1999 (C); Ghetmiri 2024 (C) |
| E7 | thrombin modulates the growth rate (thrombin*state terms) | Wolberg 2007; Greenberg 1985 | none found |
| E8 | thrombin drives the growth directly (the published model's drive) | Ghetmiri 2024; Naski 1991 | Mann 2003 (Q) |

- **S0023, v' = c0 v + c1 y + c2 y v** (E2, E3, E4, E5, E6). Self-acceleration is supported by
  thrombin's feedback activation of factor XI and of factors V and VIII, and by fibrin polymers
  accelerating their own processing (a sixfold faster thrombin activation of factor XIII; faster
  fibrinopeptide B release from fibrin oligomers). Growth in proportion to the clot formed is
  supported by clot-bound thrombin, which keeps releasing fibrinopeptide A from plasma fibrinogen
  while fluid-phase thrombin's release plateaus within minutes. The shut-off is supported by fibrin
  sequestering thrombin and lowering thrombin generation in plasma by 29 to 67 per cent, capturing
  more than 85 per cent of thrombin in whole-blood clots, and by fibrin mass and clot strength
  following fibrinogen rather than thrombin; one study under shear flow found the opposite
  direction (more fibrinogen, more thrombin generation).
- **S0015, v' = c0 + c1 v + c2 y v** (E1, E2, E4, E5, E6). As S0023, with the seed supported by the
  initiation phase, in which thrombin forms at about 0.93 nM/min and its substrates are activated
  below 2 nM thrombin before the propagation phase.
- **S0014, v' = c0 + c1 v + c2 y^2 v** (E1, E2, E4, E5, E6). As S0015; no report found
  distinguishes a shut-off linear in the amount of clot from one quadratic in it.
- **Common to all three.** The absence of a transport delay is supported by fibrin-assembly
  kinetics, in which the turbidity lag arises because oligomers must reach a minimum length before
  they aggregate, and by clotting occurring at the onset of thrombin's propagation phase. The
  absence of the thrombin curve is contested: most thrombin forms after clotting (96 per cent; more
  than 95 per cent), and in warfarin-treated patients reduced thrombin generation lengthened
  clotting time while clot strength and formation kinetics were only weakly affected; but lower
  thrombin generation in factor IX deficiency slowed fibrin polymerisation, the thrombin
  concentration at gelation sets fibrin structure and clot rigidity, and the published model fits
  the same records with thrombin as its only drive. Fitted per donor, a candidate absorbs the
  donor's thrombin level into its coefficients; what it asserts is that the time course of the
  thrombin curve is not needed to describe the stiffening, which these records cannot decide.

Every element of the three candidates has at least one supporting report; E4 has one contradicting
report and E6 is contested. No report establishes the functional forms (terms linear
in v, y v or y^2 v); the reports establish the processes. The published structure excludes these
feedbacks (its rate does not depend on the clot already formed) and represents the assembly lag as
a fixed delay; its authors describe the model as phenomenological and control-oriented.

References (PMID; DOI where PubMed lists one):

- Brummel KE, Paradis SG, Butenas S, Mann KG. Thrombin functions during tissue factor-induced blood
  coagulation. Blood 2002;100:148-152. PMID 12070020, doi:10.1182/blood.v100.1.148
- Crossen J, Shankar KN, Diamond SL. Investigating thrombin-loaded fibrin in whole blood clot
  microfluidic assay via fluorogenic peptide. Biophys J 2023;122:697-712. PMID 36635963,
  doi:10.1016/j.bpj.2023.01.008
- de Bosch NB, Mosesson MW, Ruiz-Saez A, Echenagucia M, Rodriguez-Lemoin A. Inhibition of thrombin
  generation in plasma by fibrin formation (Antithrombin I). Thromb Haemost 2002;88:253-258. PMID
  12195697
- Gailani D, Broze GJ. Factor XI activation in a revised model of blood coagulation. Science
  1991;253:909-912. PMID 1652157, doi:10.1126/science.1652157
- Ghetmiri DE, Venturi AJ, Cohen MJ, Menezes AA. Quick model-based viscoelastic clot strength
  predictions from blood protein concentrations for cybermedical coagulation control. Nat Commun
  2024;15:314. PMID 38182562, doi:10.1038/s41467-023-44231-w
- Glidden PF, Malaska C, Herring SW. Thromboelastograph assay for measuring the mechanical strength
  of fibrin sealant clots. Clin Appl Thromb Hemost 2000;6:226-233. PMID 11030529,
  doi:10.1177/107602960000600408
- Greenberg CS, Miraglia CC. The effect of fibrin polymers on thrombin-catalyzed plasma factor XIIIa
  formation. Blood 1985;66:466-469. PMID 2861869
- Kelchtermans H, Pelkmans L, Bouwhuis A, et al. Simultaneous measurement of thrombin generation and
  fibrin formation in whole blood under flow conditions. Thromb Haemost 2016;116:134-145. PMID
  27074907, doi:10.1160/TH15-10-0801
- Mann KG, Brummel K, Butenas S. What is all that thrombin for? J Thromb Haemost 2003;1:1504-1514.
  PMID 12871286, doi:10.1046/j.1538-7836.2003.00298.x
- Mosesson MW. Antithrombin I. Inhibition of thrombin generation in plasma by fibrin formation.
  Thromb Haemost 2003;89:9-12. PMID 12540947
- Naski MC, Shafer JA. A kinetic model for the alpha-thrombin-catalyzed conversion of plasma levels
  of fibrinogen to fibrin in the presence of antithrombin III. J Biol Chem 1991;266:13003-13010.
  PMID 2071587
- Ruf W, Bender A, Lane DA, Preissner KT, Selmayr E, Muller-Berghaus G. Thrombin-induced
  fibrinopeptide B release from normal and variant fibrinogens: influence of inhibitors of fibrin
  polymerization. Biochim Biophys Acta 1988;965:169-175. PMID 3365451,
  doi:10.1016/0304-4165(88)90053-0
- Ryan EA, Mockros LF, Weisel JW, Lorand L. Structural origins of fibrin clot rheology. Biophys J
  1999;77:2813-2826. PMID 10545379, doi:10.1016/S0006-3495(99)77113-4
- Schmidt DE, Chaireti R, Bruzelius M, Holmstrom M, Antovic J, Agren A. Correlation of
  thromboelastography and thrombin generation assays in warfarin-treated patients. Thromb Res
  2019;178:34-40. PMID 30959280, doi:10.1016/j.thromres.2019.03.022
- Stief TW, Wieczerzak A, Renz H. Influence of coagulation factors on extrinsic thrombin
  generation. Blood Coagul Fibrinolysis 2007;18:105-112. PMID 17287625,
  doi:10.1097/MBC.0b013e32801010ce
- Weisel JW, Nagaswami C. Computer modeling of fibrin polymerization kinetics correlated with
  electron microscope and turbidity observations: clot structure and assembly are kinetically
  controlled. Biophys J 1992;63:111-128. PMID 1420861, doi:10.1016/S0006-3495(92)81594-1
- Weitz JI, Hudoba M, Massel D, Maraganore J, Hirsh J. Clot-bound thrombin is protected from
  inhibition by heparin-antithrombin III but is susceptible to inactivation by antithrombin
  III-independent inhibitors. J Clin Invest 1990;86:385-391. PMID 2384594, doi:10.1172/JCI114723
- Wolberg AS, Allen GA, Monroe DM, Hedner U, Roberts HR, Hoffman M. High dose factor VIIa improves
  clot structure and stability in a model of haemophilia B. Br J Haematol 2005;131:645-655. PMID
  16351642, doi:10.1111/j.1365-2141.2005.05820.x
- Wolberg AS. Thrombin generation and fibrin clot structure. Blood Rev 2007;21:131-142. PMID
  17208341, doi:10.1016/j.blre.2006.11.001
- Zhu S, Lu Y, Sinno T, Diamond SL. Dynamics of thrombin generation and flux from clots during
  whole human blood flow over collagen/tissue factor surfaces. J Biol Chem 2016;291:23027-23035.
  PMID 27605669, doi:10.1074/jbc.M116.754671

## Limitations

- **Description, not prediction.** Every model, the published one included, is fitted to each
  donor's record; N counts donors described, not donors predicted. Nothing was held out.
- **One thrombin curve per donor, never perturbed.** Structures that read thrombin and structures
  that ignore it cannot be separated by these records.
- **v is never measured.** The discovery fitted the second difference of the TEG record, so the
  pool of structures depends on it; the refit and the scores do not. Structures PySR did not
  return (other operators, other sizes, other seeds) were not tested.
- **N is a lower bound.** Local optimisation from at most four kinds of start per donor; 19 kept
  fits stopped at the 20 s budget, and 4 structure-donor pairs still score below a sub-structure
  (none changes adequacy).
- **Conventions.** Initial state, input interpolation and integration are this study's (Methods);
  under the authors' evaluation the published model scores 0.0005 to 0.0011 lower.
- **Literature.** PubMed abstracts were read, not full texts; the relation assigned to each report
  is this study's reading. Most reports concern purified proteins, whole blood or flow, not TEG of
  recalcified plasma, and none measures the functional form of a term.

## Files

```text
data/source/              Dataset7 workbook (unmodified) and one CSV per sheet; MANIFEST.json
data/published_model.json part 1: published and re-estimated k1, k2, k3, R-squared, trajectories
data/pysr_discovery.json  200 PySR runs on the measured records: settings, versions, fronts
data/pysr_delay.json      750 PySR runs with a delayed thrombin column (synthetic, rounded, measured)
data/delay_recovery.json  part 1: recovery of the published structure per record and donor
data/structures.json      464 distinct term structures, every occurrence and its score as discovered
data/refits.json          per-donor refits of every structure, the references and the reductions
data/summary.json         counts, holding and minimal structures, thrombin analysis, candidates
data/donor_fits.json      figure data: per donor the record, the published model and the candidates
data/literature.json      mechanism elements, PubMed records, assessment of each candidate
scripts/                  the code above, in the order of Commands; clot_common.py is shared
requirements.txt          Python packages of the PySR environment
```
