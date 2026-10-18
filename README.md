# res-2026-sr-biomodels

Archive of a 2026 study on the recovery of published ordinary differential equation (ODE)
right-hand sides from synthetic time-series data by symbolic regression (PySR), for ten models
from the BioModels database, together with follow-up analyses of the equations that were not
recovered, and a separate study of a published clot-strength model fitted to measured donor data
(`hypotheses/clot/`). The archive contains the input data, the output data, and the code and
metadata that produce the output data from the input data. The output data are stored as computed;
no step of the archive regenerates them unless the pipeline is re-run.

## Study summary

The study asks whether a configuration with far fewer measurement times than a reference
configuration with M = 1601 times recovers the deposited right-hand sides at a comparable rate.
Recovery is counted over 111 (sample, equation) pairs per configuration: 3 samples x 37 equations
of 10 models, of which 69 pairs are mass-action and 42 are saturating (a dynamic species appears
in a denominator of the deposited right-hand side). The criterion is that more than 75 per cent
of the mass-action pairs and more than 75 per cent of the saturating pairs are recovered.

The sequence of experiments is:

1. A full-window screen of 36 configurations: measurement-time count M in {11, 51, 101},
   replicate count N in {10, 50, 100}, initial-condition amplitude P = 25/d per cent,
   d in {1, 2, 5, 10}.
2. Early-window configurations that keep the reference time step and shorten the window to the
   first M in {51, 101, 201} times (m51-n80, m101-n40, m201-n20).
3. A weak-form (integral) regression target on the full window.
4. A second recovery test (V5lex: canonical-skeleton refit with lexicographic selection), applied
   to the stored fits, and the choice of m101-n40 as the control configuration.
5. Six one-at-a-time degradations of the control configuration: replicate count, amplitude,
   measurement-time count, measurement noise, observation window and central-difference step.
6. Replicate fits of the control configuration and a classification of lost pairs by V5lex
   outcome class.
7. A follow-up analysis of the 14 pairs the control configuration does not recover, with a case
   study of BIOMD0000001023 and a comparison with published experimental evidence.

A second, full-window study (`runs/perturb-e/`) keeps the full period [0, stop] and replaces the
central difference by finite-difference targets of order p on the sample's own times:

8. Candidate controls at M = 101 (N = 40) and M = 201 (N = 20) on [0, stop], orders p in {2, 4, 6, 8}
   screened without fits and the carried orders fitted; the M = 201, order-8 candidate fd8-m201
   (V5lex 60 / 37) adopted as the control. No M = 101 candidate reaches the saturating bar.
9. Six one-at-a-time perturbations of fd8-m201 (replicate count, amplitude, measurement-time count,
   measurement noise, observation window, estimator step) and replicate fits of the control.
10. A classification of the lost pairs by V5lex outcome class.
11. A literature evaluation of the 11 alternative equations selected for the 5 equations that
    fd8-m201 does not recover.

`docs/study.md` gives each experiment's design, data location and results. `docs/methods.md`
gives the methods. `docs/pipeline.md` gives the commands that produce each output.

The clot study (`hypotheses/clot/`) is separate from the sequence above. It takes the plasma model
of Ghetmiri et al. 2024 (Nat Commun 15:314), k3 y'' + y' = k1 u(t - k2) for TEG amplitude y driven
by the CAT thrombin curve u, and the authors' records of ten donors; reproduces the published
model and tests whether PySR recovers its structure; searches with PySR for structurally different
models that fit the records about as well, refits each to every donor, and compares the mechanisms
of those that hold across donors with published experimental evidence.
`hypotheses/clot/README.md` gives its design, environment, commands and results.

## Directory map

| Path | Content | Role |
|---|---|---|
| `data/` | Input model set: SBML files, `models.json` (species, deposited right-hand sides, kinetic class), `MANIFEST.json`, `verify_manifest.py` | input |
| `runs/perturb-c/models/` | Pinned SBML files for BIOMD0000001047 and BIOMD0000000900 and their manifest | input |
| `runs/g4/configs/c13.json` | PySR search configuration used for every fit | input (metadata) |
| `runs/perturb-c/control/` | Reference configuration with M = 1601 (`cd-p25-n10-m1601-no_t0_thin`): samples, fits, scores, thresholds; model set | reused output of the predecessor study |
| `runs/perturb-c/m/` | Predecessor full-window levels M = 11, 51, 101, 201, 401, 801; fits re-scored in this study | reused output |
| `runs/perturb-c/{n,p,m,noise,window,estimator,reps,gap}/` | Summary files of the predecessor study's degradation axes and replicates | reference numbers |
| `runs/perturb-b/`, `runs/g4/prod2-score/` | Pooled scores of two earlier reference configurations | reference numbers |
| `runs/perturb-d/screen/` | Full-window screen: 36 configuration directories, `generation-r1.json`, `summary.json` | output |
| `runs/perturb-d/early/` | Early-window configurations, target-error pilot, local pilot fits | output |
| `runs/perturb-d/weak/` | Weak-form target: pilots, local fits and scores | output |
| `runs/perturb-d/weak-form-probe/` | PySR rate probe comparing pointwise and weak-form targets | output |
| `runs/perturb-d/m-own-thresholds/` | Predecessor M levels scored against their own thresholds | output |
| `runs/perturb-d/v5lex/` | V5lex recovery test on stored fits: per-pair records (`pairs.jsonl`), summary | output |
| `runs/perturb-d/v5lex-prototype/` | Prototype of the V5lex test (scripts and outputs), including the scores of the predecessor M = 201, 401, 801 fits | code, output |
| `runs/perturb-d/control/` | Control configuration m101-n40: frozen thresholds, replicate fits and scores | output |
| `runs/perturb-d/axes/` | Six degradation axes: one directory per axis, one per level; `generation.json`, `score-index.json`, `gap/` | output |
| `hypotheses/cancer/data/` | Follow-up analysis data: unrecovered pairs, BIOMD0000001023 case, literature records | output |
| `runs/perturb-e/control/` | Full-window study, candidate controls: source samples (`source/`, `m201/source/`), stage (a) pilots (`pilot.json`, `pilot-r1.json`, `m201/pilot.json`), leading-row diagnostic (`diagnostics/`), candidate directories `fd<p>`, `fd<p>-t2`, `fd<p>-m201` (samples, fits, scores, target error), V5lex records (`v5lex/`), `summary.json`, `adopted.json`, frozen thresholds and replicate fits of fd8-m201 | output |
| `runs/perturb-e/axes/` | Six perturbation axes relative to fd8-m201: per axis `ladder.json`, `pilot/`, one directory per level, `summary.json`; `generation.json`; `gap/class_counts.json` | output |
| `runs/perturb-e/literature/` | Literature evaluation of the alternatives selected for the equations unrecovered at fd8-m201: `alternatives.json`, `eq/`, `evaluation.json`, `citation_check.json` | output |
| `hypotheses/clot/data/source/` | Clot study input: the publication's Dataset7 workbook and one CSV per sheet, with `MANIFEST.json` | input |
| `hypotheses/clot/data/` | Clot study output: PySR fronts, structures, per-donor refits, summary, literature records, figure data | output |
| `srcontrol/` | Python package: sampling, derivative estimation, fitting wrappers, scoring, V5lex test, summaries (`perturb_e_*.py`: the full-window study) | code |
| `hypotheses/cancer/scripts/` | Follow-up analysis scripts | code |
| `hypotheses/clot/scripts/` | Clot study scripts; environment pins in `hypotheses/clot/requirements.txt` | code |
| `scripts/` | Local fit driver and fit plans (per-fit random state, sample and equations; `perturb-e-*.jsonl` for the full-window study) | code, metadata |
| `figures/` | Scripts that draw the report figures from the archived data; output in `figures/out/`. Figures 1, 3 and 5 to 9 plot the full-window study, figures 2 and 4 the early-window study's screen and weak-form pilot, figures 10 to 12 the follow-up case. `figures/mpl/`: matplotlib versions of figures 6, 9 and 10 + 12, and the clot-study donor figure; output in `figures/mpl/out/` (not tracked) | code |
| `environment/` | Python package pins and setup notes | metadata |
| `docs/` | Methods, study account, pipeline; two method notes cited by the code and outputs (`gap_report.md`, `identifiability.md`) | documentation |

The directory names `perturb-b` and `perturb-c` denote two predecessor studies, `perturb-d` the
early-window study and `perturb-e` the full-window study. They are kept because the code addresses
files by these paths.

## Naming conventions

- Configuration identifiers: `m<M>-n<N>-d<d>` (screen; amplitude P = 25/d per cent) and
  `m<M>-n<N>` (early window, P = 25 per cent). The reference configuration is
  `cd-p25-n10-m1601-no_t0_thin` (central difference, P = 25, N = 10, M = 1601, first time dropped).
- Full-window candidates: `fd<p>` (order p, M = 101, N = 40, rows t_1..t_100; stage (a) records
  only, not fitted), `fd<p>-t2` (M = 101, N = 40, rows t_2..t_100) and `fd<p>-m201` (M = 201, N = 20,
  rows t_2..t_200). Full-window axis levels: `n<N>`, `d<d>` (amplitude), `m<M>`, `sigma<sigma>`,
  `d<d>` (window, under `axes/window/`) and `q<q>`.
- Sample directories: `data/s<seed>/` holds one `.npz` file per model for the eight models of
  `data/models.json`; `data-bm/s<seed>/` holds BIOMD0000001047 and BIOMD0000000900. Each `.npz`
  has fields `t` (times), `X` (replicates x times x species), `dXdt` (estimated derivatives) and
  `species`. `meta.json` records the seed, the draw stream, kept and failed draws and the protocol.
- Fit directories: `fits/<search config>-rs<random state>-s<seed>/` (and `fits-bm/`) hold
  `run_meta.json` (command, PySR parameters, versions, timing), `hof/<model>__<variable>.json`
  (hall of fame) and `pysr/<run>/hall_of_fame.csv`.
- Equation tokens: `<model_id>:<variable>`, e.g. `BIOMD0000000156:x`.
- Score directories: `score/rule-relative-k1/` (earlier rule) and `v5lex/` (V5lex test).
- `level.json` in each configuration or level directory records its design values, time grid,
  row set, estimator, seeds and equation list.

## Reproduction

1. Set up the environment (`environment/README.md`): Python 3.11, PySR 2.3.0 with Julia 1.13.0,
   libroadrunner 2.10.0. roadrunner and PySR must run in separate processes.
2. Verify the input data: `python data/verify_manifest.py` and
   `python -m srcontrol.perturb_c_models_pin verify`.
3. Run the pipeline steps in the order given in `docs/pipeline.md`: sample generation,
   target-error files, fits (`scripts/run_fit_plan.py`), scoring, V5lex test, axis summaries, gap
   classes, follow-up analysis; section 10 there gives the full-window study.
4. Draw the figures: `python figures/make_figures_main.py` and
   `python figures/make_figures_followup.py` (report figures, SVG, in `figures/out/`), and
   `uv run figures/mpl/make_figures.py` (matplotlib versions of figures 6, 9 and 10 + 12, and the
   clot-study donor figure, PNG and SVG, in `figures/mpl/out/`; uv builds its environment from
   `pyproject.toml` and `uv.lock`). Options and inputs: `figures/README.md`.
5. The clot study has its own environment (PySR 1.5.10) and commands: `hypotheses/clot/README.md`.

All commands run from the archive root. PySR is not bit-reproducible at a fixed random state; a
re-run fit gives a different hall of fame, within the run-to-run variation reported in
`docs/study.md`. The stored scores were computed from the stored fits. The clot study's PySR runs
are the exception: they run serially in PySR's deterministic mode and repeat exactly.

## Integrity

`data/MANIFEST.json` and `runs/perturb-c/models/MANIFEST.json` record the BioModels file versions
(manifest hashes 593e745c4bed98659ea0a8b84efa70644ce796f19121e8d8102f99f5fa5668f4 and
92c9a97d63fc5dfda553eadc37b3fb2d259dcfbdc61c8f60ece31eefb2590017).
`.gitattributes` disables line-ending conversion, so a checkout reproduces the recorded bytes
(several SBML files use CRLF line endings). `hypotheses/clot/data/source/MANIFEST.json` records the
source commit of the clot data and the sha256 of the workbook
(4dbf82bfc2480876c33f9af09c20d8c326b21b82167179b24581c32ac97a442f) and of each CSV.
