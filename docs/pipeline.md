# Pipeline

Commands that produce the archived outputs from the archived inputs, in dependency order. Every
command runs from the archive root with the Python environment of `environment/README.md`
(`python` below). Each output JSON file records the command that wrote it in its `command` or
`commands` field; this file collects them. Placeholders: `<config>` a configuration identifier,
`<axis>` one of `n`, `p`, `m`, `noise`, `window`, `estimator`, `<level>` a level directory under
`runs/perturb-d/axes/<axis>/` (sections 2 to 8) or `runs/perturb-e/axes/<axis>/` (section 10).

Processes that simulate SBML models (libroadrunner) and processes that run PySR are separate; the
commands below respect this.

## 0. Input verification

```bash
python data/verify_manifest.py                      # data/ against data/MANIFEST.json
python -m srcontrol.perturb_c_models_pin verify     # runs/perturb-c/models/ against its MANIFEST.json
```

## 1. Reference configuration (predecessor study; stored, not regenerated here)

`runs/perturb-c/control/cd-p25-n10-m1601-no_t0_thin/` (samples, fits, scores, target error) and
`runs/perturb-c/m/<level>/` are reused as stored. Their fit plans are `scripts/fit-plans/perturb-c-control.jsonl` and `perturb-c-m-levels.jsonl`;
their `level.json` and `run_meta.json` files record the generating commands.

## 2. Full-window screen (`runs/perturb-d/screen/`)

```bash
python -m srcontrol.perturb_d_screen_r1 source --d 5 10    # source samples at the amplitudes not stored earlier
python -m srcontrol.perturb_d_screen_r1 configs            # 36 configuration directories: samples, level.json
python -m srcontrol.perturb_d_screen_r1 record             # generation-r1.json
python -m srcontrol.perturb_d_target_error_r1              # target_error.json per configuration
python scripts/run_fit_plan.py --plan scripts/fit-plans/screen.jsonl   # fits/ and fits-bm/ (PySR)
```

Scoring under the earlier rule (relative threshold, k = 1) uses two invocations per fit group:
`python -m srcontrol.pooled_score` for the eight `data/models.json` models and
`python -m srcontrol.perturb_c_bm_score` for BIOMD0000001047 and BIOMD0000000900. The full
argument lists are stored in each `score*/rule-relative-k1/pooled_score.json` (`command`).
`score/` uses the configuration's own target-error thresholds; `score-pc/` uses the reference
configuration's thresholds (`--thresholds-key-by-seed`).

```bash
python -m srcontrol.perturb_d_screen_summary               # summary.json
```

## 3. Early-window configurations (`runs/perturb-d/early/`)

```bash
python -m srcontrol.perturb_d_early pilot                  # pilot.json: target error by window length
python -m srcontrol.perturb_d_early generate               # m51-n80, m101-n40, m201-n20 samples, level.json
python -m srcontrol.perturb_d_early target-error           # target_error.json, target_error_structure.json
JULIA_NUM_GC_THREADS=1 python -u runs/perturb-d/early/local/driver.py   # local pilot fits (saturating equations)
python -m srcontrol.perturb_d_local_pilot score
python -m srcontrol.perturb_d_local_pilot summarize        # local-pilot.json
python scripts/run_fit_plan.py --plan scripts/fit-plans/early.jsonl    # fits/ and fits-bm/ (PySR)
# scoring: pooled_score / perturb_c_bm_score as in section 2 (score/, score-pc/)
python -m srcontrol.perturb_d_early_summary score
python -m srcontrol.perturb_d_early_summary summarize      # summary.json
```

## 4. Weak-form target (`runs/perturb-d/weak/`, `runs/perturb-d/weak-form-probe/`)

`srcontrol/perturb_d_weak.py` defines the weak-form target, the filtered prediction and the PySR
objective (library module).

```bash
python -m srcontrol.perturb_d_weak_pilot                   # pilot.json (first target normalization)
python -m srcontrol.perturb_d_weak_pilot_r1                # pilot-r1.json (corrected normalization)
python -m srcontrol.perturb_d_weak_score target-error --m 51 --n 80 --h 8
python -m srcontrol.perturb_d_weak_score target-error --m 101 --n 40 --h 8
python -m srcontrol.perturb_d_weak_fit check-loss --out runs/perturb-d/weak/local/loss-check.json
JULIA_NUM_GC_THREADS=1 python -u runs/perturb-d/weak/local/driver.py fit m51-n80-h8
JULIA_NUM_GC_THREADS=1 python -u runs/perturb-d/weak/local/driver.py fit m101-n40-h8
python -m srcontrol.perturb_d_weak_local_pilot score
python -m srcontrol.perturb_d_weak_local_pilot summarize   # local-pilot.json
python runs/perturb-d/weak-form-probe/rate_probe.py        # rate_probe.json: pointwise vs weak-form PySR runs
```

## 5. V5lex recovery test on stored fits (`runs/perturb-d/v5lex/`)

Prototype (`runs/perturb-d/v5lex-prototype/`; numpy and scipy only, no fit):

```bash
python runs/perturb-d/v5lex-prototype/search_vs_data.py            # pairs.jsonl, summary.json (L_star per pair)
WHATIF_TAG=whatif2 python runs/perturb-d/v5lex-prototype/refit_whatif.py   # whatif2_pairs.jsonl, whatif2_summary.json, whatif2_refits.jsonl.gz
```

Implementation in `srcontrol`:

```bash
python -m srcontrol.perturb_d_v5lex score                  # pairs.jsonl (one record per pair), summary.json
python -m srcontrol.perturb_d_v5lex compare                # compare-whatif2.json: variants of the test
```

A re-run of `perturb_d_v5lex score` on the archived fits reproduced every verdict, outcome class
and selected skeleton in `pairs.jsonl` and every count in `summary.json`. Refit diagnostics
(Levenberg-Marquardt status counts, L_star and the floor in the last digits, refit front size)
differed in 48 of 4329 pair records, and `checks.L_star_refit_status_counts` by one pair.

The test reads the fits of the reference configuration, the full-window screen and the
early-window configurations. The control configuration's frozen thresholds
(`runs/perturb-d/control/m101-n40/thresholds.json`) are derived from `pairs.jsonl` and the
early-window target-error files.

## 6. Replicate fits of the control configuration (`runs/perturb-d/control/m101-n40/reps/`)

Two replicate sets, random state j + 10 r + 100 m for m in {1, 2}.

```bash
# fits: records with "kind": "control-replicate" in scripts/fit-plans/axes.jsonl (section 7)
python -m srcontrol.perturb_d_replicate_score score --rep 1
python -m srcontrol.perturb_d_replicate_score score --rep 2
python -m srcontrol.perturb_d_replicate_score summary             # summary.json
```

## 7. Degradation axes (`runs/perturb-d/axes/`)

```bash
python -m srcontrol.perturb_d_axes pilot                   # axes/<axis>/pilot/ (n, m, noise, estimator)
python -m srcontrol.perturb_d_axes_int pilot --axis p      # axes/p/pilot/ (re-integrated initial conditions)
python -m srcontrol.perturb_d_axes_int pilot --axis window
python -m srcontrol.perturb_d_axes write --axis <n|m|noise|estimator> --value <v>   # one level
python -m srcontrol.perturb_d_axes_int generate --axis <p|window> --d <d> --level <name>
python -m srcontrol.perturb_d_axes_target_error            # target_error.json per level
python scripts/run_fit_plan.py --plan scripts/fit-plans/axes.jsonl   # level fits and control replicate fits (PySR)
bash runs/perturb-d/axes/score_all.sh                      # per level: V5lex score and earlier-rule score
python -m srcontrol.perturb_d_axis_summary --axis <axis>   # axes/<axis>/summary.json
python -m srcontrol.perturb_d_gap_classes write            # axes/gap/class_counts.json
```

`runs/perturb-d/axes/generation.json` lists every level directory; `ladder.json` in each axis
directory gives the level values; `score-index.json` lists the score files.

## 8. Follow-up analysis of unrecovered pairs (`hypotheses/cancer/data/`)

```bash
python hypotheses/cancer/scripts/extract_unrecovered.py           # unrecovered.json (14 pairs, refitted coefficients)
python hypotheses/cancer/scripts/simulate_case.py                 # case_1023.json (BIOMD0000001023, scipy LSODA)
python hypotheses/cancer/scripts/write_literature.py              # literature.json (literature records)
```

## 9. Clot study (`hypotheses/clot/`)

Separate environment (`hypotheses/clot/requirements.txt`, PySR 1.5.10); `<py>` is its interpreter.
Design and results: `hypotheses/clot/README.md`.

```bash
python hypotheses/clot/scripts/fetch_data.py                      # data/source/: Dataset7 workbook, CSVs, MANIFEST.json
<py> hypotheses/clot/scripts/published_model.py                   # published_model.json
<py> hypotheses/clot/scripts/run_pysr.py discovery --seeds 20     # pysr_discovery.json (200 PySR runs)
<py> hypotheses/clot/scripts/run_pysr.py delay                    # pysr_delay.json (750 PySR runs)
<py> hypotheses/clot/scripts/delay_recovery.py                    # delay_recovery.json
<py> hypotheses/clot/scripts/structures.py                        # structures.json
<py> hypotheses/clot/scripts/refit.py --workers 8                 # refits.json
<py> hypotheses/clot/scripts/summarize.py                         # summary.json, donor_fits.json
<py> hypotheses/clot/scripts/write_literature.py                  # literature.json
uv run figures/mpl/make_figures.py --only clot                    # figures/mpl/out/clot_donor_fits.{png,svg}
```

## Fit plans

`scripts/fit-plans/*.jsonl` hold one record per fit unit (one configuration or level, one sample,
one restart): search configuration and its sha256, level.json and its sha256, random state,
sample seed and directories, equation tokens, output fit directories. `run_fit_plan.py` checks the
hashes and seeds before each unit and runs `scripts/fit_unit.py` in a new process per unit
(`--index` selects records, `--dry-run` runs the checks and prints the commands). `local-fits.jsonl`
records the local pilot fits of the early-window and weak-form experiments, which were run with the
drivers under `runs/perturb-d/early/local/` and `runs/perturb-d/weak/local/` (one process per
configuration); `run_fit_plan.py` runs each recorded command in its own process. The archived fit
directories hold `run_meta.json`, `hof/*.json` and `pysr/*/hall_of_fame.csv`; PySR checkpoints
were not kept. To re-run a plan in place, move the existing output directories first.
`perturb-e-control.jsonl` (60 units: round 1 fd2-t2, fd8-t2, fd6-t2; round 2 fd8-m201, fd6-m201) and
`perturb-e-axes.jsonl` (540 level units and 24 control-replicate units) are the plans of the
full-window study; their units ran with the same per-unit process as `scripts/fit_unit.py`.

## 10. Full-window study (`runs/perturb-e/`)

Methods: `docs/methods.md` section 11; results: `docs/study.md` sections 12 to 16. Each generator
refuses to overwrite its outputs; to re-run a step in place, move its outputs first.

Candidate controls, round 1 (M = 101, N = 40) and round 2 (M = 201, N = 20):

```bash
python -m srcontrol.perturb_e_control source         # control/source/: N = 40 per seed and model, all 1601 times (roadrunner)
python -m srcontrol.perturb_e_control candidate --p 2  # control/fd2/: p = 2 samples, rows t_1..t_100
python -m srcontrol.perturb_e_pilot run              # control/pilot.json: stage (a) on rows t_1..t_100; fd2 target error; fd4, fd6, fd8
PYTHONPATH=. python runs/perturb-e/control/diagnostics/drop_leading.py   # control/diagnostics/drop_leading.json: e with the first rows dropped
python -m srcontrol.perturb_e_pilot_r1 run           # control/pilot-r1.json: stage (a) on rows t_2..t_100; fd<p>-t2 directories
python -m srcontrol.perturb_e_m201 source            # control/m201/source/: N = 20 at the 201 times (roadrunner)
python -m srcontrol.perturb_e_m201 pilot             # control/m201/pilot.json: stage (a) at M = 201, rows t_2..t_200
python -m srcontrol.perturb_e_m201 candidates        # control/fd<p>-m201/ for the carried orders
python scripts/run_fit_plan.py --plan scripts/fit-plans/perturb-e-control.jsonl   # 60 fit units (PySR)
# own-threshold scores: python -m srcontrol.pooled_score and python -m srcontrol.perturb_c_bm_score per
# candidate (score/, score-bm/; argument lists in each pooled_score.json "command")
python -m srcontrol.perturb_e_v5lex score            # control/v5lex/pairs.jsonl, scores.json (round 1)
python -m srcontrol.perturb_e_v5lex score-m201       # control/v5lex/m201/pairs.jsonl, scores.json (round 2)
python -m srcontrol.perturb_e_summary                # control/summary.json
python -m srcontrol.perturb_e_adopt                  # control/adopted.json, control/fd8-m201/thresholds.json
```

Replicate fits of the control and the six axes:

```bash
python -m srcontrol.perturb_e_axes pilot             # axes/<axis>/pilot/ for n, m, noise, estimator
python -m srcontrol.perturb_e_axes_int pilot --axis p
python -m srcontrol.perturb_e_axes_int pilot --axis window
python -m srcontrol.perturb_e_ladders                # axes/<axis>/ladder.json (declared before any level exists)
python -m srcontrol.perturb_e_axes_gen run           # every level of every ladder, target-error files, axes/generation.json
python scripts/run_fit_plan.py --plan scripts/fit-plans/perturb-e-axes.jsonl      # 540 level units and 24 control-replicate units (PySR)
python -m srcontrol.perturb_e_level_score score --level runs/perturb-e/axes/<axis>/<level>   # per level: score/, score-bm/, v5lex/
python -m srcontrol.perturb_e_replicate_score score --rep 1
python -m srcontrol.perturb_e_replicate_score score --rep 2
python -m srcontrol.perturb_e_replicate_score summary     # control/fd8-m201/reps/summary.json
python -m srcontrol.perturb_e_axis_summary --axis <axis>  # axes/<axis>/summary.json
python -m srcontrol.perturb_e_gap_classes write           # axes/gap/class_counts.json
```

`perturb_e_axes_gen run` calls `perturb_e_axes write --axis <n|m|noise|estimator> --value <v>` and
`perturb_e_axes_int generate --axis <p|window> --d <d> --level <name>` with the generation command
recorded in each ladder level.

Literature evaluation of the equations unrecovered at fd8-m201:

```bash
python -m srcontrol.perturb_e_literature extract     # literature/alternatives.json (11 alternatives of 5 equations)
python -m srcontrol.perturb_e_literature assemble    # literature/evaluation.json from literature/eq/*.json
```

The per-equation records `literature/eq/<model>__<variable>.json` (searches with date, query and hit
count; sources with PMID or DOI, quoted passage and reading; verdicts) and `literature/citation_check.json`
(the second retrieval of every cited passage) were written during the evaluation from retrieved
PubMed and publisher text; no script produces them. `assemble` checks them against
`alternatives.json`.

Re-checks run on the archived files: `perturb_e_summary`, `perturb_e_axis_summary` (six axes),
`perturb_e_gap_classes write`, `perturb_e_replicate_score summary` and `perturb_e_literature assemble`
reproduce the archived outputs in every field except times and script hashes; `perturb_e_level_score
score --level runs/perturb-e/axes/n/n1 --out <new directory>` reproduces the stored verdict, class and
selected skeleton at 111 of 111 pairs and the pooled count 56 / 34.

## 11. Figures (`figures/out/`)

```bash
python figures/make_figures_main.py
python figures/make_figures_followup.py
```

Neither figure script imports PySR or roadrunner.
