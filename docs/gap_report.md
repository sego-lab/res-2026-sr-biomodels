# Gap diagnostics v0

*Method note carried over from the predecessor studies. The archived code and outputs cite it (for example `docs/gap_report.md (section Level thresholds)`). Run directories it names outside `runs/perturb-c/` and `runs/perturb-d/` belong to those studies and are not part of this archive.*

This document defines the diagnostics computed by `srcontrol/gap_report.py` for every
(run, equation) that a selection rule does not recover, and the rule that assigns each such pair one
mechanism class. The diagnostics use the deposited equations (`data/models.json` `deposited_rhs`);
they inform no search setting. `srcontrol/fit.py` and `srcontrol/score.py` do not use anything in this module.

```bash
.venv/bin/python -m srcontrol.gap_report --score <score.json> --config <name> --rule <rule> \
    --out <path under runs/>
# writes <out> (JSON) and <out stem>.txt (text tables)
```

## Inputs

All inputs are read only. PySR is not run, and the module imports neither `pysr` nor `roadrunner`.

- The score file from `srcontrol.score`. It supplies the unrecovered (run, equation) pairs under
  the rule, the row the rule chose, and var(y).
- For each run: `hof/<model>__<var>.json`, the stored hall of fame. Its row complexities are
  cross-checked against `pysr/<model>__<var>/hall_of_fame.csv`. The run also supplies
  `run_meta.json` (maxsize, operators, sample path).
- The run's sample: `<sample>/<model>.npz` (`X`, `dXdt`, `species`). All replicates and times are
  pooled, as in `srcontrol.fit`.
- `data/models.json` `deposited_rhs`.

## Relative loss

L = mean((f(X) - y)^2) / var(y). Here y is dx/dt of the equation's variable over all sample rows,
and var(y) is its population variance (`srcontrol.score.target_variance`). For a front row, L is
the stored PySR loss divided by var(y). The module recomputes each front row's loss from its
equation string, as a check that PySR's loss is this mean squared error. FLOOR = 1e-20 is the
`exact_floor` threshold (relative RMS 1e-10).

## Diagnostics

| | name | value |
|---|---|---|
| D1 | data | `srcontrol.identifiability.assess_equation` verdict for `deposited_rhs` on the run's sample (identifiable / not identifiable), minimum term distinguishability and detectability |
| D2 | representation | PySR complexity of the smallest algebraically equal form of `deposited_rhs` found, compared with the config's maxsize |
| D3 | search | L_dep (deposited coefficients), L_refit (least-squares refit of the deposited skeleton), L_star = min of the two; F_le = lowest front L at complexity <= D2; F_all = lowest front L |
| D4 | selection | front rows whose skeleton equals the deposited skeleton (`srcontrol.recovery.recovered`), with complexity and L; the row the rule chose |
| D5 | alternative fit | front rows with a different skeleton and L <= FLOOR; for each, whether it differs from the deposited skeleton by negligible terms only |

### D2 node count

The count follows PySR defaults with the config's operators, `+ - * /` binary and no unary
operators. Every node counts 1, so each operator, constant and variable counts 1. A negative
constant is one node. An integer power x**k is written as k-1 multiplications (cost k*c(x) + k-1),
and a negative integer power as a division. The module counts the printed tree of every stored
front row with the same counter and compares the count with PySR's complexity column. For c4 and
c5 the two agree on every row (see `checks` in the outputs).

Forms tried:

- `as_written_no_rewrites`: parsed unevaluated, constant subexpressions folded, no rewrites.
- `as_written`: the same parse, with the local rewrites below.
- The following, each with the local rewrites:
  - `parsed`: sympy's evaluated parse.
  - `expand`.
  - `together`.
  - `cancel`: a single fraction.
  - `factor`.
  - `monic_canonical`: the canonical form of `srcontrol.recovery`.
  - `apart_<v>`: partial fractions in each variable.
  - `collect_<v>`: collect in each variable.

Local rewrites are applied to every subexpression, up to 8 nested rewrite levels:

- Sum:
  - collect in each variable;
  - `factor_terms`;
  - `factor`;
  - `together`;
  - `cancel`;
  - `apart` in each variable;
  - `expand`;
  - `horner` in each variable (polynomials);
  - terms grouped by denominator, each group factored;
  - terms with equal coefficient magnitude c != 1 written as c * (sum);
  - extraction of a variable s from the terms that have a factor s**k, k >= 1;
  - a negative term is subtracted rather than added.
- Product:
  - numerator and denominator divided by a monomial of the numerator;
  - each sum factor rescaled by one of its term coefficients;
  - the numeric coefficient, or its sign, absorbed into one sum factor.

Each form yields an explicit tree whose node count is its cost. The module checks this in two
ways. First, it counts the nodes of the printed tree text. Second, it evaluates the text on the
sample; the relative RMS difference from `deposited_rhs` must be <= 1e-10. **D2 is an upper bound
on the minimum complexity of `deposited_rhs`, not the minimum.** A smaller form outside the
rewrites above may exist.

### D3 refit

The parameters of `skeleton(deposited_rhs)` (monic canonical form) are refitted with
`scipy.optimize.least_squares`:

- method Levenberg-Marquardt;
- analytic Jacobian;
- xtol = ftol = gtol = 1e-15;
- `x_scale="jac"`;
- started from the deposited values.

If the refit ends above its start, the start is kept.

### D5 negligible terms

A D5 row differs from the deposited skeleton by negligible terms only if either test below
recovers the deposited skeleton.

- **(a) Canonical truncation.** Remove the row's canonical-form terms whose relative RMS
  contribution |coefficient| * ||h|| / ||y|| is below TAU_DETECT = 1.49e-8. Here h is the
  sensitivity column of `docs/identifiability.md`, computed on the row's own denominator. The
  remaining terms give the deposited skeleton. This covers float coefficients that do not cancel
  exactly in together/cancel. Example: 0.1 Q - 0.1 + 0.02/(P + 0.2) has a numerator constant of
  about 1e-11 that would be 0 with exact coefficients.
- **(b) Tree pruning, then (a).** Greedily remove additive operands of the row's PySR tree while
  the prediction changes by less than TAU_DETECT relative RMS (cumulative, ||change|| / ||y||).
  Then apply (a); the result gives the deposited skeleton. This covers a small extra subtree that
  introduces a new denominator factor, which changes every canonical term.

Such rows do not contradict D1. Identifiability concerns the deposited terms, and the data cannot
detect an added term below TAU_DETECT.

## Mechanism class

The first matching condition assigns the class:

| order | class | condition |
|---|---|---|
| 1 | inconclusive | L_star > FLOOR: the deposited form does not fit the sample to the floor, so D3 cannot separate search from the other classes |
| 2 | inconclusive | D1 identifiable and a D5 row that is not negligible-terms-only: a different function fits the sample to the floor, contradicting D1 |
| 3 | data-limited | D1 not identifiable |
| 4 | selection | D4 lists a front row with the deposited skeleton whose L <= FLOOR; the rule chose another row. A deposited-skeleton row above the floor does not qualify (its constants did not converge); such a pair is classed by the remaining rules, normally 6 (search). **Changed 2026-09-10** (user decision): previously any deposited-skeleton row qualified, regardless of L |
| 5 | representational | D2 > maxsize and F_all > FLOOR. Conditional on D2 being the minimum complexity, because D2 is an upper bound |
| 6 | search | D2 <= maxsize, L_star <= FLOOR and F_le > FLOOR: a form of complexity D2 within maxsize fits to the floor, and no front row at complexity <= D2 does |
| 7 | inconclusive | otherwise. Examples: a front row at complexity <= D2 fits to the floor with a skeleton that differs by negligible terms only; D2 > maxsize while a front row fits to the floor |

Each row lists every condition that holds (`conditions_met`) and a `reason` string that cites the
D1-D5 values. A row that meets both the selection and the search condition therefore shows both,
and its class is the first in the order above. Selection precedes search because a front row with
the deposited skeleton would be scored recovered by any rule that chose it, whatever its L.

## Output

The JSON holds:

- `manifest_hash` and the `data/verify_manifest.py` output (exit code and text);
- the class rule;
- per (run, equation) row: D1-D5, class, `conditions_met`, `reason`, checks and the front with
  per-row skeletons;
- `per_equation`: classes per run across the config's runs;
- `counts`: class x kinetic class, overall and per run;
- `d2_unrecovered_saturating`;
- `d2_forms`: every form's tree and cost.

The .txt file holds the same tables in text form.

## Pooled mode

Search configuration c13 scores each sample by `srcontrol.pooled_score`: the restarts of one sample are
pooled with `srcontrol.pool.pooled_front`, `exact_floor` selects a row of the pooled front, and the
output step (tree pruning, then canonical truncation) is applied to the selected row. The pooled
mode computes the diagnostics above for every (pool, equation) with `verdict_with` false in the
`srcontrol.pooled_score` output.

```bash
.venv/bin/python -m srcontrol.gap_report --pooled-score <pooled_score.json> --out <path under runs/>
# writes <out> (JSON) and <out stem>.txt; --pooled-score excludes --score, --config and --rule
```

The code is in `srcontrol/pooled_gap.py`. `srcontrol/gap_report.py` changes only in `main`, which
dispatches to it. The existing mode (`--score --config --rule`) is unchanged.

### Inputs

- `pooled_score.json`: the pools, each pool's members in restart order, and per equation the
  verdicts, the selected row and the output step.
- For each member run: `run_meta.json`, `hof/<model>__<var>.json`, and
  `pysr/<model>__<var>/hall_of_fame.csv`. The CSV is used for the row-count and complexity
  cross-check, as in the existing mode.
- The pool's shared sample, and `data/models.json` `deposited_rhs`.

All members of a pool must share one sample, and all members of all pools must share one config
(`sha256_file` and maxsize). The module checks both.

### Front

The front is the pooled front, rebuilt from the member runs with `srcontrol.pool` (`load_run`,
`load_front`, `pooled_front`), members in restart order. For every equation of every pool, the
module compares the rebuilt front with `pooled_score.json`:

- pooled front size;
- member front sizes;
- var(y);
- the selected row: source run, source index, complexity and loss;
- the index and branch that `srcontrol.score.select_exact_floor` returns on the rebuilt front.

Any difference exits non-zero before any diagnostic is computed. The sample, var(y) and maxsize
are the pool's shared sample and the members' `run_meta.json` values.

### Diagnostics and class

- D1, D2, D3 and D5 are the existing computations (`assess_equation`, `d2_complexity`,
  `deposited_losses`, `front_diagnostics`, `negligible_terms_only`) on the pooled front and the
  shared sample. F_le and F_all are taken over the pooled front.
- D4 lists the pooled-front rows with the deposited skeleton, with complexity, L and source member
  (run, restart, index in the member's front). It also lists the row `exact_floor` chose, and,
  from `pooled_score.json`, the output step on that row: the output expression, its skeleton, the
  pruned operands and the truncated terms.
- The class is `srcontrol.gap_report.classify`, unchanged, with the same rule and order. Condition
  4 ("the rule chose another row") refers to the selected row of `pooled_score.json`, which is the
  `exact_floor` row before the output step. A row is unrecovered in pooled mode if the output step
  applied to the selected row does not give the deposited skeleton.
- Search rows are split into two groups. In (a), the pooled front holds a deposited-skeleton row;
  such a row lies above the floor, since otherwise the class would be selection. In (b), the
  pooled front holds no deposited-skeleton row.

### Output

The JSON holds:

- `manifest_hash` and the `data/verify_manifest.py` output;
- per pool, the members (run, restart, random_state, sample seed) and the BIOMD0000000292 sample
  record (rows, draws, failures);
- the rebuilt-front check (equations checked, differences);
- per (pool, equation) row: D1-D5, class, `conditions_met`, `reason`, `search_split`, checks, and
  the pooled front with per-row skeleton and source member;
- `per_equation`: classes per pool;
- `counts`, class x kinetic class, overall and per pool (`counts_per_pool`);
- `search_split`: the (a)/(b) split, overall and per pool.

The .txt file holds the same tables in text form, with the output step of each row.

## Level thresholds

Gap analysis of lost equations. FLOOR (1e-20) and TAU_DETECT (1.49e-8) assume
exact targets. At levels of the axes `noise` and `deriv`, the deposited form does not fit the
level sample to FLOOR: noise levels perturb the states X, and deriv levels replace dx/dt with finite
differences. For these levels the pooled-mode classifier replaces FLOOR and TAU_DETECT with
thresholds derived from the level's target error e. **Fixed 2026-09-14, before
any noise or deriv gap report was computed.** Levels of the axes `n`, `p`, `m` and `window` keep
FLOOR and TAU_DETECT unchanged.

### Definitions

For a level sample and an equation, over all rows of the sample (replicates x times, pooled as in
`srcontrol.fit`):

- y: the fitted target, dXdt of the equation's variable as stored in the level sample. This is
  exact roadrunner dx/dt for noise levels and finite differences for deriv levels.
- X: the inputs as stored in the level sample. These are the noisy states for noise levels and the
  exact states for deriv levels.
- f_dep: `deposited_rhs`, evaluated on X.
- e = ||y - f_dep(X)|| / ||y||.
- var(y): the population variance of y (`srcontrol.score.target_variance`).
- FLOOR_L = max(1e-20, 4 e^2 mean(y^2) / var(y)). This is the relative loss mean(r^2) / var(y) of
  a residual r with twice the RMS of the deposited form's residual y - f_dep(X). Equivalently,
  FLOOR_L = max(1e-20, 4 L_dep), with L_dep = mean((y - f_dep(X))^2) / var(y).
- TAU_L = max(1.49e-8, e).

e is used by the gap analysis only. It feeds no level choice and no generator.

### Where the thresholds apply

| place | n, p, m, window levels and control | noise and deriv levels |
|---|---|---|
| D1: `assess_equation` detectability threshold (`tau_detect`) | TAU_DETECT | TAU_L |
| D4: `at_floor` of a deposited-skeleton row | L <= FLOOR | L <= FLOOR_L |
| D5: rows examined (different skeleton) | L <= FLOOR | L <= FLOOR_L |
| D5 (a): canonical truncation, contribution threshold | TAU_DETECT | TAU_L |
| D5 (b): tree pruning, change threshold | TAU_DETECT | TAU_L |
| class condition 1 (L_star > FLOOR) | FLOOR | FLOOR_L |
| class condition 4 (selection) | through D4 `at_floor` | through D4 `at_floor` |
| class conditions 5 (F_all > FLOOR) and 6 (L_star <= FLOOR, F_le > FLOOR) | FLOOR | FLOOR_L |

The following do not change:

- D1 TAU_DISTINGUISH.
- D2, including its 1e-10 check of each form against `deposited_rhs` itself.
- The D3 losses.
- The rebuilt-front check and `srcontrol.score.select_exact_floor`, which is the c13 selection.
- The output step as recorded in `pooled_score.json`.
- The class order and the (a)/(b) search split.

### Commands

```bash
.venv/bin/python -m srcontrol.perturb_target_error --level runs/perturb/<axis>/<level>
# axis noise or deriv (any other axis exits with an error); writes
# runs/perturb/<axis>/<level>/target_error.json and target_error.txt
.venv/bin/python -m srcontrol.gap_report \
    --pooled-score runs/perturb/<axis>/<level>/score/pooled_score.json \
    --thresholds runs/perturb/<axis>/<level>/target_error.json \
    --out runs/perturb/<axis>/<level>/gap/c13-pooled.json
```

`--thresholds` is accepted in pooled mode only. The run exits non-zero in three cases:

- the thresholds file's `manifest_hash` differs from `data/`;
- a pool's sample path has no entry for an analysed equation;
- the file's var(y) differs from the rebuilt var(y) by more than 1e-12 relative.

Code:

- `srcontrol/perturb_target_error.py` computes e, FLOOR_L and TAU_L. It imports neither `pysr`
  nor `roadrunner`.
- In `srcontrol/gap_report.py`, `classify`, `front_diagnostics`, `negligible_terms_only`,
  `_truncate` and `prune_negligible` gain optional keyword parameters `floor` and `tau`. Their
  defaults are FLOOR and TAU_DETECT, so every call without them, including the calls of the frozen
  scorer `srcontrol/pooled_score.py`, computes what it did before.
- `srcontrol/pooled_gap.py` passes the per-(sample, equation) values through.

With `--thresholds`, each row carries `thresholds` (e, FLOOR_L, TAU_L), and the JSON carries the
thresholds file header under `thresholds`. The top-level `floor` and `tau_detect` fields name the
per-row values instead of the constants. Without `--thresholds`, every threshold parameter takes its
default value (FLOOR, TAU_DETECT) and the outputs are unchanged. Two checks were run on 2026-09-14:

- Default run: recomputing a stored predecessor gap report (`c13-pooled.json`) gives 0 differing JSON fields (`command` and
  `wall_s` excluded) and 0 differing text lines.
- Run with the control samples' `target_error.json`
  (FLOOR_L = FLOOR and TAU_L = TAU_DETECT for
  all pairs): the same 9 classes, and 0 differing JSON fields outside `thresholds`, `floor` and
  `tau_detect`.

`target_error.json` records the following:

- `manifest_hash` and the `data/verify_manifest.py` output;
- per sample: the negative state entries per model;
- per equation: e, FLOOR_L, TAU_L, var(y), mean(y^2), L_dep, rows where f_dep(X) is not finite
  (e, FLOOR_L and TAU_L are then inf);
- per equation: the time index with the largest residual sum of squares, and the share of the
  residual sum of squares at time index 0.

## Limitations

- D2 is an upper bound. The representational class is conditional on it.
- D3 compares against the stored front only. A search that found the deposited form at complexity
  <= D2 but did not keep it on the front is indistinguishable from one that never found it.
- The classes are not exclusive causes; `conditions_met` can list more than one. A selection row's
  D4 list can also include deposited-skeleton rows above the floor, in addition to the qualifying
  one (see its D4 L values).
- The D5 negligible-term tests remove terms one criterion at a time. They are not a proof that a
  row is the deposited function.
- Pooled mode: D3, D4 and D5 see the pooled front only. A member row removed by pooling (dominated
  in the union of the member fronts) is not examined, even when it has the deposited skeleton.
- Pooled mode: the class rule does not use the output step. An equation lost by the output step
  (the exact_floor row has the deposited skeleton, verdict_without true, verdict_with false) meets
  condition 4 through the selected row itself and is classed selection. D4 `chosen`
  `deposited_skeleton` marks such rows, and `checks` counts them.
- Pooled mode: an equation with an empty pooled front stops the run with an error; the diagnostics
  need at least one front row.
- Level thresholds: at the round-1 levels (noise sigma0.5 and sigma0.25, deriv h5 and
  h2.5; samples s80007-s80009; `runs/perturb/<axis>/<level>/target_error.json`), e ranges from
  0.19 to 104. So TAU_L >= 0.19 for every equation, and FLOOR_L > 1 for 80 to 114 of 114
  equations per level. A front row with L <= 1 predicts no better than the mean of y. At such
  levels, FLOOR_L places almost every front row at the floor. A term passes the D1 detectability
  test only if its unique relative RMS contribution is at least e. How the classes distribute
  under these thresholds has not been measured; no noise or deriv gap report had been computed when the
  rule was fixed. On the control samples, e <= 7.2e-14, and FLOOR_L and TAU_L equal FLOOR and
  TAU_DETECT for all 114 (sample, equation) pairs.
