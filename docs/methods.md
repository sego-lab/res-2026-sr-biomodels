# Methods

Method of the study: symbolic-regression recovery of deposited BioModels ODE right-hand sides from
synthetic measurements with few measurement times, and the follow-up analysis of the equations the
adopted configuration does not recover. Sections 1 to 10 cover the early-window study
(`runs/perturb-d/`) and the methods shared by both studies; section 11 gives what differs in the
full-window study (`runs/perturb-e/`). Experiments and results are in `docs/study.md`.

## 1. Model set and unit of counting

The model set is ten curated BioModels models, fixed for the whole study:
BIOMD0000000156, 229, 275, 292, 413, 1023, 891, 897, 1047 and 900 (`runs/perturb-c/control/model_set.json`).
Eight are read from `data/` (`data/models.json`, SBML files under `data/models/`, manifest_hash
593e745c4bed98659ea0a8b84efa70644ce796f19121e8d8102f99f5fa5668f4); BIOMD0000001047 and
BIOMD0000000900 were retrieved from BioModels and are pinned by sha256 under `runs/perturb-c/models/`
(manifest_hash 92c9a97d63fc5dfda553eadc37b3fb2d259dcfbdc61c8f60ece31eefb2590017). Four of the ten
were chosen in earlier work for low target error and for passing a recoverability screen, so the set
is a selected set, not a sample of published models.

For each equation, `deposited_rhs` is the deposited right-hand side written in the dynamic species
alone (assignment rules and boundary species substituted out). An equation is **saturating** if and
only if a dynamic species appears in a denominator of its `deposited_rhs` (field
`denominator_species` non-empty), and **mass action** otherwise. The ten models have 37 equations:
23 mass action and 14 saturating.

Recovery is counted per (sample, equation) pair. Three independent samples (root seeds 80007, 80008,
80009) times 37 equations give 111 pairs per configuration: 69 mass-action and 42 saturating pairs.
The recovery criterion for a candidate control configuration is a recovered fraction above 0.75 in
each class: at least 52 of 69 mass-action and at least 32 of 42 saturating pairs, summed over the
three samples.

Each equation's inputs are all dynamic species of its model, in `data/models.json` order, named
x0 ... x{S-1} inside the search.

## 2. Synthetic data

### 2.1 Initial conditions and draw stream

Each trajectory starts from the SBML nominal initial values multiplied by (1 + u), with
u ~ Uniform(-P/100, P/100) drawn independently per species and trajectory. P is the initial-condition
amplitude in per cent. The random stream for a sample with root seed s is
`numpy.random.SeedSequence(s).spawn(...)`; child i serves the i-th model of `data/models.json`
(children 0-19), and child 20 + i serves the i-th model of the pinned-candidate order in
`runs/perturb-c/models/candidates_gate.json`, which contains BIOMD0000001047 and BIOMD0000000900. A
child's identity does not depend on the spawn count. Each model draws from
`numpy.random.default_rng(child)`; each draw is
`rng.uniform(-P/100, P/100, size=S)` for a model with S dynamic species. Consequently the first N
trajectories of a sample with N' > N trajectories are the trajectories of the N-trajectory sample.
A configuration at P = 25/d uses the P = 25 draws scaled by 1/d.

### 2.2 Integration and failed draws

Trajectories are integrated with libroadrunner 2.10.0 (CVODE, default tolerances). A draw that fails
to integrate is replaced by the next draw of the stream, up to 10 N draws per model and sample. Only
BIOMD0000000292 fails (CVODE convergence failure under libroadrunner defaults). At the adopted control the three
samples had 48 / 8 / 40, 48 / 8 / 40 and 43 / 3 / 40 draws / failures / kept trajectories. The kept
trajectories of this model are therefore conditioned on successful integration.

### 2.3 Time grids and windows

Every grid is a subset of a reference grid of 1601 uniform times on [0, stop], spacing
dt_c = stop / 1600, where stop is the per-model horizon in `data/models.json` (and
`runs/perturb-c/models/` for 1047 and 900). M denotes the number of measurement times per trajectory
and N the number of trajectories per model.

- **Full window.** M uniform times on [0, stop] at stride 1600 / (M - 1), M in {11, 51, 101}
  (and 201, 401, 801, 1601 in earlier work). (M - 1) must divide 1600.
- **Early window.** The first M times t_0, ..., t_{M-1} of the reference grid, window
  [0, (M - 1) dt_c], with N = 4000 / (M - 1) so that each equation has 4000 rows.
  m51-n80: 51 times, N = 80, window [0, stop/32]. m101-n40: 101 times, N = 40, window [0, stop/16].
  m201-n20: 201 times, N = 20, window [0, stop/8].

The reference configuration of earlier work, `cd-p25-n10-m1601-no_t0_thin`, used M = 1601 on
[0, stop], N = 10, P = 25, the first time dropped and the remaining times thinned to 400 per
trajectory (4000 rows per equation).

## 3. Derivative estimator

The regression target y = dx/dt is estimated from the sampled states of the configuration's own
times; no target is formed by re-integrating or by differencing a finer grid. The estimator is the
second-order central difference at step h = q dt on the configuration's grid (spacing dt):

    y(t_i) = (x(t_{i+q}) - x(t_{i-q})) / (2 q dt)

with second-order one-sided stencils where the central stencil leaves the grid. The control uses
q = 1. The first time of each trajectory is dropped, so a trajectory of M times contributes M - 1
rows. Rows per equation are N (M - 1).

The relative target error of a pair is

    e = ||y - f_dep(X)|| / ||y||

with f_dep the deposited right-hand side evaluated on the sampled states X. It calibrates the
detection thresholds of the recovery tests and is reported; no choice of the search reads it. The
lag-1 autocorrelation of the residual y - f_dep(X) is reported beside e.

## 4. Weak-form (integral) target

As an alternative to the pointwise target, a weak-form target was tested on the full window at
M in {51, 101}, N = 4000 / (M - 1). For a test function

    phi(s) = (1 - s^2)^4 on |s| <= 1, 0 outside

with half-width H grid steps, H in {3, 5, 8}, and offsets l = -H, ..., H:

    a_l = phi(l/H) / sum_m phi(m/H)
    b_l = -phi'(l/H) / (dt sum_m (-m phi'(m/H)))
    y_c = sum_l b_l x(t_{c+l})            (smoothed derivative at center c)
    F_c(f) = sum_l a_l f(x(t_{c+l}))       (filtered prediction of a candidate f)

for centers c = H, ..., M - 1 - H. The normalization of b_l makes y_c exact on linear x. A first
normalization, b_l = -phi'(l/H) / (H dt sum_m phi(m/H)), was not exact on linear functions
(kappa_H = 1.0118, 1.0019 and 1.00031 at H = 3, 5 and 8) and was replaced. The search objective was
replaced by mean_c (F_c(f) - y_c)^2, with all other search settings unchanged; L_dep, the target
error e_w = ||y - F(f_dep)|| / ||y|| and the output step were computed in the same weak-form space.

## 5. Symbolic-regression search (configuration c13)

The search is PySR 2.3.0 with configuration c13 (`runs/g4/configs/c13.json`), applied unchanged to
every equation of every configuration and level:

| Parameter | Value |
|---|---|
| Operators | binary +, -, ×, ÷ (PySR 2.3.0 defaults; not set in c13) |
| precision | 64 (Float64) |
| maxsize | 30 nodes |
| timeout_in_seconds | 180 per equation (binding; niterations = 1e8) |
| populations | 93 |
| optimizer_iterations | 100 (BFGS) |
| optimize_probability | 1.0 |
| print_precision | 17 significant digits (output formatting only) |

Each sample j (j = 7, 8, 9 for root seeds 80007, 80008, 80009) is fitted with four independent
restarts r = 0, 1, 2, 3 at `random_state` = j + 10 r; the restarts differ only in random_state. The
four halls of fame of a (sample, equation) form its candidate set. Replicate fits of the control use
random_state = j + 10 r + 100 m, m in {1, 2}. PySR is not bit-reproducible at a fixed random_state
under its default parallelism. The fits ran on 30 CPU threads per restart; local exploratory fits
(early-window and weak-form pilots) used one restart per sample and 10 threads.

## 6. Skeleton rule

Both recovery tests decide recovery by the same skeleton rule. For an expression e:

1. Parse with sympy; every float literal becomes the exact rational of its decimal representation.
2. Put e over one denominator and cancel common polynomial factors: e = Num / Den.
3. Expand Num and Den.
4. Order the monomials of Den by (total degree, sorted variable tuple, printed monomial), descending,
   and divide Num and Den by the coefficient of the leading monomial m_0, so that Den is monic.
5. Replace every numeric coefficient of Num and every non-leading coefficient of Den by a free
   parameter, renamed p1 ... pk in the canonical order.

The coefficient-free result is the skeleton sigma(e); k(sigma) is its number of free coefficients.
A pair is recovered when the skeleton of the output equals the skeleton of the deposited right-hand
side. Coefficient values are not gated on. Example: BIOMD0000001047, equation delta1, deposited
d(delta1)/dt = -delta1 + 1 / (100 n1^2 + 1) (n1 = notch1), has the canonical skeleton
(p1 delta1 n1^2 + p2 delta1 + p3) / (n1^2 + p4), with k* = 4 free coefficients.

The relative loss of an expression f on a pair's n rows is

    L(f) = mean_i (f(x_i) - y_i)^2 / var(y)

with var(y) the population variance of the target over the pair's rows.

## 7. Recovery tests

### 7.1 Earlier rule

This is the rule of the earlier work with the 1601-time reference configuration.

1. The four halls of fame are pooled into one Pareto front: per PySR complexity (node count) the row
   with the lowest loss, then only rows with loss strictly below every lower-complexity row.
2. Floor: max(1e-20, k L_dep) with k = 1, where L_dep is the relative loss of the deposited
   right-hand side with its deposited coefficients on the same target. The selected row is the
   lowest-complexity front row with L at or below the floor; if none qualifies, PySR's best row.
3. Output step: additive operands of the PySR tree whose removal changes the prediction by less than
   TAU = max(1.49e-8, e) relative RMS are removed greedily; then canonical-form terms with relative
   RMS contribution below TAU are removed.

Thresholds (L_dep, e and TAU) are per pair. A configuration is scored with its own thresholds and,
for comparison, with the thresholds of the 1601-time reference configuration.

### 7.2 V5lex test

1. Candidates: every hall-of-fame row of all four restarts (not only the pooled front). Each row is
   mapped to its canonical skeleton.
2. Refit: for each distinct skeleton, the member row with the lowest stored loss has its canonical
   coefficients refitted by Levenberg-Marquardt on all of the pair's rows, starting from its own
   values (`scipy.optimize.least_squares`, method lm, xtol = ftol = gtol = 1e-15, max_nfev 2000,
   x_scale jac, analytic Jacobian). The refitted loss is the smaller of start and end loss.
3. Complexity of a skeleton = its number of free coefficients k. Ties are broken by the smallest
   node count of any row with that skeleton, then by refitted loss (lexicographic order).
4. Reference loss L* = min(L_dep, L of the deposited skeleton refitted from the deposited
   coefficients); L* <= L_dep always. Floor = (1 + 1e-3) L*.
5. Selection: the lowest skeleton in the order of step 3 whose refitted loss is at most the floor;
   if none qualifies, PySR's best row.
6. Output step: for each canonical term m of the selected skeleton, the contribution
   c_m = |theta_m| ||df/d(theta_m)|| / ||y|| is computed over the rows; terms with c_m < TAU are
   removed. The tree-pruning half of the earlier output step is not applied (a refitted skeleton has
   no tree). For the configuration that defines the control, TAU = TAU_L = max(1.49e-8, e) of the
   pair; for degraded levels, TAU is the control's frozen TAU_C of the same (sample, equation).

The deposited equation is read only for the verdict, L_dep, L*, k* and e. The candidate set, the
refit, the complexity order and the selection do not read it. Rationale: PySR constants are converged
in the tree's own parametrization, but the canonical skeleton can have more free coefficients than
the tree, so candidate and reference losses are compared after refitting both in skeleton space. At
the adopted control the median of L_dep / L* over the 111 pairs is 3.60 (maximum 1575), so the
earlier rule's floor is looser than the V5lex floor at most pairs. Because V5lex frees every
canonical coefficient, its family can be larger than the deposited parametric form (four coefficients
against one constant for the BIOMD0000001047 delta equations).

The test was implemented as `srcontrol/perturb_d_v5lex.py` and applied to the stored fits; the
search was not changed.

### 7.3 V5lex outcome classes

Every pair carries exactly one class (sigma* the deposited skeleton, k* = k(sigma*)):

| Class | Condition |
|---|---|
| R, recovered | the output skeleton equals sigma* |
| D, data-limited | some candidate skeleton other than sigma* has fewer free coefficients than k*, or k* coefficients and a lower refitted loss, and its refitted loss is within (1 + 1e-3) L* |
| S, search-limited | sigma* is not among the candidate skeletons and no D witness exists |
| F, refit-limited | sigma* is among the candidates, its refit from the candidate's start stopped above the floor, and no D witness exists |
| O, output step | sigma* was selected and the output step removed one of its terms |

Class D means that on these data, under this complexity measure, a different form with no more
coefficients fits at least as well; additional search cannot change the verdict. A D witness is
decided on the skeletons the search found. Under the implemented tie order, six noise-axis pairs
whose witness has exactly k* coefficients and a loss above the refitted deposited skeleton (within
the floor) are recorded as D; the written condition does not decide them from the stored quantities.

## 8. Degradation axes and their scoring

Each axis level changes exactly one property of the adopted control (m101-n40). The six axes are
replicate count N, initial-condition amplitude P = 25/d, measurement-time count M on the control's
window, measurement noise sigma, observation window [0, 100 dt_c / d], and central-difference step
q. Noise replaces each state value x by x (1 + sigma epsilon), epsilon ~ N(0, 1), one seeded
realization per (sample, model), the same epsilon at every sigma; the target is re-estimated from the
noisy states. Each ladder (4 to 8 levels, values, admissible range, range limit) was declared from a
no-fit pilot before any level was fitted.

Each level is fitted with the unchanged search (3 samples × 4 restarts) and scored by V5lex on its own
samples: L_dep, L* and the floor come from the level's own data; the output step uses the control's
frozen TAU_C of the same (sample, equation). With R_j the recovered pairs on sample j,

    loss = 1 - (R_80007 + R_80008 + R_80009) / 97

where 97 is the control's V5lex count. The reported level of an axis is the mildest level with loss
>= 0.75, with the next milder level as comparison; where no level reaches 0.75 and the range limit
was measured, the level with the largest loss (mildest of ties) is reported. Each level is also
scored in the earlier form (earlier rule with the control's target-error thresholds) for
comparison only. A pair is lost at a level when the control recovered it on the same sample and the
level did not; the gap analysis reads the V5lex class of each lost pair at the reported and
comparison levels from the stored per-pair records, without refitting.

## 9. Follow-up analysis of the 14 unrecovered pairs

The 14 pairs that the control does not recover under V5lex were re-derived from
`runs/perturb-d/v5lex/pairs.jsonl` (configuration m101-n40, verdict false) by
`hypotheses/cancer/scripts/extract_unrecovered.py`, which repeats the candidate refit, selection, output step
and class with the functions of `srcontrol/perturb_d_v5lex.py` and keeps the refitted coefficients
(`hypotheses/cancer/data/unrecovered.json`). Selected skeleton, loss, class and verdict reproduce the stored
record at 14 of 14 pairs. Each returned equation was screened in order: (1) the rate is finite and
sign-consistent for non-negative states; (2) its structural difference from the deposited equation
names a mechanism, not a series expansion or a rearrangement near equilibrium; (3) the same reading is
returned in more than one sample. Pairs failing (1) or (2) are excluded; pairs passing (1) and (2) but
not (3) are secondary.

One case, the normal-cell equation N of BIOMD0000001023 (Alharbi and Rambely 2020, Mathematics
8:1285), was analysed further. `hypotheses/cancer/scripts/simulate_case.py` reconstructs the initial
conditions from each sample's draw stream (child 9, kept draws 0-39, no failures), integrates the
deposited system and the system with the returned N equation with scipy LSODA (rtol 1e-11,
atol 1e-13) on the window and on 201 times over [0, 30] days, and evaluates the right-hand sides on
the stored rows (`hypotheses/cancer/data/case_1023.json`). The deviation of the returned equation from the
exact deposited right-hand side was compared row by row with the central-difference error
(target minus exact dN/dt), by correlation and least-squares slope through the origin. The leading
central-difference error is (h^2/6) d^3N/dt^3. The structural elements of the returned alternatives
were then compared with experimental literature, each record checked against PubMed or the publisher
record (`hypotheses/cancer/data/literature.json`); a modelling paper counts only where it fits a named
experimental data set. No fit was run in the follow-up.

## 10. Software and provenance

Python 3.11, pysr 2.3.0, libroadrunner 2.10.0, sympy 1.14.0, numpy 2.4.6, scipy 1.17.1.
`data/verify_manifest.py` checks `data/` against `data/MANIFEST.json` (22 files); the pinned files are
checked against `runs/perturb-c/models/MANIFEST.json`. Stored results record the sha256 of the
configuration and modules that produced them. The recorded module hashes are those of the modules as
they ran; the archived modules differ from them in comments, documentation strings and removed
bookkeeping code (records of module hashes kept outside the outputs, and their checks), not in what
they compute, so their current hashes differ from the recorded ones. Recorded hashes of data files
refer to the archived files.

## 11. Full-window study (`runs/perturb-e/`)

The model set, pairs, criterion, draw stream, integration, search c13 (four restarts per sample at
random_state j + 10 r), skeleton rule, V5lex test and outcome classes are those of sections 1, 2, 5,
6, 7.2 and 7.3. This section gives what differs.

### 11.1 Grids, samples and row sets

Candidate times are M uniform times t_k = k stop / (M - 1) on the full period [0, stop], a subset of
the 1601-point grid: M = 101 (grid indices 0, 16, ..., 1600) and M = 201 (indices 0, 8, ..., 1600).
Each draw is integrated by libroadrunner on the 1601-point grid and sampled at the candidate times;
the source samples keep all 1601 times of each kept trajectory for reporting and the reference error
only (`runs/perturb-e/control/source/`, N = 40). The M = 201 samples are the first 20 trajectories of
those sources at indices 0, 8, ..., 1600 (`runs/perturb-e/control/m201/source/`). The first two times
of every trajectory are dropped from the regression (rows t_2, ..., t_{M-1}); the target at those
rows is still formed from all M times. Rows per equation are N (M - 2): 3960 at M = 101, N = 40 and 3980
at M = 201, N = 20.

### 11.2 Finite-difference target of order p

At each sample time t_k the target uses the (p + 1)-point stencil of consecutive sample times
t_a, ..., t_{a+p}, a = min(max(k - p/2, 0), M - 1 - p): centred on t_k where it fits inside
t_0, ..., t_{M-1} and shifted to the nearest position inside at the ends. The weights are Fornberg
finite-difference weights exact for polynomials of degree <= p, evaluated at t_k
(`srcontrol/perturb_e_pilot.py`, `fornberg_weights`, `fd_operator_u`, `fd_target`; the M = 201
version is `srcontrol/perturb_e_m201.py`, `fd_target_m`). p = 2 is the second-order central
difference with one-sided 3-point ends (`srcontrol.estimate.central_operator`). The step variant of
the estimator axis uses the 9-point order-8 stencil of times spaced q steps, t_a, t_{a+q}, ...,
t_{a+8q}, a = min(max(k - 4q, 0), M - 1 - 8q), with weights evaluated at t_k
(`srcontrol/perturb_e_axes.py`, `step_operator_u`); q = 1 is the control operator and q <= 25 on 201
times. Operator check: for every p and model grid, the operator applied to s^k (s = t / stop,
k = 0, ..., p) must equal k s^(k-1) / stop to within 1e-9 of its maximum absolute value, and every
stencil index must lie inside the grid. The relative target error e is that of section 3.

### 11.3 Stage (a) pilot and carry rule

Before any fit, e and its structure (median e per kinetic class, pairs with e <= 0.05, median share of
the squared residual at the first and last retained times read against 1/(retained times), and the
count of pairs with negative lag-1 autocorrelation) were recorded for p in {2, 4, 6, 8} on the retained
rows, beside a reference e of the second-order central difference on the same trajectories'
1601-time states at the same retained times (reported only, never a target). The orders carried to
fitting are, among p in {4, 6, 8} whose median e over the 42 saturating pairs is below that of p = 2,
the at most two with the smallest saturating median e (ties by median e over all 111 pairs, then the
lower p). p = 2 is fitted at M = 101 as the second-order baseline and not at M = 201.

### 11.4 Candidate scoring, adoption and frozen thresholds

Each candidate is scored by V5lex on its own samples with its own thresholds (L*, floor
(1 + 1e-3) L*, TAU_L = max(1.49e-8, e)). The criterion margin is the pooled count minus (bar - 1) per
class; a bar is cleared at margin >= 1. For the adopted control the per-pair L_dep, L*, k*, floor and
TAU_C = max(1.49e-8, e) were written to `runs/perturb-e/control/fd8-m201/thresholds.json` and its
sha256 to `adopted.json` before any level was generated; the level score refuses a thresholds file
whose sha256 differs. Replicate fits of the control use random_state j + 10 r + 100 m, m in {1, 2}.

### 11.5 Perturbation axes relative to fd8-m201

Each level changes one property of the control and keeps the control's draws:

- replicate count N: the first N of the control's 20 trajectories of each sample (199 N rows);
- amplitude P = 25/d: the control draws scaled by 1/d, integrated on the 1601-point grid and sampled at
  the control's 201 times; failed draws replaced through the same stream (cap 10 N);
- measurement-time count M: M uniform times on [0, stop] forming a subset of the control's 201 times
  ((M - 1) divides 200; the 9-point stencil needs M >= 9), the order-8 target on the level's own M
  times, rows t_2, ..., t_{M-1};
- measurement noise sigma: each state value x replaced by x (1 + sigma epsilon), epsilon ~ N(0, 1)
  independent per value, one seeded realization per sample shared by its four restarts; the target is
  re-estimated from the noisy states;
- observation window d: 201 uniform times on [0, stop/d], the control draws integrated over that
  window, the order-8 target on the level's own times;
- estimator step q: the step variant of section 11.2 on the control's own 201 times.

Each ladder (4 to 8 levels, admissible range, range limit) was declared from a no-fit pilot that reads
no deposited equation, target error or score (`ladder.json`, `pilot/`) before any level of the axis
was generated. Each level is fitted with c13 (3 samples × 4 restarts) and scored by V5lex on its own
samples: L_dep, L* and the floor from the level's own data, the output step at the control's frozen
TAU_C of the same (sample, equation) (`srcontrol/perturb_e_level_score.py`). With R_j the recovered
pairs on sample j, loss = 1 - (R_80007 + R_80008 + R_80009) / 97, 97 the control's V5lex count. The
reported level is the mildest measured level with loss >= 0.75; where no level reaches 0.75 and the
range limit was measured, the measured level with the largest loss (the mildest of tied levels). The
comparison level is the next milder measured level. Branches recorded in each axis summary: b1, the
reported level has loss >= 0.75 and a comparison level exists; b2, no level reaches 0.75 and the range
limit is measured; b3, the mildest declared level has loss >= 0.75.

### 11.6 Gap analysis

A pair is lost at a level when the control recovered it on the same sample and the level did not.
Each lost pair at the reported and comparison levels carries its V5lex class and the quantities that
decide it, read from the level's stored per-pair records (no refit): L*, k*, the selected skeleton
with its coefficient count and L / L*, whether the deposited skeleton is among the candidates and its
refitted L / L*, and for class D the witness skeleton (`srcontrol/perturb_e_gap_classes.py`). The
class conditions of section 7.3 are also evaluated independently from the recorded quantities; the
ambiguous count is the number of lost pairs whose class is missing or whose conditions hold for two
or more classes.

### 11.7 Literature evaluation of unrecovered equations

Scope: the equations with at least one pair not recovered under V5lex at fd8-m201, and for each every
distinct V5lex-selected skeleton of its unrecovered pairs. Each alternative receives one verdict under
this rule, fixed before any search:

- supported, when a retrieved peer-reviewed source reports measurements of the modelled process (in
  the modelled system or one the source states is comparable) that the alternative's functional form
  describes and the source attributes to that form, or fits that form to such measurements;
- contradicted, when a retrieved source reports measurements the alternative's form cannot describe
  (a measured dependence the form lacks, or carries with the opposite sign or curvature);
- not supported, when retrieved sources report data on the process but give no evidence for the form;
- insufficient, when the recorded search finds no source with data on the process.

Each verdict records the term-by-term difference between the alternative and the deposited skeleton,
the deposited model's primary publication with its stated basis for the deposited rate law, the
searches (date, query, hit count) and, for each cited source, its PMID or DOI, a quoted passage from
the retrieved abstract or full text and the reading. Sources are cited only from retrieved text. Each
cited (source, passage) pair was retrieved a second time and its title and passage compared
(`citation_check.json`). A verdict changes no recovered count.
