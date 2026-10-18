# Study

The sequence of experiments, each with question, design, archive directory and measured result.
Definitions (model set, pairs, estimator, search, recovery tests, classes, loss) are in
`docs/methods.md`. Counts are summed over the three samples (root seeds 80007, 80008, 80009) and
given as mass action / saturating (MA / SAT). The recovery criterion is at least 52 of 69 MA and at
least 32 of 42 SAT pairs (more than 0.75 of each class).

Sections 2 to 11 report the early-window study (`runs/perturb-d/`, control m101-n40, central-difference
target) and its follow-up. Sections 12 to 16 report the full-window study (`runs/perturb-e/`, control
fd8-m201, finite-difference targets of order up to 8 on the full period [0, stop]), which uses the
same model set, samples' draw stream, search c13 and V5lex test.

## 1. Reference points from earlier work

None was re-run. The first two used a previous ten-model set (38 equations, 114 pairs: 66 MA,
48 SAT) that shares six models with this one.

- Exact dx/dt from the simulator, 51 times, P = 50, N = 10: 105 of 114 (66 / 39). Data:
  `runs/g4/prod2-score/pooled_score.json`.
- Gaussian-process estimate of dx/dt, 51 times, P = 50, N = 10, earlier rule: 62 of 114 (50 / 12).
  Data: `runs/perturb-b/control/gp_ls0.05_no_t0/score/rule-relative-k1/pooled_score.json`.
- 1601-time reference configuration (M = 1601 on [0, stop], N = 10, P = 25, central difference at
  h = dt, first time dropped, 4000 rows per equation; this model set): earlier rule 99 of 111
  (63 / 36), replicates 99 / 101 / 100 (sd 1.0); V5lex 101 (63 / 38). Median target error
  1.81 × 10^-4 (MA) and 8.71 × 10^-5 (SAT). Data: `runs/perturb-c/control/`, `runs/perturb-c/reps/summary.json`.
- Its full-window measurement-time axis, scored against the 1601-time thresholds: M = 801 14 of 99
  control-recovered pairs, M = 401 3, M = 201 2, M <= 101 0; median e 0.036 (M = 101), 0.095 (51),
  0.228 (26), 0.918 (11). Data: `runs/perturb-c/m/`.

Question of the study: does a configuration with far fewer times meet the criterion, and, relative
to such a configuration, how far does each of six degradations of the data reduce recovery?

## 2. Full-window screen

**Question.** Can the reference configuration, reduced to 11, 51 or 101 times on [0, stop], meet the
criterion if the replicate count or the amplitude changes?

**Design.** M in {11, 51, 101} × N in {10, 50, 100} × P = 25/d, d in {1, 2, 5, 10}: 36 configurations,
all else at the reference value; 100 to 10000 rows per equation under the fixed 180 s budget. The
three at N = 10, P = 25 are the earlier M = 11, 51, 101 levels, re-scored from stored fits (24 of 24
compared entries reproduced); 33 were fitted. Scored with own thresholds (earlier rule), against the
1601-time thresholds, and under V5lex.

**Data.** `runs/perturb-d/screen/` (configuration list `generation-r1.json`, `summary.json`);
re-used fits `runs/perturb-c/m/`.

**Result.** No configuration meets the criterion under any scoring.

| M | Median e | Earlier rule, best MA / best SAT | V5lex, best MA / best SAT |
|---|---|---|---|
| 11 | 0.915 to 0.918 | 1 / 0 | 1 / 0 |
| 51 | 0.076 to 0.099 | 42 / 10 | 49 / 12 |
| 101 | 0.0253 to 0.0367 | 49 / 15 | 56 / 23 |

Against the 1601-time thresholds the maxima are 2 / 1. Under V5lex 10 of the 12 M = 101
configurations reach the MA threshold; SAT stays at 7 to 23 at M = 51 and 101. Target error falls
with M and changes little with N or d; N = 50 to 100 changed the earlier-rule count by at most 5.
Most V5lex-unrecovered pairs are class D: 1305 of 1329, 577 of 708 and 269 of 478 at M = 11, 51, 101.

The stored full-window fits at M = 201, 401, 801, re-scored with their own thresholds (earlier rule),
give 56 / 22, 59 / 22 and 62 / 28: the SAT threshold is not reached below M = 1601. A V5lex prototype
gives 63 / 33 at M = 801. Data: `runs/perturb-d/m-own-thresholds/`; prototype
`runs/perturb-d/v5lex-prototype/`.

## 3. Early-window configurations

**Question.** Does keeping the reference spacing dt_c and shortening the window meet the criterion?

**Design.** First M times of the 1601-point grid, M in {51, 101, 201}, N = 4000 / (M - 1), P = 25:
m51-n80 (window stop/32), m101-n40 (stop/16), m201-n20 (stop/8). Stages: (a) target error without
fits; (b) local fits of the 14 SAT equations, one restart per sample, with the reference fitted the
same way; (c) full fits of at most two configurations. The generator reproduced the reference samples
at the shared times at 90 of 90 (M, seed, model) rows.

**Data.** `runs/perturb-d/early/` (`pilot.json`, `local-pilot.json`, `local/`, `m51-n80/`,
`m101-n40/`, `m201-n20/`, `summary.json`).

**Result.** (a) Median e / e_reference is 1.03 to 1.28 (SAT) and 2.5 to 3.3 (MA), against 59.5 to 233
on the full window at M = 101 and 201; m101-n40 median e is 4.34 × 10^-4 (MA) and 8.57 × 10^-5 (SAT).
(b) Local SAT counts: reference 22, m51-n80 23, m101-n40 23 of 42; both carried (threshold 18);
m201-n20 not fitted. (c) Earlier rule: m51-n80 61 / 26, m101-n40 61 / 29; SAT threshold missed by 6
and 3. Twelve SAT losses are the BIOMD0000001047 delta equations on all samples of both: the deposited
skeleton is on the front at a refitted loss equal to L*, but the floor L_dep is 6.3 to 8.5 times L*,
and a 7-node tree c / n_i^2 - delta_i (loss 2.3 to 4.1 times L*) is selected. On the early window
n_i^2 >= 0.56 against the half-saturation constant 0.01; at the reference it reaches 1.02 × 10^-4.

## 4. Weak-form target

**Question.** Does a weak-form (integral) target allow the full window at M = 51 or 101?

**Design.** M in {51, 101}, N = 4000 / (M - 1), H in {3, 5, 8} (methods section 4). Gate to local
fits: median SAT e_w / e_reference <= 2; gate to full fits: local SAT count >= 18 of 42.

**Data.** `runs/perturb-d/weak/`; rate probe `runs/perturb-d/weak-form-probe/`.

**Result.** Gate statistic at H = 8: 3.64 and 3.17 under the first normalization, 1.9887 and 0.9746
after correction (central-difference ratio at the same M: 870 and 224). Local fits recovered 0 of 42
SAT pairs at both M, against 22 to 23 for the pointwise target. At 30 of 42 (M = 51) and 38 of 42
(M = 101) pairs no front row reached L_dep. The weak-form search evaluated 908 expressions per second
against 2.13 × 10^4 for the pointwise search (factor 23), so under the 180 s budget the result does
not separate the target from the search budget. The route was not pursued further.

## 5. Alternative search engine

A JAX-based genetic-programming library (Kozax 0.1.5) was evaluated on the reference samples with the
same scorer. At 10 s per equation it recovered 5 of 23 MA pairs (one sample) and 1 of 42 SAT pairs,
against 19 and 24 for one PySR restart; at 180 s on 9 selected pairs, 2 of 9. It was not adopted; the
search stayed c13 throughout. No data from it are archived.

## 6. Change of recovery test to V5lex

**Question.** Is an unrecovered pair limited by the search or by the data?

**Observations.** Refitting the literals of recovered trees changed their loss by a median factor of
1.000000 (383 SAT, 1341 MA rows): PySR constants are converged in the tree's parametrization.
L* < L_dep at 4329 of 4329 pairs. Where the deposited skeleton is a candidate, its refit reaches L*
within tolerance at 1795 of 1795 pairs. The V5lex test (methods section 7.2) followed and was applied
to the stored fits, search unchanged.

**Data.** `runs/perturb-d/v5lex/` (`pairs.jsonl`, `summary.json`): 39 configurations, 4329 pairs.

**Result.**

| Configuration | Earlier rule | V5lex | V5lex of 111 | V5lex D, S (MA; SAT) |
|---|---|---|---|---|
| 1601-time reference | 63 / 36 | 63 / 38 | 101 | 3, 3; 0, 4 |
| m51-n80 | 61 / 26 | 61 / 36 | 97 | 5, 3; 1, 5 |
| m101-n40 | 61 / 29 | 61 / 36 | 97 | 6, 2; 1, 5 |
| full window m101-n100-d1 | 48 / 13 | 55 / 23 | 78 | 7, 7; 12, 7 |

F and O are 0. Both early-window configurations meet the criterion; all 12 BIOMD0000001047 delta pairs
select the deposited skeleton. The implementation reproduced the prototype in every count, verdict,
skeleton and class.

**Sensitivity.** V5lex was specified on the fits it then judged, after the earlier rule had failed on
them, and its tie order (node count before loss) was chosen after a loss-ordered variant had been
computed. With ties by loss the early-window configurations give 60 / 33 and 58 / 33; tolerances
10^-6 to 10^-1 change their SAT counts by at most 1.

## 7. Adopted control: m101-n40

First 101 times of the 1601-point grid, window [0, stop/16]; N = 40 at P = 25; central difference at
h = dt_c; 4000 rows per equation. V5lex 97 of 111 (61 / 36; per sample 33 / 32 / 32); earlier rule 90
(61 / 29). All pairs of 156, 229, 275, 292 and 1047 are recovered; unrecovered: 5 of 15 (413), 3 of 9
(1023), 4 of 9 (891), 1 of 6 (897), 1 of 9 (900). Per-pair reference quantities were frozen before any
level was generated: median L_dep 1.09 × 10^-7, L* 2.33 × 10^-8, L_dep / L* 3.6 (max 1575), TAU_C
2.42 × 10^-4 (3.53 × 10^-5 to 0.633). Re-scoring the control with the level-scoring code reproduced
61 / 36 at 111 of 111 pairs.

**Data.** `runs/perturb-d/control/` (`adopted.json`, `m101-n40/thresholds.json`); samples and fits
`runs/perturb-d/early/m101-n40/`.

## 8. Six degradation axes

**Question.** Relative to m101-n40, how far does each single degradation reduce recovery?

**Design.** One property changed per level; ladders declared from no-fit pilots before fitting;
44 levels × 12 fits; V5lex with the level's own floor and the control's TAU_C; loss = 1 - count / 97.

**Data.** `runs/perturb-d/axes/<axis>/`, axis in {n, p, m, noise, window, estimator}
(`ladder.json`, `pilot/`, levels, `summary.json`); `runs/perturb-d/axes/generation.json`.

**Result.** V5lex count of 111 and loss, mildest level first; (c) comparison, (r) reported level.

| Axis (control) | Levels: count, loss |
|---|---|
| N (40) | 30: 100, -0.031; 20: 97, 0; 10: 99, -0.021; 6: 92, 0.052; 4: 89, 0.082; 3: 88, 0.093; 2 (c): 84, 0.134; 1 (r): 66, 0.320 |
| d, P = 25/d (1) | 2: 86, 0.113; 4: 84, 0.134; 8: 87, 0.103; 16: 84, 0.134; 32: 83, 0.144; 128 (c): 85, 0.124; 500 (r): 76, 0.216 |
| M (101) | 51: 88, 0.093; 26: 81, 0.165; 21: 82, 0.155; 11: 73, 0.247; 6: 46, 0.526; 5 (c): 41, 0.577; 3 (r): 16, 0.835 |
| Noise sigma (0) | 2^-14: 89, 0.082; 2^-12: 82, 0.155; 2^-10: 72, 0.258; 2^-8: 64, 0.340; 2^-7: 45, 0.536; 2^-6 (c): 34, 0.649; 2^-4 (r): 6, 0.938; 2^-1: 0, 1.000 |
| Window d, [0, 100 dt_c / d] (1) | 2: 99, -0.021; 4: 101, -0.041; 8: 99, -0.021; 16 (c): 98, -0.010; 32 (r): 96, 0.010; 62.5: 98, -0.010 |
| Step q, h = q dt_c (1) | 2: 92, 0.052; 3: 85, 0.124; 4: 82, 0.155; 6: 75, 0.227; 8: 72, 0.258; 12: 64, 0.340; 20 (c): 35, 0.639; 33 (r): 23, 0.763 |

Three axes cross 0.75: M (at M = 3), noise (between 2^-6 and 2^-4) and step (at q = 33, the largest
step with a stencil at every point). Replicate count, amplitude and window do not reach it at their
range limits. On the amplitude axis every level is 10 or more counts below the control's replicate
range, with the loss in SAT (18 to 26 of 42). On the M axis rows per equation are 40 (M - 1), so time
and row count change together; SAT falls 27, 21, 20, 18, 3, 2, 0. The mildest noise level raises the
median e to 1.05 × 10^-2 (43 times the control's). Window counts (96 to 101) are within one count of
the control's replicate range: no effect is resolved. The 1601-time reference axes (earlier rule,
loss = 1 - count / 99) reported N = 4 (0.253), d = 8 (0.131), M = 801 (0.859), sigma = 0.5 (1.000),
window stop/1000 (0.293) and q = 2 (0.859). At stop/1000, m101-n40 loses -0.010. The comparison is
descriptive: the floor there was fixed at the control's L_dep, here it is the level's own L*.

## 9. Replicate variance at the control

**Design.** Two further fits of the control at random_state j + 10 r + 100 m, m = 1, 2 (24 fits).

**Data.** `runs/perturb-d/control/m101-n40/reps/`.

**Result.** V5lex 97 (61 / 36), 100 (61 / 39), 100 (62 / 38): mean 99.00, sd 1.73. Earlier rule 90
(61 / 29), 92 (61 / 31), 89 (61 / 28): mean 90.33, sd 1.53. The SAT threshold holds in every V5lex
replicate and fails in every earlier-rule replicate. Axis levels have one realization; differences of
about 3 counts are not resolved.

## 10. Gap analysis by V5lex outcome class

**Question.** Are the pairs lost at the reported and comparison levels limited by the data or by the
search?

**Data.** `runs/perturb-d/axes/gap/` (`class_counts.json`).

**Result.** 523 lost pairs (230 MA, 293 SAT): 454 D, 69 S, 0 F, 0 O; each carries one class.

| Level (reported / comparison) | Lost | D | S | Median L* of lost pairs |
|---|---|---|---|---|
| N = 1 / 2 | 32 / 15 | 17 / 7 | 15 / 8 | 2.92 × 10^-9 / 3.17 × 10^-9 |
| d = 500 / 128 | 22 / 16 | 12 / 11 | 10 / 5 | 3.06 × 10^-9 / 2.31 × 10^-9 |
| M = 3 / 5 | 81 / 56 | 77 / 53 | 4 / 3 | 0.0542 / 0.00687 |
| sigma = 2^-4 / 2^-6 | 91 / 63 | 91 / 60 | 0 / 3 | 0.993 / 0.861 |
| window d = 32 / 16 | 6 / 5 | 3 / 5 | 3 / 0 | 2.00 × 10^-7 / 5.49 × 10^-8 |
| q = 33 / 20 | 74 / 62 | 70 / 48 | 4 / 14 | 0.0876 / 0.0138 |

On the noise, M and step axes almost all lost pairs are D; at the noise levels the refitted deposited
skeleton leaves most of the target variance unexplained, so no form is singled out. On the N and
amplitude axes the deposited skeleton fits closely (L* about 3 × 10^-9) but another skeleton with no
more coefficients fits as well (D), or the search did not find it (S). 55 of the 69 S pairs are SAT.

## 11. Follow-up: the 14 unrecovered pairs of the control

**Question.** Does each returned equation describe a nameable mechanism, and is one supported
experimentally?

**Data.** `hypotheses/cancer/data/` (`unrecovered.json`, `case_1023.json`, `literature.json`); the
re-derivation reproduces the stored record at 14 of 14 pairs.

**Screen.** 14 pairs (8 MA, 6 SAT; 7 D, 7 S). 9 have no admissible reading: 5 in BIOMD0000000413 with
rates diverging as a species tends to 0, a polynomial series of a saturating term (891 u), removal of
the effector death rate at high tumor burden (897 E), and 2 with a T-cell-independent negative flux
(891 w). 2 are nameable but single-sample (891 w s80008, 900 C s80007). 3 are BIOMD0000001023 N, lost in
all samples.

**Case BIOMD0000001023 N.** Deposited dN/dt = r N (1 - beta1 N) - eta N I - gamma N T (k* = 4).
Returned: A1 (s80008, D, k = 4), N (r - gamma T - eta I) / (1 + N/K), K = 2390; A2 (s80007, s80009,
S, k = 5), r N - b N^2 - gamma N T (1 - N/K_T) - eta N I, K_T = 1284 and 1283. A3,
N (r - gamma T - eta I - c N) / (1 + N/K), K = 1236, was on the s80007 candidate set at k = 5 but A2
was selected (15 against 17 nodes). The per-capita constants r, gamma, eta are kept to 3 to 4
significant figures. Over the observed N range (0.039 to 1.24) N/K <= 5.2 × 10^-4. The returned
equations deviate from the exact deposited right-hand side by 1.27 × 10^-4 to 1.29 × 10^-4 relative
RMS, the size of the target error (1.30 × 10^-4 to 1.33 × 10^-4), and the deviation correlates with
the central-difference error row by row at r = 0.93 to 0.98 (slope 0.91 to 0.96): the alternatives
absorb estimator error.

**Literature.** Tumor-induced loss saturating in normal-cell density is supported by six experimental
studies of bounded-range suppression of normal neighbours (three mouse intestine, three Drosophila);
none measures the functional form. Bounded per-effector immune killing is contested. A finite
carrying capacity is measured in five studies, contradicting A1. A2, read as the first-order form of
the saturation (N << K_T), is defensible as a hypothesis; A1 is not. The data cannot discriminate any
alternative from the deposited equation; the discriminating measurement is the per-normal-cell loss
rate at fixed tumor load across a 10^2 to 10^3-fold range of normal-cell density.

## 12. Full-window candidates with higher-order finite-difference targets

**Question.** Does a configuration that samples the full period [0, stop] at far fewer than 1601
times meet the criterion when the target is a finite difference of order p > 2 on the sample's own
times?

**Design.** Candidate times are uniform on [0, stop] and a subset of the 1601-point grid. Round 1:
M = 101 (grid indices 0, 16, ..., 1600), N = 40. Round 2: M = 201 (indices 0, 8, ..., 1600), N = 20;
its samples are the first 20 replicates of round 1 at the round-2 times. P = 25 in both rounds. The
target is the order-p finite difference on the sample's own times (methods section 11.2),
p in {2, 4, 6, 8}; rows t_0 and t_1 of each replicate are dropped (3960 and 3980 rows per equation).
Stage (a), no fits: target error and its structure for every p. Orders carried to fitting: among
p in {4, 6, 8} whose saturating median e is below that of p = 2, the two with the smallest saturating
median e. Stage (b): fits (c13, 4 restarts per sample) of p = 2 and the carried orders at M = 101, and
of the carried orders at M = 201, each scored by V5lex with its own thresholds.

**Data.** `runs/perturb-e/control/` (`pilot.json`, `pilot-r1.json`, `m201/pilot.json`,
`diagnostics/drop_leading.json`, `fd<p>-t2/`, `fd<p>-m201/`, `v5lex/`, `summary.json`); source
samples `source/` (N = 40, all 1601 times) and `m201/source/` (N = 20).

**Result.** Stage (a), median e (MA / SAT):

| Grid, rows | p = 2 | p = 4 | p = 6 | p = 8 | 1601-time reference |
|---|---|---|---|---|---|
| M = 101, t_1..t_100 | 4.03e-2 / 2.22e-2 | 5.35e-3 / 1.97e-3 | 2.86e-3 / 4.41e-4 | 1.37e-3 / 3.64e-4 | 1.53e-4 / 9.29e-5 |
| M = 101, t_2..t_100 | 1.78e-2 / 2.77e-2 | 4.65e-3 / 1.92e-3 | 1.69e-3 / 3.92e-4 | 4.73e-4 / 1.88e-4 | 1.07e-4 / 1.12e-4 |
| M = 201, t_2..t_200 | 8.84e-3 / 5.88e-3 | 7.80e-4 / 1.51e-4 | 5.18e-5 / 1.97e-5 | 3.20e-5 / 1.88e-5 | 1.40e-4 / 9.44e-5 |

The 1601-time reference is the second-order difference on the same replicates' 1601-time states at
the same retained times; it is reported only and is never a target. Orders 8 and 6 were carried in
every stage-(a) record. On rows t_1..t_100 the residual of the higher orders concentrates at t_1:
median share of the squared residual 0.915 at p = 8 (0.477 at p = 2; 0.01 for an even spread). With t_1
dropped the order-8 median e falls from 7.87e-4 to 2.89e-4 (`diagnostics/drop_leading.json`), and the
fitted candidates use rows from t_2. The operator check (polynomial exactness to 1e-9 of scale and
stencil indices inside the grid) passed for every p on both grids.

| Candidate | M, N | Rows per equation | V5lex MA / SAT | Per sample (overall) | Criterion |
|---|---|---|---|---|---|
| fd2-t2 | 101, 40 | 3960 | 55 / 18 | 23 / 25 / 25 | no |
| fd8-t2 | 101, 40 | 3960 | 59 / 30 | 30 / 29 / 30 | no |
| fd6-t2 | 101, 40 | 3960 | 59 / 26 | 28 / 28 / 29 | no |
| fd8-m201 | 201, 20 | 3980 | 60 / 37 | 32 / 32 / 33 | yes |
| fd6-m201 | 201, 20 | 3980 | 60 / 37 | 33 / 31 / 33 | yes |

No M = 101 candidate reaches the saturating bar (best 30 of 42). Both M = 201 candidates meet the
criterion with margins 9 (MA) and 6 (SAT) above the bars minus one; they agree in verdict and class at
109 of 111 pairs. Unrecovered pairs by class: fd2-t2 22 D, 16 S; fd8-t2 10 D, 12 S; fd8-m201 6 D, 8 S;
F and O are 0 at every candidate. BIOMD0000000292 draws / failures / kept trajectories: 48 / 8 / 40,
48 / 8 / 40, 43 / 3 / 40 (round 1) and 22 / 2 / 20, 27 / 7 / 20, 23 / 3 / 20 (round 2); every other
model had no failure.

## 13. Adopted control: fd8-m201

M = 201 uniform times on [0, stop] (grid indices 0, 8, ..., 1600), N = 20, P = 25, order-8 finite
difference on the sample's own 201 times (9-point stencils), rows t_2..t_200 (3980 rows per equation).
It was chosen on 2026-10-17 from the two passing candidates; its median e is 2.39e-5 overall and
1.88e-5 saturating, against 4.28e-5 and 1.97e-5 for fd6-m201. V5lex 97 of 111 (60 / 37; per sample
32 / 32 / 33).

The 14 unrecovered pairs belong to 5 equations: BIOMD0000000292 ATP (D on all three samples),
BIOMD0000001023 Normal_cells (D, three samples), BIOMD0000000413 auxinTIR1 (S, three samples),
BIOMD0000001023 Immune_cells (S, three samples) and BIOMD0000000900 C (S on s80007 and s80008).

Per-pair reference quantities, frozen before any level was generated: median L_dep 5.71e-10,
L* 5.71e-10, L_dep / L* 1.02 (maximum 2.01); TAU_C = e at all 111 pairs (none at the 1.49e-8 floor),
median 2.39e-5 (3.36e-6 to 9.87e-3).

Replicate fits at random_state j + 10 r + 100 m, m = 1, 2 (24 fits): V5lex 98 (60 / 38) and 95 (60 / 35)
beside 97; mean 96.67, sd 1.53, range 3.

**Data.** `runs/perturb-e/control/adopted.json`, `fd8-m201/thresholds.json`, `fd8-m201/reps/`
(`summary.json`), `v5lex/m201/pairs.jsonl` (config_id fd8-m201).

## 14. Six perturbation axes relative to fd8-m201

**Question.** Relative to fd8-m201, how far does each single change of the data reduce recovery?

**Design.** One property of the control changed per level (methods section 11.5): replicate count N
(the first N of the control's 20 replicates), amplitude P = 25/d, measurement-time count M (M uniform
times on [0, stop] that are a subset of the control's 201 times), measurement noise sigma, observation
window (201 uniform times on [0, stop/d]) and estimator step q (the 9-point stencil spaced q stop/200).
Ladders were declared from no-fit pilots before any level was fitted; 45 levels × 12 fits; level
score V5lex with the level's own floor and the control's TAU_C; loss = 1 - count / 97.

**Data.** `runs/perturb-e/axes/<axis>/` (`ladder.json`, `pilot/`, one directory per level,
`summary.json`); `runs/perturb-e/axes/generation.json`.

**Result.** V5lex count of 111 and loss, mildest level first; (c) comparison, (r) reported level.

| Axis (control) | Levels: count, loss |
|---|---|
| N (20) | 15: 97, 0.000; 10: 98, -0.010; 6: 96, 0.010; 4: 99, -0.021; 3: 95, 0.021; 2 (c): 94, 0.031; 1 (r): 90, 0.072 |
| d, P = 25/d (1) | 2: 97, 0.000; 4: 91, 0.062; 8: 95, 0.021; 16 (c): 90, 0.072; 32 (r): 86, 0.113; 128: 92, 0.052; 500: 91, 0.062 |
| M (201) | 101: 88, 0.093; 51: 67, 0.309; 41: 61, 0.371; 26: 45, 0.536; 21 (c): 34, 0.649; 11 (r): 17, 0.825; 9: 6, 0.938 |
| Noise sigma (0) | 2^-14: 95, 0.021; 2^-12: 82, 0.155; 2^-10: 70, 0.278; 2^-9: 66, 0.320; 2^-8: 60, 0.381; 2^-7 (c): 43, 0.557; 2^-5 (r): 7, 0.928; 2^-1: 1, 0.990 |
| Window d, [0, stop/d] (1) | 2: 99, -0.021; 4: 103, -0.062; 8: 100, -0.031; 16 (c): 103, -0.062; 32 (r): 97, 0.000; 62.5: 104, -0.072; 250: 102, -0.052; 1000: 97, 0.000 |
| Step q, spacing q stop/200 (1) | 2: 88, 0.093; 3: 79, 0.186; 4: 76, 0.216; 6: 67, 0.309; 8: 56, 0.423; 12 (c): 39, 0.598; 16 (r): 20, 0.794; 25: 7, 0.928 |

Three axes cross 0.75: M (between 21 and 11), noise (between 2^-7 and 2^-5) and step (between 12 and
16). Replicate count, amplitude and window do not reach 0.75 at their range limits (N = 1, d = 500,
d = 1000); their reported level is the level with the largest loss (for the window, the milder of the
tied levels d = 32 and d = 1000). Every M below 201 and the step q = 2 miss the saturating bar
(M = 101 and q = 2 both 58 / 30). N = 4 and N = 3 give 99 and 95, against the control replicate range
95 to 98. Every window level recovers 97 to 104 pairs; MA rises from 60 to 63 to 66 and SAT ranges
from 31 to 40. On the amplitude axis the loss is not monotone in d (d = 128 and d = 500 recover 92 and
91, d = 32 recovers 86). Median e rises from 2.92e-4 (M = 101) to 0.96 (M = 11), from 7.7e-3
(sigma = 2^-14) to 1.00 (sigma = 2^-1) and from 6.6e-4 (q = 2) to 0.78 (q = 25); on the N, amplitude
and window axes it stays between 1.6e-5 and 4.5e-5 (control 2.39e-5).

## 15. Gap analysis by V5lex outcome class, full-window axes

**Data.** `runs/perturb-e/axes/gap/class_counts.json`.

**Result.** 462 lost pairs at the 12 reported and comparison levels (231 MA, 231 SAT): 400 D, 62 S,
0 F, 0 O; each carries one class (ambiguous count 0; 2 pairs with a condition not evaluable from the
stored quantities, recorded D).

| Level (reported / comparison) | Lost | D | S | Median L* of lost pairs |
|---|---|---|---|---|
| N = 1 / 2 | 9 / 4 | 3 / 0 | 6 / 4 | 2.24e-9 / 3.03e-8 |
| d = 32 / 16 | 11 / 7 | 1 / 0 | 10 / 7 | 1.07e-9 / 7.17e-10 |
| M = 11 / 21 | 80 / 63 | 73 / 51 | 7 / 12 | 0.407 / 0.0372 |
| sigma = 2^-5 / 2^-7 | 90 / 54 | 90 / 49 | 0 / 5 | 0.951 / 0.523 |
| window d = 32 / 16 | 7 / 2 | 7 / 1 | 0 / 1 | 9.97e-9 / 6.34e-10 |
| q = 16 / 12 | 77 / 58 | 72 / 53 | 5 / 5 | 0.201 / 0.133 |

On the M, noise and step axes almost all lost pairs are D, with median L* of 0.037 to 0.95: the
refitted deposited skeleton leaves part of the target variance unexplained, and another skeleton with
no more coefficients fits as well. On the N and amplitude axes most lost pairs are S, with median L*
of 7.2e-10 to 3.0e-8: the deposited skeleton fits closely and the search did not return it. The 7 pairs lost at window d = 32 are saturating D pairs (BIOMD0000001047 delta1 on three samples
and delta2 on two, BIOMD0000000891 w on two).

## 16. Literature evaluation of the equations unrecovered at fd8-m201

**Question.** Is any alternative equation selected for an unrecovered equation supported by
published measurements of the modelled process?

**Design.** Scope: the 5 equations with an unrecovered pair at fd8-m201 and every distinct
V5lex-selected skeleton of those pairs (11 alternatives; the recorded D witnesses equal the selected
skeletons). Each alternative receives one verdict under a rule fixed before the search (methods
section 11.7). Sources were retrieved from PubMed and publisher pages; each citation carries its PMID
or DOI, a quoted passage and the reading. The 22 cited (source, passage) pairs were re-retrieved and
matched (22 of 22).

**Data.** `runs/perturb-e/literature/` (`alternatives.json`, `eq/<model>__<variable>.json`,
`evaluation.json`, `citation_check.json`).

**Result.** 8 contradicted, 3 not supported, 0 supported, 0 insufficient.

| Equation (class, pairs) | Alternatives: verdicts | Basis (PMID) |
|---|---|---|
| BIOMD0000000292 ATP (D, 3) | a1, a2: contradicted | a1 has no NADPH term, while the NADPH and redox dependence of photophosphorylation is measured (1746, 24408259); a2 has no X term, while the phosphoribulokinase rate depends on ribulose 5-phosphate (16667433, 1645355, 8626451) |
| BIOMD0000001023 Normal_cells (D, 3) | a1, a2, a3: contradicted | none has zero net growth at a finite normal-cell density with T = I = 0, while normal human and hamster cells arrest at a saturation density in culture (9326449, 3531217, 1171694) |
| BIOMD0000000413 auxinTIR1 (S, 3) | a1, a2, a3: contradicted | a1 and a2 contain no TIR1 term and a3 no term in which TIR1 and auxin enter jointly, while auxin binding is eliminated without TIR1/AFB and saturable in auxin with TIR1 present (15917797, 22466420, 22246322) |
| BIOMD0000001023 Immune_cells (S, 3) | a1, a2: not supported | the sources report tumour-immune data but no evidence for the selected forms (8186756, 16140967, 28397821) |
| BIOMD0000000900 C (S, 2) | a1: not supported | tumour growth-law studies compare eight growth laws on measured growth curves; none fits or attributes data to the rational per-capita form (25167199, 25081547) |

Limits: much of the evidence is read from abstracts; several publisher pages returned HTTP 403; the
Normal_cells verdicts rest on in vitro cultures. No search, threshold, count, verdict or class of the
recovery test changes.
