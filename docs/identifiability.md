# Identifiability of the stratum A skeletons

This document defines the per-term and per-equation identifiability verdict computed by
`srcontrol/identifiability.py` from a synthetic data sample, states its thresholds and their
reasoning, reports the alternatives compared, and lists known limitations.

```bash
.venv/bin/python -m srcontrol.identifiability --sample runs/samples/<name> [--out <path under runs/>]
# writes runs/identifiability/<name>/identifiability.json
```

## Purpose

Recovery is judged by skeleton equality (`srcontrol/recovery.py`). A search fits dx/dt of one
species (target y) from the states of all dynamic species of the model (inputs). The verdict asks:
does the sample pin down the deposited skeleton, or could another skeleton of the same or smaller
size fit the sample equally well at float64 precision? An equation the data cannot pin down is
data-limited; its non-recovery by any search is not evidence against the search.

The metric is a diagnostic. It uses the deposited equation (`data/models.json` `deposited_rhs`)
and does not inform the search configuration.

## Definition

### Sensitivity columns

Take the deposited canonical form N(x)/D(x) with monic D (`canonical_form()`). Every term t has a
coefficient phi_t (the lead of D has phi = 1) and a monomial m_t(x). Over the n pooled sample rows
(all replicates, all times), each term has a column

| term position | column h_t (length n) |
|---|---|
| numerator | m_t(x) / D(x) |
| denominator | -y m_t(x) / D(x) |

h_t is the derivative of y = N/D with respect to the coefficient of term t, evaluated at the
deposited coefficients (the Jacobian, or sensitivity, column). The linear relation
sum_t phi_t h_t = N/D - y = 0 holds on noise-free data. It is the linearization y D = N named in
the task, with every row divided by D(x). The division makes every residual below a residual in
y itself, to first order: for a competing skeleton N'/D' with D' close to D,
(y D' - N')/D = (y - N'/D') D'/D. For a polynomial skeleton D = 1 and the columns are the monomials.
The column y used is the sample's roadrunner dx/dt, not the deposited expression; the file
records their disagreement per equation (`consistency_residual`, ‖sum_t phi_t h_t‖ / ‖y‖; at most
9.2e-14 on the M = 101 sample and 1.3e-13 on the M = 1001 sample).

### Reference term

One coefficient must be held fixed to set the scale of N/D. For every term k other than the lead
of D, the reference r is the lead of D (the monic convention). For the lead of D itself, the
reference r is the other denominator term with the largest |phi_t| ||h_t||; if D has no other
term, the numerator term with the largest |phi_t| ||h_t||. A polynomial skeleton has D = 1, which
is the reference and is not assessed.

### Library of alternatives

The search can put in a term the deposited equation does not have. The library is fixed and
model-agnostic: every monomial in all dynamic species of the model with total degree at most the
maximum total degree of any term of the skeleton (numerator or denominator), including the
constant 1. Each library monomial m is an alternative in numerator position (column m/D) unless
the skeleton's numerator has it, and, for a rational skeleton, also in denominator position
(column -y m/D) unless the skeleton's denominator has it. The number of alternatives per equation
ranges from 1 (BIOMD0000000292 NADPH: degree 1, and only X is absent from the skeleton) to 107
(BIOMD0000000216 M).

### Per-term quantities

All angles are computed on unit-norm columns; `span` is the column span.

| quantity | definition | JSON field |
|---|---|---|
| s_in(k) | sine of the angle between h_k and span{h_t : t != k, r} | `distinguishability_within_skeleton` |
| s_sub(k) | min over library alternatives l of the sine of the angle between h_k and span({h_t : t != k, r} + {l}) | `distinguishability` (arg-min in `closest_substitute`) |
| c(k) | abs(phi_k) ‖h_k‖ / ‖y‖, the term's relative RMS contribution | `contribution` |
| u_drop(k) | c(k) s_in(k): relative RMS residual of the best fit (other coefficients refitted) without term k | `detectability_drop` |
| u_sub(k) | c(k) s_sub(k): relative RMS residual of the best fit with term k replaced by one library alternative | `detectability` |

s_in is the reciprocal square root of the (uncentered) variance inflation factor of term k.
u_drop is the unique contribution of term k to y relative to the scale of y. Adding a column to a
span cannot increase a residual, so s_sub <= s_in and u_sub <= u_drop.

Distinguishability (s) is scale-free: it does not depend on coefficient values and is the test for
exact or near-exact collinearity. Detectability (u) is in units of y: it says whether a competing
skeleton leaves a residual large enough to be resolved.

Numerical procedure: orthonormal bases by SVD with the `numpy.linalg.matrix_rank` default rank
tolerance; projections applied twice. For each term, s for every alternative is first computed by
one Gram-Schmidt step; the three smallest (and any below 1e-6) are recomputed with an explicit
basis of the enlarged span. An exhaustive recomputation over every alternative on the M = 101
sample gave identical minima for all 211 terms (`runs/identifiability/bruteforce_check.txt`).
Alternatives whose own residual against the span is below TAU_DISTINGUISH are excluded: using them
would require coefficients cancelling beyond float64 resolution.

## Criteria

Per term: term k is identifiable if and only if

    s_sub(k) >= TAU_DISTINGUISH   and   u_sub(k) >= TAU_DETECT.

Because s_sub <= s_in and u_sub <= u_drop, an identifiable term is also distinguishable from, and
detectable against, the other skeleton terms alone. The JSON lists the reasons a term fails:
zero over the sample; collinear with the other skeleton terms; collinear with them plus one
library alternative; unique contribution below TAU_DETECT (term can be dropped); contribution after
substitution below TAU_DETECT (term can be replaced).

Assessed terms: every numerator term; for a rational skeleton, every denominator term including
the lead.

Per equation: identifiable if and only if every assessed term is identifiable (`verdict`).

### Required properties

- A term constant over the sample: its column is a multiple of the column of the constant
  monomial 1 (numerator position; for a denominator term, of -y/D). Either 1 is another skeleton
  term (s_in = 0) or 1 is a library alternative (s_sub = 0). Non-identifiable. A constant term 1
  of the skeleton is itself identifiable when every other monomial varies.
- A term zero over the sample: ‖h_k‖ = 0; s and u are set to 0. Non-identifiable.
- Two terms exactly collinear over the sample: each lies in the span of the other, s_in = 0 up to
  rounding (1e-16 on constructed data, 8 orders below the threshold). Both non-identifiable.
- Terms varying independently: s and u are O(0.01-1), far above 1.5e-8. Identifiable.

## Thresholds

    TAU_DISTINGUISH = TAU_DETECT = sqrt(float64 eps) = 1.49e-8

Reasoning, fixed before either sample was scored and not adjusted afterwards:

1. Loss scale. The search minimizes a squared-error loss. A competing skeleton with relative RMS
   residual u has a loss larger by u^2 relative to the loss scale ‖y‖^2/n. Differences below
   float64 eps relative to that scale are not resolved, so u < sqrt(eps) is not detectable. This
   is also the accuracy, sqrt(eps) relative, to which a float64 minimizer of a smooth function
   locates its minimizer (Gill, Murray and Wright, *Practical Optimization*, 1981), so it bounds
   how closely the search's coefficient optimizer can place the deposited skeleton.
2. Distinguishability. The curvature of the squared-error loss in column-normalized coefficients
   is the normalized Gram matrix, whose eigenvalues are O(1). A term within sine s of the span of
   the others (plus one substitute) produces an eigenvalue <= s^2. For s^2 < eps that direction
   is numerically flat in float64: the loss cannot tell the term from its replacement at any
   coefficient scale.
3. Sample size. Both quantities are ratios of 2-norms over the same rows, so they do not change
   when rows are duplicated. The threshold does not depend on n; denser sampling of the same
   trajectories does not by itself make a term identifiable. This matters for comparisons of
   identifiable counts across sample sizes.
4. Data precision. The threshold lies 5 orders above the relative error of the targets
   (roadrunner against deposited_rhs, 1.3e-13), so the data's own error never binds.
5. Direction of error. For an exactly zero-residual least-squares fit a Gauss-Newton solve can
   reach accuracy near eps rather than sqrt(eps). Using sqrt(eps) therefore errs toward calling a
   term non-identifiable, not toward calling it identifiable.

The threshold assumes float64 evaluation of the loss. PySR evaluates in float32 by default
(`precision=32`); that is a search setting, not a property of the data, and is treated under
Limitations.

## Results on the two samples

Both runs: `manifest_hash` 593e745c...5668f4, exit 0, 38 of 38 equations with a verdict.

| sample | rows per model | identifiable overall | mass_action | saturating |
|---|---|---|---|---|
| p50-n50-m101-s101 (P 50, N 50, M 101, seed 101) | 5050 | 38 / 38 | 22 / 22 | 16 / 16 |
| p50-n50-m1001-s1001 (P 50, N 50, M 1001, seed 1001) | 50050 | 38 / 38 | 22 / 22 | 16 / 16 |

BIOMD0000000292 (3 equations, all identifiable) is counted on 5050 rows (50 replicates; 111 draws,
61 integration failures) and 50050 rows (50 replicates; 93 draws, 43 failures). Its replicates
are conditioned on successful integration.

Smallest margins (dense sample; M = 101 in brackets):

- detectability: BIOMD0000001023 Normal_cells, term Normal_cells**2 (coefficient -1.289288e-6),
  u_sub = 2.9e-7 [3.7e-7], 19 [25] times TAU_DETECT. The next smallest is 4.7e-5
  (BIOMD0000000216 CP2, term CP*IC).
- distinguishability: BIOMD0000000079 R, term P*R**2, s_sub = 7.3e-5 [9.7e-5], closest substitute
  R**3.

Per-term values change between the samples by factors of 0.32 to 7.1 (distinguishability) and
0.44 to 3.8 (detectability), medians 0.92 and 0.99 (`runs/identifiability/threshold_sensitivity.txt`).

## Alternatives compared

All values are in each `identifiability.json` (`alternatives` per equation, `alternative_counts`
per sample).

| approach | M = 101: overall / mass_action / saturating | M = 1001 |
|---|---|---|
| chosen: distinguishability and detectability, with library substitution | 38 / 22 / 16 | 38 / 22 / 16 |
| same, skeleton terms only (s_in, u_drop; no library) | 38 / 22 / 16 | 38 / 22 / 16 |
| Brun et al. (2001) collinearity index, gamma_crit = 15 | 18 / 12 / 6 | 18 / 12 / 6 |
| Brun et al. (2001) collinearity index, gamma_crit = 1/sqrt(eps) = 6.7e7 | 38 / 22 / 16 | 38 / 22 / 16 |

**Brun et al. (2001), Water Resources Research 37(4), 1015-1030.** Collinearity index
gamma_K = 1 / sqrt(lambda_min(S^T S)) of the column-normalized sensitivity matrix S of the
skeleton parameters (numerator terms and non-lead denominator terms; the columns h_t above), and
importance delta_k^msqr (here equal to c(k), with the parameter scale |phi_k| and the output scale
rms(y)). The paper gives a critical gamma of 10 to 15 (value as recalled from the paper, not
re-checked in this task); 15 is used. Observed gamma ranges from 3.3 to 3282 (dense). Not chosen:

- The critical value 10-15 comes from noisy-data practice (a 1/gamma fraction of an output change
  can be compensated by other parameters). On noise-free data it flags 20 of 38 equations whose
  near-dependence is still resolved by 4 or more orders of magnitude in float64. With a
  precision-derived critical value it agrees with the chosen metric on every equation.
- gamma is a property of a parameter set, not of a term. It gives no per-term verdict without an
  additional attribution rule; a per-term verdict is required here.
- It covers only the skeleton's own parameters. It cannot detect that the search could substitute
  a term the deposited equation does not have.
- delta^msqr has no absolute threshold in the method (it ranks parameters).

**Fisher-information relative standard error** (analysed, not implemented). With row noise
sigma = eta rms(y), the relative standard error of coefficient k is eta / (sqrt(n) u_drop(k)). It
is the chosen detectability scaled by sqrt(n)/eta. Not chosen: the data are noise-free, so eta has
no value in this project; the sqrt(n) factor makes a term more identifiable when rows are
duplicated, which would reward the dense sample in a comparison across sample sizes for redundancy rather than
information; it also has no library substitution.

**Skeleton terms only** (no library). Agrees on both samples, but by construction it cannot flag a
term that is replaceable by a monomial outside the deposited equation. Constructed case: rhs
2*x + 3*z with x constant over the sample and no constant term; s_in(x) is not small, and only the
library check finds that x can be replaced by the constant 1 (s_sub = 4e-16). The library check
costs one projection per alternative and is kept.

## Known limitations

- Local and first order. Quantities are evaluated at the deposited coefficients, and a competing
  skeleton's residual is its linearized (Gauss-Newton) residual. A rational competitor far from
  the deposited coefficients is not assessed.
- One-for-one substitution. A term replaceable only by two or more library terms together, or by
  a structurally different expression (non-polynomial functions, a different number of fractions,
  a monomial above the skeleton's degree), is not assessed. A polynomial skeleton's alternatives
  are numerator monomials only. For degree-1 skeletons the library is small (1 alternative for
  BIOMD0000000292 NADPH, which has 3 of the 4 monomials of degree <= 1).
- Float64 assumption. With float32 evaluation (PySR default `precision=32`) the same reasoning
  gives a threshold of sqrt(float32 eps) = 3.45e-4, at which the counts are 31 / 21 / 10 (M = 101)
  and 32 / 21 / 11 (M = 1001). A search in float32 cannot resolve the equations that fail at that
  threshold; that failure is a search limit, not a data limit. Counts at other thresholds are in
  `runs/identifiability/threshold_sensitivity.txt` (recomputed from the stored per-term values;
  informative only, the verdict threshold is 1.49e-8).
- No discrimination between the two samples. All 38 equations are identifiable on both samples,
  with every term at least 19 times above both thresholds. A criterion of an identifiable count
  equal to the dense-reference count may therefore be met at small N x M; the metric
  distinguishes sampling settings only where a term approaches the thresholds, most likely
  BIOMD0000001023 Normal_cells**2.
- Pooled rows. Replicates are pooled; the metric does not use time order or replicate structure.
- Identical skeletons. BIOMD0000000216 TF and IC have the same skeleton; their
  verdicts are not independent evidence.
- Identifiable here means the sample does not limit recovery. It does not mean a given search
  finds the skeleton.

## Output

`runs/identifiability/<sample name>/identifiability.json`: `manifest_hash` (from
`data/verify_manifest.py`, checked equal to the sample's), `sample` (P, N, M, seed, replicates
kept and rows per model, BIOMD0000000292 draws/failures/rows), `thresholds` with their reasoning,
`n_with_verdict`, `counts` (identifiable overall / mass_action / saturating, totals, and the
BIOMD0000000292 row-count statement), `alternative_counts`, and per equation (`model_id`,
`variable`, `kinetic_class`): skeleton, rows, library degree and size, per-term values and
verdicts, `verdict`, `non_identifiable_terms`, and the Brun values.

The public function `assess_equation(rhs, species, X, y=None)` computes the same result for any
expression and data array (y defaults to rhs evaluated on X), for constructed cases.
