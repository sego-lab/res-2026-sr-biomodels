"""perturb-d weak-form (integral) target: filtered prediction, weak-form target
error and the PySR full-objective (loss_function) builder. Library module; no CLI. Imports neither pysr nor
roadrunner, so it can be imported by a numpy-only process (srcontrol.perturb_d_weak_pilot) and by a
PySR process (srcontrol.perturb_d_weak_fit).

Definition. For one replicate on the uniform M-point grid t_0, ..., t_{M-1}
(dt = stop / (M - 1)) and H in {3, 5, 8}:

    phi(s)  = (1 - s^2)^4 on |s| <= 1, 0 outside;  phi'(s) = -8 s (1 - s^2)^3
    a_l     = phi(l/H) / sum_m phi(m/H)                    l, m = -H, ..., H
    b_l     = -phi'(l/H) / (H dt sum_m phi(m/H))
    centers c = H, ..., M - 1 - H        (M - 2H centers per replicate)
    y_c     = sum_l b_l x(t_{c+l})       (target, derivative units)
    F_c(f)  = sum_l a_l f(x(t_{c+l}))    (filtered prediction of a candidate f)

A corrected target normalization is selected with norm="revised" (NORM_REVISED). The default
norm="initial" keeps the form above and its outputs unchanged:

    b_l     = -phi'(l/H) / (dt sum_m (-m phi'(m/H)))       (revised)

so that sum_l b_l (t_{c+l} - t_c) = sum_l b_l (l dt) = 1 (y is exact on linear x). b(revised) =
b(initial) / kappa_H with kappa_H = sum_m (-m phi'(m/H)) / (H sum_m phi(m/H)). a_l, the centers and
F_c are the same under both forms, so the PySR objective (which reads only a) is the same string;
only the target y passed to it differs.

phi(+-1) = 0 and phi'(+-1) = 0 exactly in float64, so a_{+-H} = b_{+-H} = 0.0: the end support
points carry weight 0 in both sums (end_weights() returns them; the pilot records them). Every sum
below therefore runs over the inner offsets l = -(H - 1), ..., H - 1 only. This is exactly the
stated sum (the omitted terms are 0.0 times a finite value), and it is what makes t_0 unnecessary:
the stored screen samples hold t_1, ..., t_{M-1} (t_0 dropped), and t_0 enters only at c = H, l = -H.

Stored layout. A stored sample holds X of shape (R, K, S) with K = M - 1, stored index k = 0..K-1
for grid index c = k + 1. Center c has stored index c - 1; its inner stencil is stored indices
c - 1 + l, l = -(H - 1)..(H - 1), all within 0..K - 1 and within the same replicate.

e_w and L_dep per (sample, equation), over all N (M - 2H) rows of the sample:
    e_w   = ||y - F(f_dep)|| / ||y||
    L_dep = mean((y - F(f_dep))^2) / var(y)        var: population variance
f_dep is the deposited right-hand side evaluated on the stored states by
srcontrol.estimate.deposited_column (imported unchanged: sympy.lambdify of
srcontrol.recovery.parse(deposited_rhs), the same evaluation srcontrol.perturb_target_error.
equation_error performs for srcontrol.perturb_c_target_error). BIOMD0000001047 and 900 records come
from runs/perturb-c/models/candidates_gate.json via srcontrol.perturb_c_bm_score.candidate_models
(imported unchanged), as the bm target-error path does.

PySR objective (build_objective; pysr_inputs assembles X, y, weights and the objective for one
(M, N, H, seed, model, equation) under a given norm, default revised for the weak-form fits).
Row layout of the PySR dataset for one (sample, equation):
    dataset.X   features x rows, rows replicate-major: replicate r (0-based), stored index k,
                row (1-based) r K + k + 1; all N K stored rows (no row dropped)
    dataset.y   y_c at the row of center c (stored index c - 1), 0.0 at every non-center row
    weights     1.0 at center rows, 0.0 elsewhere (read by PySR only for its weighted avg_y
                baseline; the objective does not read them)
The objective receives K = M - 1, H and the inner weights a as literals interpolated into the
string (type-stable, no globals). It evaluates the tree on all rows, returns L(Inf) when
eval_tree_array does not complete, requires dataset.n to be a multiple of K (else L(Inf)), and
returns mean over the N (M - 2H) centers of (sum_j a_j pred[row + j] - y[row])^2. The center rows
and their stencils are computed from K and H, so the valid-row mask is structural; a stencil never
leaves its replicate block. The objective has the 4-argument form (tree, dataset, options, idx);
SymbolicRegression.jl then passes the full dataset, and idx (the batch, when PySR batching is on)
is ignored, so every evaluation is the full objective. A 3-argument method delegates to it.

Use from PySR: inp = pysr_inputs(m, n, seed, model_id, variable, h); then
PySRRegressor(loss_function=inp["loss_function"], <c13 pysr_params>).fit(inp["X"], inp["y"],
weights=inp["weights"], variable_names=inp["variable_names"]) with X of shape (N K, S) in
data/models.json dynamic_species order (x0..x{S-1}). The objective string depends only on (M, H)
(a is independent of dt); its Julia function name includes M and H, so objectives for different
(M, H) can be defined in one process without overwriting each other.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from srcontrol.estimate import deposited_column, residual_statistics
from srcontrol.perturb_c_bm_score import candidate_models
from srcontrol.recovery import MODELS_PATH, REPO_ROOT

assert "roadrunner" not in sys.modules

H_VALUES = (3, 5, 8)
NORM_INITIAL = "initial"  # b divided by H dt sum phi(m/H)
NORM_REVISED = "revised"  # b divided by dt sum (-m phi'(m/H))
NORMS = (NORM_INITIAL, NORM_REVISED)
CONFIGS = ((51, 80), (101, 40))           # (M, N), N = 4000 / (M - 1)
SEEDS = (80007, 80008, 80009)
P = 25.0
SCREEN = REPO_ROOT / "runs" / "perturb-d" / "screen"
WEAK_ROOT = REPO_ROOT / "runs" / "perturb-d" / "weak"
BM_MODEL_IDS = ["BIOMD0000001047", "BIOMD0000000900"]
DATA_MODEL_IDS = ["BIOMD0000000156", "BIOMD0000000229", "BIOMD0000000275", "BIOMD0000000292",
                  "BIOMD0000000413", "BIOMD0000001023", "BIOMD0000000891", "BIOMD0000000897"]
END_WEIGHT_TOL = 1e-15


# ---------------------------------------------------------------------------------------------
# Test function and weights
# ---------------------------------------------------------------------------------------------


def phi(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    return np.where(np.abs(s) <= 1.0, (1.0 - s ** 2) ** 4, 0.0)


def dphi(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    return np.where(np.abs(s) <= 1.0, -8.0 * s * (1.0 - s ** 2) ** 3, 0.0)


def weights(h: int, dt: float, norm: str = NORM_INITIAL) -> tuple[np.ndarray, np.ndarray]:
    """(a, b), each of length 2H + 1, index l + H for l = -H..H. norm selects the b normalization
    (initial: H dt sum phi(m/H); revised: dt sum (-m phi'(m/H))); a is the same under both."""
    s = np.arange(-h, h + 1) / h
    total = float(phi(s).sum())
    a = phi(s) / total
    if norm == NORM_INITIAL:
        b = -dphi(s) / (h * dt * total)
    elif norm == NORM_REVISED:
        l = np.arange(-h, h + 1)
        b = -dphi(s) / (dt * float(np.sum(-l * dphi(s))))
    else:
        raise ValueError(f"norm {norm!r} not in {NORMS}")
    return a, b


def kappa(h: int) -> float:
    """kappa_H = sum_m (-m phi'(m/H)) / (H sum_m phi(m/H)); b(initial) = kappa_H b(revised)."""
    l = np.arange(-h, h + 1)
    s = l / h
    return float(np.sum(-l * dphi(s)) / (h * np.sum(phi(s))))


def weight_identities(h: int, dt: float, norm: str = NORM_REVISED) -> dict:
    """sum_l a_l, sum_l b_l (l dt) and sum_l b_l with their deviations from 1, 1 and 0."""
    a, b = weights(h, dt, norm)
    l = np.arange(-h, h + 1)
    sa = float(np.sum(a))
    sbl = float(np.sum(b * l * dt))
    sb = float(np.sum(b))
    return {"H": h, "dt": dt, "norm": norm, "sum_a": sa, "sum_b_l_dt": sbl, "sum_b": sb,
            "abs_sum_a_minus_1": abs(sa - 1.0), "abs_sum_b_l_dt_minus_1": abs(sbl - 1.0),
            "abs_sum_b_times_dt": abs(sb) * dt}


def end_weights(h: int, dt: float, norm: str = NORM_INITIAL) -> dict:
    a, b = weights(h, dt, norm)
    vals = {"a_minus_H": float(a[0]), "a_plus_H": float(a[-1]),
            "b_minus_H": float(b[0]), "b_plus_H": float(b[-1])}
    return {**vals, "max_abs": max(abs(v) for v in vals.values()),
            "all_le_1e-15": all(abs(v) <= END_WEIGHT_TOL for v in vals.values())}


def inner(w: np.ndarray) -> np.ndarray:
    """Inner weights l = -(H - 1)..H - 1 (the end weights are 0.0; checked by the caller)."""
    return w[1:-1]


# ---------------------------------------------------------------------------------------------
# Stored grid, target and filter
# ---------------------------------------------------------------------------------------------


def grid_dt(t: np.ndarray, m: int) -> float:
    """dt = stop / (M - 1) for stored times t_1..t_{M-1}; checks the stored grid is uniform and
    starts at dt (t_0 = 0 dropped)."""
    t = np.asarray(t, dtype=float)
    if t.shape != (m - 1,):
        raise ValueError(f"stored t has shape {t.shape}, expected ({m - 1},)")
    dt = float(t[-1]) / (m - 1)
    if not np.allclose(t, dt * np.arange(1, m), rtol=1e-12, atol=0.0):
        raise ValueError("stored times are not t_1..t_{M-1} of a uniform grid from 0")
    return dt


def n_centers(m: int, h: int) -> int:
    return m - 2 * h


def center_stored_indices(m: int, h: int) -> np.ndarray:
    """Stored indices (c - 1) of the centers c = H..M-1-H."""
    return np.arange(h, m - h) - 1


def stencil(values: np.ndarray, w_inner: np.ndarray, m: int, h: int) -> np.ndarray:
    """sum_j w_j values[:, c - 1 + j - (H - 1)] for each center c; values (R, K) -> (R, M - 2H)."""
    values = np.asarray(values, dtype=float)
    if values.shape[1] != m - 1:
        raise ValueError(f"values have {values.shape[1]} times, expected {m - 1}")
    cs = center_stored_indices(m, h)
    out = np.zeros((values.shape[0], cs.size))
    for j, wj in enumerate(w_inner):
        out += wj * values[:, cs + j - (h - 1)]
    return out


def weak_target(X: np.ndarray, t: np.ndarray, m: int, h: int,
                norm: str = NORM_INITIAL) -> np.ndarray:
    """y (R, M - 2H, S) for every species of a stored sample X (R, M - 1, S)."""
    dt = grid_dt(t, m)
    a, b = weights(h, dt, norm)
    ew = end_weights(h, dt, norm)
    if not ew["all_le_1e-15"]:
        raise ValueError(f"end weights not 0: {ew}")
    return np.stack([stencil(X[..., s], inner(b), m, h) for s in range(X.shape[2])], axis=-1)


def filtered(f_values: np.ndarray, t: np.ndarray, m: int, h: int) -> np.ndarray:
    """F(f) (R, M - 2H) for f evaluated on the stored states, f_values (R, M - 1)."""
    dt = grid_dt(t, m)
    a, _ = weights(h, dt)
    return stencil(f_values, inner(a), m, h)


# ---------------------------------------------------------------------------------------------
# Weak-form sample (first N replicates of the screen N = 100, d = 1 sample; index reference, no copy)
# ---------------------------------------------------------------------------------------------


def screen_dir(m: int) -> Path:
    return SCREEN / f"m{m}-n100-d1"


def config_name(m: int, n: int, h: int) -> str:
    return f"m{m}-n{n}-h{h}"


def sample_path(m: int, seed: int, model_id: str) -> Path:
    group = "data-bm" if model_id in BM_MODEL_IDS else "data"
    return screen_dir(m) / group / f"s{seed}" / f"{model_id}.npz"


def load_weak(m: int, n: int, seed: int, model_id: str) -> dict:
    """t, X (first n replicates) and species of the weak-form sample for (M, seed, model)."""
    with np.load(sample_path(m, seed, model_id)) as z:
        t = np.asarray(z["t"], dtype=float)
        X = np.asarray(z["X"], dtype=float)
        species = [str(s) for s in z["species"]]
    if X.shape[0] < n:
        raise ValueError(f"{sample_path(m, seed, model_id)}: {X.shape[0]} replicates < N = {n}")
    return {"t": t, "X": X[:n], "species": species}


def model_records() -> list[dict]:
    """The ten model records: the 8 data/models.json models (data/models.json order
    restricted to DATA_MODEL_IDS) then BIOMD0000001047, 900 (candidates_gate.json order)."""
    data = [m for m in json.loads(MODELS_PATH.read_text())["models"]
            if m["model_id"] in DATA_MODEL_IDS]
    if sorted(m["model_id"] for m in data) != sorted(DATA_MODEL_IDS):
        raise ValueError("data/models.json does not hold the 8 adopted data models")
    return data + candidate_models(BM_MODEL_IDS)


# ---------------------------------------------------------------------------------------------
# Weak-form target error for one (sample, equation)
# ---------------------------------------------------------------------------------------------


def equation_weak_error(model: dict, eq: dict, X: np.ndarray, t: np.ndarray, species: list[str],
                        m: int, h: int, Y: np.ndarray | None = None,
                        norm: str = NORM_INITIAL) -> dict:
    """e_w, L_dep and the residual structure statistics over the weak-form rows (centers). A passed Y
    must have been formed with the same norm."""
    if species != list(model["dynamic_species"]):
        raise ValueError(f"{model['model_id']}: species {species} differ from record")
    if Y is None:
        Y = weak_target(X, t, m, h, norm)
    y = Y[..., species.index(eq["variable"])]                      # (R, C)
    f_dep = deposited_column(model, eq, X, species)                 # (R, K)
    finite = bool(np.isfinite(f_dep).all())
    fy = filtered(f_dep, t, m, h)                                   # (R, C)
    r = y - fy
    rows = int(y.size)
    var_y = float(np.var(y))
    y_norm = float(np.linalg.norm(y))
    e_w = float(np.linalg.norm(r)) / y_norm if finite and y_norm > 0 else math.inf
    l_dep = float(np.mean(r ** 2)) / var_y if finite and var_y > 0 else math.inf
    st = residual_statistics(y, fy)
    if finite and abs(st["e"] - e_w) > 1e-12 * max(1.0, e_w):
        raise ValueError(f"{model['model_id']}:{eq['variable']}: e_w differs from "
                         f"residual_statistics ({e_w} vs {st['e']})")
    return {"model_id": model["model_id"], "variable": eq["variable"],
            "kinetic_class": eq["kinetic_class"], "rows": rows,
            "e_w": e_w, "L_dep": l_dep, "var_y": var_y, "mean_y2": float(np.mean(y ** 2)),
            "nonfinite_f_dep_rows": int((~np.isfinite(f_dep)).sum()),
            "share_first_center": st["residual_ss_share_t0"],
            "share_last_center": st["residual_ss_share_tM"],
            "lag1": st["residual_lag1_autocorr"]}


# ---------------------------------------------------------------------------------------------
# PySR dataset layout and full objective
# ---------------------------------------------------------------------------------------------


def dataset_arrays(X: np.ndarray, y_eq: np.ndarray, m: int, h: int) -> dict:
    """PySR inputs for one (sample, equation): X_rows (R K, S) replicate-major, y_rows (R K,) with
    y_c at center rows and 0.0 elsewhere, weights (R K,) 1.0 at centers and 0.0 elsewhere."""
    R, K, S = X.shape
    if K != m - 1 or y_eq.shape != (R, n_centers(m, h)):
        raise ValueError("shape")
    cs = center_stored_indices(m, h)
    y_rows = np.zeros((R, K))
    w_rows = np.zeros((R, K))
    y_rows[:, cs] = y_eq
    w_rows[:, cs] = 1.0
    return {"X": X.reshape(R * K, S), "y": y_rows.reshape(R * K),
            "weights": w_rows.reshape(R * K)}


def numpy_objective(f_values: np.ndarray, y_eq: np.ndarray, t: np.ndarray, m: int,
                    h: int) -> float:
    """mean over centers of (F(f) - y)^2; f_values (R, K), y_eq (R, M - 2H)."""
    return float(np.mean((filtered(f_values, t, m, h) - y_eq) ** 2))


def build_objective(m: int, h: int, dt: float, name: str = "weak_form_objective") -> str:
    """Julia source of the PySR loss_function for the grid (M, dt) and H (see module docstring).
    The kernel values are interpolated as literals (repr: shortest round-trip float64)."""
    a, _ = weights(h, dt)
    ew = end_weights(h, dt)
    if not ew["all_le_1e-15"]:
        raise ValueError(f"end weights not 0: {ew}")
    k = m - 1
    lits = ", ".join(f"T({float(v)!r})" for v in inner(a))
    return f"""
function {name}(tree, dataset::Dataset{{T,L}}, options, idx) where {{T,L}}
    prediction, completed = eval_tree_array(tree, dataset.X, options)
    !completed && return L(Inf)
    K = {k}
    H = {h}
    a = ({lits},)
    n = dataset.n
    (n % K == 0) || return L(Inf)
    R = div(n, K)
    y = dataset.y
    total = zero(T)
    @inbounds for r in 0:(R - 1)
        base = r * K
        for k in (H - 1):(K - 1 - H)
            row = base + k + 1
            s = zero(T)
            for j in 1:(2 * H - 1)
                s += a[j] * prediction[row + j - H]
            end
            d = s - y[row]
            total += d * d
        end
    end
    return L(total / (R * (K - 2 * H + 1)))
end
{name}(tree, dataset::Dataset{{T,L}}, options) where {{T,L}} = {name}(tree, dataset, options, nothing)
"""


def objective_name(m: int, h: int) -> str:
    return f"weak_form_objective_m{m}_h{h}"


def pysr_inputs(m: int, n: int, seed: int, model_id: str, variable: str, h: int,
                norm: str = NORM_REVISED) -> dict:
    """PySR inputs for one weak-form (M, N, H, seed, model, equation): X (N K, S) replicate-major,
    y (N K,) with the weak target (norm, default revised) at center rows and 0.0 elsewhere,
    weights (N K,) 1.0 at center rows and 0.0 elsewhere, variable_names x0..x{S-1}
    (data/models.json dynamic_species order), and loss_function (build_objective for (M, H))."""
    s = load_weak(m, n, seed, model_id)
    dt = grid_dt(s["t"], m)
    Y = weak_target(s["X"], s["t"], m, h, norm)
    y_eq = Y[..., s["species"].index(variable)]
    arr = dataset_arrays(s["X"], y_eq, m, h)
    return {**arr, "t": s["t"], "y_centers": y_eq, "dt": dt, "species": s["species"],
            "variable_names": [f"x{i}" for i in range(len(s["species"]))],
            "loss_function": build_objective(m, h, dt, name=objective_name(m, h)),
            "objective_name": objective_name(m, h), "M": m, "N": n, "H": h, "norm": norm}
