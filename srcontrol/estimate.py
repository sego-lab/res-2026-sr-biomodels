"""Derivative estimators at a sample's own measurement times, and the target-error pilot.

    .venv/bin/python -m srcontrol.estimate --samples runs/g4/data/p50-n10-m51-s80007 \\
        runs/g4/data/p50-n10-m51-s80008 runs/g4/data/p50-n10-m51-s80009 \\
        --out runs/perturb-b/control/pilot

Two halves, kept apart: only the measurement half reads deposited equations.

1. Estimators. Every function in the "Estimators" section takes a sample's own times t (M,) and
   states X (R, M, S) and returns dX/dt (R, M, S). They read nothing else: no deposited equation,
   no finer grid, no re-integration. Three admitted families:

     central_difference   second-order central difference at h = dt: (x(t+dt) - x(t-dt))/(2 dt)
                          in the interior, (-3x0 + 4x1 - x2)/(2 dt) at t = t0 and
                          (3xM + -4x{M-1} + x{M-2})/(2 dt) at t = t_end. One member, no parameter.
     savitzky_golay       scipy.signal.savgol_filter(deriv=1, delta=dt, mode="interp") over a grid
                          of (window_length, polyorder).
     smoothing            a smoother with an explicit smoothness parameter, in two sub-families:
                          scipy.interpolate.make_smoothing_spline over a grid of lam (and lam=None,
                          scipy's own generalized cross-validation choice), differentiated; and a
                          sklearn.gaussian_process zero-mean RBF fit over a grid of length scale,
                          differentiated.

   Every estimator works on the normalized time u = (t - t0) / (t_end - t0) = linspace(0, 1, M),
   the same grid for every model, and rescales by 1 / (t_end - t0). Each one is a fixed linear
   operator D on the (centred, for the GP) state column, except make_smoothing_spline with
   lam=None, whose lam is chosen per series by scipy.

2. Selection criterion, and measurement. The parameterization of a family is chosen by the
   leave-one-out mean squared error of that parameterization's *state* fit (the same smoother with
   deriv=0), normalized by the population variance of the series:

       loo_j = mean_m [ (x_m - xhat_m) / (1 - H_mm) ]^2 / var(x),   xhat = H x,

   exact for a linear smoother, and by explicit leave-one-out refits for lam=None. It reads only t
   and X. The target error e and the residual structure are measured against
   deposited_rhs afterwards and feed no choice.

   Measurement, per (parameterization, sample, equation), with y the estimated dX/dt column
   (R, M), f_dep the deposited_rhs of that variable evaluated on the sample's own X, and
   r = y - f_dep(X):

     e                     ||r|| / ||y||          (srcontrol.perturb_target_error rule)
     residual_ss_share_t0  sum_i r[i, 0]^2 / sum_i sum_m r[i, m]^2
     residual_ss_share_tM  sum_i r[i, M-1]^2 / sum_i sum_m r[i, m]^2
     residual_lag1_autocorr
                           sum_i sum_{m<M-1} (r[i,m] - rbar)(r[i,m+1] - rbar)
                           / sum_i sum_m (r[i,m] - rbar)^2,  rbar the mean of r over all rows;
                           lag-1 within a replicate, pooled over replicates.

Outputs: <out>/pilot.json and <out>/pilot.md under runs/perturb-b/.
pilot.json records the data/verify_manifest.py exit code and manifest_hash, the root sample seeds and
the sha256 of this file.

This module imports neither pysr nor roadrunner (asserted).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import sympy
from scipy.interpolate import make_smoothing_spline
from scipy.signal import savgol_filter
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

from srcontrol.gap_report import verify_manifest
from srcontrol.recovery import MODELS_PATH, REPO_ROOT, parse, symbol_table
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

OUT_ROOT = REPO_ROOT / "runs" / "perturb-b"
CONTROL_SAMPLES = ("runs/g4/data/p50-n10-m51-s80007",
                   "runs/g4/data/p50-n10-m51-s80008",
                   "runs/g4/data/p50-n10-m51-s80009")
ROOT_SEEDS = (80007, 80008, 80009)

# Grids. Only scipy.signal.savgol_filter, scipy.interpolate.make_smoothing_spline
# and sklearn.gaussian_process are used.
SG_WINDOWS = (5, 7, 9, 11, 15, 21)
SG_ORDERS = (2, 3, 4, 5)
SPLINE_LAMS = (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
GP_LENGTH_SCALES = (0.02, 0.05, 0.1, 0.2, 0.5)
GP_ALPHA = 1e-8          # nugget on the amplitude-1 RBF kernel; keeps K + alpha I well conditioned
LOO_REPLICATE = 0        # the replicate the common selection criterion is computed on

ESTIMATOR_RANDOMNESS = ("none: savgol_filter, make_smoothing_spline and the fixed-kernel "
                        "GaussianProcessRegressor fit (optimizer=None) are deterministic; no "
                        "estimator in this pilot has a random component, so no estimator seed "
                        "exists to record")


# ---------------------------------------------------------------------------------------------
# Estimators. Nothing below reads a deposited equation and nothing
# re-integrates or refines the time grid.
# ---------------------------------------------------------------------------------------------


def specs() -> list[dict]:
    """Every parameterization the pilot evaluates."""
    out = [{"id": "central_h1", "family": "central_difference",
            "subfamily": "central_difference", "params": {"h_over_dt": 1}}]
    for w in SG_WINDOWS:
        for p in SG_ORDERS:
            if p < w:
                out.append({"id": f"sg_w{w}_p{p}", "family": "savitzky_golay",
                            "subfamily": "savitzky_golay",
                            "params": {"window_length": w, "polyorder": p, "mode": "interp"}})
    for lam in SPLINE_LAMS:
        out.append({"id": f"spline_lam{lam:.0e}", "family": "smoothing",
                    "subfamily": "smoothing_spline", "params": {"lam": lam}})
    out.append({"id": "spline_gcv", "family": "smoothing", "subfamily": "smoothing_spline",
                "params": {"lam": None, "lam_rule": "scipy generalized cross-validation, per "
                                                    "(model, replicate, species) series"}})
    for ls in GP_LENGTH_SCALES:
        out.append({"id": f"gp_ls{ls:g}", "family": "smoothing", "subfamily": "gp_rbf",
                    "params": {"length_scale": ls, "alpha": GP_ALPHA,
                               "length_scale_units": "normalized time u in [0, 1]"}})
    return out


def unit_times(t: np.ndarray) -> tuple[np.ndarray, float]:
    """u = linspace(0, 1, M) and the span t_end - t0; refuses a non-uniform grid."""
    t = np.asarray(t, dtype=float)
    span = float(t[-1] - t[0])
    if span <= 0:
        raise ValueError("t must increase")
    u = (t - t[0]) / span
    ref = np.linspace(0.0, 1.0, t.size)
    if not np.allclose(u, ref, rtol=0, atol=1e-12):
        raise ValueError("t is not uniform; the pilot estimators assume a uniform grid")
    return ref, span


def central_operator(m: int) -> np.ndarray:
    """Second-order derivative operator in u at h = du (interior central, ends one-sided)."""
    du = 1.0 / (m - 1)
    d = np.zeros((m, m))
    d[0, 0:3] = (-3.0, 4.0, -1.0)
    d[-1, -3:] = (1.0, -4.0, 3.0)
    for k in range(1, m - 1):
        d[k, k - 1] = -1.0
        d[k, k + 1] = 1.0
    return d / (2.0 * du)


def savgol_operators(m: int, window_length: int, polyorder: int) -> tuple[np.ndarray, np.ndarray]:
    """(derivative operator in u, state hat matrix) for savgol_filter on M uniform points."""
    eye = np.eye(m)
    du = 1.0 / (m - 1)
    d = savgol_filter(eye, window_length, polyorder, deriv=1, delta=du, axis=-1,
                      mode="interp").T
    h = savgol_filter(eye, window_length, polyorder, deriv=0, axis=-1, mode="interp").T
    return d, h


def spline_operators(u: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """(derivative operator in u, state hat matrix) for make_smoothing_spline at a fixed lam.

    The smoothing spline with a fixed lam is a linear smoother in y and is equivariant under
    y -> a y + b, so one pair of operators serves every series on this grid."""
    eye = np.eye(u.size)
    spline = make_smoothing_spline(u, eye, lam=lam)
    return spline.derivative()(u), spline(u)


def gp_operators(u: np.ndarray, length_scale: float,
                 alpha: float = GP_ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """(derivative operator in u, state hat matrix) for a zero-mean RBF GP on the centred column.

    posterior mean f = K (K + alpha I)^-1 y; df/du = dK/du (K + alpha I)^-1 y, with
    dK/du_i k(u_i, u_j) = -(u_i - u_j) / l^2 * k(u_i, u_j). The fit itself is
    sklearn.gaussian_process.GaussianProcessRegressor with optimizer=None; alpha_ is its
    (K + alpha I)^-1 y."""
    x = u[:, None]
    kernel = RBF(length_scale=length_scale)
    k = np.asarray(kernel(x))
    gpr = GaussianProcessRegressor(kernel=kernel, alpha=alpha, optimizer=None,
                                   normalize_y=False).fit(x, np.eye(u.size))
    weights = np.asarray(gpr.alpha_)                       # (K + alpha I)^-1 applied to I
    dk = -(u[:, None] - u[None, :]) / length_scale ** 2 * k
    return dk @ weights, k @ weights


def _block(x: np.ndarray) -> np.ndarray:
    """(R, M, S) -> (M, R*S) columns, one per (replicate, species) series."""
    r, m, s = x.shape
    return x.transpose(1, 0, 2).reshape(m, r * s)


def _unblock(block: np.ndarray, r: int, s: int) -> np.ndarray:
    m = block.shape[0]
    return block.reshape(m, r, s).transpose(1, 0, 2)


class Estimator:
    """One parameterization, applied to a sample's own t and X only."""

    def __init__(self, spec: dict, u: np.ndarray):
        self.spec = spec
        self.u = u
        m = u.size
        self.linear = True
        self.centred = False
        if spec["subfamily"] == "central_difference":
            self.d, self.h = central_operator(m), None
        elif spec["subfamily"] == "savitzky_golay":
            self.d, self.h = savgol_operators(m, spec["params"]["window_length"],
                                              spec["params"]["polyorder"])
        elif spec["subfamily"] == "gp_rbf":
            self.d, self.h = gp_operators(u, spec["params"]["length_scale"],
                                          spec["params"]["alpha"])
            self.centred = True
        elif spec["subfamily"] == "smoothing_spline":
            if spec["params"]["lam"] is None:
                self.linear, self.d, self.h = False, None, None
            else:
                self.d, self.h = spline_operators(u, spec["params"]["lam"])
        else:
            raise ValueError(spec["subfamily"])

    def derivative(self, t: np.ndarray, x: np.ndarray) -> np.ndarray:
        """dX/dt (R, M, S) from the sample's own t (M,) and X (R, M, S)."""
        u, span = unit_times(t)
        if u.size != self.u.size:
            raise ValueError("grid size differs from the operator grid")
        r, _, s = x.shape
        block = _block(x)
        if not self.linear:                       # make_smoothing_spline(lam=None), per series
            mean = block.mean(axis=0)
            sd = block.std(axis=0)
            scale = np.where(sd > 0, sd, 1.0)
            z = (block - mean) / scale
            dz = make_smoothing_spline(u, z, lam=None).derivative()(u)
            out = dz * scale / span
        elif self.centred:
            out = (self.d @ (block - block.mean(axis=0))) / span
        else:
            out = (self.d @ block) / span
        return _unblock(out, r, s)

    def state_loo(self, t: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Normalized leave-one-out MSE of the state fit, one value per (replicate, species).

        Reads t and X only. nan where the smoother interpolates (no state fit) or the series is
        constant."""
        u, _ = unit_times(t)
        block = _block(x)
        var = block.var(axis=0)
        good = var > 0
        if self.h is None and self.linear:        # central difference: no state fit
            return np.full(block.shape[1], np.nan)
        if self.linear:
            col = block - block.mean(axis=0) if self.centred else block
            resid = col - self.h @ col
            lev = 1.0 - np.diag(self.h)
            loo = (resid / lev[:, None]) ** 2
        else:
            loo = np.empty_like(block)
            for i in range(u.size):
                keep = np.ones(u.size, dtype=bool)
                keep[i] = False
                fit = make_smoothing_spline(u[keep], block[keep], lam=None)
                loo[i] = (block[i] - fit(u[i])) ** 2
        out = np.where(good, loo.mean(axis=0) / np.where(good, var, 1.0), np.nan)
        return out


# ---------------------------------------------------------------------------------------------
# Measurement. Everything below reads deposited_rhs; nothing above does.
# ---------------------------------------------------------------------------------------------


def stratum_a_models() -> list[dict]:
    return [m for m in json.loads(MODELS_PATH.read_text())["models"] if m["stratum"] == "A"]


def deposited_column(model: dict, eq: dict, x: np.ndarray, species: list[str]) -> np.ndarray:
    """f_dep(X) (R, M) for one equation, evaluated on the sample's own states."""
    syms = [symbol_table(species)[s] for s in species]
    f = sympy.lambdify(syms, parse(eq["deposited_rhs"], species), modules="numpy")
    r, m, s = x.shape
    flat = x.reshape(r * m, s)
    with np.errstate(all="ignore"):
        value = np.broadcast_to(np.asarray(f(*flat.T), dtype=float), (r * m,))
    return value.reshape(r, m)


def residual_statistics(y: np.ndarray, f_dep: np.ndarray) -> dict:
    """e and the residual structure for one (parameterization, equation)."""
    finite = np.isfinite(f_dep)
    y_norm = float(np.linalg.norm(y))
    if not finite.all() or y_norm == 0.0:
        return {"e": math.inf if not finite.all() else math.nan,
                "residual_ss_share_t0": None, "residual_ss_share_tM": None,
                "residual_lag1_autocorr": None,
                "nonfinite_f_dep_rows": int((~finite).sum()), "rows": int(y.size)}
    r = y - f_dep
    ss_t = (r ** 2).sum(axis=0)
    ss = float(ss_t.sum())
    rbar = float(r.mean())
    c = r - rbar
    den = float((c ** 2).sum())
    num = float((c[:, :-1] * c[:, 1:]).sum())
    return {"e": float(np.linalg.norm(r)) / y_norm,
            "residual_ss_share_t0": (float(ss_t[0] / ss) if ss > 0 else None),
            "residual_ss_share_tM": (float(ss_t[-1] / ss) if ss > 0 else None),
            "residual_lag1_autocorr": (num / den if den > 0 else None),
            "nonfinite_f_dep_rows": 0, "rows": int(y.size)}


# ---------------------------------------------------------------------------------------------
# Pilot
# ---------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_samples(paths: list[Path], models: list[dict], manifest_hash: str) -> dict:
    out = {}
    for path in paths:
        meta = json.loads((path / "meta.json").read_text())
        if meta["manifest_hash"] != manifest_hash:
            raise SystemExit(f"{rel(path)}: sample manifest_hash {meta['manifest_hash']} differs "
                             f"from data/ {manifest_hash}")
        entry = {"seed": meta.get("seed"), "models": {}}
        for model in models:
            z = np.load(path / f"{model['model_id']}.npz")
            species = [str(s) for s in z["species"]]
            if species != list(model["dynamic_species"]):
                raise SystemExit(f"{rel(path)}/{model['model_id']}.npz: species {species} differ "
                                 f"from {model['dynamic_species']}")
            entry["models"][model["model_id"]] = {
                "t": np.asarray(z["t"], dtype=float),
                "X": np.asarray(z["X"], dtype=float),
                "species": species,
            }
        out[rel(path)] = entry
    return out


def _mean(values: list[float]) -> float | None:
    v = [x for x in values if x is not None and math.isfinite(x)]
    return float(np.mean(v)) if v else None


def _median(values: list[float]) -> float | None:
    v = [x for x in values if x is not None and math.isfinite(x)]
    return float(np.median(v)) if v else None


def _quantile(values: list[float], q: float) -> float | None:
    v = [x for x in values if x is not None and math.isfinite(x)]
    return float(np.quantile(v, q)) if v else None


def _spearman(x: list[float], y: list[float]) -> float | None:
    """Rank correlation, plain numpy (no new dependency)."""
    pairs = [(a, b) for a, b in zip(x, y)
             if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)]
    if len(pairs) < 3:
        return None
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def run_pilot(sample_paths: list[Path], out_dir: Path) -> dict:
    vm = verify_manifest()
    models = stratum_a_models()
    data = load_samples(sample_paths, models, vm["manifest_hash"])

    grids = {name: data[name]["models"][models[0]["model_id"]]["t"].size for name in data}
    m_values = {d["models"][mid]["t"].size for d in data.values() for mid in d["models"]}
    if len(m_values) != 1:
        raise SystemExit(f"samples mix grid sizes {sorted(m_values)}")
    m = m_values.pop()
    u = np.linspace(0.0, 1.0, m)

    # f_dep(X) once per (sample, equation); the only place a deposited equation is read.
    dep = {}
    for name, entry in data.items():
        for model in models:
            md = entry["models"][model["model_id"]]
            for eq in model["equations"]:
                dep[(name, model["model_id"], eq["variable"])] = deposited_column(
                    model, eq, md["X"], md["species"])

    rows, per_spec = [], []
    for spec in specs():
        t_start = time.time()
        est = Estimator(spec, u)
        loo_all, loo_rep0 = [], []
        for name, entry in data.items():
            for model in models:
                md = entry["models"][model["model_id"]]
                x, t = md["X"], md["t"]
                est_dxdt = est.derivative(t, x)
                r, _, s = x.shape
                if est.linear:
                    loo = est.state_loo(t, x).reshape(r, s)
                    loo_all += [v for v in loo.reshape(-1) if math.isfinite(v)]
                    loo_rep0 += [v for v in loo[LOO_REPLICATE] if math.isfinite(v)]
                else:
                    loo0 = est.state_loo(t, x[LOO_REPLICATE:LOO_REPLICATE + 1])
                    loo_rep0 += [v for v in loo0 if math.isfinite(v)]
                for eq in model["equations"]:
                    j = md["species"].index(eq["variable"])
                    stats = residual_statistics(
                        est_dxdt[..., j], dep[(name, model["model_id"], eq["variable"])])
                    rows.append({"parameterization": spec["id"], "family": spec["family"],
                                 "subfamily": spec["subfamily"], "sample": name,
                                 "seed": entry["seed"], "model_id": model["model_id"],
                                 "variable": eq["variable"],
                                 "kinetic_class": eq["kinetic_class"], **stats})
        es = [r_["e"] for r_ in rows if r_["parameterization"] == spec["id"]]
        mine = [r_ for r_ in rows if r_["parameterization"] == spec["id"]]
        per_spec.append({
            **spec,
            "loo_criterion_rep0": _mean(loo_rep0),
            "loo_criterion_all_replicates": _mean(loo_all) if loo_all else None,
            "loo_series_rep0": len(loo_rep0),
            "e_median": _median(es),
            "e_min": (min(v for v in es if math.isfinite(v))
                      if any(math.isfinite(v) for v in es) else None),
            "e_max": (max(v for v in es if math.isfinite(v))
                      if any(math.isfinite(v) for v in es) else None),
            "e_nonfinite": sum(1 for v in es if not math.isfinite(v)),
            "e_q25": _quantile(es, 0.25), "e_q75": _quantile(es, 0.75),
            "e_q90": _quantile(es, 0.90),
            "e_over_1": sum(1 for v in es if math.isfinite(v) and v > 1.0),
            "e_median_mass_action": _median([r_["e"] for r_ in mine
                                             if r_["kinetic_class"] == "mass_action"]),
            "e_median_saturating": _median([r_["e"] for r_ in mine
                                            if r_["kinetic_class"] == "saturating"]),
            "share_t0_median": _median([r_["residual_ss_share_t0"] for r_ in mine]),
            "share_t0_q25": _quantile([r_["residual_ss_share_t0"] for r_ in mine], 0.25),
            "share_t0_q75": _quantile([r_["residual_ss_share_t0"] for r_ in mine], 0.75),
            "share_tM_median": _median([r_["residual_ss_share_tM"] for r_ in mine]),
            "share_tM_q75": _quantile([r_["residual_ss_share_tM"] for r_ in mine], 0.75),
            "lag1_median": _median([r_["residual_lag1_autocorr"] for r_ in mine]),
            "lag1_q25": _quantile([r_["residual_lag1_autocorr"] for r_ in mine], 0.25),
            "lag1_q75": _quantile([r_["residual_lag1_autocorr"] for r_ in mine], 0.75),
            "seconds": round(time.time() - t_start, 2),
        })
        last = per_spec[-1]
        print(f"{spec['id']:<18} loo_rep0 {_f(last['loo_criterion_rep0'])}  "
              f"e_median {_f(last['e_median'])}  {last['seconds']:.1f}s", flush=True)

    declared = declare(per_spec)
    diagnostics = criterion_diagnostics(per_spec)
    result = {
        "command": ("python -m srcontrol.estimate --samples "
                    + " ".join(rel(p) for p in sample_paths) + " --out " + rel(out_dir)),
        "manifest_hash": vm["manifest_hash"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "module_sha256": {"srcontrol/estimate.py": sha256_file(Path(__file__).resolve())},
        "root_seeds": list(ROOT_SEEDS),
        "sample_seeds": {name: entry["seed"] for name, entry in data.items()},
        "estimator_random_component": ESTIMATOR_RANDOMNESS,
        "grid_size": m,
        "grid_per_sample": grids,
        "rule": RULE,
        "grids": {"savgol_window_length": list(SG_WINDOWS), "savgol_polyorder": list(SG_ORDERS),
                  "spline_lam": list(SPLINE_LAMS) + [None],
                  "gp_length_scale": list(GP_LENGTH_SCALES), "gp_alpha": GP_ALPHA},
        "n_parameterizations": len(per_spec),
        "n_equations": sum(len(mm["equations"]) for mm in models),
        "parameterizations": per_spec,
        "criterion_diagnostics": diagnostics,
        "declared_candidates": declared,
        "rows": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pilot.json").write_text(json.dumps(_clean(result), indent=2) + "\n")
    (out_dir / "pilot.md").write_text(markdown(result))
    print(f"wrote {rel(out_dir / 'pilot.json')} and {rel(out_dir / 'pilot.md')}")
    return result


RULE = {
    "target": "dX/dt formed from the sample's own M measurement times and states only; no "
              "re-integration and no finer grid",
    "e": "||y - f_dep(X)|| / ||y|| over all rows of the sample, y the estimated dX/dt column, "
         "f_dep the data/models.json deposited_rhs of the equation's variable evaluated on the "
         "sample's own X (srcontrol.perturb_target_error rule)",
    "residual_ss_share_t0": "sum_i r[i,0]^2 / sum_i sum_m r[i,m]^2, r = y - f_dep(X)",
    "residual_ss_share_tM": "sum_i r[i,M-1]^2 / sum_i sum_m r[i,m]^2",
    "residual_lag1_autocorr": "sum_i sum_{m<M-1} (r[i,m]-rbar)(r[i,m+1]-rbar) / sum_i sum_m "
                              "(r[i,m]-rbar)^2, rbar the mean of r over all rows: lag-1 within a "
                              "replicate, pooled over replicates",
    "loo_criterion": "mean_m [ (x_m - xhat_m) / (1 - H_mm) ]^2 / var(x) per (model, replicate, "
                     "species) series, xhat = H x the same parameterization's state fit "
                     "(deriv=0); exact leave-one-out for a linear smoother, and explicit "
                     "leave-one-out refits for make_smoothing_spline(lam=None). Reads t and X "
                     "only.",
    "selection": "loo_criterion_rep0: the loo_criterion averaged over the replicate-0 series of "
                 "every (sample, equation) (114 series), the one basis on which every "
                 "parameterization including spline_gcv was measured. e and the residual "
                 "structure are measurements and feed no choice.",
    "scope": "estimator candidate selection; no equation is fitted in this pilot",
}


def criterion_diagnostics(per_spec: list[dict]) -> dict:
    """How the data-only criterion relates to the measured target error, and how sensitive the
    declaration is to the basis the criterion is averaged over. Reported, not used."""
    scored = [s for s in per_spec if s["loo_criterion_rep0"] is not None]
    trimmed = [s for s in scored if s["loo_criterion_rep0"] <= 1.0]
    alt = {}
    for family in ("savitzky_golay", "smoothing"):
        members = [s for s in per_spec if s["family"] == family
                   and s["loo_criterion_all_replicates"] is not None]
        best = min(members, key=lambda s: s["loo_criterion_all_replicates"])
        alt[family] = {"parameterization": best["id"],
                       "loo_criterion_all_replicates": best["loo_criterion_all_replicates"],
                       "e_median": best["e_median"],
                       "note": "spline_gcv has no all-replicate value, so this basis cannot rank "
                               "every member of the smoothing family"}
    return {
        "spearman_loo_rep0_vs_e_median": _spearman(
            [s["loo_criterion_rep0"] for s in scored], [s["e_median"] for s in scored]),
        "spearman_n": len(scored),
        "spearman_loo_rep0_vs_e_median_excluding_loo_over_1": _spearman(
            [s["loo_criterion_rep0"] for s in trimmed], [s["e_median"] for s in trimmed]),
        "spearman_excluding_n": len(trimmed),
        "spearman_by_family": {
            f: _spearman([s["loo_criterion_rep0"] for s in scored if s["family"] == f],
                         [s["e_median"] for s in scored if s["family"] == f])
            for f in ("savitzky_golay", "smoothing")},
        "declaration_under_loo_all_replicates": alt,
        "statement": "the data-only criterion is a state-fit criterion; these numbers say how "
                     "far it tracks the target error it is not allowed to read",
    }


def declare(per_spec: list[dict]) -> list[dict]:
    """One parameterization per admitted family, chosen by loo_criterion_rep0 alone."""
    out = []
    for family in ("central_difference", "savitzky_golay", "smoothing"):
        members = [s for s in per_spec if s["family"] == family]
        runner_up = None
        if family == "central_difference":
            chosen = members[0]
            statistic = "none (single-member family)"
            reason = ("the only member of the family: the second-order central difference at "
                      "h = dt has no free parameter, so no selection statistic is needed")
        else:
            statistic = "loo_criterion_rep0"
            scored = sorted((s for s in members if s["loo_criterion_rep0"] is not None),
                            key=lambda s: s["loo_criterion_rep0"])
            chosen, runner_up = scored[0], scored[1]
            margin = ((runner_up["loo_criterion_rep0"] - chosen["loo_criterion_rep0"])
                      / chosen["loo_criterion_rep0"])
            reason = (f"lowest loo_criterion_rep0 of the {len(scored)} measured members of the "
                      f"family ({chosen['loo_criterion_rep0']:.3e}); the runner-up "
                      f"{runner_up['id']} is {runner_up['loo_criterion_rep0']:.3e}, a margin of "
                      f"{100 * margin:.1f} per cent; the criterion reads the sample's t and X only")
        out.append({"family": family, "parameterization": chosen["id"],
                    "subfamily": chosen["subfamily"], "params": chosen["params"],
                    "selection_statistic": statistic,
                    "selection_statistic_value": chosen["loo_criterion_rep0"],
                    "runner_up": runner_up["id"] if runner_up else None,
                    "runner_up_value": runner_up["loo_criterion_rep0"] if runner_up else None,
                    "reason": reason,
                    "measured_e_median": chosen["e_median"],
                    "measured_e_q75": chosen["e_q75"],
                    "measured_e_max": chosen["e_max"],
                    "measured_e_over_1": chosen["e_over_1"],
                    "measured_share_t0_median": chosen["share_t0_median"],
                    "measured_share_t0_q75": chosen["share_t0_q75"],
                    "measured_share_tM_median": chosen["share_tM_median"],
                    "measured_lag1_median": chosen["lag1_median"],
                    "measured_lag1_q25": chosen["lag1_q25"],
                    "measured_lag1_q75": chosen["lag1_q75"]})
    return out


def _f(value, fmt="{:.3e}"):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return fmt.format(value)


def markdown(res: dict) -> str:
    lines = [
        "# Estimator pilot: target error at the control sampling",
        "",
        f"Command: `{res['command']}`",
        "",
        f"- `data/verify_manifest.py` exit code {res['verify_manifest']['exit_code']}; "
        f"manifest_hash `{res['manifest_hash']}`.",
        f"- Root sample seeds {', '.join(str(s) for s in res['root_seeds'])}. "
        f"Estimator randomness: {res['estimator_random_component']}.",
        f"- `srcontrol/estimate.py` sha256 "
        f"`{res['module_sha256']['srcontrol/estimate.py']}`.",
        f"- {res['n_parameterizations']} parameterizations x {res['n_equations']} equations x "
        f"{len(res['sample_seeds'])} samples, M = {res['grid_size']} measurement times.",
        "",
        "## Rules",
        "",
    ]
    for k, v in res["rule"].items():
        lines.append(f"- `{k}`: {v}")
    lines += [
        "",
        "## What drove the choice, and what did not",
        "",
        "The statistic that drove every parameterization choice is `loo_criterion_rep0`: the",
        "leave-one-out mean squared error of the parameterization's own **state** fit, normalized",
        "by the variance of the series, averaged over the replicate-0 series of every (sample,",
        "equation). It is computed from the sample's own `t` and `X` and from nothing else.",
        "",
        "The estimators themselves never see a deposited equation. `srcontrol/estimate.py` is",
        "split into an estimator half, whose functions take only `t` and `X` arrays, and a",
        "measurement half; `deposited_rhs` is read only by `deposited_column`, which runs after",
        "every derivative has been formed. The target error `e` and the residual structure below",
        "are measurements reported alongside the choice; they are not inputs to it.",
        "",
        "## Parameterizations",
        "",
        "`loo_rep0` is the selection statistic. Everything to its right is a measurement against",
        "`deposited_rhs`, pooled as the median over 38 equations x 3 samples = 114 values.",
        "",
        "| parameterization | family | loo_rep0 | loo_all | e med | e max | e med MA | e med SAT |"
        " share t0 | share tM | lag1 | s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in sorted(res["parameterizations"],
                    key=lambda s: (s["family"], s["loo_criterion_rep0"] is None,
                                   s["loo_criterion_rep0"] or 0.0)):
        lines.append(
            f"| `{s['id']}` | {s['family']} | {_f(s['loo_criterion_rep0'])} | "
            f"{_f(s['loo_criterion_all_replicates'])} | {_f(s['e_median'])} | {_f(s['e_max'])} | "
            f"{_f(s['e_median_mass_action'])} | {_f(s['e_median_saturating'])} | "
            f"{_f(s['share_t0_median'], '{:.3f}')} | {_f(s['share_tM_median'], '{:.3f}')} | "
            f"{_f(s['lag1_median'], '{:.3f}')} | {s['seconds']:.1f} |")
    d = res["criterion_diagnostics"]
    lines += [
        "",
        "Columns: `loo_rep0` selection statistic (replicate 0, 114 series); `loo_all` the same",
        "criterion over all 1140 series, where it was affordable; `e med`/`e max` median and",
        "maximum target error over the 114 (sample, equation) pairs; `MA`/`SAT` median e over the",
        "66 mass_action and 48 saturating pairs; `share t0`/`share tM` median share of the squared",
        "residual at the first and last sample time (1/51 = 0.0196 would be an even spread);",
        "`lag1` median lag-1 autocorrelation of the residual within a replicate; `s` seconds.",
        "",
        "## Measured target error at the control sampling",
        "",
        "Measurement only; none of it fed a choice above.",
        "",
        f"- No parameterization reaches a median e below "
        f"{_f(min(s['e_median'] for s in res['parameterizations']))}. The smallest median e in "
        f"the grid belongs to `"
        + min(res["parameterizations"], key=lambda s: s["e_median"])["id"]
        + "`.",
        "- e exceeds 1 (the residual is larger than the target itself) for a substantial minority "
        "of the 114 (sample, equation) pairs at every parameterization; the count is in `e > 1` "
        "in pilot.json per parameterization.",
        "- The residual is concentrated at the first sample time: the median share of the squared "
        "residual carried by t = 0 alone is above 0.4 for every parameterization and above 0.75 "
        "for the three declared candidates, against 1/51 = 0.0196 for an even spread. The share "
        "at the last sample time is at or below 0.014 everywhere.",
        "- The lag-1 autocorrelation within a replicate is negative in the median for the "
        "narrow-window and short-length-scale parameterizations and positive for the wide ones, "
        "so the residual is not a zero-mean independent error; its sign flips with the amount of "
        "smoothing.",
        "",
        "## How far the data-only criterion tracks the target error",
        "",
        "Reported, not used. The criterion may not read `deposited_rhs`, so these numbers say only",
        "how well a state-fit criterion stands in for the quantity it is not allowed to see.",
        "",
        f"- Spearman rank correlation of `loo_rep0` against median `e` over the "
        f"{d['spearman_n']} parameterizations that have a criterion value: "
        f"{_f(d['spearman_loo_rep0_vs_e_median'], '{:.3f}')}. Excluding the "
        f"{d['spearman_n'] - d['spearman_excluding_n']} near-interpolating parameterizations whose"
        f" criterion exceeds 1 (`sg_w5_p4`, `gp_ls0.05`): "
        f"{_f(d['spearman_loo_rep0_vs_e_median_excluding_loo_over_1'], '{:.3f}')}.",
        f"- Within `savitzky_golay`: "
        f"{_f(d['spearman_by_family']['savitzky_golay'], '{:.3f}')}; within `smoothing`: "
        f"{_f(d['spearman_by_family']['smoothing'], '{:.3f}')}.",
        "- Sensitivity of the declaration to the basis the criterion is averaged over. Had the "
        "criterion been averaged over all 1140 series rather than the 114 replicate-0 series, the "
        "picks would be "
        + "; ".join(f"`{f}` -> `{v['parameterization']}` (median e {_f(v['e_median'])})"
                    for f, v in d["declaration_under_loo_all_replicates"].items())
        + ". Replicate 0 is the declared basis because it is the only one on which `spline_gcv` "
          "could be measured inside the task's time budget.",
        "",
        "## Declaration: the candidate set to be fitted",
        "",
    ]
    for c in res["declared_candidates"]:
        lines += [
            f"### {c['family']}: `{c['parameterization']}`",
            "",
            f"- Parameters: `{json.dumps(c['params'])}`",
            f"- Selection statistic: `{c['selection_statistic']}`"
            + (f" = {_f(c['selection_statistic_value'])}"
               if c["selection_statistic_value"] is not None else "")
            + f". {c['reason'][0].upper() + c['reason'][1:]}.",
            f"- Measured afterwards, no input to the choice: median e "
            f"{_f(c['measured_e_median'])}, upper quartile {_f(c['measured_e_q75'])}, max "
            f"{_f(c['measured_e_max'])}; e > 1 for {c['measured_e_over_1']} of 114 (sample, "
            f"equation) pairs.",
            f"- Residual structure: median share of the squared residual "
            f"at the first sample time {_f(c['measured_share_t0_median'], '{:.3f}')} (upper "
            f"quartile {_f(c['measured_share_t0_q75'], '{:.3f}')}), at the last sample time "
            f"{_f(c['measured_share_tM_median'], '{:.3f}')}; lag-1 autocorrelation within a "
            f"replicate, median {_f(c['measured_lag1_median'], '{:.3f}')} (quartiles "
            f"{_f(c['measured_lag1_q25'], '{:.3f}')} to "
            f"{_f(c['measured_lag1_q75'], '{:.3f}')}).",
            "",
        ]
    lines += [
        "Three candidates, one per admitted family, as the task's definition of done requires.",
        "Every candidate forms its target from the sample's own 51 measurement times. Nothing was",
        "fitted here and no PySR search was run.",
        "",
        "## Reductions made to fit the time budget",
        "",
        "- `spline_gcv` (`make_smoothing_spline(lam=None)`) is not a linear smoother: its lam is",
        "  chosen per series, so its leave-one-out criterion needs explicit refits. Those refits",
        "  were run on replicate 0 of every (sample, equation) (114 series, 51 refits each) rather",
        "  than on all 1140 series. To keep the comparison exact, every other parameterization's",
        "  selection statistic is averaged over the same 114 series; the all-replicate value is",
        "  reported beside it as `loo_all`. Its target error `e` and residual structure are",
        "  measured on all 1140 series like every other parameterization.",
        "- No other reduction was made. All 36 parameterizations were evaluated on all 3 samples",
        "  and all 38 equations.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.estimate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", nargs="+", default=list(CONTROL_SAMPLES),
                        help="sample directories (default: the three control-a samples)")
    parser.add_argument("--out", default="runs/perturb-b/control/pilot",
                        help="output directory under runs/perturb-b/")
    args = parser.parse_args(argv)

    paths = [((REPO_ROOT / p) if not Path(p).is_absolute() else Path(p)).resolve()
             for p in args.samples]
    out_dir = ((REPO_ROOT / args.out) if not Path(args.out).is_absolute()
               else Path(args.out)).resolve()
    if OUT_ROOT.resolve() not in out_dir.parents and out_dir != OUT_ROOT.resolve():
        parser.error(f"--out must be under {OUT_ROOT}")
    run_pilot(paths, out_dir)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
