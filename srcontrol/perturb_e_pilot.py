"""perturb-e stage (a) no-fit pilot: finite-difference orders p in {2, 4, 6, 8}.

    .venv/bin/python -m srcontrol.perturb_e_pilot run
        # refuses if pilot.json, any fd2 target-error file or any fd4/fd6/fd8 directory already
        # exists

Steps:

1. Operators and operator check. For p in {2, 4, 6, 8}, D_p is the 101 x 101 first-derivative
   operator on the uniform grid t_k = k stop/100, k = 0..100: row k uses the (p + 1)-point stencil
   of consecutive indices a..a+p, a = min(max(k - p/2, 0), 100 - p), with Fornberg (1988) weights
   computed here in numpy float64 (fornberg_weights) for the node offsets 0..p relative to t_a in
   units of h = stop/100, evaluated at k - a. fd_operator_u(p) holds D_p in u = t/stop units
   (weights / du, du = 1/100), so D_p = fd_operator_u(p) / stop. The operator check tests, per
   model stop and p: (i) D_p s^k, s = t/stop, k = 0..p, against k s^(k-1)/stop at the sample's own
   101 times, within 1e-9 of that derivative's maximum absolute value (k = 0: exact derivative 0;
   bound 1e-9 / stop, the k = 1 derivative's maximum); (ii) every stencil index in 0..100; (iii) D_2
   against srcontrol.estimate.central_operator(101) / stop within 1e-12 relative per row. The
   operator check fails if (i) or (ii) fails; then pilot.json records it and no target error is
   computed.
2. Targets. y_p = (fd_operator_u(p) @ block(X_101)) / span, span = t_100 - t_0 = stop, the operation
   order of srcontrol.estimate.Estimator.derivative; X_101 = source X[:, 0::16, :]; rows t_1..t_100
   kept (4000 rows per equation). y_2 is compared with fd2's stored dXdt (numpy.array_equal, and per
   (replicate, species) series max|a - b| <= 1e-12 max|b|). Reference (reported only, never a
   target): srcontrol.perturb_c_level.central_h1 on all 1601 source times (central_operator(1601)),
   rows at full-grid indices 16, 32, ..., 1600.
3. Target error and structure. Per variant (fd2, fd4, fd6, fd8, ref1601) a temporary sample
   directory under $TMPDIR in fd2's layout (fd2's meta.json files copied, npz with fd2's t, X and
   the variant's dXdt, level.json with absolute sample paths) is evaluated by
   srcontrol.perturb_d_target_error.process_new_config (imported unchanged; its SCREEN_ROOT is
   rebound in this process only), which calls srcontrol.perturb_c_target_error.compute_level, its
   add_data_structure (srcontrol.estimate.residual_statistics / deposited_column) and
   srcontrol.perturb_c_bm_control.target_error; the temporary directory is removed after its
   target_error_structure.json is read.
4. fd2 target-error files: process_new_config("fd2") with SCREEN_ROOT = runs/perturb-e/control
   writes fd2/target_error.json, fd2/data-bm/target_error.json and fd2/target_error_structure.json
   (the format of runs/perturb-d/early/m101-n40/; models_manifest_hash added as
   srcontrol.perturb_d_early does); per-pair e is compared with the pilot's p = 2 values.
5. Carry rule: among p in {4, 6, 8} whose median e over the 42 saturating pairs is
   below that of p = 2, carry the at most 2 with the smallest median saturating e (ties by median e
   over all 111 pairs, then the lower p).
6. pilot.json is written; then, per carried p, runs/perturb-e/control/fd<p>/ in fd2's format
   (same t, X, level.json and meta.json keys; estimator order p and its stencil rule; dXdt = y_p)
   and its three target-error files, whose per-pair e is compared with the pilot's; pilot.json is
   then updated with a carried_directories block (its first write time and sha256 are kept).

Data provenance: data/verify_manifest.py exit 0 and manifest_hash, and the runs/perturb-c/models/
manifest hash, before and after, in every output. Random seeds: root seeds and kept draw indices
copied from fd2 into every fd<p> directory and checked against the source npz. Script sha256: this
module and every srcontrol module loaded (script_sha256), and the operator code (sha256 of each
function's source text, operator_code_sha256), in pilot.json. Only the threshold calibration, the
reported e and structure and the carry rule read deposited_rhs; the operators and targets read
none. This module imports neither pysr nor roadrunner (asserted).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

import srcontrol.perturb_e_control as pc            # imports perturb_d_screen, perturb_c_level
import srcontrol.perturb_d_target_error as te       # imported unchanged
import srcontrol.perturb_c_bm_fit  # noqa: F401     (selection check; loaded before hashing)
import srcontrol.perturb_c_fit  # noqa: F401
from srcontrol.estimate import _block, _unblock, central_operator, unit_times

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

ps, lv, li = pc.ps, pc.lv, pc.li

MODULE = "srcontrol/perturb_e_pilot.py"
REPO_ROOT = pc.REPO_ROOT
CONTROL = pc.CONTROL
FD2 = CONTROL / "fd2"
PILOT_JSON = CONTROL / "pilot.json"
PILOT_MD = CONTROL / "pilot.md"
ROOT_SEEDS = tuple(pc.ROOT_SEEDS)
ORDERS = (2, 4, 6, 8)
CARRY_FROM = (4, 6, 8)
CARRY_MAX = 2
M = pc.M                                             # 101
IDX = pc.IDX                                         # 0, 16, ..., 1600
RETAINED = pc.RETAINED                               # 16, 32, ..., 1600
OPERATOR_TOL = 1e-9
D2_TOL = 1e-12
TARGET_TOL = pc.TOL                                  # 1e-12
E_BAR = 0.05
EVEN = 1.0 / (M - 1)
N_PAIRS = 111
N_CLASS = {"mass_action": 69, "saturating": 42}
REF = "ref1601"
VARIANTS = tuple(f"fd{p}" for p in ORDERS) + (REF,)
INTERIOR_WEIGHTS = {2: "(-1, 0, 1) / (2h)", 4: "(1, -8, 0, 8, -1) / (12h)",
                    6: "(-1, 9, -45, 0, 45, -9, 1) / (60h)",
                    8: "(3, -32, 168, -672, 0, 672, -168, 32, -3) / (840h)"}
CARRY_RULE = ("Stage (a): the orders carried to stage (b) are, among p in {4, 6, 8} whose "
              "median e over the 42 saturating pairs is below that of p = 2, the at most 2 with the "
              "smallest median saturating e (ties by median e over all 111 pairs, then the lower p).")
OPERATOR_RULE = ("Operator check: fails if, for some p in {2, 4, 6, 8} and some model's "
                 "101-time grid, the order-p operator applied to s^k (s = t/stop, k = 0, ..., p) "
                 "departs from k s^(k-1) / stop by more than 1e-9 of its maximum absolute value, "
                 "or a stencil reads a time outside t_0, ..., t_100. Evaluated at each model's own "
                 "sample times t = source t[0::16]; for k >= 1 the bound is 1e-9 max_t "
                 "|k s^(k-1) / stop| = 1e-9 k / stop; for k = 0 the exact derivative is 0 and the "
                 "bound is 1e-9 / stop (the k = 1 derivative's maximum).")
TE_METHOD = ("temporary sample directory per variant under $TMPDIR (fd2's layout: fd2's meta.json "
             "files copied, npz with fd2's t and X and the variant's dXdt, level.json from fd2's "
             "with absolute sample paths), evaluated by "
             "srcontrol.perturb_d_target_error.process_new_config imported unchanged with its "
             "SCREEN_ROOT rebound to the temporary root in this process only; removed after its "
             "target_error_structure.json is read")
CLASS_RULE = ("saturating iff denominator_species is non-empty (a dynamic species appears in a "
              "denominator of deposited_rhs): data/models.json for the 8 data/models.json models, "
              "runs/perturb-c/models/candidates_gate.json models_json_record for BIOMD0000001047 "
              "and BIOMD0000000900")


# ---------------------------------------------------------------------------------------------
# Finite-difference operators (no deposited equation is read here)
# ---------------------------------------------------------------------------------------------


def fornberg_weights(z: float, x: np.ndarray, m: int) -> np.ndarray:
    """Fornberg (1988) weights c[j, d] of derivative order d = 0..m at z on the nodes x[0..n]
    (B. Fornberg, Math. Comp. 51 (1988) 699-706; SIAM Rev. 40 (1998) 685-691), float64."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size - 1
    c = np.zeros((n + 1, m + 1), dtype=np.float64)
    c1 = 1.0
    c4 = x[0] - z
    c[0, 0] = 1.0
    for i in range(1, n + 1):
        mn = min(i, m)
        c2 = 1.0
        c5 = c4
        c4 = x[i] - z
        for j in range(i):
            c3 = x[i] - x[j]
            c2 = c2 * c3
            if j == i - 1:
                for d in range(mn, 0, -1):
                    c[i, d] = c1 * (d * c[i - 1, d - 1] - c5 * c[i - 1, d]) / c2
                c[i, 0] = -c1 * c5 * c[i - 1, 0] / c2
            for d in range(mn, 0, -1):
                c[j, d] = (c4 * c[j, d] - d * c[j, d - 1]) / c3
            c[j, 0] = c4 * c[j, 0] / c3
        c1 = c2
    return c


def stencil_start(k: int, p: int, m: int = M) -> int:
    """a = min(max(k - p/2, 0), (m - 1) - p): first index of row k's (p + 1)-point stencil."""
    return min(max(k - p // 2, 0), (m - 1) - p)


def fd_operator_u(p: int, m: int = M) -> tuple[np.ndarray, list[int]]:
    """(D, starts): the order-p first-derivative operator in u = t/stop units on m uniform times
    (du = 1/(m - 1)); D_p in t units is D / stop."""
    if p % 2 or p < 2 or p > m - 1:
        raise ValueError(f"p = {p}: need an even order 2 <= p <= {m - 1}")
    du = 1.0 / (m - 1)
    d = np.zeros((m, m), dtype=np.float64)
    nodes = np.arange(p + 1, dtype=np.float64)
    starts = []
    for k in range(m):
        a = stencil_start(k, p, m)
        w = fornberg_weights(float(k - a), nodes, 1)[:, 1]
        d[k, a:a + p + 1] = w / du
        starts.append(a)
    return d, starts


def fd_target(d_u: np.ndarray, t101: np.ndarray, x101: np.ndarray) -> np.ndarray:
    """(D_u @ block(X)) / span on the 101 sample times, rows t_1, ..., t_100 kept."""
    _, span = unit_times(t101)
    r, m, s = x101.shape
    if m != d_u.shape[0]:
        raise ValueError("grid size differs from the operator")
    return _unblock((d_u @ _block(x101)) / span, r, s)[:, 1:, :]


def stencil_rule(p: int) -> str:
    if p == 2:
        return pc.STENCIL_RULE_P2
    h = p // 2
    return (f"at each t_k the {p + 1}-point stencil of consecutive sample times t_a, ..., t_(a+{p}), "
            f"a = min(max(k - {h}, 0), {100 - p}): centered on t_k for k = {h}, ..., {100 - h} "
            f"(weights {INTERIOR_WEIGHTS[p]}) and shifted to the nearest position inside t_0, ..., "
            f"t_100 at the ends (k = 0, ..., {h - 1}: a = 0; k = {100 - h + 1}, ..., 100: "
            f"a = {100 - p}); Fornberg weights exact for polynomials of degree <= {p}; h = stop/100")


def estimator_record(p: int) -> dict:
    if p == 2:
        return pc.estimator_record(2)
    return {"id": f"fd{p}", "family": "finite_difference", "order": p,
            "stencil_rule": stencil_rule(p),
            "implementation": ("srcontrol.perturb_e_pilot.fd_target(fd_operator_u(p), t_101, X_101): "
                               "Fornberg weights (srcontrol.perturb_e_pilot.fornberg_weights, numpy "
                               "float64) on the node offsets 0..p in units of h, divided by "
                               "du = 1/100; (D_u @ block(X_101)) / stop, the operation order of "
                               "srcontrol.estimate.Estimator.derivative"),
            "module": MODULE,
            "grid": ("the 101-point full-window grid of the sample's own times (full-grid "
                     "indices 0, 16, ..., 1600); the row-set slice is applied to its output"),
            "random_component": "none: fixed finite-difference weights; deterministic"}


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def loaded_module_hashes() -> dict:
    out = {MODULE: ps.sha256_file(REPO_ROOT / MODULE)}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.startswith("srcontrol") and f:
            out[ps.rel(Path(f))] = ps.sha256_file(Path(f))
    return out


def operator_code_hashes() -> dict:
    fns = {"srcontrol.perturb_e_pilot.fornberg_weights": fornberg_weights,
           "srcontrol.perturb_e_pilot.stencil_start": stencil_start,
           "srcontrol.perturb_e_pilot.fd_operator_u": fd_operator_u,
           "srcontrol.perturb_e_pilot.fd_target": fd_target,
           "srcontrol.estimate.central_operator": central_operator,
           "srcontrol.estimate.unit_times": unit_times,
           "srcontrol.estimate._block": _block, "srcontrol.estimate._unblock": _unblock}
    return {k: sha256_text(inspect.getsource(f)) for k, f in fns.items()}


def kinetic_classes(specs: list[dict]) -> dict:
    out = {}
    for spec in specs:
        for eq in spec["record"]["equations"]:
            cls = "saturating" if eq["denominator_species"] else "mass_action"
            out[(spec["model_id"], eq["variable"])] = cls
    return out


def q(vals: list[float], pct: float) -> float | None:
    """pct = 50: numpy.median (as srcontrol.perturb_d_target_error.pooled_structure); else
    numpy.percentile with linear interpolation."""
    if not vals:
        return None
    a = np.asarray(vals, dtype=float)
    return float(np.median(a)) if pct == 50 else float(np.percentile(a, pct))


def block_stats(rows: list[dict]) -> dict:
    e = [r["e"] for r in rows]
    lag = [r["lag1"] for r in rows if r["lag1"] is not None]
    sf = [r["share_first"] for r in rows if r["share_first"] is not None]
    sl = [r["share_last"] for r in rows if r["share_last"] is not None]
    return {"n": len(rows), "median_e": q(e, 50), "q25_e": q(e, 25), "q75_e": q(e, 75),
            "min_e": float(min(e)), "max_e": float(max(e)),
            "nonfinite_e": int(sum(1 for v in e if not np.isfinite(v))),
            "count_e_le_0.05": int(sum(1 for v in e if v <= E_BAR)),
            "count_lag1_neg": int(sum(1 for v in lag if v < 0)), "count_lag1_available": len(lag),
            "median_lag1": q(lag, 50),
            "median_share_first": q(sf, 50), "q25_share_first": q(sf, 25),
            "q75_share_first": q(sf, 75), "share_first_available": len(sf),
            "median_share_last": q(sl, 50), "q25_share_last": q(sl, 25),
            "q75_share_last": q(sl, 75), "share_last_available": len(sl),
            "count_share_first_gt_even": int(sum(1 for v in sf if v > EVEN)),
            "count_share_last_gt_even": int(sum(1 for v in sl if v > EVEN))}


def variant_stats(rows: list[dict]) -> dict:
    return {"overall": block_stats(rows),
            "mass_action": block_stats([r for r in rows if r["kinetic_class"] == "mass_action"]),
            "saturating": block_stats([r for r in rows if r["kinetic_class"] == "saturating"]),
            "even_spread_reference": EVEN, "even_spread_reference_rule": "1 / (M - 1), M = 101",
            "quantile_method": "medians numpy.median; quartiles numpy.percentile, linear "
                               "interpolation"}


# ---------------------------------------------------------------------------------------------
# Step 1: operator check
# ---------------------------------------------------------------------------------------------


def operator_check(ops: dict, grids: dict) -> dict:
    per_p = {}
    fires = False
    c101 = central_operator(M)
    for p in ORDERS:
        d_u, starts = ops[p]
        idx_ok = all(0 <= a and a + p <= M - 1 for a in starts)
        nz_ok = True
        for k in range(M):
            cols = np.nonzero(d_u[k])[0]
            if cols.size and (cols.min() < starts[k] or cols.max() > starts[k] + p):
                nz_ok = False
        models, worst = {}, 0.0
        poly_ok = True
        for mid, (t101, stop) in grids.items():
            d_t = d_u / stop
            s = t101 / stop
            devs = []
            for k in range(p + 1):
                got = d_t @ (s ** k)
                exact = (k * s ** (k - 1) / stop) if k >= 1 else np.zeros_like(s)
                dev = float(np.max(np.abs(got - exact)))
                scale = float(np.max(np.abs(exact))) if k >= 1 else 1.0 / stop
                ratio = dev / scale
                ok = dev <= OPERATOR_TOL * scale
                poly_ok = poly_ok and ok
                worst = max(worst, ratio)
                devs.append({"k": k, "max_abs_dev": dev, "scale": scale, "dev_over_scale": ratio,
                             "pass": bool(ok)})
            models[mid] = {"stop": stop, "per_k": devs,
                           "max_dev_over_scale": max(x["dev_over_scale"] for x in devs)}
        rec = {"p": p, "check_i_polynomial_exactness": {"pass": bool(poly_ok),
                                                        "max_dev_over_scale": worst,
                                                        "tolerance": OPERATOR_TOL,
                                                        "per_model": models},
               "check_ii_stencil_indices": {"pass": bool(idx_ok and nz_ok),
                                            "starts_in_range": bool(idx_ok),
                                            "nonzeros_within_stencil": bool(nz_ok),
                                            "min_index": int(min(starts)),
                                            "max_index": int(max(starts) + p),
                                            "starts_first_rows": starts[:p // 2 + 1],
                                            "starts_last_rows": starts[-(p // 2 + 1):]},
               "weights_row_interior_u_units_times_du": [float(v) for v in
                                                         (d_u[50, 50 - p // 2:51 + p // 2]
                                                          / (M - 1))],
               "weights_row_0_u_units_times_du": [float(v) for v in d_u[0, :p + 1] / (M - 1)],
               "row_sum_max_abs_u_units": float(np.max(np.abs(d_u.sum(axis=1))))}
        if p == 2:
            row_ok, row_worst = True, 0.0
            for mid, (t101, stop) in grids.items():
                a, b = d_u / stop, c101 / stop
                diff = np.abs(a - b).max(axis=1)
                scale = np.abs(b).max(axis=1)
                row_ok = row_ok and bool(np.all(diff <= D2_TOL * scale))
                row_worst = max(row_worst, float(np.max(diff / scale)))
            rec["check_iii_d2_vs_central_operator"] = {
                "pass": row_ok, "max_row_rel_diff": row_worst, "tolerance": D2_TOL,
                "array_equal_u_units": bool(np.array_equal(d_u, c101)),
                "rule": "per row max|D_2 - central_operator(101)/stop| <= 1e-12 max|row| for "
                        "every model stop; array_equal_u_units compares fd_operator_u(2) with "
                        "central_operator(101) bitwise"}
        fires = fires or not (poly_ok and idx_ok and nz_ok)
        per_p[f"p{p}"] = rec
    return {"rule": OPERATOR_RULE, "failed": bool(fires), "per_p": per_p,
            "grid_rule": ("each model's own 101 sample times t = source t[0::16] "
                          "(numpy.linspace(0, stop, 1601)[0::16]), s = t / stop"),
            "failed_rule": "failed if check (i) or (ii) fails for any p and model"}


# ---------------------------------------------------------------------------------------------
# Step 2: targets
# ---------------------------------------------------------------------------------------------


def build_targets(specs: list[dict], ops: dict) -> dict:
    """In-memory t, X (fd2's retained rows) and dXdt per variant, per (seed, model)."""
    base, tg, p2_check, src_checks, fd2_checks = {}, {v: {} for v in VARIANTS}, [], {}, []
    for seed in ROOT_SEEDS:
        src = pc.load_source(seed)
        src_checks[f"s{seed}"] = pc.check_recorded_hashes(src["meta"]["sha256"],
                                                           f"{src['path']}/meta.json")
        for spec in specs:
            mid, grp = spec["model_id"], ps.group(spec)
            a = src["arrays"][mid]
            t_full, x_full = a["t"], a["X"]
            if x_full.shape[0] != pc.N or len(a["kept"]) != pc.N:
                raise SystemExit(f"s{seed} {mid}: source has {x_full.shape[0]} replicates")
            t101, x101 = t_full[IDX], x_full[:, IDX, :]
            with np.load(FD2 / grp / f"s{seed}" / f"{mid}.npz") as z:
                t_s, x_s, d_s = np.asarray(z["t"]), np.asarray(z["X"]), np.asarray(z["dXdt"])
                sp_s = [str(s) for s in z["species"]]
            tx_ok = (np.array_equal(t_s, t101[1:]) and np.array_equal(x_s, x101[:, 1:, :])
                     and sp_s == a["species"])
            kept_meta = json.loads((FD2 / grp / f"s{seed}" / "meta.json").read_text()
                                   )["models"][mid]["kept_draw_indices"]
            kept_ok = list(kept_meta) == list(a["kept"])
            fd2_checks.append({"seed": seed, "model_id": mid, "t_X_species_equal_fd2": bool(tx_ok),
                               "kept_draw_indices_equal_fd2_meta": bool(kept_ok)})
            if not (tx_ok and kept_ok):
                raise SystemExit(f"s{seed} {mid}: fd2's stored t/X/species/kept differ from source")
            base[(seed, mid)] = {"t": t101[1:], "X": x101[:, 1:, :], "species": a["species"],
                                 "group": grp}
            for p in ORDERS:
                tg[f"fd{p}"][(seed, mid)] = fd_target(ops[p][0], t101, x101)
            chk = pc.series_check(tg["fd2"][(seed, mid)], d_s)
            p2_check.append({"seed": seed, "model_id": mid, "array_equal": chk["array_equal"],
                             "pass_1e-12_series_max": chk["pass"],
                             "max_rel_diff_series": chk.get("max_rel_diff_series"),
                             "series": chk.get("series")})
            tg[REF][(seed, mid)] = lv.central_h1(t_full, x_full)[:, RETAINED, :]
            for v in VARIANTS:
                y = tg[v][(seed, mid)]
                if y.shape != (pc.N, M - 1, len(a["species"])) or not np.all(np.isfinite(y)):
                    raise SystemExit(f"s{seed} {mid} {v}: target shape {y.shape} or non-finite")
        del src
    n_eq = sum(1 for c in p2_check if c["array_equal"])
    n_tol = sum(1 for c in p2_check if c["pass_1e-12_series_max"])
    if n_tol != len(p2_check):
        raise SystemExit(f"y_2 differs from fd2's stored dXdt beyond 1e-12 at "
                         f"{len(p2_check) - n_tol} (seed, model) pairs")
    return {"base": base, "targets": tg, "source_sha256_check": src_checks,
            "fd2_input_check": fd2_checks,
            "p2_vs_fd2": {"pairs": len(p2_check), "array_equal": n_eq, "pass_1e-12": n_tol,
                          "result": ("array_equal at every (seed, model)" if n_eq == len(p2_check)
                                     else "max deviation <= 1e-12 of the series maximum at every "
                                          "(seed, model); array_equal at "
                                          f"{n_eq} of {len(p2_check)}"),
                          "max_rel_diff_series": max(c["max_rel_diff_series"] or 0.0
                                                     for c in p2_check),
                          "per_seed_model": p2_check}}


# ---------------------------------------------------------------------------------------------
# Step 3: target error through the existing modules (temporary sample directories)
# ---------------------------------------------------------------------------------------------


def write_sample_dirs(cdir: Path, variant: str, base: dict, targets: dict, compress: bool) -> dict:
    """npz per model (t, X, dXdt, species; np.savez as fd2) under cdir/{data,data-bm}/s<seed>/."""
    paths = {}
    for (seed, mid), b in base.items():
        out = cdir / b["group"] / f"s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        paths[(seed, b["group"])] = out
        fn = np.savez_compressed if compress else np.savez
        fn(out / f"{mid}.npz", t=b["t"], X=b["X"], dXdt=targets[(seed, mid)],
           species=np.array(b["species"], dtype=np.str_))
    return paths


def temp_level(fd2_level: dict, variant: str, cdir: Path) -> dict:
    lvl = copy.deepcopy(fd2_level)
    lvl["level_name"] = variant
    lvl["config_id"] = variant
    lvl["estimator"] = (estimator_record(int(variant[2:])) if variant != REF else
                        {"id": REF, "family": "finite_difference", "order": 2,
                         "rule": "srcontrol.perturb_c_level.central_h1 on all 1601 source times "
                                 "(central_operator(1601), h = stop/1600), rows at full-grid "
                                 "indices 16, ..., 1600; reported only, never a target"})
    for key, grp in (("samples", "data"), ("samples_bm", "data-bm")):
        for sk, s in lvl[key].items():
            s["path"] = str(cdir / grp / sk)
    return lvl


def postprocess_te(cdir: Path, mm: dict) -> None:
    for p in (cdir / "target_error.json", cdir / "data-bm" / "target_error.json",
              cdir / "target_error_structure.json"):
        d = json.loads(p.read_text())
        d["models_manifest_hash"] = mm["manifest_hash"]
        ps.write_json(p, d)


def read_pairs(cdir: Path, classes: dict) -> tuple[dict, dict]:
    st = json.loads((cdir / "target_error_structure.json").read_text())
    rows = {}
    for r in st["per_pair"]:
        key = (int(r["seed"]), r["model_id"], r["variable"])
        cls = classes[(r["model_id"], r["variable"])]
        if r["kinetic_class"] != cls:
            raise SystemExit(f"{key}: kinetic_class {r['kinetic_class']} differs from the "
                             f"denominator_species rule ({cls})")
        rows[key] = {"seed": key[0], "model_id": key[1], "variable": key[2],
                     "kinetic_class": cls, "e": float(r["e"]),
                     "share_first": r["residual_ss_share_t0"],
                     "share_last": r["residual_ss_share_tM"],
                     "lag1": r["residual_lag1_autocorr"]}
    if len(rows) != N_PAIRS:
        raise SystemExit(f"{cdir}: {len(rows)} pairs, expected {N_PAIRS}")
    n_cls = {c: sum(1 for r in rows.values() if r["kinetic_class"] == c) for c in N_CLASS}
    if n_cls != N_CLASS:
        raise SystemExit(f"{cdir}: class counts {n_cls} differ from {N_CLASS}")
    return rows, st["pooled"]


def run_temp_variant(tmp_root: Path, variant: str, fd2_level: dict, base: dict, targets: dict,
                     classes: dict, vm: dict, mm: dict, hashes: dict, command: str) -> dict:
    cdir = tmp_root / variant
    write_sample_dirs(cdir, variant, base, targets, compress=False)
    for seed in ROOT_SEEDS:
        for grp in ("data", "data-bm"):
            shutil.copyfile(FD2 / grp / f"s{seed}" / "meta.json", cdir / grp / f"s{seed}" / "meta.json")
    ps.write_json(cdir / "level.json", temp_level(fd2_level, variant, cdir))
    te.SCREEN_ROOT = tmp_root
    t0 = time.time()
    te.process_new_config(variant, vm, mm, hashes, f"{command} (pilot variant {variant})")
    rows, pooled = read_pairs(cdir, classes)
    shutil.rmtree(cdir)
    return {"rows": rows, "te_pooled": pooled, "wall_s": round(time.time() - t0, 2)}


def compare_e(a: dict, b: dict) -> dict:
    keys = sorted(a)
    if sorted(b) != keys:
        raise SystemExit("pair sets differ")
    eq = sum(1 for k in keys if a[k]["e"] == b[k]["e"])
    close = sum(1 for k in keys if abs(a[k]["e"] - b[k]["e"]) <= 1e-12 * max(1.0, abs(b[k]["e"])))
    return {"pairs": len(keys), "e_equal": eq, "e_equal_within_1e-12": close,
            "max_abs_diff": max(abs(a[k]["e"] - b[k]["e"]) for k in keys)}


# ---------------------------------------------------------------------------------------------
# Step 5: carry rule
# ---------------------------------------------------------------------------------------------


def carry(stats: dict) -> dict:
    base_sat = stats["fd2"]["saturating"]["median_e"]
    values = {}
    for p in ORDERS:
        s = stats[f"fd{p}"]
        values[f"p{p}"] = {"median_e_saturating": s["saturating"]["median_e"],
                           "median_e_all": s["overall"]["median_e"],
                           "median_e_saturating_minus_p2": s["saturating"]["median_e"] - base_sat,
                           "median_e_saturating_ratio_to_p2": s["saturating"]["median_e"] / base_sat}
    eligible = [p for p in CARRY_FROM if values[f"p{p}"]["median_e_saturating"] < base_sat]
    ranked = sorted(eligible, key=lambda p: (values[f"p{p}"]["median_e_saturating"],
                                             values[f"p{p}"]["median_e_all"], p))
    carried = ranked[:CARRY_MAX]
    margins = {"eligibility_margin_to_p2": {f"p{p}": values[f"p{p}"]["median_e_saturating_minus_p2"]
                                            for p in CARRY_FROM}}
    if len(ranked) > CARRY_MAX:
        a, b = ranked[CARRY_MAX - 1], ranked[CARRY_MAX]
        margins["rank_cut"] = {"last_carried": a, "first_not_carried": b,
                               "median_e_saturating_difference":
                                   values[f"p{b}"]["median_e_saturating"]
                                   - values[f"p{a}"]["median_e_saturating"]}
    ties = len({values[f"p{p}"]["median_e_saturating"] for p in ranked}) != len(ranked)
    return {"rule": CARRY_RULE, "p2_median_e_saturating": base_sat, "values": values,
            "eligible": eligible, "ranked": ranked, "tie_break_used": bool(ties),
            "carried": carried, "margins": margins}


# ---------------------------------------------------------------------------------------------
# Step 6: carried candidate directories in fd2's format
# ---------------------------------------------------------------------------------------------


def write_candidate(p: int, base: dict, y: dict, vm: dict, mm: dict, hashes: dict,
                    command: str) -> dict:
    t_start = time.time()
    name = f"fd{p}"
    cdir = CONTROL / name
    if cdir.exists():
        raise SystemExit(f"{ps.rel(cdir)} exists; not overwritten")
    fd2_level = json.loads((FD2 / "level.json").read_text())
    est = estimator_record(p)
    samples = {"data": {}, "data-bm": {}}
    for seed in ROOT_SEEDS:
        for grp in ("data", "data-bm"):
            out = cdir / grp / f"s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            meta = json.loads((FD2 / grp / f"s{seed}" / "meta.json").read_text())
            models = {}
            for mid in meta["model_ids"]:
                b = base[(seed, mid)]
                np.savez(out / f"{mid}.npz", t=b["t"], X=b["X"], dXdt=y[(seed, mid)],
                         species=np.array(b["species"], dtype=np.str_))
                with np.load(out / f"{mid}.npz") as z, \
                        np.load(FD2 / grp / f"s{seed}" / f"{mid}.npz") as z2:
                    d_w = np.array(z["dXdt"])
                    check = {"shape": list(z["X"].shape),
                             "rows_per_equation": int(z["X"].shape[0] * z["X"].shape[1]),
                             "t_identical": bool(np.array_equal(z["t"], b["t"])),
                             "X_identical": bool(np.array_equal(z["X"], b["X"])),
                             "dXdt_identical": bool(np.array_equal(d_w, y[(seed, mid)])),
                             "t_equals_source_retained": bool(np.array_equal(z["t"], z2["t"])),
                             "species_identical": [str(s) for s in z["species"]] == b["species"],
                             "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(d_w))),
                             "dXdt_max_abs": float(np.nanmax(np.abs(d_w)))}
                    x_fd2 = bool(np.array_equal(z["X"], z2["X"]))
                if not (all(check[k] for k in ("t_identical", "X_identical", "dXdt_identical",
                                               "t_equals_source_retained", "species_identical"))
                        and x_fd2 and check["dXdt_nonfinite_entries"] == 0
                        and check["shape"] == [pc.N, M - 1, len(b["species"])]
                        and check["rows_per_equation"] == pc.ROWS_PER_EQ):
                    raise SystemExit(f"{ps.rel(out)}/{mid}: write check failed {check}")
                r = copy.deepcopy(meta["models"][mid])
                r["check"] = check
                r["derivation"] = (f"integrated on numpy.linspace(0, stop, {pc.M_FULL}); times at "
                                   "full-grid indices 0, 16, ..., 1600 (101 times); order-"
                                   f"{p} finite difference (srcontrol.perturb_e_pilot.fd_target) "
                                   "on that 101-point grid; retained rows 1, ..., 100")
                models[mid] = r
            new = copy.deepcopy(meta)
            new.update({
                "command": command, **ps.provenance_record(vm, mm), "config_id": name,
                "estimator": {**est, "call": "srcontrol.perturb_e_pilot.fd_target("
                                             f"fd_operator_u({p}), t_101, X_101)"},
                "numpy_version": np.__version__, "sha256": hashes, "level_name": name,
                "value": {**meta["value"], "p": p}, "models": models})
            new["protocol"] = {**meta["protocol"],
                               "targets": f"fd{p} (order-{p} Fornberg finite difference) estimate "
                                          "from the sample's own 101 times only; roadrunner rates "
                                          "not computed; the 1601-time source states are not used"}
            if list(new) != list(meta):
                raise SystemExit("meta.json key set differs from fd2's")
            ps.write_json(out / "meta.json", new)
            s_old = (fd2_level["samples"] if grp == "data" else fd2_level["samples_bm"])[f"s{seed}"]
            s_new = copy.deepcopy(s_old)
            s_new["path"] = ps.rel(out)
            for mid, pm in s_new["per_model"].items():
                if pm["kept_draw_indices"] != models[mid]["kept_draw_indices"]:
                    raise SystemExit(f"{mid}: kept_draw_indices differ between level and meta")
            samples[grp][f"s{seed}"] = s_new
    sel = pc.selection_check(cdir, fd2_level["equation_list"])
    if not sel["ok"]:
        raise SystemExit(f"{name}: selection check failed")
    level = copy.deepcopy(fd2_level)
    level.update({
        "level_name": name, "config_id": name,
        "value": {**fd2_level["value"], "p": p},
        "control_note": ("perturb-e has no adopted control yet; this is candidate control "
                         f"{name}, carried by the stage (a) rule recorded in "
                         f"{ps.rel(PILOT_JSON)}"),
        "estimator": est, "samples": samples["data"], "samples_bm": samples["data-bm"],
        "selection_check": sel,
        "source": {f"s{seed}": {"path": ps.rel(pc.source_dir(seed)),
                                "meta_sha256": ps.sha256_file(pc.source_dir(seed) / "meta.json"),
                                "sha256_check": pc.check_recorded_hashes(
                                    json.loads((pc.source_dir(seed) / "meta.json").read_text()
                                               )["sha256"],
                                    f"{ps.rel(pc.source_dir(seed))}/meta.json")}
                   for seed in ROOT_SEEDS},
        **ps.provenance_record(vm, mm), "sha256": hashes,
        "command": command, "wall_s": round(time.time() - t_start, 2)})
    if list(level) != list(fd2_level):
        raise SystemExit("level.json key set differs from fd2's")
    ps.write_json(cdir / "level.json", level)
    return {"dir": ps.rel(cdir), "level_json_written_at_utc": now_utc(),
            "selection_check_ok": sel["ok"], "wall_s": level["wall_s"]}


# ---------------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------------


def fmt(x, spec=".3e") -> str:
    return "n/a" if x is None else format(x, spec)


def markdown(doc: dict) -> str:
    L = ["# Stage (a) pilot: finite-difference orders 2, 4, 6, 8", "",
         f"Command: `{doc['command']}`. Written {doc['written_at_utc']} (first write); wall time "
         f"{doc['wall_s']} s. Data provenance: manifest_hash {doc['manifest_hash']}, models "
         f"manifest {doc['models_manifest_hash']}.", "",
         "Grid: 101 times t_k = k stop/100 (source indices 0, 16, ..., 1600), N = 40 replicates "
         "per model, rows t_1..t_100 (4000 per equation), 111 (sample, equation) pairs: 69 "
         "mass_action, 42 saturating. ref1601 is the second-order central difference on all 1601 "
         "source times, rows at indices 16, ..., 1600 (reported only, never a target).", "",
         f"Target error method: {doc['target_error_method']}.", "",
         "## Target error and structure", "",
         "| variant | median e all | median e mass_action | median e saturating | q25 / q75 e all "
         "| e <= 0.05 (all / ma / sat) | lag-1 < 0 (all / ma / sat) | median first-time share "
         "| median last-time share | even 1/100 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        s = doc["variants"][v]["stats"]
        o, ma, sa = s["overall"], s["mass_action"], s["saturating"]
        L.append(f"| {v} | {fmt(o['median_e'])} | {fmt(ma['median_e'])} | {fmt(sa['median_e'])} "
                 f"| {fmt(o['q25_e'])} / {fmt(o['q75_e'])} "
                 f"| {o['count_e_le_0.05']} / {ma['count_e_le_0.05']} / {sa['count_e_le_0.05']} "
                 f"| {o['count_lag1_neg']} / {ma['count_lag1_neg']} / {sa['count_lag1_neg']} "
                 f"| {fmt(o['median_share_first'])} | {fmt(o['median_share_last'])} | 1.000e-02 |")
    L += ["", "Per class quartiles of e (q25 / median / q75):", "",
          "| variant | mass_action | saturating |", "|---|---|---|"]
    for v in VARIANTS:
        s = doc["variants"][v]["stats"]
        L.append("| " + v + " | " + " | ".join(
            f"{fmt(s[c]['q25_e'])} / {fmt(s[c]['median_e'])} / {fmt(s[c]['q75_e'])}"
            for c in ("mass_action", "saturating")) + " |")
    L += ["", "Median first- and last-retained-time share by class (first / last):", "",
          "| variant | mass_action | saturating |", "|---|---|---|"]
    for v in VARIANTS:
        s = doc["variants"][v]["stats"]
        L.append("| " + v + " | " + " | ".join(
            f"{fmt(s[c]['median_share_first'])} / {fmt(s[c]['median_share_last'])}"
            for c in ("mass_action", "saturating")) + " |")
    w = doc["operator_check"]
    L += ["", f"## Operator check (failed = {str(w['failed']).lower()})", "",
          "| p | (i) max deviation / bound scale over 10 models, k = 0..p | (i) pass | (ii) stencil "
          "indices in 0..100 | (iii) D_2 vs central_operator(101) |", "|---|---|---|---|---|"]
    for p in ORDERS:
        r = w["per_p"][f"p{p}"]
        iii = r.get("check_iii_d2_vs_central_operator")
        iii_s = (f"pass {str(iii['pass']).lower()}, max row rel diff {fmt(iii['max_row_rel_diff'])}, "
                 f"array_equal {str(iii['array_equal_u_units']).lower()}" if iii else "n/a")
        L.append(f"| {p} | {fmt(r['check_i_polynomial_exactness']['max_dev_over_scale'])} | "
                 f"{str(r['check_i_polynomial_exactness']['pass']).lower()} | "
                 f"{str(r['check_ii_stencil_indices']['pass']).lower()} (indices "
                 f"{r['check_ii_stencil_indices']['min_index']}..."
                 f"{r['check_ii_stencil_indices']['max_index']}) | {iii_s} |")
    t = doc["targets"]["p2_vs_fd2"]
    f2 = doc["fd2_target_error_files"]["e_vs_pilot_p2"]
    L += ["", f"y_2 against fd2's stored dXdt: {t['result']} (max relative series deviation "
              f"{fmt(t['max_rel_diff_series'])}). fd2 target-error files: per-pair e equal to the "
              f"pilot's p = 2 at {f2['e_equal']} of {f2['pairs']} pairs.", "",
          "## Carry rule", "", doc["carry_rule"]["rule"], "",
          "| p | median e saturating | minus p = 2 | median e all | eligible |",
          "|---|---|---|---|---|"]
    c = doc["carry_rule"]
    for p in ORDERS:
        v = c["values"][f"p{p}"]
        L.append(f"| {p} | {fmt(v['median_e_saturating'])} | "
                 f"{fmt(v['median_e_saturating_minus_p2'], '+.3e')} | {fmt(v['median_e_all'])} | "
                 f"{'reference' if p == 2 else str(p in c['eligible']).lower()} |")
    L += ["", f"Eligible: {c['eligible']}; ranked: {c['ranked']}; carried: {c['carried']}."]
    if "rank_cut" in c["margins"]:
        rc = c["margins"]["rank_cut"]
        L.append(f"Rank cut: p = {rc['first_not_carried']} median saturating e exceeds p = "
                 f"{rc['last_carried']} by {fmt(rc['median_e_saturating_difference'])}.")
    cd = doc.get("carried_directories")
    if cd:
        L += ["", "## Carried candidate directories", ""]
        for name, r in cd["directories"].items():
            L.append(f"- `{r['dir']}`: level.json written {r['level_json_written_at_utc']}, "
                     f"selection check ok {str(r['selection_check_ok']).lower()}; per-pair e equal "
                     f"to the pilot's at {r['e_vs_pilot']['e_equal']} of {r['e_vs_pilot']['pairs']}; "
                     f"{r['bytes']} bytes.")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------


def bytes_of(paths: list[Path]) -> int:
    return sum(p.stat().st_size if p.is_file() else ps.dir_bytes(p) for p in paths)


def run(command: str) -> int:
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    t_start = time.time()
    te_files = [FD2 / "target_error.json", FD2 / "data-bm" / "target_error.json",
                FD2 / "target_error_structure.json"]
    for f in [PILOT_JSON] + te_files + [CONTROL / f"fd{p}" for p in CARRY_FROM]:
        if f.exists():
            raise SystemExit(f"{ps.rel(f)} exists; not overwritten")
    vm, mm = ps.manifests()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}", flush=True)
    hashes = loaded_module_hashes()
    specs = li.model_specs()
    if [s["model_id"] for s in specs] != pc.DATA_MODELS + pc.BM_MODELS:
        raise SystemExit("model order differs from perturb_c_level MODELS_DATA + MODELS_BM")
    classes = kinetic_classes(specs)
    fd2_level = json.loads((FD2 / "level.json").read_text())
    fd2_level_sha = ps.sha256_file(FD2 / "level.json")

    # Step 1: operators and operator check (grids from the source t of s80007, checked equal
    # across seeds)
    ops = {p: fd_operator_u(p) for p in ORDERS}
    grids = {}
    for spec in specs:
        mid = spec["model_id"]
        ts = []
        for seed in ROOT_SEEDS:
            with np.load(pc.source_dir(seed) / f"{mid}.npz") as z:
                ts.append(np.asarray(z["t"]))
        stop = float(spec["record"]["stop"])
        if not all(np.array_equal(t, ts[0]) for t in ts) or ts[0][-1] != stop \
                or not np.array_equal(ts[0], np.linspace(0.0, stop, pc.M_FULL)):
            raise SystemExit(f"{mid}: source t differs across seeds or from linspace(0, stop, 1601)")
        grids[mid] = (ts[0][IDX], stop)
    opdoc = operator_check(ops, grids)
    print(f"operator check failed {opdoc['failed']}; max (i) ratio per p: "
          + ", ".join(f"p{p} {opdoc['per_p'][f'p{p}']['check_i_polynomial_exactness']['max_dev_over_scale']:.2e}"
                      for p in ORDERS), flush=True)
    base_doc = {"command": command, "module": MODULE,
                **ps.provenance_record(vm, mm),
                "script_sha256": hashes, "operator_code_sha256": operator_code_hashes(),
                "inputs": {"source": {f"s{s}": ps.rel(pc.source_dir(s)) for s in ROOT_SEEDS},
                           "fd2": ps.rel(FD2), "fd2_level_sha256": fd2_level_sha},
                "operator_check": opdoc}
    iii = opdoc["per_p"]["p2"]["check_iii_d2_vs_central_operator"]
    if opdoc["failed"] or not iii["pass"]:
        base_doc.update({"written_at_utc": now_utc(), "wall_s": round(time.time() - t_start, 2),
                         "stopped": ("operator check failed" if opdoc["failed"] else
                                     "D_2 differs from central_operator(101)")
                                    + "; no target error computed"})
        ps.write_json(PILOT_JSON, base_doc)
        print(f"stopped: {base_doc['stopped']}; wrote {ps.rel(PILOT_JSON)}", flush=True)
        return 1

    # Step 2: targets
    tg = build_targets(specs, ops)
    print(f"targets built; y_2 vs fd2: {tg['p2_vs_fd2']['result']}", flush=True)

    # Step 3: target error and structure per variant (temporary sample directories)
    tmp_root = Path(tempfile.mkdtemp(prefix="perturb_e_pilot_", dir=os.environ.get("TMPDIR")))
    variants = {}
    try:
        for v in VARIANTS:
            res = run_temp_variant(tmp_root, v, fd2_level, tg["base"], tg["targets"][v], classes,
                                   vm, mm, hashes, command)
            stats = variant_stats(list(res["rows"].values()))
            if stats["overall"]["median_e"] != res["te_pooled"]["median_e"]:
                raise SystemExit(f"{v}: median e differs from process_new_config's pooled value")
            variants[v] = {"stats": stats, "te_pooled": res["te_pooled"], "rows": res["rows"],
                           "wall_s": res["wall_s"]}
            print(f"{v}: median e {stats['overall']['median_e']:.3e} (ma "
                  f"{stats['mass_action']['median_e']:.3e}, sat "
                  f"{stats['saturating']['median_e']:.3e}); e<=0.05 "
                  f"{stats['overall']['count_e_le_0.05']}; lag1<0 "
                  f"{stats['overall']['count_lag1_neg']}; share first "
                  f"{stats['overall']['median_share_first']:.3e} last "
                  f"{stats['overall']['median_share_last']:.3e}", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_removed = not tmp_root.exists()

    # Step 4: fd2 target-error files
    te.SCREEN_ROOT = CONTROL
    te.process_new_config("fd2", vm, mm, hashes, f"{command} (fd2 target-error files)")
    postprocess_te(FD2, mm)
    fd2_rows, _ = read_pairs(FD2, classes)
    e_cmp = compare_e(fd2_rows, variants["fd2"]["rows"])
    if e_cmp["e_equal"] != N_PAIRS:
        raise SystemExit(f"fd2 target_error per-pair e equals the pilot's p = 2 at "
                         f"{e_cmp['e_equal']} of {N_PAIRS}")
    print(f"fd2 target-error files written; e equal to pilot p = 2 at {e_cmp['e_equal']} of "
          f"{N_PAIRS}", flush=True)

    # Step 5: carry rule
    car = carry({v: variants[v]["stats"] for v in VARIANTS})
    print(f"carry: eligible {car['eligible']} ranked {car['ranked']} carried {car['carried']}",
          flush=True)

    def pair_list(rows: dict) -> list:
        return [rows[k] for k in sorted(rows)]

    doc = dict(base_doc)
    doc.update({
        "design": {"grid": "101 times t_k = k stop/100 at source full-grid indices 0, 16, ..., 1600",
                   "orders": list(ORDERS),
                   "stencil_rules": {f"p{p}": stencil_rule(p) for p in ORDERS},
                   "operator": ("D_p = fd_operator_u(p) / stop: Fornberg weights at k - a on the "
                                "nodes 0..p (units of h), divided by du = 1/100"),
                   "target": ("y_p = (fd_operator_u(p) @ block(X_101)) / stop, rows t_1..t_100; "
                              "X_101 = source X[:, 0::16, :] of the 40 kept replicates"),
                   "reference": ("ref1601: srcontrol.perturb_c_level.central_h1(t_1601, X_1601) "
                                 "(srcontrol.estimate.central_operator(1601), h = stop/1600) at "
                                 "full-grid indices 16, 32, ..., 1600; reported only, never a "
                                 "target"),
                   "rows_per_equation": pc.ROWS_PER_EQ, "N": pc.N,
                   "root_seeds": list(ROOT_SEEDS)},
        "targets": {"p2_vs_fd2": tg["p2_vs_fd2"], "fd2_input_check": tg["fd2_input_check"],
                    "source_sha256_check": tg["source_sha256_check"]},
        "target_error_method": TE_METHOD,
        "target_error_method_temp_removed": tmp_removed,
        "target_error_functions": ("srcontrol.perturb_d_target_error.process_new_config -> "
                                   "srcontrol.perturb_c_target_error.compute_level "
                                   "(srcontrol.perturb_target_error.sample_errors / "
                                   "equation_error), add_data_structure "
                                   "(srcontrol.estimate.residual_statistics / deposited_column), "
                                   "srcontrol.perturb_c_bm_control.target_error (level_dir and "
                                   "axis overridden by process_new_config); all imported "
                                   "unchanged"),
        "kinetic_class": {"rule": CLASS_RULE, "counts": N_CLASS, "all_rows_match_rule": True},
        "per_pair_fields": {"e": "||y - f_dep(X)|| / ||y|| over the pair's 4000 rows",
                            "share_first": "share of squared residual at the first retained "
                                           "time (t_1; ref1601: full-grid index 16)",
                            "share_last": "share at the last retained time (t_100)",
                            "lag1": "lag-1 autocorrelation of the residual within a replicate "
                                    "(srcontrol.estimate.residual_statistics)"},
        "variants": {v: {"stats": variants[v]["stats"], "te_pooled": variants[v]["te_pooled"],
                         "wall_s": variants[v]["wall_s"],
                         "per_pair": pair_list(variants[v]["rows"])} for v in VARIANTS},
        "fd2_target_error_files": {
            "files": [ps.rel(f) for f in te_files],
            "sha256": {ps.rel(f): ps.sha256_file(f) for f in te_files},
            "bytes": {ps.rel(f): f.stat().st_size for f in te_files},
            "format": "runs/perturb-d/early/m101-n40/ (process_new_config output with "
                      "models_manifest_hash added)",
            "e_vs_pilot_p2": e_cmp},
        "carry_rule": car, "carried": car["carried"],
        "carried_directories_status": ("written after this file's first write"
                                       if car["carried"] else "none carried"),
    })
    vm2, mm2 = ps.manifests()
    if vm2["manifest_hash"] != vm["manifest_hash"] or mm2["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")
    doc["data_provenance_after"] = ps.provenance_record(vm2, mm2)
    doc["written_at_utc"] = now_utc()
    doc["wall_s"] = round(time.time() - t_start, 2)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    ps.write_json(PILOT_JSON, doc)
    first_sha = ps.sha256_file(PILOT_JSON)
    first_bytes = PILOT_JSON.stat().st_size
    first_time = time.time()
    print(f"wrote {ps.rel(PILOT_JSON)} ({first_bytes} bytes) at {doc['written_at_utc']}",
          flush=True)

    # Step 6: carried candidate directories
    dirs = {}
    for p in car["carried"]:
        name = f"fd{p}"
        rec = write_candidate(p, tg["base"], tg["targets"][name], vm, mm, hashes, command)
        te.SCREEN_ROOT = CONTROL
        te.process_new_config(name, vm, mm, hashes, f"{command} ({name} target-error files)")
        postprocess_te(CONTROL / name, mm)
        rows, _ = read_pairs(CONTROL / name, classes)
        rec["e_vs_pilot"] = compare_e(rows, variants[name]["rows"])
        if rec["e_vs_pilot"]["e_equal"] != N_PAIRS:
            raise SystemExit(f"{name}: per-pair e equals the pilot's at "
                             f"{rec['e_vs_pilot']['e_equal']} of {N_PAIRS}")
        rec["created_after_pilot_json_first_write"] = (CONTROL / name).stat().st_birthtime \
            > first_time if hasattr((CONTROL / name).stat(), "st_birthtime") else None
        rec["target_error_files_sha256"] = {
            ps.rel(f): ps.sha256_file(f) for f in (CONTROL / name / "target_error.json",
                                                   CONTROL / name / "data-bm" / "target_error.json",
                                                   CONTROL / name / "target_error_structure.json")}
        rec["bytes"] = ps.dir_bytes(CONTROL / name)
        dirs[name] = rec
        print(f"wrote {rec['dir']} ({rec['bytes']} bytes); e equal to pilot at "
              f"{rec['e_vs_pilot']['e_equal']} of {N_PAIRS}", flush=True)
    vm3, mm3 = ps.manifests()
    if vm3["manifest_hash"] != vm["manifest_hash"] or mm3["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")
    doc["carried_directories"] = {
        "pilot_json_first_write": {"written_at_utc": doc["written_at_utc"], "sha256": first_sha,
                                   "bytes": first_bytes},
        "directories": dirs, "data_provenance_end": ps.provenance_record(vm3, mm3),
        "updated_at_utc": now_utc(),
        "note": ("this block was appended after the carried directories were written; every other "
                 "field is as first written (sha256 above is of the first-written file)")}
    doc["carried_directories"]["bytes_fd2_target_error_files_and_carried_directories"] = {
        ps.rel(p): (p.stat().st_size if p.is_file() else ps.dir_bytes(p))
        for p in te_files + [CONTROL / n for n in dirs]}
    total_wall = round(time.time() - t_start, 2)
    doc["carried_directories"]["wall_s_total"] = total_wall
    ps.write_json(PILOT_JSON, doc)
    PILOT_MD.write_text(markdown(doc))
    written = {ps.rel(p): (p.stat().st_size if p.is_file() else ps.dir_bytes(p))
               for p in [PILOT_JSON, PILOT_MD] + te_files + [CONTROL / n for n in dirs]}
    print(f"bytes written: {sum(written.values())} {written}", flush=True)
    print(f"wall {total_wall} s", flush=True)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_e_pilot", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_e_pilot"]
                       + list(sys.argv[1:] if argv is None else argv))
    return run(command)


if __name__ == "__main__":
    raise SystemExit(main())
