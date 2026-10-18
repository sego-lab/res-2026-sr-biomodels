"""perturb-e control candidates, round 2: M = 201, N = 20.

    .venv/bin/python -m srcontrol.perturb_e_m201 source
        # roadrunner process: N = 20 per root seed and model; prefix check against round 1's
        # N = 40 source in memory; runs/perturb-e/control/m201/source/s<seed>/<model_id>.npz
        # (savez_compressed; t (201,), X (20, 201, S) at full-grid indices 0, 8, ..., 1600,
        # species, kept_draw_indices) + meta.json; refuses if a meta.json exists
    .venv/bin/python -m srcontrol.perturb_e_m201 pilot
        # no roadrunner, no pysr: operators p in {2, 4, 6, 8} on the 201 times, operator check,
        # targets on rows t_2..t_200, e and target-error structure (111 pairs) for each p and the
        # 1601-time reference, carry rule; runs/perturb-e/control/m201/pilot.json and pilot.md
        # (first write); refuses unless every prefix check passed, and if pilot.json, pilot.md or
        # any fd<p>-m201 directory exists
    .venv/bin/python -m srcontrol.perturb_e_m201 candidates
        # no roadrunner, no pysr: per carried p, runs/perturb-e/control/fd<p>-m201/ in the format
        # of runs/perturb-e/control/fd8-t2/ with its three target-error files; equation selection
        # check; candidate_directories block added to pilot.json and pilot.md

Round-2 design.

Source. srcontrol.perturb_c_level_int.integrate(spec, "p", 1.0, seed), imported unchanged, with
that module's N_C rebound to 20 in the `source` process only (the file is not modified; draw cap
DRAW_CAP_FACTOR x 20 = 200), exactly as srcontrol.perturb_e_control.source does with N_C = 40:
u = rng.uniform(-0.25, 0.25, size=S) from default_rng(child), child = SeedSequence(seed).spawn(20)[i]
for the i-th data/models.json model or SeedSequence(seed).spawn(27)[20 + i] for the i-th model in
candidates_gate.json order; x0 = base * (1 + u); integrated on numpy.linspace(0, stop, 1601); a draw
whose simulate raises RuntimeError is replaced by the next draw of the same stream. Root seeds
80007, 80008, 80009; P = 25. Prefix check, in memory, before storing: numpy.array_equal of
kept_draw_indices, X (20, 1601, S) and t against runs/perturb-e/control/source/s<seed>/<model>.npz
kept_draw_indices[:20], X[:20], t (round 1's N = 40 source). Stored: the 201 times at full-grid
indices 0, 8, ..., 1600 only (round 1's source holds the 1601-time states).

Pilot (stage (a), no fits). D_p = srcontrol.perturb_e_pilot.fd_operator_u(p, 201) / stop (Fornberg
weights, stencils of consecutive sample times shifted inside t_0..t_200 at the ends);
y_p = fd_target_m(D_u, t_201, X_201) = (D_u @ block(X_201)) / span on all 201 times, rows t_2..t_200
kept (199 per replicate, 3980 per equation). Operator check (operator_check_m) on every model's
201 sample times. Reference ref1601 (reported only, never a target):
srcontrol.perturb_c_level.central_h1 on round 1's stored 1601-time states of the same 20
replicates, rows at full-grid indices 16, 24, ..., 1600. e and structure through
srcontrol.perturb_d_target_error.process_new_config (imported unchanged; its SCREEN_ROOT rebound
in this process only) on temporary sample directories under $TMPDIR, as
srcontrol.perturb_e_pilot_r1 does; statistics srcontrol.perturb_e_pilot.block_stats with the two
even-spread counts read against 1/199. Carry rule: srcontrol.perturb_e_pilot.carry, unchanged; p = 2
is not carried for fitting at round 2.

Data provenance: data/verify_manifest.py exit 0 and manifest_hash, and the runs/perturb-c/models/
manifest hash, in every output. Random seeds: root seeds, draw-stream child per model and kept draw
indices with every sample and candidate directory. Script sha256: this module and every srcontrol
module loaded by the command, in every meta.json, level.json and pilot.json; pilot.json also
records the sha256 of the finite-difference operator code (function source text). Only the
reported e, its structure and the carry rule read deposited_rhs. pysr is never imported;
roadrunner is imported only by integrate in the `source` command (asserted).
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

import srcontrol.perturb_e_control as pc            # imported unchanged
import srcontrol.perturb_e_pilot as pp              # imported unchanged
from srcontrol.estimate import _block, _unblock, central_operator, unit_times
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

te = pp.te                                           # srcontrol.perturb_d_target_error, unchanged
ps, lv, li = pc.ps, pc.lv, pc.li

MODULE = "srcontrol/perturb_e_m201.py"
REPO_ROOT = pc.REPO_ROOT
CONTROL = pc.CONTROL
M201_DIR = CONTROL / "m201"
SOURCE = M201_DIR / "source"
PILOT_JSON = M201_DIR / "pilot.json"
PILOT_MD = M201_DIR / "pilot.md"
R1_SOURCE = pc.SOURCE                                # runs/perturb-e/control/source (N = 40)
FORMAT_REF = CONTROL / "fd8-t2"                      # format reference (read only)
ROOT_SEEDS = tuple(pc.ROOT_SEEDS)
N = 20
M = 201
M_FULL = pc.M_FULL                                   # 1601
STRIDE = 8
IDX = np.arange(0, M_FULL, STRIDE)                   # 0, 8, ..., 1600 (201 times)
FIRST = 2                                            # first retained grid index (t_2)
RETAINED = IDX[FIRST:]                               # 16, 24, ..., 1600 (199 times)
T_PER = M - FIRST                                    # 199
ROWS_PER_EQ = N * T_PER                              # 3980
P = 25.0
D = 1
DRAW_CAP = li.DRAW_CAP_FACTOR * N                    # 200
ORDERS = pp.ORDERS                                   # 2, 4, 6, 8
OPERATOR_TOL = pp.OPERATOR_TOL                       # 1e-9
D2_TOL = pp.D2_TOL                                   # 1e-12
EVEN = 1.0 / T_PER                                   # 1/199
N_PAIRS = pp.N_PAIRS                                 # 111
N_CLASS = pp.N_CLASS
REF = pp.REF                                         # "ref1601"
VARIANTS = pp.VARIANTS                               # fd2, fd4, fd6, fd8, ref1601
DATA_MODELS = pc.DATA_MODELS
BM_MODELS = pc.BM_MODELS
ROW_SET_NAME = "full_no_t0_t1"
ROW_SET_RULE = ("rows 2, ..., 200 of the 201-point full-window grid (t_0 and t_1 dropped); the "
                "stencils use all 201 times t_0, ..., t_200 and only rows t_2, ..., t_200 enter the "
                "regression and the statistics")

if (IDX.size != M or int(IDX[-1]) != M_FULL - 1 or RETAINED.size != 199 or int(RETAINED[0]) != 16
        or int(RETAINED[-1]) != 1600 or ROWS_PER_EQ != 3980 or DRAW_CAP != 200):
    raise SystemExit("round-2 grid constants differ from the round-2 design")

PREFIX_RULE = ("in memory, before storing: numpy.array_equal of the round-2 kept_draw_indices (20), "
               "X (20, 1601, S) and t (1601,) from srcontrol.perturb_c_level_int.integrate with "
               "N_C = 20 against runs/perturb-e/control/source/s<seed>/<model_id>.npz "
               "kept_draw_indices[:20], X[:20] and t (round 1's N = 40 source); species lists equal; "
               "pass = all four equal")
TE_METHOD = ("temporary sample directory per variant under $TMPDIR (the fd<p>-m201 layout: meta.json "
             "per sample as written for the candidate directories, npz with t and X on rows "
             "t_2..t_200 and the variant's dXdt on the same rows, level.json with absolute sample "
             "paths and the t_2..t_200 row set), evaluated by "
             "srcontrol.perturb_d_target_error.process_new_config imported unchanged with its "
             "SCREEN_ROOT rebound to the temporary root in this process only; removed after its "
             "target_error_structure.json is read (the method of srcontrol.perturb_e_pilot and "
             "srcontrol.perturb_e_pilot_r1)")
STATS_METHOD = ("srcontrol.perturb_e_pilot.block_stats (imported unchanged) per class; its "
                "count_share_first_gt_even and count_share_last_gt_even are recomputed against "
                "1/199 (the even spread over the 199 retained times)")
OPERATOR_RULE = ("Operator check: fails if, for some p in {2, 4, 6, 8} and some model's 201-time "
                 "grid, the order-p operator applied to s^k (s = t/stop, k = 0, ..., p) departs "
                 "from k s^(k-1) / stop by more than 1e-9 of its maximum absolute value, or a "
                 "stencil reads a time outside t_0, ..., t_200. Evaluated at each model's own "
                 "sample times t = numpy.linspace(0, stop, 1601)[0::8]; for k >= 1 the bound is "
                 "1e-9 max_t |k s^(k-1) / stop| = 1e-9 k / stop; for k = 0 the exact derivative is "
                 "0 and the bound is 1e-9 / stop (the k = 1 derivative's maximum).")
INTERIOR_WEIGHTS = pp.INTERIOR_WEIGHTS


# ---------------------------------------------------------------------------------------------
# Finite-difference target and operator check on M uniform times (no deposited equation is read
# here)
# ---------------------------------------------------------------------------------------------


def fd_target_m(d_u: np.ndarray, t: np.ndarray, x: np.ndarray, first: int = FIRST) -> np.ndarray:
    """(D_u @ block(X)) / span on the sample's own m uniform times, rows t_first, ..., t_(m-1)
    kept; the operation order of srcontrol.estimate.Estimator.derivative and of
    srcontrol.perturb_e_pilot.fd_target (which is fd_target_m(d_u, t, x, first=1) at m = 101)."""
    _, span = unit_times(t)
    r, m, s = x.shape
    if m != d_u.shape[0] or d_u.shape != (m, m) or t.shape != (m,):
        raise ValueError("grid size differs from the operator")
    return _unblock((d_u @ _block(x)) / span, r, s)[:, first:, :]


def operator_check_m(ops: dict, grids: dict, m: int = M) -> dict:
    """srcontrol.perturb_e_pilot.operator_check with the grid size m as a parameter (checks (i),
    (ii), (iii))."""
    per_p = {}
    failed = False
    c_m = central_operator(m)
    mid_row = (m - 1) // 2
    for p in ORDERS:
        d_u, starts = ops[p]
        if d_u.shape != (m, m) or len(starts) != m:
            raise SystemExit(f"p = {p}: operator shape {d_u.shape} differs from ({m}, {m})")
        idx_ok = all(0 <= a and a + p <= m - 1 for a in starts)
        nz_ok = True
        for k in range(m):
            cols = np.nonzero(d_u[k])[0]
            if cols.size and (cols.min() < starts[k] or cols.max() > starts[k] + p):
                nz_ok = False
        models, worst = {}, 0.0
        poly_ok = True
        for mid, (tm, stop) in grids.items():
            if tm.shape != (m,):
                raise SystemExit(f"{mid}: grid has {tm.size} times, expected {m}")
            d_t = d_u / stop
            s = tm / stop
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
                                            "grid_last_index": m - 1,
                                            "starts_first_rows": starts[:p // 2 + 1],
                                            "starts_last_rows": starts[-(p // 2 + 1):]},
               "weights_row_interior_u_units_times_du": [
                   float(v) for v in d_u[mid_row, mid_row - p // 2:mid_row + p // 2 + 1] / (m - 1)],
               "interior_row": mid_row,
               "weights_row_0_u_units_times_du": [float(v) for v in d_u[0, :p + 1] / (m - 1)],
               "row_sum_max_abs_u_units": float(np.max(np.abs(d_u.sum(axis=1))))}
        if p == 2:
            row_ok, row_worst = True, 0.0
            for mid, (tm, stop) in grids.items():
                a, b = d_u / stop, c_m / stop
                diff = np.abs(a - b).max(axis=1)
                scale = np.abs(b).max(axis=1)
                row_ok = row_ok and bool(np.all(diff <= D2_TOL * scale))
                row_worst = max(row_worst, float(np.max(diff / scale)))
            rec["check_iii_d2_vs_central_operator"] = {
                "pass": row_ok, "max_row_rel_diff": row_worst, "tolerance": D2_TOL,
                "array_equal_u_units": bool(np.array_equal(d_u, c_m)),
                "rule": f"per row max|D_2 - central_operator({m})/stop| <= 1e-12 max|row| for every "
                        f"model stop; array_equal_u_units compares fd_operator_u(2, {m}) with "
                        f"central_operator({m}) bitwise"}
        failed = failed or not (poly_ok and idx_ok and nz_ok)
        per_p[f"p{p}"] = rec
    return {"rule": OPERATOR_RULE, "failed": bool(failed), "per_p": per_p,
            "grid_size": m,
            "grid_rule": ("each model's own 201 sample times t = m201 source t "
                          "(numpy.linspace(0, stop, 1601)[0::8]), s = t / stop"),
            "failed_rule": "failed if check (i) or (ii) fails for any p and model"}


def stencil_rule(p: int, m: int = M) -> str:
    last = m - 1
    hstr = f"h = stop/{last}"
    if p == 2:
        return (f"at each t_k the 3-point stencil of consecutive sample times, centered on t_k for "
                f"k = 1, ..., {last - 1} (weights (-1, 0, 1) / (2h)) and shifted to the nearest "
                f"position inside t_0, ..., t_{last} at the ends (t_0: (-3, 4, -1) / (2h) on t_0, "
                f"t_1, t_2; t_{last}: (1, -4, 3) / (2h) on t_{last - 2}, t_{last - 1}, t_{last}); "
                f"Fornberg weights exact for polynomials of degree <= 2 (equal to "
                f"srcontrol.estimate.central_operator({m})); {hstr}")
    h = p // 2
    return (f"at each t_k the {p + 1}-point stencil of consecutive sample times t_a, ..., t_(a+{p}), "
            f"a = min(max(k - {h}, 0), {last - p}): centered on t_k for k = {h}, ..., {last - h} "
            f"(weights {INTERIOR_WEIGHTS[p]}) and shifted to the nearest position inside t_0, ..., "
            f"t_{last} at the ends (k = 0, ..., {h - 1}: a = 0; k = {last - h + 1}, ..., {last}: "
            f"a = {last - p}); Fornberg weights exact for polynomials of degree <= {p}; {hstr}")


def estimator_record(p: int) -> dict:
    return {"id": f"fd{p}", "family": "finite_difference", "order": p,
            "stencil_rule": stencil_rule(p),
            "implementation": ("srcontrol.perturb_e_m201.fd_target_m("
                               f"srcontrol.perturb_e_pilot.fd_operator_u({p}, 201), t_201, X_201): "
                               "Fornberg weights (srcontrol.perturb_e_pilot.fornberg_weights, numpy "
                               "float64) on the node offsets 0..p in units of h, divided by "
                               "du = 1/200; (D_u @ block(X_201)) / stop, the operation order of "
                               "srcontrol.estimate.Estimator.derivative; rows t_2..t_200 kept"),
            "module": MODULE,
            "grid": ("the 201-point full-window grid of the sample's own times (full-grid "
                     "indices 0, 8, ..., 1600); the row-set slice t_2..t_200 is applied to its "
                     "output"),
            "random_component": "none: fixed finite-difference weights; deterministic"}


def ref_estimator() -> dict:
    return {"id": REF, "family": "finite_difference", "order": 2,
            "rule": "srcontrol.perturb_c_level.central_h1 on all 1601 stored states of round 1's "
                    "source (runs/perturb-e/control/source), first 20 replicates "
                    "(central_operator(1601), h = stop/1600), rows at full-grid indices 16, 24, "
                    "..., 1600; reported only, never a target"}


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_epoch(x: float) -> str:
    return datetime.fromtimestamp(x, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a, dtype=np.float64)
    return hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()


def name_of(p: int) -> str:
    return f"fd{p}-m201"


def source_dir(seed: int) -> Path:
    return SOURCE / f"s{seed}"


def loaded_module_hashes() -> dict:
    """sha256 of this module (runs as __main__ under python -m) and of every srcontrol module
    loaded in this process."""
    out = {MODULE: ps.sha256_file(REPO_ROOT / MODULE)}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.startswith("srcontrol") and f:
            out[ps.rel(Path(f))] = ps.sha256_file(Path(f))
    return out


def operator_code_hashes() -> dict:
    fns = {"srcontrol.perturb_e_pilot.fornberg_weights": pp.fornberg_weights,
           "srcontrol.perturb_e_pilot.stencil_start": pp.stencil_start,
           "srcontrol.perturb_e_pilot.fd_operator_u": pp.fd_operator_u,
           "srcontrol.perturb_e_m201.fd_target_m": fd_target_m,
           "srcontrol.perturb_e_m201.operator_check_m": operator_check_m,
           "srcontrol.estimate.central_operator": central_operator,
           "srcontrol.estimate.unit_times": unit_times,
           "srcontrol.estimate._block": _block, "srcontrol.estimate._unblock": _unblock,
           "srcontrol.perturb_c_level.central_h1": lv.central_h1}
    return {k: sha256_text(inspect.getsource(f)) for k, f in fns.items()}


def tree_sha256(paths: Sequence[Path]) -> dict:
    out = {}
    for p in paths:
        if p.is_file():
            out[ps.rel(p)] = ps.sha256_file(p)
            continue
        for root, _, files in os.walk(p):
            for f in sorted(files):
                q = Path(root) / f
                out[ps.rel(q)] = ps.sha256_file(q)
    return out


# ---------------------------------------------------------------------------------------------
# Command 1: source (roadrunner process)
# ---------------------------------------------------------------------------------------------


def prefix_check(kept: np.ndarray, t: np.ndarray, X: np.ndarray, species: list[str], r1: dict,
                 rec: dict, r1_rec: dict, ref_path: Path) -> dict:
    r1_kept = np.asarray(r1["kept"], dtype=np.int64)
    out = {"reference": ps.rel(ref_path),
           "kept_draw_indices_equal": bool(np.array_equal(kept, r1_kept[:N])),
           "X_equal": bool(np.array_equal(X, r1["X"][:N])),
           "t_equal": bool(np.array_equal(t, r1["t"])),
           "species_equal": list(species) == list(r1["species"]),
           "shapes": {"X": list(X.shape), "reference_X_prefix": list(r1["X"][:N].shape)}}
    out["pass"] = bool(out["kept_draw_indices_equal"] and out["X_equal"] and out["t_equal"]
                       and out["species_equal"])
    exp_draws = int(r1_kept[N - 1]) + 1
    exp_failed = sorted(int(f) for f in r1_rec["failed_draw_indices"] if f < exp_draws)
    out["draw_record_consistency"] = {
        "draws": int(rec["draws"]), "expected_draws": exp_draws,
        "failed_draw_indices": list(rec["failed_draw_indices"]),
        "expected_failed_draw_indices": exp_failed,
        "consistent": bool(int(rec["draws"]) == exp_draws
                           and list(rec["failed_draw_indices"]) == exp_failed),
        "rule": ("draws = round-1 kept_draw_indices[19] + 1; failed draw indices = round 1's failed "
                 "draw indices below that count (recorded beside the check, not part of pass)")}
    return out


def source(command: str) -> None:
    for seed in ROOT_SEEDS:
        if (source_dir(seed) / "meta.json").exists():
            raise SystemExit(f"{ps.rel(source_dir(seed))}/meta.json exists; not overwritten")
    assert "pysr" not in sys.modules
    t_cmd = time.time()
    vm, mm = ps.manifests()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}", flush=True)
    hashes_start = loaded_module_hashes()
    specs = li.model_specs()
    if [s["model_id"] for s in specs] != DATA_MODELS + BM_MODELS:
        raise SystemExit("model order differs from perturb_c_level MODELS_DATA + MODELS_BM")
    n_orig = li.N_C
    li.N_C = N                         # this process only; srcontrol/perturb_c_level_int.py unchanged
    if li.DRAW_CAP_FACTOR * li.N_C != DRAW_CAP:
        raise SystemExit("draw cap differs from 200")
    for seed in ROOT_SEEDS:
        out = source_dir(seed)
        r1 = pc.load_source(seed)
        r1_check = pc.check_recorded_hashes(r1["meta"]["sha256"], f"{r1['path']}/meta.json")
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        recs, n_pass = {}, 0
        for spec in specs:
            mid = spec["model_id"]
            ts = time.time()
            rec, t, X, species = li.integrate(spec, "p", float(D), seed)
            if t.size != M_FULL or not np.array_equal(
                    t, np.linspace(0.0, float(spec["record"]["stop"]), M_FULL)):
                raise SystemExit(f"{mid}: time grid differs from linspace(0, stop, 1601)")
            if rec["draw_cap"] != DRAW_CAP:
                raise SystemExit(f"{mid}: draw cap {rec['draw_cap']} differs from {DRAW_CAP}")
            if rec["replicates"] != N or rec["shortfall"] != 0 \
                    or X.shape != (N, M_FULL, len(species)) or X.dtype != np.float64:
                raise SystemExit(f"s{seed} {mid} short of N = {N}: draws {rec['draws']} failures "
                                 f"{rec['failures']} replicates {rec['replicates']}")
            kept = np.asarray(rec["kept_draw_indices"], dtype=np.int64)
            pchk = prefix_check(kept, t, X, species, r1["arrays"][mid], rec,
                                r1["meta"]["models"][mid], R1_SOURCE / f"s{seed}" / f"{mid}.npz")
            n_pass += int(pchk["pass"])
            t_s, x_s = t[IDX], np.ascontiguousarray(X[:, IDX, :])
            sp = np.array(species, dtype=np.str_)
            path = out / f"{mid}.npz"
            np.savez_compressed(path, t=t_s, X=x_s, species=sp, kept_draw_indices=kept)
            with np.load(path) as z:
                readback = {"t": bool(np.array_equal(z["t"], t_s)),
                            "X": bool(np.array_equal(z["X"], x_s)),
                            "species": [str(s) for s in z["species"]] == species,
                            "kept_draw_indices": bool(np.array_equal(z["kept_draw_indices"],
                                                                     kept))}
            if not all(readback.values()):
                raise SystemExit(f"{ps.rel(path)}: read-back differs {readback}")
            rec = dict(rec)
            rec.update({"model_id": mid, "subdir": ps.group(spec), "kind": spec["kind"],
                        "draw_stream": ps.seed_record(spec, seed, D),
                        "within_draw_cap": rec["draws"] <= DRAW_CAP,
                        "stored_shape": list(x_s.shape), "npz_bytes": path.stat().st_size,
                        "readback_array_equal": readback, "prefix_check": pchk,
                        "wall_s": round(time.time() - ts, 3)})
            if spec["kind"] == "biomodels":
                rec["candidates_gate_order_index"] = spec["child_index"] - li.BM_BASE
            recs[mid] = rec
            print(f"s{seed} {mid}: draws {rec['draws']} failures {rec['failures']} replicates "
                  f"{rec['replicates']} prefix pass {pchk['pass']} (draw record consistent "
                  f"{pchk['draw_record_consistency']['consistent']}) npz {rec['npz_bytes']} B",
                  flush=True)
            del X
        hashes = loaded_module_hashes()
        pref = {"rule": PREFIX_RULE, "pairs": len(recs), "pass": n_pass,
                "all_pass": n_pass == len(recs),
                "draw_record_consistent": sum(r["prefix_check"]["draw_record_consistency"]
                                              ["consistent"] for r in recs.values()),
                "failed": [mid for mid, r in recs.items() if not r["prefix_check"]["pass"]]}
        meta = {
            "command": command, "seed": seed,
            "P": P, "d": D, "scale": 1.0, "N": N, "M": M, "M_full_grid": M_FULL,
            "integration_grid": "numpy.linspace(0, stop, 1601)",
            "stored_full_grid_indices": "0, 8, ..., 1600 (201 times, t_k = k stop/200)",
            "stored_1601_time_states": ("not stored; round 1's source holds them and the prefix "
                                        "check establishes equality of the 20 replicates"),
            "draw_cap": DRAW_CAP,
            "generator": ("srcontrol.perturb_c_level_int.integrate(spec, 'p', 1.0, seed), imported "
                          "unchanged, with srcontrol.perturb_c_level_int.N_C rebound to 20 in this "
                          f"process (cap DRAW_CAP_FACTOR x N_C = {DRAW_CAP}); file sha256 in "
                          "sha256"),
            "failure_rule": ("any RuntimeError (CVODE error) from simulate is a failed draw, "
                             "replaced by the next draw of the same stream"),
            "seed_derivation": ps.SEED_DERIVATION,
            "use": ("round-2 control candidate samples: t and X at the 201 times are the fit "
                    "inputs of the fd<p>-m201 candidates (rows t_2..t_200) and the inputs of "
                    "their targets"),
            "prefix_check": pref,
            "round1_source": {"path": r1["path"], "meta_sha256": r1["meta_sha256"],
                              "sha256_check": r1_check},
            "roadrunner_version": sys.modules["roadrunner"].__version__,
            "numpy_version": np.__version__,
            **ps.provenance_record(vm, mm),
            "npz_format": "numpy.savez_compressed",
            "npz_fields": {"t": "(201,) float64", "X": "(20, 201, S) float64",
                           "species": "(S,)", "kept_draw_indices": "(20,) int64"},
            "model_ids": [s["model_id"] for s in specs], "models": recs,
            "wall_s": round(time.time() - t0, 3), "sha256": hashes,
        }
        ps.write_json(out / "meta.json", meta)
        print(f"wrote {ps.rel(out)}/meta.json; prefix check {n_pass}/{len(recs)}", flush=True)
        del r1
    li.N_C = n_orig
    mm_after = li.verify_models_manifest()
    if mm_after["exit_code"] != 0 or mm_after["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("models manifest changed or failed during generation")
    hashes_end = loaded_module_hashes()
    if any(hashes_end.get(f) != h for f, h in hashes_start.items()):
        raise SystemExit("a module sha256 changed during the source command")
    print(f"bytes under {ps.rel(SOURCE)}: {ps.dir_bytes(SOURCE)}; "
          f"wall {round(time.time() - t_cmd, 2)} s", flush=True)


# ---------------------------------------------------------------------------------------------
# Sample / level documents (fd8-t2 format)
# ---------------------------------------------------------------------------------------------


def load_m201_source(seed: int) -> dict:
    out = source_dir(seed)
    meta = json.loads((out / "meta.json").read_text())
    arrays = {}
    for mid in meta["model_ids"]:
        with np.load(out / f"{mid}.npz") as z:
            arrays[mid] = {"t": np.asarray(z["t"]), "X": np.asarray(z["X"]),
                           "species": [str(s) for s in z["species"]],
                           "kept": [int(k) for k in z["kept_draw_indices"]]}
        if arrays[mid]["kept"] != list(meta["models"][mid]["kept_draw_indices"]):
            raise SystemExit(f"{ps.rel(out)}/{mid}: npz kept indices differ from meta.json")
    return {"meta": meta, "arrays": arrays, "path": ps.rel(out),
            "meta_sha256": ps.sha256_file(out / "meta.json")}


def model_record(src_rec: dict, check: dict | None, src_path: str, label: str) -> dict:
    r = {k: v for k, v in src_rec.items()
         if k not in ("stored_shape", "npz_bytes", "readback_array_equal", "wall_s")}
    r.update({"within_draw_cap": src_rec["draws"] <= DRAW_CAP,
              "replicates_used": int(src_rec["replicates"]),
              "t_end_window": float(src_rec["stop"]), "check": check,
              "source_sample": src_path,
              "derivation": (f"integrated on numpy.linspace(0, stop, {M_FULL}); times at full-grid "
                             "indices 0, 8, ..., 1600 (201 times); "
                             + (f"order-{label} finite difference (srcontrol.perturb_e_m201."
                                "fd_target_m) on that 201-point grid (stencils on t_0..t_200)"
                                if label != REF else "reference ref1601 (pilot only)")
                             + "; retained rows 2, ..., 200")})
    return r


def sample_meta(seed: int, grp: str, name: str, p, est: dict, call: str, src: dict,
                checks: dict, vm: dict, mm: dict, hashes: dict, command: str) -> dict:
    smeta = src["meta"]
    mids = DATA_MODELS if grp == "data" else BM_MODELS
    label = p if p is not None else REF
    models = {mid: model_record(smeta["models"][mid], checks.get(mid), src["path"], label)
              for mid in mids}
    targets = (f"fd{p} (order-{p} Fornberg finite difference) estimate from the sample's own 201 "
               "times only (stencils on t_0..t_200), rows t_2..t_200 retained; roadrunner rates not "
               "computed; the 1601-time states are not used" if p is not None else
               "ref1601 reference (pilot only; never a target)")
    return {
        "command": command, "seed": seed, "P": P,
        "N": N, "M": T_PER, "M_source_grid": M, "d": D, "scale": 1.0,
        **ps.provenance_record(vm, mm),
        "config_id": name,
        "window": {"rule": f"full simulation period [0, stop]; the 201 times t_k = k stop/200 at "
                           f"full-grid indices 0, 8, ..., 1600 of numpy.linspace(0, stop, {M_FULL})",
                   "full_grid_indices": "0, 8, ..., 1600"},
        "row_set": {"name": ROW_SET_NAME,
                    "rule": ("201-point grid time indices 2, ..., 200 (t_0 and t_1 dropped); "
                             "stencils on all 201 times"),
                    "slice": {"t": "t_201[2:]", "X": "X_201[:, 2:]", "dXdt": "dXdt_201[:, 2:]"},
                    "full_grid_indices": "16, 24, ..., 1600",
                    "times_per_replicate": T_PER, "rows_per_equation": ROWS_PER_EQ},
        "estimator": {**est, "call": call},
        "roadrunner_version": smeta["roadrunner_version"],
        "numpy_version": np.__version__,
        "seed_derivation": ps.SEED_DERIVATION,
        "protocol": {
            "initial_conditions": "SBML initial value * (1 + u), u ~ U(-0.25, 0.25) per species "
                                  "per draw",
            "times": f"numpy.linspace(0, stop, {M_FULL}) at indices 0, 8, ..., 1600",
            "replicates": f"the first {N} kept draws (the prefix of round 1's 40)",
            "draw_cap": f"10 x N = {DRAW_CAP} draws per model per sample",
            "failure": "any RuntimeError (CVODE error) from simulate is a failed draw, replaced by "
                       "the next draw of the same stream",
            "targets": targets},
        "source_sample": {"path": src["path"], "meta_sha256": src["meta_sha256"],
                          "command": smeta["command"], "source_sha256": smeta["sha256"],
                          "prefix_check": smeta["prefix_check"]},
        "sha256": hashes,
        "npz_fields": {"t": f"({T_PER},)", "X": f"(R, {T_PER}, S)",
                       "dXdt": f"(R, {T_PER}, S)", "species": "(S,)"},
        "axis": "candidate", "level_name": name,
        "value": {"M": M, "N": N, "P": P, "p": p},
        "reference_control_sample": None,
        "reference_note": "perturb-e has no adopted control",
        "model_ids": list(mids), "models": models,
    }


def sample_entry(path: str, seed: int, src: dict, grp: str) -> dict:
    mids = DATA_MODELS if grp == "data" else BM_MODELS
    return {"path": path, "seed": seed, "source": src["path"],
            "per_model": {mid: {k: src["meta"]["models"][mid][k] for k in (
                "draws", "failures", "replicates", "kept_draw_indices", "failed_draw_indices")}
                for mid in mids}}


def failures_list(srcs: dict) -> list:
    out = []
    for seed in ROOT_SEEDS:
        for mid, r in srcs[seed]["meta"]["models"].items():
            if r["failures"]:
                out.append({"seed": seed, "model_id": mid, "draws": r["draws"],
                            "failures": r["failures"], "replicates": r["replicates"],
                            "failed_draw_indices": r["failed_draw_indices"],
                            "failure_reasons": r["failure_reasons"]})
    return out


def build_level(name: str, p, est: dict, samples: dict, samples_bm: dict, srcs: dict,
                specs: list[dict], sel, vm: dict, mm: dict, hashes: dict, command: str,
                wall_s) -> dict:
    strata, _ = ps.model_tables()
    models_public, eq_list = [], []
    for spec in specs:
        mid = spec["model_id"]
        sp = srcs[ROOT_SEEDS[0]]["arrays"][mid]["species"]
        models_public.append({"model_id": mid, "stratum": strata.get(mid, "BioModels"),
                              "dynamic_species": sp, "equations": len(sp),
                              "group": ps.group(spec)})
        eq_list += [f"{mid}:{s}" for s in sp]
    kept_r2 = {f"s{seed}": {mid: list(srcs[seed]["meta"]["models"][mid]["kept_draw_indices"])
                            for mid in DATA_MODELS + BM_MODELS} for seed in ROOT_SEEDS}
    return {
        "axis": "candidate", "level_name": name, "config_id": name,
        "value": {"M": M, "N": N, "P": P, "p": p}, "control_value": None, "control": None,
        "control_note": ("perturb-e has no adopted control yet; this is round-2 control "
                         f"candidate {name} (M = 201, N = 20, rows t_2..t_200), "
                         "carried by the round-2 stage (a) rule recorded in "
                         f"{ps.rel(PILOT_JSON)}" if p is not None else
                         "temporary pilot level (reference ref1601); never fitted"),
        "P": P, "d": D, "scale": 1.0, "N": N, "M": M,
        "window": ("[0, stop], full simulation period; 201 times t_k = k stop/200 at full-grid "
                   "indices 0, 8, ..., 1600 of numpy.linspace(0, stop, 1601)"),
        "window_full": True,
        "full_grid_indices": [int(i) for i in RETAINED],
        "full_grid_indices_rule": "retained rows at full-grid indices 16, 24, ..., 1600",
        "row_set": {"name": ROW_SET_NAME, "rule": ROW_SET_RULE},
        "times_per_replicate": T_PER, "rows_per_equation": ROWS_PER_EQ,
        "estimator": est,
        "model_list": DATA_MODELS + BM_MODELS, "models": models_public,
        "equations": len(eq_list), "equation_list": eq_list,
        "root_seeds": list(ROOT_SEEDS),
        "seed_record": {s["model_id"]: {**ps.seed_record(s, 0, D),
                                        "root_seed": list(ROOT_SEEDS)} for s in specs},
        "random_seeds": {
            "root_seeds": list(ROOT_SEEDS), "seed_derivation": ps.SEED_DERIVATION,
            "draw_stream_children": {s["model_id"]: {"spawn_count": s["spawn"],
                                                     "child_index": s["child_index"]}
                                     for s in specs},
            "kept_draw_indices": kept_r2, "scale": 1.0, "pysr_random_state": None,
            "pysr_random_state_note": "no fit is run by the generator; each fit records its "
                                      "own"},
        "samples": samples, "samples_bm": samples_bm,
        "samples_note": ("samples: the data/models.json models (srcontrol.perturb_c_fit); "
                         "samples_bm: BIOMD0000001047, BIOMD0000000900 "
                         "(srcontrol.perturb_c_bm_fit); per_model draws = draws consumed, "
                         "failures = failed draws, kept_draw_indices in replicate order"),
        "models_with_failures": failures_list(srcs),
        "selection_check": sel,
        "source": {f"s{seed}": {"path": srcs[seed]["path"],
                                "meta_sha256": srcs[seed]["meta_sha256"],
                                "sha256_check": pc.check_recorded_hashes(
                                    srcs[seed]["meta"]["sha256"],
                                    f"{srcs[seed]['path']}/meta.json"),
                                "prefix_check": srcs[seed]["meta"]["prefix_check"],
                                "round1_source": srcs[seed]["meta"]["round1_source"]["path"],
                                "round1_source_meta_sha256":
                                    ps.sha256_file(R1_SOURCE / f"s{seed}" / "meta.json")}
                   for seed in ROOT_SEEDS},
        **ps.provenance_record(vm, mm), "sha256": hashes,
        "command": command, "wall_s": wall_s,
    }


# ---------------------------------------------------------------------------------------------
# Targets (no roadrunner)
# ---------------------------------------------------------------------------------------------


def grids_from_source(specs: list[dict]) -> dict:
    grids = {}
    for spec in specs:
        mid = spec["model_id"]
        ts = []
        for seed in ROOT_SEEDS:
            with np.load(source_dir(seed) / f"{mid}.npz") as z:
                ts.append(np.asarray(z["t"]))
        stop = float(spec["record"]["stop"])
        if not all(np.array_equal(t, ts[0]) for t in ts) or ts[0][-1] != stop \
                or not np.array_equal(ts[0], np.linspace(0.0, stop, M_FULL)[IDX]):
            raise SystemExit(f"{mid}: m201 source t differs across seeds or from "
                             "linspace(0, stop, 1601)[0::8]")
        grids[mid] = (ts[0], stop)
    return grids


def build_targets(specs: list[dict], ops: dict, srcs: dict) -> dict:
    """In-memory t, X (rows t_2..t_200) and dXdt per variant, per (seed, model). The round-1
    1601-time states serve the stored-prefix check and the reference only."""
    base, tg = {}, {v: {} for v in VARIANTS}
    in_checks, src_checks, r1_checks, tsha = [], {}, {}, {v: {} for v in VARIANTS}
    for seed in ROOT_SEEDS:
        src = srcs[seed]
        src_checks[f"s{seed}"] = pc.check_recorded_hashes(src["meta"]["sha256"],
                                                           f"{src['path']}/meta.json")
        r1 = pc.load_source(seed)
        r1_checks[f"s{seed}"] = pc.check_recorded_hashes(r1["meta"]["sha256"],
                                                          f"{r1['path']}/meta.json")
        for spec in specs:
            mid, grp = spec["model_id"], ps.group(spec)
            a = src["arrays"][mid]
            b1 = r1["arrays"][mid]
            t201, x201 = a["t"], a["X"]
            chk = {"seed": seed, "model_id": mid,
                   "shape_ok": x201.shape == (N, M, len(a["species"])) and t201.shape == (M,),
                   "t_equal_round1_source_0_8_1600": bool(np.array_equal(t201, b1["t"][IDX])),
                   "X_equal_round1_source_first20_0_8_1600": bool(np.array_equal(
                       x201, b1["X"][:N][:, IDX, :])),
                   "kept_equal_round1_first20": a["kept"] == b1["kept"][:N],
                   "kept_equal_meta": a["kept"] == list(src["meta"]["models"][mid]
                                                        ["kept_draw_indices"]),
                   "species_equal_round1": a["species"] == b1["species"]}
            in_checks.append(chk)
            if not all(v for k, v in chk.items() if k not in ("seed", "model_id")):
                raise SystemExit(f"s{seed} {mid}: input check failed {chk}")
            base[(seed, mid)] = {"t": t201[FIRST:], "X": x201[:, FIRST:, :],
                                 "species": a["species"], "group": grp, "kept": list(a["kept"])}
            for p in ORDERS:
                tg[f"fd{p}"][(seed, mid)] = fd_target_m(ops[p][0], t201, x201)
            tg[REF][(seed, mid)] = lv.central_h1(b1["t"], b1["X"][:N])[:, RETAINED, :]
            for v in VARIANTS:
                y = tg[v][(seed, mid)]
                if y.shape != (N, T_PER, len(a["species"])) or not np.all(np.isfinite(y)):
                    raise SystemExit(f"s{seed} {mid} {v}: target shape {y.shape} or non-finite")
                tsha[v][f"s{seed}/{mid}"] = sha256_array(y)
        del r1
    return {"base": base, "targets": tg, "target_sha256": tsha,
            "source_sha256_check": src_checks, "round1_source_sha256_check": r1_checks,
            "input_check": {"rule": ("m201 source t and X (20 replicates, 201 times) against round "
                                     "1's stored source t[0::8] and X[:20, 0::8] (numpy.array_equal); "
                                     "kept_draw_indices against round 1's first 20 and the m201 "
                                     "meta.json; species against round 1"),
                            "pairs": len(in_checks),
                            "all_pass": all(all(v for k, v in c.items()
                                                if k not in ("seed", "model_id"))
                                            for c in in_checks),
                            "per_seed_model": in_checks}}


def code_equivalence() -> dict:
    """fd_target_m(d, t, x, first=1) against srcontrol.perturb_e_pilot.fd_target(d, t, x) at
    m = 101 on a fixed synthetic array (code check only; no sample data)."""
    rng = np.random.default_rng(0)
    t = np.linspace(0.0, 37.5, 1601)[0::16]
    x = rng.standard_normal((3, 101, 4))
    out = {}
    for p in ORDERS:
        d, _ = pp.fd_operator_u(p, 101)
        out[f"p{p}"] = bool(np.array_equal(fd_target_m(d, t, x, first=1), pp.fd_target(d, t, x)))
    if not all(out.values()):
        raise SystemExit(f"fd_target_m differs from perturb_e_pilot.fd_target at m = 101: {out}")
    return {"rule": ("numpy.array_equal of fd_target_m(fd_operator_u(p, 101), t, x, first=1) and "
                     "srcontrol.perturb_e_pilot.fd_target(fd_operator_u(p, 101), t, x) on "
                     "t = linspace(0, 37.5, 1601)[0::16], x = default_rng(0).standard_normal("
                     "(3, 101, 4))"), "per_p": out, "all_equal": True}


# ---------------------------------------------------------------------------------------------
# Target error through process_new_config
# ---------------------------------------------------------------------------------------------


def block_stats(rows: list[dict]) -> dict:
    s = pp.block_stats(rows)
    sf = [r["share_first"] for r in rows if r["share_first"] is not None]
    sl = [r["share_last"] for r in rows if r["share_last"] is not None]
    s["count_share_first_gt_even"] = int(sum(1 for v in sf if v > EVEN))
    s["count_share_last_gt_even"] = int(sum(1 for v in sl if v > EVEN))
    return s


def variant_stats(rows: list[dict]) -> dict:
    return {"overall": block_stats(rows),
            "mass_action": block_stats([r for r in rows if r["kinetic_class"] == "mass_action"]),
            "saturating": block_stats([r for r in rows if r["kinetic_class"] == "saturating"]),
            "even_spread_reference": EVEN,
            "even_spread_reference_rule": ("1 / (number of retained times) = 1/199 on rows "
                                           "t_2..t_200"),
            "quantile_method": "medians numpy.median; quartiles numpy.percentile, linear "
                               "interpolation"}


def rows_check(cdir: Path) -> dict:
    """Every row of target_error.json and data-bm/target_error.json has rows = 3980."""
    n, bad = 0, []
    for f in (cdir / "target_error.json", cdir / "data-bm" / "target_error.json"):
        d = json.loads(f.read_text())
        for sk, s in d["samples"].items():
            for r in s["equations"]:
                n += 1
                if int(r["rows"]) != ROWS_PER_EQ:
                    bad.append(f"{sk} {r['model_id']}:{r['variable']} rows {r['rows']}")
    if n != N_PAIRS or bad:
        raise SystemExit(f"{cdir}: {n} rows, rows per equation differ from {ROWS_PER_EQ}: {bad}")
    return {"pairs": n, "rows_per_equation": ROWS_PER_EQ, "all_equal": True}


def write_level_dir(cdir: Path, name: str, p, est: dict, call: str, base: dict, y: dict,
                    srcs: dict, specs: list[dict], vm: dict, mm: dict, hashes: dict,
                    command: str, absolute: bool, fmt_keys: dict) -> dict:
    """npz per model (t, X, dXdt, species; numpy.savez), meta.json per sample and level.json;
    returns the level document (selection check filled in by the caller for real directories)."""
    t_start = time.time()
    samples = {"data": {}, "data-bm": {}}
    for seed in ROOT_SEEDS:
        src = srcs[seed]
        for grp in ("data", "data-bm"):
            out = cdir / grp / f"s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            mids = DATA_MODELS if grp == "data" else BM_MODELS
            checks = {}
            for mid in mids:
                b = base[(seed, mid)]
                np.savez(out / f"{mid}.npz", t=b["t"], X=b["X"], dXdt=y[(seed, mid)],
                         species=np.array(b["species"], dtype=np.str_))
                with np.load(out / f"{mid}.npz") as z:
                    tw, xw, dw = np.array(z["t"]), np.array(z["X"]), np.array(z["dXdt"])
                    spw = [str(s) for s in z["species"]]
                t_src = src["arrays"][mid]["t"][FIRST:]
                check = {"shape": list(xw.shape),
                         "rows_per_equation": int(xw.shape[0] * xw.shape[1]),
                         "t_identical": bool(np.array_equal(tw, b["t"])),
                         "X_identical": bool(np.array_equal(xw, b["X"])),
                         "dXdt_identical": bool(np.array_equal(dw, y[(seed, mid)])),
                         "t_equals_source_retained": bool(np.array_equal(tw, t_src)),
                         "species_identical": spw == b["species"],
                         "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(dw))),
                         "dXdt_max_abs": float(np.nanmax(np.abs(dw)))}
                if not (all(check[k] for k in ("t_identical", "X_identical", "dXdt_identical",
                                               "t_equals_source_retained", "species_identical"))
                        and check["dXdt_nonfinite_entries"] == 0
                        and check["shape"] == [N, T_PER, len(b["species"])]
                        and check["rows_per_equation"] == ROWS_PER_EQ):
                    raise SystemExit(f"{out}/{mid}: write check failed {check}")
                if list(src["meta"]["models"][mid]["kept_draw_indices"]) != b["kept"]:
                    raise SystemExit(f"{mid}: kept_draw_indices differ from the source")
                checks[mid] = check
            meta = sample_meta(seed, grp, name, p, est, call, src, checks, vm, mm, hashes, command)
            if list(meta) != fmt_keys["meta"]:
                raise SystemExit("meta.json key set differs from fd8-t2's")
            ps.write_json(out / "meta.json", meta)
            path = str(out) if absolute else ps.rel(out)
            samples[grp][f"s{seed}"] = sample_entry(path, seed, src, grp)
    level = build_level(name, p, est, samples["data"], samples["data-bm"], srcs, specs, None,
                        vm, mm, hashes, command, round(time.time() - t_start, 2))
    if list(level) != fmt_keys["level"]:
        raise SystemExit("level.json key set differs from fd8-t2's")
    ps.write_json(cdir / "level.json", level)
    return level


def postprocess_te(cdir: Path, mm: dict) -> None:
    for p in (cdir / "target_error.json", cdir / "data-bm" / "target_error.json",
              cdir / "target_error_structure.json"):
        d = json.loads(p.read_text())
        d["models_manifest_hash"] = mm["manifest_hash"]
        d["row_set"] = {"name": ROW_SET_NAME, "rule": ROW_SET_RULE, "times_per_replicate": T_PER,
                        "rows_per_equation": ROWS_PER_EQ}
        if p.name == "target_error_structure.json":
            d["even_spread_reference_retained_rows"] = {
                "value": EVEN,
                "rule": "1 / (number of retained times) = 1/199 on rows t_2..t_200",
                "note": ("pooled.even_spread_reference is process_new_config's 1/(M - 1) with "
                         "level.json M = 201 (the grid size), left as computed; the reading "
                         "against 1/199 is in runs/perturb-e/control/m201/pilot.json")}
        ps.write_json(p, d)


def fmt_keys() -> dict:
    lvl = json.loads((FORMAT_REF / "level.json").read_text())
    meta = json.loads((FORMAT_REF / "data" / f"s{ROOT_SEEDS[0]}" / "meta.json").read_text())
    return {"level": list(lvl), "meta": list(meta)}


def call_of(p) -> str:
    if p is None:
        return ("srcontrol.perturb_c_level.central_h1(t_1601, X_1601[:20])[:, 16::8, :] on round "
                "1's stored source (reference only)")
    return (f"srcontrol.perturb_e_m201.fd_target_m(srcontrol.perturb_e_pilot.fd_operator_u({p}, "
            "201), t_201, X_201) (operator on all 201 times; rows t_2..t_200 kept)")


def run_temp_variant(tmp_root: Path, variant: str, base: dict, targets: dict, srcs: dict,
                     specs: list[dict], classes: dict, vm: dict, mm: dict, hashes: dict,
                     command: str, keys: dict) -> dict:
    cdir = tmp_root / variant
    p = int(variant[2:]) if variant != REF else None
    est = estimator_record(p) if p is not None else ref_estimator()
    write_level_dir(cdir, variant, p, est, call_of(p), base, targets, srcs, specs, vm, mm, hashes,
                    f"{command} (pilot variant {variant})", True, keys)
    te.SCREEN_ROOT = tmp_root
    t0 = time.time()
    te.process_new_config(variant, vm, mm, hashes, f"{command} (m201 pilot variant {variant})")
    rc = rows_check(cdir)
    rows, pooled = pp.read_pairs(cdir, classes)
    shutil.rmtree(cdir)
    return {"rows": rows, "te_pooled": pooled, "rows_check": rc,
            "wall_s": round(time.time() - t0, 2)}


# ---------------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------------


def fmt(x, spec=".3e") -> str:
    return "n/a" if x is None else format(x, spec)


def markdown(doc: dict) -> str:
    L = ["# Control candidates, round 2, stage (a) pilot: M = 201, N = 20, finite-difference "
         "orders 2, 4, 6, 8",
         "",
         f"Command: `{doc['command']}`. Written {doc['written_at_utc']} (first write); wall time "
         f"{doc['wall_s']} s. Data provenance: manifest_hash {doc['manifest_hash']}, models "
         f"manifest {doc['models_manifest_hash']}.", "",
         "Design: 201 times t_k = k stop/200 "
         "(full-grid indices 0, 8, ..., 1600 of numpy.linspace(0, stop, 1601)), N = 20 replicates "
         f"per model (the first 20 of round 1's 40), {ROW_SET_RULE}. 199 times per replicate, "
         "3980 rows per equation; 111 (sample, equation) pairs: 69 mass_action, 42 saturating. "
         "ref1601 is the second-order central difference on round 1's stored 1601-time states of "
         "the same 20 replicates, rows at full-grid indices 16, 24, ..., 1600 (reported only, "
         "never a target).", "",
         f"Target error method: {doc['target_error_method']}.", "",
         "## Prefix check (round 2 = round 1's first 20 replicates)", "",
         "| seed | pairs | pass | draw record consistent |", "|---|---|---|---|"]
    for sk, r in doc["prefix_check"]["per_seed"].items():
        L.append(f"| {sk} | {r['pairs']} | {r['pass']} | {r['draw_record_consistent']} |")
    ic = doc["targets"]["input_check"]
    L += ["", f"Stored 201-time arrays against round 1's stored source at indices 0, 8, ..., 1600 "
              f"(first 20 replicates): all pass {str(ic['all_pass']).lower()} over {ic['pairs']} "
              "(seed, model).", "",
          "Models with integration failures (draws / failures / replicates):", ""]
    for f in doc["models_with_failures"]:
        L.append(f"- s{f['seed']} {f['model_id']}: {f['draws']} / {f['failures']} / "
                 f"{f['replicates']}; failed draw indices {f['failed_draw_indices']}")
    if not doc["models_with_failures"]:
        L.append("- none")
    L += ["", "## Target error and structure", "",
          "| variant | median e all | median e mass_action | median e saturating | q25 / q75 e all "
          "| e <= 0.05 (all / ma / sat) | lag-1 < 0 (all / ma / sat) | median first-time share "
          "| median last-time share | first-time share > 1/199 (all) | even 1/199 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        s = doc["variants"][v]["stats"]
        o, ma, sa = s["overall"], s["mass_action"], s["saturating"]
        L.append(f"| {v} | {fmt(o['median_e'])} | {fmt(ma['median_e'])} | {fmt(sa['median_e'])} "
                 f"| {fmt(o['q25_e'])} / {fmt(o['q75_e'])} "
                 f"| {o['count_e_le_0.05']} / {ma['count_e_le_0.05']} / {sa['count_e_le_0.05']} "
                 f"| {o['count_lag1_neg']} / {ma['count_lag1_neg']} / {sa['count_lag1_neg']} "
                 f"| {fmt(o['median_share_first'])} | {fmt(o['median_share_last'])} "
                 f"| {o['count_share_first_gt_even']} | {fmt(EVEN)} |")
    L += ["", "Per class quartiles of e (q25 / median / q75):", "",
          "| variant | mass_action | saturating |", "|---|---|---|"]
    for v in VARIANTS:
        s = doc["variants"][v]["stats"]
        L.append("| " + v + " | " + " | ".join(
            f"{fmt(s[c]['q25_e'])} / {fmt(s[c]['median_e'])} / {fmt(s[c]['q75_e'])}"
            for c in ("mass_action", "saturating")) + " |")
    L += ["", "Median first- (t_2) and last-retained-time (t_200) share by class (first / last):",
          "", "| variant | mass_action | saturating |", "|---|---|---|"]
    for v in VARIANTS:
        s = doc["variants"][v]["stats"]
        L.append("| " + v + " | " + " | ".join(
            f"{fmt(s[c]['median_share_first'])} / {fmt(s[c]['median_share_last'])}"
            for c in ("mass_action", "saturating")) + " |")
    w = doc["operator_check"]
    L += ["", f"## Operator check on the 201-time grids (failed = {str(w['failed']).lower()})", "",
          "| p | (i) max deviation / bound scale over 10 models, k = 0..p | (i) pass | (ii) stencil "
          "indices in 0..200 | (iii) D_2 vs central_operator(201) |", "|---|---|---|---|---|"]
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
    c = doc["carry_rule"]
    L += ["", "## Carry rule", "", c["rule"], "",
          "| p | median e saturating | minus p = 2 | ratio to p = 2 | median e all | eligible |",
          "|---|---|---|---|---|---|"]
    for p in ORDERS:
        v = c["values"][f"p{p}"]
        L.append(f"| {p} | {fmt(v['median_e_saturating'])} | "
                 f"{fmt(v['median_e_saturating_minus_p2'], '+.3e')} | "
                 f"{fmt(v['median_e_saturating_ratio_to_p2'], '.4f')} | {fmt(v['median_e_all'])} | "
                 f"{'reference' if p == 2 else str(p in c['eligible']).lower()} |")
    L += ["", f"Eligible: {c['eligible']}; ranked: {c['ranked']}; carried: {c['carried']}; "
              f"tie-break used: {str(c['tie_break_used']).lower()}. {doc['p2_note']}"]
    if "rank_cut" in c["margins"]:
        rc = c["margins"]["rank_cut"]
        L.append(f"Rank cut: p = {rc['first_not_carried']} median saturating e exceeds p = "
                 f"{rc['last_carried']} by {fmt(rc['median_e_saturating_difference'])}.")
    cd = doc.get("candidate_directories")
    if cd:
        L += ["", "## Candidate directories (rows t_2..t_200)", "",
              f"Written after this file's first write ({cd['pilot_json_first_write']['written_at_utc']}, "
              f"sha256 {cd['pilot_json_first_write']['sha256']}).", ""]
        for nm, r in cd["directories"].items():
            L.append(f"- `{r['dir']}`: level.json written {r['level_json_written_at_utc']}, created "
                     f"after pilot.json first write {str(r['created_after_pilot_json_first_write']).lower()}; "
                     f"selection {r['selection_equations_per_seed']} equations per seed (ok "
                     f"{str(r['selection_check_ok']).lower()}); rows per equation "
                     f"{r['rows_check']['rows_per_equation']} at {r['rows_check']['pairs']} pairs; "
                     f"per-pair e equal to this record at {r['e_vs_pilot']['e_equal']} of "
                     f"{r['e_vs_pilot']['pairs']}; target sha256 equal at "
                     f"{r['target_sha256_vs_pilot']['equal']} of {r['target_sha256_vs_pilot']['pairs']}; "
                     f"{r['bytes']} bytes.")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------
# Command 2: pilot
# ---------------------------------------------------------------------------------------------


def load_sources_checked() -> tuple[dict, dict]:
    srcs, pref = {}, {}
    for seed in ROOT_SEEDS:
        if not (source_dir(seed) / "meta.json").exists():
            raise SystemExit(f"{ps.rel(source_dir(seed))}/meta.json missing; run source first")
        srcs[seed] = load_m201_source(seed)
        pc_ = srcs[seed]["meta"]["prefix_check"]
        pref[f"s{seed}"] = {k: pc_[k] for k in ("pairs", "pass", "all_pass",
                                                 "draw_record_consistent", "failed")}
        if not pc_["all_pass"]:
            raise SystemExit(f"s{seed}: prefix check failed for {pc_['failed']}; pilot not run")
    return srcs, {"rule": PREFIX_RULE, "per_seed": pref,
                  "all_pass": all(v["all_pass"] for v in pref.values()),
                  "source_meta_sha256": {f"s{s}": srcs[s]["meta_sha256"] for s in ROOT_SEEDS}}


def pilot(command: str) -> int:
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    t_start = time.time()
    for f in [PILOT_JSON, PILOT_MD] + [CONTROL / name_of(p) for p in ORDERS]:
        if f.exists():
            raise SystemExit(f"{ps.rel(f)} exists; not overwritten")
    srcs, pref = load_sources_checked()
    vm, mm = ps.manifests()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}; prefix check all pass {pref['all_pass']}", flush=True)
    import srcontrol.perturb_c_bm_fit  # noqa: F401  (selection check modules; loaded before hashing)
    import srcontrol.perturb_c_fit  # noqa: F401
    assert "pysr" not in sys.modules
    hashes = loaded_module_hashes()
    equiv = code_equivalence()
    op_hashes = operator_code_hashes()
    specs = li.model_specs()
    if [s["model_id"] for s in specs] != DATA_MODELS + BM_MODELS:
        raise SystemExit("model order differs from perturb_c_level MODELS_DATA + MODELS_BM")
    classes = pp.kinetic_classes(specs)
    keys = fmt_keys()

    # Operator check on the 201-time grids
    ops = {p: pp.fd_operator_u(p, M) for p in ORDERS}
    grids = grids_from_source(specs)
    opdoc = operator_check_m(ops, grids, M)
    print(f"operator check failed {opdoc['failed']}; max (i) ratio per p: "
          + ", ".join(f"p{p} {opdoc['per_p'][f'p{p}']['check_i_polynomial_exactness']['max_dev_over_scale']:.2e}"
                      for p in ORDERS)
          + f"; (iii) pass {opdoc['per_p']['p2']['check_iii_d2_vs_central_operator']['pass']}",
          flush=True)
    base_doc = {"command": command, "module": MODULE, **ps.provenance_record(vm, mm),
                "script_sha256": hashes, "operator_code_sha256": op_hashes,
                "code_equivalence": equiv,
                "row_set": {"name": ROW_SET_NAME, "rule": ROW_SET_RULE,
                            "grid_indices": "2, 3, ..., 200",
                            "full_grid_indices": [int(i) for i in RETAINED],
                            "times_per_replicate": T_PER, "rows_per_equation": ROWS_PER_EQ,
                            "stencils": "all 201 times t_0, ..., t_200"},
                "inputs": {"source": {f"s{s}": srcs[s]["path"] for s in ROOT_SEEDS},
                           "round1_source": {f"s{s}": ps.rel(R1_SOURCE / f"s{s}")
                                             for s in ROOT_SEEDS},
                           "round1_source_meta_sha256": {
                               f"s{s}": ps.sha256_file(R1_SOURCE / f"s{s}" / "meta.json")
                               for s in ROOT_SEEDS},
                           "round1_source_use": ("stored-prefix input check and the ref1601 "
                                                 "reference only")},
                "prefix_check": pref,
                "models_with_failures": failures_list(srcs),
                "operator_check": opdoc}
    iii = opdoc["per_p"]["p2"]["check_iii_d2_vs_central_operator"]
    if opdoc["failed"] or not iii["pass"]:
        base_doc.update({"written_at_utc": now_utc(), "wall_s": round(time.time() - t_start, 2),
                         "stopped": ("operator check failed" if opdoc["failed"] else
                                     "D_2 differs from central_operator(201)")
                                    + "; no target error computed"})
        ps.write_json(PILOT_JSON, base_doc)
        print(f"stopped: {base_doc['stopped']}; wrote {ps.rel(PILOT_JSON)}", flush=True)
        return 1

    # Targets, e and structure on rows t_2..t_200
    t_tg = time.time()
    tg = build_targets(specs, ops, srcs)
    print(f"targets built ({round(time.time() - t_tg, 2)} s); input check all pass "
          f"{tg['input_check']['all_pass']}", flush=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="perturb_e_m201_", dir=os.environ.get("TMPDIR")))
    variants = {}
    try:
        for v in VARIANTS:
            res = run_temp_variant(tmp_root, v, tg["base"], tg["targets"][v], srcs, specs,
                                   classes, vm, mm, hashes, command, keys)
            stats = variant_stats(list(res["rows"].values()))
            if stats["overall"]["median_e"] != res["te_pooled"]["median_e"]:
                raise SystemExit(f"{v}: median e differs from process_new_config's pooled value")
            variants[v] = {"stats": stats, "te_pooled": res["te_pooled"], "rows": res["rows"],
                           "rows_check": res["rows_check"], "wall_s": res["wall_s"]}
            print(f"{v}: median e {stats['overall']['median_e']:.3e} (ma "
                  f"{stats['mass_action']['median_e']:.3e}, sat "
                  f"{stats['saturating']['median_e']:.3e}); e<=0.05 "
                  f"{stats['overall']['count_e_le_0.05']}; lag1<0 "
                  f"{stats['overall']['count_lag1_neg']}; share first "
                  f"{stats['overall']['median_share_first']:.3e} last "
                  f"{stats['overall']['median_share_last']:.3e}", flush=True)
    finally:
        te.SCREEN_ROOT = CONTROL
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_removed = not tmp_root.exists()

    car = pp.carry({v: variants[v]["stats"] for v in VARIANTS})
    print(f"carry: eligible {car['eligible']} ranked {car['ranked']} carried {car['carried']}",
          flush=True)

    def pair_list(rows: dict) -> list:
        return [rows[k] for k in sorted(rows)]

    doc = dict(base_doc)
    doc.update({
        "design": {"grid": ("201 times t_k = k stop/200 at full-grid indices 0, 8, ..., 1600 of "
                            "numpy.linspace(0, stop, 1601)"),
                   "orders": list(ORDERS),
                   "stencil_rules": {f"p{p}": stencil_rule(p) for p in ORDERS},
                   "operator": ("D_p = srcontrol.perturb_e_pilot.fd_operator_u(p, 201) / stop: "
                                "Fornberg weights at k - a on the nodes 0..p (units of h), "
                                "divided by du = 1/200"),
                   "target": ("y_p = (fd_operator_u(p, 201) @ block(X_201)) / stop on all 201 "
                              "times, rows t_2..t_200 kept (srcontrol.perturb_e_m201.fd_target_m); "
                              "X_201 = m201 source X (20 kept replicates)"),
                   "reference": ("ref1601: srcontrol.perturb_c_level.central_h1(t_1601, "
                                 "X_1601[:20]) on round 1's stored source "
                                 "(srcontrol.estimate.central_operator(1601), h = stop/1600) at "
                                 "full-grid indices 16, 24, ..., 1600; reported only, never a "
                                 "target"),
                   "rows_per_equation": ROWS_PER_EQ, "times_per_replicate": T_PER, "N": N,
                   "M": M, "P": P, "root_seeds": list(ROOT_SEEDS)},
        "targets": {"input_check": tg["input_check"], "target_sha256": tg["target_sha256"],
                    "target_sha256_rule": ("sha256 of the float64 C-order bytes of y (20, 199, S) "
                                           "followed by str(shape), per variant and "
                                           "s<seed>/<model_id>"),
                    "source_sha256_check": tg["source_sha256_check"],
                    "round1_source_sha256_check": tg["round1_source_sha256_check"]},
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
        "statistics_method": STATS_METHOD,
        "kinetic_class": {"rule": pp.CLASS_RULE, "counts": N_CLASS, "all_rows_match_rule": True},
        "per_pair_fields": {"e": "||y - f_dep(X)|| / ||y|| over the pair's 3980 rows "
                                 "(t_2..t_200)",
                            "share_first": "share of squared residual at the first retained "
                                           "time (t_2; full-grid index 16)",
                            "share_last": "share at the last retained time (t_200)",
                            "lag1": "lag-1 autocorrelation of the residual within a replicate "
                                    "(srcontrol.estimate.residual_statistics)"},
        "variants": {v: {"stats": variants[v]["stats"], "te_pooled": variants[v]["te_pooled"],
                         "te_pooled_note": ("process_new_config's pooled block; its "
                                            "even_spread_reference is 1/(level M - 1) = 1/200 "
                                            "from level.json M = 201; the reading against 1/199 "
                                            "is in stats"),
                         "rows_check": variants[v]["rows_check"],
                         "wall_s": variants[v]["wall_s"],
                         "per_pair": pair_list(variants[v]["rows"])} for v in VARIANTS},
        "carry_rule": car, "carried": car["carried"],
        "p2_note": "p = 2 is not carried for fitting at round 2.",
        "candidate_directories_planned": [name_of(p) for p in car["carried"]],
        "candidate_directories_status": ("written by the candidates command after this file's "
                                         "first write"),
    })
    vm2, mm2 = ps.manifests()
    if vm2["manifest_hash"] != vm["manifest_hash"] or mm2["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")
    doc["data_provenance_after"] = ps.provenance_record(vm2, mm2)
    doc["written_at_utc"] = now_utc()
    doc["wall_s"] = round(time.time() - t_start, 2)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    ps.write_json(PILOT_JSON, doc)
    PILOT_MD.write_text(markdown(doc))
    print(f"wrote {ps.rel(PILOT_JSON)} ({PILOT_JSON.stat().st_size} bytes) and {ps.rel(PILOT_MD)} "
          f"at {doc['written_at_utc']}", flush=True)
    print(f"wall {round(time.time() - t_start, 2)} s", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
# Command 3: candidates
# ---------------------------------------------------------------------------------------------


def candidates(command: str) -> int:
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    t_start = time.time()
    doc = json.loads(PILOT_JSON.read_text())
    if doc.get("stopped") or "carried" not in doc:
        raise SystemExit("pilot.json records no carry result")
    if "candidate_directories" in doc:
        raise SystemExit("pilot.json differs from its first write")
    st_j, st_m = PILOT_JSON.stat(), PILOT_MD.stat()
    first = {"written_at_utc": doc["written_at_utc"], "sha256": ps.sha256_file(PILOT_JSON),
             "bytes": st_j.st_size, "mtime_utc": iso_epoch(st_j.st_mtime),
             "mtime_epoch": st_j.st_mtime}
    first_md = {"sha256": ps.sha256_file(PILOT_MD), "bytes": st_m.st_size,
                "mtime_utc": iso_epoch(st_m.st_mtime), "mtime_epoch": st_m.st_mtime}
    carried = [int(p) for p in doc["carried"]]
    for p in ORDERS:
        if (CONTROL / name_of(p)).exists():
            raise SystemExit(f"{ps.rel(CONTROL / name_of(p))} exists; not overwritten")
    ro_paths = [CONTROL / n for n in ("fd2", "fd6", "fd8", "fd2-t2", "fd6-t2", "fd8-t2")] + [
        CONTROL / "pilot.json", CONTROL / "pilot-r1.json", R1_SOURCE, SOURCE]
    ro_before = tree_sha256(ro_paths)
    import srcontrol.perturb_c_bm_fit  # noqa: F401
    import srcontrol.perturb_c_fit  # noqa: F401
    assert "pysr" not in sys.modules
    srcs, pref = load_sources_checked()
    vm, mm = ps.manifests()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}; carried {carried}", flush=True)
    hashes = loaded_module_hashes()
    specs = li.model_specs()
    classes = pp.kinetic_classes(specs)
    keys = fmt_keys()
    ops = {p: pp.fd_operator_u(p, M) for p in ORDERS}
    tg = build_targets(specs, ops, srcs)
    if not tg["input_check"]["all_pass"]:
        raise SystemExit("input check failed")
    eq_list = [f"{mid}:{s}" for mid in DATA_MODELS + BM_MODELS
               for s in srcs[ROOT_SEEDS[0]]["arrays"][mid]["species"]]
    dirs = {}
    for p in carried:
        name = name_of(p)
        cdir = CONTROL / name
        v = f"fd{p}"
        tsha = {k: sha256_array(y) for k, y in
                ((f"s{s}/{m}", tg["targets"][v][(s, m)]) for (s, m) in tg["targets"][v])}
        t_eq = sum(1 for k, h in tsha.items() if doc["targets"]["target_sha256"][v].get(k) == h)
        if t_eq != len(tsha) or len(tsha) != 30:
            raise SystemExit(f"{name}: target sha256 equal to pilot.json at {t_eq} of {len(tsha)}")
        t_dir = time.time()
        level = write_level_dir(cdir, name, p, estimator_record(p), call_of(p), tg["base"],
                                tg["targets"][v], srcs, specs, vm, mm, hashes, command, False, keys)
        sel = pc.selection_check(cdir, level["equation_list"])
        if not sel["ok"] or sorted(level["equation_list"]) != sorted(eq_list) \
                or len(eq_list) != 37:
            raise SystemExit(f"{name}: selection check failed")
        level["selection_check"] = sel
        level["wall_s"] = round(time.time() - t_dir, 2)
        ps.write_json(cdir / "level.json", level)
        level_written = now_utc()
        te.SCREEN_ROOT = CONTROL
        te.process_new_config(name, vm, mm, hashes, f"{command} ({name} target-error files)")
        rc = rows_check(cdir)
        postprocess_te(cdir, mm)
        rows, _ = pp.read_pairs(cdir, classes)
        prow = {(int(r["seed"]), r["model_id"], r["variable"]): r
                for r in doc["variants"][v]["per_pair"]}
        e_cmp = pp.compare_e(rows, prow)
        if e_cmp["e_equal"] != N_PAIRS:
            raise SystemExit(f"{name}: per-pair e equals pilot.json at {e_cmp['e_equal']} of "
                             f"{N_PAIRS}")
        st = cdir.stat()
        birth = getattr(st, "st_birthtime", None)
        dirs[name] = {
            "dir": ps.rel(cdir), "p": p, "level_json_written_at_utc": level_written,
            "level_json_sha256": ps.sha256_file(cdir / "level.json"),
            "selection_check_ok": sel["ok"],
            "selection_equations_per_seed": {k: x["perturb_c_fit"]["equations"]
                                             + x["perturb_c_bm_fit"]["equations"]
                                             for k, x in sel["per_seed"].items()},
            "rows_check": rc, "e_vs_pilot": e_cmp,
            "target_sha256_vs_pilot": {"pairs": len(tsha), "equal": t_eq},
            "dir_birthtime_utc": iso_epoch(birth) if birth is not None else None,
            "created_after_pilot_json_first_write": (bool(birth > first["mtime_epoch"])
                                                     if birth is not None else None),
            "target_error_files_sha256": {
                ps.rel(f): ps.sha256_file(f) for f in (
                    cdir / "target_error.json", cdir / "data-bm" / "target_error.json",
                    cdir / "target_error_structure.json")},
            "bytes": ps.dir_bytes(cdir), "wall_s": round(time.time() - t_dir, 2)}
        print(f"wrote {ps.rel(cdir)} ({dirs[name]['bytes']} bytes); e equal to pilot at "
              f"{e_cmp['e_equal']} of {N_PAIRS}; selection {dirs[name]['selection_equations_per_seed']}; "
              f"rows {rc['rows_per_equation']}", flush=True)
    vm3, mm3 = ps.manifests()
    if vm3["manifest_hash"] != vm["manifest_hash"] or mm3["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")
    ro_after = tree_sha256(ro_paths)
    if ro_after != ro_before:
        raise SystemExit("a read-only file under runs/perturb-e/control changed")
    total_wall = round(time.time() - t_start, 2)
    doc["candidate_directories"] = {
        "command": command,
        "pilot_json_first_write": {k: first[k] for k in ("written_at_utc", "sha256", "bytes",
                                                         "mtime_utc")},
        "pilot_md_first_write": {k: first_md[k] for k in ("sha256", "bytes", "mtime_utc")},
        "directories": dirs,
        "data_provenance_end": ps.provenance_record(vm3, mm3),
        "read_only_unchanged": {"paths": [ps.rel(p) for p in ro_paths],
                                "files_compared": len(ro_before), "sha256_equal": True},
        "updated_at_utc": now_utc(), "wall_s_total": total_wall,
        "note": ("this block was appended by the candidates command after the candidate "
                 "directories were written; every other field is as first written (sha256 above "
                 "is of the first-written file)")}
    ps.write_json(PILOT_JSON, doc)
    PILOT_MD.write_text(markdown(doc))
    written = {ps.rel(p): (p.stat().st_size if p.is_file() else ps.dir_bytes(p))
               for p in [PILOT_JSON, PILOT_MD, SOURCE] + [CONTROL / n for n in dirs]}
    print(f"bytes written: {sum(written.values())} {written}", flush=True)
    print(f"wall {total_wall} s", flush=True)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_e_m201", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("source")
    sub.add_parser("pilot")
    sub.add_parser("candidates")
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_e_m201"]
                       + list(sys.argv[1:] if argv is None else argv))
    if args.cmd == "source":
        source(command)
        rc = 0
    elif args.cmd == "pilot":
        rc = pilot(command)
    else:
        rc = candidates(command)
    assert "pysr" not in sys.modules
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
