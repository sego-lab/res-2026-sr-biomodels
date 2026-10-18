"""perturb-e integrating axes p and window on the adopted control fd8-m201.

    .venv/bin/python -m srcontrol.perturb_e_axes_int generate --axis <p|window> --d <d> --level <name>
        # writes runs/perturb-e/axes/<axis>/<name>/{data,data-bm}/s<seed>/<model_id>.npz, meta.json
        # and <name>/level.json in the fd8-m201 layout (roadrunner process; refuses if level.json
        # exists; the name pilot is reserved)
    .venv/bin/python -m srcontrol.perturb_e_axes_int pilot --axis <p|window>
        # data-only pilot (serial); writes runs/perturb-e/axes/<axis>/pilot/pilot.json and pilot.md

Control (runs/perturb-e/control/fd8-m201, adopted in runs/perturb-e/control/adopted.json): 201 times
t_k = k stop/200 on [0, stop] (grid indices 0, 8, ..., 1600 of numpy.linspace(0, stop, 1601)),
N = 20 replicates per model, P = 25, target the order-8 finite difference on the sample's own 201
times (srcontrol.perturb_e_m201.fd_target_m with srcontrol.perturb_e_pilot.fd_operator_u(8, 201):
9-point stencils of consecutive sample times, centered where they fit and otherwise shifted inside,
Fornberg weights), retained rows t_2..t_200 (3980 rows per equation). Generator:
srcontrol/perturb_e_m201.py (source: srcontrol.perturb_c_level_int.integrate(spec, "p", 1.0, seed)
with N_C = 20, sampled at grid indices 0, 8, ..., 1600).

Axes (each level changes exactly one property of the control):

  p       P = 25/d. u = rng.uniform(-0.25, 0.25, size=S) drawn as the control draws it, then u / d;
          integrated on numpy.linspace(0, stop, 1601) and sampled at grid indices 0, 8, ..., 1600,
          exactly as the control: srcontrol.perturb_c_level_int.integrate(spec, "p", d, seed)
          imported unchanged with its N_C rebound to 20 in this process only (the control
          generator's call). A draw whose simulate raises RuntimeError is replaced by the next
          draw of the same stream, capped at 10 x N = 200 draws per model per sample.
  window  201 uniform times on [0, stop/d]: numpy.linspace(0, stop/d, 1601) sampled every 8th time
          (spacing stop/(200 d)). Replicate r uses the initial condition of the control's r-th kept
          draw (kept_draw_indices of fd8-m201 level.json); draws the control rejected are drawn from
          the stream and not integrated. A control-kept draw that fails on the window is recorded
          as a failure and its slot is filled by the next draws of the stream after the control's
          last draw, in slot order, capped at 10 x N = 200 draws in total.

Both axes: target = the order-8 finite difference on the level's own 201 times (fd_target_m, rows
t_2..t_200 kept; h = stop/200 for p, stop/(200 d) for window). No target is built from a finer
grid; no deposited equation, target error, L_dep or recovery count is read or computed. Draw
streams: data/models.json models SeedSequence(seed).spawn(20) child i; BioModels models
SeedSequence(seed).spawn(27) child 20 + i (candidates_gate.json order). Each RoadRunner object stays
alive while its integrator is used (roadrunner segfaults if an integrator is used after its
RoadRunner object is freed). Never imports pysr.

Pilot statistics per candidate d and root seed (data-only): draws, failures, replicates, failures
integrated at the level, rows per equation, cap reached, per-species median over replicates of the
state excursion (max - min over the retained times) and its ratio to the control sample of the same
seed, degree-2 monomial design on the retained rows with columns scaled to unit 2-norm (numerical
rank, sigma_min, ratio to the control, condition number), non-finite target entries.

Data provenance: data/verify_manifest.py exit 0 and manifest hash and the runs/perturb-c/models/
manifest hash in every stored file. Random seeds: root seeds 80007-80009, each model's draw-stream
child and kept draw indices, no noise seed. Script sha256 of this module and every reused module in
every stored file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

import srcontrol.perturb_e_m201 as em               # asserts pysr and roadrunner absent; unchanged
import srcontrol.perturb_c_pilot_int as pi          # spectrum, _q, _ratio; unchanged

pp, pc, ps, lv, li = em.pp, em.pc, em.ps, em.lv, em.li
assert "pysr" not in sys.modules

MODULE = "srcontrol/perturb_e_axes_int.py"
REPO_ROOT = em.REPO_ROOT
AXES_ROOT = pc.RUNS_E / "axes"
CONTROL_NAME = "fd8-m201"
CONTROL = pc.CONTROL / CONTROL_NAME
ADOPTED = pc.CONTROL / "adopted.json"
AXES = ("p", "window")
RESERVED = ("pilot",)
ROOT_SEEDS = tuple(em.ROOT_SEEDS)
N = em.N                                             # 20
M = em.M                                             # 201
M_FULL = em.M_FULL                                   # 1601
IDX = em.IDX                                         # 0, 8, ..., 1600
FIRST = em.FIRST                                     # 2
T_PER = em.T_PER                                     # 199
ROWS_PER_EQ = em.ROWS_PER_EQ                         # 3980
CAP = em.DRAW_CAP                                    # 200
P_C = em.P                                           # 25.0
P_ORDER = 8
DATA_MODELS = list(em.DATA_MODELS)
BM_MODELS = list(em.BM_MODELS)
PILOT_D = {"p": [2, 4, 8, 16, 32, 64, 128, 256, 500],
           "window": [2, 4, 8, 16, 32, 62.5, 125, 250, 500, 1000]}

if (N != 20 or M != 201 or M_FULL != 1601 or T_PER != 199 or ROWS_PER_EQ != 3980 or CAP != 200
        or P_C != 25.0 or li.DRAW_CAP_FACTOR != 10):
    raise SystemExit("control constants differ from fd8-m201")

SCRIPT_FILES = {
    MODULE: "this module",
    "srcontrol/perturb_e_m201.py": "control generator path (constants, fd_target_m, "
                                   "estimator_record, stencil_rule), imported unchanged",
    "srcontrol/perturb_e_pilot.py": "fd_operator_u, fornberg_weights, stencil_start (order-8 "
                                    "operator), imported unchanged",
    "srcontrol/perturb_e_control.py": "paths, selection_check, imported unchanged",
    "srcontrol/perturb_e_pilot_r1.py": "imported by perturb_e_m201; not called",
    "srcontrol/perturb_d_axes_int.py": "template (perturb-d integrating axes); not imported",
    "srcontrol/perturb_d_screen.py": "helpers (manifests, provenance_record, group), imported unchanged",
    "srcontrol/perturb_c_level_int.py": "integrate (axis p draw stream, redraw rule), model_specs, "
                                        "verify_models_manifest; imported unchanged, N_C rebound "
                                        "to 20 in-process",
    "srcontrol/perturb_c_level.py": "MODELS_DATA, MODELS_BM, rel, write_json, imported unchanged",
    "srcontrol/perturb_c_pilot_int.py": "spectrum, quantile helpers, imported unchanged",
    "srcontrol/estimate.py": "_block, _unblock, unit_times (operator application)",
    "srcontrol/synth.py": "ModelSimulator, DRAW_CAP_FACTOR",
    "srcontrol/perturb_c_candidates_gate.py": "CandidateSimulator",
    "srcontrol/perturb_c_synth.py": "draw stream definition (data/models.json models); not imported",
    "srcontrol/perturb_c_bm_synth.py": "draw stream definition (BioModels models); not imported",
    "srcontrol/perturb_c_models_pin.py": "runs/perturb-c/models/ manifest check",
    "srcontrol/perturb_c_fit.py": "selected_pairs (selection check of written levels; no pysr)",
    "srcontrol/perturb_c_bm_fit.py": "selected_pairs (selection check of written levels; no pysr)",
    "srcontrol/fit.py": "select_equations (selection check); pysr imported only by fit.main, "
                        "not called",
}

_D8: np.ndarray | None = None


def d8() -> np.ndarray:
    global _D8
    if _D8 is None:
        _D8 = pp.fd_operator_u(P_ORDER, M)[0]
    return _D8


# ---------------------------------------------------------------------------------------------
# Helpers and script sha256
# ---------------------------------------------------------------------------------------------


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def dkey(d: float) -> str:
    return f"d{float(d):g}"


def script_sha256_map() -> dict:
    return {f: ps.sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}


def load_sim_modules() -> None:
    """Import the simulator modules (roadrunner)."""
    import srcontrol.perturb_c_candidates_gate  # noqa: F401
    import srcontrol.synth  # noqa: F401
    assert "pysr" not in sys.modules


def check_adopted() -> dict:
    doc = json.loads(ADOPTED.read_text())
    ctrl = [c for c in doc["controls"] if c["config_id"] == CONTROL_NAME]
    if len(ctrl) != 1:
        raise SystemExit(f"{ps.rel(ADOPTED)} does not list {CONTROL_NAME} once")
    c = ctrl[0]
    if (c["p"], c["M"], c["N"], float(c["P"]), c["rows_per_equation"]) != (P_ORDER, M, N, P_C,
                                                                          ROWS_PER_EQ):
        raise SystemExit(f"{ps.rel(ADOPTED)} {CONTROL_NAME} values differ from this module")
    return {"file": ps.rel(ADOPTED), "file_sha256": ps.sha256_file(ADOPTED),
            "config_id": CONTROL_NAME, "p": c["p"], "M": c["M"], "N": c["N"], "P": c["P"],
            "rows_per_equation": c["rows_per_equation"]}


def control_level() -> dict:
    return json.loads((CONTROL / "level.json").read_text())


def control_draw_record(level: dict, spec: dict, seed: int) -> tuple[list[int], int]:
    key = "samples" if ps.group(spec) == "data" else "samples_bm"
    pm = level[key][f"s{seed}"]["per_model"][spec["model_id"]]
    return [int(k) for k in pm["kept_draw_indices"]], int(pm["draws"])


def _reason(exc: Exception) -> str:
    return (str(exc).strip().splitlines() or ["(empty message)"])[0][:300]


# ---------------------------------------------------------------------------------------------
# Integration (roadrunner process)
# ---------------------------------------------------------------------------------------------


def integrate_p(spec: dict, d: float, seed: int) -> tuple[dict, np.ndarray, np.ndarray, list]:
    """Axis p: li.integrate unchanged (N_C = 20, the control generator's call), sampled at grid
    indices 0, 8, ..., 1600."""
    n_orig = li.N_C
    li.N_C = N
    try:
        rec, t, X, species = li.integrate(spec, "p", float(d), seed)
    finally:
        li.N_C = n_orig
    stop = float(spec["record"]["stop"])
    if t.size != M_FULL or not np.array_equal(t, np.linspace(0.0, stop, M_FULL)):
        raise SystemExit(f"{spec['model_id']}: grid differs from linspace(0, stop, 1601)")
    if rec["draw_cap"] != CAP:
        raise SystemExit(f"{spec['model_id']}: cap {rec['draw_cap']} differs from {CAP}")
    rec = dict(rec)
    rec["integration_grid"] = "numpy.linspace(0, stop, 1601)"
    return rec, t[IDX], np.ascontiguousarray(X[:, IDX, :]), species


def integrate_window(spec: dict, d: float, seed: int, level: dict) -> tuple[dict, np.ndarray,
                                                                          np.ndarray, list]:
    """Axis window: the control's kept draws integrated on numpy.linspace(0, stop/d, 1601),
    sampled at grid indices 0, 8, ..., 1600."""
    from srcontrol.perturb_c_candidates_gate import CandidateSimulator
    from srcontrol.synth import DRAW_CAP_FACTOR as SYNTH_CAP, ModelSimulator
    if SYNTH_CAP != li.DRAW_CAP_FACTOR:
        raise SystemExit("srcontrol.synth.DRAW_CAP_FACTOR differs from 10")
    d = float(d)
    if not d >= 1.0:
        raise ValueError("d >= 1 required")
    rec = spec["record"]
    sim = (ModelSimulator if spec["kind"] == "models_json" else CandidateSimulator)(rec)
    species = list(sim.species)
    if species != list(rec["dynamic_species"]):
        raise SystemExit(f"{spec['model_id']}: species differ from dynamic_species")
    S = len(species)
    stop_c = float(rec["stop"])
    stop = stop_c / d
    t_full = np.linspace(0.0, stop, M_FULL)     # at d = 1 equals linspace(0, stop, 1601) bitwise
    child = np.random.SeedSequence(seed).spawn(spec["spawn"])[spec["child_index"]]
    rng = np.random.default_rng(child)
    lo, hi = -P_C / 100.0, P_C / 100.0
    ctrl_kept, ctrl_draws = control_draw_record(level, spec, seed)
    slots: list = [None] * len(ctrl_kept)
    failed, rejected, reasons = [], [], {}
    for j in range(ctrl_draws):
        u = rng.uniform(lo, hi, size=S)
        if j not in ctrl_kept:
            rejected.append(j)
            continue
        try:
            slots[ctrl_kept.index(j)] = (j, sim.simulate(sim.base * (1.0 + u), t_full))
        except RuntimeError as exc:
            failed.append(j)
            reasons[_reason(exc)] = reasons.get(_reason(exc), 0) + 1
    draws = ctrl_draws
    for k in range(len(slots)):
        while slots[k] is None and draws < CAP:
            u = rng.uniform(lo, hi, size=S)
            j = draws
            draws += 1
            try:
                slots[k] = (j, sim.simulate(sim.base * (1.0 + u), t_full))
            except RuntimeError as exc:
                failed.append(j)
                reasons[_reason(exc)] = reasons.get(_reason(exc), 0) + 1
    filled = [s for s in slots if s is not None]
    X = np.array([s[1] for s in filled], dtype=float).reshape(len(filled), M_FULL, S)
    out = {"seed": {"root": seed, "entropy": child.entropy, "spawn_key": list(child.spawn_key),
                    "bit_generator": "PCG64", "spawn_count": spec["spawn"]},
           "control_rejected_draw_indices": rejected, "control_kept_draw_indices": ctrl_kept,
           "control_draws": ctrl_draws,
           "stop": stop, "stop_control": stop_c, "species": species,
           "species_units": ["amount" if a else "concentration" for a in sim.amount],
           "sbml_initial_values": sim.base.tolist(),
           "draws": draws, "failures": len(failed) + len(rejected),
           "failures_integrated_at_level": len(failed), "replicates": len(filled),
           "shortfall": N - len(filled), "draw_cap": CAP,
           "kept_draw_indices": [s[0] for s in filled],
           "failed_draw_indices": sorted(failed + rejected),
           "failure_reasons": reasons,
           "integration_grid": "numpy.linspace(0, stop/d, 1601)"}
    if spec["kind"] == "biomodels":
        out["removed_initial_assignments_in_memory"] = list(sim.removed_initial_assignments)
        out["sbml_path"], out["sbml_sha256"] = rec["sbml_path"], rec["sha256"]
    else:
        out["models_json_index"] = spec["child_index"]
    out["stratum"] = rec["stratum"]
    del sim
    return out, t_full[IDX], np.ascontiguousarray(X[:, IDX, :]), species


def integrate_axis(spec: dict, axis: str, d: float, seed: int, level: dict):
    if axis == "p":
        return integrate_p(spec, d, seed)
    return integrate_window(spec, d, seed, level)


def level_arrays(t201: np.ndarray, x201: np.ndarray) -> dict:
    """Order-8 target on the level's own 201 times (fd_target_m); rows t_2..t_200 retained."""
    r, m, s = x201.shape
    if m != M or t201.shape != (M,):
        raise SystemExit(f"grid has {m} times, expected {M}")
    y = em.fd_target_m(d8(), t201, x201) if r else np.empty((0, T_PER, s))
    return {"t": t201[FIRST:], "X": x201[:, FIRST:, :], "dXdt": y}


# ---------------------------------------------------------------------------------------------
# Level writer (fd8-m201 layout)
# ---------------------------------------------------------------------------------------------


def level_dir_for(axis: str, name: str) -> Path:
    if axis not in AXES:
        raise SystemExit(f"axis must be one of {AXES}")
    if not name or "/" in name or name in (".", ".."):
        raise SystemExit(f"invalid level name {name!r}")
    return AXES_ROOT / axis / name


def axis_values(axis: str, d: float) -> dict:
    d = float(d)
    if axis == "p":
        return {"d": d, "P": P_C / d, "scale": 1.0 / d, "window": "[0, stop]",
                "dt": "stop/200", "M": M, "N": N, "p": P_ORDER,
                "rule": ("P = 25/d: u ~ U(-0.25, 0.25) drawn as the control draws it, then u / d; "
                         "integrated on numpy.linspace(0, stop, 1601) and sampled at grid indices "
                         "0, 8, ..., 1600 as the control; failed draws replaced through the same "
                         "stream (cap 10 x N = 200 per model per sample)")}
    return {"d": d, "P": P_C, "scale": 1.0, "window": "[0, stop/d]", "dt": "stop/(200 d)",
            "M": M, "N": N, "p": P_ORDER,
            "rule": ("201 uniform times on [0, stop/d] (numpy.linspace(0, stop/d, 1601) at grid "
                     "indices 0, 8, ..., 1600, spacing stop/(200 d)); the control's kept draws "
                     "(fd8-m201 kept_draw_indices) integrated on that grid; a control-kept draw "
                     "that fails is replaced by the next draws after the control's last draw "
                     "(cap 10 x N = 200 per model per sample)")}


def estimator_for(axis: str, d: float) -> dict:
    est = dict(em.estimator_record(P_ORDER))
    if axis == "window":
        est["stencil_rule"] = est["stencil_rule"].replace(
            "h = stop/200", f"h = stop/(200 d), d = {float(d):g}")
        est["implementation"] = (
            "srcontrol.perturb_e_m201.fd_target_m(srcontrol.perturb_e_pilot.fd_operator_u(8, 201), "
            "t_201, X_201): Fornberg weights on the node offsets 0..8 in units of h, divided by "
            "du = 1/200; (D_u @ block(X_201)) / (t_200 - t_0) with t_200 - t_0 = stop/d; rows "
            "t_2..t_200 kept")
        est["grid"] = ("the level's own 201 times: numpy.linspace(0, stop/d, 1601) at grid indices "
                       "0, 8, ..., 1600; the row-set slice t_2..t_200 is applied to its output")
    return est


def estimator_call() -> str:
    return ("srcontrol.perturb_e_m201.fd_target_m(srcontrol.perturb_e_pilot.fd_operator_u(8, 201), "
            "t_201, X_201) on the level's own 201 times (operator on all 201 times; rows "
            "t_2..t_200 kept)")


def seed_record(spec: dict, seed, axis: str, d: float) -> dict:
    return {"root_seed": seed, "spawn_count": spec["spawn"], "child_index": spec["child_index"],
            "scale": 1.0 / float(d) if axis == "p" else 1.0, "d": float(d), "axis": axis,
            "pysr_random_state": None,
            "pysr_random_state_note": "no fit is run by the generator; each fit records its own"}


def generate_all(axis: str, d: float, specs: list[dict], clevel: dict) -> dict:
    """All (seed, model) arrays of a level in memory; refuses on a shortfall."""
    out = {}
    for seed in ROOT_SEEDS:
        for spec in specs:
            mid = spec["model_id"]
            ts = time.time()
            rec, t201, x201, species = integrate_axis(spec, axis, d, seed, clevel)
            if rec["replicates"] < N:
                raise SystemExit(f"{axis} d={d:g} s{seed} {mid} short of N = {N}: "
                                 f"draws {rec['draws']} failures {rec['failures']} replicates "
                                 f"{rec['replicates']}")
            out[(seed, mid)] = {"rec": rec, "species": species, "arr": level_arrays(t201, x201),
                                "wall_s": round(time.time() - ts, 3)}
            print(f"{axis} d={d:g} s{seed} {mid}: draws {rec['draws']} failures {rec['failures']} "
                  f"replicates {rec['replicates']}", flush=True)
    return out


def write_level(axis: str, d: float, name: str, command: str) -> Path:
    assert "pysr" not in sys.modules
    level_dir = level_dir_for(axis, name)
    if (level_dir / "level.json").exists():
        raise SystemExit(f"{ps.rel(level_dir)}/level.json exists; remove it to regenerate")
    for seed in ROOT_SEEDS:
        for grp in ("data", "data-bm"):
            if (level_dir / grp / f"s{seed}" / "meta.json").exists():
                raise SystemExit(f"{ps.rel(level_dir / grp / f's{seed}')}/meta.json exists")
    t0 = time.time()
    load_sim_modules()
    vm, mm = ps.manifests()
    adopted = check_adopted()
    hashes = script_sha256_map()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}", flush=True)
    clevel = control_level()
    specs = li.model_specs()
    if [s["model_id"] for s in specs] != DATA_MODELS + BM_MODELS:
        raise SystemExit("model order differs from perturb_c_level MODELS_DATA + MODELS_BM")
    gen = generate_all(axis, d, specs, clevel)
    est = estimator_for(axis, d)
    value = axis_values(axis, d)
    strata, _ = ps.model_tables()
    samples = {"data": {}, "data-bm": {}}
    models_public, eq_list, failures = [], [], []
    for seed in ROOT_SEEDS:
        recs = {"data": {}, "data-bm": {}}
        for spec in specs:
            mid, grp = spec["model_id"], ps.group(spec)
            out = level_dir / grp / f"s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            g = gen[(seed, mid)]
            c, rec, species = g["arr"], g["rec"], g["species"]
            np.savez(out / f"{mid}.npz", t=c["t"], X=c["X"], dXdt=c["dXdt"],
                     species=np.array(species, dtype=np.str_))
            with np.load(out / f"{mid}.npz") as z:
                check = {"shape": list(z["X"].shape),
                         "rows_per_equation": int(z["X"].shape[0] * z["X"].shape[1]),
                         "t_identical": bool(np.array_equal(z["t"], c["t"])),
                         "X_identical": bool(np.array_equal(z["X"], c["X"])),
                         "dXdt_identical": bool(np.array_equal(z["dXdt"], c["dXdt"])),
                         "species_identical": [str(s) for s in z["species"]] == species,
                         "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(z["dXdt"]))),
                         "dXdt_max_abs": float(np.nanmax(np.abs(z["dXdt"])))}
            if not (check["t_identical"] and check["X_identical"] and check["dXdt_identical"]
                    and check["species_identical"] and check["dXdt_nonfinite_entries"] == 0
                    and check["shape"] == [N, T_PER, len(species)]
                    and check["rows_per_equation"] == ROWS_PER_EQ):
                raise SystemExit(f"{ps.rel(out)}/{mid}: write check failed {check}")
            r = dict(rec)
            r.update({"model_id": mid, "subdir": grp, "kind": spec["kind"],
                      "draw_stream": seed_record(spec, seed, axis, d),
                      "within_draw_cap": rec["draws"] <= CAP,
                      "replicates_used": int(rec["replicates"]),
                      "t_end_window": float(c["t"][-1]), "check": check,
                      "derivation": (f"integrated on {rec['integration_grid']}; times at grid "
                                     "indices 0, 8, ..., 1600 (201 times); order-8 finite "
                                     "difference (srcontrol.perturb_e_m201.fd_target_m) on that "
                                     "201-point grid (stencils on t_0..t_200); retained rows 2, "
                                     "..., 200"),
                      "wall_s": g["wall_s"]})
            if spec["kind"] == "biomodels":
                r["candidates_gate_order_index"] = spec["child_index"] - li.BM_BASE
            recs[grp][mid] = r
            if rec["failures"]:
                failures.append({"seed": seed, "model_id": mid, "draws": rec["draws"],
                                 "failures": rec["failures"],
                                 "failures_integrated_at_level":
                                     rec["failures_integrated_at_level"],
                                 "replicates": rec["replicates"],
                                 "failed_draw_indices": rec["failed_draw_indices"],
                                 "failure_reasons": rec["failure_reasons"]})
            if seed == ROOT_SEEDS[0]:
                models_public.append({"model_id": mid, "stratum": strata.get(mid, "BioModels"),
                                      "dynamic_species": species, "equations": len(species),
                                      "group": grp})
                eq_list += [f"{mid}:{s}" for s in species]
        for grp, mids in (("data", DATA_MODELS), ("data-bm", BM_MODELS)):
            out = level_dir / grp / f"s{seed}"
            ctrl_sample = CONTROL / grp / f"s{seed}"
            meta = {
                "command": command, "seed": seed,
                "P": value["P"], "N": N, "M": T_PER, "M_source_grid": M, "d": float(d),
                "scale": value["scale"], **ps.provenance_record(vm, mm), "config_id": name,
                "window": {"rule": (f"{value['window']}; 201 times at grid indices 0, 8, ..., 1600 "
                                    f"of {'numpy.linspace(0, stop, 1601)' if axis == 'p' else 'numpy.linspace(0, stop/d, 1601)'}"),
                           "full_grid_indices": "0, 8, ..., 1600"},
                "row_set": {"name": em.ROW_SET_NAME,
                            "rule": ("201-point grid time indices 2, ..., 200 (t_0 and t_1 "
                                     "dropped, as the control); stencils on all 201 times"),
                            "slice": {"t": "t_201[2:]", "X": "X_201[:, 2:]",
                                      "dXdt": "dXdt_201[:, 2:]"},
                            "full_grid_indices": "16, 24, ..., 1600",
                            "times_per_replicate": T_PER, "rows_per_equation": ROWS_PER_EQ},
                "estimator": {**est, "call": estimator_call()},
                "roadrunner_version": sys.modules["roadrunner"].__version__,
                "numpy_version": np.__version__, "seed_derivation": ps.SEED_DERIVATION,
                "protocol": {
                    "initial_conditions": ("SBML initial value * (1 + u / d), u ~ U(-0.25, 0.25) "
                                           "per species per draw" if axis == "p" else
                                           "SBML initial value * (1 + u), u ~ U(-0.25, 0.25) per "
                                           "species per draw; the control's kept draws"),
                    "times": value["rule"],
                    "replicates": f"{N} kept draws",
                    "draw_cap": f"10 x N = {CAP} draws per model per sample",
                    "failure": ("any RuntimeError (CVODE error) from simulate is a failed draw, "
                                "replaced by the next draw of the same stream"),
                    "targets": ("fd8 (order-8 Fornberg finite difference) from the level's own 201 "
                                "times only (stencils on t_0..t_200), rows t_2..t_200 retained; "
                                "roadrunner rates not computed")},
                "sha256": hashes,
                "npz_fields": {"t": f"({T_PER},)", "X": f"(R, {T_PER}, S)",
                               "dXdt": f"(R, {T_PER}, S)", "species": "(S,)"},
                "axis": axis, "level_name": name, "value": value,
                "reference_control_sample": ps.rel(ctrl_sample),
                "reference_control_meta_sha256": ps.sha256_file(ctrl_sample / "meta.json"),
                "reference_note": f"adopted control {CONTROL_NAME} ({ps.rel(ADOPTED)})",
                "model_ids": list(mids), "models": {mid: recs[grp][mid] for mid in mids}}
            ps.write_json(out / "meta.json", meta)
            samples[grp][f"s{seed}"] = {
                "path": ps.rel(out), "seed": seed,
                "per_model": {mid: {k: recs[grp][mid][k] for k in (
                    "draws", "failures", "replicates", "kept_draw_indices",
                    "failed_draw_indices")} for mid in mids}}
    sel = pc.selection_check(level_dir, eq_list)
    if not sel["ok"] or len(eq_list) != 37:
        raise SystemExit(f"{ps.rel(level_dir)}: selection check failed")
    level = {
        "axis": axis, "level_name": name, "config_id": name,
        "value": value, "control_value": axis_values(axis, 1.0), "control": CONTROL_NAME,
        "control_dir": ps.rel(CONTROL), "control_adopted": adopted,
        "control_note": (f"level of axis {axis} relative to the adopted control {CONTROL_NAME}; "
                         "changes exactly one property of the control"),
        "P": value["P"], "d": float(d), "scale": value["scale"], "N": N, "M": M,
        "window": value["window"], "window_full": axis == "p" or float(d) == 1.0,
        "full_grid_indices": [int(i) for i in em.RETAINED],
        "full_grid_indices_rule": ("retained rows at grid indices 16, 24, ..., 1600 of the level's "
                                   "own 1601-point integration grid"),
        "row_set": {"name": em.ROW_SET_NAME, "rule": em.ROW_SET_RULE},
        "times_per_replicate": T_PER, "rows_per_equation": ROWS_PER_EQ,
        "estimator": est,
        "model_list": DATA_MODELS + BM_MODELS, "models": models_public,
        "equations": len(eq_list), "equation_list": eq_list,
        "root_seeds": list(ROOT_SEEDS),
        "seed_record": {s["model_id"]: seed_record(s, list(ROOT_SEEDS), axis, d) for s in specs},
        "random_seeds": {"root_seeds": list(ROOT_SEEDS), "seed_derivation": ps.SEED_DERIVATION,
                         "draw_stream_children": {s["model_id"]: {"spawn_count": s["spawn"],
                                                                  "child_index": s["child_index"]}
                                                  for s in specs},
                         "kept_draw_indices": {f"s{seed}": {mid: list(gen[(seed, mid)]["rec"]
                                                                      ["kept_draw_indices"])
                                                            for mid in DATA_MODELS + BM_MODELS}
                                               for seed in ROOT_SEEDS},
                         "scale": value["scale"], "noise_seeds": "none (noise-free samples)",
                         "pysr_random_state": None},
        "samples": samples["data"], "samples_bm": samples["data-bm"],
        "samples_note": ("samples: the data/models.json models (srcontrol.perturb_c_fit); "
                         "samples_bm: BIOMD0000001047, BIOMD0000000900 "
                         "(srcontrol.perturb_c_bm_fit); per_model draws = draws consumed, "
                         "failures = failed or unused draws, kept_draw_indices in replicate order"),
        "models_with_failures": failures, "selection_check": sel,
        **ps.provenance_record(vm, mm), "sha256": hashes,
        "command": command, "wall_s": round(time.time() - t0, 2)}
    ps.write_json(level_dir / "level.json", level)
    mm_after = li.verify_models_manifest()
    if mm_after["exit_code"] != 0 or mm_after["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("models manifest changed or failed during generation")
    if script_sha256_map() != hashes:
        raise SystemExit("a module sha256 changed during generation")
    print(f"wrote {ps.rel(level_dir / 'level.json')} ({ps.dir_bytes(level_dir)} bytes)", flush=True)
    return level_dir


# ---------------------------------------------------------------------------------------------
# Pilot (data-only)
# ---------------------------------------------------------------------------------------------


def stats_from(Xs: np.ndarray) -> dict:
    """Excursion per species and design spectrum from retained X (R, 199, S)."""
    exc = [float(np.median(Xs[..., k].max(axis=1) - Xs[..., k].min(axis=1)))
           for k in range(Xs.shape[-1])]
    return {"excursion": exc, "design": pi.spectrum(Xs.reshape(-1, Xs.shape[-1]))}


def control_stats() -> dict:
    out = {}
    for spec in li.model_specs():
        grp = ps.group(spec)
        for seed in ROOT_SEEDS:
            with np.load(CONTROL / grp / f"s{seed}" / f"{spec['model_id']}.npz") as z:
                out[(seed, spec["model_id"])] = stats_from(np.asarray(z["X"]))
    return out


def pilot_task(axis: str, d: float, seed: int, clevel: dict) -> dict:
    """One (axis, d, seed): every model through the level generator's own code path, in memory."""
    out = {}
    for spec in li.model_specs():
        rec, t201, x201, species = integrate_axis(spec, axis, d, seed, clevel)
        entry = {k: rec[k] for k in ("draws", "failures", "failures_integrated_at_level",
                                     "replicates", "shortfall", "draw_cap", "kept_draw_indices",
                                     "failed_draw_indices", "control_rejected_draw_indices",
                                     "failure_reasons", "stop", "seed")}
        entry["species"] = species
        entry["t_end_window"] = float(t201[-1])
        entry["rows_per_equation"] = int(x201.shape[0] * T_PER)
        entry["cap_reached"] = bool(rec["draws"] >= rec["draw_cap"] and x201.shape[0] < N)
        if x201.shape[0] == 0:
            entry.update({"excursion": None, "design": None, "nonfinite_dXdt": 0})
        else:
            c = level_arrays(t201, x201)
            entry["nonfinite_dXdt"] = int(np.sum(~np.isfinite(c["dXdt"])))
            entry.update(stats_from(c["X"]))
        out[spec["model_id"]] = entry
        del x201
    return out


def summarize(per_seed: dict, ctrl: dict) -> dict:
    exc_ratio, smin_ratio, conds, rank_def, rows = [], [], [], [], []
    draws = failures = fail_level = shortfall = 0
    per_model, cap_hit, formed, with_fail = {}, [], True, []
    for seed, models in per_seed.items():
        for mid, e in models.items():
            c = ctrl[(seed, mid)]
            pm = per_model.setdefault(mid, {"draws": 0, "failures": 0, "failures_level": 0,
                                            "per_sample": {}, "excursion_ratio": [],
                                            "sigma_min_ratio": [], "rank_short": [],
                                            "condition_number": []})
            draws += e["draws"]
            failures += e["failures"]
            fail_level += e["failures_integrated_at_level"]
            shortfall += e["shortfall"]
            rows.append(e["rows_per_equation"])
            pm["draws"] += e["draws"]
            pm["failures"] += e["failures"]
            pm["failures_level"] += e["failures_integrated_at_level"]
            pm["per_sample"][f"s{seed}"] = {"draws": e["draws"], "failures": e["failures"],
                                            "failures_integrated_at_level":
                                                e["failures_integrated_at_level"],
                                            "replicates": e["replicates"]}
            if e["failures"]:
                with_fail.append({"seed": seed, "model_id": mid, "draws": e["draws"],
                                  "failures": e["failures"],
                                  "failures_integrated_at_level": e["failures_integrated_at_level"],
                                  "replicates": e["replicates"]})
            if e["cap_reached"]:
                cap_hit.append(f"s{seed} {mid}")
            if e["shortfall"]:
                formed = False
            if e["design"] is None:
                continue
            for k, v in enumerate(e["excursion"]):
                q = pi._ratio(v, c["excursion"][k])
                exc_ratio.append(q)
                pm["excursion_ratio"].append(q)
            dsg = e["design"]
            if dsg["cols_short_of_full_rank"] > 0:
                rank_def.append(f"s{seed} {mid} ({dsg['numerical_rank']}/{dsg['n_cols']})")
            sr = pi._ratio(dsg["sigma_min"], c["design"]["sigma_min"])
            smin_ratio.append(sr)
            conds.append(dsg["condition_number"])
            pm["sigma_min_ratio"].append(sr)
            pm["rank_short"].append(dsg["cols_short_of_full_rank"])
            pm["condition_number"].append(dsg["condition_number"])
    return {
        "formed_with_N_replicates": formed, "cap_reached": cap_hit,
        "excursion_ratio_to_control": pi._q(exc_ratio),
        "design_sigma_min_ratio_to_control": pi._q(smin_ratio),
        "design_condition_number": pi._q(conds), "design_rank_deficient": rank_def,
        "draws": draws, "failures": failures, "failures_integrated_at_level": fail_level,
        "shortfall_total": shortfall, "rows_per_equation": pi._q(rows),
        "models_with_failures": with_fail,
        "per_model": {mid: {"draws": pm["draws"], "failures": pm["failures"],
                            "failures_integrated_at_level": pm["failures_level"],
                            "replicates": [v["replicates"] for v in pm["per_sample"].values()],
                            "per_sample": pm["per_sample"],
                            "excursion_ratio_median": pi._q(pm["excursion_ratio"])["median"],
                            "excursion_ratio_min": pi._q(pm["excursion_ratio"])["min"],
                            "sigma_min_ratio_median": pi._q(pm["sigma_min_ratio"])["median"],
                            "sigma_min_ratio_min": pi._q(pm["sigma_min_ratio"])["min"],
                            "rank_short_max": max(pm["rank_short"]) if pm["rank_short"] else None,
                            "condition_number_median": pi._q(pm["condition_number"])["median"]}
                      for mid, pm in per_model.items()}}


def _f(v, fmt="{:.3g}"):
    return "n/a" if v is None else fmt.format(v)


def markdown(doc: dict) -> str:
    axis = doc["axis"]
    L = [f"# Axis {axis} pilot", "",
         f"Written {doc['written_at']} by `{doc['command']}`. Data-only: no "
         "deposited_rhs, target error, L_dep or recovery count was read or computed. No level "
         "directory was written; samples were generated in memory by the level generator's own "
         "code path (`srcontrol.perturb_e_axes_int`).", "",
         f"Control reference: `{doc['control_dir']}` stored arrays (3 samples x 10 models, rows "
         f"t_2..t_200). Axis rule: {doc['axis_rule']}", "",
         f"Data provenance: data/verify_manifest.py exit {doc['verify_manifest_exit_code']}, "
         f"manifest_hash `{doc['manifest_hash']}`; runs/perturb-c/models/ manifest "
         f"`{doc['models_manifest_hash']}`. Random seeds: root seeds {doc['root_seeds']}; no noise "
         f"seed. Wall time {doc['wall_time_s']:.0f} s.", "",
         "## Per-value summary (3 samples; excursion ratio over 111 (sample, species) pairs; design "
         "over 30 (sample, model) pairs)", "",
         "| d | P or window | excursion ratio median [q25, q75], min | sigma_min ratio median, min "
         "| cond median, max | rank-deficient | draws / failures (at level) / shortfall | rows/eq "
         "min | cap reached |", "|---|---|---|---|---|---|---|---|---|"]
    for dk, s in doc["summary"].items():
        x, sm, c = (s["excursion_ratio_to_control"], s["design_sigma_min_ratio_to_control"],
                    s["design_condition_number"])
        lab = (f"P = {doc['levels'][dk]['P']:.4g}" if axis == "p"
               else f"[0, stop/{doc['levels'][dk]['d']:g}]")
        L.append(f"| {dk} | {lab} | {_f(x['median'])} [{_f(x['q25'])}, {_f(x['q75'])}], "
                 f"{_f(x['min'])} | {_f(sm['median'])}, {_f(sm['min'])} | {_f(c['median'])}, "
                 f"{_f(c['max'])} | {len(s['design_rank_deficient'])} | {s['draws']} / "
                 f"{s['failures']} ({s['failures_integrated_at_level']}) / {s['shortfall_total']} | "
                 f"{_f(s['rows_per_equation']['min'], '{:.0f}')} | "
                 f"{len(s['cap_reached'])} |")
    L += ["", "Failures column: all failed or unused draws; in parentheses the draws that failed to "
          "integrate at the level (axis window: the remainder are draws the control rejected, "
          "drawn but not integrated).", ""]
    mids = list(next(iter(doc["summary"].values()))["per_model"].keys())
    for title, key in (("median excursion ratio", "excursion_ratio_median"),
                       ("median sigma_min ratio", "sigma_min_ratio_median")):
        L += [f"## Per-model {title} by d", "", "| model | " + " | ".join(doc["summary"]) + " |",
              "|---|" + "---|" * len(doc["summary"])]
        for mid in mids:
            L.append(f"| {mid} | " + " | ".join(_f(s["per_model"][mid][key])
                                                for s in doc["summary"].values()) + " |")
        L.append("")
    L += ["## Per-model failures (at level) and replicates (3 samples) by d", "",
          "| model | " + " | ".join(doc["summary"]) + " |", "|---|" + "---|" * len(doc["summary"])]
    for mid in mids:
        L.append(f"| {mid} | " + " | ".join(
            f"{s['per_model'][mid]['failures']} ({s['per_model'][mid]['failures_integrated_at_level']})"
            f" r{s['per_model'][mid]['replicates']}" for s in doc["summary"].values()) + " |")
    L += ["", "## Models with failures (draws / failures (at level) / replicates)", ""]
    for dk, s in doc["summary"].items():
        items = [f"s{f['seed']} {f['model_id']} {f['draws']} / {f['failures']} "
                 f"({f['failures_integrated_at_level']}) / {f['replicates']}"
                 for f in s["models_with_failures"]]
        L.append(f"- {dk}: " + ("; ".join(items) if items else "none"))
    L += ["", "## Statements", ""] + [f"- {x}" for x in doc["statements"]]
    return "\n".join(L) + "\n"


def pilot(axis: str, command: str) -> None:
    assert "pysr" not in sys.modules
    t0 = time.time()
    out_dir = AXES_ROOT / axis / "pilot"
    load_sim_modules()
    vm, mm = ps.manifests()
    adopted = check_adopted()
    hashes = script_sha256_map()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}", flush=True)
    ds = [float(d) for d in PILOT_D[axis]]
    ctrl = control_stats()
    clevel = control_level()
    per_d = {}
    for d in ds:
        td = time.time()
        for seed in ROOT_SEEDS:
            per_d.setdefault(dkey(d), {})[seed] = pilot_task(axis, d, seed, clevel)
        fails = {f"s{sd}": {mid: [e["draws"], e["failures"], e["replicates"]]
                            for mid, e in m.items() if e["failures"]}
                 for sd, m in per_d[dkey(d)].items()}
        print(f"{axis} {dkey(d)}: {round(time.time() - td, 1)} s; models with failures "
              f"[draws, failures, replicates] {fails}", flush=True)
    summary = {dk: summarize(v, ctrl) for dk, v in per_d.items()}
    mm_after = li.verify_models_manifest()
    if mm_after["manifest_hash"] != mm["manifest_hash"] or mm_after["exit_code"] != 0:
        raise SystemExit("models manifest changed during the pilot")
    if script_sha256_map() != hashes:
        raise SystemExit("a source file changed during the pilot")
    statements = []
    for dk, s in summary.items():
        statements.append(
            f"{dk}: formed with N = {N} replicates at every sample and model: "
            f"{s['formed_with_N_replicates']}; redraw cap ({CAP}) reached at: "
            f"{s['cap_reached'] or 'none'}; draws {s['draws']}, failures {s['failures']} "
            f"(at level {s['failures_integrated_at_level']}), shortfall {s['shortfall_total']}; "
            f"excursion ratio median {_f(s['excursion_ratio_to_control']['median'])}, min "
            f"{_f(s['excursion_ratio_to_control']['min'])}; sigma_min ratio median "
            f"{_f(s['design_sigma_min_ratio_to_control']['median'])}, min "
            f"{_f(s['design_sigma_min_ratio_to_control']['min'])}; condition number median "
            f"{_f(s['design_condition_number']['median'])}, max "
            f"{_f(s['design_condition_number']['max'])}; rank-deficient designs "
            f"{len(s['design_rank_deficient'])}.")
    nonfinite = sum(e["nonfinite_dXdt"] for v in per_d.values() for m in v.values()
                    for e in m.values())
    statements.append(f"Non-finite target entries over all values and samples: {nonfinite}.")
    doc = {"axis": axis, "written_at": now_utc(),
           "command": command, "axis_rule": axis_values(axis, 1)["rule"], "control": CONTROL_NAME,
           "control_dir": ps.rel(CONTROL), "control_adopted": adopted,
           "control_level_json_sha256": ps.sha256_file(CONTROL / "level.json"),
           "pilot_values": ds, "levels": {dkey(d): axis_values(axis, d) for d in ds},
           "estimator": {**estimator_for(axis, 1.0), "call": estimator_call()},
           **ps.provenance_record(vm, mm), "models_manifest_hash": mm_after["manifest_hash"],
           "root_seeds": list(ROOT_SEEDS), "noise_seeds": "none (noise-free samples)",
           "draw_stream": {s["model_id"]: {"spawn_count": s["spawn"],
                                           "child_index": s["child_index"]}
                           for s in li.model_specs()},
           "seed_derivation": ps.SEED_DERIVATION,
           "roadrunner_version": sys.modules["roadrunner"].__version__,
           "numpy_version": np.__version__,
           "sha256": hashes,
           "data_only": "no deposited_rhs, target error, L_dep or recovery count "
                        "read or computed",
           "definitions": {
               "excursion": "per species, median over replicates of max - min of X over the 199 "
                            "retained times t_2..t_200; ratio to the control sample of the same "
                            "seed",
               "design": "degree-2 monomials of the model's dynamic species on the retained rows "
                         "(N x 199), columns scaled to unit 2-norm; numerical rank at tol = "
                         "max(n_rows, n_cols) * eps_machine * sigma_max; sigma_min ratio to the "
                         "control sample of the same seed",
               "failures": "failed or unused draws; failures_integrated_at_level counts draws "
                           "that raised a CVODE error at the level (axis window: the remainder "
                           "are draws the control rejected, drawn but not integrated)",
               "nonfinite_dXdt": "non-finite entries of the order-8 target on rows t_2..t_200"},
           "summary": summary, "statements": statements,
           "per_value": {dk: {f"s{sd}": m for sd, m in v.items()} for dk, v in per_d.items()},
           "wall_time_s": time.time() - t0}
    ps.write_json(out_dir / "pilot.json", doc)
    (out_dir / "pilot.md").write_text(markdown(doc))
    print(f"wrote {ps.rel(out_dir / 'pilot.json')} and pilot.md ({doc['wall_time_s']:.0f} s)",
          flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_e_axes_int", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--axis", required=True, choices=AXES)
    g.add_argument("--d", type=float, required=True)
    g.add_argument("--level", required=True)
    s = sub.add_parser("pilot")
    s.add_argument("--axis", required=True, choices=AXES)
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_e_axes_int"]
                       + list(sys.argv[1:] if argv is None else argv))
    if args.cmd == "generate":
        if args.d < 1:
            ap.error("--d must be >= 1")
        if args.level in RESERVED:
            ap.error(f"level names {RESERVED} are reserved")
        write_level(args.axis, args.d, args.level, command)
    else:
        pilot(args.axis, command)
    assert "pysr" not in sys.modules
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
