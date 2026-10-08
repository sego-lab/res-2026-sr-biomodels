"""perturb-d integrating axes p and window on the control m101-n40.

    .venv/bin/python -m srcontrol.perturb_d_axes_int generate --axis <p|window> --d <d> --level <name>
        # writes runs/perturb-d/axes/<axis>/<name>/{data,data-bm}/s<seed>/<model_id>.npz, meta.json
        # and <name>/level.json (roadrunner process; refuses if level.json exists)
    .venv/bin/python -m srcontrol.perturb_d_axes_int pilot --axis <p|window> [--workers K]
        # data-only pilot; writes runs/perturb-d/axes/<axis>/pilot/pilot.json and pilot.md

Control (runs/perturb-d/early/m101-n40, recorded in runs/perturb-d/control/adopted.json): 101 times
t_0..t_100 = i * dt_c of numpy.linspace(0, stop, 1601) (dt_c = stop / 1600), N = 40 replicates per
model, P = 25, dXdt = srcontrol.perturb_c_level.central_h1 on the 101-point grid (central difference
at h = dt_c, one-sided second-order ends), retained rows 1..100 (t_0 dropped), 4000 rows per
equation. Generator: srcontrol/perturb_d_early.py.

Axes (each level changes exactly one property of the control):

  p       P = 25/d. Draw u = rng.uniform(-0.25, 0.25, size=S) as the control draws it, then u / d.
          Integrated on numpy.linspace(0, stop, 1601) and truncated to the first 101 times, exactly
          as the control: srcontrol.perturb_c_level_int.integrate(spec, "p", d, seed) imported
          unchanged with its N_C rebound to 40 in this process only. A draw whose simulate raises
          RuntimeError is replaced by the next draw of the same stream, capped at 10 x N = 400.
  window  101 uniform times t_i = i * (dt_c / d), i = 0..100, window [0, 100 dt_c / d]. Replicate r
          uses the initial condition of the control's r-th kept draw (kept_draw_indices of the
          control level.json); draws the control rejected are drawn from the stream and not
          integrated. A control-kept draw that fails on the window is recorded as a failure and its
          slot is filled by the next draws of the stream after the control's last draw, in slot
          order, capped at 10 x N draws in total. dXdt is central_h1 on the level's own 101 times
          (h = dt_c / d); retained rows 1..100.

Draw streams (unchanged): data/models.json models SeedSequence(seed).spawn(20) child i; BioModels
models SeedSequence(seed).spawn(27) child 20 + i (candidates_gate.json order). Each RoadRunner
object stays alive while its integrator is used (roadrunner segfaults if an integrator is used after its
RoadRunner object is freed). No target is built from a finer grid; no deposited equation, target
error, L_dep or recovery count is read. Never imports pysr.

Pilot statistics per candidate d and root seed (data-only): draws, failures, replicates, failures
integrated at the level, rows per equation, cap reached, per-species median over replicates of the
state excursion (max - min over the retained times) and its ratio to the control sample of the same
seed, degree-2 monomial design on the retained rows with columns scaled to unit 2-norm (numerical
rank, sigma_min, ratio to the control, condition number).

Data provenance: data/verify_manifest.py exit 0 and manifest hash and the runs/perturb-c/models/
manifest hash in every stored file. Random seeds: root seeds 80007-80009 and each model's child
record, no noise seed. Script sha256 of this module and every reused module in every stored file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

import srcontrol.perturb_d_screen as ps            # imports perturb_c_level (asserts no roadrunner)
import srcontrol.perturb_c_pilot_int as pi         # spectrum, _q, _ratio (imports perturb_c_level_int)

lv, li = ps.lv, ps.li
assert "pysr" not in sys.modules

MODULE = "srcontrol/perturb_d_axes_int.py"
AXES_ROOT = ps.RUNS_D / "axes"
EARLY = ps.RUNS_D / "early" / "m101-n40"
AXES = ("p", "window")
ROOT_SEEDS = ps.ROOT_SEEDS
M = 101
N = 40
CAP = li.DRAW_CAP_FACTOR * N
P_C = 25.0
ROWS_PER_EQ = N * (M - 1)
DATA_MODELS = list(lv.MODELS_DATA)
BM_MODELS = list(lv.MODELS_BM)
PILOT_D = {"p": [2, 4, 8, 16, 32, 64, 128, 256, 500], "window": [2, 4, 8, 16, 32, 62.5]}

SCRIPT_FILES = {
    MODULE: "this module",
    "srcontrol/perturb_d_early.py": "control generator (reference for the control path; not imported)",
    "srcontrol/perturb_d_screen.py": "helpers (manifests, provenance_record, group), imported unchanged",
    "srcontrol/perturb_c_level_int.py": "integrate (axis p draw stream, redraw rule), model_specs, "
                                        "imported unchanged, N_C rebound in-process",
    "srcontrol/perturb_c_level.py": "central_h1 (estimator call), imported unchanged",
    "srcontrol/perturb_c_pilot_int.py": "spectrum, quantile helpers, imported unchanged",
    "srcontrol/estimate.py": "estimator module",
    "srcontrol/synth.py": "ModelSimulator",
    "srcontrol/perturb_c_candidates_gate.py": "CandidateSimulator",
    "srcontrol/perturb_c_synth.py": "draw stream (data/models.json models)",
    "srcontrol/perturb_c_bm_synth.py": "draw stream (BioModels models)",
    "srcontrol/perturb_c_models_pin.py": "runs/perturb-c/models/ manifest check",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def script_sha256_map() -> dict:
    return {f: ps.sha256_file(ps.REPO_ROOT / f) for f in SCRIPT_FILES}


# ---------------------------------------------------------------------------------------------
# Control record and integration (roadrunner process)
# ---------------------------------------------------------------------------------------------


def control_level() -> dict:
    return json.loads((EARLY / "level.json").read_text())


def control_draw_record(level: dict, spec: dict, seed: int) -> tuple[list[int], int]:
    key = "samples" if ps.group(spec) == "data" else "samples_bm"
    pm = level[key][f"s{seed}"]["per_model"][spec["model_id"]]
    return list(pm["kept_draw_indices"]), int(pm["draws"])


def _reason(exc: Exception) -> str:
    return (str(exc).strip().splitlines() or ["(empty message)"])[0][:300]


def integrate_p(spec: dict, d: float, seed: int) -> tuple[dict, np.ndarray, np.ndarray, list]:
    """Axis p: li.integrate unchanged (N_C = 40), truncated to the first 101 grid times."""
    n_orig = li.N_C
    li.N_C = N
    try:
        rec, t, X, species = li.integrate(spec, "p", float(d), seed)
    finally:
        li.N_C = n_orig
    if t.size != ps.M_FULL or rec["draw_cap"] != CAP:
        raise SystemExit(f"{spec['model_id']}: grid {t.size} or cap {rec['draw_cap']} unexpected")
    rec["control_rejected_draw_indices"] = []
    return rec, t[:M], X[:, :M, :], species


def integrate_window(spec: dict, d: float, seed: int, level: dict) -> tuple[dict, np.ndarray,
                                                                          np.ndarray, list]:
    from srcontrol.perturb_c_candidates_gate import CandidateSimulator
    from srcontrol.synth import DRAW_CAP_FACTOR as SYNTH_CAP, ModelSimulator
    if SYNTH_CAP != li.DRAW_CAP_FACTOR:
        raise SystemExit("srcontrol.synth.DRAW_CAP_FACTOR differs from 10")
    d = float(d)
    rec = spec["record"]
    sim = (ModelSimulator if spec["kind"] == "models_json" else CandidateSimulator)(rec)
    species = list(sim.species)
    if species != list(rec["dynamic_species"]):
        raise SystemExit(f"{spec['model_id']}: species differ from dynamic_species")
    S = len(species)
    dt_c = float(rec["stop"]) / (ps.M_FULL - 1)
    t = np.arange(M) * (dt_c / d)            # at d = 1 equals linspace(0, stop, 1601)[:101] bitwise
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
            slots[ctrl_kept.index(j)] = (j, sim.simulate(sim.base * (1.0 + u), t))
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
                slots[k] = (j, sim.simulate(sim.base * (1.0 + u), t))
            except RuntimeError as exc:
                failed.append(j)
                reasons[_reason(exc)] = reasons.get(_reason(exc), 0) + 1
    filled = [s for s in slots if s is not None]
    X = np.array([s[1] for s in filled], dtype=float).reshape(len(filled), M, S)
    out = {"seed": {"root": seed, "entropy": child.entropy, "spawn_key": list(child.spawn_key),
                    "bit_generator": "PCG64", "spawn_count": spec["spawn"]},
           "stop": float(t[-1]), "stop_control_window": 100 * dt_c, "species": species,
           "draws": draws, "failures": len(failed) + len(rejected),
           "failures_integrated_at_level": len(failed), "replicates": len(filled),
           "shortfall": N - len(filled), "draw_cap": CAP,
           "kept_draw_indices": [s[0] for s in filled],
           "failed_draw_indices": sorted(failed + rejected),
           "control_rejected_draw_indices": rejected, "control_kept_draw_indices": ctrl_kept,
           "failure_reasons": reasons, "stratum": rec["stratum"]}
    del sim
    return out, t, X, species


def integrate_axis(spec: dict, axis: str, d: float, seed: int, level: dict):
    if axis == "p":
        return integrate_p(spec, d, seed)
    return integrate_window(spec, d, seed, level)


def retained(t: np.ndarray, X: np.ndarray) -> dict:
    """dXdt = central_h1 on the level's own 101 times; retained rows 1..100."""
    dx = lv.central_h1(t, X) if X.shape[0] else np.empty_like(X)
    return {"t": t[1:], "X": X[:, 1:, :], "dXdt": dx[:, 1:, :]}


# ---------------------------------------------------------------------------------------------
# Level writer
# ---------------------------------------------------------------------------------------------


def level_dir_for(axis: str, name: str) -> Path:
    if axis not in AXES:
        raise SystemExit(f"axis must be one of {AXES}")
    if not name or "/" in name or name in (".", "..", "pilot"):
        raise SystemExit(f"invalid level name {name!r}")
    return AXES_ROOT / axis / name


def axis_values(axis: str, d: float) -> dict:
    if axis == "p":
        return {"d": d, "P": P_C / d, "window": "[0, 100 dt_c]", "dt": "dt_c",
                "rule": "u ~ U(-0.25, 0.25) as the control draws it, then u / d; times as the "
                        "control"}
    return {"d": d, "P": P_C, "window": "[0, 100 dt_c / d]", "dt": "dt_c / d",
            "rule": "101 uniform times t_i = i dt_c / d; the control's kept draws"}


def write_level(axis: str, d: float, name: str, command: str) -> Path:
    level_dir = level_dir_for(axis, name)
    if (level_dir / "level.json").exists():
        raise SystemExit(f"{ps.rel(level_dir)}/level.json exists; remove it to regenerate")
    vm, mm = ps.manifests()
    hashes = script_sha256_map()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}", flush=True)
    clevel = control_level()
    specs = li.model_specs()
    samples = {"data": {}, "data-bm": {}}
    models_public, eq_list, failures = [], [], []
    t0 = time.time()
    for seed in ROOT_SEEDS:
        recs = {"data": {}, "data-bm": {}}
        for grp in ("data", "data-bm"):
            out = level_dir / grp / f"s{seed}"
            if (out / "meta.json").exists():
                raise SystemExit(f"{ps.rel(out)}/meta.json exists")
            out.mkdir(parents=True, exist_ok=True)
        for spec in specs:
            mid, grp = spec["model_id"], ps.group(spec)
            out = level_dir / grp / f"s{seed}"
            rec, t, X, species = integrate_axis(spec, axis, d, seed, clevel)
            if rec["replicates"] < N:
                raise SystemExit(f"FC3: {axis} d={d:g} s{seed} {mid} short of N = {N}: draws "
                                 f"{rec['draws']} failures {rec['failures']} replicates "
                                 f"{rec['replicates']}")
            c = retained(t, X)
            np.savez(out / f"{mid}.npz", t=c["t"], X=c["X"], dXdt=c["dXdt"],
                     species=np.array(species, dtype=np.str_))
            with np.load(out / f"{mid}.npz") as z:
                check = {"shape": list(z["X"].shape),
                         "rows_per_equation": int(z["X"].shape[0] * z["X"].shape[1]),
                         "t_identical": bool(np.array_equal(z["t"], c["t"])),
                         "X_identical": bool(np.array_equal(z["X"], c["X"])),
                         "dXdt_identical": bool(np.array_equal(z["dXdt"], c["dXdt"])),
                         "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(z["dXdt"])))}
            if not (check["t_identical"] and check["X_identical"] and check["dXdt_identical"]
                    and check["dXdt_nonfinite_entries"] == 0
                    and check["rows_per_equation"] == ROWS_PER_EQ):
                raise SystemExit(f"{ps.rel(out)}/{mid}: write check failed {check}")
            r = dict(rec)
            r.update({"model_id": mid, "kind": spec["kind"], "check": check,
                      "replicates_used": int(rec["replicates"]),
                      "draw_stream": {"root_seed": seed, "spawn_count": spec["spawn"],
                                      "child_index": spec["child_index"]}})
            recs[grp][mid] = r
            if rec["failures"]:
                failures.append({"seed": seed, "model_id": mid, "draws": rec["draws"],
                                 "failures": rec["failures"], "replicates": rec["replicates"],
                                 "failed_draw_indices": rec["failed_draw_indices"]})
            print(f"{axis} d={d:g} s{seed} {mid}: draws {rec['draws']} failures "
                  f"{rec['failures']} replicates {rec['replicates']}", flush=True)
            if seed == ROOT_SEEDS[0]:
                models_public.append({"model_id": mid, "dynamic_species": species,
                                      "equations": len(species), "group": grp})
                eq_list += [f"{mid}:{s}" for s in species]
            del X
        for grp, mids in (("data", DATA_MODELS), ("data-bm", BM_MODELS)):
            out = level_dir / grp / f"s{seed}"
            meta = {"command": command, "seed": seed, "axis": axis,
                    "level_name": name, "P": P_C / d if axis == "p" else P_C, "N": N, "M": M - 1,
                    "M_source_grid": M, "d": d, **axis_values(axis, d),
                    **ps.provenance_record(vm, mm),
                    "control": "m101-n40", "control_dir": ps.rel(EARLY),
                    "row_set": {"name": "early_no_t0", "rule": "rows 1..100 of the 101-point grid "
                                "(t_0 dropped)", "rows_per_equation": ROWS_PER_EQ},
                    "estimator": {**lv.level_estimator("m", M),
                                  "call": "srcontrol.perturb_c_level.central_h1(t, X) on the "
                                          "level's own 101 times"},
                    "roadrunner_version": sys.modules["roadrunner"].__version__,
                    "numpy_version": np.__version__, "seed_derivation": ps.SEED_DERIVATION,
                    "draw_cap": f"10 x N = {CAP}", "sha256": hashes,
                    "npz_fields": {"t": "(100,)", "X": "(40, 100, S)", "dXdt": "(40, 100, S)",
                                   "species": "(S,)"},
                    "model_ids": list(mids), "models": {mid: recs[grp][mid] for mid in mids}}
            ps.write_json(out / "meta.json", meta)
            samples[grp][f"s{seed}"] = {
                "path": ps.rel(out), "seed": seed,
                "per_model": {mid: {k: recs[grp][mid][k] for k in (
                    "draws", "failures", "replicates", "kept_draw_indices",
                    "failed_draw_indices")} for mid in mids}}
    level = {"axis": axis, "level_name": name,
             "value": axis_values(axis, d), "d": d, "N": N, "M": M, "control": "m101-n40",
             "control_dir": ps.rel(EARLY), "model_list": DATA_MODELS + BM_MODELS,
             "models": models_public, "equations": len(eq_list), "equation_list": eq_list,
             "root_seeds": list(ROOT_SEEDS), "samples": samples["data"],
             "samples_bm": samples["data-bm"], "models_with_failures": failures,
             **ps.provenance_record(vm, mm), "sha256": hashes,
             "command": command, "wall_s": round(time.time() - t0, 2)}
    ps.write_json(level_dir / "level.json", level)
    mm_after = li.verify_models_manifest()
    if mm_after["exit_code"] != 0 or mm_after["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("models manifest changed or failed during generation")
    if script_sha256_map() != hashes:
        raise SystemExit("a module sha256 changed during generation")
    print(f"wrote {ps.rel(level_dir / 'level.json')}", flush=True)
    return level_dir


# ---------------------------------------------------------------------------------------------
# Pilot (data-only)
# ---------------------------------------------------------------------------------------------


def stats_from(Xs: np.ndarray) -> dict:
    """Excursion per species and design spectrum from retained X (R, 100, S)."""
    exc = [float(np.median(Xs[..., k].max(axis=1) - Xs[..., k].min(axis=1)))
           for k in range(Xs.shape[-1])]
    return {"excursion": exc, "design": pi.spectrum(Xs.reshape(-1, Xs.shape[-1]))}


def control_stats() -> dict:
    out = {}
    for spec in li.model_specs():
        grp = ps.group(spec)
        for seed in ROOT_SEEDS:
            with np.load(EARLY / grp / f"s{seed}" / f"{spec['model_id']}.npz") as z:
                out[(seed, spec["model_id"])] = stats_from(np.asarray(z["X"]))
    return out


def pilot_task(args: tuple) -> dict:
    """One (axis, d, seed): measures every model (worker process; roadrunner imported here)."""
    axis, d, seed = args
    clevel = control_level()
    out = {}
    for spec in li.model_specs():
        rec, t, X, species = integrate_axis(spec, axis, d, seed, clevel)
        entry = {k: rec[k] for k in ("draws", "failures", "failures_integrated_at_level",
                                     "replicates", "shortfall", "draw_cap", "kept_draw_indices",
                                     "failed_draw_indices", "control_rejected_draw_indices",
                                     "failure_reasons", "stop", "seed")}
        entry["species"] = species
        entry["rows_per_equation"] = int(X.shape[0] * (M - 1))
        entry["cap_reached"] = bool(rec["draws"] >= rec["draw_cap"] and X.shape[0] < N)
        if X.shape[0] == 0:
            entry.update({"excursion": None, "design": None, "nonfinite_dXdt": 0})
        else:
            c = retained(t, X)
            entry["nonfinite_dXdt"] = int(np.sum(~np.isfinite(c["dXdt"])))
            entry.update(stats_from(c["X"]))
        out[spec["model_id"]] = entry
        del X
    return {"axis": axis, "d": d, "seed": seed, "models": out}


def summarize(per_seed: dict, ctrl: dict) -> dict:
    exc_ratio, smin_ratio, conds, rank_def, rows = [], [], [], [], []
    draws = failures = fail_level = shortfall = 0
    per_model, cap_hit, formed = {}, [], True
    for seed, models in per_seed.items():
        for mid, e in models.items():
            c = ctrl[(seed, mid)]
            pm = per_model.setdefault(mid, {"draws": 0, "failures": 0, "failures_level": 0,
                                            "replicates": [], "excursion_ratio": [],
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
            pm["replicates"].append(e["replicates"])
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
        "per_model": {mid: {"draws": pm["draws"], "failures": pm["failures"],
                            "failures_integrated_at_level": pm["failures_level"],
                            "replicates": pm["replicates"],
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
         "code path (`srcontrol.perturb_d_axes_int`).", "",
         f"Control reference: `{doc['control']}` stored arrays (3 samples x 10 models). Axis rule: "
         f"{doc['axis_rule']}", "",
         f"Data provenance: data/verify_manifest.py exit {doc['verify_manifest_exit_code']}, manifest_hash "
         f"`{doc['manifest_hash']}`; runs/perturb-c/models/ manifest `{doc['models_manifest_hash']}`. "
         f"Random seeds: root seeds {doc['root_seeds']}; no noise seed. Wall time "
         f"{doc['wall_time_s']:.0f} s.", "",
         "## Per-value summary (3 samples; excursion ratio over (sample, species) pairs; design over "
         "30 (sample, model) pairs)", "",
         "| d | P or window | excursion ratio median [q25, q75], min | sigma_min ratio median, min "
         "| cond median, max | rank-deficient | draws / failures (at level) / shortfall | rows/eq "
         "min | cap reached |", "|---|---|---|---|---|---|---|---|---|"]
    for dk, s in doc["summary"].items():
        x, sm, c = (s["excursion_ratio_to_control"], s["design_sigma_min_ratio_to_control"],
                    s["design_condition_number"])
        lab = (f"P = {doc['levels'][dk]['P']:.4g}" if axis == "p"
               else f"[0, 100 dt_c/{doc['levels'][dk]['d']:g}]")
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
    L += ["", "## Statements", ""] + [f"- {x}" for x in doc["statements"]]
    return "\n".join(L) + "\n"


def pilot(axis: str, command: str, workers: int) -> None:
    assert "pysr" not in sys.modules
    t0 = time.time()
    out_dir = AXES_ROOT / axis / "pilot"
    vm, mm = ps.manifests()
    hashes = script_sha256_map()
    ds =[float(d) for d in PILOT_D[axis]]
    ctrl = control_stats()
    tasks = [(axis, d, seed) for d in ds for seed in ROOT_SEEDS]
    if workers > 1:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(pilot_task, tasks))
    else:
        results = [pilot_task(a) for a in tasks]
    per_d = {}
    for r in results:
        per_d.setdefault(f"d{r['d']:g}", {})[r["seed"]] = r["models"]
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
            f"excursion ratio median {_f(s['excursion_ratio_to_control']['median'])}; sigma_min "
            f"ratio median {_f(s['design_sigma_min_ratio_to_control']['median'])}, min "
            f"{_f(s['design_sigma_min_ratio_to_control']['min'])}; rank-deficient designs "
            f"{len(s['design_rank_deficient'])}.")
    nonfinite = sum(e["nonfinite_dXdt"] for v in per_d.values() for m in v.values()
                    for e in m.values())
    statements.append(f"Non-finite dXdt entries over all values and samples: {nonfinite}.")
    doc = {"axis": axis, "written_at": now_utc(), "command": command,
           "axis_rule": axis_values(axis, 1)["rule"], "control": "m101-n40",
           "control_dir": ps.rel(EARLY), "pilot_values": ds,
           "levels": {f"d{d:g}": axis_values(axis, d) for d in ds},
           **ps.provenance_record(vm, mm), "models_manifest_hash": mm_after["manifest_hash"],
           "root_seeds": list(ROOT_SEEDS), "noise_seeds": "none (noise-free samples)",
           "draw_stream": {s["model_id"]: {"spawn_count": s["spawn"],
                                           "child_index": s["child_index"]}
                           for s in li.model_specs()},
           "sha256": hashes,
           "data_only": "no deposited_rhs, target error, L_dep or recovery count "
                        "read or computed",
           "definitions": {
               "excursion": "per species, median over replicates of max - min of X over the 100 "
                            "retained times; ratio to the control sample of the same seed",
               "design": "degree-2 monomials of the model's dynamic species on the retained rows "
                         "(N x 100), columns scaled to unit 2-norm; numerical rank at tol = "
                         "max(n_rows, n_cols) * eps_machine * sigma_max; sigma_min ratio to the "
                         "control sample of the same seed"},
           "summary": summary, "statements": statements,
           "per_value": {dk: {f"s{sd}": m for sd, m in v.items()} for dk, v in per_d.items()},
           "wall_time_s": time.time() - t0}
    ps.write_json(out_dir / "pilot.json", doc)
    (out_dir / "pilot.md").write_text(markdown(doc))
    print(f"wrote {ps.rel(out_dir / 'pilot.json')} and pilot.md ({doc['wall_time_s']:.0f} s)",
          flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_d_axes_int", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--axis", required=True, choices=AXES)
    g.add_argument("--d", type=float, required=True)
    g.add_argument("--level", required=True)
    s = sub.add_parser("pilot")
    s.add_argument("--axis", required=True, choices=AXES)
    s.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_d_axes_int"]
                       + list(sys.argv[1:] if argv is None else argv))
    if args.cmd == "generate":
        if args.d < 1:
            ap.error("--d must be >= 1")
        write_level(args.axis, args.d, args.level, command)
    else:
        pilot(args.axis, command, args.workers)
    assert "pysr" not in sys.modules
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
