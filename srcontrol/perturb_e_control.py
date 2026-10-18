"""perturb-e candidate-control sample generator.

    .venv/bin/python -m srcontrol.perturb_e_control source
        # roadrunner process: N = 40 full-grid source sample per root seed and model,
        # runs/perturb-e/control/source/s<seed>/<model_id>.npz (savez_compressed; t (1601,),
        # X (40, 1601, S), species, kept_draw_indices) + meta.json; refuses if a meta.json exists
    .venv/bin/python -m srcontrol.perturb_e_control candidate --p 2
        # writes runs/perturb-e/control/fd2/{data,data-bm}/s<seed>/ (npz per model, meta.json)
        # and fd2/level.json in the format of runs/perturb-d/early/m101-n40/, then checks the fit
        # wrappers' equation selection

Design. Source: srcontrol.perturb_c_level_int.integrate(spec, "p", 1.0, seed), imported
unchanged, with that module's N_C rebound to 40 in the `source` process only
(the file is not modified; draw cap DRAW_CAP_FACTOR x 40 = 400). integrate draws
u = rng.uniform(-0.25, 0.25, size=S) from default_rng(child), child = SeedSequence(seed).spawn(20)[i]
for the i-th data/models.json model or SeedSequence(seed).spawn(27)[20 + i] for the i-th model in
candidates_gate.json order, sets x0 = base * (1 + u), integrates on numpy.linspace(0, stop, 1601) with
srcontrol.synth.ModelSimulator or srcontrol.perturb_c_candidates_gate.CandidateSimulator, and replaces
a draw whose simulate raises RuntimeError (any CVODE error) by the next draw of the same stream until
40 succeed. Root seeds 80007, 80008, 80009; P = 25 (d = 1). The stored source keeps all 1601 times
(for reporting and the stage (a) reference e only, never a fit target or input).

Candidate fd<p> (p = 2 only): t = the 101 times at full-grid indices 0, 16, ..., 1600
(t_k = k stop/100); X = the 40 kept replicates at those times; dXdt = srcontrol.perturb_c_level
.central_h1(t_101, X_101) (srcontrol.estimate central_operator(101): interior central difference
at h = stop/100, one-sided 3-point ends), the second-order finite difference; retained rows
t_1, ..., t_100 (index 0 dropped): 4000 rows per equation. The target is formed from the sample's own
101 times only. No deposited equation is read. pysr is never imported (asserted); roadrunner is
imported only by integrate in the `source` command.

Data provenance: data/verify_manifest.py exit 0 and manifest_hash, and the runs/perturb-c/models/
manifest hash, in every output. Random seeds: root seeds, draw-stream child per model and kept draw
indices with every sample. Script sha256: this module and every srcontrol module loaded by each
command, in every output.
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

# srcontrol.perturb_d_screen imports srcontrol.perturb_c_level (asserts roadrunner absent) and
# srcontrol.perturb_c_level_int (imports roadrunner only inside integrate).
import srcontrol.perturb_d_screen as ps
from srcontrol.estimate import ESTIMATOR_RANDOMNESS

lv, li = ps.lv, ps.li
assert "pysr" not in sys.modules

MODULE = "srcontrol/perturb_e_control.py"
REPO_ROOT = ps.REPO_ROOT
RUNS_E = REPO_ROOT / "runs" / "perturb-e"
CONTROL = RUNS_E / "control"
SOURCE = CONTROL / "source"
ROOT_SEEDS = ps.ROOT_SEEDS
N = 40
M = 101
M_FULL = ps.M_FULL                                   # 1601
STRIDE = 16
IDX = np.arange(0, M_FULL, STRIDE)                   # 0, 16, ..., 1600 (101 times)
RETAINED = IDX[1:]                                   # 16, 32, ..., 1600 (100 times)
P = 25.0
D = 1
DRAW_CAP = li.DRAW_CAP_FACTOR * N                    # 400
ROWS_PER_EQ = N * (M - 1)                            # 4000
TOL = 1e-12
P_CHOICES = (2,)
DATA_MODELS = list(lv.MODELS_DATA)
BM_MODELS = list(lv.MODELS_BM)
EXPECTED_EQ = {"data": 30, "data-bm": 7}

if IDX.size != M or IDX[-1] != M_FULL - 1 or DRAW_CAP != 400 or ROWS_PER_EQ != 4000:
    raise SystemExit("grid constants differ from the design")

STENCIL_RULE_P2 = (
    "at each t_k the 3-point stencil of consecutive sample times, centered on t_k for "
    "k = 1, ..., 99 (weights (-1, 0, 1) / (2h)) and shifted to the nearest position inside "
    "t_0, ..., t_100 at the ends (t_0: (-3, 4, -1) / (2h) on t_0, t_1, t_2; t_100: (1, -4, 3) / (2h) "
    "on t_98, t_99, t_100); Fornberg weights exact for polynomials of degree <= 2; h = stop/100")


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def loaded_module_hashes() -> dict:
    """sha256 of this module (runs as __main__ under python -m) and of every srcontrol module
    loaded in this process."""
    out = {MODULE: ps.sha256_file(REPO_ROOT / MODULE)}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.startswith("srcontrol") and f:
            out[ps.rel(Path(f))] = ps.sha256_file(Path(f))
    return out


def source_dir(seed: int) -> Path:
    return SOURCE / f"s{seed}"


def fd2_target(t101: np.ndarray, x101: np.ndarray) -> np.ndarray:
    """p = 2 target on the 101-point states, rows t_1, ..., t_100."""
    if t101.shape != (M,) or x101.shape[1] != M:
        raise ValueError("fd2 target needs the 101-point grid")
    return lv.central_h1(t101, x101)[:, 1:, :]


def check_recorded_hashes(recorded: dict, where: str) -> dict:
    """Every file hash in `recorded` (the modules that wrote a source sample) against the current
    file. A difference is recorded, not fatal: the archived modules differ from the recorded ones
    in comments, docstrings and removed bookkeeping code, not in what they compute."""
    cur = {f: ps.sha256_file(REPO_ROOT / f) for f in recorded}
    bad = sorted(f for f in recorded if recorded[f] != cur[f])
    if bad:
        print(f"note: sha256 recorded in {where} differs from the current file: {bad}", flush=True)
        return {"recorded_in": where, "files_checked": len(recorded), "all_equal": False,
                "differing": bad}
    return {"recorded_in": where, "files_checked": len(recorded), "all_equal": True}


def load_source(seed: int) -> dict:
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


def series_check(a: np.ndarray, b: np.ndarray) -> dict:
    """Per (replicate, species) series over the time axis: max|a - b| <= TOL max|b|."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return {"pass": False, "array_equal": False, "shapes": [list(a.shape), list(b.shape)]}
    diff = np.abs(a - b).max(axis=1)                     # (R, S)
    scale = np.abs(b).max(axis=1)                        # (R, S)
    ok = diff <= TOL * scale
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(scale > 0, diff / scale, np.where(diff > 0, np.inf, 0.0))
    return {"pass": bool(ok.all()), "series": int(ok.size), "series_pass": int(ok.sum()),
            "array_equal": bool(np.array_equal(a, b)), "shape": list(a.shape),
            "max_abs_diff": float(diff.max()), "max_rel_diff_series": float(ratio.max()),
            "nonfinite": int(np.sum(~np.isfinite(a)) + np.sum(~np.isfinite(b)))}


# ---------------------------------------------------------------------------------------------
# source (roadrunner process)
# ---------------------------------------------------------------------------------------------


def source(command: str) -> None:
    for seed in ROOT_SEEDS:
        if (source_dir(seed) / "meta.json").exists():
            raise SystemExit(f"{ps.rel(source_dir(seed))}/meta.json exists; not overwritten")
    vm, mm = ps.manifests()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}", flush=True)
    specs = li.model_specs()
    if [s["model_id"] for s in specs] != DATA_MODELS + BM_MODELS:
        raise SystemExit("model order differs from perturb_c_level MODELS_DATA + MODELS_BM")
    n_orig = li.N_C
    li.N_C = N                         # this process only; srcontrol/perturb_c_level_int.py unchanged
    if li.DRAW_CAP_FACTOR * li.N_C != DRAW_CAP:
        raise SystemExit("draw cap differs from 400")
    for seed in ROOT_SEEDS:
        out = source_dir(seed)
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        recs = {}
        for spec in specs:
            mid = spec["model_id"]
            ts = time.time()
            rec, t, X, species = li.integrate(spec, "p", float(D), seed)
            if t.size != M_FULL or not np.array_equal(
                    t, np.linspace(0.0, float(spec["record"]["stop"]), M_FULL)):
                raise SystemExit(f"{mid}: time grid differs from linspace(0, stop, 1601)")
            if rec["draw_cap"] != DRAW_CAP:
                raise SystemExit(f"{mid}: draw cap {rec['draw_cap']} differs from {DRAW_CAP}")
            if rec["replicates"] != N or X.shape != (N, M_FULL, len(species)) \
                    or X.dtype != np.float64:
                raise SystemExit(f"s{seed} {mid} short of N = {N}: draws {rec['draws']} failures "
                                 f"{rec['failures']} replicates {rec['replicates']}")
            kept = np.asarray(rec["kept_draw_indices"], dtype=np.int64)
            sp = np.array(species, dtype=np.str_)
            path = out / f"{mid}.npz"
            np.savez_compressed(path, t=t, X=X, species=sp, kept_draw_indices=kept)
            with np.load(path) as z:
                readback = {"t": bool(np.array_equal(z["t"], t)),
                            "X": bool(np.array_equal(z["X"], X)),
                            "species": [str(s) for s in z["species"]] == species,
                            "kept_draw_indices": bool(np.array_equal(z["kept_draw_indices"],
                                                                     kept))}
            if not all(readback.values()):
                raise SystemExit(f"{ps.rel(path)}: read-back differs {readback}")
            rec = dict(rec)
            rec.update({"model_id": mid, "subdir": ps.group(spec), "kind": spec["kind"],
                        "draw_stream": ps.seed_record(spec, seed, D),
                        "within_draw_cap": rec["draws"] <= DRAW_CAP,
                        "stored_shape": list(X.shape), "npz_bytes": path.stat().st_size,
                        "readback_array_equal": readback, "wall_s": round(time.time() - ts, 3)})
            if spec["kind"] == "biomodels":
                rec["candidates_gate_order_index"] = spec["child_index"] - li.BM_BASE
            recs[mid] = rec
            print(f"s{seed} {mid}: draws {rec['draws']} failures {rec['failures']} replicates "
                  f"{rec['replicates']} npz {rec['npz_bytes']} B", flush=True)
            del X
        hashes = loaded_module_hashes()
        meta = {
            "command": command, "seed": seed, "P": P, "d": D,
            "scale": 1.0, "N": N, "M_full_grid": M_FULL,
            "stored_full_grid_indices": "all 1601 times 0, 1, ..., 1600",
            "candidate_full_grid_indices": "0, 16, ..., 1600 (101 times, t_k = k stop/100)",
            "draw_cap": DRAW_CAP,
            "generator": ("srcontrol.perturb_c_level_int.integrate(spec, 'p', 1.0, seed), imported "
                          "unchanged, with srcontrol.perturb_c_level_int.N_C rebound to 40 in this "
                          f"process (cap DRAW_CAP_FACTOR x N_C = {DRAW_CAP}); file sha256 in "
                          "sha256"),
            "failure_rule": ("any RuntimeError (CVODE error) from simulate is a failed draw, "
                             "replaced by the next draw of the same stream"),
            "seed_derivation": ps.SEED_DERIVATION,
            "use": "reporting and the stage (a) reference e only; never a fit target or fit input",
            "roadrunner_version": sys.modules["roadrunner"].__version__,
            "numpy_version": np.__version__,
            **ps.provenance_record(vm, mm),
            "npz_format": "numpy.savez_compressed",
            "npz_fields": {"t": "(1601,) float64", "X": "(40, 1601, S) float64",
                           "species": "(S,)", "kept_draw_indices": "(40,) int64"},
            "model_ids": [s["model_id"] for s in specs], "models": recs,
            "wall_s": round(time.time() - t0, 3), "sha256": hashes,
        }
        ps.write_json(out / "meta.json", meta)
        print(f"wrote {ps.rel(out)}/meta.json", flush=True)
    li.N_C = n_orig
    mm_after = li.verify_models_manifest()
    if mm_after["exit_code"] != 0 or mm_after["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("models manifest changed or failed during generation")


# ---------------------------------------------------------------------------------------------
# candidate (no roadrunner)
# ---------------------------------------------------------------------------------------------


def estimator_record(p: int) -> dict:
    return {"id": f"fd{p}", "family": "finite_difference", "order": p,
            "stencil_rule": STENCIL_RULE_P2,
            "implementation": ("srcontrol.perturb_c_level.central_h1(t_101, X_101): "
                               "srcontrol.estimate.Estimator(central_h1 spec).derivative, operator "
                               "srcontrol.estimate.central_operator(101) (interior central, "
                               "one-sided 3-point ends) divided by the span stop"),
            "module": "srcontrol/estimate.py",
            "grid": ("the 101-point full-window grid of the sample's own times (full-grid "
                     "indices 0, 16, ..., 1600); the row-set slice is applied to its output"),
            "random_component": ESTIMATOR_RANDOMNESS}


def selection_check(cdir: Path, eq_list: list[str]) -> dict:
    import srcontrol.perturb_c_bm_fit as pcbf            # imports srcontrol.fit; no pysr
    import srcontrol.perturb_c_fit as pcf
    per_seed, ok = {}, True
    for seed in ROOT_SEEDS:
        a = pcf.selected_pairs(cdir / "data" / f"s{seed}")
        b = pcbf.selected_pairs(cdir / "data-bm" / f"s{seed}")
        good = (len(a) == EXPECTED_EQ["data"] and len(b) == EXPECTED_EQ["data-bm"]
                and sorted(a + b) == sorted(eq_list))
        ok = ok and good
        per_seed[f"s{seed}"] = {
            "perturb_c_fit": {"sample": ps.rel(cdir / "data" / f"s{seed}"), "equations": len(a),
                              "expected": EXPECTED_EQ["data"], "pairs": a},
            "perturb_c_bm_fit": {"sample": ps.rel(cdir / "data-bm" / f"s{seed}"),
                                 "equations": len(b), "expected": EXPECTED_EQ["data-bm"],
                                 "pairs": b},
            "equals_level_equation_list": sorted(a + b) == sorted(eq_list), "ok": good}
    if "pysr" in sys.modules:
        raise SystemExit("pysr imported by the selection check")
    return {"ok": ok, "per_seed": per_seed,
            "rule": "selected_pairs of srcontrol.perturb_c_fit and srcontrol.perturb_c_bm_fit "
                    "(srcontrol.fit.select_equations over the models whose npz is present), "
                    "without fitting; 30 + 7 = 37 per seed and the same set as level.json "
                    "equation_list"}


def model_record(src_rec: dict, check: dict, src_path: str) -> dict:
    r = {k: v for k, v in src_rec.items()
         if k not in ("stored_shape", "npz_bytes", "readback_array_equal", "wall_s")}
    r.update({"within_draw_cap": src_rec["draws"] <= DRAW_CAP,
              "replicates_used": int(src_rec["replicates"]),
              "t_end_window": float(src_rec["stop"]), "check": check,
              "source_sample": src_path,
              "derivation": (f"integrated on numpy.linspace(0, stop, {M_FULL}); times at full-grid "
                             "indices 0, 16, ..., 1600 (101 times); central_h1 on that 101-point "
                             "grid; retained rows 1, ..., 100")})
    return r


def candidate(p: int, command: str) -> None:
    assert "roadrunner" not in sys.modules and "pysr" not in sys.modules
    if p not in P_CHOICES:
        raise SystemExit(f"p = {p}: the candidate command writes p = 2 only")
    import srcontrol.perturb_c_bm_fit  # noqa: F401  (loaded before hashing; no pysr)
    import srcontrol.perturb_c_fit  # noqa: F401
    if "pysr" in sys.modules:
        raise SystemExit("pysr imported")
    name = f"fd{p}"
    cdir = CONTROL / name
    if (cdir / "level.json").exists():
        raise SystemExit(f"{ps.rel(cdir)}/level.json exists; not overwritten")
    for seed in ROOT_SEEDS:
        for grp in ("data", "data-bm"):
            if (cdir / grp / f"s{seed}" / "meta.json").exists():
                raise SystemExit(f"{ps.rel(cdir / grp / f's{seed}')}/meta.json exists")
    t_start = time.time()
    vm, mm = ps.manifests()
    specs = li.model_specs()
    strata, _ = ps.model_tables()
    hashes = loaded_module_hashes()
    samples = {"data": {}, "data-bm": {}}
    models_public, eq_list, failures, src_checks, kept_by_seed = [], [], [], {}, {}
    for seed in ROOT_SEEDS:
        src = load_source(seed)
        smeta = src["meta"]
        src_checks[f"s{seed}"] = check_recorded_hashes(smeta["sha256"], f"{src['path']}/meta.json")
        recs = {"data": {}, "data-bm": {}}
        kept_by_seed[f"s{seed}"] = {}
        for grp in ("data", "data-bm"):
            (cdir / grp / f"s{seed}").mkdir(parents=True, exist_ok=True)
        for spec in specs:
            mid, grp = spec["model_id"], ps.group(spec)
            out = cdir / grp / f"s{seed}"
            a = src["arrays"][mid]
            srec = smeta["models"][mid]
            if a["X"].shape[0] != N or srec["replicates"] != N:
                raise SystemExit(f"s{seed} {mid}: source has {a['X'].shape[0]} replicates")
            t101, x101 = a["t"][IDX], a["X"][:, IDX, :]
            c = {"t": t101[1:], "X": x101[:, 1:, :], "dXdt": fd2_target(t101, x101)}
            np.savez(out / f"{mid}.npz", t=c["t"], X=c["X"], dXdt=c["dXdt"],
                     species=np.array(a["species"], dtype=np.str_))
            with np.load(out / f"{mid}.npz") as z:
                d_w = np.array(z["dXdt"])
                check = {"shape": list(z["X"].shape),
                         "rows_per_equation": int(z["X"].shape[0] * z["X"].shape[1]),
                         "t_identical": bool(np.array_equal(z["t"], c["t"])),
                         "X_identical": bool(np.array_equal(z["X"], c["X"])),
                         "dXdt_identical": bool(np.array_equal(d_w, c["dXdt"])),
                         "t_equals_source_retained": bool(np.array_equal(z["t"],
                                                                         a["t"][RETAINED])),
                         "species_identical": [str(s) for s in z["species"]] == a["species"],
                         "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(d_w))),
                         "dXdt_max_abs": float(np.nanmax(np.abs(d_w)))}
            if not (check["t_identical"] and check["X_identical"] and check["dXdt_identical"]
                    and check["t_equals_source_retained"] and check["species_identical"]
                    and check["dXdt_nonfinite_entries"] == 0
                    and check["shape"] == [N, M - 1, len(a["species"])]
                    and check["rows_per_equation"] == ROWS_PER_EQ):
                raise SystemExit(f"{ps.rel(out)}/{mid}: write check failed {check}")
            r = model_record(srec, check, src["path"])
            recs[grp][mid] = r
            kept_by_seed[f"s{seed}"][mid] = list(r["kept_draw_indices"])
            if r["failures"]:
                failures.append({"seed": seed, "model_id": mid, "draws": r["draws"],
                                 "failures": r["failures"], "replicates": r["replicates"],
                                 "failed_draw_indices": r["failed_draw_indices"],
                                 "failure_reasons": r["failure_reasons"]})
            if seed == ROOT_SEEDS[0]:
                models_public.append({"model_id": mid, "stratum": strata.get(mid, "BioModels"),
                                      "dynamic_species": a["species"],
                                      "equations": len(a["species"]), "group": grp})
                eq_list += [f"{mid}:{s}" for s in a["species"]]
        for grp, mids in (("data", DATA_MODELS), ("data-bm", BM_MODELS)):
            out = cdir / grp / f"s{seed}"
            meta = {
                "command": command, "seed": seed, "P": P,
                "N": N, "M": M - 1, "M_source_grid": M, "d": D, "scale": 1.0,
                **ps.provenance_record(vm, mm),
                "config_id": name,
                "window": {"rule": f"full simulation period [0, stop]; the 101 times t_k = "
                                   f"k stop/100 at full-grid indices 0, 16, ..., 1600 of "
                                   f"numpy.linspace(0, stop, {M_FULL})",
                           "full_grid_indices": "0, 16, ..., 1600"},
                "row_set": {"name": "full_no_t0",
                            "rule": "101-point grid time indices 1, ..., 100 (t_0 dropped)",
                            "slice": {"t": "t_101[1:]", "X": "X_101[:, 1:]",
                                      "dXdt": "dXdt_101[:, 1:]"},
                            "full_grid_indices": "16, 32, ..., 1600",
                            "times_per_replicate": M - 1, "rows_per_equation": ROWS_PER_EQ},
                "estimator": {**estimator_record(p),
                              "call": "srcontrol.perturb_c_level.central_h1(t_101, X_101)"},
                "roadrunner_version": smeta["roadrunner_version"],
                "numpy_version": np.__version__,
                "seed_derivation": ps.SEED_DERIVATION,
                "protocol": {
                    "initial_conditions": "SBML initial value * (1 + u), u ~ U(-0.25, 0.25) per "
                                          "species per draw",
                    "times": f"numpy.linspace(0, stop, {M_FULL}) at indices 0, 16, ..., 1600",
                    "replicates": f"the first {N} kept draws",
                    "draw_cap": f"10 x N = {DRAW_CAP} draws per model per sample",
                    "failure": "any RuntimeError (CVODE error) from simulate is a failed draw, "
                               "replaced by the next draw of the same stream",
                    "targets": "fd2 (central_h1) estimate from the sample's own 101 times only; "
                               "roadrunner rates not computed; the 1601-time source states are "
                               "not used"},
                "source_sample": {"path": src["path"], "meta_sha256": src["meta_sha256"],
                                  "command": smeta["command"], "source_sha256": smeta["sha256"]},
                "sha256": hashes,
                "npz_fields": {"t": f"({M - 1},)", "X": f"(R, {M - 1}, S)",
                               "dXdt": f"(R, {M - 1}, S)", "species": "(S,)"},
                "axis": "candidate", "level_name": name,
                "value": {"M": M, "N": N, "P": P, "p": p},
                "reference_control_sample": None,
                "reference_note": "perturb-e has no adopted control",
                "model_ids": list(mids), "models": {mid: recs[grp][mid] for mid in mids},
            }
            ps.write_json(out / "meta.json", meta)
            samples[grp][f"s{seed}"] = {
                "path": ps.rel(out), "seed": seed, "source": src["path"],
                "per_model": {mid: {k: recs[grp][mid][k] for k in (
                    "draws", "failures", "replicates", "kept_draw_indices",
                    "failed_draw_indices")} for mid in mids}}
        print(f"wrote {ps.rel(cdir)}/{{data,data-bm}}/s{seed}", flush=True)
    sel = selection_check(cdir, eq_list)
    print(f"selection check: ok {sel['ok']} "
          + "; ".join(f"{k} {v['perturb_c_fit']['equations']} + {v['perturb_c_bm_fit']['equations']}"
                      for k, v in sel["per_seed"].items()), flush=True)
    if not sel["ok"] or len(eq_list) != 37:
        raise SystemExit(f"selection check failed ({len(eq_list)} equations); level.json not "
                         "written")
    hashes_end = loaded_module_hashes()
    if any(hashes_end.get(f) != h for f, h in hashes.items()):
        raise SystemExit("a module sha256 changed during the candidate command")
    mm_after = li.verify_models_manifest()
    if mm_after["exit_code"] != 0 or mm_after["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("models manifest changed or failed during generation")
    level = {
        "axis": "candidate", "level_name": name, "config_id": name,
        "value": {"M": M, "N": N, "P": P, "p": p}, "control_value": None, "control": None,
        "control_note": f"perturb-e has no adopted control yet; this is candidate control {name}",
        "P": P, "d": D, "scale": 1.0, "N": N, "M": M,
        "window": "[0, stop], full simulation period; 101 times t_k = k stop/100 at full-grid "
                  "indices 0, 16, ..., 1600 of numpy.linspace(0, stop, 1601)",
        "window_full": True,
        "full_grid_indices": [int(i) for i in RETAINED],
        "full_grid_indices_rule": "retained rows at full-grid indices 16, 32, ..., 1600",
        "row_set": {"name": "full_no_t0", "rule": "rows 1, ..., 100 of the 101-point full-window "
                    "grid (t_0 dropped)"},
        "times_per_replicate": M - 1, "rows_per_equation": ROWS_PER_EQ,
        "estimator": estimator_record(p),
        "model_list": DATA_MODELS + BM_MODELS, "models": models_public,
        "equations": len(eq_list), "equation_list": eq_list,
        "root_seeds": list(ROOT_SEEDS),
        "seed_record": {s["model_id"]: {**ps.seed_record(s, 0, D),
                                        "root_seed": list(ROOT_SEEDS)} for s in specs},
        "random_seeds": {"root_seeds": list(ROOT_SEEDS), "seed_derivation": ps.SEED_DERIVATION,
                         "draw_stream_children": {s["model_id"]: {"spawn_count": s["spawn"],
                                                                  "child_index": s["child_index"]}
                                                  for s in specs},
                         "kept_draw_indices": kept_by_seed, "scale": 1.0,
                         "pysr_random_state": None,
                         "pysr_random_state_note": "no fit is run by the generator; each fit "
                                                   "records its own"},
        "samples": samples["data"], "samples_bm": samples["data-bm"],
        "samples_note": ("samples: the data/models.json models (srcontrol.perturb_c_fit); "
                         "samples_bm: BIOMD0000001047, BIOMD0000000900 "
                         "(srcontrol.perturb_c_bm_fit); per_model draws = draws consumed, "
                         "failures = failed draws, kept_draw_indices in replicate order"),
        "models_with_failures": failures,
        "selection_check": sel,
        "source": {f"s{seed}": {"path": ps.rel(source_dir(seed)),
                                "meta_sha256": ps.sha256_file(source_dir(seed) / "meta.json"),
                                "sha256_check": src_checks[f"s{seed}"]} for seed in ROOT_SEEDS},
        **ps.provenance_record(vm, mm), "sha256": hashes,
        "command": command, "wall_s": round(time.time() - t_start, 2),
    }
    ps.write_json(cdir / "level.json", level)
    print(f"wrote {ps.rel(cdir / 'level.json')} ({len(eq_list)} equations)", flush=True)
    by_part = {"source": ps.dir_bytes(SOURCE), name: ps.dir_bytes(cdir)}
    total = ps.dir_bytes(CONTROL)
    print(f"bytes under {ps.rel(CONTROL)}: {total} ({by_part})", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_e_control", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("source")
    c = sub.add_parser("candidate")
    c.add_argument("--p", type=int, required=True, choices=list(P_CHOICES))
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_e_control"]
                       + list(sys.argv[1:] if argv is None else argv))
    if args.cmd == "source":
        source(command)
    else:
        candidate(args.p, command)
    assert "pysr" not in sys.modules
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
