"""perturb-d screen sample generator.

    .venv/bin/python -m srcontrol.perturb_d_screen source [--d <d> ...]
        # N = 100 source sample per (d, root seed, model) on the perturb-c 1601-point grid:
        # runs/perturb-d/screen/source/d<d>/s<seed>/<model_id>.npz + meta.json (states at full-grid
        # indices 0, 16, ..., 1600). At d = 1 also consistency check (b) on the full grid, in memory:
        # runs/perturb-d/screen/source/d1/s<seed>/check_b.json
    .venv/bin/python -m srcontrol.perturb_d_screen configs
        # writes the 164 configuration directories
        # runs/perturb-d/screen/m<M>-n<N>-d<d>/, checks the fit wrappers' equation selection,
        # writes runs/perturb-d/screen/generation.json and generation.md

Configuration (M, N, d): M in {11, 26, 51, 101}, N in {10, 20, 40, 60, 80, 100},
d in {1, 2, 4, 8, 32, 128, 500}, P = 25/d. (M, 10, 1) are perturb-c's m-axis levels m<M>
(runs/perturb-c/m/m<M>, reused in place) and are not written; the other 164 are.

Source sample (one per d and root seed 8000j, j in 7, 8, 9): srcontrol.perturb_c_level_int
.integrate(spec, "p", d, seed), imported unchanged, with that module's N_C rebound to 100 in the
`source` process only (the file is not modified). integrate draws u = rng.uniform(-0.25, 0.25, size=S)
from default_rng(child), child = SeedSequence(seed).spawn(20)[i] for the i-th data/models.json model
or SeedSequence(seed).spawn(27)[20 + i] for the i-th model in candidates_gate.json order, sets
x0 = base * (1 + u / d), integrates on numpy.linspace(0, stop, 1601) with
srcontrol.synth.ModelSimulator or srcontrol.perturb_c_candidates_gate.CandidateSimulator, and replaces
a draw whose simulate raises RuntimeError by the next draw of the same stream until N_C = 100 succeed,
capped at DRAW_CAP_FACTOR x N_C = 1000 draws. The stored source keeps the states at full-grid
indices 0, 16, ..., 1600 (101 times) of all kept replicates.

Configuration (M, N, d): t = the M-point grid at full-grid indices 0, q, ..., 1600,
q = 1600/(M - 1) (srcontrol.perturb_c_level.m_grid); X = the first N kept replicates of the d source at
those times; dXdt = srcontrol.perturb_c_level.central_h1 (srcontrol.estimate central_operator(M),
central difference at h = dt with one-sided second-order ends) on the M-point states; retained M-grid
rows k, 2k, ..., M - 1, k = max(1, (M - 1)/400) = 1 (t = 0 dropped). The target is formed from the
configuration's own M-point states only. No deposited equation and no
roadrunner rate is read for any target. Imports neither pysr nor a scorer.

Data provenance: data/verify_manifest.py exit 0 and manifest_hash, and the runs/perturb-c/models/
manifest hash, in every meta.json, level.json and generation.json. Random seeds: root
seed, draw-stream child per model, scale 1/d, and PySR random_state (none: no fit is run here)
with every sample and configuration. Script sha256: this module and every srcontrol module loaded
by each command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

# srcontrol.perturb_c_level asserts at import that roadrunner is absent; it is imported here, before
# any command runs. roadrunner is imported only inside srcontrol.perturb_c_level_int.integrate (the
# `source` command); `configs` asserts its absence.
import srcontrol.perturb_c_level as lv
import srcontrol.perturb_c_level_int as li
from srcontrol.recovery import MODELS_PATH, REPO_ROOT

assert "pysr" not in sys.modules

MODULE = "srcontrol/perturb_d_screen.py"
RUNS_D = REPO_ROOT / "runs" / "perturb-d"
SCREEN = RUNS_D / "screen"
SOURCE = SCREEN / "source"
M_SET = (11, 26, 51, 101)
N_SET = (10, 20, 40, 60, 80, 100)
D_SET = (1, 2, 4, 8, 32, 128, 500)
ROOT_SEEDS = (80007, 80008, 80009)
P_C = 25.0
N_SRC = 100
M_FULL = 1601
SRC_STRIDE = 16
SRC_IDX = np.arange(0, M_FULL, SRC_STRIDE)                     # 101 full-grid indices
DRAW_CAP = li.DRAW_CAP_FACTOR * N_SRC                           # 1000
REUSED = {(m, 10, 1): f"runs/perturb-c/m/m{m}" for m in M_SET}
PC_CONTROL = "runs/perturb-c/control/cd-p25-n10-m1601-no_t0_thin"
MODELS_MANIFEST_EXPECTED = "92c9a97d63fc5dfda553eadc37b3fb2d259dcfbdc61c8f60ece31eefb2590017"
DATA_MANIFEST_EXPECTED = "593e745c4bed98659ea0a8b84efa70644ce796f19121e8d8102f99f5fa5668f4"
SEED_DERIVATION = ("data/models.json models: numpy.random.SeedSequence(seed).spawn(20) child i = "
                   "i-th model of data/models.json; BioModels models: SeedSequence(seed).spawn(27) "
                   "child 20 + i = i-th model of candidates_gate.json order; each draw takes "
                   "rng.uniform(-0.25, 0.25, size=S) from default_rng(child); x0 = base * "
                   "(1 + u / d)")

if (li.ROOT_SEEDS != ROOT_SEEDS or lv.ROOT_SEEDS != ROOT_SEEDS or li.M_C != M_FULL
        or lv.M_C != M_FULL or li.P_C != P_C or tuple(lv.MODELS_DATA) != tuple(li.MJ_MODELS)
        or tuple(lv.MODELS_BM) != tuple(li.BM_MODELS)):
    raise SystemExit("perturb-c generator constants differ from the screen design")


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return lv.rel(path)


def write_json(path: Path, obj) -> None:
    lv.write_json(path, obj)


def loaded_module_hashes() -> dict:
    """sha256 of every srcontrol module loaded in this process and of this module (which runs as
    __main__ under python -m, so it is not listed under its package name)."""
    out = {MODULE: sha256_file(REPO_ROOT / MODULE)}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.startswith("srcontrol") and f:
            out[rel(Path(f))] = sha256_file(Path(f))
    return out


def manifests() -> tuple[dict, dict]:
    vm, mm = li.check_manifests()
    if vm["manifest_hash"] != DATA_MANIFEST_EXPECTED:
        raise SystemExit(f"data/ manifest_hash {vm['manifest_hash']} differs from "
                         f"{DATA_MANIFEST_EXPECTED}")
    if mm["manifest_hash"] != MODELS_MANIFEST_EXPECTED:
        raise SystemExit(f"runs/perturb-c/models/ manifest_hash {mm['manifest_hash']} differs")
    return vm, mm


def provenance_record(vm: dict, mm: dict) -> dict:
    return {"manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
            "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
            "models_manifest_hash": mm["manifest_hash"],
            "models_manifest_verify_exit_code": mm["exit_code"]}


def config_name(m: int, n: int, d: int) -> str:
    return f"m{m}-n{n}-d{d}"


def all_configs() -> list[tuple[int, int, int]]:
    return [(m, n, d) for m in M_SET for n in N_SET for d in D_SET if (m, n, d) not in REUSED]


def source_dir(d: int, seed: int) -> Path:
    return SOURCE / f"d{d}" / f"s{seed}"


def group(spec_or_mid) -> str:
    mid = spec_or_mid if isinstance(spec_or_mid, str) else spec_or_mid["model_id"]
    return "data" if mid in lv.MODELS_DATA else "data-bm"


def cmp_arrays(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return {"array_equal": False, "shapes": [list(a.shape), list(b.shape)]}
    out = {"array_equal": bool(np.array_equal(a, b)), "shape": list(a.shape)}
    if a.size and np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
        with np.errstate(invalid="ignore"):
            out["max_abs_diff"] = float(np.nanmax(np.abs(a.astype(float) - b.astype(float))))
    return out


def seed_record(spec: dict, seed: int, d: int) -> dict:
    return {"root_seed": seed, "spawn_count": spec["spawn"], "child_index": spec["child_index"],
            "scale": 1.0 / d, "d": d, "pysr_random_state": None,
            "pysr_random_state_note": "no fit is run by the generator; each fit records its own"}


# ---------------------------------------------------------------------------------------------
# Source samples (roadrunner process)
# ---------------------------------------------------------------------------------------------


def check_b(spec: dict, seed: int, rec: dict, t: np.ndarray, X: np.ndarray,
            species: list[str]) -> dict:
    """Consistency check (b): first 10 replicates of the d = 1 source on the full grid against the perturb-c
    control full-grid sample, and the kept draw indices against its meta.json."""
    mid = spec["model_id"]
    root = li.PILOT_SRC if spec["kind"] == "models_json" else li.BM_SRC
    src = root / f"p25-n10-m{M_FULL}-s{seed}"
    with np.load(src / f"{mid}.npz") as z:
        t_ref, x_ref = np.asarray(z["t"]), np.asarray(z["X"])
        sp_ref = [str(s) for s in z["species"]]
    mrec = json.loads((src / "meta.json").read_text())["models"][mid]
    ref_kept = mrec.get("kept_draw_indices")
    kept_rule = "reference meta.json kept_draw_indices"
    if ref_kept is None and mrec["failures"] == 0:
        ref_kept = list(range(int(mrec["replicates"])))
        kept_rule = ("reference meta.json records no kept_draw_indices (draw_trajectories); "
                     "failures 0, so the kept draws are 0, ..., replicates - 1")
    elif ref_kept is None:
        kept_rule = "reference kept draw indices unknown (failures > 0, none recorded)"
    mine = list(rec["kept_draw_indices"][:10])
    row = {"seed": seed, "model_id": mid, "reference": rel(src / f"{mid}.npz"),
           "t": cmp_arrays(t, t_ref), "X_first_10": cmp_arrays(X[:10], x_ref),
           "species_equal": species == sp_ref,
           "kept_draw_indices": {"source_first_10": mine,
                                 "reference": None if ref_kept is None else list(ref_kept)[:10],
                                 "rule": kept_rule,
                                 "equal": ref_kept is not None and mine == list(ref_kept)[:10]}}
    row["equal"] = bool(row["t"]["array_equal"] and row["X_first_10"]["array_equal"]
                        and row["species_equal"] and row["kept_draw_indices"]["equal"])
    return row


def generate_sources(ds: Sequence[int], command: str) -> None:
    vm, mm = manifests()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}", flush=True)
    specs = li.model_specs()
    li.N_C = N_SRC                     # this process only; srcontrol/perturb_c_level_int.py unchanged
    if li.DRAW_CAP_FACTOR * li.N_C != DRAW_CAP:
        raise SystemExit("draw cap differs from 1000")
    for d in ds:
        for seed in ROOT_SEEDS:
            out = source_dir(d, seed)
            if (out / "meta.json").exists():
                raise SystemExit(f"{rel(out)}/meta.json exists; remove it to regenerate")
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            recs, checks = {}, []
            for spec in specs:
                mid = spec["model_id"]
                ts = time.time()
                rec, t, X, species = li.integrate(spec, "p", float(d), seed)
                if t.size != M_FULL or not np.array_equal(
                        t, np.linspace(0.0, float(spec["record"]["stop"]), M_FULL)):
                    raise SystemExit(f"{mid}: time grid differs from linspace(0, stop, 1601)")
                t_s, x_s = t[SRC_IDX], X[:, SRC_IDX, :]
                kept = np.asarray(rec["kept_draw_indices"], dtype=np.int64)
                np.savez(out / f"{mid}.npz", t=t_s, X=x_s,
                         species=np.array(species, dtype=np.str_), full_grid_indices=SRC_IDX,
                         kept_draw_indices=kept)
                with np.load(out / f"{mid}.npz") as z:
                    ok = (np.array_equal(z["t"], t_s) and np.array_equal(z["X"], x_s)
                          and np.array_equal(z["kept_draw_indices"], kept))
                if not ok:
                    raise SystemExit(f"{rel(out)}/{mid}.npz: read-back differs")
                if d == 1:
                    checks.append(check_b(spec, seed, rec, t, X, species))
                rec = dict(rec)
                rec.update({"model_id": mid, "subdir": group(spec), "kind": spec["kind"],
                            "draw_stream": seed_record(spec, seed, d),
                            "stored_shape": list(x_s.shape),
                            "wall_s": round(time.time() - ts, 3)})
                if spec["kind"] == "biomodels":
                    rec["candidates_gate_order_index"] = spec["child_index"] - li.BM_BASE
                recs[mid] = rec
                print(f"d{d} s{seed} {mid}: draws {rec['draws']} failures {rec['failures']} "
                      f"replicates {rec['replicates']}", flush=True)
                del X
            if d == 1:
                write_json(out / "check_b.json", {
                    "check": "b", "command": command,
                    "rule": "t and X of the first 10 replicates of the d = 1 source on the full "
                            "1601-point grid (in memory) against runs/perturb-c/control/pilot/"
                            "samples/p25-n10-m1601-s<seed> (8 data/models.json models) and "
                            "bm-screen/samples/p25-n10-m1601-s<seed> (1047, 900) by "
                            "numpy.array_equal; kept draw indices against their meta.json",
                    "pairs": len(checks), "all_equal": all(c["equal"] for c in checks),
                    "rows": checks, **provenance_record(vm, mm)})
            meta = {
                "command": command, "d": d, "P": P_C / d, "scale": 1.0 / d,
                "seed": seed, "N": N_SRC, "M_full_grid": M_FULL,
                "stored_full_grid_indices": "0, 16, ..., 1600 (101 times)",
                "draw_cap": DRAW_CAP,
                "generator": ("srcontrol.perturb_c_level_int.integrate(spec, 'p', d, seed), "
                              "imported unchanged, with srcontrol.perturb_c_level_int.N_C rebound "
                              f"to {N_SRC} in this process (cap DRAW_CAP_FACTOR x N_C = "
                              f"{DRAW_CAP}); file sha256 in sha256"),
                "failure_rule": ("any RuntimeError from simulate is a failed draw, replaced by the "
                                 "next draw of the same stream"),
                "seed_derivation": SEED_DERIVATION,
                "roadrunner_version": sys.modules["roadrunner"].__version__,
                "numpy_version": np.__version__,
                **provenance_record(vm, mm),
                "npz_fields": {"t": "(101,)", "X": "(R, 101, S)", "species": "(S,)",
                               "full_grid_indices": "(101,)", "kept_draw_indices": "(R,)"},
                "model_ids": [s["model_id"] for s in specs], "models": recs,
                "wall_s": round(time.time() - t0, 3),
                "sha256": loaded_module_hashes(),
            }
            write_json(out / "meta.json", meta)
            print(f"wrote {rel(out)}/meta.json", flush=True)
    mm_after = li.verify_models_manifest()
    if mm_after["exit_code"] != 0 or mm_after["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("models manifest changed or failed during generation")


# ---------------------------------------------------------------------------------------------
# Configuration arrays (no roadrunner)
# ---------------------------------------------------------------------------------------------


_SRC_CACHE: dict = {}


def load_source(d: int, seed: int) -> dict:
    key = (d, seed)
    if key not in _SRC_CACHE:
        out = source_dir(d, seed)
        meta = json.loads((out / "meta.json").read_text())
        arrays = {}
        for mid in meta["model_ids"]:
            with np.load(out / f"{mid}.npz") as z:
                arrays[mid] = {"t": np.asarray(z["t"]), "X": np.asarray(z["X"]),
                               "species": [str(s) for s in z["species"]],
                               "kept": [int(k) for k in z["kept_draw_indices"]]}
            if arrays[mid]["kept"] != list(meta["models"][mid]["kept_draw_indices"]):
                raise SystemExit(f"{rel(out)}/{mid}: npz kept indices differ from meta.json")
        _SRC_CACHE[key] = {"meta": meta, "arrays": arrays, "path": rel(out)}
    return _SRC_CACHE[key]


def build_config(t_src: np.ndarray, x_src: np.ndarray, m: int, n: int) -> dict:
    """(t, X, dXdt) of configuration (M = m, N = n) from the 101-time source arrays."""
    qp, k = lv.m_grid(m)
    if qp % SRC_STRIDE:
        raise ValueError(f"M = {m}: stride {qp} is not a multiple of {SRC_STRIDE}")
    sel = np.arange(0, SRC_IDX.size, qp // SRC_STRIDE)
    if not np.array_equal(SRC_IDX[sel], np.arange(0, M_FULL, qp)):
        raise AssertionError("source selection differs from the M-point grid")
    if x_src.shape[0] < n:
        raise ValueError(f"source has {x_src.shape[0]} replicates, N = {n}")
    t_m, x_m = t_src[sel], x_src[:n][:, sel, :]
    dx = lv.central_h1(t_m, x_m)
    return {"t": t_m[k::k], "X": x_m[:, k::k, :], "dXdt": dx[:, k::k, :], "qp": qp, "k": k}


# ---------------------------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------------------------


def model_tables() -> tuple[dict, dict]:
    raw = json.loads(MODELS_PATH.read_text())["models"]
    strata = {m["model_id"]: m["stratum"] for m in raw}
    return strata, {s["model_id"]: s for s in li.model_specs()}


def config_model_record(src_rec: dict, n: int, m: int, d: int, qp: int, k: int, check: dict,
                        src_path: str) -> dict:
    kept_all = list(src_rec["kept_draw_indices"])
    kept = kept_all[:n]
    draws = int(kept[-1]) + 1
    failed = [int(j) for j in src_rec["failed_draw_indices"] if j < draws]
    if draws - n != len(failed):
        raise SystemExit(f"{src_rec['model_id']}: draw bookkeeping inconsistent")
    rec = {key: src_rec[key] for key in ("stop", "species", "species_units",
                                         "sbml_initial_values")}
    rec.update({"draws": draws, "failures": len(failed), "replicates": n, "shortfall": 0,
                "draw_cap": li.DRAW_CAP_FACTOR * n, "within_draw_cap": draws <= li.DRAW_CAP_FACTOR * n,
                "kept_draw_indices": kept, "failed_draw_indices": failed,
                "failure_reasons_source": src_rec["failure_reasons"],
                "failure_reasons_note": "counts over all draws of the N = 100 source sample"})
    if src_rec["kind"] == "models_json":
        rec["models_json_index"] = src_rec["models_json_index"]
    else:
        for key in ("candidates_gate_order_index", "removed_initial_assignments_in_memory",
                    "sbml_path", "sbml_sha256"):
            rec[key] = src_rec[key]
    rec.update({"stratum": src_rec["stratum"], "seed": src_rec["seed"],
                "draw_stream": src_rec["draw_stream"], "t_end": float(src_rec["stop"]),
                "replicates_used": n,
                "derivation": (f"first {n} kept replicates of the d = {d} source; full-grid states "
                               f"at indices 0, {qp}, ..., {M_FULL - 1} ({m} times); central_h1 on "
                               f"that {m}-point grid; retained M-grid rows {k}, {2 * k}, ..., "
                               f"{m - 1}"),
                "level_source": src_path, "check": check, "full_grid_stride": qp,
                "retained_stride": k, "source_stride": qp // SRC_STRIDE})
    return rec


def write_config(m: int, n: int, d: int, tables, vm: dict, mm: dict, hashes: dict,
                 command: str) -> dict:
    name = config_name(m, n, d)
    cdir = SCREEN / name
    if (cdir / "level.json").exists():
        raise SystemExit(f"{rel(cdir)}/level.json exists; remove it to regenerate")
    strata, specs = tables
    samples = {"data": {}, "data-bm": {}}
    models_public, eq_list = [], []
    for seed in ROOT_SEEDS:
        src = load_source(d, seed)
        smeta = src["meta"]
        for grp, mids in (("data", lv.MODELS_DATA), ("data-bm", lv.MODELS_BM)):
            out = cdir / grp / f"s{seed}"
            if (out / "meta.json").exists():
                raise SystemExit(f"{rel(out)}/meta.json exists")
            out.mkdir(parents=True, exist_ok=True)
            models_meta, per_model = {}, {}
            for mid in mids:
                a = src["arrays"][mid]
                c = build_config(a["t"], a["X"], m, n)
                np.savez(out / f"{mid}.npz", t=c["t"], X=c["X"], dXdt=c["dXdt"],
                         species=np.array(a["species"], dtype=np.str_))
                with np.load(out / f"{mid}.npz") as z:
                    d_w = np.array(z["dXdt"])
                    check = {"shape": list(z["X"].shape),
                             "rows_per_equation": int(z["X"].shape[0] * z["X"].shape[1]),
                             "t_identical": bool(np.array_equal(z["t"], c["t"])),
                             "X_identical": bool(np.array_equal(z["X"], c["X"])),
                             "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(d_w))),
                             "dXdt_max_abs": float(np.nanmax(np.abs(d_w)))}
                if not (check["t_identical"] and check["X_identical"]
                        and check["dXdt_nonfinite_entries"] == 0
                        and check["shape"] == [n, m - 1, len(a["species"])]):
                    raise SystemExit(f"{rel(out)}/{mid}: write check failed {check}")
                rec = config_model_record(smeta["models"][mid], n, m, d, c["qp"], c["k"], check,
                                          src["path"])
                models_meta[mid] = rec
                per_model[mid] = {key: rec[key] for key in ("draws", "failures", "replicates",
                                                            "kept_draw_indices")}
                if seed == ROOT_SEEDS[0]:
                    models_public.append({"model_id": mid,
                                          "stratum": strata.get(mid, "BioModels"),
                                          "dynamic_species": a["species"],
                                          "equations": len(a["species"]), "group": grp})
                    eq_list += [f"{mid}:{s}" for s in a["species"]]
            meta = {
                "seed": seed, "P": P_C / d, "N": n, "M": m - 1, "M_source_grid": m,
                "d": d, "scale": 1.0 / d,
                **provenance_record(vm, mm),
                "config_id": name,
                "row_set": {**lv.level_row_set("m", m), "times_per_replicate": m - 1,
                            "rows_per_equation": n * (m - 1)},
                "estimator": lv.level_estimator("m", m),
                "source_sample": {"path": src["path"], "command": smeta["command"], "seed": seed,
                                  "d": d, "P": P_C / d, "N": N_SRC, "M": M_FULL,
                                  "stored_full_grid_indices": smeta["stored_full_grid_indices"],
                                  "draw_cap": smeta["draw_cap"], "generator": smeta["generator"],
                                  "source_sha256": smeta["sha256"]},
                "roadrunner_version": smeta["roadrunner_version"],
                "numpy_version": np.__version__,
                "simulation": "none by this command; t and X are the source sample arrays",
                "seed_derivation": SEED_DERIVATION,
                "protocol": {
                    "initial_conditions": "SBML initial value * (1 + u / d), u ~ U(-0.25, 0.25) "
                                          "per species per draw",
                    "times": f"numpy.linspace(0, stop, 1601) at full-grid indices 0, "
                             f"{c['qp']}, ..., 1600 ({m} times)",
                    "replicates": f"the first {n} kept draws of the N = 100 source",
                    "draw_cap": f"source: {DRAW_CAP} draws per model; configuration: 10 x N "
                                "(within_draw_cap per model)",
                    "failure": "any RuntimeError from simulate counts as a failed draw; replaced "
                               "by the next draw of the same stream",
                    "targets": "central_h1 estimate from the configuration's own t and X only; "
                               "roadrunner rates not computed"},
                "sha256": hashes,
                "npz_fields": {"t": f"({m - 1},)", "X": f"(R, {m - 1}, S)",
                               "dXdt": f"(R, {m - 1}, S)", "species": "(S,)"},
                "command": command, "axis": "screen",
                "level_name": name, "value": {"M": m, "N": n, "d": d},
                "reference_control_sample": f"{PC_CONTROL}/{grp}/s{seed}",
                "model_ids": list(mids), "models": models_meta,
            }
            write_json(out / "meta.json", meta)
            samples[grp][f"s{seed}"] = {"path": rel(out), "seed": seed, "source": src["path"],
                                        "per_model": per_model}
    level = {
        "axis": "screen", "level_name": name, "config_id": name,
        "value": {"M": m, "N": n, "d": d}, "control_value": {"M": M_FULL, "N": 10, "d": 1},
        "control": PC_CONTROL,
        "control_note": "perturb-d has no control yet; the reference is perturb-c's control",
        "P": P_C / d, "d": d, "scale": 1.0 / d, "N": n, "M": m,
        "row_set": lv.level_row_set("m", m),
        "times_per_replicate": m - 1, "rows_per_equation": n * (m - 1),
        "estimator": lv.level_estimator("m", m),
        "model_list": list(lv.MODELS_DATA) + list(lv.MODELS_BM), "models": models_public,
        "equations": len(eq_list), "equation_list": eq_list,
        "root_seeds": list(ROOT_SEEDS),
        "seed_record": {mid: seed_record(specs[mid], 0, d) | {"root_seed": list(ROOT_SEEDS)}
                        for mid in list(lv.MODELS_DATA) + list(lv.MODELS_BM)},
        "samples": samples["data"], "samples_bm": samples["data-bm"],
        "samples_note": ("samples: the data/models.json models (srcontrol.perturb_c_fit, "
                         "srcontrol.perturb_c_target_error --level); samples_bm: BIOMD0000001047, "
                         "BIOMD0000000900 (srcontrol.perturb_c_bm_fit, "
                         "srcontrol.perturb_c_level target-error-bm); per_model draws = index of "
                         "the N-th kept draw + 1, failures = failed draws before it"),
        **provenance_record(vm, mm), "sha256": hashes, "command": command,
    }
    write_json(cdir / "level.json", level)
    return level


def verify_config_dir(m: int, n: int, d: int) -> list[str]:
    cdir = SCREEN / config_name(m, n, d)
    problems = []
    if not (cdir / "level.json").is_file():
        return [f"{rel(cdir)}: no level.json"]
    for seed in ROOT_SEEDS:
        for grp, mids in (("data", lv.MODELS_DATA), ("data-bm", lv.MODELS_BM)):
            out = cdir / grp / f"s{seed}"
            if not (out / "meta.json").is_file():
                problems.append(f"{rel(out)}: no meta.json")
            found = sorted(p.stem for p in out.glob("*.npz"))
            if found != sorted(mids):
                problems.append(f"{rel(out)}: npz {found}")
                continue
            for mid in mids:
                with np.load(out / f"{mid}.npz") as z:
                    shp = z["X"].shape
                    if shp[0] != n or shp[1] != m - 1 or z["t"].shape != (m - 1,) \
                            or z["dXdt"].shape != shp:
                        problems.append(f"{rel(out)}/{mid}: shape {shp}")
    return problems


def dir_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += (Path(root) / f).stat().st_size
    return total


def selection_check(m: int, n: int, d: int) -> dict:
    import srcontrol.perturb_c_bm_fit as pcbf       # imports srcontrol.fit; pysr is not imported
    import srcontrol.perturb_c_fit as pcf
    cdir = SCREEN / config_name(m, n, d)
    a = pcf.selected_pairs(cdir / "data" / "s80007")
    b = pcbf.selected_pairs(cdir / "data-bm" / "s80007")
    if "pysr" in sys.modules:
        raise SystemExit("pysr imported by the selection check")
    return {"configuration": config_name(m, n, d),
            "perturb_c_fit": {"sample": rel(cdir / "data" / "s80007"), "equations": len(a),
                              "expected": 30, "pairs": a},
            "perturb_c_bm_fit": {"sample": rel(cdir / "data-bm" / "s80007"), "equations": len(b),
                                 "expected": 7, "pairs": b},
            "ok": len(a) == 30 and len(b) == 7,
            "rule": "selected_pairs of each wrapper (srcontrol.fit.select_equations over the "
                    "models whose npz is present), without fitting"}


def configs(command: str) -> None:
    assert "roadrunner" not in sys.modules and "pysr" not in sys.modules
    t0 = time.time()
    vm, mm = manifests()
    tables = model_tables()
    hashes = loaded_module_hashes()
    todo = all_configs()
    if len(todo) != 164:
        raise SystemExit(f"{len(todo)} configurations, expected 164")
    for i, (m, n, d) in enumerate(todo):
        write_config(m, n, d, tables, vm, mm, hashes, command)
        print(f"[{i + 1}/{len(todo)}] wrote {config_name(m, n, d)}", flush=True)
    sel = selection_check(*todo[0])
    problems = [p for cfg in todo for p in verify_config_dir(*cfg)]
    hashes_end = loaded_module_hashes()
    record(command, vm, mm, hashes, hashes_end, sel, problems, todo,
           round(time.time() - t0, 1))


# ---------------------------------------------------------------------------------------------
# Generation record
# ---------------------------------------------------------------------------------------------


def record(command: str, vm: dict, mm: dict, hashes: dict, hashes_end: dict,
           sel: dict, problems: list, todo: list, wall_s: float) -> None:
    source_cmds, failures, src_hashes, src_wall = [], [], {}, {}
    for d in D_SET:
        for seed in ROOT_SEEDS:
            meta = json.loads((source_dir(d, seed) / "meta.json").read_text())
            if meta["command"] not in source_cmds:
                source_cmds.append(meta["command"])
            src_hashes.update(meta["sha256"])
            src_wall[f"d{d}/s{seed}"] = meta["wall_s"]
            for mid, r in meta["models"].items():
                if r["failures"]:
                    failures.append({"d": d, "seed": seed, "model_id": mid, "draws": r["draws"],
                                     "failures": r["failures"], "replicates": r["replicates"],
                                     "failure_reasons": r["failure_reasons"]})
    all_hashes = {**src_hashes, **hashes, **hashes_end}
    current = {f: sha256_file(REPO_ROOT / f) for f in all_hashes}
    changed = sorted(f for f in all_hashes
                     if any(h.get(f, current[f]) != current[f]
                            for h in (src_hashes, hashes, hashes_end)))
    du = subprocess.run(["du", "-sk", str(SCREEN)], capture_output=True, text=True)
    screen_kb = int(du.stdout.split()[0]) if du.returncode == 0 else None
    mine_bytes = dir_bytes(SOURCE) + sum(dir_bytes(SCREEN / config_name(*c)) for c in todo)
    configs_written = sorted(config_name(*c) for c in todo)
    script_sha256 = {f: current[f] for f in sorted(all_hashes)}
    gen = {
        "commands": source_cmds + [command],
        "configurations": {"written": len(todo), "names": configs_written,
                           "not_written_reused": {config_name(*k): v for k, v in REUSED.items()},
                           "verification_problems": problems,
                           "rule": "each has level.json and 3 seeds x (8 data + 2 data-bm) npz, "
                                   "X shape (N, M - 1, S)"},
        "source": {"root": rel(SOURCE), "samples": len(D_SET) * len(ROOT_SEEDS),
                   "models_per_sample": 10, "replicates": N_SRC, "draw_cap": DRAW_CAP,
                   "wall_s": src_wall},
        "models_with_failures": failures,
        "selection_check": sel,
        "disk": {"screen_du_kb": screen_kb, "screen_du_command": f"du -sk {rel(SCREEN)}",
                 "t1_bytes_apparent": mine_bytes,
                 "t1_scope": "runs/perturb-d/screen/source plus the 164 configuration directories"},
        "seed_record": {"root_seeds": list(ROOT_SEEDS), "derivation": SEED_DERIVATION,
                        "scale": {f"d{d}": 1.0 / d for d in D_SET},
                        "pysr_random_state": None},
        **provenance_record(vm, mm), "sha256": script_sha256,
        "sha256_unchanged_across_commands": not changed, "sha256_changed": changed,
        "configs_wall_s": wall_s,
    }
    write_json(SCREEN / "generation.json", gen)
    lines = [
        "# Screen sample generation", "",
        "Commands, in order:", "", "```"] + gen["commands"] + ["```", "",
        f"Data provenance: data/verify_manifest.py exit {vm['exit_code']}, "
        f"manifest_hash `{vm['manifest_hash']}`; "
        f"runs/perturb-c/models/ manifest_hash `{mm['manifest_hash']}`.", "",
        f"Configurations written: {len(todo)} (verification problems: {len(problems)}). "
        f"Not written (perturb-c m levels reused in place): "
        + ", ".join(sorted(gen["configurations"]["not_written_reused"])) + ".", "",
        f"Fit-wrapper equation selection on {sel['configuration']} s80007: perturb_c_fit "
        f"{sel['perturb_c_fit']['equations']}, perturb_c_bm_fit "
        f"{sel['perturb_c_bm_fit']['equations']}.", "",
        "Source draws, failures and replicates (N = 100 source, cap 1000) for every model with a "
        "failure:", "", "| d | seed | model | draws | failures | replicates |",
        "|---|---|---|---|---|---|"]
    lines += [f"| {f['d']} | {f['seed']} | {f['model_id']} | {f['draws']} | {f['failures']} | "
              f"{f['replicates']} |" for f in failures]
    lines += ["", f"Disk: `du -sk {rel(SCREEN)}` = {screen_kb} KB (includes any files other "
              f"steps wrote there); files of this generator (source + 164 configurations) {mine_bytes} bytes "
              "apparent size.", "",
              f"Script sha256: every srcontrol module loaded by the source and configs commands, "
              f"in `{rel(SCREEN / 'generation.json')}` (unchanged across commands: "
              f"{not changed}). `{MODULE}` "
              f"`{current.get(MODULE)}`; `srcontrol/estimate.py` "
              f"`{current.get('srcontrol/estimate.py')}`.", "",
              "Random seeds: root seeds 80007, 80008, 80009; " + SEED_DERIVATION + "; scale 1/d; no PySR "
              "random_state (no fit run).", ""]
    (SCREEN / "generation.md").write_text("\n".join(lines))
    print(f"wrote {rel(SCREEN / 'generation.json')}, generation.md; "
          f"problems {len(problems)}; selection "
          f"{sel['ok']}; changed modules {changed}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_d_screen", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("source")
    s.add_argument("--d", type=int, nargs="+", default=list(D_SET))
    sub.add_parser("configs")
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_d_screen"]
                       + list(sys.argv[1:] if argv is None else argv))
    if args.cmd == "source":
        bad = [d for d in args.d if d not in D_SET]
        if bad:
            ap.error(f"--d values {bad} not in {D_SET}")
        generate_sources(args.d, command)
    else:
        configs(command)
    assert "pysr" not in sys.modules
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
