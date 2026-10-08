"""perturb-c level generator for the integrating axes p and window.

    .venv/bin/python -m srcontrol.perturb_c_level_int generate --axis <p|window> --d <d> \\
        --level <name>
        # writes runs/perturb-c/<axis>/<name>/data/s<seed>/<model_id>.npz, meta.json (8 models),
        #        runs/perturb-c/<axis>/<name>/data-bm/s<seed>/<model_id>.npz, meta.json (1047, 900),
        #        runs/perturb-c/<axis>/<name>/level.json
    .venv/bin/python -m srcontrol.perturb_c_level_int target-error-bm --level <level dir>
        # writes <level dir>/data-bm/target_error.json and .txt

The control: runs/perturb-c/control/cd-p25-n10-m1601-no_t0_thin, model set
runs/perturb-c/control/model_set.json#adopted_model_set (10 models, 37 equations). P_c = 25,
N = 10, M = 1601 uniform times on [0, stop], dXdt = srcontrol.estimate central_h1 (interior central
at h = dt, one-sided second-order ends) on the full 1601-point grid, then row set no_t0_thin
(t[4::4], X[:, 4::4], dXdt[:, 4::4]; 400 retained times).

A level changes exactly one property of that control:

  p       P = 25/d. Draw stream unchanged: each draw u = rng.uniform(-P_c/100, P_c/100, size=S),
          exactly as srcontrol.synth.generate_model / srcontrol.perturb_c_candidates_gate
          .draw_trajectories draw it, then u / d; x0 = base * (1 + u / d). d = 1 reproduces the
          control draw bitwise. A draw that fails to integrate (any RuntimeError from simulate,
          for example CVODE failure on part of the draws of BIOMD0000000292) is replaced by the next draw of the same stream, capped at 10 x N draws per model per
          sample. Times numpy.linspace(0, stop, 1601).
  window  times numpy.linspace(0, stop/d, 1601). The control draws: replicate r uses the initial
          condition of the control's r-th kept draw (the control's kept_draw_indices; draws the
          control rejected are drawn from the stream, not integrated, and recorded as
          control_rejected_draw_indices). A kept control draw that fails on the new window is
          recorded as a failure and its replicate slot is filled by the next draws of the same
          stream after the control's last draw, in slot order, capped at 10 x N draws in total.

Draw streams (unchanged): data/models.json models, numpy.random.SeedSequence(seed).spawn(20) child i
for the i-th model of data/models.json (srcontrol.perturb_c_synth); BioModels models,
SeedSequence(seed).spawn(27) child 20 + i for the i-th model of candidates_gate.json order
(srcontrol.perturb_c_bm_synth). Simulators: srcontrol.synth.ModelSimulator (data/models.json
models) and srcontrol.perturb_c_candidates_gate.CandidateSimulator (BioModels models), imported
unchanged; each simulator object is kept alive while its integrator is used (roadrunner 2.10.0
segfaults otherwise). roadrunner rates are not computed: the stored dXdt is the central_h1 estimate
from t and X only.

The level layout is the control's: data/s<seed> holds the eight data/models.json models (read by
srcontrol.perturb_c_fit and srcontrol.perturb_c_target_error), data-bm/s<seed> holds BIOMD0000001047
and BIOMD0000000900 (read by srcontrol.perturb_c_bm_fit and srcontrol.perturb_c_bm_score). level.json
"samples" is the control's per-seed dict for data/ (path, seed, source, per_model draws/failures/
replicates); "samples_bm" is the same for data-bm/.

Target error of a level:
    .venv/bin/python -m srcontrol.perturb_c_target_error --level runs/perturb-c/<axis>/<name>
    .venv/bin/python -m srcontrol.perturb_c_level_int target-error-bm --level runs/perturb-c/<axis>/<name>
The second calls srcontrol.perturb_c_bm_control.target_error (the function that wrote the control's
<cfg>/data-bm/target_error.json), unchanged, and replaces only the descriptive fields task, command,
axis, level_name and level_dir of its result.

Provenance: data/verify_manifest.py exit 0 and manifest_hash, and the runs/perturb-c/models/ manifest
hash (92c9a97d...), in every meta.json and level.json. Root seeds 80007-80009 and each model's
child seed record with every sample (no noise, no estimator seed). sha256 of this module and of
every reused module in meta.json and level.json. Reads no deposited equation outside
target-error-bm. Never imports pysr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from srcontrol.estimate import ESTIMATOR_RANDOMNESS, Estimator, specs
from srcontrol.gap_report import verify_manifest
from srcontrol.perturb_c_models_pin import MODELS_DIR
from srcontrol.perturb_c_models_pin import verify as verify_models_manifest
from srcontrol.recovery import MODELS_PATH, REPO_ROOT
from srcontrol.score import _clean

# roadrunner (through srcontrol.synth and srcontrol.perturb_c_candidates_gate) is imported inside
# integrate() / generate_level() only, so that target-error-bm runs in a process
# without roadrunner (srcontrol.perturb_c_bm_control asserts its absence).
assert "pysr" not in sys.modules
DRAW_CAP_FACTOR = 10          # srcontrol.synth.DRAW_CAP_FACTOR, checked in integrate()

AXES = ("p", "window")
P_C = 25.0
N_C = 10
M_C = 1601
K_THIN = 4
THIN = slice(K_THIN, None, K_THIN)
ROOT_SEEDS = (80007, 80008, 80009)
CONFIG_ID = "cd-p25-n10-m1601-no_t0_thin"
RUNS = REPO_ROOT / "runs" / "perturb-c"
CONTROL_DIR = RUNS / "control"
CONTROL_LEVEL = CONTROL_DIR / CONFIG_ID
MODEL_SET = CONTROL_DIR / "model_set.json"
PILOT_SRC = CONTROL_DIR / "pilot" / "samples"
BM_SRC = CONTROL_DIR / "bm-screen" / "samples"
GATE = MODELS_DIR / "candidates_gate.json"
MJ_MODELS = ("BIOMD0000000156", "BIOMD0000000229", "BIOMD0000000275", "BIOMD0000000292",
             "BIOMD0000000413", "BIOMD0000001023", "BIOMD0000000891", "BIOMD0000000897")
BM_MODELS = ("BIOMD0000001047", "BIOMD0000000900")
MJ_SPAWN = 20
BM_SPAWN = 27
BM_BASE = 20
SPEC_ID = "central_h1"
MODELS_MANIFEST_EXPECTED = "92c9a97d63fc5dfda553eadc37b3fb2d259dcfbdc61c8f60ece31eefb2590017"
TE_SHA_EXPECTED = "264aad3972e6bdbcc1ec5b5d69cc06ef4270c7a529ce7d26d275a7c5061392fd"
SCRIPT_FILES = ("srcontrol/perturb_c_level_int.py", "srcontrol/estimate.py",
            "srcontrol/perturb_c_synth.py", "srcontrol/perturb_c_bm_synth.py",
            "srcontrol/perturb_c_candidates_gate.py", "srcontrol/perturb_c_models_pin.py",
            "srcontrol/synth.py", "srcontrol/recovery.py", "srcontrol/perturb_c_target_error.py",
            "srcontrol/perturb_target_error.py", "srcontrol/perturb_c_bm_control.py",
            "srcontrol/perturb_c_fit.py", "srcontrol/perturb_c_bm_fit.py",
            "srcontrol/perturb_c_bm_score.py")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def script_hashes() -> dict:
    return {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2) + "\n")


def check_manifests() -> tuple[dict, dict]:
    vm = verify_manifest()
    if vm["exit_code"] != 0:
        raise SystemExit("data/verify_manifest.py failed:\n" + vm["output"])
    mm = verify_models_manifest()
    if mm["exit_code"] != 0 or mm["manifest_hash"] != MODELS_MANIFEST_EXPECTED:
        raise SystemExit(f"runs/perturb-c/models/ manifest check failed: {mm}")
    return vm, mm


# ---------------------------------------------------------------------------------------------
# Model set and draw streams
# ---------------------------------------------------------------------------------------------


def model_specs() -> list[dict]:
    """The 10 models of the model set: data/models.json models in file order, then BioModels models in
    candidates_gate.json order, each with its record, simulator class and draw-stream child."""
    adopted = json.loads(MODEL_SET.read_text())["adopted_model_set"]["models"]
    if sorted(adopted) != sorted(MJ_MODELS + BM_MODELS):
        raise SystemExit(f"adopted model set {adopted} differs from {MJ_MODELS + BM_MODELS}")
    all_mj = json.loads(MODELS_PATH.read_text())["models"]
    if len(all_mj) != MJ_SPAWN:
        raise SystemExit(f"data/models.json has {len(all_mj)} models, expected {MJ_SPAWN}")
    gate = json.loads(GATE.read_text())
    if BM_BASE + len(gate["order"]) != BM_SPAWN:
        raise SystemExit("candidates_gate.json order length differs from 7")
    out = []
    for i, m in enumerate(all_mj):
        if m["model_id"] in MJ_MODELS:
            out.append({"model_id": m["model_id"], "kind": "models_json", "record": m,
                        "spawn": MJ_SPAWN, "child_index": i, "subdir": "data"})
    for i, mid in enumerate(gate["order"]):
        if mid in BM_MODELS:
            if mid not in gate["pass"]:
                raise SystemExit(f"{mid} not gate-passed")
            out.append({"model_id": mid, "kind": "biomodels",
                        "record": gate["models"][mid]["models_json_record"],
                        "spawn": BM_SPAWN, "child_index": BM_BASE + i, "subdir": "data-bm"})
    return out


def control_draw_record(spec: dict, seed: int) -> tuple[list[int], int]:
    """(kept draw indices in replicate order, draws consumed) of the control full-grid sample."""
    mid = spec["model_id"]
    if spec["kind"] == "models_json":
        meta = json.loads((PILOT_SRC / f"p25-n10-m{M_C}-s{seed}" / "meta.json").read_text())
        rec = meta["models"][mid]
        kept = list(rec["kept_draw_indices"])[:N_C]
        return kept, int(rec["draws"])
    meta = json.loads((BM_SRC / f"p25-n10-m{M_C}-s{seed}" / "meta.json").read_text())
    rec = meta["models"][mid]
    if rec["failures"] != 0:       # draw_trajectories records no kept indices
        raise SystemExit(f"{mid} s{seed}: control failures {rec['failures']}; kept indices unknown")
    return list(range(int(rec["replicates"])))[:N_C], int(rec["draws"])


def _reason(exc: Exception) -> str:
    return (str(exc).strip().splitlines() or ["(empty message)"])[0][:300]


def integrate(spec: dict, axis: str, d: float, seed: int) -> tuple[dict, np.ndarray, np.ndarray,
                                                                   list[str]]:
    """Full-grid t (M_C,) and X (R, M_C, S) for one model and sample at axis value d."""
    if axis not in AXES:
        raise ValueError(axis)
    d = float(d)
    if not d >= 1.0:
        raise ValueError("d >= 1 required")
    from srcontrol.perturb_c_candidates_gate import CandidateSimulator
    from srcontrol.synth import DRAW_CAP_FACTOR as SYNTH_CAP, ModelSimulator
    if SYNTH_CAP != DRAW_CAP_FACTOR:
        raise SystemExit("srcontrol.synth.DRAW_CAP_FACTOR differs from 10")
    rec = spec["record"]
    sim = (ModelSimulator if spec["kind"] == "models_json" else CandidateSimulator)(rec)
    species = list(sim.species)
    if species != list(rec["dynamic_species"]):
        raise SystemExit(f"{spec['model_id']}: species {species} differ from dynamic_species")
    S = len(species)
    stop_c = float(rec["stop"])
    stop = stop_c if axis == "p" else stop_c / d
    t = np.linspace(0.0, stop, M_C)
    child = np.random.SeedSequence(seed).spawn(spec["spawn"])[spec["child_index"]]
    rng = np.random.default_rng(child)
    cap = DRAW_CAP_FACTOR * N_C
    lo, hi = -P_C / 100.0, P_C / 100.0
    failed, reasons = [], {}
    out = {"seed": {"root": seed, "entropy": child.entropy, "spawn_key": list(child.spawn_key),
                    "bit_generator": "PCG64", "spawn_count": spec["spawn"]}}
    if axis == "p":
        states, kept, draws = [], [], 0
        while len(states) < N_C and draws < cap:
            u = rng.uniform(lo, hi, size=S) / d
            x0 = sim.base * (1.0 + u)
            j = draws
            draws += 1
            try:
                states.append(sim.simulate(x0, t))
                kept.append(j)
            except RuntimeError as exc:
                failed.append(j)
                reasons[_reason(exc)] = reasons.get(_reason(exc), 0) + 1
        out["control_rejected_draw_indices"] = []
    else:
        ctrl_kept, ctrl_draws = control_draw_record(spec, seed)
        slots: list = [None] * len(ctrl_kept)
        rejected = []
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
            while slots[k] is None and draws < cap:
                u = rng.uniform(lo, hi, size=S)
                j = draws
                draws += 1
                try:
                    slots[k] = (j, sim.simulate(sim.base * (1.0 + u), t))
                except RuntimeError as exc:
                    failed.append(j)
                    reasons[_reason(exc)] = reasons.get(_reason(exc), 0) + 1
        filled = [s for s in slots if s is not None]
        kept = [s[0] for s in filled]
        states = [s[1] for s in filled]
        out["control_rejected_draw_indices"] = rejected
        out["control_kept_draw_indices"] = ctrl_kept
    R = len(states)
    X = np.array(states, dtype=float).reshape(R, M_C, S)
    out.update({
        "stop": stop, "stop_control": stop_c, "species": species,
        "species_units": ["amount" if a else "concentration" for a in sim.amount],
        "sbml_initial_values": sim.base.tolist(),
        "draws": draws, "failures": len(failed) + len(out["control_rejected_draw_indices"]),
        "failures_integrated_at_level": len(failed),
        "replicates": R, "shortfall": N_C - R, "draw_cap": cap,
        "kept_draw_indices": kept, "failed_draw_indices": sorted(
            failed + out["control_rejected_draw_indices"]),
        "failure_reasons": reasons,
    })
    if spec["kind"] == "biomodels":
        out["removed_initial_assignments_in_memory"] = list(sim.removed_initial_assignments)
        out["sbml_path"], out["sbml_sha256"] = rec["sbml_path"], rec["sha256"]
    else:
        out["models_json_index"] = spec["child_index"]
    out["stratum"] = rec["stratum"]
    del sim
    return out, t, X, species


def central_h1(est: Estimator, t: np.ndarray, X: np.ndarray) -> np.ndarray:
    return est.derivative(t, X)


def estimator() -> tuple[dict, Estimator]:
    spec = next(s for s in specs() if s["id"] == SPEC_ID)
    return spec, Estimator(spec, np.linspace(0.0, 1.0, M_C))


def generate_arrays(axis: str, d: float, seed: int, models: list[dict] | None = None,
                    est: Estimator | None = None) -> dict:
    """{model_id: (record, t_full, X_full, dXdt_full central_h1, species)} for one sample."""
    models = model_specs() if models is None else models
    est = estimator()[1] if est is None else est
    out = {}
    for spec in models:
        rec, t, X, species = integrate(spec, axis, d, seed)
        D = central_h1(est, t, X) if X.shape[0] else np.empty_like(X)
        out[spec["model_id"]] = (rec, t, X, D, species)
    return out


# ---------------------------------------------------------------------------------------------
# Level writer
# ---------------------------------------------------------------------------------------------


def level_dir_for(axis: str, name: str) -> Path:
    if axis not in AXES:
        raise SystemExit(f"axis must be one of {sorted(AXES)}")
    if not name or "/" in name or name in (".", "..", "pilot"):
        raise SystemExit(f"invalid level name {name!r}")
    return RUNS / axis / name


def axis_values(axis: str, d: float) -> dict:
    if axis == "p":
        return {"d": d, "P": P_C / d, "P_rule": "P = 25/d per cent: draw u ~ U(-0.25, 0.25) as the "
                "control draws it, then u / d", "window": "[0, stop]", "stop_factor": 1.0}
    return {"d": d, "P": P_C, "window": "[0, stop/d]", "stop_factor": 1.0 / d,
            "window_rule": "1601 uniform times numpy.linspace(0, stop/d, 1601); control draws"}


def write_sample(out: Path, axis: str, d: float, seed: int, arrays: dict, models: list[dict],
                 est_spec: dict, vm: dict, mm: dict, hashes: dict, command: str,
                 level_name: str) -> dict:
    if (out / "meta.json").exists():
        raise SystemExit(f"{rel(out)}/meta.json exists; remove it to regenerate")
    out.mkdir(parents=True, exist_ok=True)
    models_meta = {}
    for spec in models:
        mid = spec["model_id"]
        rec, t, X, D, species = arrays[mid]
        t_s, x_s, d_s = t[THIN], X[:, THIN, :], D[:, THIN, :]
        np.savez(out / f"{mid}.npz", t=t_s, X=x_s, dXdt=d_s,
                 species=np.array(species, dtype=np.str_))
        with np.load(out / f"{mid}.npz") as z:
            t_w, x_w, d_w = np.array(z["t"]), np.array(z["X"]), np.array(z["dXdt"])
        check = {"shape": list(x_w.shape), "rows_per_equation": int(x_w.shape[0] * x_w.shape[1]),
                 "t_identical_to_slice": bool(np.array_equal(t_w, t_s)),
                 "X_identical_to_slice": bool(np.array_equal(x_w, x_s)),
                 "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(d_w))),
                 "dXdt_max_abs": float(np.max(np.abs(d_w))) if d_w.size else None}
        if not (check["t_identical_to_slice"] and check["X_identical_to_slice"]
                and check["dXdt_nonfinite_entries"] == 0):
            raise SystemExit(f"{rel(out)}/{mid}: check failed {check}")
        r = dict(rec)
        r["replicates_used"] = int(X.shape[0])
        r["t_end"] = float(t[-1])
        r["derivation"] = (f"integrated at axis {axis} d = {d:g}; dXdt = {SPEC_ID} on the full "
                           f"{M_C}-point grid of the sample's own times, then row set no_t0_thin")
        r["check"] = check
        models_meta[mid] = r
    ids = [s["model_id"] for s in models]
    meta = {
        "command": command, "seed": seed,
        "P": float(P_C / d) if axis == "p" else float(P_C), "N": N_C, "M": int(M_C // K_THIN),
        "M_source_grid": M_C,
        "manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "models_manifest_hash": mm["manifest_hash"],
        "models_manifest_verify_exit_code": mm["exit_code"],
        "perturbation": {"axis": axis, "level_name": level_name,
                         **axis_values(axis, d), "control": CONFIG_ID},
        "config_id": CONFIG_ID,
        "row_set": {"name": "no_t0_thin",
                    "rule": "time indices 4, 8, ..., 1600 of every replicate (400 per replicate); "
                            "time index 0 and the indices between retained times are removed "
                            "after the estimate",
                    "slice": {"t": "t[4::4]", "X": "X[:, 4::4]", "dXdt": "dXdt[:, 4::4]"},
                    "times_per_replicate": M_C // K_THIN,
                    "estimator_input_times": f"all {M_C} of the sample's own measurement times; "
                                             "the slice is applied to the estimator output"},
        "estimator": {"id": est_spec["id"], "family": est_spec["family"],
                      "subfamily": est_spec["subfamily"], "params": dict(est_spec["params"]),
                      "module": "srcontrol/estimate.py", "random_component": ESTIMATOR_RANDOMNESS},
        "roadrunner_version": sys.modules["roadrunner"].__version__,
        "numpy_version": np.__version__,
        "seed_derivation": ("data/models.json models: numpy.random.SeedSequence(seed).spawn(20) "
                            "child i = i-th model of data/models.json; BioModels models: "
                            "SeedSequence(seed).spawn(27) child 20 + i = i-th model of "
                            "candidates_gate.json order; each draw takes rng.uniform(-0.25, 0.25, "
                            "size=S) from default_rng(child)"),
        "protocol": {
            "initial_conditions": ("SBML initial value * (1 + u / d), u ~ U(-0.25, 0.25)"
                                   if axis == "p" else
                                   "the control draws: replicate r uses the control's r-th kept "
                                   "draw; control-rejected draws are not integrated"),
            "times": "numpy.linspace(0, stop, 1601)" if axis == "p"
                     else "numpy.linspace(0, stop/d, 1601)",
            "draw_cap": f"{DRAW_CAP_FACTOR} x N draws per model",
            "failure": "any RuntimeError from simulate counts as a failed draw; replaced by the next "
                       "draw of the same stream",
            "targets": f"{SPEC_ID} estimate from t and X only; roadrunner rates not computed",
        },
        "sha256": hashes, "model_ids": ids,
        "npz_fields": {"t": "(400,)", "X": "(R, 400, S)", "dXdt": "(R, 400, S)", "species": "(S,)"},
        "models": models_meta,
    }
    write_json(out / "meta.json", meta)
    return {"path": rel(out), "seed": seed,
            "source": f"integrated by srcontrol.perturb_c_level_int ({axis}, d = {d:g}); no "
                      "full-grid sample is stored",
            "per_model": {mid: {k: models_meta[mid][k] for k in ("draws", "failures",
                                                                  "replicates")}
                          for mid in ids}}


def generate_level(axis: str, d: float, name: str, command: str) -> Path:
    level_dir = level_dir_for(axis, name)
    if (level_dir / "level.json").exists():
        raise SystemExit(f"{rel(level_dir)}/level.json exists; remove it to regenerate")
    vm, mm = check_manifests()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}", flush=True)
    hashes = script_hashes()
    if hashes["srcontrol/perturb_c_target_error.py"] != TE_SHA_EXPECTED:
        raise SystemExit("perturb_c_target_error.py sha256 differs from the frozen value")
    models = model_specs()
    est_spec, est = estimator()
    mj = [s for s in models if s["subdir"] == "data"]
    bm = [s for s in models if s["subdir"] == "data-bm"]
    samples, samples_bm = {}, {}
    for seed in ROOT_SEEDS:
        arrays = generate_arrays(axis, d, seed, models, est)
        samples[f"s{seed}"] = write_sample(level_dir / "data" / f"s{seed}", axis, d, seed, arrays,
                                           mj, est_spec, vm, mm, hashes, command, name)
        samples_bm[f"s{seed}"] = write_sample(level_dir / "data-bm" / f"s{seed}", axis, d, seed,
                                              arrays, bm, est_spec, vm, mm, hashes, command, name)
        for s in (samples, samples_bm):
            for mid, pm in s[f"s{seed}"]["per_model"].items():
                print(f"s{seed} {mid}: draws {pm['draws']} failures {pm['failures']} "
                      f"replicates {pm['replicates']}", flush=True)
    mm_after = verify_models_manifest()
    if mm_after["exit_code"] != 0 or mm_after["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("models manifest changed or failed during generation")
    eqs = [f"{s['model_id']}:{e['variable']}" for s in models for e in s["record"]["equations"]]
    level = {
        "axis": axis, "level_name": name,
        **axis_values(axis, d), "N": N_C, "M": M_C, "control": rel(CONTROL_LEVEL),
        "row_set": {"name": "no_t0_thin", "slice": {"t": "t[4::4]", "X": "X[:, 4::4]",
                                                    "dXdt": "dXdt[:, 4::4]"}},
        "times_per_replicate": M_C // K_THIN, "rows_per_equation_nominal": N_C * (M_C // K_THIN),
        "estimator": {"id": est_spec["id"], "family": est_spec["family"],
                      "subfamily": est_spec["subfamily"], "params": dict(est_spec["params"]),
                      "module": "srcontrol/estimate.py",
                      "grid": f"the full {M_C}-point grid of the sample's own times; the row-set "
                              "slice is applied to its output",
                      "random_component": ESTIMATOR_RANDOMNESS},
        "model_list": [s["model_id"] for s in models],
        "models": [{"model_id": s["model_id"], "subdir": s["subdir"],
                    "dynamic_species": s["record"]["dynamic_species"],
                    "equations": len(s["record"]["equations"])} for s in models],
        "equations": len(eqs), "equation_list": eqs,
        "root_seeds": list(ROOT_SEEDS), "samples": samples, "samples_bm": samples_bm,
        "manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "models_manifest_hash": mm_after["manifest_hash"],
        "models_manifest_verify_exit_code": mm_after["exit_code"],
        "sha256": hashes, "command": command,
        "target_error_commands": [
            f".venv/bin/python -m srcontrol.perturb_c_target_error --level {rel(level_dir)}",
            f".venv/bin/python -m srcontrol.perturb_c_level_int target-error-bm --level "
            f"{rel(level_dir)}"],
    }
    write_json(level_dir / "level.json", level)
    print(f"wrote {rel(level_dir / 'level.json')}", flush=True)
    return level_dir


# ---------------------------------------------------------------------------------------------
# data-bm target error (srcontrol.perturb_c_bm_control.target_error, unchanged)
# ---------------------------------------------------------------------------------------------


def target_error_bm(level_dir: Path, command: str) -> Path:
    import srcontrol.perturb_c_bm_control as bmc          # no pysr, no roadrunner use
    from srcontrol.perturb_c_target_error import text_report
    level = json.loads((level_dir / "level.json").read_text())
    vm, mm = check_manifests()
    hashes = {f: sha256_file(REPO_ROOT / f) for f in bmc.SCRIPT_FILES}
    hashes["srcontrol/perturb_c_level_int.py"] = sha256_file(REPO_ROOT /
                                                             "srcontrol/perturb_c_level_int.py")
    if hashes["srcontrol/perturb_c_target_error.py"] != bmc.TE_SHA_EXPECTED:
        raise SystemExit("perturb_c_target_error.py sha256 differs from the frozen value")
    gate = json.loads(GATE.read_text())
    cands = [gate["models"][m]["models_json_record"] for m in gate["order"] if m in BM_MODELS]
    samples = {k: {"path": v["path"], "seed": v["seed"]} for k, v in level["samples_bm"].items()}
    for v in samples.values():
        meta = json.loads((REPO_ROOT / v["path"] / "meta.json").read_text())
        if meta["manifest_hash"] != vm["manifest_hash"]:
            raise SystemExit(f"{v['path']}: manifest_hash differs from data/")
    te = bmc.target_error({"config_id": CONFIG_ID}, samples, cands, vm, mm, hashes, command)
    te.update({"command": command, "axis": level.get("axis"),
               "level_name": f"{level.get('level_name')}/data-bm",
               "level_dir": rel(level_dir / "data-bm"),
               "fields_replaced": ["command", "axis", "level_name", "level_dir"]})
    out = level_dir / "data-bm" / "target_error.json"
    write_json(out, te)
    try:
        out.with_suffix(".txt").write_text(text_report(te))
    except (KeyError, TypeError) as exc:
        print(f"text_report skipped ({exc!r})", flush=True)
    print(f"wrote {rel(out)}", flush=True)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_c_level_int",
                                 description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--axis", required=True, choices=sorted(AXES))
    g.add_argument("--d", type=float, required=True)
    g.add_argument("--level", required=True, help="level name under runs/perturb-c/<axis>/")
    t = sub.add_parser("target-error-bm")
    t.add_argument("--level", required=True, help="level directory holding level.json")
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_c_level_int"]
                       + list(sys.argv[1:] if argv is None else argv))
    if args.cmd == "generate":
        if args.d < 1:
            ap.error("--d must be >= 1")
        generate_level(args.axis, args.d, args.level, command)
    else:
        level_dir = (REPO_ROOT / args.level).resolve()
        root = RUNS.resolve()
        if root not in level_dir.parents:
            ap.error("--level must be under runs/perturb-c/")
        target_error_bm(level_dir, command)
    assert "pysr" not in sys.modules
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
