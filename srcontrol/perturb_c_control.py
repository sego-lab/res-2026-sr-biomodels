"""perturb-c central-difference control samples for the declared configurations.

    .venv/bin/python -m srcontrol.perturb_c_control [--count 3]

Reads runs/perturb-c/control/baseline.json configuration_order and takes its first
--count entries (all of them if fewer). For each taken configuration (P, N, M, row set, replacement
set), config_id = cd-p<P>-n<N>-m<M>-<row_set>, and for each root seed 80007-80009 it writes

    runs/perturb-c/control/<config_id>/data/s<seed>/<model_id>.npz   t, X, dXdt, species
    runs/perturb-c/control/<config_id>/data/s<seed>/meta.json
    runs/perturb-c/control/<config_id>/level.json

holding only the configuration's 10-model set (the six retained stratum A models plus its
replacement set), in data/models.json order. Source: the pilot sample
runs/perturb-c/control/pilot/samples/p<P>-n10-m<M>-s<seed>/ (written by srcontrol.perturb_c_synth).
t and X are the pilot arrays (first N replicates); dXdt is replaced by srcontrol.estimate's
central_h1 estimate (second-order central difference at h = dt, one-sided second-order ends)
formed on the full M-point grid of the sample's own times from t and X only,
then t, X and dXdt are sliced on the time axis to the configuration's row set:

    all       unsliced
    no_t0     t[1:],    X[:, 1:],    dXdt[:, 1:]
    interior  t[1:-1],  X[:, 1:-1],  dXdt[:, 1:-1]

meta.json "M" is the number of stored times per replicate after the slice (the convention of
runs/perturb-b/control/gp_ls0.05_no_t0); "M_source_grid" is the configuration's M.

Provenance: data/verify_manifest.py exit code and manifest_hash in every level.json and meta.json;
the root seed with every sample and the pilot's per-model seed records carried through (the
estimator has no random component); sha256 of srcontrol/perturb_c_control.py,
srcontrol/perturb_c_fit.py, srcontrol/fit.py, srcontrol/estimate.py, srcontrol/perturb_c_synth.py
and runs/g4/configs/c13.json in level.json and meta.json.

This module reads no deposited equation and imports neither pysr nor
roadrunner (asserted).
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
from srcontrol.recovery import MODELS_PATH, REPO_ROOT
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

CONTROL_DIR = REPO_ROOT / "runs" / "perturb-c" / "control"
BASELINE = CONTROL_DIR / "baseline.json"
PILOT_SAMPLES = CONTROL_DIR / "pilot" / "samples"
ROOT_SEEDS = (80007, 80008, 80009)
RETAINED = ("BIOMD0000000156", "BIOMD0000000229", "BIOMD0000000275", "BIOMD0000000292",
            "BIOMD0000000413", "BIOMD0000001023")
SPEC_ID = "central_h1"
C13_SHA256 = "3d0c7485ea4c8a614a539ddfee104bccb0ba95b931dae0daa50d89502824d4bc"
SCRIPT_FILES = ("srcontrol/perturb_c_control.py", "srcontrol/perturb_c_fit.py", "srcontrol/fit.py",
            "srcontrol/estimate.py", "srcontrol/perturb_c_synth.py", "runs/g4/configs/c13.json")
ROW_SET_RULES = {
    "all": {"rule": "every measurement time", "slice": {"t": "t", "X": "X", "dXdt": "dXdt"}},
    "no_t0": {"rule": "time index 0 of every replicate removed",
              "slice": {"t": "t[1:]", "X": "X[:, 1:]", "dXdt": "dXdt[:, 1:]"}},
    "interior": {"rule": "time indices 0 and M-1 of every replicate removed",
                 "slice": {"t": "t[1:-1]", "X": "X[:, 1:-1]", "dXdt": "dXdt[:, 1:-1]"}},
}


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2) + "\n")


def row_slice(row_set: str) -> slice:
    return {"all": slice(None), "no_t0": slice(1, None), "interior": slice(1, -1)}[row_set]


def config_id(cfg: dict) -> str:
    return f"cd-p{cfg['P']}-n{cfg['N']}-m{cfg['M']}-{cfg['row_set']}"


def pilot_dir(p: int, m: int, seed: int) -> Path:
    return PILOT_SAMPLES / f"p{p}-n10-m{m}-s{seed}"


def generate_sample(cfg: dict, cid: str, seed: int, models: list[dict], spec: dict, vm: dict,
                    hashes: dict, command: str) -> dict:
    p, n, m, row_set = cfg["P"], cfg["N"], cfg["M"], cfg["row_set"]
    src = pilot_dir(p, m, seed)
    src_meta = json.loads((src / "meta.json").read_text())
    for key, want in (("P", p), ("M", m), ("seed", seed), ("manifest_hash", vm["manifest_hash"])):
        if src_meta.get(key) != want:
            raise SystemExit(f"{rel(src)}/meta.json {key} = {src_meta.get(key)!r}, expected {want!r}")
    if src_meta.get("N", 0) < n:
        raise SystemExit(f"{rel(src)}: N {src_meta.get('N')} < {n}")
    out = CONTROL_DIR / cid / "data" / f"s{seed}"
    if (out / "meta.json").exists():
        raise SystemExit(f"{rel(out)}/meta.json exists; remove it to regenerate")
    out.mkdir(parents=True, exist_ok=True)
    est = Estimator(spec, np.linspace(0.0, 1.0, m))
    sl = row_slice(row_set)
    models_meta, checks = {}, {}
    for model in models:
        mid = model["model_id"]
        with np.load(src / f"{mid}.npz") as z:
            t = np.asarray(z["t"], dtype=float)
            x_all = np.asarray(z["X"], dtype=float)
            species = [str(s) for s in z["species"]]
        if species != list(model["dynamic_species"]):
            raise SystemExit(f"{rel(src)}/{mid}: species {species} differ from dynamic_species")
        if t.size != m:
            raise SystemExit(f"{rel(src)}/{mid}: {t.size} times, expected {m}")
        rec = src_meta["models"][mid]
        if x_all.shape[0] != rec["replicates"] or rec["replicates"] < n:
            raise SystemExit(f"{rel(src)}/{mid}: {x_all.shape[0]} replicates stored, meta "
                             f"{rec['replicates']}, need {n}")
        x = x_all[:n]
        d_full = est.derivative(t, x)                        # full M-point grid, t and X only
        t_s, x_s, d_s = t[sl], x[:, sl, :], d_full[:, sl, :]
        np.savez(out / f"{mid}.npz", t=t_s, X=x_s, dXdt=d_s,
                 species=np.array(species, dtype=np.str_))
        with np.load(out / f"{mid}.npz") as z:
            t_w, x_w, d_w = np.array(z["t"]), np.array(z["X"]), np.array(z["dXdt"])
        check = {
            "shape": list(x_w.shape),
            "rows_per_equation": int(x_w.shape[0] * x_w.shape[1]),
            "t_identical_to_pilot_slice": bool(np.array_equal(t_w, t[sl])),
            "X_identical_to_pilot_slice": bool(np.array_equal(x_w, x_all[:n][:, sl, :])),
            "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(d_w))),
            "dXdt_max_abs": float(np.max(np.abs(d_w))),
        }
        if not (check["t_identical_to_pilot_slice"] and check["X_identical_to_pilot_slice"]
                and check["dXdt_nonfinite_entries"] == 0
                and check["rows_per_equation"] == cfg["rows_per_equation"]):
            raise SystemExit(f"{rel(out)}/{mid}: check failed {check}")
        checks[mid] = check
        record = {k: rec[k] for k in ("stop", "species", "species_units", "sbml_initial_values",
                                      "draws", "failures", "replicates", "shortfall", "draw_cap",
                                      "kept_draw_indices", "failed_draw_indices",
                                      "failure_reasons", "models_json_index", "stratum", "seed",
                                      "integrator") if k in rec}
        record["replicates_used"] = n
        record["replicate_indices_used"] = list(range(n))
        record["kept_draw_indices_used"] = list(rec["kept_draw_indices"][:n])
        record["t_end"] = float(t[-1])
        record["derivation"] = (f"pilot t and X (first {n} replicates); dXdt = {SPEC_ID} on the "
                                f"full {m}-point grid, then row set {row_set}")
        record["check"] = check
        models_meta[mid] = record
    meta = {
        "command": command,
        "seed": seed,
        "P": float(p),
        "N": n,
        "M": int(t_s.size),
        "M_source_grid": m,
        "manifest_hash": vm["manifest_hash"],
        "verify_manifest_exit_code": vm["exit_code"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "config_id": cid,
        "row_set": {"name": row_set, **ROW_SET_RULES[row_set],
                    "times_per_replicate": int(t_s.size),
                    "rows_per_equation": cfg["rows_per_equation"],
                    "estimator_input_times": f"all {m} of the sample's own measurement times; the "
                                             "slice is applied to the estimator output"},
        "estimator": {"id": spec["id"], "family": spec["family"], "subfamily": spec["subfamily"],
                      "params": dict(spec["params"]), "module": "srcontrol/estimate.py",
                      "random_component": ESTIMATOR_RANDOMNESS},
        "source_sample": {"path": rel(src), "command": src_meta.get("command"),
                          "seed": src_meta["seed"], "P": src_meta["P"], "N": src_meta["N"],
                          "M": src_meta["M"], "manifest_hash": src_meta["manifest_hash"],
                          "verify_manifest_exit_code": src_meta.get("verify_manifest_exit_code"),
                          "source_sha256": src_meta.get("source_sha256")},
        "roadrunner_version": src_meta.get("roadrunner_version"),
        "simulation": ("none by this generator; t and X are the pilot sample arrays written by "
                       "srcontrol.perturb_c_synth"),
        "seed_derivation": src_meta.get("seed_derivation"),
        "protocol": src_meta.get("protocol"),
        "sha256": hashes,
        "model_ids": [mm["model_id"] for mm in models],
        "npz_fields": {"t": "(M,)", "X": "(R, M, S)", "dXdt": "(R, M, S)", "species": "(S,)",
                       "M": f"{t_s.size} (row set {row_set} of the {m}-point grid)"},
        "models": models_meta,
    }
    write_json(out / "meta.json", meta)
    print(f"wrote {rel(out)}: {len(models)} models, rows/equation {cfg['rows_per_equation']}",
          flush=True)
    return {"path": rel(out), "seed": seed, "source": rel(src),
            "per_model": {mid: {k: models_meta[mid][k] for k in ("draws", "failures",
                                                                  "replicates")}
                          for mid in models_meta}}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.perturb_c_control")
    parser.add_argument("--count", type=int, default=3,
                        help="take the first COUNT entries of configuration_order")
    args = parser.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_c_control"]
                       + list(sys.argv[1:] if argv is None else argv))

    vm = verify_manifest()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}", flush=True)
    hashes = {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}
    if hashes["runs/g4/configs/c13.json"] != C13_SHA256:
        raise SystemExit(f"c13.json sha256 {hashes['runs/weak_stats/configs/c13.json']} != {C13_SHA256}")
    baseline_bytes = BASELINE.read_bytes()
    baseline = json.loads(baseline_bytes)
    order = baseline["configuration_order"]
    taken = order[:args.count]
    spec = next(s for s in specs() if s["id"] == SPEC_ID)
    all_models = json.loads(MODELS_PATH.read_text())["models"]

    for cfg in taken:
        cid = config_id(cfg)
        wanted = set(RETAINED) | set(cfg["replacement_set"])
        if len(wanted) != 10:
            raise SystemExit(f"{cid}: model set has {len(wanted)} models, expected 10")
        models = [m for m in all_models if m["model_id"] in wanted]
        models_public = [{"model_id": m["model_id"], "stratum": m["stratum"],
                          "dynamic_species": m["dynamic_species"],
                          "equations": len(m["equations"])} for m in models]
        n_eq = sum(len(m["equations"]) for m in models)
        print(f"{cid}: rank {cfg['rank']} P {cfg['P']} N {cfg['N']} M {cfg['M']} row set "
              f"{cfg['row_set']}; {len(models)} models, {n_eq} equations", flush=True)
        samples = {}
        for seed in ROOT_SEEDS:
            samples[f"s{seed}"] = generate_sample(cfg, cid, seed, models, spec, vm, hashes,
                                                  command)
        level = {
            "axis": "control",
            "level_name": cid,
            "config_id": cid,
            "pilot_config": cfg["config"],
            "baseline_rank": cfg["rank"],
            "P": cfg["P"],
            "N": cfg["N"],
            "M": cfg["M"],
            "row_set": {"name": cfg["row_set"], **ROW_SET_RULES[cfg["row_set"]]},
            "times_per_replicate": cfg["M"] - (0 if cfg["row_set"] == "all" else
                                               1 if cfg["row_set"] == "no_t0" else 2),
            "rows_per_equation": cfg["rows_per_equation"],
            "estimator": {"id": spec["id"], "family": spec["family"],
                          "subfamily": spec["subfamily"], "params": dict(spec["params"]),
                          "module": "srcontrol/estimate.py",
                          "grid": f"the full {cfg['M']}-point grid of the sample's own times; "
                                  "the row-set slice is applied to its output",
                          "random_component": ESTIMATOR_RANDOMNESS},
            "replacement_set": list(cfg["replacement_set"]),
            "retained": list(RETAINED),
            "model_list": [m["model_id"] for m in models],
            "models": models_public,
            "equations": n_eq,
            "equation_list": [f"{m['model_id']}:{eq['variable']}" for m in models
                              for eq in m["equations"]],
            "root_seeds": list(ROOT_SEEDS),
            "samples": samples,
            "baseline": {"path": rel(BASELINE),
                         "sha256": hashlib.sha256(baseline_bytes).hexdigest()},
            "manifest_hash": vm["manifest_hash"],
            "verify_manifest_exit_code": vm["exit_code"],
            "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
            "sha256": hashes,
            "command": command,
        }
        write_json(CONTROL_DIR / cid / "level.json", level)
        print(f"wrote {rel(CONTROL_DIR / cid / 'level.json')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
