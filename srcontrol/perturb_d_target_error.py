"""perturb-d: target error e and its residual structure for the 168 screen
configurations (164 newly generated + 4 reused from perturb-c's m axis).

    .venv/bin/python -m srcontrol.perturb_d_target_error [--only NAME [NAME ...]]
        [--skip-new] [--skip-reused]
        # default: every one of the 164 new configurations (runs/perturb-d/screen/<config>/,
        # written by srcontrol.perturb_d_screen) and the 4 reused configurations named in
        # runs/perturb-d/screen/generation.json configurations.not_written_reused.

For each configuration and each of its 111 (sample, equation) pairs (90 from the 8 data/models.json
models, 21 from BIOMD0000001047 and BIOMD0000000900 read via runs/perturb-c/models/):

1. e, L_dep, FLOOR_L = max(1e-20, L_dep) and TAU_L = max(1.49e-8, e), computed exactly as
   srcontrol.perturb_c_target_error's compute_level (data/models.json models: its own
   level_models / sample_errors / equation_error, all imported unchanged from
   srcontrol.perturb_target_error) and srcontrol.perturb_c_bm_control.target_error
   (BIOMD0000001047, BIOMD0000000900), imported unchanged and called directly rather than through
   either module's own CLI main() (both write only under runs/perturb-c/; this module supplies the
   output location). Written to <config>/target_error.json and <config>/data-bm/target_error.json.
2. Residual structure -- share of the squared residual at the first and the last
   retained time, and the lag-1 autocorrelation of the residual within a replicate -- from
   srcontrol.estimate.residual_statistics and deposited_column, imported unchanged. For the 21
   BIOMD0000001047/900 pairs this is already attached to each row by
   srcontrol.perturb_c_bm_control.target_error; for the 90 data/models.json pairs it is computed
   here by the same two functions and attached to the same rows (so target_error.json and
   data-bm/target_error.json carry the same per-row keys). Pooled over the configuration's 111
   pairs: median e, count e <= 0.05, count lag-1 < 0, median first-time and last-time share, and
   the even-spread reference 1/(M - 1). Written to <config>/target_error_structure.json.

For the 4 reused configurations m<M>-n10-d1 (M in 11, 26, 51, 101), step 1 is recomputed from
runs/perturb-c/m/m<M>/ (read in place; nothing is written there) and checked against the existing
runs/perturb-c/m/m<M>/target_error.json and data-bm/target_error.json at all 111 pairs; a
mismatch in e, L_dep, FLOOR_L or TAU_L at any pair stops the module. Only
target_error_structure.json and target_error_check.json are written, under
runs/perturb-d/screen/m<M>-n10-d1/. The own-threshold scores of these four configurations use the
perturb-c files, not the values recomputed here (that recomputation is for the check only).

Data provenance: data/verify_manifest.py (via srcontrol.gap_report.verify_manifest, imported unchanged) and
srcontrol.perturb_c_models_pin.verify() for runs/perturb-c/models/ are run before any configuration
is processed and re-run after the last one; both hashes are recorded in every output. Script sha256
of this module and of every target-error module it imports (sha256_map) is recorded in every output.

Only this threshold calibration reads deposited_rhs; its outputs inform no
generator and no configuration choice. This module imports neither pysr nor roadrunner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from srcontrol.estimate import deposited_column, residual_statistics
from srcontrol.gap_report import FLOOR, TAU_DETECT, verify_manifest
from srcontrol.perturb_c_bm_control import target_error as bm_target_error
from srcontrol.perturb_c_bm_score import candidate_models
from srcontrol.perturb_c_models_pin import verify as verify_models_manifest
from srcontrol.perturb_c_target_error import compute_level, rel, sha256_file
from srcontrol.recovery import MODELS_PATH, REPO_ROOT
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

SCREEN_ROOT = REPO_ROOT / "runs" / "perturb-d" / "screen"
THIS_FILE = REPO_ROOT / "srcontrol" / "perturb_d_target_error.py"
GENERATION = SCREEN_ROOT / "generation.json"
BM_MODEL_IDS = ["BIOMD0000001047", "BIOMD0000000900"]
E_BAR = 0.05
CHECK_FIELDS = ("e", "L_dep", "FLOOR_L", "TAU_L")
RECORDED_MEDIAN_E = {11: "9.175e-01", 26: "2.280e-01", 51: "9.498e-02", 101: "3.627e-02"}
N_PAIRS_EXPECTED = 111

SCRIPT_MODULES = {
    "srcontrol/perturb_d_target_error.py": "this module",
    "srcontrol/perturb_c_target_error.py": ("target-error module (data/models.json models): "
                                            "compute_level, level_models, imported unchanged"),
    "srcontrol/perturb_target_error.py": ("target-error module (shared perturb-a/b/c support): "
                                          "sample_errors, equation_error, _summary, text_report, "
                                          "imported unchanged"),
    "srcontrol/perturb_c_bm_control.py": ("target-error module (BIOMD0000001047/900): "
                                          "target_error, imported unchanged"),
    "srcontrol/estimate.py": ("residual structure: residual_statistics, "
                              "deposited_column, imported unchanged"),
    "srcontrol/gap_report.py": "FLOOR, TAU_DETECT, verify_manifest, imported unchanged",
    "srcontrol/identifiability.py": "TAU_DETECT origin (via gap_report), imported unchanged",
    "srcontrol/score.py": "_clean / target_variance, imported unchanged",
    "srcontrol/recovery.py": "MODELS_PATH, REPO_ROOT, parse, symbol_table, imported unchanged",
    "srcontrol/perturb_c_models_pin.py": ("runs/perturb-c/models/ manifest verify, imported "
                                          "unchanged"),
    "srcontrol/perturb_c_bm_score.py": ("candidate_models (BIOMD0000001047/900 record lookup "
                                        "from candidates_gate.json), imported unchanged"),
}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2) + "\n")


def sha256_map() -> dict:
    return {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_MODULES}


def verify_manifests() -> tuple[dict, dict]:
    vm = verify_manifest()
    if vm["exit_code"] != 0:
        raise SystemExit(f"data/verify_manifest.py failed: {vm['output']}")
    mm = verify_models_manifest()
    if mm["exit_code"] != 0:
        raise SystemExit(f"runs/perturb-c/models/ manifest verify failed: {mm['problems']}")
    return vm, mm


# ---------------------------------------------------------------------------------------------
# Step 2: residual structure, attached to the data/models.json rows in place
# ---------------------------------------------------------------------------------------------


def add_data_structure(result: dict) -> None:
    """Attach lag1, share_first, share_last to every row of a compute_level() result, exactly as
    srcontrol.perturb_c_bm_control.target_error already does for its own candidate rows
    (srcontrol.estimate.residual_statistics / deposited_column, imported unchanged)."""
    all_models = {m["model_id"]: m for m in json.loads(MODELS_PATH.read_text())["models"]}
    models = {mid: all_models[mid] for mid in result["models"]}
    for sample_key, sample in result["samples"].items():
        sdir = REPO_ROOT / sample_key
        cache = {}
        for row in sample["equations"]:
            mid = row["model_id"]
            if mid not in cache:
                with np.load(sdir / f"{mid}.npz") as z:
                    cache[mid] = (np.asarray(z["X"], dtype=float),
                                 np.asarray(z["dXdt"], dtype=float),
                                 [str(s) for s in z["species"]])
            x, y_all, species = cache[mid]
            model = models[mid]
            eq = next(e for e in model["equations"] if e["variable"] == row["variable"])
            y = y_all[..., species.index(row["variable"])]
            st = residual_statistics(y, deposited_column(model, eq, x, species))
            if st["e"] != row["e"] and abs(st["e"] - row["e"]) > 1e-12 * max(1.0, abs(row["e"])):
                raise SystemExit(f"{sample_key} {mid}:{row['variable']}: e differs from "
                                 f"residual_statistics ({st['e']} vs {row['e']})")
            row["lag1"] = st["residual_lag1_autocorr"]
            row["share_first"] = st["residual_ss_share_t0"]
            row["share_last"] = st["residual_ss_share_tM"]


def check_bm_manifests(samples_bm: dict, vm: dict, mm: dict) -> None:
    """Verify manifest_hash and models_manifest_hash of every data-bm sample against vm/mm
    before its rows enter a stored result (BIOMD0000001047 and BIOMD0000000900 are verified
    against the runs/perturb-c/models/ manifest beside data/)."""
    for key, s in samples_bm.items():
        meta = json.loads((REPO_ROOT / s["path"] / "meta.json").read_text())
        if meta.get("manifest_hash") != vm["manifest_hash"]:
            raise SystemExit(f"{s['path']}: manifest_hash {meta.get('manifest_hash')} differs "
                             f"from data/ {vm['manifest_hash']}")
        if meta.get("models_manifest_hash") != mm["manifest_hash"]:
            raise SystemExit(f"{s['path']}: models_manifest_hash "
                             f"{meta.get('models_manifest_hash')} differs from runs/perturb-c/"
                             f"models/ {mm['manifest_hash']}")


# ---------------------------------------------------------------------------------------------
# Per-pair pooling for target_error_structure.json
# ---------------------------------------------------------------------------------------------


def collect_pairs(result: dict, group: str) -> list:
    out = []
    for sample_key, sample in result["samples"].items():
        seed = sample.get("seed")
        for row in sample["equations"]:
            out.append({
                "group": group, "sample": sample_key, "seed": seed,
                "model_id": row["model_id"], "variable": row["variable"],
                "kinetic_class": row["kinetic_class"], "e": float(row["e"]),
                "residual_lag1_autocorr": row.get("lag1"),
                "residual_ss_share_t0": row.get("share_first"),
                "residual_ss_share_tM": row.get("share_last"),
            })
    return out


def pooled_structure(pairs: list, m_value: int) -> dict:
    es = [p["e"] for p in pairs]
    lag1 = [p["residual_lag1_autocorr"] for p in pairs if p["residual_lag1_autocorr"] is not None]
    sf = [p["residual_ss_share_t0"] for p in pairs if p["residual_ss_share_t0"] is not None]
    sl = [p["residual_ss_share_tM"] for p in pairs if p["residual_ss_share_tM"] is not None]
    return {
        "n": len(pairs),
        "median_e": float(np.median(es)),
        "count_e_le_0.05": int(sum(1 for e in es if e <= E_BAR)),
        "count_lag1_neg": int(sum(1 for v in lag1 if v < 0)),
        "count_lag1_available": len(lag1),
        "median_share_first": float(np.median(sf)) if sf else None,
        "share_first_available": len(sf),
        "median_share_last": float(np.median(sl)) if sl else None,
        "share_last_available": len(sl),
        "even_spread_reference": 1.0 / (m_value - 1),
        "even_spread_reference_rule": "1 / (M - 1)",
    }


def build_structure(config_id: str, m_value: int, n_value: int, d_value: int, result: dict,
                    bm_result: dict, vm: dict, mm: dict, hashes: dict, command: str) -> dict:
    pairs = collect_pairs(result, "data") + collect_pairs(bm_result, "data-bm")
    if len(pairs) != N_PAIRS_EXPECTED:
        raise SystemExit(f"{config_id}: expected {N_PAIRS_EXPECTED} pairs, got {len(pairs)}")
    return {
        "command": command, "config_id": config_id,
        "M": m_value, "N": n_value, "d": d_value,
        "manifest_hash": vm["manifest_hash"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "models_manifest_hash": mm["manifest_hash"],
        "models_manifest_verify_exit_code": mm["exit_code"],
        "rule": ("residual_ss_share_t0 (first retained time), "
                "residual_ss_share_tM (last retained time) and residual_lag1_autocorr (within a "
                "replicate) from srcontrol.estimate.residual_statistics / deposited_column, "
                "imported unchanged; e from srcontrol.perturb_c_target_error.compute_level / "
                "srcontrol.perturb_c_bm_control.target_error, imported unchanged"),
        "n_pairs": N_PAIRS_EXPECTED,
        "script_sha256": hashes,
        "per_pair": pairs,
        "pooled": pooled_structure(pairs, m_value),
    }


# ---------------------------------------------------------------------------------------------
# New configurations (164): target_error.json, data-bm/target_error.json, target_error_structure.json
# ---------------------------------------------------------------------------------------------


def process_new_config(name: str, vm: dict, mm: dict, hashes: dict, command: str) -> dict:
    cfg_dir = SCREEN_ROOT / name
    level = json.loads((cfg_dir / "level.json").read_text())

    result = compute_level(cfg_dir, cfg_dir / "target_error.json")
    result["command"] = f"{command} --config {name} (data, srcontrol.perturb_c_target_error.compute_level)"
    add_data_structure(result)
    write_json(cfg_dir / "target_error.json", result)

    check_bm_manifests(level["samples_bm"], vm, mm)
    cands = candidate_models(BM_MODEL_IDS)
    bm_cfg = {"config_id": name}
    bm_result = bm_target_error(bm_cfg, level["samples_bm"], cands, vm, mm, hashes,
                                f"{command} --config {name} (data-bm, "
                                f"srcontrol.perturb_c_bm_control.target_error)")
    bm_result["level_dir"] = rel(cfg_dir / "data-bm")
    bm_result["axis"] = level.get("axis")
    bm_result["level_dir_note"] = ("overridden: srcontrol.perturb_c_bm_control.target_error "
                                   "hardcodes runs/perturb-c/control as the level_dir root; this "
                                   "module supplies the true output location (see module "
                                   "docstring)")
    write_json(cfg_dir / "data-bm" / "target_error.json", bm_result)

    structure = build_structure(name, level["M"], level["N"], level["d"], result, bm_result,
                               vm, mm, hashes, command)
    write_json(cfg_dir / "target_error_structure.json", structure)
    return structure["pooled"]


# ---------------------------------------------------------------------------------------------
# Reused configurations (4): recompute + check against runs/perturb-c/m/m<M>/, structure only
# ---------------------------------------------------------------------------------------------


def compare_row(stored: dict, recomputed: dict) -> dict:
    out = {}
    for f in CHECK_FIELDS:
        a, b = float(stored[f]), float(recomputed[f])
        equal = a == b
        close = equal or (math.isfinite(a) and math.isfinite(b)
                          and abs(a - b) <= 1e-12 * max(1.0, abs(b)))
        out[f] = {"stored": a, "recomputed": b, "equal": equal, "equal_within_1e-12_rel": close}
    return out


def check_rows(stored_result: dict, recomputed_result: dict, group: str) -> list:
    rows = []
    for sample_key, sample in stored_result["samples"].items():
        rec_sample = recomputed_result["samples"][sample_key]
        rec_by_key = {(r["model_id"], r["variable"]): r for r in rec_sample["equations"]}
        for row in sample["equations"]:
            key = (row["model_id"], row["variable"])
            if key not in rec_by_key:
                raise SystemExit(f"{sample_key}: no recomputed row for {key[0]}:{key[1]}")
            cmp = compare_row(row, rec_by_key[key])
            rows.append({"group": group, "sample": sample_key, "seed": sample.get("seed"),
                        "model_id": row["model_id"], "variable": row["variable"], **cmp})
    return rows


def sig4(x: float) -> str:
    return f"{x:.4g}"


def process_reused_config(name: str, source: str, vm: dict, mm: dict, hashes: dict,
                          command: str) -> dict:
    m_value = int(name.split("-")[0][1:])
    n_value, d_value = 10, 1
    source_dir = (REPO_ROOT / source).resolve()
    out_dir = SCREEN_ROOT / name
    level = json.loads((source_dir / "level.json").read_text())

    stored_result = json.loads((source_dir / "target_error.json").read_text())
    stored_bm_result = json.loads((source_dir / "data-bm" / "target_error.json").read_text())

    recomputed_result = compute_level(source_dir, source_dir / "target_error.json")
    recomputed_result["command"] = (f"{command} --config {name} (data, recomputed for check, "
                                    "not written to runs/perturb-c/)")
    add_data_structure(recomputed_result)

    check_bm_manifests(level["samples_bm"], vm, mm)
    cands = candidate_models(BM_MODEL_IDS)
    bm_cfg = {"config_id": name}
    recomputed_bm_result = bm_target_error(bm_cfg, level["samples_bm"], cands, vm, mm, hashes,
                                          f"{command} --config {name} (data-bm, recomputed for "
                                          "check, not written to runs/perturb-c/)")

    rows = (check_rows(stored_result, recomputed_result, "data")
           + check_rows(stored_bm_result, recomputed_bm_result, "data-bm"))
    if len(rows) != N_PAIRS_EXPECTED:
        raise SystemExit(f"{name}: check expected {N_PAIRS_EXPECTED} pairs, got {len(rows)}")
    mismatches = [r for r in rows if not all(r[f]["equal"] for f in CHECK_FIELDS)]
    all_equal = not mismatches

    structure = build_structure(name, m_value, n_value, d_value, recomputed_result,
                               recomputed_bm_result, vm, mm, hashes, command)
    median_e_recomputed = structure["pooled"]["median_e"]
    recorded = RECORDED_MEDIAN_E[m_value]
    median_matches = sig4(median_e_recomputed) == sig4(float(recorded))

    check_doc = {
        "command": f"{command} --config {name} (check)", "config_id": name,
        "M": m_value, "N": n_value, "d": d_value,
        "source": rel(source_dir),
        "manifest_hash": vm["manifest_hash"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "models_manifest_hash": mm["manifest_hash"],
        "models_manifest_verify_exit_code": mm["exit_code"],
        "rule": ("e, L_dep, FLOOR_L, TAU_L recomputed by the same functions and inputs as "
                f"{rel(source_dir)}/target_error.json and data-bm/target_error.json (read in "
                "place, not modified) and compared row by row at all "
                f"{N_PAIRS_EXPECTED} (sample, equation) pairs"),
        "n_pairs": N_PAIRS_EXPECTED,
        "n_equal": N_PAIRS_EXPECTED - len(mismatches),
        "n_mismatched": len(mismatches),
        "all_equal": all_equal,
        "rows": rows,
        "mismatches": mismatches,
        "pooled_median_e_recomputed": median_e_recomputed,
        "pooled_median_e_recorded_perturb_c": recorded,
        "pooled_median_e_matches_recorded_4sig": median_matches,
        "own_threshold_scores_use": (f"{rel(source_dir)}/target_error.json and "
                                     "data-bm/target_error.json (not the values recomputed here)"),
        "script_sha256": hashes,
    }
    if not all_equal:
        raise SystemExit(f"{name}: {len(mismatches)} of {N_PAIRS_EXPECTED} pairs differ from "
                         f"{rel(source_dir)}'s stored target_error.json / data-bm/target_error.json: "
                         f"{mismatches[:3]}")
    if not median_matches:
        raise SystemExit(f"{name}: pooled median e {sig4(median_e_recomputed)} differs from "
                         f"perturb-c's recorded {recorded}")

    write_json(out_dir / "target_error_check.json", check_doc)
    write_json(out_dir / "target_error_structure.json", structure)
    return structure["pooled"]


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.perturb_d_target_error",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", default=None,
                       help="process only these configuration names (debug)")
    parser.add_argument("--skip-new", action="store_true")
    parser.add_argument("--skip-reused", action="store_true")
    args = parser.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_d_target_error", *(argv or [])])

    generation = json.loads(GENERATION.read_text())
    new_names = list(generation["configurations"]["names"])
    reused = dict(generation["configurations"]["not_written_reused"])
    if args.only is not None:
        wanted = set(args.only)
        new_names = [n for n in new_names if n in wanted]
        reused = {k: v for k, v in reused.items() if k in wanted}
    if args.skip_new:
        new_names = []
    if args.skip_reused:
        reused = {}

    vm, mm = verify_manifests()
    print(f"manifest_hash {vm['manifest_hash']} models_manifest_hash {mm['manifest_hash']}",
         flush=True)
    hashes = sha256_map()

    for i, name in enumerate(new_names, 1):
        pooled = process_new_config(name, vm, mm, hashes, command)
        print(f"[{i}/{len(new_names)}] {name}: median e {pooled['median_e']:.3e} "
             f"e<=0.05 {pooled['count_e_le_0.05']}/{pooled['n']} "
             f"lag1<0 {pooled['count_lag1_neg']}/{pooled['count_lag1_available']}", flush=True)

    for i, (name, source) in enumerate(reused.items(), 1):
        pooled = process_reused_config(name, source, vm, mm, hashes, command)
        print(f"[reused {i}/{len(reused)}] {name}: median e {pooled['median_e']:.3e} (checked "
             f"against {source})", flush=True)

    vm_after = verify_manifest()
    mm_after = verify_models_manifest()
    if vm_after["manifest_hash"] != vm["manifest_hash"] or vm_after["exit_code"] != 0:
        raise SystemExit("data/ manifest changed during the run")
    if mm_after["manifest_hash"] != mm["manifest_hash"] or mm_after["exit_code"] != 0:
        raise SystemExit("runs/perturb-c/models/ manifest changed during the run")
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    print(f"done: {len(new_names)} new, {len(reused)} reused", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
