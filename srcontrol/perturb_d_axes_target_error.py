"""perturb-d target error and structure of the axis ladder levels (no pysr, no roadrunner).

    .venv/bin/python -m srcontrol.perturb_d_axes_target_error

For every level of runs/perturb-d/axes/<axis>/ladder.json (axes n, p, m, noise, window, estimator)
writes <level>/target_error.json, <level>/data-bm/target_error.json and
<level>/target_error_structure.json by the path perturb_d_early.target_error uses
(srcontrol.perturb_d_target_error: compute_level, add_data_structure, collect_pairs,
pooled_structure, imported unchanged; srcontrol.perturb_c_bm_control.target_error with level_dir and
axis overridden). The only difference from perturb_d_target_error.process_new_config is that
the level directory is a parameter and M, N and d are read from the axis level.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

import srcontrol.perturb_d_target_error as te
from srcontrol.perturb_c_bm_score import candidate_models
from srcontrol.perturb_c_target_error import compute_level, rel
from srcontrol.perturb_c_bm_control import target_error as bm_target_error
from srcontrol.recovery import REPO_ROOT

AXES_ROOT = REPO_ROOT / "runs" / "perturb-d" / "axes"
AXES = ["n", "p", "m", "noise", "window", "estimator"]
MODULE = "srcontrol/perturb_d_axes_target_error.py"


def process_level(level_dir: Path, vm: dict, mm: dict, hashes: dict, command: str) -> dict:
    level = json.loads((level_dir / "level.json").read_text())
    name = f"{level['axis']}/{level['level_name']}"
    result = compute_level(level_dir, level_dir / "target_error.json")
    result["command"] = f"{command} --level {name} (data, compute_level)"
    te.add_data_structure(result)
    te.write_json(level_dir / "target_error.json", result)
    te.check_bm_manifests(level["samples_bm"], vm, mm)
    cands = candidate_models(te.BM_MODEL_IDS)
    bm = bm_target_error({"config_id": name}, level["samples_bm"], cands, vm, mm, hashes,
                         f"{command} --level {name} (data-bm, perturb_c_bm_control.target_error)")
    bm["level_dir"] = rel(level_dir / "data-bm")
    bm["axis"] = level["axis"]
    bm["level_name"] = level["level_name"]
    bm["level_dir_note"] = ("overridden: perturb_c_bm_control.target_error hardcodes "
                            "runs/perturb-c/control as the level_dir root")
    te.write_json(level_dir / "data-bm" / "target_error.json", bm)
    t_per = int(level["times_per_replicate"]) if "times_per_replicate" in level else int(level["M"]) - 1
    structure = te.build_structure(name, t_per + 1, level["N"], level.get("d", 1), result, bm, vm,
                                   mm, hashes, command)
    structure["axis"] = level["axis"]
    structure["level_name"] = level["level_name"]
    structure["rows_per_equation"] = t_per * level["N"]
    structure["M_in_even_spread_reference"] = t_per + 1
    te.write_json(level_dir / "target_error_structure.json", structure)
    return structure["pooled"]


def main() -> int:
    command = ".venv/bin/python -m srcontrol.perturb_d_axes_target_error"
    current = te.sha256_map()
    vm, mm = te.verify_manifests()
    hashes = dict(current)
    hashes[MODULE] = te.sha256_file(REPO_ROOT / MODULE)
    for axis in AXES:
        ladder = json.loads((AXES_ROOT / axis / "ladder.json").read_text())
        for lv in ladder["levels"]:
            ld = AXES_ROOT / axis / lv["level_name"]
            pooled = process_level(ld, vm, mm, hashes, command)
            print(f"{axis}/{lv['level_name']}: median e {pooled['median_e']:.3e} e<=0.05 "
                  f"{pooled['count_e_le_0.05']}/{pooled['n']} lag1<0 {pooled['count_lag1_neg']}/"
                  f"{pooled['count_lag1_available']}", flush=True)
    vm2, mm2 = te.verify_manifests()
    if vm2["manifest_hash"] != vm["manifest_hash"] or mm2["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
