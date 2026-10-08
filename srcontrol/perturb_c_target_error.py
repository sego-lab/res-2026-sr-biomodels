"""Target error e and the thresholds FLOOR_L, TAU_L for a perturb-c level.

    .venv/bin/python -m srcontrol.perturb_c_target_error --level <level dir> [--out <path>]
        # writes <level>/target_error.json and .txt, or <out> and <out> with suffix .txt

    .venv/bin/python -m srcontrol.perturb_c_target_error --thresholds-out <path> \\
        --control-target-error <target_error.json> [--control-name <name>] \\
        --pooled-score-sha256 <sha256>
        # writes the frozen thresholds file from a named control's target_error.json

Same quantities, same rule and the same output schema as perturb-a's `srcontrol.perturb_target_error`
and perturb-b's `srcontrol.perturb_b_target_error`: `equation_error`, `sample_errors`, `_summary` and
`text_report` are imported from `srcontrol.perturb_target_error` unchanged (perturb-a's frozen
scripts are not modified). Two things differ from both:

1. Model list. perturb-c's model set is not fixed at stratum A (four stratum A models are replaced
   by stratum B models). The models scored are those data/models.json models whose
   <model_id>.npz is present in every sample directory of the level, in data/models.json order; the
   level's sample directories must agree on which models are present.
2. Output location. This module writes only under runs/perturb-c/; --level may point
   at a directory outside runs/perturb-c/ for a copy-free read (e.g. a tooling check against a
   perturb-b level), but the output path (--out, or the default <level>/target_error.json) must
   resolve under runs/perturb-c/.

Data provenance: verify_manifest() (srcontrol.gap_report, imported unchanged) is run first; every
sample's meta.json manifest_hash must equal it, and the output records it. The output also records
the sha256 of this module and of srcontrol/perturb_target_error.py (frozen, imported unchanged).

Only the gap analysis and this threshold calibration read deposited_rhs;
e feeds no level choice and no generator. This module imports neither pysr nor roadrunner (asserted).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from srcontrol.gap_report import FLOOR, TAU_DETECT, verify_manifest
from srcontrol.perturb_target_error import RULE as PERTURB_A_RULE
from srcontrol.perturb_target_error import _summary, sample_errors, text_report
from srcontrol.recovery import MODELS_PATH, REPO_ROOT
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

OUT_ROOT = REPO_ROOT / "runs" / "perturb-c"
THIS_FILE = REPO_ROOT / "srcontrol" / "perturb_c_target_error.py"
PERTURB_TARGET_ERROR_FILE = REPO_ROOT / "srcontrol" / "perturb_target_error.py"

RULE = dict(
    PERTURB_A_RULE,
    use=("srcontrol.pooled_score and srcontrol.gap_report with the project thresholds FLOOR_C and "
         "TAU_C: FLOOR_C and TAU_C are computed once from the updated "
         "perturb-c control's target error by this rule (FLOOR_L, TAU_L per (sample, equation)), "
         "frozen before any axis level is scored, and used unchanged at every level, in the "
         "scorer's false-positive check as well as in the gap report."),
    scope=("perturb-c: control candidates and every measured axis level; e is a measurement and "
           "a threshold input, and feeds no estimator, no level generator, no ladder choice and no "
           "loss statistic."),
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def resolve_under_out_root(path: Path) -> Path:
    path = (path if path.is_absolute() else Path.cwd() / path).resolve()
    root = OUT_ROOT.resolve()
    if root != path and root not in path.parents:
        raise SystemExit(f"output path must be under {root}; got {path}")
    return path


# ---------------------------------------------------------------------------------------------
# Model list: the data/models.json models present (by <model_id>.npz) in the level's samples
# ---------------------------------------------------------------------------------------------


def models_in_sample(sample_dir: Path, all_models: list[dict]) -> list[dict]:
    """data/models.json models, in file order, whose <model_id>.npz exists in sample_dir."""
    return [m for m in all_models if (sample_dir / f"{m['model_id']}.npz").is_file()]


def level_models(samples: list[Path]) -> list[dict]:
    """The models present in every sample directory of the level, in data/models.json order.
    Raises SystemExit if the sample directories disagree on which models are present, or if none
    are present in the first sample."""
    all_models = json.loads(MODELS_PATH.read_text())["models"]
    per_sample = {s: [m["model_id"] for m in models_in_sample(s, all_models)] for s in samples}
    sets = {tuple(v) for v in per_sample.values()}
    if len(sets) != 1:
        raise SystemExit("sample directories of the level do not share the same model set: "
                         f"{ {rel(s): v for s, v in per_sample.items()} }")
    ids = sets.pop()
    if not ids:
        raise SystemExit(f"no data/models.json model has an npz file in {rel(samples[0])}")
    wanted = set(ids)
    return [m for m in all_models if m["model_id"] in wanted]


# ---------------------------------------------------------------------------------------------
# Compute mode: target_error.json / .txt for a level
# ---------------------------------------------------------------------------------------------


def compute_level(level_dir: Path, out: Path) -> int:
    level = json.loads((level_dir / "level.json").read_text())
    vm = verify_manifest()
    # perturb-b level.json maps seed key -> path; srcontrol.perturb_c_control writes seed key ->
    # {path, seed, source, per_model}
    samples = [(REPO_ROOT / (p["path"] if isinstance(p, dict) else p)).resolve()
               for p in level["samples"].values()]
    models = level_models(samples)
    per_sample, all_rows = {}, []
    for sample in samples:
        meta = json.loads((sample / "meta.json").read_text())
        if meta["manifest_hash"] != vm["manifest_hash"]:
            raise SystemExit(f"{rel(sample)}: sample manifest_hash {meta['manifest_hash']} differs "
                             f"from data/ {vm['manifest_hash']}")
        s = sample_errors(sample, models)
        s["seed"] = meta.get("seed")
        s["summary"] = _summary(s["equations"])
        per_sample[rel(sample)] = s
        all_rows += s["equations"]
        print(f"{rel(sample)}: e min {s['summary']['e_min']:.3e} median "
              f"{s['summary']['e_median']:.3e} max {s['summary']['e_max']:.3e}", flush=True)

    result = {
        "command": None,  # filled by main() once the literal argv is known
        "manifest_hash": vm["manifest_hash"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "axis": level.get("axis"),
        "level_name": level.get("level_name"),
        "level_dir": rel(level_dir),
        "estimator": level.get("estimator"),
        "models": [m["model_id"] for m in models],
        "models_source": ("data/models.json models whose <model_id>.npz is present in every sample "
                          "directory of the level, in data/models.json order (not fixed at stratum "
                          "A: perturb-c's model set may include stratum B replacements)"),
        "definition": "docs/gap_report.md (section Level thresholds)",
        "computed_by": ("srcontrol.perturb_target_error.sample_errors / equation_error / _summary "
                        "/ text_report, imported unchanged"),
        "rule": RULE,
        "FLOOR": FLOOR,
        "TAU_DETECT": TAU_DETECT,
        "script_sha256": {
            "srcontrol/perturb_c_target_error.py": sha256_file(THIS_FILE),
            "srcontrol/perturb_target_error.py": sha256_file(PERTURB_TARGET_ERROR_FILE),
        },
        "summary": _summary(all_rows),
        "samples": per_sample,
    }
    return result


# ---------------------------------------------------------------------------------------------
# Freeze mode: frozen thresholds file (runs/perturb-c/control/thresholds.json)
# ---------------------------------------------------------------------------------------------


def _quantiles(vals: list[float]) -> dict:
    v = sorted(float(x) for x in vals)
    return {"n": len(v), "min": v[0], "median": float(np.median(v)), "max": v[-1]}


def build_thresholds(target_error_path: Path, control_name: "str | None",
                     pooled_score_sha256: "str | None") -> dict:
    """The frozen thresholds file, from a control's target_error.json, in the
    structure of runs/perturb-b/control/thresholds.json. FLOOR_C = L_dep (the k = 1 selection rule,
    applied unchanged); TAU_C = TAU_L."""
    doc = json.loads(target_error_path.read_text())
    per_pair = {}
    all_floor, all_tau = [], []
    for sample_key, sample in doc["samples"].items():
        seed = sample.get("seed")
        label = f"s{seed}" if seed is not None else sample_key
        for row in sample["equations"]:
            floor_c, tau_c = float(row["L_dep"]), float(row["TAU_L"])
            all_floor.append(floor_c)
            all_tau.append(tau_c)
            per_pair[f"{label} {row['model_id']}:{row['variable']}"] = {
                "kinetic_class": row["kinetic_class"], "e": row["e"], "L_dep": row["L_dep"],
                "FLOOR_C": floor_c, "TAU_C": tau_c, "rows": row["rows"],
            }
    model_ids = sorted({row["model_id"] for s in doc["samples"].values()
                        for row in s["equations"]})
    return {
        "produced_by": "srcontrol.perturb_c_target_error --thresholds-out",
        "manifest_hash": doc.get("manifest_hash"),
        "verify_manifest": doc.get("verify_manifest"),
        "script_sha256": {
            "srcontrol/pooled_score.py": pooled_score_sha256,
            "srcontrol/perturb_c_target_error.py": sha256_file(THIS_FILE),
            "srcontrol/perturb_target_error.py": sha256_file(PERTURB_TARGET_ERROR_FILE),
        },
        "rule": {
            "per_equation": {
                "e": "||y - f_dep(X)|| / ||y|| over all rows of the sample",
                "FLOOR_L": "max(1e-20, 4 e^2 mean(y^2) / var(y)) = max(1e-20, 4 L_dep)",
                "TAU_L": "max(1.49e-8, e)",
                "source": ("srcontrol.perturb_c_target_error (imports "
                           "srcontrol.perturb_target_error.equation_error unchanged)"),
            },
            "selection_rule": ("perturb-b's selection rule (relative, k = 1) is used unchanged: "
                               "FLOOR_C = max(1e-20, k L_dep) with k = 1, "
                               "i.e. FLOOR_C = L_dep; TAU_C = TAU_L, unaffected by k."),
            "per_pair": "FLOOR_C and TAU_C are applied per (sample, equation), never reduced to a "
                        "scalar.",
        },
        "frozen_project_thresholds": {
            "FLOOR_C": {"definition": "L_dep per (sample, equation) (k = 1)",
                       "statistics": _quantiles(all_floor)},
            "TAU_C": {"definition": "max(1.49e-8, e) per (sample, equation)",
                     "statistics": _quantiles(all_tau)},
            "status": "frozen",
            "source": {
                "control_name": control_name,
                "target_error_json": rel(target_error_path),
                "level_dir": doc.get("level_dir"),
                "n_sample_equation_pairs": len(per_pair),
                "models": model_ids,
                "samples": list(doc["samples"].keys()),
            },
            "how_to_apply": {
                "command": ("python -m srcontrol.pooled_score --thresholds "
                           f"{rel(target_error_path)} --selection-rule relative --k 1.0 "
                           "--thresholds-key-by-seed --models " + " ".join(model_ids)),
                "rule": ("every axis level is scored against this control target error "
                        "file, not against its own, so recovery means the same thing at every "
                        "level; --thresholds-key-by-seed resolves entries "
                        "by root seed so the control's thresholds apply to a level sample drawn "
                        "from the same root seed; --models restricts scoring to the perturb-c "
                        "model set"),
                "per_pair": "FLOOR_C and TAU_C are applied per (sample, equation) and are never "
                            "reduced to a scalar.",
                "also_used_by": "the scorer's false-positive check and srcontrol.gap_report for the gap "
                                "analysis",
            },
        },
        "per_pair_values": per_pair,
    }


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.perturb_c_target_error",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--level", help="level directory holding level.json (may be outside "
                                      "runs/perturb-c/ for a copy-free read)")
    mode.add_argument("--thresholds-out", help="write the frozen thresholds file "
                                               "here (under runs/perturb-c/)")
    parser.add_argument("--out", help="output path for --level mode (default "
                                      "<level>/target_error.json); must resolve under "
                                      "runs/perturb-c/")
    parser.add_argument("--control-target-error", help="with --thresholds-out: the selected "
                                                        "control's target_error.json")
    parser.add_argument("--control-name", default=None, help="with --thresholds-out: a name for "
                                                              "the control, recorded in the "
                                                              "output")
    parser.add_argument("--pooled-score-sha256", default=None, help="with --thresholds-out: the "
                                                                    "sha256 of srcontrol/"
                                                                    "pooled_score.py to record")
    args = parser.parse_args(argv)

    if args.level is not None:
        if args.control_target_error or args.control_name or args.pooled_score_sha256:
            parser.error("--control-target-error, --control-name and --pooled-score-sha256 apply "
                         "only to --thresholds-out")
        level_dir = (REPO_ROOT / args.level if not Path(args.level).is_absolute()
                    else Path(args.level)).resolve()
        out = Path(args.out) if args.out else level_dir / "target_error.json"
        out = resolve_under_out_root(out)
        result = compute_level(level_dir, out)
        cmd = ["python -m srcontrol.perturb_c_target_error", "--level", args.level]
        if args.out:
            cmd += ["--out", args.out]
        result["command"] = " ".join(cmd)
        assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(_clean(result), indent=2) + "\n")
        out.with_suffix(".txt").write_text(text_report(result))
        print(f"manifest_hash {result['manifest_hash']}")
        print(f"wrote {rel(out)} and {rel(out.with_suffix('.txt'))}")
        return 0

    # --thresholds-out (freeze mode)
    if args.out is not None:
        parser.error("--out applies only to --level")
    if not args.control_target_error:
        parser.error("--thresholds-out needs --control-target-error")
    tpath = (REPO_ROOT / args.control_target_error if not
             Path(args.control_target_error).is_absolute()
             else Path(args.control_target_error)).resolve()
    if not tpath.is_file():
        parser.error(f"no such file: {args.control_target_error}")
    out = resolve_under_out_root(Path(args.thresholds_out))
    doc = build_thresholds(tpath, args.control_name, args.pooled_score_sha256)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(doc), indent=2) + "\n")
    print(f"wrote {rel(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
