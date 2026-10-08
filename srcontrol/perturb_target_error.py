"""Target error e and the noise/deriv level-specific gap thresholds FLOOR_L and TAU_L (perturb-a).

    .venv/bin/python -m srcontrol.perturb_target_error --level runs/perturb/<axis>/<level>
        # axis noise or deriv; writes runs/perturb/<axis>/<level>/target_error.json and .txt
    .venv/bin/python -m srcontrol.perturb_target_error --samples <sample dir> [...] \\
        --out <path under runs/perturb/>
        # check mode on other samples (e.g. the control samples runs/g4/data/p50-n10-m51-s8000j)

For a sample and an equation (variable v of a stratum A model), over all rows of the sample
(replicates x times, pooled as in srcontrol.fit):

  y      the fitted target: dXdt[..., v] as stored in the sample (exact roadrunner dx/dt for noise
         levels and the control, finite differences for deriv levels);
  X      the inputs as stored in the sample (noisy states for noise levels, exact states for deriv
         levels and the control);
  f_dep  data/models.json deposited_rhs of v, evaluated on X (srcontrol.recovery.parse);
  e      ||y - f_dep(X)|| / ||y||;
  var(y) population variance of y (srcontrol.score.target_variance);
  FLOOR_L = max(1e-20, 4 e^2 mean(y^2) / var(y)): the relative loss mean(r^2) / var(y) of a
         residual r with twice the RMS of the deposited form's residual y - f_dep(X);
  TAU_L  = max(TAU_DETECT, e), TAU_DETECT = 1.49e-8 (srcontrol.identifiability).

srcontrol.gap_report --pooled-score <pooled_score.json> --thresholds <target_error.json> uses
FLOOR_L in place of FLOOR and TAU_L in place of TAU_DETECT per (sample, equation). Levels of other axes keep FLOOR and
TAU_DETECT; --level refuses any axis other than noise and deriv.

Only the gap analysis reads deposited_rhs. The value e is a gap-analysis threshold input; it
feeds no level choice and no generator. This module imports neither pysr nor roadrunner (asserted).
Outputs carry the manifest_hash and the data/verify_manifest.py output.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import sympy

from srcontrol.gap_report import FLOOR, TAU_DETECT, verify_manifest
from srcontrol.recovery import MODELS_PATH, REPO_ROOT, parse, symbol_table
from srcontrol.score import _clean, target_variance

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

PERTURB_DIR = REPO_ROOT / "runs" / "perturb"
THRESHOLD_AXES = ("noise", "deriv")
RULE = {
    "e": "||y - f_dep(X)|| / ||y|| over all rows of the sample; y = dXdt of the equation's "
         "variable as stored in the sample, X = states as stored in the sample, f_dep = "
         "deposited_rhs",
    "FLOOR_L": "max(1e-20, 4 e^2 mean(y^2) / var(y)), var(y) population variance "
               "(srcontrol.score.target_variance); equals max(1e-20, 4 L_dep), L_dep = "
               "mean((y - f_dep(X))^2) / var(y)",
    "TAU_L": "max(1.49e-8, e)",
    "use": "srcontrol.gap_report --pooled-score ... --thresholds <this file>: FLOOR_L replaces "
           "FLOOR in class conditions 1, 4, 5, 6 and in the D4 at_floor and D5 row selection; "
           "TAU_L replaces TAU_DETECT in D1 (assess_equation tau_detect) and in both D5 "
           "negligible-term tests. Noise and derivative-estimator levels only; levels of the other "
           "axes keep FLOOR = 1e-20 and TAU_DETECT = 1.49e-8.",
    "scope": "gap analysis only; e feeds no level choice and no generator",
}


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def equation_error(sample: Path, model: dict, eq: dict, X: np.ndarray, Y: np.ndarray,
                   species: list[str]) -> dict:
    """e, FLOOR_L, TAU_L and per-time residual shares for one equation of one sample."""
    var = eq["variable"]
    R, M, S = X.shape
    Xf = X.reshape(R * M, S)
    y = Y[..., species.index(var)].reshape(R * M)
    syms = [symbol_table(species)[s] for s in species]
    f = sympy.lambdify(syms, parse(eq["deposited_rhs"], species), modules="numpy")
    with np.errstate(all="ignore"):
        y_dep = np.broadcast_to(np.asarray(f(*Xf.T), dtype=float), y.shape)
    finite = np.isfinite(y_dep)
    r = y - y_dep
    var_y, n_rows = target_variance(sample, model, var)
    if n_rows != y.size or abs(var_y - float(np.var(y))) > 1e-12 * abs(var_y):
        raise SystemExit(f"{sample}/{model['model_id']}.npz {var}: target_variance "
                         f"({var_y}, {n_rows}) differs from the loaded column")
    y_norm = float(np.linalg.norm(y))
    mean_y2 = float(np.mean(y ** 2))
    if not finite.all():
        e = math.inf
        ss_t = None
    else:
        e = float(np.linalg.norm(r)) / y_norm
        ss_t = (r.reshape(R, M) ** 2).sum(axis=0)
    floor_l = max(FLOOR, 4.0 * e ** 2 * mean_y2 / var_y) if e != math.inf else math.inf
    tau_l = max(TAU_DETECT, e)
    l_dep = float(np.mean(r ** 2)) / var_y if ss_t is not None else math.inf
    return {
        "model_id": model["model_id"], "variable": var, "kinetic_class": eq["kinetic_class"],
        "rows": int(y.size), "e": e, "FLOOR_L": floor_l, "TAU_L": tau_l,
        "floor_raised": floor_l > FLOOR, "tau_raised": tau_l > TAU_DETECT,
        "target_variance": var_y, "mean_y2": mean_y2, "L_dep": l_dep,
        "nonfinite_f_dep_rows": int((~finite).sum()),
        "time_index_max_residual_ss": int(np.argmax(ss_t)) if ss_t is not None else None,
        "residual_ss_share_t0": (float(ss_t[0] / ss_t.sum()) if ss_t is not None
                                 and ss_t.sum() > 0 else None),
    }


def sample_errors(sample: Path, models: list[dict]) -> dict:
    rows, negatives = [], {}
    for model in models:
        data = np.load(sample / f"{model['model_id']}.npz")
        species = [str(s) for s in data["species"]]
        if species != list(model["dynamic_species"]):
            raise SystemExit(f"{sample}/{model['model_id']}.npz: species {species} differ from "
                             f"{model['dynamic_species']}")
        X = np.asarray(data["X"], dtype=float)
        Y = np.asarray(data["dXdt"], dtype=float)
        negatives[model["model_id"]] = int((X < 0).sum())
        for eq in model["equations"]:
            rows.append(equation_error(sample, model, eq, X, Y, species))
    return {"negative_state_entries": negatives,
            "negative_state_entries_total": sum(negatives.values()), "equations": rows}


def _summary(rows: list[dict]) -> dict:
    es = [r["e"] for r in rows]
    finite = [v for v in es if v != math.inf]
    return {"n": len(rows), "e_min": min(es), "e_median": float(np.median(es)),
            "e_max": max(es), "e_nonfinite": len(es) - len(finite),
            "floor_raised": sum(r["floor_raised"] for r in rows),
            "tau_raised": sum(r["tau_raised"] for r in rows),
            "FLOOR_L_min": min(r["FLOOR_L"] for r in rows),
            "FLOOR_L_max": max(r["FLOOR_L"] for r in rows),
            "TAU_L_min": min(r["TAU_L"] for r in rows),
            "TAU_L_max": max(r["TAU_L"] for r in rows)}


def text_report(res: dict) -> str:
    L = [f"Target error e and level thresholds FLOOR_L, TAU_L ({res['axis']}"
         + (f" {res['level_name']}" if res.get("level_name") else "") + ")",
         f"command: {res['command']}",
         f"data/verify_manifest.py: exit code {res['verify_manifest']['exit_code']}; "
         f"{res['verify_manifest']['output']}",
         f"manifest_hash {res['manifest_hash']}",
         "Rule: " + "; ".join(f"{k} = {v}" for k, v in res["rule"].items()
                              if k in ("e", "FLOOR_L", "TAU_L")),
         f"Use: {res['rule']['use']}",
         f"Scope: {res['rule']['scope']}", ""]
    for path, s in res["samples"].items():
        sm = s["summary"]
        L += [f"sample {path}: e min {sm['e_min']:.3e}, median {sm['e_median']:.3e}, max "
              f"{sm['e_max']:.3e}; FLOOR_L > 1e-20 for {sm['floor_raised']} of {sm['n']}; TAU_L "
              f"> 1.49e-8 for {sm['tau_raised']} of {sm['n']}; negative state entries "
              f"{s['negative_state_entries_total']}",
              f"  {'equation':<34} {'kin':<4} {'e':>10} {'FLOOR_L':>10} {'TAU_L':>10} "
              f"{'t_max':>5} {'ss_t0':>6} {'nonfin':>6}"]
        for r in s["equations"]:
            share = "-" if r["residual_ss_share_t0"] is None else f"{r['residual_ss_share_t0']:.3f}"
            tmax = "-" if r["time_index_max_residual_ss"] is None else \
                str(r["time_index_max_residual_ss"])
            L.append(f"  {r['model_id'] + ':' + r['variable']:<34} "
                     f"{'MA' if r['kinetic_class'] == 'mass_action' else 'SAT':<4} "
                     f"{r['e']:>10.3e} {r['FLOOR_L']:>10.3e} {r['TAU_L']:>10.3e} {tmax:>5} "
                     f"{share:>6} {r['nonfinite_f_dep_rows']:>6}")
        L.append("")
    sm = res["summary"]
    L += [f"All samples: e min {sm['e_min']:.3e}, median {sm['e_median']:.3e}, max "
          f"{sm['e_max']:.3e}; FLOOR_L > 1e-20 for {sm['floor_raised']} of {sm['n']}; TAU_L > "
          f"1.49e-8 for {sm['tau_raised']} of {sm['n']}",
          "Columns: t_max = time index with the largest residual sum of squares over replicates; "
          "ss_t0 = share of the residual sum of squares at time index 0; nonfin = rows where "
          "f_dep(X) is not finite (e, FLOOR_L, TAU_L then inf)."]
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.perturb_target_error",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--level", help="level directory runs/perturb/<axis>/<level> (level.json); "
                                     "axis noise or deriv")
    src.add_argument("--samples", nargs="+", help="sample directories (check mode)")
    parser.add_argument("--out", help="output JSON under runs/perturb/ (default with --level: "
                                      "<level>/target_error.json; required with --samples)")
    args = parser.parse_args(argv)

    level = None
    if args.level is not None:
        level_dir = (REPO_ROOT / args.level).resolve() if not Path(args.level).is_absolute() \
            else Path(args.level).resolve()
        level = json.loads((level_dir / "level.json").read_text())
        if level["axis"] not in THRESHOLD_AXES:
            parser.error(f"axis {level['axis']}: level thresholds apply to {THRESHOLD_AXES} only; "
                         "levels of the other axes keep FLOOR and TAU_DETECT")
        samples = [(REPO_ROOT / p).resolve() for p in level["samples"].values()]
        out = Path(args.out) if args.out else level_dir / "target_error.json"
    else:
        if not args.out:
            parser.error("--out is required with --samples")
        samples = [((REPO_ROOT / p) if not Path(p).is_absolute() else Path(p)).resolve()
                   for p in args.samples]
        out = Path(args.out)
    out = (out if out.is_absolute() else Path.cwd() / out).resolve()
    if PERTURB_DIR.resolve() not in out.parents:
        parser.error(f"--out must be under {PERTURB_DIR}")

    vm = verify_manifest()
    models = [m for m in json.loads(MODELS_PATH.read_text())["models"] if m["stratum"] == "A"]
    per_sample, all_rows = {}, []
    for sample in samples:
        meta = json.loads((sample / "meta.json").read_text())
        if meta["manifest_hash"] != vm["manifest_hash"]:
            raise SystemExit(f"{_rel(sample)}: sample manifest_hash {meta['manifest_hash']} "
                             f"differs from data/ {vm['manifest_hash']}")
        if level is not None and (meta.get("perturbation") or {}).get("axis") != level["axis"]:
            raise SystemExit(f"{_rel(sample)}: meta.json perturbation axis differs from "
                             f"level.json {level['axis']}")
        s = sample_errors(sample, models)
        s["seed"] = meta.get("seed")
        s["summary"] = _summary(s["equations"])
        per_sample[_rel(sample)] = s
        all_rows += s["equations"]
        print(f"{_rel(sample)}: e min {s['summary']['e_min']:.3e} median "
              f"{s['summary']['e_median']:.3e} max {s['summary']['e_max']:.3e}", flush=True)

    cmd = ["python -m srcontrol.perturb_target_error"]
    cmd += ["--level", args.level] if args.level else ["--samples", *args.samples]
    if args.out:
        cmd += ["--out", args.out]
    result = {
        "command": " ".join(cmd),
        "manifest_hash": vm["manifest_hash"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "axis": level["axis"] if level else "check",
        "level_name": level["level_name"] if level else None,
        "level_dir": _rel(level_dir) if level else None,
        "definition": "docs/gap_report.md (section Level thresholds)",
        "rule": RULE,
        "FLOOR": FLOOR,
        "TAU_DETECT": TAU_DETECT,
        "summary": _summary(all_rows),
        "samples": per_sample,
    }
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(result), indent=2) + "\n")
    out.with_suffix(".txt").write_text(text_report(result))
    print(f"manifest_hash {vm['manifest_hash']}")
    print(f"wrote {_rel(out)} and {_rel(out.with_suffix('.txt'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
