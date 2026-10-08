"""Scorer: select one candidate per equation from each stored Pareto front and score it.

    .venv/bin/python -m srcontrol.score --runs <run dir> [<run dir> ...] [--out <path under runs/>]

For every run directory written by srcontrol.fit and every one of the 38 stratum A equations, each
selection rule below picks one row of the stored hall of fame using only (complexity, loss,
expression); nothing is refitted. The selected PySR expression, written in
x0..x{S-1}, is converted to sympy in species names through the stored variable-name mapping (float
literals become the rationals with the same decimal expansion), and scored with
srcontrol.recovery.recovered against deposited_rhs (unchanged skeleton scorer).

Selection rules (model-agnostic):
  pysr_best  PySR model_selection="best": among rows with loss <= 1.5 x the minimum loss, the
             highest score, score_i = -log(loss_i / loss_{i-1}) / (complexity_i - complexity_{i-1})
             over the front in complexity order (score of the first row 0; inf when loss_i = 0);
             ties go to the lower complexity.
  accuracy   the lowest loss; ties go to the lower complexity.
  exact_floor
             among rows with loss / var(y) <= 1e-20 (relative MSE 1e-20 = relative RMS 1e-10), the
             lowest complexity (ties go to the lower loss); if no row qualifies, the pysr_best row.
             var(y) is the population variance (ddof 0) of the fitted target column (dXdt of the
             equation's variable) over all rows of the run's sample, read from the sample .npz.
             The branch that applied ("floor" or "pysr_best_fallback") is stored per equation.
             Reason: the targets are noise-free, so a row whose loss is at
             float64 roundoff relative to the target's spread is an exact fit.

The rule named in each run's config (selection_rule) is the configured rule; its counts are the
reported counts (minimum over runs). Counts under every rule are reported. With runs of several
configs, runs are also grouped by config name and the minimum over runs is reported per config and
rule (per_config).

An equation without a hall of fame, with an empty front, or whose selected expression fails to
convert or to score counts as not recovered, with the error stored.

Output: score.json (default <run dir>/score.json for one run; --out is required for several).
Scoring uses sympy alone (numpy only to read the sample targets for exact_floor); this module
imports neither pysr nor roadrunner.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import sympy
from sympy.parsing.sympy_parser import parse_expr, rationalize, standard_transformations

from srcontrol.recovery import MODELS_PATH, REPO_ROOT, _manifest_hash, recovered

RUNS_DIR = REPO_ROOT / "runs"
CLASSES = ("mass_action", "saturating")
M292 = "BIOMD0000000292"
EXACT_FLOOR_REL_MSE = 1e-20
_TRANSFORMATIONS = standard_transformations + (rationalize,)


# ---------------------------------------------------------------------------------------------
# Selection rules: functions of the front alone
# ---------------------------------------------------------------------------------------------


def _loss(row: dict) -> float:
    return float(row["loss"])


def front_scores(front: list[dict]) -> list[float]:
    """PySR's score column (pysr.sr.calculate_scores), recomputed from (complexity, loss)."""
    scores, last_loss, last_c = [], None, 0
    for row in front:
        loss, c = _loss(row), int(row["complexity"])
        if last_loss is None:
            s = 0.0
        elif loss > 0.0:
            s = -math.log(loss / last_loss) / (c - last_c)
        else:
            s = math.inf
        scores.append(s)
        last_loss, last_c = loss, c
    return scores


def select_pysr_best(front: list[dict]) -> int:
    scores = front_scores(front)
    threshold = 1.5 * min(_loss(r) for r in front)
    eligible = [i for i, r in enumerate(front) if _loss(r) <= threshold and not math.isnan(scores[i])]
    return max(eligible, key=lambda i: (scores[i], -i))


def select_accuracy(front: list[dict]) -> int:
    return min(range(len(front)), key=lambda i: (_loss(front[i]), i))


def select_exact_floor(front: list[dict], var_y: float) -> tuple[int, str]:
    """(index, branch): the lowest-complexity row with loss <= 1e-20 * var(y) (ties to the lower
    loss), branch "floor"; else the pysr_best row, branch "pysr_best_fallback"."""
    threshold = EXACT_FLOOR_REL_MSE * var_y
    eligible = [i for i, r in enumerate(front) if _loss(r) <= threshold]
    if eligible:
        return min(eligible, key=lambda i: (int(front[i]["complexity"]), _loss(front[i]), i)), "floor"
    return select_pysr_best(front), "pysr_best_fallback"


RULES: dict[str, Callable[[list[dict], float], tuple[int, str | None]]] = {
    "pysr_best": lambda front, var_y: (select_pysr_best(front), None),
    "accuracy": lambda front, var_y: (select_accuracy(front), None),
    "exact_floor": select_exact_floor,
}
RULE_TEXT = {
    "pysr_best": "PySR model_selection='best': highest score among rows with loss <= 1.5 x minimum "
                 "loss (ties to lower complexity)",
    "accuracy": "lowest loss (ties to lower complexity)",
    "exact_floor": "lowest complexity among rows with loss / var(y) <= 1e-20 (ties to lower loss), "
                   "var(y) the population variance of the fitted target over all sample rows; "
                   "the pysr_best row if no row qualifies",
}


def target_variance(sample: Path, model: dict, variable: str) -> tuple[float, int]:
    """(population variance, row count) of the fitted target column: dXdt of `variable` over all
    replicates and times of the sample, as srcontrol.fit builds y."""
    data = np.load(sample / f"{model['model_id']}.npz")
    species = [str(s) for s in data["species"]]
    if species != list(model["dynamic_species"]):
        raise SystemExit(f"{sample}/{model['model_id']}.npz: species {species} differ from "
                         f"dynamic_species {model['dynamic_species']}")
    y = np.asarray(data["dXdt"], dtype=float)[..., species.index(variable)].reshape(-1)
    return float(np.var(y)), int(y.size)


# ---------------------------------------------------------------------------------------------
# Conversion and scoring
# ---------------------------------------------------------------------------------------------


def to_sympy(equation: str, variable_names: dict[str, str]) -> sympy.Expr:
    """PySR expression string in x0..xk -> sympy expression in species symbols."""
    local = {x: sympy.Symbol(s) for x, s in variable_names.items()}
    expr = parse_expr(equation, local_dict=local, transformations=_TRANSFORMATIONS)
    expr = sympy.sympify(expr)
    unknown = expr.free_symbols - set(local.values())
    if unknown:
        raise ValueError(f"symbols outside the inputs: {sorted(map(str, unknown))}")
    if expr.has(sympy.nan, sympy.zoo, sympy.oo, -sympy.oo):
        raise ValueError(f"non-finite value in expression: {sympy.sstr(expr)}")
    return expr


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return _finite(obj)


def score_equation(front: list[dict], variable_names: dict[str, str], species: list[str],
                   deposited: str, rule: str, var_y: float) -> dict:
    if not front:
        return {"selected_index": None, "verdict": False, "error": "empty hall of fame"}
    i, branch = RULES[rule](front, var_y)
    row = front[i]
    out = {"selected_index": i, "complexity": int(row["complexity"]), "loss": _loss(row),
           "equation": row["equation"], "expression": None, "candidate_skeleton": None,
           "deposited_skeleton": None, "verdict": False, "coefficient_error": None, "error": None}
    if rule == "exact_floor":
        out["branch"] = branch
        out["relative_mse"] = _loss(row) / var_y if var_y > 0 else None
        out["n_rows_at_floor"] = sum(_loss(r) <= EXACT_FLOOR_REL_MSE * var_y for r in front)
    try:
        expr = to_sympy(row["equation"], variable_names)
        out["expression"] = sympy.sstr(expr)
    except Exception as exc:
        out["error"] = f"conversion: {exc!r}"
        return out
    try:
        rec = recovered(expr, deposited, species)
    except Exception as exc:
        out["error"] = f"scoring: {exc!r}"
        return out
    err = rec.coefficient_error
    out.update({
        "candidate_skeleton": rec.candidate.text,
        "deposited_skeleton": rec.deposited.text,
        "verdict": bool(rec.recovered),
        "coefficient_error": None if err is None else {
            "relative": list(err.relative), "max": err.max, "median": err.median},
    })
    return out


def _counts(rows: list[dict], rule: str) -> dict:
    counts = {"overall": sum(r["rules"][rule]["verdict"] for r in rows)}
    for cls in CLASSES:
        counts[cls] = sum(r["rules"][rule]["verdict"] for r in rows if r["kinetic_class"] == cls)
    return counts


def _sample_dir(meta: dict) -> Path:
    """The run's sample directory, resolved against this project; its seed and manifest_hash must
    match the ones the fit recorded."""
    sample = meta["sample"]
    path = Path(sample["path"])
    path = path if path.is_absolute() else REPO_ROOT / path
    if not (path / "meta.json").is_file():
        raise SystemExit(f"sample {path} not found (needed for the exact_floor target variance)")
    smeta = json.loads((path / "meta.json").read_text())
    if smeta.get("seed") != sample["seed"] or smeta.get("manifest_hash") != sample["manifest_hash"]:
        raise SystemExit(f"sample {path}: seed/manifest_hash {smeta.get('seed')}/"
                         f"{smeta.get('manifest_hash')} differ from the run's "
                         f"{sample['seed']}/{sample['manifest_hash']}")
    return path


def score_run(run: Path, models: list[dict]) -> dict:
    meta = json.loads((run / "run_meta.json").read_text())
    config = meta["config"]["content"]
    configured = config.get("selection_rule")
    sample_dir = _sample_dir(meta)
    rows = []
    for model in models:
        mid, species = model["model_id"], list(model["dynamic_species"])
        for eq in model["equations"]:
            base = {"model_id": mid, "variable": eq["variable"],
                    "kinetic_class": eq["kinetic_class"], "deposited_rhs": eq["deposited_rhs"]}
            hof_path = run / "hof" / f"{mid}__{eq['variable']}.json"
            if not hof_path.exists():
                missing = {"selected_index": None, "verdict": False,
                           "error": "no hall of fame file"}
                rows.append({**base, "front_size": 0, "variable_names": None,
                             "rules": {rule: dict(missing) for rule in RULES}})
                continue
            hof = json.loads(hof_path.read_text())
            if list(hof["variable_names"].values()) != species:
                raise SystemExit(f"{hof_path}: variable names {hof['variable_names']} differ from "
                                 f"dynamic_species {species}")
            var_y, n_rows = target_variance(sample_dir, model, eq["variable"])
            if hof.get("rows") is not None and int(hof["rows"]) != n_rows:
                raise SystemExit(f"{hof_path}: fitted on {hof['rows']} rows, sample has {n_rows}")
            front = hof["hall_of_fame"]
            per_rule = {rule: score_equation(front, hof["variable_names"], species,
                                             eq["deposited_rhs"], rule, var_y) for rule in RULES}
            rows.append({**base, "front_size": len(front),
                         "target_variance": var_y, "target_rows": n_rows,
                         "variable_names": hof["variable_names"],
                         "pysr_selected_index": hof.get("pysr_selected_index"),
                         "pysr_best_matches_pysr_selection": (
                             per_rule["pysr_best"]["selected_index"] == hof.get("pysr_selected_index")),
                         "wall_time_s": hof.get("wall_time_s"),
                         "rules": per_rule})

    totals = {"overall": len(rows), **{c: sum(r["kinetic_class"] == c for r in rows)
                                       for c in CLASSES}}
    sample = meta["sample"]
    m292 = sample["per_model"].get(M292, {})
    note_292 = (f"{M292} (3 equations) fitted on {m292.get('replicates')} replicates x "
                f"{sample['M']} times = {(m292.get('replicates') or 0) * sample['M']} rows; "
                f"{m292.get('draws')} draws, {m292.get('failures')} integration failures")
    errors = {rule: [f"{r['model_id']}:{r['variable']}: {r['rules'][rule]['error']}"
                     for r in rows if r["rules"][rule].get("error")] for rule in RULES}
    return {
        "run": _rel(run),
        "config": {"name": config.get("name"), "path": meta["config"]["path"],
                   "sha256_canonical_json": meta["config"]["sha256_canonical_json"]},
        "configured_rule": configured,
        "random_state": meta["random_state"],
        "sample": {"path": sample["path"], "seed": sample["seed"], "P": sample["P"],
                   "N": sample["N"], "M": sample["M"]},
        "fit_manifest_hash": meta["manifest_hash"],
        "fit_status": meta.get("status"),
        "fit_errors": meta.get("errors", []),
        "julia_compile_s": meta.get("timing", {}).get("julia_compile_s"),
        "totals": totals,
        "counts": {rule: _counts(rows, rule) for rule in RULES},
        "exact_floor_branches": {
            b: sum(r["rules"]["exact_floor"].get("branch") == b for r in rows)
            for b in ("floor", "pysr_best_fallback")},
        "row_count_note": note_292,
        "pysr_best_disagrees_with_pysr_selection": [
            f"{r['model_id']}:{r['variable']}" for r in rows
            if r.get("pysr_best_matches_pysr_selection") is False],
        "errors": errors,
        "equations": rows,
    }


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _resolve_out(out: str | None, runs: list[Path]) -> Path:
    if out is None:
        if len(runs) != 1:
            raise SystemExit("--out is required with more than one run")
        return runs[0].resolve() / "score.json"
    path = (Path(out) if Path(out).is_absolute() else Path.cwd() / out).resolve()
    if RUNS_DIR.resolve() not in path.parents:
        raise SystemExit(f"--out must be under {RUNS_DIR}; got {path}")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.score", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="run directories (srcontrol.fit)")
    parser.add_argument("--out", help="output JSON under runs/ (default <run>/score.json, one run)")
    args = parser.parse_args(argv)
    runs = [Path(r) for r in args.runs]
    for r in runs:
        if not (r / "run_meta.json").is_file():
            parser.error(f"no run_meta.json in {r}")
    out = _resolve_out(args.out, runs)

    manifest_hash = _manifest_hash()
    models = [m for m in json.loads(MODELS_PATH.read_text())["models"] if m["stratum"] == "A"]
    results = [score_run(r, models) for r in runs]
    for res in results:
        if res["fit_manifest_hash"] != manifest_hash:
            raise SystemExit(f"{res['run']}: fit manifest_hash {res['fit_manifest_hash']} differs "
                             f"from data/ {manifest_hash}")

    configured = sorted({res["configured_rule"] for res in results}, key=str)
    config_hashes = sorted({res["config"]["sha256_canonical_json"] for res in results})
    minimum = _minimum(results)
    per_config = {name: _config_group(group) for name, group in _by_config(results).items()}
    summary = {
        "command": " ".join(["python -m srcontrol.score", "--runs", *args.runs]
                            + (["--out", args.out] if args.out else [])),
        "manifest_hash": manifest_hash,
        "rules": RULE_TEXT,
        "configured_rule": configured[0] if len(configured) == 1 else configured,
        "n_runs": len(results),
        "configs_identical": len(config_hashes) == 1,
        "random_states_distinct": len({r["random_state"] for r in results}) == len(results),
        "sample_seeds_distinct": len({r["sample"]["seed"] for r in results}) == len(results),
        "counts_per_run": {res["run"]: res["counts"] for res in results},
        "minimum_over_runs": minimum,
        "minimum_over_runs_note": ("over all runs given, whatever their config; per_config holds "
                                   "the minimum per config name"),
        "per_config": per_config,
        "runs": results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(summary), indent=2) + "\n")

    print(f"manifest_hash {manifest_hash}")
    for res in results:
        t = res["totals"]
        print(f"run {res['run']} (config {res['config']['name']}, random_state "
              f"{res['random_state']}, sample seed {res['sample']['seed']}, configured rule "
              f"{res['configured_rule']})")
        for rule in RULES:
            c = res["counts"][rule]
            print(f"  {rule}: recovered {c['overall']}/{t['overall']}, mass_action "
                  f"{c['mass_action']}/{t['mass_action']}, saturating "
                  f"{c['saturating']}/{t['saturating']}; errors {len(res['errors'][rule])}")
            for e in res["errors"][rule]:
                print(f"    error {e}")
        b = res["exact_floor_branches"]
        print(f"  exact_floor branches: floor {b['floor']}, pysr_best_fallback "
              f"{b['pysr_best_fallback']}")
        print(f"  {res['row_count_note']}")
        if res["fit_errors"]:
            print(f"  fit errors: {res['fit_errors']}")
    for rule in RULES:
        m = minimum[rule]
        print(f"minimum over {len(results)} run(s), {rule}: {m['overall']}, mass_action "
              f"{m['mass_action']}, saturating {m['saturating']}")
    if len(per_config) > 1:
        for name, group in per_config.items():
            for rule in RULES:
                m = group["minimum_over_runs"][rule]
                print(f"config {name} ({group['n_runs']} run(s)), minimum {rule}: {m['overall']}, "
                      f"mass_action {m['mass_action']}, saturating {m['saturating']}")
    print(f"wrote {_rel(out)}")
    return 0


def _minimum(results: list[dict]) -> dict:
    return {rule: {k: min(res["counts"][rule][k] for res in results)
                   for k in ("overall", *CLASSES)} for rule in RULES}


def _by_config(results: list[dict]) -> dict[str, list[dict]]:
    """Runs grouped by config name, names in sorted order (c0, c1, ...)."""
    groups: dict[str, list[dict]] = {}
    for res in results:
        groups.setdefault(str(res["config"]["name"]), []).append(res)
    return dict(sorted(groups.items()))


def _config_group(group: list[dict]) -> dict:
    hashes = sorted({res["config"]["sha256_canonical_json"] for res in group})
    configured = sorted({res["configured_rule"] for res in group}, key=str)
    return {
        "runs": [res["run"] for res in group],
        "n_runs": len(group),
        "config_sha256_canonical_json": hashes[0] if len(hashes) == 1 else hashes,
        "configs_identical": len(hashes) == 1,
        "configured_rule": configured[0] if len(configured) == 1 else configured,
        "random_states": [res["random_state"] for res in group],
        "sample_seeds": [res["sample"]["seed"] for res in group],
        "random_states_distinct": len({r["random_state"] for r in group}) == len(group),
        "sample_seeds_distinct": len({r["sample"]["seed"] for r in group}) == len(group),
        "counts_per_run": {res["run"]: res["counts"] for res in group},
        "exact_floor_branches_per_run": {res["run"]: res["exact_floor_branches"] for res in group},
        "minimum_over_runs": _minimum(group),
    }


if __name__ == "__main__":
    raise SystemExit(main())
