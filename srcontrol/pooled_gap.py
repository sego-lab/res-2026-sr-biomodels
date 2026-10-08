"""Gap diagnostics, pooled mode: D1-D5 and the mechanism class per (pool, equation) that
srcontrol.pooled_score leaves unrecovered (configuration c13: restarts of one sample pooled by
srcontrol.pool.pooled_front, exact_floor on the pooled front, output step on the selected row).

    .venv/bin/python -m srcontrol.gap_report --pooled-score <pooled_score.json> \\
        --out <path under runs/> [--thresholds <target_error.json>] \\
        [--thresholds-key-by-seed] [--level-target-error <target_error.json>] \\
        [--multiple-conditions]

Entered through srcontrol.gap_report.main; writes <out> (JSON) and <out stem>.txt. The four
options are default off and each leaves every output exactly as it was when omitted:
--thresholds replaces FLOOR and TAU_DETECT by the file's FLOOR_L and TAU_L per (sample, equation),
--thresholds-key-by-seed finds a pair's entry by the analysed sample's root seed instead of its
path, --level-target-error applies the level-error floor (the at-floor test becomes
max(FLOOR_C, e^2) with e the pair's own relative target error at the analysed level), and
--multiple-conditions applies the multiple-condition rule (a pair holding two or more mechanism conditions
is inconclusive under the condition key multiple_mechanism_conditions, and D1 records the
distinguishability and detectability of every term it finds not identifiable, non-finite values
included). srcontrol.gap_report.main states each option; docs/gap_report.md states the first three.

Inputs, read only: pooled_score.json (pools, members in restart order, per equation verdict_with,
the selected row and the output step), each member run's run_meta.json and stored hall of fame
(hof/<model>__<var>.json, cross-checked against pysr/<model>__<var>/hall_of_fame.csv), the pool's
shared sample and data/models.json deposited_rhs. Nothing is refitted; this module imports neither
pysr nor roadrunner. The deposited equations are used here (diagnostics may); nothing in this
module is used by srcontrol.fit, srcontrol.score or srcontrol.pooled_score.

Per pool, for every stratum A equation, the pooled front is rebuilt with srcontrol.pool (load_run,
load_front, pooled_front; members in restart order) and compared with pooled_score.json: pooled
front size, member front sizes, var(y), and the selected row (pooled index, source run, source
index, complexity, loss). The selection is re-derived on the rebuilt front and must give the same
index and branch: srcontrol.score.select_exact_floor where pooled_score.json records no per-pair
selection floor, and srcontrol.pooled_score.select_floor at that floor where it does
(thresholds_applied.selection_floor_rel_mse, written since the selection floor was fixed from the
control). Any difference exits non-zero before any diagnostic is computed.

Per (pool, equation) with verdict_with false:
  D1, D2, D3, D5  the computations of srcontrol.gap_report (assess_equation summary as in
                  gap_report.analyse, d2_complexity, deposited_losses, front_diagnostics,
                  negligible_terms_only) on the pooled front and the shared sample; maxsize from
                  the members' run_meta.json (all members share one config, checked).
  D4              pooled-front rows with the deposited skeleton (complexity, L, source member);
                  the row exact_floor chose (pooled_score.json 'selected'); the output step on that
                  row from pooled_score.json: output expression, its skeleton, pruned operands and
                  truncated terms.
  class           srcontrol.gap_report.classify; its 'the rule chose another row' is the
                  pooled_score.json selected row. Without --multiple-conditions the rule is
                  srcontrol.gap_report.CLASS_RULE unchanged; with it, CLASS_RULE_MULTIPLE.
Search rows are split into (a) the pooled front holds a deposited-skeleton row (above the floor)
and (b) it holds none. Statement: docs/gap_report.md, section "Pooled mode".
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from srcontrol.gap_report import (CLASS_RULE, CLASS_RULE_MULTIPLE, FLOOR, MECHANISMS,
                                  PYSR_DEFAULT_BINARY, PYSR_DEFAULT_MAXSIZE, TAU_DETECT,
                                  TAU_DISTINGUISH, _counts, _g, _rel, classify, d1_record,
                                  d2_complexity, deposited_losses, front_diagnostics,
                                  verify_manifest)
from srcontrol.identifiability import assess_equation
from srcontrol.pool import load_front, load_run, pooled_front
from srcontrol.pooled_score import sample_seed_from_meta, select_floor
from srcontrol.recovery import MODELS_PATH, REPO_ROOT
from srcontrol.score import CLASSES, M292, _clean, select_exact_floor, target_variance

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

FORBIDDEN_PARAMS = ("binary_operators", "unary_operators", "complexity_of_operators",
                    "complexity_of_constants", "complexity_of_variables")
SELECTED_FIELDS = ("source_run", "source_index", "complexity", "loss")
CLASS_RULE_NOTE = ("srcontrol.gap_report.classify unchanged; 'the rule chose another row' is the "
                   "selected row of pooled_score.json (exact_floor on the pooled front, before the "
                   "output step)")
SPLIT_TEXT = {"a": "pooled front holds a deposited-skeleton row (above the floor)",
              "b": "pooled front holds no deposited-skeleton row"}


# ---------------------------------------------------------------------------------------------
# Members, config, rebuilt fronts
# ---------------------------------------------------------------------------------------------


def _members(pool: dict, manifest_hash: str) -> list[dict]:
    """The pool's member runs (srcontrol.pool.load_run) in restart order, checked against
    pooled_score.json."""
    listed = pool["members"]
    if [m["restart"] for m in listed] != list(range(len(listed))):
        raise SystemExit(f"pool {pool['pool']}: members not listed in restart order 0..n-1: "
                         f"{[m['restart'] for m in listed]}")
    runs = []
    for m in listed:
        r = load_run(REPO_ROOT / m["run"], manifest_hash)
        if r["run"] != m["run"]:
            raise SystemExit(f"pool {pool['pool']}: run path {r['run']} != {m['run']}")
        for key in ("random_state", "sample_seed", "sample_path"):
            if r[key] != m[key]:
                raise SystemExit(f"pool {pool['pool']} {m['run']}: {key} {r[key]} in run_meta, "
                                 f"{m[key]} in pooled_score.json")
        runs.append(r)
    dirs = {str(r["sample_dir"].resolve()) for r in runs}
    seeds = {r["sample_seed"] for r in runs}
    if len(dirs) != 1 or len(seeds) != 1 or runs[0]["sample_seed"] != pool["sample_seed"]:
        raise SystemExit(f"pool {pool['pool']}: members do not share the pool's sample: "
                         f"{sorted(dirs)} {sorted(seeds)}")
    return runs


def _pool_config(pool: dict, runs: list[dict]) -> dict:
    """maxsize, timeout and config hash shared by the pool's members (run_meta.json); the M292
    sample note."""
    maxsizes, timeouts, shas, notes = set(), set(), set(), set()
    for r in runs:
        meta = json.loads((r["path"] / "run_meta.json").read_text())
        params = meta["pysr_params_used"]
        for key in FORBIDDEN_PARAMS:
            if key in params:
                raise SystemExit(f"{r['run']}: pysr_params sets {key}; the D2 node count assumes "
                                 "PySR defaults")
        maxsizes.add(int(params.get("maxsize", PYSR_DEFAULT_MAXSIZE)))
        timeouts.add(params.get("timeout_in_seconds"))
        shas.add(meta["config"].get("sha256_file"))
        pm = meta["sample"]["per_model"].get(M292, {})
        notes.add((pm.get("replicates"), meta["sample"]["M"], pm.get("draws"), pm.get("failures")))
    if len(maxsizes) != 1 or len(shas) != 1 or len(notes) != 1:
        raise SystemExit(f"pool {pool['pool']}: members differ in maxsize {maxsizes}, config "
                         f"sha256_file {shas} or {M292} sample record {notes}")
    rep, M, draws, failures = notes.pop()
    return {"maxsize": maxsizes.pop(), "timeouts": timeouts, "config_sha256_file": shas.pop(),
            "note_292": f"{pool['pool']}: {rep} replicates x {M} times = {(rep or 0) * M} rows, "
                        f"{draws} draws, {failures} failures"}


def rebuild_pool(pool: dict, runs: list[dict], models: list[dict]) -> tuple[dict, list[str]]:
    """Rebuilt pooled front per equation, and the differences from pooled_score.json."""
    sample_dir = runs[0]["sample_dir"]
    by_eq = {(e["model_id"], e["variable"]): e for e in pool["equations"]}
    fronts_out, problems = {}, []
    for model in models:
        for eq in model["equations"]:
            key = (model["model_id"], eq["variable"])
            tag = f"pool {pool['pool']} {key[0]}:{key[1]}"
            ps = by_eq.get(key)
            if ps is None:
                problems.append(f"{tag}: not in pooled_score.json")
                continue
            var_y, n_rows = target_variance(sample_dir, model, eq["variable"])
            fronts, vns, files = [], [], {}
            for r in runs:
                hof = load_front(r, model, eq["variable"], n_rows)
                files[r["run"]] = hof is not None
                if hof is not None:
                    fronts.append((r["run"], hof["front"]))
                    vns.append(hof["variable_names"])
            if any(v != vns[0] for v in vns):
                problems.append(f"{tag}: member variable-name mappings differ")
                continue
            pooled = pooled_front(fronts)
            if abs(var_y - float(ps["target_variance"])) > 1e-12 * abs(var_y):
                problems.append(f"{tag}: var(y) {var_y} != {ps['target_variance']}")
            if len(pooled) != ps["pooled_front_size"]:
                problems.append(f"{tag}: rebuilt front size {len(pooled)} != "
                                f"{ps['pooled_front_size']}")
            sizes = {run: len(f) for run, f in fronts}
            if sizes != ps["member_front_sizes"]:
                problems.append(f"{tag}: member front sizes {sizes} != {ps['member_front_sizes']}")
            sel = ps["selected"]
            if sel is None:
                if pooled:
                    problems.append(f"{tag}: no selected row in pooled_score.json, rebuilt front "
                                    f"has {len(pooled)} rows")
            elif not pooled or not 0 <= sel["pooled_index"] < len(pooled):
                problems.append(f"{tag}: selected pooled_index {sel['pooled_index']} outside the "
                                f"rebuilt front ({len(pooled)} rows)")
            else:
                row = _clean(pooled[sel["pooled_index"]])
                bad = [f"{f} {row[f]!r} != {sel[f]!r}" for f in SELECTED_FIELDS if row[f] != sel[f]]
                ta = ps.get("thresholds_applied") or {}
                pair_floor = ta.get("selection_floor_rel_mse")
                if pair_floor is None:
                    i, branch = select_exact_floor(pooled, var_y)
                    fn = "select_exact_floor"
                else:
                    i, branch = select_floor(pooled, var_y, float(pair_floor))
                    fn = f"select_floor(floor={float(pair_floor)!r})"
                if (i, branch) != (sel["pooled_index"], sel["branch"]):
                    bad.append(f"{fn} ({i}, {branch}) != "
                               f"({sel['pooled_index']}, {sel['branch']})")
                if bad:
                    problems.append(f"{tag}: selected row: " + "; ".join(bad))
            fronts_out[key] = {"pooled": pooled, "variable_names": vns[0] if vns else None,
                               "var_y": var_y, "n_rows": n_rows, "hof_files": files}
    return fronts_out, problems


def _csv_check(run: dict, mid: str, var: str) -> bool | None:
    """Stored hall-of-fame rows against pysr/<model>__<var>/hall_of_fame.csv (row count and
    complexities), as srcontrol.gap_report.analyse checks them; None without the csv."""
    hof_path = run["path"] / "hof" / f"{mid}__{var}.json"
    csv_path = run["path"] / "pysr" / f"{mid}__{var}" / "hall_of_fame.csv"
    if not hof_path.is_file() or not csv_path.is_file():
        return None
    front = json.loads(hof_path.read_text())["hall_of_fame"]
    with csv_path.open(newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    return len(raw) == len(front) and all(int(r["Complexity"]) == int(h["complexity"])
                                          for r, h in zip(raw, front))


# ---------------------------------------------------------------------------------------------
# Per (pool, equation)
# ---------------------------------------------------------------------------------------------


def _d1(deposited: str, species: list, X: np.ndarray, y: np.ndarray,
        tau_detect: float = TAU_DETECT, term_values: bool = False) -> dict:
    """D1 as srcontrol.gap_report.analyse summarizes assess_equation; tau_detect defaults to
    TAU_DETECT (axis levels: TAU_L). tau_distinguish is TAU_DISTINGUISH, the assess_equation
    default, at every level.

    term_values False (the default) is the record as before. True adds the per-term
    distinguishability and detectability of every term found not identifiable, non-finite values
    included, and the two tolerances (srcontrol.gap_report.d1_record)."""
    a = assess_equation(deposited, species, X, y, tau_detect=tau_detect)
    return d1_record(a, tau_distinguish=TAU_DISTINGUISH, tau_detect=tau_detect,
                     term_values=term_values)


def _source(row: dict, restart_of: dict) -> dict:
    return {"source_run": row["source_run"], "source_restart": restart_of[row["source_run"]],
            "source_index": row["source_index"]}


def analyse_pooled(pool: dict, runs: list[dict], model: dict, eq: dict, ps: dict, rebuilt: dict,
                   maxsize: int, caches: dict, thresholds: dict | None = None,
                   level_e: float | None = None, multiple_conditions: bool = False) -> dict:
    """multiple_conditions: False (the default) leaves the class rule and the D1 record as before. True
    applies the multiple-condition rule: srcontrol.gap_report.classify records a pair holding two or
    more mechanism conditions as inconclusive under multiple_mechanism_conditions, and D1 carries
    the distinguishability and detectability of every term found not identifiable, non-finite
    values included, with the tolerances they were compared against. No threshold changes.

    thresholds: None (FLOOR, TAU_DETECT) or the (sample, equation) entry of a
    srcontrol.perturb_target_error file (FLOOR_L, TAU_L; axis levels).

    level_e: None (the default) leaves the at-floor test exactly as before, the file's own
    FLOOR_L. A value is the pair's own relative target error e at the analysed level, read from
    that level's target_error.json, and applies the level-error floor: the floor of the pair
    becomes max(FLOOR_C, e^2) with FLOOR_C = max(1e-20, L_dep), the k = 1 form
    (the file's FLOOR_L is its k = 4 member). TAU is TAU_L either way."""
    floor_c = None
    if thresholds is None:
        floor, tau = FLOOR, TAU_DETECT
    else:
        tau = float(thresholds["TAU_L"])
        if level_e is None:
            floor = float(thresholds["FLOOR_L"])
        else:
            floor_c = max(FLOOR, float(thresholds["L_dep"]))
            floor = max(floor_c, float(level_e) ** 2)
    mid, var = model["model_id"], eq["variable"]
    species = list(model["dynamic_species"])
    deposited = eq["deposited_rhs"]
    sample_dir = runs[0]["sample_dir"]
    restart_of = {r["run"]: i for i, r in enumerate(runs)}
    pooled, vn = rebuilt["pooled"], rebuilt["variable_names"]
    if not pooled:
        raise SystemExit(f"pool {pool['pool']} {mid}:{var}: empty pooled front; the diagnostics "
                         "need at least one front row")

    data = np.load(sample_dir / f"{mid}.npz")
    names = [str(s) for s in data["species"]]
    if names != species:
        raise SystemExit(f"{sample_dir}/{mid}.npz: species {names} differ from {species}")
    Xa, dX = np.asarray(data["X"], dtype=float), np.asarray(data["dXdt"], dtype=float)
    R, M, S = Xa.shape
    X = Xa.reshape(R * M, S)
    y = dX[..., names.index(var)].reshape(R * M)
    var_y, n_rows = rebuilt["var_y"], rebuilt["n_rows"]

    key1 = (str(sample_dir), mid, var)
    if key1 not in caches["d1"]:
        caches["d1"][key1] = _d1(deposited, species, X, y, tau, term_values=multiple_conditions)
    d1 = caches["d1"][key1]
    key2 = (mid, var, maxsize)
    if key2 not in caches["d2"]:
        caches["d2"][key2] = d2_complexity(deposited, species, X, maxsize)
    d2 = caches["d2"][key2]
    c2 = d2["complexity"]
    key3 = (str(sample_dir), mid, var)
    if key3 not in caches["d3"]:
        caches["d3"][key3] = deposited_losses(deposited, species, X, y, var_y)
    d3 = dict(caches["d3"][key3])

    fd = front_diagnostics(pooled, vn, species, deposited, X, y, var_y, floor, tau)
    rows = fd["rows"]
    for r in rows:
        r.update(_source(pooled[r["index"]], restart_of))
    le = [r for r in rows if r["complexity"] <= c2]
    best_le = min(le, key=lambda r: r["L"]) if le else None
    best_all = min(rows, key=lambda r: r["L"])
    d3.update({
        "F_le": best_le["L"] if best_le else math.inf,
        "F_le_complexity": best_le["complexity"] if best_le else None,
        "F_all": best_all["L"],
        "F_all_complexity": best_all["complexity"],
        "deposited_below_front_le": d3["L_star"] < (best_le["L"] if best_le else math.inf),
        "deposited_below_front_all": d3["L_star"] < best_all["L"],
    })
    checked = [r for r in rows if r["L_recomputed"] is not None and r["L"] > 1e-12]
    loss_recheck = {
        "rows_compared": len(checked),
        "max_rel_diff": max((abs(r["L_recomputed"] - r["L"]) / r["L"] for r in checked),
                            default=None),
        "rows_with_L_le_1e-12_not_compared": sum(1 for r in rows if r["L"] <= 1e-12),
    }
    complexity_check = {
        "rows": len(rows),
        "printed_nodes_equal_pysr_complexity": sum(1 for r in rows
                                                   if r.get("printed_nodes") == r["complexity"]),
    }

    sel, step, with_ = ps["selected"], ps["output_step"] or {}, ps["with"]
    chosen = {"index": sel["pooled_index"], "pooled_index": sel["pooled_index"],
              "source_run": sel["source_run"], "source_restart": sel["source_restart"],
              "source_index": sel["source_index"], "complexity": sel["complexity"],
              "L": sel["L"], "branch": sel["branch"],
              "skeleton": ps["without"]["candidate_skeleton"],
              "deposited_skeleton": bool(ps["without"]["verdict"]),
              "equation": sel["equation_named"]}
    output_step = {"output_expression": step.get("output_expression"),
                   "output_skeleton": with_.get("output_skeleton"),
                   "pruned_equation": step.get("pruned_named"),
                   "prune_change_rel_rms": step.get("prune_change_rel_rms"),
                   "pruned_operands": step.get("pruned_operands", []),
                   "truncated_terms": step.get("truncated_terms", []),
                   "modified": step.get("modified"),
                   "errors": list(step.get("errors", [])) + ([f"with: {with_['error']}"]
                                                              if with_.get("error") else [])}
    d4 = {"deposited_skeleton": fd["deposited_skeleton"],
          "deposited_skeleton_rows": [{"index": r["index"], "complexity": r["complexity"],
                                       "L": r["L"], "at_floor": r["L"] <= floor,
                                       **_source(pooled[r["index"]], restart_of)}
                                      for r in rows if r["deposited_skeleton"]],
          "chosen": chosen, "output_step": output_step}
    d5 = {"any": any("alternative" in r for r in rows),
          "rows": [{"index": r["index"], "complexity": r["complexity"], "L": r["L"],
                    "skeleton": r["skeleton"], **_source(pooled[r["index"]], restart_of),
                    **r["alternative"]}
                   for r in rows if "alternative" in r]}
    cls = classify(d1, d2, d3, d4, d5, maxsize, floor, multiple_conditions=multiple_conditions)
    split = None
    if cls["class"] == "search":
        if any(r["at_floor"] for r in d4["deposited_skeleton_rows"]):
            raise AssertionError(f"{mid}:{var}: search row with a deposited-skeleton floor row")
        split = "a" if d4["deposited_skeleton_rows"] else "b"
    res = {
        "pool": pool["pool"], "sample_seed": pool["sample_seed"], "sample": pool["sample_path"],
        "members": [r["run"] for r in runs], "random_states": [r["random_state"] for r in runs],
        "model_id": mid, "variable": var,
        "kinetic_class": eq["kinetic_class"], "deposited_rhs": deposited,
        "target_variance": var_y, "target_rows": n_rows, "front_size": len(pooled),
        "member_front_sizes": ps["member_front_sizes"],
        "hof_matches_pysr_csv": {r["run"]: _csv_check(r, mid, var) for r in runs},
        "D1": d1,
        "D2": {k: d2[k] for k in ("complexity", "form", "tree", "maxsize", "within_maxsize",
                                  "is_upper_bound")},
        "D3": d3, "D4": d4, "D5": d5,
        "class": cls["class"], "conditions_met": cls["conditions_met"], "reason": cls["reason"],
        "search_split": split,
        "checks": {"loss_recheck": loss_recheck, "complexity_check": complexity_check,
                   "deposited_skeleton_equals_pooled_score":
                       fd["deposited_skeleton"] == with_.get("deposited_skeleton")},
        "front": [{k: r.get(k) for k in ("index", "source_run", "source_restart", "source_index",
                                          "complexity", "L", "L_recomputed", "skeleton",
                                          "deposited_skeleton", "error")} for r in rows],
    }
    if thresholds is not None:
        res["thresholds"] = {"e": thresholds["e"], "FLOOR_L": float(thresholds["FLOOR_L"]),
                             "TAU_L": tau}
        if level_e is not None:
            e2 = float(level_e) ** 2
            res["thresholds"].update({
                "L_dep_thresholds_file": float(thresholds["L_dep"]),
                "FLOOR_C": floor_c, "level_e": float(level_e), "level_e_squared": e2,
                "floor_applied": floor,
                "floor_applied_source": "FLOOR_C" if floor_c >= e2 else "level e^2",
            })
    return res


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------


def _split_counts(rows: list[dict]) -> dict:
    s = [r for r in rows if r["class"] == "search"]
    return {"search": len(s), "a": sum(r["search_split"] == "a" for r in s),
            "b": sum(r["search_split"] == "b" for r in s)}


def _per_equation(rows: list[dict], pools: list[str], models: list[dict]) -> list[dict]:
    out = []
    for model in models:
        for eq in model["equations"]:
            mine = {r["pool"]: r for r in rows
                    if r["model_id"] == model["model_id"] and r["variable"] == eq["variable"]}
            if not mine:
                continue
            d2 = next(iter(mine.values()))["D2"]

            def per(f):
                return [f(mine[p]) if p in mine else None for p in pools]
            out.append({
                "model_id": model["model_id"], "variable": eq["variable"],
                "kinetic_class": eq["kinetic_class"],
                "pools_not_recovered": len(mine),
                "classes_per_pool": [mine[p]["class"] if p in mine else "recovered"
                                     for p in pools],
                "search_split_per_pool": per(lambda r: r["search_split"]),
                "D2_complexity": d2["complexity"], "D2_form": d2["form"],
                "D2_within_maxsize": d2["within_maxsize"],
                "D1_verdicts": per(lambda r: r["D1"]["verdict"]),
                "L_star_per_pool": per(lambda r: r["D3"]["L_star"]),
                "F_le_per_pool": per(lambda r: r["D3"]["F_le"]),
                "F_all_per_pool": per(lambda r: r["D3"]["F_all"]),
            })
    return out


def text_report(res: dict) -> str:
    L = [
        "Gap diagnostics, pooled mode: srcontrol.pooled_score output "
        f"(config {res['config']['name']}; exact_floor on the pooled front, output step)",
        f"command: {res['command']}",
        f"data/verify_manifest.py: exit code {res['verify_manifest']['exit_code']}; "
        f"{res['verify_manifest']['output']}",
        f"manifest_hash {res['manifest_hash']} (pooled_score file: "
        f"{res['pooled_score_manifest_hash']})",
        f"pooled_score file: {res['pooled_score_file']}",
        f"maxsize {res['maxsize']}; operators {' '.join(res['binary_operators'])} (no unary); "
        f"timeout_in_seconds {res['timeout_in_seconds']}",
        "",
        "Members per pool (restart index = order in pooled_score.json; random_state, sample "
        "seed):",
    ]
    for p in res["pools"]:
        L.append(f"  pool {p['pool']} (sample {p['sample_path']}, seed {p['sample_seed']}): "
                 f"{p['n_unrecovered']} unrecovered equation(s)")
        for m in p["members"]:
            L.append(f"    restart {m['restart']}: {m['run']} (random_state {m['random_state']}, "
                     f"sample seed {m['sample_seed']})")
        L.append(f"    {M292}: {p['note_292']}")
    rc = res["rebuilt_front_check"]
    L += ["", f"Rebuilt-front check (all equations of all pools; front size, member front sizes, "
              f"var(y), selected row source run/source index/complexity/loss and "
              f"select_exact_floor index/branch): {rc['equations_checked']} equations, "
              f"{len(rc['differences'])} differences; passed {rc['passed']}",
          "",
          "L = loss / var(y). D2 is an upper bound on the minimum complexity. FLOOR = 1e-20."
          if "thresholds" not in res else
          "L = loss / var(y). D2 is an upper bound on the minimum complexity. Level thresholds "
          f"from {res['thresholds']['file']} (axis {res['thresholds']['axis']}, level "
          f"{res['thresholds']['level_name']}): FLOOR_L replaces FLOOR (1e-20) and TAU_L replaces "
          "TAU_DETECT (1.49e-8) per (sample, equation) (docs/gap_report.md, section Level "
          "thresholds); the class rule text states the default values."
          + ("" if "level_target_error" not in res else
             "  Level floor: the at-floor test is max(FLOOR_C, e^2) per (sample, equation), "
             "FLOOR_C = max(1e-20, L_dep) from the thresholds file (the k = 1 form; its FLOOR_L "
             "is the k = 4 member) and e the pair's own relative target error at the analysed "
             f"level, from {res['level_target_error']['file']}. TAU is TAU_L unchanged."),
          "Class rule (first match): " + " | ".join(res["class_rule"]),
          f"Note: {res['class_rule_note']}",
          *([] if "multiple_conditions" not in res else
            ["Multiple-condition rule (--multiple-conditions): " + res["multiple_conditions"]["class_rule"]
             + ". "
             + res["multiple_conditions"]["d1_record"] + ". Scope: "
             + res["multiple_conditions"]["scope"] + ".",
             "Multiple-condition rule, rows carrying D1 per-term values for the terms found not "
             f"identifiable: {sum('not_identifiable_term_values' in r['D1'] for r in res['rows'])}"
             f" of {len(res['rows'])} ("
             f"{sum(len(r['D1'].get('not_identifiable_term_values') or []) for r in res['rows'])}"
             " term values)"]),
          "",
          "Per (pool, equation) with verdict_with false:",
          f"{'pool':<7} {'equation':<32} {'kin':<4} {'D1':<5} {'D2':>3} {'L_dep':>9} "
          f"{'L_refit':>9} {'F_le':>9} {'c':>3} {'F_all':>9} {'c':>3} {'D4 dep rows':<22} "
          f"{'chosen':<10} {'D5':<14} class"]
    for r in res["rows"]:
        d3, d4, d5 = r["D3"], r["D4"], r["D5"]
        dep = ",".join(f"{x['complexity']}{'*' if x['at_floor'] else ''}r{x['source_restart']}"
                       for x in d4["deposited_skeleton_rows"]) or "-"
        ch = d4["chosen"]
        chosen = (f"{ch['complexity']}/{'fl' if ch['branch'] == 'floor' else 'fb'}"
                  f"r{ch['source_restart']}")
        alt = ",".join(f"{x['complexity']}{'n' if x['negligible_terms_only'] else 'd'}"
                       for x in d5["rows"]) or "-"
        cls = r["class"] + (f" ({r['search_split']})" if r["search_split"] else "")
        L.append(
            f"{r['pool']:<7} {r['model_id'] + ':' + r['variable']:<32} "
            f"{'MA' if r['kinetic_class'] == 'mass_action' else 'SAT':<4} "
            f"{'id' if r['D1']['verdict'] == 'identifiable' else 'NOT':<5} "
            f"{r['D2']['complexity']:>3} {_g(d3['L_dep']):>9} {_g(d3['L_refit']):>9} "
            f"{_g(d3['F_le']):>9} {str(d3['F_le_complexity'] or '-'):>3} {_g(d3['F_all']):>9} "
            f"{d3['F_all_complexity']:>3} {dep:<22} {chosen:<10} {alt:<14} {cls}")
    if "thresholds" in res:
        a6 = "level_target_error" in res
        L += ["", "Level thresholds per (pool, equation) (e, FLOOR_L, TAU_L)"
                  + (" and the level floor applied (FLOOR_C, level e, "
                     "max(FLOOR_C, e^2)):" if a6 else ":")]
        for r in res["rows"]:
            t = r["thresholds"]
            line = (f"  {r['pool']:<7} {r['model_id'] + ':' + r['variable']:<32} e "
                    f"{_g(t['e'])}  FLOOR_L {_g(t['FLOOR_L'])}  TAU_L {_g(t['TAU_L'])}")
            if a6 and "floor_applied" in t:
                line += (f"  FLOOR_C {_g(t['FLOOR_C'])}  e_level {_g(t['level_e'])}  floor "
                         f"{_g(t['floor_applied'])} ({t['floor_applied_source']})")
            L.append(line)
    L += [
        "",
        "Columns: D2 = complexity of the smallest form found; F_le = lowest pooled-front L at "
        "complexity <= D2 (c its complexity); F_all = lowest pooled-front L (c its complexity); "
        "D4 dep rows = complexities of pooled-front rows with the deposited skeleton (* = L <= "
        "FLOOR; rN = source restart N); chosen = complexity of the exact_floor row / fl floor "
        "branch, fb pysr_best fallback / rN source restart; D5 = complexities of different-skeleton "
        "rows with L <= FLOOR (n = negligible terms only, d = different function); class (a)/(b) "
        "for search: " + "; ".join(f"({k}) {v}" for k, v in SPLIT_TEXT.items()) + ".",
        "",
        "Output step on the selected row (from pooled_score.json):",
    ]
    for r in res["rows"]:
        o = r["D4"]["output_step"]
        pruned = "; ".join(f"{x['sign']}({x['operand']})" for x in o["pruned_operands"]) or "none"
        trunc = "; ".join(f"{x['term']} [{x['part']}, {x['contribution']:.2e}]"
                          for x in o["truncated_terms"]) or "none"
        L.append(f"  {r['pool']} {r['model_id']}:{r['variable']}: pruned operands: {pruned}; "
                 f"truncated: {trunc}; errors {len(o['errors'])}")
        L.append(f"      output skeleton    {o['output_skeleton']}")
        L.append(f"      deposited skeleton {r['D4']['deposited_skeleton']}")
    L += ["", "Per equation across pools (classes per pool in pool order "
              f"{', '.join(p['pool'] for p in res['pools'])}; 'recovered' = recovered):",
          f"{'equation':<32} {'kin':<4} {'D2':>3} {'form':<22} {'n':>2}  classes"]
    for p in res["per_equation"]:
        L.append(f"{p['model_id'] + ':' + p['variable']:<32} "
                 f"{'MA' if p['kinetic_class'] == 'mass_action' else 'SAT':<4} "
                 f"{p['D2_complexity']:>3} {p['D2_form']:<22} {p['pools_not_recovered']:>2}  "
                 f"{' / '.join(p['classes_per_pool'])}")

    def table(title, c):
        out = ["", title, f"{'class':<18} {'mass_action':>11} {'saturating':>10} {'overall':>7}"]
        for m in (*MECHANISMS, "total"):
            out.append(f"{m:<18} {c[m]['mass_action']:>11} {c[m]['saturating']:>10} "
                       f"{c[m]['overall']:>7}")
        return out
    L += table("Counts per class x kinetic class, all pools ((pool, equation) pairs):",
               res["counts"])
    for pool, c in res["counts_per_pool"].items():
        L += table(f"Counts per class x kinetic class, pool {pool}:", c)
    sp = res["search_split"]
    L += ["", "Search rows split: " + "; ".join(f"({k}) {v}" for k, v in SPLIT_TEXT.items()),
          f"  all pools: search {sp['overall']['search']}, (a) {sp['overall']['a']}, "
          f"(b) {sp['overall']['b']}"]
    for pool, c in sp["per_pool"].items():
        L.append(f"  {pool}: search {c['search']}, (a) {c['a']}, (b) {c['b']}")
    d2s = res["d2_unrecovered_saturating"]
    L += ["", "D2 of unrecovered saturating equations: "
          + ", ".join(f"{k}={v}" for k, v in d2s["values"].items()),
          f"  above maxsize {res['maxsize']}: {d2s['above_maxsize']}",
          f"rows where L_star < F_le: {res['n_deposited_below_front_le']} of {len(res['rows'])}",
          "", "Checks: " + json.dumps(res["checks"])]
    return "\n".join(L) + "\n"


def _sample_seed_for_thresholds(sample_dir: Path, path_arg: str, model_id: str,
                                variable: str) -> int:
    """The root seed of a sample, from its meta.json (srcontrol.pooled_score.sample_seed_from_meta).
    Raises SystemExit naming the thresholds file and the equation when the seed cannot be read."""
    try:
        return sample_seed_from_meta(Path(sample_dir))
    except ValueError as exc:
        where = f": equation {model_id}:{variable}" if model_id else ""
        raise SystemExit(f"{path_arg}{where}: {exc}")


def _load_thresholds(path_arg: str, mh: str, key_by_seed: bool = False) -> tuple[dict, dict]:
    """A srcontrol.perturb_target_error file: its header and {(sample key, model, variable): entry}.

    key_by_seed selects the sample part of the key and nothing else: False (the default) uses the
    file's own sample path, as before; True uses that sample's root seed read from its meta.json
    (srcontrol.pooled_score.sample_seed_from_meta), so a level can be analysed against the frozen
    control's thresholds. No threshold value is changed either way."""
    te = json.loads(Path(path_arg).read_text())
    if te.get("manifest_hash") != mh:
        raise SystemExit(f"{path_arg}: manifest_hash {te.get('manifest_hash')} differs from data/ "
                         f"{mh}")
    sample_seeds: dict[str, int] = {}
    if key_by_seed:
        seed_of_sample: dict[int, str] = {}
        for s in te["samples"]:
            seed = _sample_seed_for_thresholds(REPO_ROOT / s, path_arg, "", "")
            declared = te["samples"][s].get("seed")
            if declared is not None and int(declared) != seed:
                raise SystemExit(f"{path_arg}: sample {s}: recorded seed {declared} differs from "
                                 f"meta.json seed {seed}")
            if seed in seed_of_sample:
                raise SystemExit(f"{path_arg}: samples {seed_of_sample[seed]} and {s} carry the "
                                 f"same root seed {seed}; entries cannot be resolved by seed "
                                 f"(--thresholds-key-by-seed)")
            seed_of_sample[seed] = s
            sample_seeds[s] = seed
    lookup = {((sample_seeds[s] if key_by_seed else s), e["model_id"], e["variable"]): e
              for s, rec in te["samples"].items() for e in rec["equations"]}
    head = {"file": _rel(Path(path_arg)), "axis": te["axis"], "level_name": te["level_name"],
            "level_dir": te["level_dir"], "command": te["command"],
            "manifest_hash": te["manifest_hash"], "rule": te["rule"]}
    if key_by_seed:
        head["keying"] = {
            "mode": "sample root seed", "option": "--thresholds-key-by-seed",
            "seed_source": "the 'seed' field of <sample_dir>/meta.json",
            "thresholds_file_sample_seeds": sample_seeds,
            "note": "entries are found by root seed, not by sample path, so a level is analysed at "
                    "the thresholds file's own FLOOR_L and TAU_L; no threshold value and no class "
                    "condition is changed. Absent: entries were found by sample path.",
        }
    return head, lookup


def run_pooled(pooled_score_arg: str, out_arg: str, out: Path,
               thresholds_arg: str | None = None,
               thresholds_key_by_seed: bool = False,
               level_target_error_arg: str | None = None,
               multiple_conditions: bool = False) -> int:
    """multiple_conditions: False (the default) leaves every output exactly as before. True applies
    the multiple-condition rule, both of its changes: the class rule becomes CLASS_RULE_MULTIPLE
    (a pair holding two or more of the four mechanism conditions is inconclusive under the
    condition key multiple_mechanism_conditions instead of taking the first of them in the rule
    order) and D1 records the distinguishability and detectability of every term it finds not
    identifiable, non-finite values included, with the tolerances they were compared against. It
    changes the classifier's record and the attributed/inconclusive boundary only: no threshold,
    no diagnostic, no scoring and no recovery verdict.

    thresholds_arg: None (FLOOR, TAU_DETECT; outputs as before) or a
    srcontrol.perturb_target_error file (axis levels: FLOOR_L, TAU_L per (sample, equation)).

    thresholds_key_by_seed selects how a pair's entry is found and nothing else: False (the default)
    by the analysed sample's path, as before; True by that sample's root seed from its meta.json,
    which is what applying the frozen control's thresholds to a level requires.
    Under the default the analysed sample is the thresholds file's own, so its var(y) must equal
    the entry's target_variance and that is required as before; by seed the two are different
    samples by construction, so both variances are recorded on the row instead.

    level_target_error_arg: None (the default) leaves every output exactly as before. A path is the
    ANALYSED level's own target_error.json, read for the pair's own relative target error e only
    (level-error floor): the at-floor test becomes max(FLOOR_C, e^2) per (sample, equation)
    with FLOOR_C = max(1e-20, L_dep) from the --thresholds file. It requires --thresholds; no
    threshold of the --thresholds file other than L_dep and TAU_L is applied, and scoring is
    untouched."""
    t_start = time.time()
    vm = verify_manifest()
    mh = vm["manifest_hash"]
    ps_path = Path(pooled_score_arg)
    ps = json.loads(ps_path.read_text())
    if ps["manifest_hash"] != mh:
        raise SystemExit(f"pooled_score manifest_hash {ps['manifest_hash']} differs from data/ {mh}")
    models = [m for m in json.loads(MODELS_PATH.read_text())["models"] if m["stratum"] == "A"]
    th_head, th_lookup = (None, None) if thresholds_arg is None else \
        _load_thresholds(thresholds_arg, mh, key_by_seed=thresholds_key_by_seed)
    th_seed_of_dir: dict[int, str] = {}
    if level_target_error_arg is not None and thresholds_arg is None:
        raise SystemExit("--level-target-error requires --thresholds")
    lv_head, lv_lookup = (None, None) if level_target_error_arg is None else \
        _load_thresholds(level_target_error_arg, mh)

    pools, configs, rebuilt, problems, n_checked = [], {}, {}, [], 0
    for pool in ps["pools"]:
        runs = _members(pool, mh)
        configs[pool["pool"]] = _pool_config(pool, runs)
        fronts, probs = rebuild_pool(pool, runs, models)
        n_checked += len(pool["equations"])
        pools.append((pool, runs))
        rebuilt[pool["pool"]] = fronts
        problems += probs
    shas = {c["config_sha256_file"] for c in configs.values()}
    maxsizes = {c["maxsize"] for c in configs.values()}
    if len(shas) != 1 or shas != {ps["config"]["sha256_file"]} or len(maxsizes) != 1:
        problems.append(f"config across pools: sha256_file {shas} (pooled_score.json "
                        f"{ps['config']['sha256_file']}), maxsize {maxsizes}")
    if problems:
        raise SystemExit("rebuilt-front check failed:\n  " + "\n  ".join(problems))
    print(f"rebuilt-front check: {n_checked} equations in {len(pools)} pools, 0 differences",
          flush=True)
    maxsize = maxsizes.pop()

    caches: dict = {"d1": {}, "d2": {}, "d3": {}}
    rows, pool_out = [], []
    model_by_id = {m["model_id"]: m for m in models}
    for pool, runs in pools:
        n_unrec = 0
        for e in pool["equations"]:
            if e["with"]["verdict"]:
                continue
            n_unrec += 1
            model = model_by_id[e["model_id"]]
            eq = next(q for q in model["equations"] if q["variable"] == e["variable"])
            rb = rebuilt[pool["pool"]][(e["model_id"], e["variable"])]
            th = None
            if th_lookup is not None:
                sample_rel = _rel(runs[0]["sample_dir"])
                if thresholds_key_by_seed:
                    seed = _sample_seed_for_thresholds(runs[0]["sample_dir"], thresholds_arg,
                                                       e["model_id"], e["variable"])
                    other = th_seed_of_dir.setdefault(seed, sample_rel)
                    if other != sample_rel:
                        raise SystemExit(f"{thresholds_arg}: equation {e['model_id']}:"
                                         f"{e['variable']}: analysed samples {other} and "
                                         f"{sample_rel} carry the same root seed {seed}; entries "
                                         f"cannot be resolved by seed "
                                         f"(--thresholds-key-by-seed)")
                    key = (seed, e["model_id"], e["variable"])
                    where = f"root seed {seed} (sample {sample_rel})"
                else:
                    key = (sample_rel, e["model_id"], e["variable"])
                    where = f"sample {sample_rel}"
                th = th_lookup.get(key)
                if th is None:
                    raise SystemExit(f"{thresholds_arg}: no entry for {where} "
                                     f"{e['model_id']}:{e['variable']}")
                if not thresholds_key_by_seed and \
                        abs(float(th["target_variance"]) - rb["var_y"]) > 1e-12 * abs(rb["var_y"]):
                    raise SystemExit(f"{thresholds_arg}: {sample_rel} {e['model_id']}:"
                                     f"{e['variable']} var(y) {th['target_variance']} != "
                                     f"{rb['var_y']}")
            level_e = None
            if lv_lookup is not None:
                sample_rel = _rel(runs[0]["sample_dir"])
                lv = lv_lookup.get((sample_rel, e["model_id"], e["variable"]))
                if lv is None:
                    raise SystemExit(f"{level_target_error_arg}: no entry for sample {sample_rel} "
                                     f"{e['model_id']}:{e['variable']}")
                if abs(float(lv["target_variance"]) - rb["var_y"]) > 1e-12 * abs(rb["var_y"]):
                    raise SystemExit(f"{level_target_error_arg}: {sample_rel} {e['model_id']}:"
                                     f"{e['variable']} var(y) {lv['target_variance']} != "
                                     f"{rb['var_y']}")
                level_e = float(lv["e"])
            t0 = time.time()
            r = analyse_pooled(pool, runs, model, eq, e, rb, maxsize, caches, th, level_e,
                               multiple_conditions=multiple_conditions)
            if thresholds_key_by_seed and "thresholds" in r:
                r["thresholds"]["target_variance_thresholds_file"] = \
                    float(th["target_variance"])
                r["thresholds"]["target_variance_analysed_sample"] = float(rb["var_y"])
            r["wall_s"] = time.time() - t0
            rows.append(r)
            print(f"{pool['pool']} {r['model_id']}:{r['variable']} D2 {r['D2']['complexity']} "
                  f"class {r['class']}{' (' + r['search_split'] + ')' if r['search_split'] else ''}"
                  f" ({r['wall_s']:.1f} s)", flush=True)
        pool_out.append({
            "pool": pool["pool"], "sample_seed": pool["sample_seed"],
            "sample_path": pool["sample_path"],
            "members": [{"run": r["run"], "restart": i, "random_state": r["random_state"],
                         "sample_seed": r["sample_seed"]} for i, r in enumerate(runs)],
            "note_292": configs[pool["pool"]]["note_292"],
            "counts_with": pool["counts_with"], "n_unrecovered": n_unrec,
        })

    labels = [p["pool"] for p in pool_out]
    timeouts = set().union(*(c["timeouts"] for c in configs.values()))
    sat = dict(sorted({f"{r['model_id']}:{r['variable']}": r["D2"]["complexity"]
                       for r in rows if r["kinetic_class"] == "saturating"}.items()))
    lr = [r["checks"]["loss_recheck"]["max_rel_diff"] for r in rows
          if r["checks"]["loss_recheck"]["max_rel_diff"] is not None]
    cc = [r["checks"]["complexity_check"] for r in rows]
    csv_vals = [v for r in rows for v in r["hof_matches_pysr_csv"].values()]
    result = {
        "command": f"python -m srcontrol.gap_report --pooled-score {pooled_score_arg} "
                   f"--out {out_arg}",
        "mode": "pooled",
        "manifest_hash": mh,
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "pooled_score_file": _rel(ps_path),
        "pooled_score_manifest_hash": ps["manifest_hash"],
        "pooled_score_command": ps["command"],
        "pooled_score_rule": ps["rule"],
        "config": ps["config"],
        "maxsize": maxsize,
        "timeout_in_seconds": sorted(timeouts, key=str)[0] if len(timeouts) == 1 else
        sorted(timeouts, key=str),
        "binary_operators": list(PYSR_DEFAULT_BINARY),
        "floor": FLOOR,
        "tau_detect": TAU_DETECT,
        "definition": "docs/gap_report.md (section Pooled mode)",
        "class_rule": CLASS_RULE_MULTIPLE if multiple_conditions else CLASS_RULE,
        "class_rule_note": CLASS_RULE_NOTE,
        "search_split_text": SPLIT_TEXT,
        "d2_note": "D2 is the smallest node count over the forms listed in the "
                   "srcontrol.gap_report docstring; it is an upper bound on the minimum PySR "
                   "complexity of deposited_rhs",
        "pools": pool_out,
        "rebuilt_front_check": {"equations_checked": n_checked, "differences": problems,
                                "passed": not problems,
                                "fields": ["pooled_front_size", "member_front_sizes",
                                           "target_variance", *SELECTED_FIELDS,
                                           "select_exact_floor (index, branch)"]},
        "counts": _counts(rows),
        "counts_per_pool": {p: _counts([r for r in rows if r["pool"] == p]) for p in labels},
        "search_split": {"overall": _split_counts(rows),
                         "per_pool": {p: _split_counts([r for r in rows if r["pool"] == p])
                                      for p in labels}},
        "d2_unrecovered_saturating": {
            "values": sat,
            "above_maxsize": sum(v > maxsize for v in sat.values()),
            "range": [min(sat.values()), max(sat.values())] if sat else None,
        },
        "n_deposited_below_front_le": sum(r["D3"]["deposited_below_front_le"] for r in rows),
        "checks": {
            "rows": len(rows),
            "member_hof_matches_pysr_csv": f"{sum(v is True for v in csv_vals)}/{len(csv_vals)}"
                                           f" (no csv: {sum(v is None for v in csv_vals)})",
            "loss_recheck_max_rel_diff_over_rows_with_L_gt_1e-12": max(lr) if lr else None,
            "front_rows_printed_nodes_equal_pysr_complexity":
                f"{sum(c['printed_nodes_equal_pysr_complexity'] for c in cc)}/"
                f"{sum(c['rows'] for c in cc)}",
            "deposited_skeleton_equals_pooled_score":
                sum(r["checks"]["deposited_skeleton_equals_pooled_score"] for r in rows),
            "rows_lost_by_output_step (selected row has the deposited skeleton)":
                sum(r["D4"]["chosen"]["deposited_skeleton"] for r in rows),
        },
        "per_equation": _per_equation(rows, labels, models),
        "d2_forms": {f"{k[0]}:{k[1]}": v["forms"] for k, v in caches["d2"].items()},
        "wall_s": None,
        "rows": rows,
    }
    if th_head is not None:
        result["command"] += f" --thresholds {thresholds_arg}"
        if thresholds_key_by_seed:
            result["command"] += " --thresholds-key-by-seed"
        result["floor"] = "FLOOR_L per (sample, equation): rows[].thresholds"
        result["tau_detect"] = "TAU_L per (sample, equation): rows[].thresholds"
        result["thresholds"] = th_head
    if lv_head is not None:
        result["command"] += f" --level-target-error {level_target_error_arg}"
        result["floor"] = ("max(FLOOR_C, e^2) per (sample, equation): rows[].thresholds "
                           "(level floor)")
        result["level_floor"] = {
            "floor_rule": "FLOOR_C = max(1e-20, L_dep) from the --thresholds file (the frozen k = 1 "
                          "form; the file's FLOOR_L is its k = 4 member); the "
                          "at-floor test that decides class conditions 1, 4, 5 and 6 is "
                          "L_star <= max(FLOOR_C, e^2), e the pair's own relative target error at "
                          "the analysed level",
            "tau_rule": "TAU_L from the --thresholds file, unchanged",
            "scope": "the classifier only; scoring is untouched and no recovery verdict "
                     "changes",
        }
        result["level_target_error"] = lv_head
    if multiple_conditions:
        result["command"] += " --multiple-conditions"
        result["multiple_conditions"] = {
            "class_rule": "a pair whose conditions hold two or more of the four mechanism "
                          "conditions (data-limited, selection, representational, search) carries "
                          "the condition key multiple_mechanism_conditions and is classed "
                          "inconclusive, instead of taking the first of them in the rule order; "
                          "deposited_not_at_floor and contradiction_d1_d5 keep their precedence "
                          "and multiple_mechanism_conditions is an inconclusive condition too",
            "d1_record": "D1 records, for every term assess_equation finds not identifiable, that "
                         "term's distinguishability and detectability as assess_equation reports "
                         "them (non-finite values included, srcontrol.identifiability._finite), "
                         "in rows[].D1.not_identifiable_term_values, with the tolerances they "
                         "were compared against in rows[].D1.tau_distinguish and "
                         "rows[].D1.tau_detect; the existing minima over the finite values are "
                         "unchanged and still recorded",
            "mechanism_conditions": ["data-limited", "selection", "representational", "search"],
            "inconclusive_conditions": ["deposited_not_at_floor", "contradiction_d1_d5",
                                        "multiple_mechanism_conditions"],
            "scope": "the classifier's record and the attributed/inconclusive boundary only: no "
                     "threshold, no diagnostic, no scoring, no recovery verdict and no reported "
                     "level changes",
        }
    result["wall_s"] = time.time() - t_start
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(result), indent=2) + "\n")
    txt = out.with_suffix(".txt")
    txt.write_text(text_report(result))
    print(f"manifest_hash {mh}")
    print(f"wrote {_rel(out)} and {_rel(txt)}")
    return 0
