"""perturb-d weak-form scorer and weak target-error files.

    .venv/bin/python -m srcontrol.perturb_d_weak_score target-error --m <M> --n <N> --h <H>
    .venv/bin/python -m srcontrol.perturb_d_weak_score score --mode weak|pointwise \\
        --pool <run dir> [...] [--pool ...] --out <dir under runs/> --thresholds <target_error.json> \\
        --models <model_id ...> [--thresholds-key-by-seed]

target-error: writes runs/perturb-d/weak/m<M>-n<N>-h<H>/target_error.json (the 8 data/models.json
models) and .../data-bm/target_error.json (BIOMD0000001047, 900) from the pilot-r1.json rows at
(M, H) (revised norm), with the keys and fields of the central-difference target_error.json
files: samples keyed by the screen source sample directory (runs/perturb-d/screen/m<M>-n100-d1/<group>/
s<seed>, whose first N replicates are the weak-form sample and whose meta.json holds the seed and the data/
manifest hash); per equation e = e_w, L_dep (weak), FLOOR_L = max(1e-20, 4 L_dep), TAU_L =
max(1.49e-8, e_w), target_variance = var(y) over the weak rows, mean_y2, rows (N (M - 2H)),
residual_ss_share_t0 = share_first_center, lag1, share_first, share_last. Values are copied from
pilot-r1.json, not recomputed.

score: srcontrol.pooled_score's per-(sample, equation) logic with the prediction space as a
parameter F and the target y (--mode):
  pointwise  F = identity; y = the stored central-difference dXdt column of the sample
             (srcontrol.pooled_score.load_sample / srcontrol.score.target_variance); rows R M.
             This is the check of the adaptation: on the local control fits with the control's
             own target_error.json it must reproduce the control's per-sample saturating counts.
  weak       F(v)_c = sum_l a_l v(t_{c+l}) per replicate (srcontrol.perturb_d_weak.filtered);
             y = the revised weak target (srcontrol.perturb_d_weak.weak_target) of the weak-form sample
             (first N replicates of the run's sample directory; M, N, H from run_meta.json weak);
             rows N (M - 2H).
Per pool and equation, as srcontrol.pooled_score.score_equation_pooled:
  (1) pooled front: srcontrol.pool.load_front / pooled_front (unchanged) of the member runs.
  (2) selection: srcontrol.pooled_score.select_floor (unchanged) with floor max(1e-20, k L_dep)
      (srcontrol.pooled_score.PerPairThresholds, unchanged; rule relative, k = 1) and var(y) the
      population variance of y over the rows of the sample (weak rows in weak mode).
  (3) output step on the selected row: the greedy pruning loop of srcontrol.gap_report.
      prune_negligible with the change measured as ||F(change)|| / ||y|| (cumulative against the
      unpruned tree), then canonical-form truncation with term contribution |coef| ||F(h)|| / ||y||,
      h as srcontrol.gap_report._term_contributions (numerator: rem / D; denominator:
      -f rem / D). In pointwise mode f = y (the stored target, exactly _term_contributions); in
      weak mode no pointwise target exists, so f is the candidate's own value (the pruned
      expression evaluated on the stored states), the prediction whose change the step measures.
      tau = TAU_L of the pair. Failure handling as srcontrol.pooled_score.output_step. In
      pointwise mode the result is also compared with srcontrol.pooled_score.output_step
      (unchanged) and the equality is recorded per equation.
  (4) verdicts: 'with' = srcontrol.recovery.recovered(output, deposited_rhs) (unchanged);
      'without' = srcontrol.pooled_score.score_selected (unchanged) on the selected row.
  False-positive check (unchanged): relative RMS ||f_out - f_dep|| / ||f_dep|| on the stored states
  of the sample, flagged above TAU_L.
(1)-(3) read only the fronts, the candidate, the variable mapping and the sample; deposited_rhs is
read only in (4), the false-positive check and (through the thresholds file) L_dep and e_w.

Model records: data/models.json (srcontrol.pooled_score.select_models, unchanged) for data models,
runs/perturb-c/models/candidates_gate.json (srcontrol.perturb_c_bm_score.candidate_models,
unchanged) for BIOMD0000001047 and 900; the runs/perturb-c/models/ manifest is verified on every
invocation. An equation with no hall-of-fame file in any member counts as not recovered (error
stored), as in pooled_score.

Script provenance: the sha256 of this module, srcontrol/pooled_score.py, srcontrol/
perturb_c_bm_score.py and srcontrol/perturb_d_weak.py are recorded in the output.

This module imports neither pysr nor roadrunner (asserted).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import sympy

import srcontrol.perturb_d_weak as weak
from srcontrol.gap_report import TAU_DETECT, tree_eval
from srcontrol.perturb_c_bm_score import candidate_models
from srcontrol.perturb_c_models_pin import verify as verify_models_manifest
from srcontrol.pool import _resolve_out, load_front, pooled_front
from srcontrol.pooled_score import (PerPairThresholds, _removals_labeled, check_inputs, counts,
                                    load_sample, named, output_step, run_info, score_selected,
                                    select_floor, select_models, verify_manifest)
from srcontrol.recovery import MODELS_PATH, REPO_ROOT, parse, recovered, skeleton, symbol_table
from srcontrol.score import CLASSES, EXACT_FLOOR_REL_MSE, _clean, _rel, target_variance, to_sympy

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

SCRIPT_CHECKED = ["srcontrol/perturb_d_weak_score.py", "srcontrol/pooled_score.py",
              "srcontrol/perturb_c_bm_score.py", "srcontrol/perturb_d_weak.py"]
PILOT_R1 = weak.WEAK_ROOT / "pilot-r1.json"
NORM = weak.NORM_REVISED
MODES = ("pointwise", "weak")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------
# Weak target-error files
# ---------------------------------------------------------------------------------------------


def write_target_error(m: int, n: int, h: int) -> list[Path]:
    pilot_bytes = PILOT_R1.read_bytes()
    pilot = json.loads(pilot_bytes)
    vm = verify_manifest()
    mh = verify_models_manifest()
    if mh["exit_code"] != 0:
        raise SystemExit(f"runs/perturb-c/models/ manifest check failed: {mh['problems']}")
    if pilot["manifest_hash"] != vm["manifest_hash"]:
        raise SystemExit("pilot-r1.json manifest_hash differs from data/")
    cfg = weak.config_name(m, n, h)
    sel = pilot["selection"][f"m{m}"]
    if sel["chosen_H"] != h or not sel["carried"]:
        raise SystemExit(f"pilot-r1.json: M = {m} chosen H {sel['chosen_H']}, carried "
                         f"{sel['carried']}; requested H = {h}")
    rows = [p for p in pilot["pairs"] if p["M"] == m and p["N"] == n and p["H"] == h
            and p["norm"] == NORM]
    if len(rows) != 111:
        raise SystemExit(f"pilot-r1.json: {len(rows)} rows at M {m} H {h}, expected 111 (37 equations x 3 samples)")
    written = []
    for group, sub in (("data", ""), ("data-bm", "data-bm")):
        samples = {}
        for seed in weak.SEEDS:
            sdir = weak.screen_dir(m) / group / f"s{seed}"
            eqs = []
            for p in rows:
                if p["group"] != group or p["seed"] != seed:
                    continue
                e, l_dep = float(p["e_w"]), float(p["L_dep"])
                floor_l = max(EXACT_FLOOR_REL_MSE, 4.0 * l_dep)
                tau_l = max(TAU_DETECT, e)
                eqs.append({"model_id": p["model_id"], "variable": p["variable"],
                            "kinetic_class": p["kinetic_class"], "rows": p["rows"],
                            "e": e, "FLOOR_L": floor_l, "TAU_L": tau_l,
                            "floor_raised": floor_l > EXACT_FLOOR_REL_MSE,
                            "tau_raised": tau_l > TAU_DETECT,
                            "target_variance": p["var_y"], "mean_y2": p["mean_y2"],
                            "L_dep": l_dep, "nonfinite_f_dep_rows": p["nonfinite_f_dep_rows"],
                            "residual_ss_share_t0": p["share_first_center"],
                            "lag1": p["lag1"], "share_first": p["share_first_center"],
                            "share_last": p["share_last_center"]})
            es = [x["e"] for x in eqs]
            samples[_rel(sdir)] = {"seed": seed, "equations": eqs,
                                   "summary": {"n": len(eqs), "e_median": float(np.median(es)),
                                               "e_min": min(es), "e_max": max(es)}}
        all_e = [x["e"] for s in samples.values() for x in s["equations"]]
        all_tau = [x["TAU_L"] for s in samples.values() for x in s["equations"]]
        all_fl = [x["FLOOR_L"] for s in samples.values() for x in s["equations"]]
        model_ids = sorted({x["model_id"] for s in samples.values() for x in s["equations"]})
        doc = {
            "command": f".venv/bin/python -m srcontrol.perturb_d_weak_score target-error --m {m} "
                       f"--n {n} --h {h}",
            "manifest_hash": vm["manifest_hash"], "verify_manifest": vm,
            "models_manifest_hash": mh["manifest_hash"],
            "models_manifest_verify_exit_code": mh["exit_code"],
            "axis": "weak", "level_name": cfg + ("/data-bm" if sub else ""),
            "level_dir": _rel(weak.WEAK_ROOT / cfg / sub) if sub else _rel(weak.WEAK_ROOT / cfg),
            "config_id": cfg, "M": m, "N": n, "H": h, "norm": NORM,
            "estimator": "weak form (revised norm)",
            "models": model_ids,
            "source": {"path": _rel(PILOT_R1), "sha256": hashlib.sha256(pilot_bytes).hexdigest(),
                       "rows_used": "pairs with M, N, H, revised norm and this group"},
            "sample_keys": ("screen source sample directory; the weak-form sample is its first N replicates "
                            "(srcontrol.perturb_d_weak.load_weak)"),
            "rule": {"e": "e_w = ||y - F(f_dep)|| / ||y|| over the N (M - 2H) weak rows",
                     "L_dep": "mean((y - F(f_dep))^2) / var(y), population variance, weak rows",
                     "FLOOR_L": "max(1e-20, 4 L_dep) (field kept for format; relative k = 1 "
                                "uses max(1e-20, L_dep))",
                     "TAU_L": "max(1.49e-8, e_w)",
                     "target_variance": "var(y) over the weak rows (pilot-r1.json var_y)"},
            "FLOOR": EXACT_FLOOR_REL_MSE, "TAU_DETECT": TAU_DETECT,
            "script_sha256": {"srcontrol/perturb_d_weak_score.py": sha256_file(Path(__file__)),
                              "srcontrol/perturb_d_weak.py":
                                  sha256_file(REPO_ROOT / "srcontrol/perturb_d_weak.py")},
            "summary": {"n": len(all_e), "e_min": min(all_e), "e_median": float(np.median(all_e)),
                        "e_max": max(all_e), "TAU_L_min": min(all_tau), "TAU_L_max": max(all_tau),
                        "FLOOR_L_min": min(all_fl), "FLOOR_L_max": max(all_fl)},
            "samples": samples,
        }
        path = weak.WEAK_ROOT / cfg / sub / "target_error.json" if sub else \
            weak.WEAK_ROOT / cfg / "target_error.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_clean(doc), indent=2) + "\n")
        written.append(path)
        print(f"wrote {_rel(path)} ({len(all_e)} pairs)", flush=True)
    return written


# ---------------------------------------------------------------------------------------------
# Prediction space
# ---------------------------------------------------------------------------------------------


class Space:
    """X (rows, S) of the stored states, y (target rows) and F (stored rows -> target rows)."""

    def __init__(self, mode: str, X: np.ndarray, Y: np.ndarray, F: Callable, meta: dict):
        self.mode, self.X, self.Y, self.F, self.meta = mode, X, Y, F, meta


def pointwise_space(sample_dir: Path, model: dict) -> Space:
    X, dXdt = load_sample(sample_dir, model)
    return Space("pointwise", X, dXdt, lambda v: v, {"rows": int(X.shape[0])})


def weak_space(run: dict, model: dict) -> Space:
    w = run["weak"]
    m, n, h = w["M"], w["N"], w["H"]
    s = weak.load_weak(m, n, run["sample_seed"], model["model_id"])
    if s["species"] != list(model["dynamic_species"]):
        raise SystemExit(f"{model['model_id']}: species differ from record")
    Xr, t = s["X"], s["t"]
    R, K, S = Xr.shape
    Yw = weak.weak_target(Xr, t, m, h, NORM)                    # (R, C, S)
    C = Yw.shape[1]

    def F(v: np.ndarray) -> np.ndarray:
        return weak.filtered(np.asarray(v, dtype=float).reshape(R, K), t, m, h).reshape(R * C)

    return Space("weak", Xr.reshape(R * K, S), Yw.reshape(R * C, S), F,
                 {"M": m, "N": n, "H": h, "rows": R * C, "stored_rows": R * K})


# ---------------------------------------------------------------------------------------------
# Output step in the space of F
# ---------------------------------------------------------------------------------------------


def prune_F(equation: str, env: dict, y: np.ndarray, F: Callable, tau: float):
    """srcontrol.gap_report.prune_negligible's greedy loop with ||F(change)|| / ||y||."""
    y_norm = float(np.linalg.norm(y))
    tree = ast.parse(equation, mode="eval").body
    base = tree_eval(equation, env)
    change, removed = 0.0, []
    while True:
        best = None
        for cand, rem in _removals_labeled(tree):
            d = float(np.linalg.norm(F(tree_eval(ast.unparse(cand), env) - base))) / y_norm
            if d < tau and (best is None or d < best[1]):
                best = (cand, d, rem)
        if best is None:
            return ast.unparse(tree), change, removed
        tree, change = best[0], best[1]
        removed.append({"sign": best[2][0], "operand": ast.unparse(best[2][1]),
                        "cumulative_change_rel_rms": change})


def term_contributions_F(form, species, X, y, F: Callable, f_point: np.ndarray) -> list[float]:
    """srcontrol.gap_report._term_contributions with ||F(h)|| and f_point in place of y in the
    denominator-term h (pointwise mode passes f_point = y)."""
    syms = [symbol_table(species)[s] for s in species]
    n_stored = X.shape[0]

    def values(expr):
        g = sympy.lambdify(syms, expr, modules="numpy")
        return np.broadcast_to(np.asarray(g(*X.T), dtype=float), (n_stored,))

    D = sum(float(t.coefficient) * values(t.remainder) for t in form.denominator)
    y_norm = float(np.linalg.norm(y))
    out = []
    with np.errstate(all="ignore"):
        for t in form.numerator:
            h = values(t.remainder) / D
            out.append(abs(float(t.coefficient)) * float(np.linalg.norm(F(h))) / y_norm)
        for t in form.denominator[1:]:
            h = -f_point * values(t.remainder) / D
            out.append(abs(float(t.coefficient)) * float(np.linalg.norm(F(h))) / y_norm)
    return out


def truncate_F(sk, species, X, y, F, f_point, tau):
    form = sk.form
    contrib = term_contributions_F(form, species, X, y, F, f_point)
    n = len(form.numerator)
    keep_num = [t for t, c in zip(form.numerator, contrib[:n]) if not (c < tau)]
    keep_den = [t for t, c in zip(form.denominator[1:], contrib[n:]) if not (c < tau)]
    dropped = ([{"term": sympy.sstr(t.remainder), "part": "numerator", "contribution": c}
                for t, c in zip(form.numerator, contrib[:n]) if c < tau]
               + [{"term": sympy.sstr(t.remainder), "part": "denominator", "contribution": c}
                  for t, c in zip(form.denominator[1:], contrib[n:]) if c < tau])
    num = sympy.Add(*[t.coefficient * t.remainder for t in keep_num])
    den = form.denominator[0].remainder + sympy.Add(*[t.coefficient * t.remainder
                                                      for t in keep_den])
    return num / den, dropped


def output_step_F(equation: str, vn: dict, species: list, sp: Space, y: np.ndarray,
                  y_point: np.ndarray | None, tau: float) -> dict:
    """srcontrol.pooled_score.output_step with the change measured in the space of F."""
    X, F = sp.X, sp.F
    env = {x: X[:, species.index(s)] for x, s in vn.items()}
    res = {"errors": []}
    try:
        pruned, change, removed = prune_F(equation, env, y, F, tau)
    except Exception as exc:
        pruned, change, removed = equation, 0.0, []
        res["errors"].append(f"prune: {exc!r}")
    res.update({"pruned_equation": pruned, "pruned_named": named(pruned, vn),
                "prune_change_rel_rms": change,
                "pruned_operands": [dict(r, operand=named(r["operand"], vn)) for r in removed]})
    try:
        base_expr = to_sympy(pruned, vn)
    except Exception as exc:
        res["errors"].append(f"conversion of pruned expression: {exc!r}")
        try:
            base_expr = to_sympy(equation, vn)
        except Exception as exc2:
            res["errors"].append(f"conversion of selected expression: {exc2!r}")
            base_expr = None
    out_expr, dropped = base_expr, []
    if base_expr is not None:
        try:
            sk = skeleton(base_expr, species)
            if y_point is not None:
                f_point = y_point
                res["denominator_term_f"] = "stored pointwise target y"
            else:
                syms = [symbol_table(species)[s] for s in species]
                g = sympy.lambdify(syms, base_expr, modules="numpy")
                with np.errstate(all="ignore"):
                    f_point = np.broadcast_to(np.asarray(g(*X.T), dtype=float), (X.shape[0],))
                res["denominator_term_f"] = "candidate (pruned expression) on the stored states"
            out_expr, dropped = truncate_F(sk, species, X, y, F, f_point, tau)
        except Exception as exc:
            res["errors"].append(f"truncation: {exc!r}")
            out_expr, dropped = base_expr, []
    res["truncated_terms"] = dropped
    res["modified"] = bool(removed) or bool(dropped)
    res["output_expr_obj"] = out_expr
    res["output_expression"] = None if out_expr is None else sympy.sstr(out_expr)
    return res


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------


def score_equation(runs: list[dict], model: dict, eq: dict, sp: Space, sample_dir: Path,
                   per_pair: PerPairThresholds) -> dict:
    species = list(model["dynamic_species"])
    var = eq["variable"]
    applied = per_pair.for_pair(sample_dir, model["model_id"], var)
    floor, tau = applied["selection_floor_rel_mse"], applied["tau"]
    j = species.index(var)
    y = sp.Y[:, j]
    var_y = float(np.var(y))
    if sp.mode == "pointwise":
        var_ref, n_rows = target_variance(sample_dir, model, var)
        if var_ref != var_y:
            raise SystemExit(f"{model['model_id']}:{var}: var(y) differs from target_variance")
        n_hof_rows = n_rows
    else:
        n_hof_rows = sp.meta["stored_rows"]
    restart_of = {r["run"]: i for i, r in enumerate(runs)}
    fronts, vns, missing = [], [], []
    for r in runs:
        hof = load_front(r, model, var, n_hof_rows)
        if hof is None:
            missing.append(r["run"])
            continue
        fronts.append((r["run"], hof["front"]))
        vns.append(hof["variable_names"])
    if any(v != vns[0] for v in vns):
        raise SystemExit(f"{model['model_id']}:{var}: member variable-name mappings differ")
    pooled = pooled_front(fronts)
    entry = {"model_id": model["model_id"], "variable": var, "kinetic_class": eq["kinetic_class"],
             "thresholds_applied": applied, "target_variance": var_y,
             "target_variance_thresholds_file": applied["target_variance_thresholds_file"],
             "target_rows": int(y.size), "member_front_sizes": {r: len(f) for r, f in fronts},
             "members_without_hof": missing, "pooled_front_size": len(pooled)}
    if not pooled:
        err = "no hall of fame file in any member" if not fronts else "empty pooled front"
        entry.update({"selected": None,
                      "without": {"verdict": False, "error": err}, "output_step": None,
                      "with": {"verdict": False, "error": err}, "false_positive_check": None})
        return entry
    vn = vns[0]
    i, branch = select_floor(pooled, var_y, floor)
    row = pooled[i]
    step = output_step_F(row["equation"], vn, species, sp, y,
                         y if sp.mode == "pointwise" else None, tau)
    if sp.mode == "pointwise":
        ref = output_step(row["equation"], vn, species, sp.X, y, tau)
        step["check_equals_pooled_score_output_step"] = (
            ref["output_expression"] == step["output_expression"]
            and ref["pruned_equation"] == step["pruned_equation"]
            and ref["prune_change_rel_rms"] == step["prune_change_rel_rms"])

    dep = eq["deposited_rhs"]
    before = score_selected(pooled, i, branch, vn, species, dep, var_y, floor)
    if step["output_expr_obj"] is None:
        after = {"verdict": False, "output_skeleton": None, "deposited_skeleton": None,
                 "error": "no output expression (see output_step errors)"}
    else:
        try:
            rec = recovered(step["output_expr_obj"], dep, species)
            after = {"verdict": bool(rec.recovered), "output_skeleton": rec.candidate.text,
                     "deposited_skeleton": rec.deposited.text, "error": None}
        except Exception as exc:
            after = {"verdict": False, "output_skeleton": None, "deposited_skeleton": None,
                     "error": f"scoring: {exc!r}"}
    fp = None
    if after["verdict"]:
        X = sp.X
        try:
            syms = [symbol_table(species)[s] for s in species]
            f_dep = sympy.lambdify(syms, parse(dep, species), modules="numpy")
            f_out = sympy.lambdify(syms, step["output_expr_obj"], modules="numpy")
            with np.errstate(all="ignore"):
                y_dep = np.broadcast_to(np.asarray(f_dep(*X.T), dtype=float), (X.shape[0],))
                y_out = np.broadcast_to(np.asarray(f_out(*X.T), dtype=float), (X.shape[0],))
            rr = float(np.linalg.norm(y_out - y_dep) / np.linalg.norm(y_dep))
            fp = {"rel_rms_output_vs_deposited": rr, "above_tau": not (rr <= tau), "error": None}
        except Exception as exc:
            fp = {"rel_rms_output_vs_deposited": None, "above_tau": None, "error": repr(exc)}
    entry.update({
        "selected": {"pooled_index": i, "source_run": row["source_run"],
                     "source_restart": restart_of[row["source_run"]],
                     "source_index": row["source_index"], "complexity": row["complexity"],
                     "loss": row["loss"], "L": row["loss"] / var_y if var_y > 0 else None,
                     "branch": branch, "equation": row["equation"],
                     "equation_named": named(row["equation"], vn)},
        "without": {"verdict": bool(before["verdict"]),
                    "candidate_skeleton": before.get("candidate_skeleton"),
                    "deposited_skeleton": before.get("deposited_skeleton"),
                    "error": before.get("error")},
        "output_step": {k: v for k, v in step.items() if k != "output_expr_obj"},
        "with": after,
        "false_positive_check": fp,
    })
    return entry


def resolve_models(ids: list[str]) -> list[dict]:
    data_ids = {m["model_id"] for m in json.loads(MODELS_PATH.read_text())["models"]}
    d = [i for i in ids if i in data_ids]
    b = [i for i in ids if i not in data_ids]
    return (select_models(d) if d else []) + (candidate_models(b) if b else [])


def run_score(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.perturb_d_weak_score score")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--pool", dest="pools", action="append", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--selection-rule", choices=("relative",), default="relative")
    parser.add_argument("--k", type=float, default=1.0)
    parser.add_argument("--thresholds-key-by-seed", action="store_true", default=False)
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args(argv)
    script_rec = {p: sha256_file(REPO_ROOT / p) for p in SCRIPT_CHECKED}
    t0 = time.time()
    out = _resolve_out(args.out)
    vm = verify_manifest()
    mcheck = verify_models_manifest()
    if mcheck["exit_code"] != 0:
        raise SystemExit(f"runs/perturb-c/models/ manifest check failed: {mcheck['problems']}")
    mh = vm["manifest_hash"]
    tpath = Path(args.thresholds).resolve()
    per_pair = PerPairThresholds(tpath, args.selection_rule, args.k, args.thresholds_key_by_seed)
    if per_pair.manifest_hash not in (None, mh):
        raise SystemExit(f"{args.thresholds}: manifest_hash differs from data/")
    pools = [[run_info(r, mh) for r in pool] for pool in args.pools]
    problems = check_inputs(pools)
    if args.mode == "weak":
        for pool in pools:
            for r in pool:
                meta = json.loads((Path(r["path"]) / "run_meta.json").read_text())
                if "weak" not in meta:
                    problems.append(f"{r['run']}: no weak block in run_meta.json")
                    continue
                r["weak"] = meta["weak"]
                r["objective_sha256"] = meta["objective"]["sha256"]
                if meta["weak"]["norm"] != NORM:
                    problems.append(f"{r['run']}: norm {meta['weak']['norm']}")
        ws = {json.dumps({k: r["weak"][k] for k in ("M", "N", "H")}) for p in pools for r in p
              if "weak" in r}
        if len(ws) != 1:
            problems.append(f"weak (M, N, H) differ across runs: {sorted(ws)}")
    if problems:
        raise SystemExit("input check failed:\n  " + "\n  ".join(problems))
    models = resolve_models(args.models)

    results = []
    for runs in pools:
        sample_dir = runs[0]["sample_dir"]
        eqs = []
        for model in models:
            sp = (pointwise_space(sample_dir, model) if args.mode == "pointwise"
                  else weak_space(runs[0], model))
            for eq in model["equations"]:
                eqs.append(score_equation(runs, model, eq, sp, sample_dir, per_pair))
        tag = lambda e: f"{e['model_id']}:{e['variable']}"  # noqa: E731
        sat = [e for e in eqs if e["kinetic_class"] == "saturating"]
        res = {
            "pool": f"s{runs[0]['sample_seed']}", "sample_seed": runs[0]["sample_seed"],
            "sample_path": runs[0]["sample_path"],
            "members": [{"run": r["run"], "restart": i, "random_state": r["random_state"],
                         "fit_status": r["fit_status"], "fit_errors": r["fit_errors"],
                         "config_sha256_file": r["config_sha256_file"],
                         **({"weak": r["weak"], "objective_sha256": r["objective_sha256"]}
                            if "weak" in r else {})} for i, r in enumerate(runs)],
            "totals": {"overall": len(eqs), **{c: sum(e["kinetic_class"] == c for e in eqs)
                                               for c in CLASSES}},
            "counts_without": counts(eqs, lambda e: e["without"]["verdict"]),
            "counts_with": counts(eqs, lambda e: e["with"]["verdict"]),
            "saturating_recovered_with": [tag(e) for e in sat if e["with"]["verdict"]],
            "saturating_recovered_without": [tag(e) for e in sat if e["without"]["verdict"]],
            "saturating_without_hof": [tag(e) for e in sat if not e["member_front_sizes"]],
            "false_positive_flagged": [tag(e) for e in eqs if e["false_positive_check"]
                                       and e["false_positive_check"]["above_tau"] is not False],
            "check_output_step_differs_from_pooled_score": [
                tag(e) for e in eqs if e["output_step"]
                and e["output_step"].get("check_equals_pooled_score_output_step") is False],
            "equations": eqs,
        }
        results.append(res)
        print(f"pool {res['pool']}: without {res['counts_without']} with {res['counts_with']} "
              f"({time.time() - t0:.0f} s)", flush=True)

    summary = {
        "command": " ".join([".venv/bin/python -m srcontrol.perturb_d_weak_score score"]
                            + list(argv)),
        "mode": args.mode,
        "F": ("identity (pointwise target)" if args.mode == "pointwise" else
              "F(v)_c = sum_l a_l v(t_{c+l}) per replicate, revised weak target y"),
        "manifest_hash": mh, "verify_manifest": vm,
        "models_manifest_hash": mcheck["manifest_hash"],
        "script_sha256": script_rec,
        "selection_rule": args.selection_rule, "k": args.k,
        "thresholds_json": _rel(tpath), "thresholds_key_by_seed": args.thresholds_key_by_seed,
        "models": [m["model_id"] for m in models],
        "counts_per_pool": {p["pool"]: {"without": p["counts_without"], "with": p["counts_with"]}
                            for p in results},
        "pools": results,
    }
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    out.mkdir(parents=True, exist_ok=True)
    (out / "score.json").write_text(json.dumps(_clean(summary), indent=2) + "\n")
    print(f"wrote {_rel(out / 'score.json')}; {time.time() - t0:.0f} s", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "target-error":
        p = argparse.ArgumentParser(prog="python -m srcontrol.perturb_d_weak_score target-error")
        p.add_argument("--m", type=int, required=True)
        p.add_argument("--n", type=int, required=True)
        p.add_argument("--h", type=int, required=True)
        a = p.parse_args(argv[1:])
        write_target_error(a.m, a.n, a.h)
        return 0
    if argv and argv[0] == "score":
        return run_score(argv[1:])
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
