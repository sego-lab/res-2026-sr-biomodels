"""What-if: skeleton refit of every stored candidate, selection with a floor tied to L_star.

    .venv/bin/python runs/perturb-d/v5lex-prototype/refit_whatif.py      (after search_vs_data.py; repo root)

Read only: the 42 configurations' own-threshold pooled_score.json files (pools, members, per-pair
thresholds), every member run's stored hall of fame, each pool's sample, the deposited right-hand
sides, and runs/perturb-d/v5lex-prototype/pairs.jsonl (L_star per pair). No fit. Writes runs/perturb-d/v5lex-prototype/
whatif_pairs.jsonl and whatif_summary.json.

Per (configuration, sample, equation):
  rows       every hall-of-fame row of the 4 member runs (not only the pooled front).
  refit      each row -> sympy (srcontrol.score.to_sympy) -> skeleton (srcontrol.recovery.skeleton);
             per distinct skeleton, its coefficients are refitted by Levenberg-Marquardt
             (scipy least_squares, method lm, xtol = ftol = gtol = 1e-15, max_nfev 2000,
             x_scale jac: the settings of srcontrol.gap_report.deposited_losses) on all sample
             rows, starting from the coefficients of the member row with that skeleton and the
             lowest stored loss; L_refit = min(L at start, L at end), relative (/ var(y)). The
             start never uses the deposited coefficients. The skeleton's complexity is the lowest
             free-coefficient complexity among the rows that have it: the row's PySR complexity
             plus 2 for each skeleton parameter beyond the row's numeric constants (a row such as
             y0 - y carries the skeleton p1*y + p2*y0 only with both coefficients fixed at +-1; the
             free-coefficient tree needs a constant and a multiplication per coefficient). V3raw
             uses the row's PySR complexity unchanged.
  front      stored: srcontrol.pool.pooled_front of the member fronts (the current pipeline).
             refit: per complexity the skeleton with the lowest L_refit, then non-dominated.
  selection  srcontrol.pooled_score.select_floor (lowest complexity with L <= floor, else the
             pysr_best row) with
               V1  stored front, floor L_dep (the current rule; checks this script's selection)
               V2  refit front,  floor L_dep (effect of the refit alone)
               V3  refit front,  floor L_star * (1 + tol), tol in TOLS
               V4  stored front, floor L_star * (1 + 0.01) (the floor without the refit)
               V3raw refit front with uncorrected complexity, floor L_star * (1 + 0.001)
               V5  refit front, complexity = number of free coefficients of the skeleton
                   (len(skeleton.parameters)), floor L_star * (1 + tol); equal counts: lower loss
               V5lex  as V5 at tol 1e-3, equal counts ordered by the row's node count, then loss
               V5dep  as V5 with the floor L_dep
  WHATIF_TAG (environment, default "whatif") names the output files <tag>_pairs.jsonl,
  <tag>_summary.json and <tag>_refits.jsonl.gz (every refitted skeleton of every pair).
  output     canonical-form truncation at the pair's TAU_L (srcontrol.pooled_score.truncate_expr)
             of the selected expression, then the README scorer (srcontrol.recovery.recovered).
             The tree-pruning half of the c13 output step is not applied (a refitted skeleton has
             no PySR tree); V1 against the stored verdicts measures what that omission changes.
Criteria (control criteria, own thresholds): mass_action >= 52 of 69 and saturating >= 32 of 42.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))
os.chdir(REPO)

from search_vs_data import MODEL_SET, configurations, load_xy, model_eq, model_records  # noqa: E402

OUT = Path(__file__).parent
TOLS = [1e-6, 1e-3, 1e-2, 1e-1]
VARIANTS = ["V1", "V2"] + [f"V3_tol{t:g}" for t in TOLS] + ["V4_tol0.01", "V3raw_tol0.001"] \
    + [f"V5_tol{t:g}" for t in TOLS] + ["V5lex_tol0.001", "V5dep"]
TAG = os.environ.get("WHATIF_TAG", "whatif")

_lamb_cache: dict = {}


def compiled(sk, species):
    import sympy
    from srcontrol.recovery import symbol_table
    key = (tuple(species), sk.text)
    if key not in _lamb_cache:
        syms = [symbol_table(species)[s] for s in species]
        params = list(sk.parameters)
        f = sympy.lambdify(syms + params, sk.expr, modules="numpy")
        j = sympy.lambdify(syms + params, [sympy.diff(sk.expr, p) for p in params], modules="numpy")
        if len(_lamb_cache) > 20000:
            _lamb_cache.clear()
        _lamb_cache[key] = (f, j, len(params))
    return _lamb_cache[key]


def refit(sk, species, X, y, var_y):
    from scipy.optimize import least_squares
    f, j, n = compiled(sk, species)
    cols = X.T
    p0 = np.array([float(c) for c in sk.coefficients], dtype=float)

    def resid(p):
        with np.errstate(all="ignore"):
            return np.broadcast_to(np.asarray(f(*cols, *p), dtype=float), y.shape) - y

    def jac(p):
        with np.errstate(all="ignore"):
            return np.column_stack([np.broadcast_to(np.asarray(c, dtype=float), y.shape)
                                    for c in j(*cols, *p)])

    r0 = resid(p0)
    l0 = float(np.mean(r0 ** 2)) / var_y if np.all(np.isfinite(r0)) else math.inf
    if n == 0 or not math.isfinite(l0):
        return l0, l0, p0, "no-parameters" if n == 0 else "non-finite start"
    try:
        sol = least_squares(resid, p0, jac=jac, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15,
                            max_nfev=2000, x_scale="jac")
        l1 = float(np.mean(sol.fun ** 2)) / var_y if np.all(np.isfinite(sol.fun)) else math.inf
    except Exception as exc:
        return l0, l0, p0, f"lm error {exc!r}"[:120]
    if l1 < l0:
        return l0, l1, sol.x, f"status {sol.status}"
    return l0, l0, p0, f"status {sol.status} (start kept)"


def n_constants(equation: str) -> int:
    import ast
    return sum(isinstance(n, ast.Constant) and isinstance(n.value, (int, float))
               for n in ast.walk(ast.parse(equation, mode="eval")))


def evaluate(expr, dep, species, X, y, tau):
    from srcontrol.pooled_score import truncate_expr
    from srcontrol.recovery import recovered, skeleton
    out = {"without": False, "with": False, "error": None}
    try:
        out["without"] = bool(recovered(expr, dep, species).recovered)
        sk = skeleton(expr, species)
        out["skeleton"] = sk.text
        trunc, dropped = truncate_expr(sk, species, X, y, tau)
        out["with"] = bool(recovered(trunc, dep, species).recovered)
        out["n_truncated"] = len(dropped)
    except Exception as exc:
        out["error"] = repr(exc)[:200]
    return out


def unit(task: dict) -> list[dict]:
    import sympy
    from srcontrol.pool import pooled_front
    from srcontrol.pooled_score import select_floor
    from srcontrol.recovery import skeleton
    from srcontrol.score import to_sympy
    recs = model_records()
    results = []
    for e in task["equations"]:
        mid, var = e["model_id"], e["variable"]
        if mid not in MODEL_SET:
            continue
        t0 = time.time()
        model = recs[mid]
        dep = model_eq(model, var)
        ta = e["thresholds_applied"]
        var_y = float(e["target_variance"])
        floor_dep, tau = float(ta["selection_floor_rel_mse"]), float(ta["tau"])
        L_star = task["L_star"][f"{mid}:{var}"]
        species, X, y = load_xy(task["sample_path"], model, var)
        member_rows, vn = [], None
        for run in task["members"]:
            p = REPO / run / "hof" / f"{mid}__{var}.json"
            if not p.exists():
                continue
            h = json.loads(p.read_text())
            vn = h["variable_names"]
            member_rows.append((run, h["hall_of_fame"]))
        rec = {"config_id": task["config_id"], "pool": task["pool"], "model_id": mid,
               "variable": var, "kinetic_class": e["kinetic_class"], "L_star": L_star,
               "floor_dep": floor_dep, "tau": tau, "stored_with": bool(e["with"]["verdict"]),
               "stored_without": bool(e["without"]["verdict"])}
        if not member_rows:
            rec["error"] = "no hall of fame"
            results.append(rec)
            continue
        # stored pooled front (relative losses), as the pipeline sees it
        stored = [dict(r, loss=float(r["loss"]) / var_y) for r in pooled_front(member_rows)]
        # skeletons of every member row
        by_sk: dict[str, dict] = {}
        n_rows = n_conv_err = 0
        start_diff = []
        for run, rows in member_rows:
            for r in rows:
                n_rows += 1
                try:
                    expr = to_sympy(r["equation"], vn)
                    sk = skeleton(expr, species)
                except Exception:
                    n_conv_err += 1
                    continue
                L_row = float(r["loss"]) / var_y
                c = int(r["complexity"])
                # free-coefficient complexity: each skeleton parameter the tree does not carry as
                # a constant costs 2 nodes (a constant and a multiplication)
                c_free = c + 2 * max(0, len(sk.parameters) - n_constants(r["equation"]))
                b = by_sk.get(sk.text)
                if b is None:
                    by_sk[sk.text] = {"sk": sk, "c": c, "c_free": c_free, "L_row": L_row}
                else:
                    b["c"] = min(b["c"], c)
                    b["c_free"] = min(b["c_free"], c_free)
                    if L_row < b["L_row"]:
                        b["sk"], b["L_row"] = sk, L_row
        dep_text = skeleton(dep, species).text
        refit_rows = []
        for text, b in by_sk.items():
            l0, l1, p, status = refit(b["sk"], species, X, y, var_y)
            if math.isfinite(l0) and b["L_row"] > 0:
                start_diff.append(abs(l0 - b["L_row"]) / b["L_row"])
            expr_fit = b["sk"].expr.subs(dict(zip(b["sk"].parameters,
                                                  [sympy.Float(v, 17) for v in p])))
            n_par = len(b["sk"].parameters)
            refit_rows.append({"complexity": b["c_free"], "complexity_raw": b["c"],
                               "n_params": n_par, "lex": n_par * 1000 + b["c"], "loss": l1,
                               "skeleton": text, "expr": expr_fit, "status": status,
                               "coefficients": [float(v) for v in p],
                               "is_deposited_skeleton": text == dep_text})

        def front_by(key):
            best: dict[int, dict] = {}
            for r in refit_rows:
                if not math.isfinite(r["loss"]):
                    continue
                c = r[key]
                if c not in best or r["loss"] < best[c]["loss"]:
                    best[c] = r
            out, last = [], math.inf
            for c in sorted(best):
                if best[c]["loss"] < last:
                    out.append(dict(best[c], complexity=c))
                    last = best[c]["loss"]
            return out

        refit_front = front_by("complexity")
        refit_front_raw = front_by("complexity_raw")
        refit_front_par = front_by("n_params")
        refit_front_lex = front_by("lex")
        rec["refits"] = [{k: r[k] for k in ("skeleton", "n_params", "complexity_raw", "complexity",
                                             "loss", "coefficients", "status",
                                             "is_deposited_skeleton")} for r in refit_rows]
        rec["deposited_n_params"] = len(skeleton(dep, species).parameters)
        truth = [r for r in refit_rows if r["is_deposited_skeleton"]]
        rec.update({
            "n_member_rows": n_rows, "n_skeletons": len(by_sk), "conversion_errors": n_conv_err,
            "start_vs_stored_rel_diff_max": max(start_diff, default=None),
            "truth_present": bool(truth),
            "truth_refit_L_over_L_star": (min(r["loss"] for r in truth) / L_star) if truth else None,
            "truth_complexity": min(r["complexity"] for r in truth) if truth else None,
            "truth_complexity_raw": min(r["complexity_raw"] for r in truth) if truth else None,
        })
        plans = {"V1": (stored, floor_dep), "V2": (refit_front, floor_dep),
                 "V4_tol0.01": (stored, L_star * 1.01),
                 "V3raw_tol0.001": (refit_front_raw, L_star * 1.001)}
        for t in TOLS:
            plans[f"V3_tol{t:g}"] = (refit_front, L_star * (1 + t))
            plans[f"V5_tol{t:g}"] = (refit_front_par, L_star * (1 + t))
        plans["V5lex_tol0.001"] = (refit_front_lex, L_star * 1.001)
        plans["V5dep"] = (refit_front_par, floor_dep)
        cache: dict = {}
        for v, (front, floor) in plans.items():
            if not front:
                rec[v] = {"error": "empty front"}
                continue
            i, branch = select_floor(front, 1.0, floor)
            row = front[i]
            key = (id(front), i)
            if key not in cache:
                expr = row["expr"] if "expr" in row else to_sympy(row["equation"], vn)
                cache[key] = evaluate(expr, dep, species, X, y, tau)
            rec[v] = {"complexity": int(row["complexity"]), "L": float(row["loss"]),
                      "branch": branch, **cache[key]}
            if "skeleton" in row:
                rec[v]["skeleton"] = row["skeleton"]
        rec["wall_s"] = time.time() - t0
        results.append(rec)
    return results


def main() -> int:
    t0 = time.time()
    L_star = {}
    for line in open(OUT / "pairs.jsonl"):
        r = json.loads(line)
        L_star[(r["config_id"], r["pool"], f"{r['model_id']}:{r['variable']}")] = r["L_star"]
    tasks = []
    for cfg in configurations():
        for f in cfg["files"]:
            doc = json.loads((REPO / f).read_text())
            for pool in doc["pools"]:
                tasks.append({"config_id": cfg["config_id"], "pool": pool["pool"],
                              "sample_path": pool["sample_path"],
                              "members": [m["run"] for m in pool["members"]],
                              "equations": pool["equations"],
                              "L_star": {k[2]: v for k, v in L_star.items()
                                         if k[0] == cfg["config_id"] and k[1] == pool["pool"]}})
    print(f"{len(tasks)} units", flush=True)
    import gzip
    out_path = OUT / f"{TAG}_pairs.jsonl"
    n = 0
    with Pool(10) as p, open(out_path, "w") as fh, \
            gzip.open(OUT / f"{TAG}_refits.jsonl.gz", "wt") as fz:
        for res in p.imap_unordered(unit, tasks, chunksize=1):
            for r in res:
                refits = r.pop("refits", None)
                fz.write(json.dumps({"key": [r["config_id"], r["pool"], r["model_id"],
                                             r["variable"]], "L_star": r["L_star"],
                                     "floor_dep": r["floor_dep"], "refits": refits}) + "\n")
                fh.write(json.dumps(r, default=str) + "\n")
            n += 1
            if n % 25 == 0:
                print(f"{n}/{len(tasks)} units ({time.time() - t0:.0f} s)", flush=True)
    rows = [json.loads(line) for line in open(out_path)]
    summary = {}
    for cfg in configurations():
        cr = [r for r in rows if r["config_id"] == cfg["config_id"]]
        s = {"pairs": len(cr)}
        for v in ["stored"] + VARIANTS:
            ma = sum((r["stored_with"] if v == "stored" else r.get(v, {}).get("with", False))
                     for r in cr if r["kinetic_class"] == "mass_action")
            sa = sum((r["stored_with"] if v == "stored" else r.get(v, {}).get("with", False))
                     for r in cr if r["kinetic_class"] == "saturating")
            s[v] = {"mass_action": ma, "saturating": sa, "satisfies": ma >= 52 and sa >= 32}
        summary[cfg["config_id"]] = s
    checks = {
        "pairs": len(rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "eval_errors": {v: sum(1 for r in rows if (r.get(v) or {}).get("error")) for v in VARIANTS},
        "V1_vs_stored_with_disagree": sum(1 for r in rows if r.get("V1") and
                                          r["V1"].get("with") != r["stored_with"]),
        "conversion_errors": sum(r.get("conversion_errors", 0) for r in rows),
        "start_vs_stored_rel_diff_max": max((r["start_vs_stored_rel_diff_max"] for r in rows
                                             if r.get("start_vs_stored_rel_diff_max") is not None),
                                            default=None),
    }
    (OUT / f"{TAG}_summary.json").write_text(json.dumps(
        {"definitions": __doc__, "checks": checks, "configurations": summary,
         "wall_s": time.time() - t0}, indent=1) + "\n")
    print(json.dumps(checks, indent=1), flush=True)
    print(f"done ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
