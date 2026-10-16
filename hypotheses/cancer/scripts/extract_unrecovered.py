"""Re-derive the returned models of the perturb-d control's unrecovered (sample, equation) pairs.

    .venv/bin/python hypotheses/cancer/scripts/extract_unrecovered.py

Reads runs/perturb-d/v5lex/pairs.jsonl (config m101-n40, verdict false) and, for each pair,
repeats the V5lex candidate refit, selection and output step of srcontrol/perturb_d_v5lex.py
(score_pair) with the module's own functions, keeping what pairs.jsonl does not store: the
refitted coefficients of the selected skeleton, the returned (truncated) expression, the per-term
contributions, the D witness expression, and the deposited skeleton refitted on the same rows
(L_star). It checks that the selected skeleton, its loss and the class equal pairs.jsonl.
Imports neither pysr nor roadrunner. Writes hypotheses/cancer/data/unrecovered.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import sympy

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from srcontrol import perturb_d_v5lex as V  # noqa: E402
from srcontrol.gap_report import _term_contributions, deposited_losses  # noqa: E402
from srcontrol.pooled_score import select_floor, truncate_expr  # noqa: E402
from srcontrol.recovery import skeleton  # noqa: E402
from srcontrol.score import to_sympy  # noqa: E402

CONFIG = "m101-n40"
OUT = ROOT / "hypotheses" / "cancer" / "data" / "unrecovered.json"


def fmt(expr) -> str:
    return sympy.sstr(sympy.N(expr, 6))


def terms(sk, species, X, y):
    form = sk.form
    contrib = _term_contributions(form, species, X, y)
    n = len(form.numerator)
    out = [{"part": "numerator", "monomial": sympy.sstr(t.remainder),
            "coefficient": float(t.coefficient), "contribution": c}
           for t, c in zip(form.numerator, contrib[:n])]
    out += [{"part": "denominator", "monomial": sympy.sstr(t.remainder),
             "coefficient": float(t.coefficient), "contribution": c}
            for t, c in zip(form.denominator[1:], contrib[n:])]
    out.insert(n, {"part": "denominator_lead", "monomial": sympy.sstr(form.denominator[0].remainder),
                   "coefficient": float(form.denominator[0].coefficient), "contribution": None})
    return out


def run_pair(rec: dict, task: dict, e: dict) -> dict:
    mid, var = rec["model_id"], rec["variable"]
    model = V.model_records()[mid]
    dep = V.deposited(model, var)
    var_y = float(e["target_variance"])
    tau = float(e["thresholds_applied"]["tau"])
    species, X, y = V.load_xy(task["sample_path"], model, var)
    dl = deposited_losses(dep, species, X, y, var_y)
    L_star = dl["L_star"]
    dep_sk = skeleton(dep, species)

    # deposited skeleton refitted on the pair's rows (same refit as V.refit, start = deposited)
    _, L_dep_refit, p_dep, _ = V.refit(dep_sk, species, X, y, var_y)
    dep_fit = dep_sk.expr.subs(dict(zip(dep_sk.parameters, [sympy.Float(v, 17) for v in p_dep])))

    by_sk: dict[str, dict] = {}
    for run in task["members"]:
        p = ROOT / run / "hof" / f"{mid}__{var}.json"
        if not p.exists():
            continue
        h = json.loads(p.read_text())
        vn = h["variable_names"]
        for r in h["hall_of_fame"]:
            try:
                sk = skeleton(to_sympy(r["equation"], vn), species)
            except Exception:
                continue
            L_row, c = float(r["loss"]) / var_y, int(r["complexity"])
            b = by_sk.get(sk.text)
            if b is None:
                by_sk[sk.text] = {"sk": sk, "c": c, "L_row": L_row, "equation": r["equation"],
                                  "vn": vn, "run": run}
            else:
                b["c"] = min(b["c"], c)
                if L_row < b["L_row"]:
                    b.update(sk=sk, L_row=L_row, equation=r["equation"], vn=vn, run=run)
    refit_rows = []
    for text, b in by_sk.items():
        _, l1, p, status = V.refit(b["sk"], species, X, y, var_y)
        n_par = len(b["sk"].parameters)
        expr = b["sk"].expr.subs(dict(zip(b["sk"].parameters, [sympy.Float(v, 17) for v in p])))
        refit_rows.append({"skeleton": text, "n_params": n_par, "node_count": b["c"],
                           "lex": n_par * V.LEX + b["c"], "loss": l1, "status": status,
                           "is_deposited_skeleton": text == dep_sk.text, "expr": expr,
                           "pysr_equation": b["equation"], "pysr_run": b["run"]})
    front = V.lex_front(refit_rows)
    i, branch = select_floor(front, 1.0, (1 + V.TAU) * L_star)
    row = front[i]
    sel_sk = skeleton(row["expr"], species)
    trunc, dropped = truncate_expr(sel_sk, species, X, y, tau)
    ev = V.evaluate(row["expr"], dep, species, X, y, tau)
    cl, wit = V.outcome_class(bool(ev["with"]), bool(ev["without"]), refit_rows,
                              len(dep_sk.parameters), L_star)
    wit_row = None
    if wit:
        wit_row = next(r for r in refit_rows if r["skeleton"] == wit["skeleton"])

    check = {"selected_skeleton": row["skeleton"] == rec["selected_skeleton"],
             "L_rel_diff": abs(row["loss"] - rec["L"]) / rec["L"],
             "class": cl == rec["class"], "verdict": bool(ev["with"]) == rec["verdict"]}
    return {
        "pool": rec["pool"], "source": rec["source"], "sample_path": task["sample_path"],
        "model_id": mid, "model_name": model.get("name"), "variable": var,
        "species": species, "kinetic_class": rec["kinetic_class"], "class": cl,
        "n_rows": int(y.size), "target_variance": var_y, "tau_L": tau,
        "deposited_rhs": dep, "deposited_skeleton": dep_sk.text, "k_star": len(dep_sk.parameters),
        "L_dep": dl["L_dep"], "L_star": L_star,
        "deposited_refit": fmt(dep_fit), "deposited_refit_L": L_dep_refit,
        "deposited_terms": terms(skeleton(dep, species), species, X, y),
        "deposited_refit_terms": terms(skeleton(dep_fit, species), species, X, y),
        "truth_in_candidates": any(r["is_deposited_skeleton"] for r in refit_rows),
        "n_candidate_skeletons": len(refit_rows),
        "selected": {"skeleton": row["skeleton"], "n_params": row["n_params"],
                     "node_count": row["node_count"], "L": row["loss"],
                     "L_over_L_star": row["loss"] / L_star, "branch": branch,
                     "expr": fmt(row["expr"]), "pysr_equation": row["pysr_equation"],
                     "pysr_run": row["pysr_run"], "terms": terms(sel_sk, species, X, y)},
        "returned": {"expr": fmt(trunc), "skeleton": ev["output_skeleton"],
                     "dropped_terms": dropped},
        "d_witness": None if wit_row is None else {
            "skeleton": wit_row["skeleton"], "n_params": wit_row["n_params"],
            "node_count": wit_row["node_count"], "L": wit_row["loss"],
            "L_over_L_star": wit_row["loss"] / L_star, "expr": fmt(wit_row["expr"]),
            "terms": terms(skeleton(wit_row["expr"], species), species, X, y)},
        "front": [{"skeleton": r["skeleton"], "n_params": r["n_params"],
                   "node_count": r["node_count"], "L_over_L_star": r["loss"] / L_star,
                   "expr": fmt(r["expr"])} for r in front],
        "check_against_pairs_jsonl": check,
    }


def main() -> int:
    recs = [json.loads(l) for l in (ROOT / "runs/perturb-d/v5lex/pairs.jsonl").open()]
    lost = [r for r in recs if r["config_id"] == CONFIG and not r["verdict"]]
    cfg = next(c for c in V.configurations() if c["config_id"] == CONFIG)
    tasks, _ = V.build_tasks([cfg])
    out = []
    for rec in lost:
        task = next(t for t in tasks if t["pool"] == rec["pool"] and t["source"] == rec["source"])
        e = next(q for q in task["equations"]
                 if q["model_id"] == rec["model_id"] and q["variable"] == rec["variable"])
        r = run_pair(rec, task, e)
        print(r["pool"], r["model_id"], r["variable"], r["class"], r["check_against_pairs_jsonl"],
              flush=True)
        out.append(r)
    OUT.write_text(json.dumps({"config_id": CONFIG, "n_pairs_total": 111,
                               "n_unrecovered": len(out), "pairs": out}, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
