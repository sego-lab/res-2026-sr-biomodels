"""perturb-e: adopt a control candidate as a perturb-e control.

    .venv/bin/python -m srcontrol.perturb_e_adopt

Writes, for each control in ADOPT:
  runs/perturb-e/control/<config>/thresholds.json  per (sample, equation) pair from the control's
      own samples: L_dep, L_star, k_star, floor = (1 + 1e-3) L_star, TAU_C = max(1.49e-8, e), e
  runs/perturb-e/control/adopted.json              the adoption date, V5lex counts, criterion
      margins and the thresholds.json sha256
L_dep, L_star, k_star and the floor are copied from the control's V5lex pairs (srcontrol.perturb_e_v5lex
score-m201, which calls srcontrol.perturb_d_v5lex unchanged); e is read from the control's
target_error.json files and cross-checked against the pairs' tau_L and L_dep. The sha256 of this
module and of the V5lex wrapper's script files is recorded in adopted.json. Refuses to run if a
thresholds.json already exists (frozen) or if runs/perturb-e holds any directory besides control/
(no level relative to the control may precede it).
"""
from __future__ import annotations

import json
import sys

import srcontrol.perturb_d_v5lex as v5
import srcontrol.perturb_e_v5lex as ve
from srcontrol.recovery import REPO_ROOT

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_e_adopt.py"
RUNS = REPO_ROOT / "runs" / "perturb-e"
CONTROL = RUNS / "control"
ADOPTED = CONTROL / "adopted.json"
SUMMARY = CONTROL / "summary.json"
TAU_FLOOR = 1.49e-8
REL_TOL = 1e-12

ADOPT = {"fd8-m201": {"pairs": ve.V5_OUT_M201 / "pairs.jsonl", "date": "2026-10-17"}}


def current_sha256() -> dict:
    """sha256 of this module and of srcontrol.perturb_e_v5lex.SCRIPT_FILES."""
    return {THIS_FILE: v5.sha256_file(REPO_ROOT / THIS_FILE), **ve.current_sha256()}


def close(a: float, b: float) -> bool:
    return abs(a - b) <= REL_TOL * max(abs(a), abs(b), 1e-300)


def target_errors(c: str) -> dict:
    out = {}
    for f in (CONTROL / c / "target_error.json", CONTROL / c / "data-bm" / "target_error.json"):
        doc = json.loads(f.read_text())
        for path, s in doc["samples"].items():
            for eq in s["equations"]:
                out[(f"s{s['seed']}", eq["model_id"], eq["variable"])] = {
                    "e": eq["e"], "L_dep": eq["L_dep"], "rows": eq["rows"], "file": v5.rel(f),
                    "sample_path": path}
    return out


def thresholds(c: str, spec: dict) -> dict:
    te = target_errors(c)
    pairs = [r for r in map(json.loads, open(spec["pairs"])) if r["config_id"] == c]
    if len(pairs) != 111 or len(te) != 111:
        raise SystemExit(f"{c}: {len(pairs)} V5lex pairs, {len(te)} target-error pairs")
    rows, checks = [], {"e_vs_tau_L": 0, "L_dep_vs_target_error": 0, "floor_vs_floor_v5lex": 0,
                        "rows_equal": 0, "sample_path_equal": 0}
    for r in pairs:
        t = te[(r["pool"], r["model_id"], r["variable"])]
        e = t["e"]
        tau_c = max(TAU_FLOOR, e)
        floor = (1 + v5.TAU) * r["L_star"]
        checks["e_vs_tau_L"] += close(tau_c, r["tau_L"])
        checks["L_dep_vs_target_error"] += close(r["L_dep"], t["L_dep"])
        checks["floor_vs_floor_v5lex"] += close(floor, r["floor_v5lex"])
        checks["rows_equal"] += t["rows"] == r["n_rows"]
        checks["sample_path_equal"] += t["sample_path"] == r["sample_path"]
        rows.append({"sample": r["pool"], "sample_path": r["sample_path"],
                     "model_id": r["model_id"], "variable": r["variable"],
                     "kinetic_class": r["kinetic_class"], "L_dep": r["L_dep"],
                     "L_star": r["L_star"], "k_star": r["k_star"], "floor": floor,
                     "TAU_C": tau_c, "e": e, "deposited_skeleton": r["deposited_skeleton"]})
    bad = {k: v for k, v in checks.items() if v != 111}
    if bad:
        raise SystemExit(f"{c}: cross-checks short of 111: {bad}")
    return {
        "config_id": c,
        "definitions": {
            "L_dep": "deposited rhs loss on the pair rows (V5lex pairs.jsonl)",
            "L_star": "min(L_dep, deposited skeleton refitted by Levenberg-Marquardt on the pair "
                      "rows from the deposited coefficients) (V5lex pairs.jsonl)",
            "k_star": "free coefficients of the deposited skeleton",
            "floor": "(1 + 1e-3) * L_star",
            "TAU_C": "max(1.49e-8, e)",
            "e": "target error from the control's target_error.json files",
        },
        "source": {"pairs": v5.rel(spec["pairs"]),
                   "target_error": sorted({t["file"] for t in te.values()}),
                   "module_sha256": v5.sha256_file(REPO_ROOT / "srcontrol/perturb_d_v5lex.py"),
                   "wrapper_sha256": v5.sha256_file(REPO_ROOT / ve.THIS_FILE)},
        "cross_checks": {k: f"{v}/111" for k, v in checks.items()},
        "n_pairs": len(rows),
        "pairs": rows,
    }


def main() -> int:
    rec1 = v5.data_provenance()
    extra = sorted(p.name for p in RUNS.iterdir() if p.is_dir() and p.name != "control")
    if extra:
        raise SystemExit(f"runs/perturb-e holds {extra}; thresholds must precede any level")
    summary = {r["config_id"]: r for r in json.loads(SUMMARY.read_text())["rows"]}
    controls = []
    for c, spec in ADOPT.items():
        out = CONTROL / c / "thresholds.json"
        if out.exists():
            raise SystemExit(f"{v5.rel(out)} exists (frozen)")
        row = summary[c]
        if not row["satisfies"]:
            raise SystemExit(f"{c}: satisfies false in summary.json")
        doc = thresholds(c, spec)
        doc.update({"written_at_utc": v5.now_utc(), "data_provenance": rec1})
        v5.write_json(out, doc)
        controls.append({
            "config_id": c, "round": row["round"], "p": row["p"], "M": row["M"], "N": row["N"],
            "P": row["P"], "d": row["d"], "rows_per_equation": row["rows_per_equation"],
            "v5lex_row": f"{v5.rel(SUMMARY)} config_id {c}", "satisfies": row["satisfies"],
            "v5lex_pooled": {k: row["v5lex"]["pooled"][k] for k in v5.BARS},
            "criterion_margin": row["criterion_margin"],
            "member_runs": row["member_runs"],
            "date": spec["date"],
            "thresholds_path": v5.rel(out), "thresholds_sha256": v5.sha256_file(out),
        })
    doc = {"recorded_at_utc": v5.now_utc(),
           "command": ".venv/bin/python -m srcontrol.perturb_e_adopt",
           "data_provenance": rec1, "script_sha256": current_sha256(), "controls": controls}
    v5.write_json(ADOPTED, doc)
    for x in controls:
        print(f"adopted {x['config_id']} V5lex {x['v5lex_pooled']} criterion margin "
              f"{x['criterion_margin']}; {x['thresholds_path']} sha256 {x['thresholds_sha256']}",
              flush=True)
    print(f"wrote {v5.rel(ADOPTED)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
