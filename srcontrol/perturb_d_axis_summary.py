"""perturb-d axis summary: per-axis outcome metrics over the measured levels.

    .venv/bin/python -m srcontrol.perturb_d_axis_summary --axis <n|p|m|noise|window|estimator>

Reads, only: runs/perturb-d/axes/<axis>/ladder.json; each level's v5lex/summary.json,
score-ctrl/pooled_score.json, score-ctrl-bm/pooled_score.json, target_error_structure.json;
runs/perturb-d/v5lex/summary.json (control row m101-n40); runs/perturb-d/control/m101-n40/reps/
summary.json. Writes runs/perturb-d/axes/<axis>/summary.json and summary.md. No fit, no rescoring;
neither pysr nor roadrunner is imported.

Rule. A level is measured when its v5lex/summary.json
has 111 pairs and 12 member runs per part (3 samples x 4 restarts; member keys a:s8000j and
b:s8000j). Levels are ordered mildest to most severe by the reverse of
severity_order_most_to_least_severe. loss = 1 - pooled overall / 97 (from the level's summary).
Reported level: the mildest measured level with loss >= 0.75; if none, the measured level with the
largest loss (mildest of tied levels). Comparison level: the next milder measured level than the
reported level; null when the reported level is the mildest measured level.
Branches: b1 reported level has loss >= 0.75 and a comparison level exists; b2 no measured level
has loss >= 0.75 and range_limit_level is measured; b3 the mildest declared level has loss >= 0.75
and is measured. Per axis (n, p, m, noise, window, estimator): complete = every declared level
measured and one of b1, b2, b3; max_loss_measured = max loss over measured levels;
loss_comparison_level = loss at the comparison level (null when there is none). The perturb-c form counts and the variance-replicate sd
are reported beside and decide nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import srcontrol.perturb_d_v5lex as v5
from srcontrol.recovery import REPO_ROOT

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_d_axis_summary.py"
SCRIPT_FILES = {
    THIS_FILE: "axis summary module (this file)",
    "srcontrol/perturb_d_v5lex.py": "r1, now_utc, write_json, rel (imported unchanged)",
    "srcontrol/perturb_c_models_pin.py": "models manifest check, imported by perturb_d_v5lex",
    "srcontrol/pooled_score.py": "imported by perturb_d_v5lex",
    "srcontrol/recovery.py": "REPO_ROOT, imported by perturb_d_v5lex",
    "srcontrol/gap_report.py": "imported by perturb_d_v5lex",
    "srcontrol/score.py": "imported by perturb_d_v5lex",
    "srcontrol/pool.py": "imported by perturb_d_v5lex",
}
AXES_DIR = REPO_ROOT / "runs" / "perturb-d" / "axes"
CONTROL_SUMMARY = REPO_ROOT / "runs" / "perturb-d" / "v5lex" / "summary.json"
REPS = REPO_ROOT / "runs" / "perturb-d" / "control" / "m101-n40" / "reps" / "summary.json"
CONTROL_ID = "m101-n40"
DENOM = 97
THRESH = 0.75
AXES = ("n", "p", "m", "noise", "window", "estimator")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_sha256() -> dict:
    return {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}


def load(path: Path):
    return json.loads(path.read_text())


def perturb_c_form(level: Path) -> dict | None:
    """Pooled (over the 3 samples) perturb-c-form counts, with the output step and without, from
    score-ctrl (8 models) and score-ctrl-bm (1047, 900). Reported beside; decides nothing."""
    pa, pb = level / "score-ctrl" / "pooled_score.json", level / "score-ctrl-bm" / "pooled_score.json"
    if not (pa.exists() and pb.exists()):
        return None
    out = {}
    for key in ("with", "without"):
        tot = {"overall": 0, "mass_action": 0, "saturating": 0}
        for p in (pa, pb):
            for pool in load(p)["counts_per_pool"].values():
                for k in tot:
                    tot[k] += pool[key][k]
        out[key + "_output_step"] = tot
    return out


def measured(summ: dict | None) -> bool:
    if not summ or summ.get("n_pairs") != 111:
        return False
    mem = summ.get("members", {})
    want = {f"{p}:s8000{j}" for p in "ab" for j in (7, 8, 9)}
    return set(mem) == want and all(len(v) == 4 for v in mem.values())


def level_row(axis: str, lv: dict, adir: Path) -> dict:
    ldir = adir / lv["level_name"]
    sp = ldir / "v5lex" / "summary.json"
    summ = load(sp) if sp.exists() else None
    row = {"name": lv["level_name"], "value": lv["value"], "severity": lv["severity"],
           "range_limit": lv["range_limit"], "rows_per_equation": lv["rows_per_equation"],
           "measured": measured(summ), "v5lex_summary": v5.rel(sp) if sp.exists() else None}
    if summ:
        pooled = summ["pooled"]
        row.update({
            "per_sample": summ["per_sample"], "pooled": pooled,
            "loss": 1 - pooled["overall"] / DENOM,
            "classes": {k: v for k, v in summ["classes"].items() if k != "overall"},
            "classes_overall": summ["classes"]["overall"],
            "n_lost": summ["n_lost"], "n_gained": summ["n_gained"],
            "equations_lost_count": len(summ["equations_lost"]),
            "n_pairs": summ["n_pairs"],
            "member_counts": {k: len(v) for k, v in summ["members"].items()}})
    tes = ldir / "target_error_structure.json"
    row["median_e"] = load(tes)["pooled"]["median_e"] if tes.exists() else None
    row["perturb_c_form"] = perturb_c_form(ldir)
    return row


def decide(ladder: dict, rows: dict) -> dict:
    order = list(reversed(ladder["severity_order_most_to_least_severe"]))  # mildest first
    meas = [n for n in order if rows[n]["measured"]]
    declared = [lv["level_name"] for lv in ladder["levels"]]
    hit = [n for n in meas if rows[n]["loss"] >= THRESH]
    if hit:
        rep = hit[0]
    elif meas:
        mx = max(rows[n]["loss"] for n in meas)
        rep = next(n for n in meas if rows[n]["loss"] == mx)
    else:
        rep = None
    comp = None
    if rep is not None and meas.index(rep) > 0:
        comp = meas[meas.index(rep) - 1]
    rl = ladder["range_limit_level"]
    branches = {
        "b1": bool(rep and rows[rep]["loss"] >= THRESH and comp is not None),
        "b2": bool(not hit and rl in meas),
        "b3": bool(order[0] in meas and rows[order[0]]["loss"] >= THRESH)}
    branch = next((b for b in ("b1", "b2", "b3") if branches[b]), None)
    all_meas = all(rows[n]["measured"] for n in declared)
    return {"order_mildest_to_most_severe": order, "measured_levels": meas,
            "reported_level": rep, "comparison_level": comp, "branches": branches,
            "branch": branch, "complete": bool(all_meas and branch is not None),
            "max_loss_measured": max((rows[n]["loss"] for n in meas), default=None),
            "loss_comparison_level": rows[comp]["loss"] if comp else None}


def md(doc: dict) -> str:
    L = [f"# Axis {doc['axis']} summary", "",
         f"Control {CONTROL_ID}: V5lex {doc['control']['pooled']['overall']} of {DENOM} "
         f"({doc['control']['pooled']['mass_action']} mass_action, "
         f"{doc['control']['pooled']['saturating']} saturating). loss = 1 - pooled overall / {DENOM}.",
         "", "| level | value | severity | rows/eq | measured | R_j overall | pooled MA/SAT | pooled | "
         "loss | n_lost | n_gained | median e | perturb-c form (with) |", "|" + "---|" * 13]
    for n in doc["decision"]["order_mildest_to_most_severe"]:
        r = doc["levels"][n]
        if r["measured"]:
            ps = "/".join(str(r["per_sample"][s]["overall"]) for s in sorted(r["per_sample"]))
            pc = r["perturb_c_form"]["with_output_step"]["overall"] if r["perturb_c_form"] else "n/a"
            me = f"{r['median_e']:.4g}" if r["median_e"] is not None else "n/a"
            L.append(f"| {n}{' (range limit)' if r['range_limit'] else ''} | {r['value']} | "
                     f"{r['severity']} | {r['rows_per_equation']} | yes | {ps} | "
                     f"{r['pooled']['mass_action']}/{r['pooled']['saturating']} | "
                     f"{r['pooled']['overall']} | {r['loss']:.6f} | {r['n_lost']} | {r['n_gained']} | "
                     f"{me} | {pc} |")
        else:
            L.append(f"| {n} | {r['value']} | {r['severity']} | {r['rows_per_equation']} | no |"
                     + " |" * 8)
    d = doc["decision"]
    L += ["", f"Reported level: {d['reported_level']}. Comparison level: {d['comparison_level']}. "
          f"Branch: {d['branch']} (b1 {d['branches']['b1']}, b2 {d['branches']['b2']}, "
          f"b3 {d['branches']['b3']}).", "",
          f"complete = {str(d['complete']).lower()}; max_loss_measured = {d['max_loss_measured']}; "
          f"loss_comparison_level = {d['loss_comparison_level']}.", "",
          "Replicate sd of the control (beside, decides nothing): "
          + json.dumps(doc["control_replicate_sd"]), "",
          f"Command: `{doc['command']}`"]
    return "\n".join(L) + "\n"


def summarize(axis: str) -> dict:
    data_provenance = v5.data_provenance()
    adir = AXES_DIR / axis
    ladder = load(adir / "ladder.json")
    rows = {lv["level_name"]: level_row(axis, lv, adir) for lv in ladder["levels"]}
    dec = decide(ladder, rows)
    crow = next(r for r in load(CONTROL_SUMMARY)["rows"] if r["config_id"] == CONTROL_ID)
    cp = crow["v5lex"]["pooled"]
    assert (cp["overall"], cp["mass_action"], cp["saturating"]) == (97, 61, 36)
    reps = load(REPS)["sd_of_pooled_overall"] if REPS.exists() else None
    doc = {"axis": axis,
           "written_at_utc": v5.now_utc(),
           "command": f".venv/bin/python -m srcontrol.perturb_d_axis_summary --axis {axis}",
           "rule": __doc__,
           "ladder": v5.rel(adir / "ladder.json"),
           "admissible_range": ladder["admissible_range"],
           "range_limit_level": ladder["range_limit_level"],
           "severity_order_most_to_least_severe": ladder["severity_order_most_to_least_severe"],
           "control": {"config_id": CONTROL_ID, "source": v5.rel(CONTROL_SUMMARY),
                       "pooled": cp, "loss": 1 - cp["overall"] / DENOM},
           "control_replicate_sd": reps,
           "control_replicate_source": v5.rel(REPS) if REPS.exists() else None,
           "levels": rows, "decision": dec,
           "reported_level": dec["reported_level"], "comparison_level": dec["comparison_level"],
           "branch": dec["branch"],
           "metrics": {k: dec[k] for k in ("complete", "max_loss_measured", "loss_comparison_level")},
           "data_provenance": data_provenance, "script_sha256": current_sha256()}
    v5.write_json(adir / "summary.json", doc)
    (adir / "summary.md").write_text(md(doc))
    print(f"{axis}: reported {dec['reported_level']} comparison {dec['comparison_level']} "
          f"branch {dec['branch']} complete {dec['complete']} max_loss_measured "
          f"{dec['max_loss_measured']} loss_comparison_level {dec['loss_comparison_level']}",
          flush=True)
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=sorted(AXES))
    a = ap.parse_args(argv)
    if a.axis:
        summarize(a.axis)
    else:
        ap.error("--axis is required")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
