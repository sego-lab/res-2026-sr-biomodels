"""perturb-e axis summary: per-axis outcome quantities over the measured levels.

    .venv/bin/python -m srcontrol.perturb_e_axis_summary --axis <n|p|m|noise|window|estimator>

Port of srcontrol/perturb_d_axis_summary.py to perturb-e. Reads only: runs/perturb-e/axes/<axis>/
ladder.json; each level's level.json, v5lex/summary.json and target_error_structure.json; the
control row fd8-m201 of runs/perturb-e/control/summary.json; runs/perturb-e/control/fd8-m201/reps/
summary.json (control replicates). Writes runs/perturb-e/axes/<axis>/summary.json and summary.md.
No fit, no refit, no rescoring; neither pysr nor roadrunner is imported; the deposited equations
are not read (every count, class and e is read from the stored files above). The earlier selection
rule is not read and not reported.

Rule. A level is measured when its v5lex/summary.json has 111 pairs and 12 member runs per part (3
samples x 4 restarts in each of part a, the data/models.json models, and part b, BIOMD0000001047
and 900). Levels are ordered mildest to most severe by the ladder's declared severity (ladder
severity_convention: 1 is the most severe; the order equals the reverse of
severity_order_most_to_least_severe, checked). loss = 1 - pooled overall / 97, 97 the pooled V5lex
count of the adopted control fd8-m201. Reported level: the mildest measured level with loss >=
0.75; if none, the measured level with the largest loss (the mildest of tied levels). Comparison
level: the next milder measured level than the reported level; null when the reported level is the
mildest measured level. Branches: b1 two adjacent measured levels bracket loss 0.75 (the reported
level has loss >= 0.75 and a comparison level exists); b2 no measured level has loss >= 0.75 and
the ladder's range_limit_level is measured; b3 the mildest declared level has loss >= 0.75 and is
measured. Per axis (n, p, m, noise, window, estimator): complete = every declared level measured
and one of b1, b2, b3; max_loss_measured = max loss over measured levels; loss_comparison_level =
loss at the comparison level (null, unmeasured, when the comparison level is null).
Comparison-level check: the summary states whether the level-set arithmetic of the axis's
admissible range admits a level milder than the reported one (control value excluded) and lists the
admissible values between the comparison and the reported level that the ladder does not hold. The
control replicate sd is reported beside and decides nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import srcontrol.perturb_d_v5lex as v5
from srcontrol.recovery import REPO_ROOT

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_e_axis_summary.py"
SCRIPT_FILES = {
    THIS_FILE: "axis summary module (this file)",
    "srcontrol/perturb_d_v5lex.py": ("data_provenance, now_utc, write_json, rel, SAMPLES (imported "
                                     "unchanged)"),
    "srcontrol/__init__.py": "package init",
    "srcontrol/perturb_c_models_pin.py": "models manifest check, imported by perturb_d_v5lex",
    "srcontrol/pooled_score.py": "imported by perturb_d_v5lex",
    "srcontrol/recovery.py": "REPO_ROOT; imported by perturb_d_v5lex",
    "srcontrol/gap_report.py": "imported by perturb_d_v5lex",
    "srcontrol/score.py": "imported by perturb_d_v5lex",
    "srcontrol/pool.py": "imported by perturb_d_v5lex",
    "srcontrol/identifiability.py": "imported by srcontrol.pooled_score",
}
AXES_DIR = REPO_ROOT / "runs" / "perturb-e" / "axes"
CONTROL_SUMMARY = REPO_ROOT / "runs" / "perturb-e" / "control" / "summary.json"
REPS = REPO_ROOT / "runs" / "perturb-e" / "control" / "fd8-m201" / "reps" / "summary.json"
CONTROL_ID = "fd8-m201"
CONTROL_POOLED = (97, 60, 37)
DENOM = 97
THRESH = 0.75
SAMPLES = tuple(v5.SAMPLES)
PARTS = ("a", "b")
RESTARTS = 4
KC = {"mass_action": "MA", "saturating": "SAT"}
AXES = ("n", "p", "m", "noise", "window", "estimator")
# Level-set arithmetic of each axis's admissible range. kind: integer / set (discrete values), real (an interval); milder: the direction of the
# ladder value toward the control; control: the control's value on this axis (not a level).
ARITH = {
    "n": {"kind": "set", "values": list(range(1, 21)), "control": 20, "milder": "larger",
          "admissible": "N in [1, 20], integer; N = 20 is the control"},
    "p": {"kind": "real", "lo": 1.0, "hi": 500.0, "control": 1.0, "milder": "smaller",
          "admissible": "d in [1, 500], P = 25/d; d = 1 is the control"},
    "m": {"kind": "set", "values": [9, 11, 21, 26, 41, 51, 101], "control": 201, "milder": "larger",
          "admissible": "M with (M - 1) | 200 and M >= M_min = 9: {9, 11, 21, 26, 41, 51, 101}; "
                        "M = 201 is the control"},
    "noise": {"kind": "real", "lo": 0.0, "hi": 0.5, "control": 0.0, "milder": "smaller",
              "admissible": "sigma in (0, 0.5]; sigma = 0 is the control"},
    "window": {"kind": "real", "lo": 1.0, "hi": 1000.0, "control": 1.0, "milder": "smaller",
               "admissible": "d in [1, 1000], window [0, stop/d]; d = 1 is the control"},
    "estimator": {"kind": "set", "values": list(range(2, 26)), "control": 1, "milder": "smaller",
                  "admissible": "q in [2, 25], integer, 8 q <= 200; q = 1 is the control"},
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_sha256() -> dict:
    return {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}


def load(path: Path):
    return json.loads(path.read_text())


def member_record(summ: dict) -> tuple[dict, dict]:
    counts, states = {}, {}
    for s in SAMPLES:
        for pool in summ.get("members_by_sample", {}).get(s, {}).get("pools", []):
            key = f"{pool['source']}:{s}"
            counts[key] = len(pool["members"])
            states[key] = [m["random_state"] for m in pool["members"]]
    return counts, states


def measured(summ: dict | None) -> bool:
    if not summ or summ.get("n_pairs") != 111:
        return False
    counts, _ = member_record(summ)
    if set(counts) != {f"{p}:{s}" for p in PARTS for s in SAMPLES}:
        return False
    return all(sum(counts[f"{p}:{s}"] for s in SAMPLES) == len(SAMPLES) * RESTARTS
               and all(counts[f"{p}:{s}"] == RESTARTS for s in SAMPLES) for p in PARTS)


def by_class(eqs: list[dict]) -> dict:
    out = {"mass_action": 0, "saturating": 0}
    for e in eqs:
        out[e["kinetic_class"]] += 1
    return out


def level_row(lv: dict, adir: Path) -> dict:
    ldir = adir / lv["level_name"]
    sp, lp, tp = ldir / "v5lex" / "summary.json", ldir / "level.json", ldir / "target_error_structure.json"
    summ = load(sp) if sp.exists() else None
    lj = load(lp) if lp.exists() else None
    row = {"name": lv["level_name"], "value": lv["value"], "severity": lv["severity"],
           "range_limit": lv["range_limit"], "rows_per_equation": lv["rows_per_equation"],
           "measured": measured(summ), "v5lex_summary": v5.rel(sp) if sp.exists() else None,
           "level_json": v5.rel(lp) if lp.exists() else None}
    if lj:
        est = lj.get("estimator", {})
        row["level_parameters"] = {
            "value": lj["value"], "N": lj["N"], "M": lj["M"], "P": lj["P"], "d": lj["d"],
            "scale": lj["scale"], "window": lj["window"], "estimator_id": est.get("id"),
            "estimator_order": est.get("order"), "estimator_step_q": est.get("step_q", 1),
            "times_per_replicate": lj["times_per_replicate"],
            "rows_per_equation": lj["rows_per_equation"]}
        row["draws_failures_replicates"] = {
            "models_with_failures": lj["models_with_failures"],
            "source": f"{v5.rel(lp)} models_with_failures"}
    if summ:
        pooled, den = summ["pooled"], summ["denominator_pairs"]
        loss = 1 - pooled["overall"] / DENOM
        assert summ["loss_denominator"] == DENOM and abs(loss - summ["loss"]) < 1e-12, sp
        assert sum(summ["per_sample"][s]["overall"] for s in SAMPLES) == pooled["overall"], sp
        counts, states = member_record(summ)
        rows_v5 = sorted(set(summ.get("rows_per_equation", [])))
        row.update({
            "n_pairs": summ["n_pairs"], "member_counts": counts, "member_random_states": states,
            "rows_per_equation_check": {"ladder": lv["rows_per_equation"],
                                        "level_json": lj["rows_per_equation"] if lj else None,
                                        "v5lex_summary": rows_v5,
                                        "equal": bool(lj) and rows_v5 == [lv["rows_per_equation"]]
                                        and lj["rows_per_equation"] == lv["rows_per_equation"]},
            "per_sample": {s: summ["per_sample"][s] for s in SAMPLES},
            "sum_R_j": pooled["overall"], "pooled": pooled,
            "pooled_fraction": {k: pooled[k] / den[k] for k in ("overall", "mass_action", "saturating")},
            "denominator_pairs": den, "loss": loss,
            "classes": {k: summ["classes"][k] for k in ("mass_action", "saturating")},
            "classes_overall": summ["classes"]["overall"],
            "equations_lost": summ["equations_lost"], "equations_gained": summ["equations_gained"],
            "n_lost": summ["n_lost"], "n_gained": summ["n_gained"],
            "lost_by_kinetic_class": by_class(summ["equations_lost"]),
            "gained_by_kinetic_class": by_class(summ["equations_gained"]),
            "lost_gained_reference": summ.get("control_v5lex_pairs"),
            "tau_C_equals_tau_L_own": summ.get("tau_C_equals_tau_L_own"),
            "selection_errors": summ.get("selection_errors"),
            "conversion_errors": summ.get("conversion_errors")})
    if tp.exists():
        t = load(tp)
        st = t["stats"]
        row["target_error_structure"] = {
            "source": v5.rel(tp), "even_spread_reference": st["even_spread_reference"],
            "even_spread_reference_rule": st["even_spread_reference_rule"],
            **{k: st[k] for k in ("overall", "mass_action", "saturating")}}
        dfr = t["draws_failures_replicates"]
        row.setdefault("draws_failures_replicates", {})
        row["draws_failures_replicates"]["totals"] = {
            k: dfr.get(k) for k in ("draws", "failures", "replicates", "failures_integrated_at_level")}
        row["draws_failures_replicates"]["totals_rule"] = dfr.get("rule")
        row["draws_failures_replicates"]["totals_source"] = f"{v5.rel(tp)} draws_failures_replicates"
    else:
        row["target_error_structure"] = None
    return row


def ordered(ladder: dict) -> list[str]:
    by_sev = [lv["level_name"] for lv in sorted(ladder["levels"], key=lambda lv: -lv["severity"])]
    rev = list(reversed(ladder["severity_order_most_to_least_severe"]))
    assert by_sev == rev, (by_sev, rev)
    assert len({lv["severity"] for lv in ladder["levels"]}) == len(ladder["levels"])
    return by_sev


def decide(ladder: dict, rows: dict) -> dict:
    order = ordered(ladder)  # mildest first
    meas = [n for n in order if rows[n]["measured"]]
    declared = [lv["level_name"] for lv in ladder["levels"]]
    hit = [n for n in meas if rows[n]["loss"] >= THRESH]
    tie = None
    if hit:
        rep = hit[0]
    elif meas:
        mx = max(rows[n]["loss"] for n in meas)
        tied = [n for n in meas if rows[n]["loss"] == mx]
        rep = tied[0]
        tie = {"max_loss": mx, "levels_at_max_mildest_first": tied}
    else:
        rep = None
    comp = None
    if rep is not None and meas.index(rep) > 0:
        comp = meas[meas.index(rep) - 1]
    if hit and comp is not None:
        assert rows[comp]["loss"] < THRESH
    rl = ladder["range_limit_level"]
    branches = {
        "b1": bool(rep and rows[rep]["loss"] >= THRESH and comp is not None),
        "b2": bool(meas and not hit and rl in meas),
        "b3": bool(order[0] in meas and rows[order[0]]["loss"] >= THRESH)}
    branch = next((b for b in ("b1", "b2", "b3") if branches[b]), None)
    all_meas = all(rows[n]["measured"] for n in declared)
    return {"order_mildest_to_most_severe": order, "measured_levels": meas,
            "all_declared_measured": all_meas, "levels_with_loss_ge_0.75": hit,
            "reported_level": rep, "reported_by": ("mildest measured level with loss >= 0.75" if hit
                                                   else "largest loss (mildest of ties)" if rep else None),
            "largest_loss_tie": tie, "comparison_level": comp,
            "range_limit_level": rl, "range_limit_measured": rl in meas,
            "branches": branches, "branch": branch,
            "complete": bool(all_meas and branch is not None),
            "max_loss_measured": max((rows[n]["loss"] for n in meas), default=None),
            "max_loss_level": (max(meas, key=lambda n: (rows[n]["loss"], -meas.index(n)))
                               if meas else None),
            "loss_comparison_level": rows[comp]["loss"] if comp else None,
            "reported_loss": rows[rep]["loss"] if rep else None}


def _num(x):
    return Fraction(str(x))


def comparison_level_check(axis: str, ladder: dict, rows: dict, dec: dict) -> dict:
    a = ARITH[axis]
    rep, comp = dec["reported_level"], dec["comparison_level"]
    out = {"rule": ("before the loss at the comparison level is relied on, check that the level-set "
                    "arithmetic admits a level milder than the reported one. Milder = toward the "
                    "control value; the control value itself is not a level."),
           "admissible_range": a["admissible"], "kind": a["kind"], "milder_direction": a["milder"],
           "control_value": a["control"]}
    if rep is None:
        out.update({"admits_milder_level": None})
        return out
    rv = rows[rep]["value"]
    ladder_vals = {_num(lv["value"]) for lv in ladder["levels"]}
    if a["kind"] == "set":
        vals = [v for v in a["values"] if v != a["control"]]
        milder = [v for v in vals if (v > rv if a["milder"] == "larger" else v < rv)]
        out["admissible_values_milder_than_reported"] = milder
        out["admits_milder_level"] = bool(milder)
        if comp is not None:
            cv = rows[comp]["value"]
            lo, hi = sorted((rv, cv))
            out["admissible_values_between_comparison_and_reported_not_on_ladder"] = [
                v for v in vals if lo < v < hi and _num(v) not in ladder_vals]
    else:
        ctrl = a["control"]
        lo, hi = (ctrl, rv) if a["milder"] == "smaller" else (rv, ctrl)
        out["admissible_interval_milder_than_reported"] = f"({lo}, {hi}) (open; endpoint {ctrl} is the control)"
        out["admits_milder_level"] = bool(lo < hi)
        if comp is not None:
            cv = rows[comp]["value"]
            l2, h2 = sorted((rv, cv))
            out["admissible_interval_between_comparison_and_reported"] = f"({l2}, {h2}) (open)"
            out["ladder_values_not_taken_in_that_interval"] = [
                v for v in ladder.get("values_not_taken", []) if l2 < v < h2]
    out["measured_levels_milder_than_reported"] = dec["measured_levels"][:dec["measured_levels"].index(rep)]
    out["comparison_level"] = comp
    out["comparison_level_measured"] = bool(comp and rows[comp]["measured"])
    out["statement"] = (
        f"The level-set arithmetic {'admits' if out['admits_milder_level'] else 'does not admit'} a "
        f"level milder than the reported level {rep} (value {rv}); "
        + (f"the comparison level {comp} (value {rows[comp]['value']}) is that milder level and is "
           f"measured." if comp else "no milder level is measured; the comparison level is null "
                                      "and loss_comparison_level is unmeasured."))
    return out


def fmt(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}g}"


def md(doc: dict) -> str:
    d, c = doc["decision"], doc["control"]
    order = d["order_mildest_to_most_severe"]
    lv = doc["levels"]
    L = [f"# Axis {doc['axis']} summary relative to {CONTROL_ID}", "",
         f"Control {CONTROL_ID}: V5lex pooled {c['pooled']['overall']} of 111 "
         f"({c['pooled']['mass_action']} of 69 mass_action, {c['pooled']['saturating']} of 42 "
         f"saturating); per sample "
         + ", ".join(f"{s} {c['per_sample'][s]['overall']}" for s in SAMPLES)
         + f"; rows per equation {c['rows_per_equation']}. loss = 1 - sum_j R_j / {DENOM}.", "",
         f"Admissible range: {doc['admissible_range']}. Range limit level: {doc['range_limit_level']}. "
         f"Levels ordered mildest to most severe by the ladder's declared severity (1 = most severe).",
         "", "## Recovery", "",
         "| level | value | sev | rows/eq | measured | R_j overall (s80007/8/9) | R_j MA | R_j SAT | "
         "sum R_j | pooled MA/SAT | fraction overall/MA/SAT | loss | lost/gained |",
         "|" + "---|" * 13]
    for n in order:
        r = lv[n]
        tag = " (range limit)" if r["range_limit"] else ""
        if "per_sample" not in r:
            L.append(f"| {n}{tag} | {r['value']} | {r['severity']} | {r['rows_per_equation']} | no |"
                     + " |" * 8)
            continue
        ps = r["per_sample"]
        f = r["pooled_fraction"]
        L.append(
            f"| {n}{tag} | {r['value']} | {r['severity']} | {r['rows_per_equation']} | "
            f"{'yes' if r['measured'] else 'no'} | "
            + "/".join(str(ps[s]["overall"]) for s in SAMPLES) + " | "
            + "/".join(str(ps[s]["mass_action"]) for s in SAMPLES) + " | "
            + "/".join(str(ps[s]["saturating"]) for s in SAMPLES) + " | "
            f"{r['sum_R_j']} | {r['pooled']['mass_action']}/{r['pooled']['saturating']} | "
            f"{f['overall']:.3f}/{f['mass_action']:.3f}/{f['saturating']:.3f} | {r['loss']:.6f} | "
            f"{r['n_lost']}/{r['n_gained']} |")
    L += ["", "## Outcome classes per kinetic class (V5lex R / D / S / F / O)", "",
          "| level | mass_action R/D/S/F/O | saturating R/D/S/F/O | lost MA/SAT | gained MA/SAT |",
          "|---|---|---|---|---|"]
    cc = c["classes"]
    L.append("| control " + CONTROL_ID + " | " + "/".join(str(cc["mass_action"][x]) for x in "RDSFO")
             + " | " + "/".join(str(cc["saturating"][x]) for x in "RDSFO") + " | - | - |")
    for n in order:
        r = lv[n]
        if "classes" not in r:
            continue
        L.append(f"| {n} | " + "/".join(str(r["classes"]["mass_action"][x]) for x in "RDSFO") + " | "
                 + "/".join(str(r["classes"]["saturating"][x]) for x in "RDSFO") + " | "
                 f"{r['lost_by_kinetic_class']['mass_action']}/{r['lost_by_kinetic_class']['saturating']} | "
                 f"{r['gained_by_kinetic_class']['mass_action']}/{r['gained_by_kinetic_class']['saturating']} |")
    L += ["", "## Target-error structure", "",
          "Share of squared residual at the first / last retained time is read against the even-spread "
          "value 1 / (retained times per replicate), given per level.", "",
          "| level | median e overall / MA / SAT | count e <= 0.05 | median share first (even) | "
          "median share last | count share first > even | count lag-1 < 0 / available | median lag-1 |",
          "|---|---|---|---|---|---|---|---|"]
    ct = c["target_error_structure"]
    if ct:
        o = ct["overall"]
        L.append(f"| control {CONTROL_ID} | {fmt(o['median_e'])} / {fmt(ct['mass_action']['median_e'])} / "
                 f"{fmt(ct['saturating']['median_e'])} | {o['count_e_le_0.05']} | "
                 f"{fmt(o['median_share_first'])} ({fmt(ct['even_spread_reference'])}) | "
                 f"{fmt(o['median_share_last'])} | n/a | {o['count_lag1_neg']} / {o['count_lag1_available']} | n/a |")
    for n in order:
        t = lv[n].get("target_error_structure")
        if not t:
            L.append(f"| {n} | n/a | | | | | | |")
            continue
        o = t["overall"]
        L.append(f"| {n} | {fmt(o['median_e'])} / {fmt(t['mass_action']['median_e'])} / "
                 f"{fmt(t['saturating']['median_e'])} | {o['count_e_le_0.05']} | "
                 f"{fmt(o['median_share_first'])} ({fmt(t['even_spread_reference'])}) | "
                 f"{fmt(o['median_share_last'])} | {o['count_share_first_gt_even']} | "
                 f"{o['count_lag1_neg']} / {o['count_lag1_available']} | {fmt(o['median_lag1'])} |")
    L += ["", "## Draws / failures / replicates for every model with a failure", ""]
    for n in order:
        dfr = lv[n].get("draws_failures_replicates", {})
        mw = dfr.get("models_with_failures") or []
        tot = dfr.get("totals") or {}
        items = "; ".join(f"{m['model_id']} s{m['seed']} {m['draws']}/{m['failures']}/{m['replicates']}"
                          for m in mw) or "none"
        L.append(f"- {n}: {items} (draws/failures/replicates; totals over 30 model-samples "
                 f"{tot.get('draws')}/{tot.get('failures')}/{tot.get('replicates')})")
    L += ["", "## Equations lost and gained relative to " + CONTROL_ID, ""]
    for n in order:
        r = lv[n]
        if "equations_lost" not in r:
            continue
        lo = ", ".join(f"{e['pool']} {e['model_id']}:{e['variable']} ({KC[e['kinetic_class']]}, {e['class']})"
                       for e in r["equations_lost"]) or "none"
        ga = ", ".join(f"{e['pool']} {e['model_id']}:{e['variable']} ({KC[e['kinetic_class']]})"
                       for e in r["equations_gained"]) or "none"
        L.append(f"- {n}: lost {r['n_lost']}: {lo}. Gained {r['n_gained']}: {ga}.")
    c9 = doc["comparison_level_check"]
    L += ["", "## Decision", "",
          f"Measured levels: {len(d['measured_levels'])} of {len(order)} declared. "
          f"Levels with loss >= 0.75: {', '.join(d['levels_with_loss_ge_0.75']) or 'none'}.", "",
          f"Reported level: {d['reported_level']} ({d['reported_by']}; loss "
          f"{fmt(d['reported_loss'], 6)}). Comparison level: {d['comparison_level']}"
          + (f" (loss {fmt(d['loss_comparison_level'], 6)})" if d['comparison_level'] else "") + ". "
          f"Branch: {d['branch']} (b1 {d['branches']['b1']}, b2 {d['branches']['b2']}, "
          f"b3 {d['branches']['b3']}); range limit {d['range_limit_level']} measured: "
          f"{d['range_limit_measured']}.", ""]
    if d["largest_loss_tie"] and len(d["largest_loss_tie"]["levels_at_max_mildest_first"]) > 1:
        L += [f"Largest-loss tie: {', '.join(d['largest_loss_tie']['levels_at_max_mildest_first'])} at loss "
              f"{fmt(d['largest_loss_tie']['max_loss'], 6)}; the mildest is reported.", ""]
    L += [f"complete = {str(d['complete']).lower()}; max_loss_measured = {d['max_loss_measured']} "
          f"(at {d['max_loss_level']}); loss_comparison_level = "
          f"{d['loss_comparison_level'] if d['loss_comparison_level'] is not None else 'null (unmeasured)'}.",
          "",
          "Comparison-level check: " + c9.get("statement", "n/a") + " Admissible range: "
          + c9["admissible_range"] + "."]
    if "admissible_values_between_comparison_and_reported_not_on_ladder" in c9:
        L.append("Admissible values between the comparison and reported levels not on the ladder: "
                 + (", ".join(str(v) for v in
                              c9["admissible_values_between_comparison_and_reported_not_on_ladder"]) or "none")
                 + ".")
    if "admissible_interval_between_comparison_and_reported" in c9:
        L.append("Admissible interval between the comparison and reported levels: "
                 + c9["admissible_interval_between_comparison_and_reported"]
                 + "; declared values not taken in it: "
                 + (", ".join(str(v) for v in c9["ladder_values_not_taken_in_that_interval"]) or "none") + ".")
    reps = doc["control_replicate_sd"]
    if reps:
        L += ["", f"Control replicates (beside, decide nothing): pooled overall m = 0, 1, 2 "
              f"{reps['values_m0_m1_m2']}; sd (n - 1) {reps['sd_n_minus_1']:.4f} pairs = "
              f"{reps['sd_n_minus_1'] / DENOM:.4f} in loss units; range {reps['range']} pairs = "
              f"{reps['range'] / DENOM:.4f} in loss units."]
    L += ["", f"Command: `{doc['command']}`. Data provenance: manifest_hash "
          f"{doc['data_provenance']['manifest_hash'][:8]}..., "
          f"models manifest {doc['data_provenance']['models_manifest_hash'][:8]}...."]
    return "\n".join(L) + "\n"


def summarize(axis: str) -> dict:
    data_provenance = v5.data_provenance()
    adir = AXES_DIR / axis
    ladder = load(adir / "ladder.json")
    rows = {lv["level_name"]: level_row(lv, adir) for lv in ladder["levels"]}
    dec = decide(ladder, rows)
    c9 = comparison_level_check(axis, ladder, rows, dec)
    crow = next(r for r in load(CONTROL_SUMMARY)["rows"] if r["config_id"] == CONTROL_ID)
    cp = crow["v5lex"]["pooled"]
    assert (cp["overall"], cp["mass_action"], cp["saturating"]) == CONTROL_POOLED
    reps = load(REPS)["sd_of_pooled_overall"] if REPS.exists() else None
    doc = {"axis": axis,
           "written_at_utc": v5.now_utc(),
           "command": f".venv/bin/python -m srcontrol.perturb_e_axis_summary --axis {axis}",
           "rule": __doc__,
           "ladder": v5.rel(adir / "ladder.json"),
           "admissible_range": ladder["admissible_range"],
           "range_limit_level": ladder["range_limit_level"],
           "severity_convention": ladder["severity_convention"],
           "severity_order_most_to_least_severe": ladder["severity_order_most_to_least_severe"],
           "control": {"config_id": CONTROL_ID, "source": f"{v5.rel(CONTROL_SUMMARY)} row {CONTROL_ID}",
                       "per_sample": crow["v5lex"]["per_sample"], "pooled": cp,
                       "fraction": crow["v5lex"]["fraction"], "classes": crow["v5lex"]["classes"],
                       "rows_per_equation": crow["rows_per_equation"],
                       "draws_failures_replicates": crow["draws_failures_replicates"],
                       "target_error_structure": crow.get("target_error_structure"),
                       "loss": 1 - cp["overall"] / DENOM},
           "control_replicate_sd": reps,
           "control_replicate_source": v5.rel(REPS) if REPS.exists() else None,
           "control_replicate_note": "reported beside; decides nothing",
           "levels": rows, "decision": dec, "comparison_level_check": c9,
           "reported_level": dec["reported_level"], "comparison_level": dec["comparison_level"],
           "branch": dec["branch"], "max_loss": dec["max_loss_measured"],
           "comparison_loss": dec["loss_comparison_level"],
           "metrics": {k: dec[k] for k in ("complete", "max_loss_measured", "loss_comparison_level")},
           "data_provenance": data_provenance, "script_sha256": current_sha256()}
    v5.write_json(adir / "summary.json", doc)
    text = md(doc)
    (adir / "summary.md").write_text(text)
    print(f"{axis}: reported {dec['reported_level']} comparison {dec['comparison_level']} "
          f"branch {dec['branch']} complete {dec['complete']} max_loss_measured "
          f"{dec['max_loss_measured']} loss_comparison_level {dec['loss_comparison_level']} "
          f"comparison-level check admits_milder {c9.get('admits_milder_level')}", flush=True)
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
