"""perturb-e: ladder declarations for the six axes relative to fd8-m201.

    .venv/bin/python -m srcontrol.perturb_e_ladders

Writes runs/perturb-e/axes/<axis>/ladder.json and ladder.md for n, p, m, noise, window and
estimator. The level values in LADDERS were chosen from the data-only pilots
(runs/perturb-e/axes/<axis>/pilot/pilot.json); BASIS states the reason per axis. Refuses for an
axis whose directory holds anything besides pilot/, or whose ladder.json exists. No
deposited_rhs, target error e, L_dep, threshold, recovery count or score is read.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

import srcontrol.perturb_d_v5lex as v5
from srcontrol.recovery import REPO_ROOT

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

AXES_ROOT = REPO_ROOT / "runs" / "perturb-e" / "axes"
THIS_FILE = "srcontrol/perturb_e_ladders.py"
UNITS_PER_LEVEL = 12

# mildest to most severe; the last value is the range limit
LADDERS = {
    "n": [15, 10, 6, 4, 3, 2, 1],
    "p": [2.0, 4.0, 8.0, 16.0, 32.0, 128.0, 500.0],
    "m": [101, 51, 41, 26, 21, 11, 9],
    "noise": [2.0 ** -14, 2.0 ** -12, 2.0 ** -10, 2.0 ** -9, 2.0 ** -8, 2.0 ** -7, 2.0 ** -5,
              2.0 ** -1],
    "window": [2.0, 4.0, 8.0, 16.0, 32.0, 62.5, 250.0, 1000.0],
    "estimator": [2, 3, 4, 6, 8, 12, 16, 25],
}
CONTROL_VALUE = {"n": 20, "p": 1.0, "m": 201, "noise": 0.0, "window": 1.0, "estimator": 1}
ADMISSIBLE = {
    "n": "N in [1, 20]",
    "p": "d in [1, 500], P = 25/d",
    "m": "M >= M_min = 9 with (M - 1) | 200: M in {9, 11, 21, 26, 41, 51, 101}",
    "noise": "sigma in (0, 0.5]",
    "window": "d in [1, 1000], window [0, stop/d]",
    "estimator": "q in [2, q_max], q_max = 25 (8 q <= 200)",
}
AXIS_RULE = {
    "n": "first N of the control's 20 replicates of each control sample; target per replicate as at "
         "the control; rows t_2..t_200",
    "p": "control draws scaled by 1/d (P = 25/d), integrated on numpy.linspace(0, stop, 1601), "
         "sampled at grid indices 0, 8, ..., 1600; order-8 target on the 201 times; rows t_2..t_200",
    "m": "M uniform times forming an exact subset of the control's 201 times ((M - 1) | 200); "
         "order-8 target on the level's own M times; rows t_2..t_(M-1)",
    "noise": "each state value x -> x(1 + sigma e), e ~ N(0, 1) per value, one seeded realization per "
             "sample; target re-estimated from the noisy states by the order-8 operator",
    "window": "201 uniform times on [0, stop/d]; control kept draws integrated on "
              "numpy.linspace(0, stop/d, 1601) and sampled every 8th time; order-8 target on the "
              "level's own 201 times; rows t_2..t_200",
    "estimator": "order-8 9-point stencil of sample times spaced q h_c on the control's 201 times, "
                 "centered on t_k where it fits, otherwise shifted inside; Fornberg weights at t_k; "
                 "rows t_2..t_200",
}
BASIS = {
    "n": "Range limit N = 1. Levels step the median degree-2 design sigma_min ratio to the control "
         "through 0.972 (N15), 0.921 (N10), 0.850 (N6), 0.755 (N4), 0.637 (N3), 0.365 (N2), 0.0112 "
         "(N1). N8 (0.923) and N12 (0.959) are within 0.04 of a declared neighbour; N5 (0.805) lies "
         "between N6 and N4. Rank-deficient (sample, model) designs: 3 at N1 and N2, 0 otherwise. "
         "Target delta is 0 at every N (the target is formed per replicate).",
    "p": "Range limit d = 500. Median excursion ratio to the control is 0.975 to 0.982 at every d; "
         "the median design sigma_min ratio falls 0.554 (d2), 0.341 (d4), 0.229 (d8), 0.137 (d16), "
         "0.0974 (d32), 0.0624 (d128), 0.0456 (d500). d64 (0.0826) and d256 (0.0512) are within a "
         "factor 1.2 of a declared neighbour. 0 integration failures at every d.",
    "m": "Every admissible value is a level (7 values; M = 3, 5, 6 are undefined for the 9-point "
         "stencil). Median delta 2.89e-4 (M101), 7.22e-3 (M51), 0.0127 (M41), 0.0565 (M26), 0.193 "
         "(M21), 0.904 (M11), 1.49 (M9); rows per equation 1980 to 140. M101 is the mildest "
         "admissible level and has no comparison level.",
    "noise": "Range limit sigma = 0.5. Median delta is linear in sigma (about 114 sigma). Levels at "
             "2^-14, 2^-12, 2^-10 (delta 0.00694, 0.0278, 0.111), then one per factor 2 through 2^-7 "
             "(0.222, 0.444, 0.888), where the median pair's delta approaches 1, then 2^-5 (3.55) "
             "and the limit 2^-1 (56.8). Values below 2^-14 were not piloted.",
    "window": "Range limit d = 1000 (window stop/1000). Median excursion ratio to the control 1.02 "
              "(d2), 1.00 (d4), 0.912 (d8), 0.456 (d16), 0.351 (d32), 0.180 (d62.5), 0.0525 (d250), "
              "0.0177 (d1000); d125 (0.086) and d500 (0.0293) lie between declared neighbours. "
              "BIOMD0000000292's control-rejected draws are the same at every d; 0 failures at the "
              "level.",
    "estimator": "Range limit q = 25. Median delta 6.48e-4 (q2), 5.89e-3 (q3), 0.0226 (q4), 0.0523 "
                 "(q6), 0.0954 (q8), 0.194 (q12), 0.511 (q16), 0.936 (q25); q5 (0.0373), q10 "
                 "(0.122) and q20 (0.725) lie between declared neighbours within a factor 1.5.",
}
INTEGRATING = ("p", "window")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(v) -> str:
    return f"{v:g}"


def level_name(axis: str, v) -> str:
    if axis in INTEGRATING:
        return f"d{fmt(v)}"
    return {"n": f"n{int(v)}", "m": f"m{int(v)}", "noise": f"sigma{float(v):.6g}",
            "estimator": f"q{int(v)}"}[axis]


def rows(axis: str, v) -> int:
    return {"n": 199 * int(v), "m": 20 * (int(v) - 2)}.get(axis, 3980)


def command(axis: str, v) -> str:
    if axis in INTEGRATING:
        return (f".venv/bin/python -m srcontrol.perturb_e_axes_int generate --axis {axis} "
                f"--d {fmt(v)} --level {level_name(axis, v)}")
    val = repr(float(v)) if axis == "noise" else str(int(v))
    return f".venv/bin/python -m srcontrol.perturb_e_axes write --axis {axis} --value {val}"


def pilot_stats(axis: str, pilot: dict) -> dict:
    """value -> data-only statistics from pilot.json."""
    out = {}
    if axis in INTEGRATING:
        for key, s in pilot["summary"].items():
            d = float(key[1:])
            out[d] = {"rows_per_equation": s["rows_per_equation"]["median"],
                      "excursion_ratio_median": s["excursion_ratio_to_control"]["median"],
                      "excursion_ratio_q25": s["excursion_ratio_to_control"]["q25"],
                      "sigma_min_ratio_median": s["design_sigma_min_ratio_to_control"]["median"],
                      "sigma_min_ratio_min": s["design_sigma_min_ratio_to_control"]["min"],
                      "condition_number_median": s["design_condition_number"]["median"],
                      "rank_deficient": len(s["design_rank_deficient"]),
                      "draws": s["draws"], "failures": s["failures"],
                      "failures_integrated_at_level": s["failures_integrated_at_level"],
                      "shortfall_total": s["shortfall_total"], "cap_reached": s["cap_reached"]}
        return out
    for c in pilot["candidates"]:
        if not c.get("defined"):
            out[c["value"]] = {"defined": False}
            continue
        s = c["summary"]
        de = s["design"]["deg2"]
        out[c["value"]] = {"defined": True, "rows_per_equation": s["rows_per_equation"][0],
                           "delta_median": s["delta"]["median"], "delta_q1": s["delta"]["q1"],
                           "delta_q3": s["delta"]["q3"], "delta_max": s["delta"]["max"],
                           "delta_count_le": s["delta_count_le"],
                           "sigma_min_ratio_median": de["sigma_min_ratio_to_control"]["median"],
                           "sigma_min_ratio_min": de["sigma_min_ratio_to_control"]["min"],
                           "condition_number_median": de["cond"]["median"],
                           "rank_deficient": de["rank_deficient_pairs"]}
    return out


def table_row(v, st: dict, level: bool, axis: str) -> str:
    mark = "yes" if level else ""
    if axis in INTEGRATING:
        return (f"| {fmt(v)} | {mark} | {st['rows_per_equation']:g} | "
                f"{st['excursion_ratio_median']:.3g} | {st['sigma_min_ratio_median']:.3g}, "
                f"{st['sigma_min_ratio_min']:.3g} | {st['condition_number_median']:.3g} | "
                f"{st['rank_deficient']} | {st['draws']}/{st['failures']} |")
    if not st.get("defined"):
        return f"| {v:g} | | undefined | | | | | |"
    le = st["delta_count_le"]
    return (f"| {v:g} | {mark} | {st['rows_per_equation']} | {st['delta_median']:.3g} "
            f"[{st['delta_q1']:.3g}, {st['delta_q3']:.3g}], {st['delta_max']:.3g} | "
            f"{le['0.001']} / {le['0.01']} / {le['0.1']} / {le['1']} | "
            f"{st['sigma_min_ratio_median']:.3g}, {st['sigma_min_ratio_min']:.3g} | "
            f"{st['condition_number_median']:.3g} | {st['rank_deficient']} |")


def declare(axis: str, rec1: dict) -> dict:
    adir = AXES_ROOT / axis
    present = sorted(p.name for p in adir.iterdir())
    if present != ["pilot"]:
        raise SystemExit(f"{axis}: directory holds {present}; expected only pilot/")
    pilot_path = adir / "pilot" / "pilot.json"
    pilot = json.loads(pilot_path.read_text())
    stats = pilot_stats(axis, pilot)
    values = LADDERS[axis]
    if not 4 <= len(values) <= 8:
        raise SystemExit(f"{axis}: {len(values)} levels")
    for v in values:
        if v not in stats or stats[v].get("defined") is False:
            raise SystemExit(f"{axis}: value {v} not formed by the pilot")
    n = len(values)
    levels = [{"level_name": level_name(axis, v), "value": v, "severity": n - i,
               "range_limit": i == n - 1, "rows_per_equation": rows(axis, v),
               "generation_command": command(axis, v), "pilot_statistics": stats[v]}
              for i, v in enumerate(values)]
    for lv in levels:
        if lv["rows_per_equation"] != stats[lv["value"]]["rows_per_equation"]:
            raise SystemExit(f"{axis} {lv['level_name']}: rows disagree with the pilot")
    module = "srcontrol/perturb_e_axes_int.py" if axis in INTEGRATING else "srcontrol/perturb_e_axes.py"
    doc = {
        "axis": axis, "declared_at": now_utc(),
        "control": "fd8-m201 (runs/perturb-e/control/adopted.json)",
        "control_value": CONTROL_VALUE[axis], "admissible_range": ADMISSIBLE[axis],
        "range_limit_value": values[-1], "range_limit_level": level_name(axis, values[-1]),
        "n_levels": n, "levels": levels,
        "severity_order_most_to_least_severe": [lv["level_name"] for lv in reversed(levels)],
        "severity_convention": "1 is the most severe; the control is the zero-severity reference "
                               "and not a level",
        "axis_rule": AXIS_RULE[axis], "generation_module": module,
        "basis": BASIS[axis],
        "values_not_taken": [v for v in stats if v not in values],
        "comparison_level_check": (f"every declared level except {levels[0]['level_name']} has a "
                                   "next milder measured level; "
                                   f"{levels[0]['level_name']} has none"),
        "data_only": "no deposited_rhs, target error e, L_dep, threshold, recovery count or "
                     "score read in choosing this ladder; basis is pilot.json (data-only)",
        "directory_state_at_declaration": present,
        "sources": {"pilot": v5.rel(pilot_path), "pilot_sha256": sha(pilot_path)},
        "data_provenance": rec1,
        "declaration_script": {THIS_FILE: sha(REPO_ROOT / THIS_FILE)},
        "fit_budget": {"units_per_level": UNITS_PER_LEVEL, "levels": n,
                       "units": UNITS_PER_LEVEL * n,
                       "rule": "3 samples (root seeds 80007-80009) x 4 restarts, random_state j + 10r"},
    }
    (adir / "ladder.json").write_text(json.dumps(doc, indent=1) + "\n")
    head = ("| value | level | rows/eq | excursion ratio median | sigma_min ratio median, min | "
            "cond median | rank-def | draws/failures |\n|---|---|---|---|---|---|---|---|"
            if axis in INTEGRATING else
            "| value | level | rows/eq | delta median [q1, q3], max | delta <= 1e-3 / 1e-2 / 1e-1 / "
            "1 | sigma_min ratio median, min | cond median | rank-def |\n"
            "|---|---|---|---|---|---|---|---|")
    md = [f"# Axis {axis} ladder declaration", "",
          f"Declared {doc['declared_at']}, before any level directory "
          f"of `runs/perturb-e/axes/{axis}/` exists (present: {', '.join(present)}). Decided from "
          f"the data-only pilot `{doc['sources']['pilot']}` (sha256 "
          f"`{doc['sources']['pilot_sha256']}`). Machine-readable form "
          "`ladder.json` beside this file.", "",
          "No deposited_rhs, target error e, L_dep, threshold, recovery count or score was "
          "read.", "",
          f"Data provenance: manifest_hash `{rec1['manifest_hash']}` (exit "
          f"{rec1['verify_manifest_exit_code']}); runs/perturb-c/models/ "
          f"`{rec1['models_manifest_hash']}` (exit {rec1['models_manifest_verify_exit_code']}). "
          f"Generation module `{module}`.", "",
          "## Axis and admissible range", "", f"{AXIS_RULE[axis]}.", "",
          f"Admissible range: {ADMISSIBLE[axis]}. Control value {CONTROL_VALUE[axis]} (not a "
          f"level). Range limit {fmt(values[-1])}, level `{doc['range_limit_level']}`.", "",
          f"## The ladder ({n} levels; severity 1 is the most severe)", "",
          "| level | value | severity | range limit | rows per equation |", "|---|---|---|---|---|"]
    md += [f"| {lv['level_name']} | {lv['value']:g} | {lv['severity']} | "
           f"{'yes' if lv['range_limit'] else 'no'} | {lv['rows_per_equation']} |" for lv in levels]
    md += ["", "## Basis (data-only pilot)", "", BASIS[axis], "",
           "Pilot statistics at every pilot value:", "", head]
    md += [table_row(v, st, v in values, axis) for v, st in stats.items()]
    md += ["", "## Comparison-level check", "", doc["comparison_level_check"] + ".",
           "", "## Generation", ""]
    md += [f"- `{lv['generation_command']}`" for lv in levels]
    md += ["", f"Fit budget: {UNITS_PER_LEVEL} units per level, {n} levels, "
               f"{UNITS_PER_LEVEL * n} units.", ""]
    (adir / "ladder.md").write_text("\n".join(md))
    return {"axis": axis, "levels": [lv["level_name"] for lv in levels], "units": UNITS_PER_LEVEL * n}


def main() -> int:
    rec1 = v5.data_provenance()
    for axis in LADDERS:
        if (AXES_ROOT / axis / "ladder.json").exists():
            raise SystemExit(f"{axis}: ladder.json exists")
    out = [declare(axis, rec1) for axis in LADDERS]
    for o in out:
        print(f"{o['axis']:9s} {len(o['levels'])} levels {o['levels']} ({o['units']} units)")
    print(f"total {sum(len(o['levels']) for o in out)} levels, {sum(o['units'] for o in out)} units")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
