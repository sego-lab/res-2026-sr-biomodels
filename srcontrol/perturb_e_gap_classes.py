"""perturb-e: V5lex outcome classes of the lost pairs at the reported and comparison
levels of the six axes n, p, m, noise, window, estimator.

    .venv/bin/python -m srcontrol.perturb_e_gap_classes write

Port of srcontrol/perturb_d_gap_classes.py to perturb-e. Reads only stored outputs; runs no fit,
no refit and no rescoring, and imports neither pysr nor roadrunner (asserted).
srcontrol.gap_report is imported (through srcontrol.perturb_d_v5lex) but not run. No threshold,
verdict or reported level is changed.

Inputs
  runs/perturb-e/control/v5lex/m201/pairs.jsonl rows with config_id fd8-m201 (the adopted
  control; 111 pairs, 97 with verdict true).
  runs/perturb-e/axes/<axis>/summary.json for axis in {n, p, m, noise, window, estimator}:
  reported_level, comparison_level (read, not recomputed) and levels[<level>].v5lex_summary; the
  level's pair file is pairs.jsonl beside that summary (written by
  srcontrol.perturb_e_level_score). A null comparison_level puts the axis in scope at its
  reported level alone; the absence is stated in the output.

Lost pair
  a (pool, model_id, variable) with verdict true in the control rows and verdict false at the
  level. Each lost pair is checked against the level summary's equations_lost (same set, same
  class).

Field mapping (perturb_d_gap_classes -> perturb-e level pair record)
  branch -> selected.branch (perturb_e_level_score keeps the branch inside 'selected' only; the
  value is the same select_floor branch). Every other field read here has the same name in the
  perturb-e records: L_star, k_star, floor_v5lex, deposited_skeleton, selected_skeleton,
  selected_n_params, selected_node_count, selected_L_over_L_star, selected (L, without, with,
  output_skeleton, n_truncated), deposited_skeleton_among_candidates,
  deposited_skeleton_L_over_L_star, d_witness (skeleton, n_params, node_count, L, L_over_L_star),
  class. L_dep and tau_C are copied beside.

Deciding quantities per lost pair, copied from the level's pair record
  L_star, k_star, floor_v5lex = (1 + 1e-3) L_star, the deposited skeleton s*, the selected
  skeleton with n_params, node count, L / L_star and selection branch, the output skeleton after
  truncation, whether s* is among the candidates and its refitted L / L_star, the D witness
  (skeleton, n_params, node count, L / L_star) where recorded, and the class recorded by
  srcontrol.perturb_d_v5lex.outcome_class.

Class conditions (docs/methods.md (V5lex outcome classes), tau = 1e-3), each evaluated on
the recorded quantities and independently of outcome_class's order (R, O, D, F, S); values true,
false or null (not evaluable), each with a basis code (basis_codes in the output):
  D  a skeleton s != s* among the candidates with n_params(s) < k*, or n_params(s) = k* and
     refitted L(s) below L(s*), and L(s) <= (1 + tau) L_star. When s* is not among the
     candidates L(s*) is taken as +inf (as outcome_class does). Reading 'section7' (primary,
     the wording above). Reading 'v5lex_ties' (beside): at n_params(s) = k* the order is node
     count, then L, as outcome_class implements it.
  S  s* not among the candidates and D false.
  F  s* among the candidates, L(s*) / L_star > 1 + tau, and D false.
  O  selected skeleton before the output step equal to s*, output skeleton different from s*.
  Only the D witness of lowest key and the selected skeleton are recorded per pair, not every
  candidate. D is decided from them and from the selection rule (select_floor on lex_front: the
  lowest (n_params, node count) key whose refitted L is at or below the floor; lex_front keeps
  the lowest L per key and drops a key only when a lower key has lower L; no floor row gives
  branch pysr_best_fallback). Where that does not decide D the value is null and the basis says
  why. Beside the conditions, S_core (s* not among the candidates) and F_core (s* among the
  candidates with L(s*) / L_star > 1 + tau) are recorded without the 'D false' clause; they
  are not section-7 conditions and enter no count of unclassified or multiply classified pairs.

Quantities in the output
  Complete: true when the output carries, for every axis at its reported level and at its
  comparison level (or, where the comparison level is null, at the reported level with the
  absence stated), the lost-pair count, the count per recorded class per kinetic class, and for
  every lost pair the deciding quantities (class D: the witness skeleton, its n_params and
  L / L_star).
  Ambiguous count: number of lost pairs over the in-scope levels whose class is missing or
  unclassified, or whose conditions (reading 'section7') hold for two or more classes. Beside it:
  the number of lost pairs with at least one condition not evaluable, the number whose membership
  in that count is undetermined (fewer than 2 conditions true, at least 2 true or not evaluable),
  and the same counts under reading 'v5lex_ties'.

write      data provenance (srcontrol.perturb_d_v5lex.data_provenance: data/verify_manifest.py;
           runs/perturb-c/models/ manifest); reads the inputs; writes
           runs/perturb-e/axes/gap/class_counts.json and class_counts.md.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import srcontrol.perturb_d_v5lex as v5
from srcontrol.recovery import REPO_ROOT

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_e_gap_classes.py"
SCRIPT_FILES = {
    THIS_FILE: "class table (this file)",
    "srcontrol/__init__.py": "package",
    "srcontrol/perturb_d_v5lex.py": ("data_provenance, now_utc, write_json, rel, TAU (imported "
                                     "unchanged)"),
    "srcontrol/gap_report.py": "imported by perturb_d_v5lex; not run",
    "srcontrol/identifiability.py": "imported by gap_report",
    "srcontrol/perturb_c_models_pin.py": "verify (data provenance, via perturb_d_v5lex.data_provenance)",
    "srcontrol/pool.py": "imported by perturb_d_v5lex",
    "srcontrol/pooled_score.py": "verify_manifest (data provenance, via perturb_d_v5lex.data_provenance)",
    "srcontrol/recovery.py": "REPO_ROOT",
    "srcontrol/score.py": "imported by perturb_d_v5lex",
}
OUT_DIR = REPO_ROOT / "runs" / "perturb-e" / "axes" / "gap"
OUT_JSON = OUT_DIR / "class_counts.json"
OUT_MD = OUT_DIR / "class_counts.md"
CONTROL_PAIRS = REPO_ROOT / "runs" / "perturb-e" / "control" / "v5lex" / "m201" / "pairs.jsonl"
CONTROL_ID = "fd8-m201"
N_PAIRS = 111
N_CONTROL_TRUE = 97
AXES = ("n", "p", "m", "noise", "window", "estimator")
KINETIC = ("mass_action", "saturating")
CLASSES = ("D", "S", "F", "O", "R", "unclassified", "missing")
CONDS = ("D", "S", "F", "O")
READINGS = ("section7", "v5lex_ties")
TAU = v5.TAU
BOUNDARY_RTOL = 1e-12
FIELD_MAP = {
    "branch": "selected.branch",
    "all other fields": "same name in the perturb-e level pair record "
                        "(srcontrol/perturb_e_level_score.py pair_row)",
}
NO_COMPARISON = ("no comparison level: the reported level is the mildest measured level of the "
                 "axis; the axis is in scope at its reported level alone")

BASIS = {
    "D7-dw": "the recorded D witness is not s*, has L <= floor and has n_params < k*, or "
             "n_params = k* and L below L(s*) (L(s*) = +inf when s* is not among the candidates)",
    "D7-sel": "the selected skeleton is not s*, has L <= floor and has n_params < k*, or "
              "n_params = k* and L below L(s*) (L(s*) = +inf when s* is not among the candidates)",
    "D-no-floor": "branch pysr_best_fallback: no front row has L <= floor, hence no candidate has "
                  "L <= floor (lex_front drops a key only when a lower key has lower L)",
    "D-sel-above-k": "branch floor and selected n_params > k*: the selected is the lowest "
                     "(n_params, node count) key with L <= floor, hence no candidate with "
                     "n_params <= k* has L <= floor",
    "D7-NE-equal-k": "not evaluable: branch floor, selected n_params = k*, and neither recorded "
                     "skeleton satisfies D; a candidate with n_params = k*, a node count above the "
                     "selected's and L below L(s*) is not recorded and cannot be excluded",
    "D7-NE-tie": "not evaluable: a recorded skeleton's L / L_star equals L(s*) / L_star at float "
                 "precision",
    "D-NE-nosel": "not evaluable: no selection recorded",
    "D-NE-inconsistent": "not evaluable: recorded quantities inconsistent with the selection rule",
    "DL-classifier-none": "selected.without false, so outcome_class evaluated D over every "
                          "candidate (D precedes F and S); d_witness null",
    "DL-classifier-witness": "selected.without false and d_witness recorded by outcome_class; "
                             "recorded parts checked: not s*, L <= floor, n_params <= k*",
    "DL-sstar-selected": "branch floor and selected skeleton = s*: a candidate with a lower "
                         "(n_params, node count) key and L <= floor would have been selected, and "
                         "one with the same key and lower L would have replaced s* in the front",
    "DL-NE": "not evaluable: selected.without true, so outcome_class recorded no D witness, and "
             "the selection rule does not decide D",
    "DL-NE-witness-inconsistent": "not evaluable: the recorded d_witness fails a recorded part "
                                  "of the condition",
    "O-sel-ne": "selected skeleton differs from s*",
    "O-sel-eq-out-ne": "selected skeleton equals s*, output skeleton differs",
    "O-sel-eq-out-eq": "selected skeleton and output skeleton equal s*",
    "O-nosel": "no selection recorded",
    "O-NE-noout": "not evaluable: selected skeleton equals s*, output skeleton not recorded",
    "F-ratio-NE": "not evaluable: L(s*) / L_star within 1e-12 relative of 1 + tau",
}


# ---------------------------------------------------------------------------------------------
# Script sha256
# ---------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_sha256() -> dict:
    return {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}


def imported_srcontrol_files() -> set[str]:
    out = set()
    for name, mod in list(sys.modules.items()):
        if name == "srcontrol" or name.startswith("srcontrol."):
            f = getattr(mod, "__file__", None)
            if f:
                out.add(str(Path(f).resolve().relative_to(REPO_ROOT)))
    if __name__ == "__main__":
        out.add(THIS_FILE)
    return out


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------


def pair_key(r: dict) -> tuple[str, str, str]:
    return r["pool"], r["model_id"], r["variable"]


def branch_of(r: dict):
    """perturb-e records carry the select_floor branch as selected.branch (FIELD_MAP)."""
    return (r.get("selected") or {}).get("branch")


def control_rows() -> dict:
    rows = [r for r in map(json.loads, open(CONTROL_PAIRS)) if r["config_id"] == CONTROL_ID]
    ctrl = {pair_key(r): r for r in rows}
    n_true = sum(bool(r["verdict"]) for r in rows)
    if len(rows) != N_PAIRS or len(ctrl) != N_PAIRS or n_true != N_CONTROL_TRUE:
        raise SystemExit(f"control rows {len(rows)} (distinct {len(ctrl)}), verdict true {n_true}; "
                         f"expected {N_PAIRS} and {N_CONTROL_TRUE}")
    return ctrl


def axis_levels() -> tuple[list[dict], dict]:
    """Reported and comparison levels as recorded in each axis summary (read, not recomputed)."""
    out, absent = [], {}
    for axis in AXES:
        spath = REPO_ROOT / "runs" / "perturb-e" / "axes" / axis / "summary.json"
        s = json.loads(spath.read_text())
        rep, comp = s.get("reported_level"), s.get("comparison_level")
        if rep is None:
            raise SystemExit(f"{v5.rel(spath)}: reported_level null")
        roles = [("reported", rep)]
        if comp is None:
            absent[axis] = NO_COMPARISON
        else:
            roles.append(("comparison", comp))
        for role, level in roles:
            lsum = REPO_ROOT / s["levels"][level]["v5lex_summary"]
            out.append({"axis": axis, "level": level, "role": role,
                        "axis_summary": v5.rel(spath), "level_summary": v5.rel(lsum),
                        "pairs_file": v5.rel(lsum.parent / "pairs.jsonl")})
    return out, absent


# ---------------------------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------------------------


def _and(*vals):
    if any(v is False for v in vals):
        return False
    if all(v is True for v in vals):
        return True
    return None


def _not(v):
    return None if v is None else not v


def _lt_ratio(a: float, b: float | None):
    """a < b on recorded L / L_star ratios (same L_star); None on equality; b None is +inf."""
    if b is None:
        return True
    if a == b:
        return None
    return a < b


def known_skeletons(r: dict) -> list[dict]:
    out = []
    w = r.get("d_witness")
    if w:
        out.append({"source": "d_witness", "skeleton": w["skeleton"], "n_params": w["n_params"],
                    "node_count": w.get("node_count"), "L": w["L"],
                    "ratio": w["L_over_L_star"]})
    sel = r.get("selected") or {}
    if r.get("selected_skeleton") is not None and sel.get("L") is not None:
        out.append({"source": "selected", "skeleton": r["selected_skeleton"],
                    "n_params": r["selected_n_params"], "node_count": r.get("selected_node_count"),
                    "L": sel["L"], "ratio": r["selected_L_over_L_star"]})
    return out


def d_section7(r: dict) -> tuple[bool | None, str]:
    s_star, k, floor = r["deposited_skeleton"], r["k_star"], r["floor_v5lex"]
    r_star = r["deposited_skeleton_L_over_L_star"] if r["deposited_skeleton_among_candidates"] \
        else None
    tie = False
    for c in known_skeletons(r):
        if c["skeleton"] == s_star or not (c["L"] <= floor):
            continue
        if c["n_params"] < k:
            return True, "D7-dw" if c["source"] == "d_witness" else "D7-sel"
        if c["n_params"] == k:
            lt = _lt_ratio(c["ratio"], r_star)
            if lt:
                return True, "D7-dw" if c["source"] == "d_witness" else "D7-sel"
            if lt is None:
                tie = True
    if tie:
        return None, "D7-NE-tie"
    branch = branch_of(r)
    if r.get("selected_skeleton") is None or branch is None:
        return None, "D-NE-nosel"
    if branch == "pysr_best_fallback":
        return False, "D-no-floor"
    if branch == "floor":
        if not (r["selected"]["L"] <= floor):
            return None, "D-NE-inconsistent"
        if r["selected_n_params"] > k:
            return False, "D-sel-above-k"
        if r["selected_n_params"] == k:
            return None, "D7-NE-equal-k"
    return None, "D-NE-inconsistent"


def d_v5lex_ties(r: dict) -> tuple[bool | None, str]:
    s_star, k, floor = r["deposited_skeleton"], r["k_star"], r["floor_v5lex"]
    sel = r.get("selected") or {}
    branch = branch_of(r)
    if r.get("selected_skeleton") is None or branch is None:
        return None, "D-NE-nosel"
    if not sel.get("without"):
        w = r.get("d_witness")
        if w is None:
            return False, "DL-classifier-none"
        if w["skeleton"] != s_star and w["L"] <= floor and w["n_params"] <= k:
            return True, "DL-classifier-witness"
        return None, "DL-NE-witness-inconsistent"
    if branch == "pysr_best_fallback":
        return False, "D-no-floor"
    if branch == "floor" and r["selected_skeleton"] == s_star:
        return False, "DL-sstar-selected"
    return None, "DL-NE"


def o_condition(r: dict) -> tuple[bool | None, str]:
    s_star = r["deposited_skeleton"]
    if r.get("selected_skeleton") is None:
        return False, "O-nosel"
    if r["selected_skeleton"] != s_star:
        return False, "O-sel-ne"
    out = (r.get("selected") or {}).get("output_skeleton")
    if out is None:
        return None, "O-NE-noout"
    return (True, "O-sel-eq-out-ne") if out != s_star else (False, "O-sel-eq-out-eq")


def f_ratio_above(r: dict) -> tuple[bool | None, str | None]:
    if not r["deposited_skeleton_among_candidates"]:
        return False, None
    x = r["deposited_skeleton_L_over_L_star"]
    if x is None:
        return None, "F-ratio-NE"
    if abs(x - (1 + TAU)) <= BOUNDARY_RTOL * (1 + TAU):
        return None, "F-ratio-NE"
    return x > 1 + TAU, None


def conditions(r: dict) -> dict:
    present = bool(r["deposited_skeleton_among_candidates"])
    above, f_basis = f_ratio_above(r)
    o_val, o_basis = o_condition(r)
    out = {}
    for reading, dfun in (("section7", d_section7), ("v5lex_ties", d_v5lex_ties)):
        d_val, d_basis = dfun(r)
        vals = {"D": d_val, "S": _and(not present, _not(d_val)),
                "F": _and(present, above, _not(d_val)), "O": o_val}
        n_true = sum(v is True for v in vals.values())
        n_ne = sum(v is None for v in vals.values())
        cls = r.get("class")
        missing = cls is None or cls == "unclassified"
        if missing or n_true >= 2:
            ambiguous = "counted"
        elif n_true + n_ne <= 1:
            ambiguous = "not counted"
        else:
            ambiguous = "undetermined"
        out[reading] = {
            **vals,
            "basis": {"D": d_basis, "S": "s* among candidates: " + str(present).lower(),
                      "F": f_basis or ("L(s*) / L_star compared with 1 + tau" if present
                                       else "s* not among candidates"),
                      "O": o_basis},
            "n_true": n_true, "n_not_evaluable": n_ne,
            "recorded_class_condition": vals.get(cls) if cls in CONDS else None,
            "ambiguous": ambiguous}
    out["core_without_D_clause"] = {"S_core": not present, "F_core": _and(present, above)}
    return out


# ---------------------------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------------------------


def lost_pair_record(r: dict) -> dict:
    sel = r.get("selected") or {}
    w = r.get("d_witness")
    return {
        "source": r["source"], "pool": r["pool"], "model_id": r["model_id"],
        "variable": r["variable"], "kinetic_class": r["kinetic_class"],
        "class": r.get("class"),
        "L_star": r["L_star"], "k_star": r["k_star"], "floor_v5lex": r["floor_v5lex"],
        "L_dep": r.get("L_dep"), "tau_C": r.get("tau_C"),
        "deposited_skeleton": r["deposited_skeleton"],
        "selected_skeleton": r.get("selected_skeleton"),
        "selected_n_params": r.get("selected_n_params"),
        "selected_node_count": r.get("selected_node_count"),
        "selected_L_over_L_star": r.get("selected_L_over_L_star"),
        "branch": branch_of(r),
        "output_skeleton": sel.get("output_skeleton"), "n_truncated": sel.get("n_truncated"),
        "selected_without": sel.get("without"), "selected_with": sel.get("with"),
        "deposited_skeleton_among_candidates": r["deposited_skeleton_among_candidates"],
        "deposited_skeleton_L_over_L_star": r["deposited_skeleton_L_over_L_star"],
        "d_witness": None if w is None else {k: w.get(k) for k in ("skeleton", "n_params",
                                                                   "node_count", "L_over_L_star")},
        "conditions": conditions(r),
    }


def has_deciding_quantities(p: dict) -> bool:
    ok = (p["class"] is not None and p["L_star"] is not None and p["k_star"] is not None
          and p["selected_skeleton"] is not None and p["selected_n_params"] is not None
          and p["selected_L_over_L_star"] is not None
          and isinstance(p["deposited_skeleton_among_candidates"], bool)
          and ((p["deposited_skeleton_L_over_L_star"] is not None)
               == p["deposited_skeleton_among_candidates"]))
    if p["class"] == "D":
        w = p["d_witness"]
        ok = ok and w is not None and all(w.get(k) is not None for k in ("skeleton", "n_params",
                                                                            "L_over_L_star"))
    return ok


def class_counts(pairs: list[dict]) -> dict:
    out = {}
    for kc in KINETIC + ("overall",):
        sub = [p for p in pairs if kc == "overall" or p["kinetic_class"] == kc]
        c = {cl: 0 for cl in CLASSES}
        for p in sub:
            cl = p["class"]
            c[cl if cl in CLASSES else "missing"] += 1
        c["n"] = len(sub)
        out[kc] = c
    return out


def breakdown(pairs: list[dict]) -> dict:
    d = [p for p in pairs if p["class"] == "D"]
    s = [p for p in pairs if p["class"] == "S"]
    return {
        "D_witness_n_params_below_k_star": sum(p["d_witness"]["n_params"] < p["k_star"] for p in d),
        "D_witness_n_params_equal_k_star": sum(p["d_witness"]["n_params"] == p["k_star"] for p in d),
        "D_deposited_among_candidates": sum(p["deposited_skeleton_among_candidates"] for p in d),
        "S_branch_floor": sum(p["branch"] == "floor" for p in s),
        "S_branch_pysr_best_fallback": sum(p["branch"] == "pysr_best_fallback" for p in s),
    }


def level_block(lv: dict, ctrl: dict) -> dict:
    rows = [json.loads(x) for x in open(REPO_ROOT / lv["pairs_file"])]
    keys = [pair_key(r) for r in rows]
    if len(rows) != N_PAIRS or set(keys) != set(ctrl):
        raise SystemExit(f"{lv['pairs_file']}: {len(rows)} rows; pair set differs from control")
    lost = [r for r in rows if ctrl[pair_key(r)]["verdict"] and not r["verdict"]]
    pairs = [lost_pair_record(r) for r in lost]
    lsum = json.loads((REPO_ROOT / lv["level_summary"]).read_text())
    ref = {(e["pool"], e["model_id"], e["variable"]): e["class"] for e in lsum["equations_lost"]}
    ours = {pair_key(p): p["class"] for p in pairs}
    by_kc = {kc: sum(p["kinetic_class"] == kc for p in pairs) for kc in KINETIC}
    return {
        **lv,
        "n_lost": len(pairs), "n_lost_by_kinetic_class": by_kc,
        "class_counts": class_counts(pairs),
        "breakdown": breakdown(pairs),
        "check_equations_lost": {"level_summary_n_lost": lsum["n_lost"],
                                 "equal_set_and_class": ours == ref},
        "lost_pairs": pairs,
    }


def d_true_only_by_inf_convention(p: dict) -> bool:
    """Reading section7: D true, s* not among the candidates, and every recorded skeleton that
    satisfies D has n_params = k* and L >= L_star, so D rests on L(s*) = +inf."""
    if p["conditions"]["section7"]["D"] is not True or p["deposited_skeleton_among_candidates"]:
        return False
    rec = {"d_witness": p["d_witness"] and {**p["d_witness"], "L": p["d_witness"]["L_over_L_star"]
                                            * p["L_star"]},
           "selected": {"L": None if p["selected_L_over_L_star"] is None
                        else p["selected_L_over_L_star"] * p["L_star"]},
           "selected_skeleton": p["selected_skeleton"], "selected_n_params": p["selected_n_params"],
           "selected_node_count": p["selected_node_count"],
           "selected_L_over_L_star": p["selected_L_over_L_star"]}
    for c in known_skeletons(rec):
        if c["skeleton"] == p["deposited_skeleton"] or c["ratio"] > 1 + TAU:
            continue
        if c["n_params"] < p["k_star"] or (c["n_params"] == p["k_star"] and c["ratio"] < 1):
            return False
    return True


def condition_summary(levels: list[dict]) -> dict:
    allp = [(lv, p) for lv in levels for p in lv["lost_pairs"]]
    out = {}
    for reading in READINGS:
        cnt = {"counted": 0, "not counted": 0, "undetermined": 0}
        rec = {"true": 0, "false": 0, "not evaluable": 0, "class without condition": 0}
        ne_pairs, multi, none_true = [], [], 0
        for lv, p in allp:
            c = p["conditions"][reading]
            cnt[c["ambiguous"]] += 1
            rc = c["recorded_class_condition"]
            if p["class"] not in CONDS:
                rec["class without condition"] += 1
            else:
                rec["true" if rc is True else "false" if rc is False else "not evaluable"] += 1
            if c["n_true"] == 0:
                none_true += 1
            item = {"axis": lv["axis"], "level": lv["level"], "pool": p["pool"],
                    "model_id": p["model_id"], "variable": p["variable"],
                    "kinetic_class": p["kinetic_class"], "class": p["class"],
                    "conditions": {k: c[k] for k in CONDS},
                    "not_evaluable": [k for k in CONDS if c[k] is None],
                    "basis": {k: c["basis"][k] for k in CONDS if c[k] is None}}
            if c["n_not_evaluable"]:
                ne_pairs.append(item)
            if c["ambiguous"] == "counted":
                multi.append(item)
        out[reading] = {
            "ambiguous_count": cnt["counted"],
            "n_pairs_with_condition_not_evaluable": len(ne_pairs),
            "n_pairs_ambiguous_undetermined": cnt["undetermined"],
            "ambiguous_status_counts": cnt,
            "recorded_class_condition": rec,
            "n_pairs_no_condition_true": none_true,
            "pairs_counted": multi, "pairs_not_evaluable": ne_pairs,
        }
    out["section7"]["n_D_true_only_by_inf_convention"] = sum(
        1 for _, p in allp if d_true_only_by_inf_convention(p))
    core = {"D_and_S_core": 0, "D_and_F_core": 0, "O_and_F_core": 0}
    for _, p in allp:
        c = p["conditions"]
        d = c["section7"]["D"]
        if d and c["core_without_D_clause"]["S_core"]:
            core["D_and_S_core"] += 1
        if d and c["core_without_D_clause"]["F_core"]:
            core["D_and_F_core"] += 1
        if c["section7"]["O"] and c["core_without_D_clause"]["F_core"]:
            core["O_and_F_core"] += 1
    out["core_overlaps_beside"] = core
    return out


def complete_check(levels: list[dict], absent: dict) -> tuple[bool, dict]:
    per = {}
    for axis in AXES:
        roles = {lv["role"]: lv for lv in levels if lv["axis"] == axis}
        want = {"reported"} if axis in absent else {"reported", "comparison"}
        ok = set(roles) == want
        for lv in roles.values():
            ok = ok and isinstance(lv["n_lost"], int) and lv["n_lost"] == len(lv["lost_pairs"])
            ok = ok and all(kc in lv["class_counts"] and
                            all(cl in lv["class_counts"][kc] for cl in CONDS)
                            for kc in KINETIC)
            ok = ok and all(has_deciding_quantities(p) for p in lv["lost_pairs"])
            ok = ok and lv["check_equations_lost"]["equal_set_and_class"]
        per[axis] = ok
    n_expected = 2 * len(AXES) - len(absent)
    return all(per.values()) and len(levels) == n_expected, per


# ---------------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------------


def _g(x, digits: int) -> str:
    return "null" if x is None else f"{x:.{digits}g}"


def _kc(c: dict, cl: str) -> str:
    return f"{c['mass_action'][cl]} / {c['saturating'][cl]}"


def markdown(doc: dict) -> str:
    L = ["# V5lex outcome classes of lost pairs", "",
         f"Written {doc['written_at_utc']} by `{doc['command']}`. Lost pair: verdict true at the "
         f"control {CONTROL_ID} ({N_CONTROL_TRUE} pairs, `{doc['inputs']['control_pairs']}`) and "
         "false at the level. Classes are those recorded by "
         "`srcontrol.perturb_d_v5lex.outcome_class` in each level's `v5lex/pairs.jsonl` "
         "(written by `srcontrol.perturb_e_level_score`); nothing was refitted or rescored. "
         "Reported and comparison levels are read from each axis's `summary.json`.", "",
         f"Data provenance: data manifest_hash {doc['data_provenance']['manifest_hash']}; "
         f"runs/perturb-c/models manifest_hash {doc['data_provenance']['models_manifest_hash']}.", "",
         "## Counts per level (mass_action / saturating)", "",
         "| axis | level | role | lost | D | S | F | O | unclassified or missing | "
         "D witness n_params < k* / = k* | S floor / fallback |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for axis in AXES:
        for lv in (x for x in doc["levels"] if x["axis"] == axis):
            c, b = lv["class_counts"], lv["breakdown"]
            um = (f"{c['mass_action']['unclassified'] + c['mass_action']['missing']} / "
                  f"{c['saturating']['unclassified'] + c['saturating']['missing']}")
            L.append(f"| {lv['axis']} | {lv['level']} | {lv['role']} | "
                     f"{lv['n_lost']} ({lv['n_lost_by_kinetic_class']['mass_action']} / "
                     f"{lv['n_lost_by_kinetic_class']['saturating']}) | {_kc(c, 'D')} | "
                     f"{_kc(c, 'S')} | {_kc(c, 'F')} | {_kc(c, 'O')} | {um} | "
                     f"{b['D_witness_n_params_below_k_star']} / "
                     f"{b['D_witness_n_params_equal_k_star']} | "
                     f"{b['S_branch_floor']} / {b['S_branch_pysr_best_fallback']} |")
        if axis in doc["comparison_level_absent"]:
            L.append(f"| {axis} | none | comparison | "
                     f"{doc['comparison_level_absent'][axis]} | | | | | | | |")
    t = doc["totals"]
    absent_txt = ("All six axes have a comparison level." if not doc["comparison_level_absent"]
                  else "Axes without a comparison level: "
                  + ", ".join(sorted(doc["comparison_level_absent"])) + " (" + NO_COMPARISON + ").")
    L += ["", f"Total lost pairs over the {t['n_levels']} levels: {t['n_lost']}; recorded classes "
          + ", ".join(f"{k} {v}" for k, v in t["class_counts"]["overall"].items() if k != "n")
          + ". " + absent_txt, "",
          "## Completeness and ambiguous count", "",
          f"- Complete = {str(doc['complete']).lower()} (per axis: "
          + ", ".join(f"{a} {str(v).lower()}" for a, v in doc["complete_per_axis"].items()) + ").",
          f"- Ambiguous lost pairs = {doc['ambiguous_count']} (reading section7). Lost pairs with "
          f"at least one condition "
          f"not evaluable: {doc['conditions']['section7']['n_pairs_with_condition_not_evaluable']}; "
          f"pairs whose membership in that count is undetermined: "
          f"{doc['conditions']['section7']['n_pairs_ambiguous_undetermined']}.",
          f"- Beside, reading v5lex_ties: ambiguous {doc['conditions']['v5lex_ties']['ambiguous_count']}, "
          f"not evaluable {doc['conditions']['v5lex_ties']['n_pairs_with_condition_not_evaluable']}, "
          f"undetermined {doc['conditions']['v5lex_ties']['n_pairs_ambiguous_undetermined']}.", "",
          "## Condition checks", ""]
    for reading in READINGS:
        c = doc["conditions"][reading]
        L.append(f"- {reading}: ambiguous status counts {c['ambiguous_status_counts']}; recorded class "
                 f"condition {c['recorded_class_condition']}; pairs with no condition true "
                 f"{c['n_pairs_no_condition_true']}.")
    L.append(f"- Reading section7, D pairs whose D rests on L(s*) = +inf (s* not among the "
             f"candidates; every recorded qualifying skeleton has n_params = k* and L >= L_star): "
             f"{doc['conditions']['section7']['n_D_true_only_by_inf_convention']}.")
    L.append(f"- Beside (not section-7 conditions; the 'D false' clause of S and F omitted): "
             f"{doc['conditions']['core_overlaps_beside']}.")
    ne = doc["conditions"]["section7"]["pairs_not_evaluable"]
    if ne:
        L += ["", "### Pairs with a condition not evaluable (reading section7)", "",
              "| axis | level | pool | model | variable | class | D | S | F | O | basis | "
              "selected (n_params, L / L_star) | s* L / L_star |", "|---|" * 1 + "---|" * 12]
        idx = {(lv["axis"], lv["level"], p["pool"], p["model_id"], p["variable"]): p
               for lv in doc["levels"] for p in lv["lost_pairs"]}
        for it in ne:
            p = idx[(it["axis"], it["level"], it["pool"], it["model_id"], it["variable"])]
            cv = it["conditions"]
            fmt = lambda v: "null" if v is None else str(v).lower()
            L.append(f"| {it['axis']} | {it['level']} | {it['pool']} | {it['model_id']} | "
                     f"{it['variable']} | {it['class']} | {fmt(cv['D'])} | {fmt(cv['S'])} | "
                     f"{fmt(cv['F'])} | {fmt(cv['O'])} | {', '.join(it['basis'].values())} | "
                     f"`{p['selected_skeleton']}` ({p['selected_n_params']}, "
                     f"{_g(p['selected_L_over_L_star'], 7)}) | "
                     f"{_g(p['deposited_skeleton_L_over_L_star'], 16)} |")
    L += ["", "## Field mapping", ""] + [f"- `{k}`: {v}" for k, v in FIELD_MAP.items()]
    L += ["", "## Basis codes", ""] + [f"- `{k}`: {v}" for k, v in BASIS.items()]
    L += ["", "Per-pair deciding quantities and condition values are in `class_counts.json` "
          "(levels[].lost_pairs).", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def write() -> int:
    rec1 = v5.data_provenance()
    ctrl = control_rows()
    lvs, absent = axis_levels()
    levels = [level_block(lv, ctrl) for lv in lvs]
    complete_ok, per_axis = complete_check(levels, absent)
    conds = condition_summary(levels)
    allp = [p for lv in levels for p in lv["lost_pairs"]]
    totals = {"n_levels": len(levels), "n_lost": len(allp), "class_counts": class_counts(allp)}
    by_axis = {}
    for axis in AXES:
        by_axis[axis] = {}
        for lv in (x for x in levels if x["axis"] == axis):
            by_axis[axis][lv["role"]] = {"level": lv["level"], "n_lost": lv["n_lost"],
                                         "n_lost_by_kinetic_class": lv["n_lost_by_kinetic_class"],
                                         "class_counts": lv["class_counts"]}
        if axis in absent:
            by_axis[axis]["comparison"] = {"level": None, "absent": absent[axis]}
    doc = {
        "command": ".venv/bin/python -m srcontrol.perturb_e_gap_classes write",
        "written_at_utc": v5.now_utc(), "definitions": __doc__, "tau": TAU,
        "data_provenance": {"manifest_hash": rec1["manifest_hash"],
                            "verify_manifest_exit_code": rec1["verify_manifest_exit_code"],
                            "models_manifest_hash": rec1["models_manifest_hash"],
                            "models_manifest_verify_exit_code": rec1["models_manifest_verify_exit_code"]},
        "script_sha256": current_sha256(),
        "inputs": {"control_pairs": f"{v5.rel(CONTROL_PAIRS)} config_id {CONTROL_ID}",
                   "levels": [{k: lv[k] for k in ("axis", "level", "role", "axis_summary",
                                                  "level_summary", "pairs_file")}
                              for lv in levels]},
        "field_map": FIELD_MAP,
        "comparison_level_absent": absent,
        "basis_codes": BASIS,
        "complete": complete_ok, "complete_per_axis": per_axis,
        "ambiguous_count": conds["section7"]["ambiguous_count"],
        "ambiguous_count_reading": "section7",
        "ambiguous_count_not_evaluable": conds["section7"]["n_pairs_with_condition_not_evaluable"],
        "ambiguous_count_undetermined": conds["section7"]["n_pairs_ambiguous_undetermined"],
        "by_axis": by_axis,
        "totals": totals, "conditions": conds, "levels": levels,
    }
    v5.write_json(OUT_JSON, doc)
    OUT_MD.write_text(markdown(doc))
    for lv in levels:
        c = lv["class_counts"]["overall"]
        print(f"{lv['axis']:9s} {lv['level']:14s} {lv['role']:10s} lost {lv['n_lost']:3d} "
              f"D {c['D']:3d} S {c['S']:3d} F {c['F']} O {c['O']} unc {c['unclassified']} "
              f"miss {c['missing']} check {lv['check_equations_lost']['equal_set_and_class']}",
              flush=True)
    for axis, why in absent.items():
        print(f"{axis:9s} comparison level absent: {why}", flush=True)
    print(f"complete {complete_ok}; ambiguous {doc['ambiguous_count']} (not evaluable "
          f"{doc['ambiguous_count_not_evaluable']}, undetermined "
          f"{doc['ambiguous_count_undetermined']}); v5lex_ties ambiguous "
          f"{conds['v5lex_ties']['ambiguous_count']} (not evaluable "
          f"{conds['v5lex_ties']['n_pairs_with_condition_not_evaluable']})", flush=True)
    print(f"wrote {v5.rel(OUT_JSON)}, {v5.rel(OUT_MD)}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] != "write":
        raise SystemExit("usage: .venv/bin/python -m srcontrol.perturb_e_gap_classes "
                         "write")
    return write()


if __name__ == "__main__":
    raise SystemExit(main())
