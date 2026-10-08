"""perturb-d: V5lex recovery test on the stored c13 fits.

    .venv/bin/python -m srcontrol.perturb_d_v5lex score
    .venv/bin/python -m srcontrol.perturb_d_v5lex compare

Specification: docs/methods.md, variant V5lex at tau = 1e-3. This module ports
runs/perturb-d/v5lex-prototype/refit_whatif.py (variant V5lex_tol0.001; variant V1 for the earlier rule) and the
L_star computation of runs/perturb-d/v5lex-prototype/search_vs_data.py (srcontrol.gap_report.deposited_losses).
It runs no fit and imports neither pysr nor roadrunner (asserted).

Configurations (39): perturb-c's control cd-p25-n10-m1601-no_t0_thin (score and score-bm,
rule-relative-k1), the 36 screen configurations (runs/perturb-d/screen/summary.json rows, own.source a
and b) and the 2 early-window configurations (runs/perturb-d/early/summary.json rows, own.source a and b).
Each source is an own-threshold pooled_score.json; its pools give the samples (s80007-s80009), the
4 member runs per sample and, per pair, the target variance and TAU_L. Only the 10-model set is
read (8 data/models.json models; BIOMD0000001047 and 900 from
runs/perturb-c/models/candidates_gate.json).

Per (configuration, sample, equation), with X, y the sample's rows (npz X, dXdt of the variable),
var(y) the score file's target_variance and L = mean((f(X) - y)^2) / var(y):
  reference (reads deposited_rhs; threshold calibration)
      L_dep and L_star from srcontrol.gap_report.deposited_losses: L_star = min(L_dep, L of the
      deposited canonical skeleton refitted by Levenberg-Marquardt from the deposited
      coefficients); k* = number of free coefficients of the deposited skeleton
      (len(srcontrol.recovery.skeleton(deposited_rhs).parameters)).
  candidates (do not read deposited_rhs)
      every hall-of-fame row of the member runs (hof/<model>__<var>.json) -> srcontrol.score.to_sympy
      -> srcontrol.recovery.skeleton; rows grouped by skeleton text. Per skeleton: node count = the
      lowest PySR complexity of a row with that skeleton; start = the row with the lowest stored
      loss (the first such row in restart order and file order); coefficients refitted by scipy
      least_squares (method lm, xtol = ftol = gtol = 1e-15, max_nfev 2000, x_scale jac, analytic
      Jacobian) on all rows from the start row's canonical coefficients; L_hat = min(L at start,
      L at end).
  front
      per key (n_params, node count), n_params = len(skeleton.parameters), the skeleton with the
      lowest L_hat (first in candidate order on ties); keys in lexicographic order, encoded as the
      complexity n_params * 1000 + node count (node counts <= maxsize 30); then non-dominated
      (L_hat strictly below every kept lower key).
  selection
      srcontrol.pooled_score.select_floor on that front (var_y 1, relative losses) at the floor
      (1 + 1e-3) L_star: the lowest key with L_hat <= floor; if none, the pysr_best row of the
      front (branch pysr_best_fallback).
  output step
      canonical-form truncation of the selected refitted expression at the pair's TAU_L
      (srcontrol.pooled_score.truncate_expr). The tree-pruning half of the c13 output step is not
      applied (a refitted skeleton has no tree).
  verdict
      srcontrol.recovery.recovered(truncated expression, deposited_rhs); 'without' is the same test
      on the selected refitted expression before truncation.
  class (RECOVERY_TEST.md section 7, ties ordered as V5lex), first match:
      R  verdict true;
      O  'without' true (the truncation removed a term of the deposited skeleton);
      D  a refitted skeleton other than the deposited one has L_hat <= (1 + 1e-3) L_star and key
         (n_params, node count, L_hat) below the deposited skeleton's key; when the deposited
         skeleton is not among the candidates its key is (k*, inf, inf);
      F  the deposited skeleton is among the candidates and its L_hat > (1 + 1e-3) L_star;
      S  the deposited skeleton is not among the candidates;
      unclassified  none of the above (counted).
  earlier rule (re-derived on the same member rows, compared with the stored score)
      srcontrol.pool.pooled_front of the member runs' rows (losses / var(y)); select_floor at the
      score file's selection floor max(1e-20, L_dep) (relative rule, k = 1); truncation at TAU_L
      only (no tree pruning); verdict as above; compared with the stored 'with' verdict.

Criteria: satisfies = pooled (sum over s80007-s80009) mass_action >= 52 of 69 and saturating >= 32
of 42. Class margins: mass_action - 51, saturating - 31.

score      Data provenance (data/verify_manifest.py; srcontrol.perturb_c_models_pin.verify);
           script sha256 (this module, srcontrol/pooled_score.py, recovery.py, gap_report.py,
           score.py and pool.py) recorded in summary.json; random seeds (root sample
           seed and random_state of every member run from run_meta.json, checked against the score
           file and the sample's meta.json); the 234 units (39 configurations x 6 pools) on 10
           processes;
           writes runs/perturb-d/v5lex/pairs.jsonl and summary.json.
compare    Compares summary.json and pairs.jsonl with runs/perturb-d/v5lex-prototype/whatif2_summary.json and
           whatif2_pairs.jsonl (variants V5lex_tol0.001 and V1) and with the classes of
           outcome_class recomputed from whatif2_refits.jsonl.gz; writes
           runs/perturb-d/v5lex/compare-whatif2.json.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path
from typing import Sequence

import numpy as np

from srcontrol.gap_report import deposited_losses
from srcontrol.perturb_c_models_pin import verify as verify_models_manifest
from srcontrol.pool import pooled_front
from srcontrol.pooled_score import (sample_seed_from_meta, select_floor, truncate_expr,
                                    verify_manifest)
from srcontrol.recovery import REPO_ROOT, recovered, skeleton, symbol_table
from srcontrol.score import _clean, to_sympy

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_d_v5lex.py"
SCRIPT_FILES = {
    THIS_FILE: "V5lex test and scoring driver (this file)",
    "srcontrol/pooled_score.py": "select_floor, truncate_expr, verify_manifest, sample_seed_from_meta",
    "srcontrol/recovery.py": "skeleton, recovered (README rule, monic denominator)",
    "srcontrol/gap_report.py": "deposited_losses (L_dep, L_star), _term_contributions (truncation)",
    "srcontrol/score.py": "to_sympy, select_exact_floor / select_pysr_best (via select_floor)",
    "srcontrol/pool.py": "pooled_front (earlier rule)",
}
OUT = REPO_ROOT / "runs" / "perturb-d" / "v5lex"
PAIRS = OUT / "pairs.jsonl"
SUMMARY = OUT / "summary.json"
COMPARE = OUT / "compare-whatif2.json"
PROTOTYPE = REPO_ROOT / "runs" / "perturb-d" / "v5lex-prototype"

CONTROL = "runs/perturb-c/control/cd-p25-n10-m1601-no_t0_thin"
DATA_MODELS = ["BIOMD0000000156", "BIOMD0000000229", "BIOMD0000000275", "BIOMD0000000292",
               "BIOMD0000000413", "BIOMD0000001023", "BIOMD0000000891", "BIOMD0000000897"]
BM_MODELS = ["BIOMD0000001047", "BIOMD0000000900"]
MODEL_SET = set(DATA_MODELS + BM_MODELS)
SAMPLES = ("s80007", "s80008", "s80009")
DATA_MANIFEST_EXPECTED = "593e745c4bed98659ea0a8b84efa70644ce796f19121e8d8102f99f5fa5668f4"
MODELS_MANIFEST_EXPECTED = "92c9a97d63fc5dfda553eadc37b3fb2d259dcfbdc61c8f60ece31eefb2590017"
TAU = 1e-3
LM = {"method": "lm", "xtol": 1e-15, "ftol": 1e-15, "gtol": 1e-15, "max_nfev": 2000,
      "x_scale": "jac"}
LEX = 1000
BARS = {"mass_action": 52, "saturating": 32}
DENOM = {"overall": 111, "mass_action": 69, "saturating": 42}
CLASS_NAMES = ("R", "D", "S", "F", "O", "unclassified")
PROCESSES = 10


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(REPO_ROOT))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=1) + "\n")


# ---------------------------------------------------------------------------------------------
# Data provenance, script sha256
# ---------------------------------------------------------------------------------------------


def data_provenance() -> dict:
    vm = verify_manifest()
    mm = verify_models_manifest()
    if vm["manifest_hash"] != DATA_MANIFEST_EXPECTED or vm["exit_code"] != 0:
        raise SystemExit(f"data/ manifest check failed: {vm}")
    if mm["manifest_hash"] != MODELS_MANIFEST_EXPECTED or mm["exit_code"] != 0:
        raise SystemExit(f"runs/perturb-c/models/ manifest check failed: {mm}")
    return {"manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
            "verify_manifest_output": vm["output"],
            "models_manifest_hash": mm["manifest_hash"],
            "models_manifest_verify_exit_code": mm["exit_code"],
            "models_manifest_problems": mm["problems"]}


def current_sha256() -> dict:
    return {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------


def configurations() -> list[dict]:
    out = [{"config_id": "control", "group": "control", "label": "perturb-c control " + CONTROL,
            "M": 1601, "N": 10, "P": 25.0, "d": 1, "rows_per_equation": 4000,
            "sources": {"a": f"{CONTROL}/score/rule-relative-k1/pooled_score.json",
                        "b": f"{CONTROL}/score-bm/rule-relative-k1/pooled_score.json"}}]
    screen = json.loads((REPO_ROOT / "runs/perturb-d/screen/summary.json").read_text())["rows"]
    early = json.loads((REPO_ROOT / "runs/perturb-d/early/summary.json").read_text())["rows"]
    if len(screen) != 36 or len(early) != 2:
        raise SystemExit(f"expected 36 full-window and 2 early-window rows, found {len(screen)} and "
                         f"{len(early)}")
    for group, rows in (("full-window", screen), ("early-window", early)):
        for r in rows:
            out.append({"config_id": r["config_id"], "group": group, "label": r["config_id"],
                        "M": r["M"], "N": r["N"], "P": float(r["P"]), "d": r["d"],
                        "rows_per_equation": r["rows_per_equation"],
                        "sources": {"a": r["own"]["source"]["a"], "b": r["own"]["source"]["b"]}})
    return out


_RECORDS: dict = {}


def model_records() -> dict:
    if not _RECORDS:
        recs = {m["model_id"]: m
                for m in json.loads((REPO_ROOT / "data/models.json").read_text())["models"]}
        gate = json.loads((REPO_ROOT / "runs/perturb-c/models/candidates_gate.json").read_text())
        for mid in BM_MODELS:
            recs[mid] = gate["models"][mid]["models_json_record"]
        _RECORDS.update({mid: recs[mid] for mid in MODEL_SET})
    return _RECORDS


def deposited(model: dict, var: str) -> str:
    return next(q["deposited_rhs"] for q in model["equations"] if q["variable"] == var)


def load_xy(sample: str, model: dict, variable: str):
    z = np.load(REPO_ROOT / sample / f"{model['model_id']}.npz")
    species = [str(s) for s in z["species"]]
    if species != list(model["dynamic_species"]):
        raise SystemExit(f"species order differs: {sample} {model['model_id']}")
    Xa = np.asarray(z["X"], float)
    R, M, S = Xa.shape
    y = np.asarray(z["dXdt"], float)[..., species.index(variable)].reshape(-1)
    return species, Xa.reshape(R * M, S), y


def member_runs(pool: dict) -> list[dict]:
    """Random seeds: root sample seed and random_state of every member run, from run_meta.json, checked
    against the score file's member record and the sample's meta.json seed."""
    root_seed = sample_seed_from_meta(REPO_ROOT / pool["sample_path"])
    if root_seed != pool["sample_seed"]:
        raise SystemExit(f"{pool['sample_path']}: meta seed {root_seed} != {pool['sample_seed']}")
    out = []
    for m in pool["members"]:
        meta = json.loads((REPO_ROOT / m["run"] / "run_meta.json").read_text())
        rs, seed = int(meta["random_state"]), int(meta["sample"]["seed"])
        if rs != m["random_state"] or seed != root_seed or seed != m["sample_seed"]:
            raise SystemExit(f"{m['run']}: run_meta random_state {rs} seed {seed} differ from the "
                             f"score file ({m['random_state']}, {m['sample_seed']}) or the sample "
                             f"({root_seed})")
        out.append({"run": m["run"], "restart": m["restart"], "random_state": rs,
                    "sample_seed": seed})
    return out


def build_tasks(cfgs: list[dict]) -> tuple[list[dict], dict]:
    tasks, members = [], {}
    for cfg in cfgs:
        members[cfg["config_id"]] = {}
        for part in ("a", "b"):
            doc = json.loads((REPO_ROOT / cfg["sources"][part]).read_text())
            for pool in doc["pools"]:
                eqs = [e for e in pool["equations"] if e["model_id"] in MODEL_SET]
                runs = member_runs(pool)
                members[cfg["config_id"]].setdefault(pool["pool"], {
                    "sample_seed": pool["sample_seed"], "pools": []})["pools"].append(
                    {"source": part, "sample_path": pool["sample_path"], "members": runs})
                tasks.append({"index": len(tasks), "config_id": cfg["config_id"],
                              "group": cfg["group"], "source": part, "pool": pool["pool"],
                              "sample_seed": pool["sample_seed"],
                              "sample_path": pool["sample_path"],
                              "members": [m["run"] for m in pool["members"]], "equations": eqs,
                              "weight": cfg["rows_per_equation"]})
    return tasks, members


# ---------------------------------------------------------------------------------------------
# Refit, evaluation, class
# ---------------------------------------------------------------------------------------------


_LAMB: dict = {}


def compiled(sk, species):
    import sympy
    key = (tuple(species), sk.text)
    if key not in _LAMB:
        syms = [symbol_table(species)[s] for s in species]
        params = list(sk.parameters)
        f = sympy.lambdify(syms + params, sk.expr, modules="numpy")
        j = sympy.lambdify(syms + params, [sympy.diff(sk.expr, p) for p in params],
                           modules="numpy")
        if len(_LAMB) > 20000:
            _LAMB.clear()
        _LAMB[key] = (f, j, len(params))
    return _LAMB[key]


def refit(sk, species, X, y, var_y):
    """LM refit of a skeleton's coefficients from its own canonical coefficients; returns
    (L at start, L_hat = min(start, end), coefficients, status)."""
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
        sol = least_squares(resid, p0, jac=jac, **LM)
        l1 = float(np.mean(sol.fun ** 2)) / var_y if np.all(np.isfinite(sol.fun)) else math.inf
    except Exception as exc:
        return l0, l0, p0, f"lm error {exc!r}"[:120]
    if l1 < l0:
        return l0, l1, sol.x, f"status {sol.status}"
    return l0, l0, p0, f"status {sol.status} (start kept)"


def evaluate(expr, dep, species, X, y, tau):
    out = {"without": False, "with": False, "error": None, "skeleton": None,
           "output_skeleton": None, "n_truncated": None}
    try:
        out["without"] = bool(recovered(expr, dep, species).recovered)
        sk = skeleton(expr, species)
        out["skeleton"] = sk.text
        trunc, dropped = truncate_expr(sk, species, X, y, tau)
        rec = recovered(trunc, dep, species)
        out["with"] = bool(rec.recovered)
        out["output_skeleton"] = rec.candidate.text
        out["n_truncated"] = len(dropped)
    except Exception as exc:
        out["error"] = repr(exc)[:200]
    return out


def lex_front(refit_rows: list[dict]) -> list[dict]:
    best: dict[int, dict] = {}
    for r in refit_rows:
        if not math.isfinite(r["loss"]):
            continue
        c = r["lex"]
        if c not in best or r["loss"] < best[c]["loss"]:
            best[c] = r
    out, last = [], math.inf
    for c in sorted(best):
        if best[c]["loss"] < last:
            out.append(dict(best[c], complexity=c))
            last = best[c]["loss"]
    return out


def outcome_class(with_: bool, without: bool, refits: list[dict], k_star: int, L_star: float,
                  tau: float = TAU) -> tuple[str, dict | None]:
    """RECOVERY_TEST.md section 7 with ties ordered as V5lex. refits: one row per distinct skeleton
    with n_params, node_count, loss, is_deposited_skeleton."""
    thr = (1 + tau) * L_star
    truth = [r for r in refits if r["is_deposited_skeleton"]]
    t_key = min(((r["n_params"], r["node_count"], r["loss"]) for r in truth),
                default=(k_star, math.inf, math.inf))
    L_truth = min((r["loss"] for r in truth), default=math.inf)
    if with_:
        return "R", None
    if without:
        return "O", None
    wit = [r for r in refits if not r["is_deposited_skeleton"] and r["loss"] <= thr
           and (r["n_params"], r["node_count"], r["loss"]) < t_key]
    if wit:
        w = min(wit, key=lambda r: (r["n_params"], r["node_count"], r["loss"]))
        return "D", {"skeleton": w["skeleton"], "n_params": w["n_params"],
                     "node_count": w["node_count"], "L": w["loss"]}
    if truth and L_truth > thr:
        return "F", None
    if not truth:
        return "S", None
    return "unclassified", None


def score_pair(task: dict, e: dict, xy_cache: dict) -> dict:
    import sympy
    t0 = time.time()
    mid, var = e["model_id"], e["variable"]
    model = model_records()[mid]
    dep = deposited(model, var)
    ta = e["thresholds_applied"]
    var_y = float(e["target_variance"])
    floor_dep, tau = float(ta["selection_floor_rel_mse"]), float(ta["tau"])
    key = (task["sample_path"], mid, var)
    if key not in xy_cache:
        xy_cache[key] = load_xy(task["sample_path"], model, var)
    species, X, y = xy_cache[key]
    dl = deposited_losses(dep, species, X, y, var_y)
    L_star = dl["L_star"]
    dep_sk = skeleton(dep, species)
    k_star = len(dep_sk.parameters)
    rec = {"config_id": task["config_id"], "group": task["group"], "source": task["source"],
           "pool": task["pool"], "sample_seed": task["sample_seed"],
           "sample_path": task["sample_path"], "model_id": mid, "variable": var,
           "kinetic_class": e["kinetic_class"], "n_rows": int(y.size), "target_variance": var_y,
           "tau_L": tau, "floor_earlier": floor_dep,
           "L_dep": dl["L_dep"], "L_dep_file": float(ta["L_dep"]), "L_star": L_star,
           "L_star_refit": {k: dl["refit"][k] for k in ("n_parameters", "status", "nfev")},
           "k_star": k_star, "deposited_skeleton": dep_sk.text, "floor_v5lex": (1 + TAU) * L_star}

    member_rows, vn = [], None
    for run in task["members"]:
        p = REPO_ROOT / run / "hof" / f"{mid}__{var}.json"
        if not p.exists():
            continue
        h = json.loads(p.read_text())
        vn = h["variable_names"]
        member_rows.append((run, h["hall_of_fame"]))
    rec["n_members_with_hof"] = len(member_rows)

    # candidates: skeleton of every member row
    by_sk: dict[str, dict] = {}
    n_rows = n_conv_err = 0
    start_diff = []
    for run, rows in member_rows:
        for r in rows:
            n_rows += 1
            try:
                sk = skeleton(to_sympy(r["equation"], vn), species)
            except Exception:
                n_conv_err += 1
                continue
            L_row = float(r["loss"]) / var_y
            c = int(r["complexity"])
            b = by_sk.get(sk.text)
            if b is None:
                by_sk[sk.text] = {"sk": sk, "c": c, "L_row": L_row}
            else:
                b["c"] = min(b["c"], c)
                if L_row < b["L_row"]:
                    b["sk"], b["L_row"] = sk, L_row
    refit_rows = []
    for text, b in by_sk.items():
        l0, l1, p, status = refit(b["sk"], species, X, y, var_y)
        if math.isfinite(l0) and b["L_row"] > 0:
            start_diff.append(abs(l0 - b["L_row"]) / b["L_row"])
        n_par = len(b["sk"].parameters)
        refit_rows.append({
            "skeleton": text, "n_params": n_par, "node_count": b["c"], "lex": n_par * LEX + b["c"],
            "loss": l1, "status": status, "is_deposited_skeleton": text == dep_sk.text,
            "expr": b["sk"].expr.subs(dict(zip(b["sk"].parameters,
                                                [sympy.Float(v, 17) for v in p])))})
    truth = [r for r in refit_rows if r["is_deposited_skeleton"]]
    rec.update({
        "n_member_rows": n_rows, "n_skeletons": len(by_sk), "conversion_errors": n_conv_err,
        "start_vs_stored_rel_diff_max": max(start_diff, default=None),
        "truth_present": bool(truth),
        "truth_L_over_L_star": (truth[0]["loss"] / L_star) if truth else None,
        "truth_node_count": truth[0]["node_count"] if truth else None,
        "lm_status_counts": {s: sum(r["status"] == s for r in refit_rows)
                             for s in sorted({r["status"] for r in refit_rows})},
    })

    # V5lex selection, output step, verdict
    front = lex_front(refit_rows)
    rec["front_size"] = len(front)
    if not front:
        sel = {"error": "empty front" if member_rows else "no hall of fame", "without": False,
               "with": False}
        rec.update({"selected_skeleton": None, "complexity": None, "L": None})
    else:
        i, branch = select_floor(front, 1.0, (1 + TAU) * L_star)
        row = front[i]
        ev = evaluate(row["expr"], dep, species, X, y, tau)
        sel = {"skeleton": row["skeleton"], "n_params": row["n_params"],
               "node_count": row["node_count"], "lex_key": row["lex"], "L": row["loss"],
               "branch": branch, **{k: v for k, v in ev.items() if k != "skeleton"}}
        rec.update({"selected_skeleton": row["skeleton"], "complexity": row["n_params"],
                    "L": row["loss"]})
    rec["selected"] = sel
    rec["verdict"] = bool(sel["with"])
    cl, wit = outcome_class(bool(sel["with"]), bool(sel["without"]), refit_rows, k_star, L_star)
    rec["class"] = cl
    rec["d_witness"] = wit

    # earlier rule on the stored pooled front
    stored = [dict(r, loss=float(r["loss"]) / var_y) for r in pooled_front(member_rows)]
    stored_with = bool(e["with"]["verdict"])
    stored_sel = e.get("selected") or {}
    if stored:
        i, branch = select_floor(stored, 1.0, floor_dep)
        row = stored[i]
        try:
            ev = evaluate(to_sympy(row["equation"], vn), dep, species, X, y, tau)
        except Exception as exc:
            ev = {"with": False, "without": False, "error": f"conversion: {exc!r}"[:200],
                  "skeleton": None, "output_skeleton": None, "n_truncated": None}
        earlier = {"complexity": int(row["complexity"]), "L": float(row["loss"]),
                   "branch": branch, "equation": row["equation"], **ev}
    else:
        earlier = {"complexity": None, "L": None, "branch": None, "with": False,
                   "without": False, "error": "empty stored front"}
    earlier.update({"stored_verdict": stored_with,
                    "stored_complexity": stored_sel.get("complexity"),
                    "stored_branch": stored_sel.get("branch"),
                    "differs": bool(earlier["with"]) != stored_with,
                    "selected_differs": earlier["complexity"] != stored_sel.get("complexity")})
    earlier["verdict"] = bool(earlier.pop("with"))
    rec["earlier"] = earlier
    rec["wall_s"] = time.time() - t0
    return rec


def unit(task: dict) -> tuple[int, list[dict]]:
    xy_cache: dict = {}
    return task["index"], [score_pair(task, e, xy_cache) for e in task["equations"]]


# ---------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------


def _counts(rows: list[dict], verdict) -> dict:
    ma = sum(1 for r in rows if r["kinetic_class"] == "mass_action" and verdict(r))
    sa = sum(1 for r in rows if r["kinetic_class"] == "saturating" and verdict(r))
    return {"overall": ma + sa, "mass_action": ma, "saturating": sa}


def _per_sample(rows: list[dict], verdict) -> tuple[dict, dict]:
    per = {s: _counts([r for r in rows if r["pool"] == s], verdict) for s in SAMPLES}
    return per, {k: sum(per[s][k] for s in SAMPLES) for k in ("overall", "mass_action",
                                                              "saturating")}


def summarize_config(cfg: dict, rows: list[dict], members: dict) -> dict:
    if len(rows) != 111 or {r["pool"] for r in rows} != set(SAMPLES):
        raise SystemExit(f"{cfg['config_id']}: {len(rows)} pairs, samples "
                         f"{sorted({r['pool'] for r in rows})}")
    v_per, v_pool = _per_sample(rows, lambda r: r["verdict"])
    s_per, s_pool = _per_sample(rows, lambda r: r["earlier"]["stored_verdict"])
    e_per, e_pool = _per_sample(rows, lambda r: r["earlier"]["verdict"])
    classes = {}
    for kc in ("mass_action", "saturating", "overall"):
        sub = [r for r in rows if kc == "overall" or r["kinetic_class"] == kc]
        classes[kc] = {c: sum(r["class"] == c for r in sub) for c in CLASS_NAMES}
        classes[kc]["n"] = len(sub)
    differ = [{"pool": r["pool"], "model_id": r["model_id"], "variable": r["variable"],
               "stored": r["earlier"]["stored_verdict"], "rederived": r["earlier"]["verdict"]}
              for r in rows if r["earlier"]["differs"]]
    satisfies = (v_pool["mass_action"] >= BARS["mass_action"]
                 and v_pool["saturating"] >= BARS["saturating"])
    return {
        "config_id": cfg["config_id"], "group": cfg["group"], "label": cfg["label"],
        "M": cfg["M"], "N": cfg["N"], "P": cfg["P"], "d": cfg["d"],
        "rows_per_equation": cfg["rows_per_equation"], "sources": cfg["sources"],
        "pairs": len(rows),
        "v5lex": {"per_sample": v_per, "pooled": v_pool, "denominator": dict(DENOM),
                  "fraction": {k: v_pool[k] / DENOM[k] for k in DENOM},
                  "classes": classes},
        "satisfies": satisfies,
        "criterion_margin": {"mass_action": v_pool["mass_action"] - (BARS["mass_action"] - 1),
                             "saturating": v_pool["saturating"] - (BARS["saturating"] - 1)},
        "earlier_rule": {
            "stored": {"per_sample": s_per, "pooled": s_pool},
            "rederived": {"per_sample": e_per, "pooled": e_pool},
            "n_verdict_differs": len(differ), "verdict_differs": differ,
            "n_selected_complexity_differs": sum(r["earlier"]["selected_differs"] for r in rows),
            "stored_satisfies": (s_pool["mass_action"] >= BARS["mass_action"]
                                 and s_pool["saturating"] >= BARS["saturating"]),
        },
        "members": members,
    }


def score(processes: int = PROCESSES) -> int:
    t0 = time.time()
    rec1 = data_provenance()
    print(f"data provenance: data {rec1['manifest_hash'][:12]} models {rec1['models_manifest_hash'][:12]}",
          flush=True)
    cfgs = configurations()
    tasks, members = build_tasks(cfgs)
    print(f"{len(cfgs)} configurations, {len(tasks)} units, "
          f"{sum(len(t['equations']) for t in tasks)} pairs", flush=True)
    order = sorted(tasks, key=lambda t: (-t["weight"], t["index"]))
    results: dict[int, list[dict]] = {}
    import srcontrol.perturb_d_v5lex as mod  # workers import the module, not __main__
    with Pool(processes) as p:
        for n, (i, res) in enumerate(p.imap_unordered(mod.unit, order, chunksize=1), 1):
            results[i] = res
            if n % 10 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)} units ({time.time() - t0:.0f} s)", flush=True)
    pairs = [r for i in sorted(results) for r in results[i]]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(PAIRS, "w") as fh:
        for r in pairs:
            fh.write(json.dumps(_clean(r)) + "\n")
    rows = [summarize_config(c, [r for r in pairs if r["config_id"] == c["config_id"]],
                             members[c["config_id"]]) for c in cfgs]
    finite = [r["start_vs_stored_rel_diff_max"] for r in pairs
              if r["start_vs_stored_rel_diff_max"] is not None]
    truth_ratio = [r["truth_L_over_L_star"] for r in pairs if r["truth_L_over_L_star"] is not None]
    checks = {
        "pairs": len(pairs),
        "selection_errors": sum(1 for r in pairs if r["selected"].get("error")),
        "earlier_rule_errors": sum(1 for r in pairs if r["earlier"].get("error")),
        "conversion_errors": sum(r["conversion_errors"] for r in pairs),
        "unclassified": sum(r["class"] == "unclassified" for r in pairs),
        "L_dep_rel_diff_max": max(abs(r["L_dep"] - r["L_dep_file"]) / r["L_dep_file"]
                                  for r in pairs),
        "L_star_refit_status_counts": {
            s: sum(r["L_star_refit"]["status"] == s for r in pairs)
            for s in sorted({r["L_star_refit"]["status"] for r in pairs})},
        "L_star_lt_L_dep": sum(r["L_star"] < r["L_dep"] for r in pairs),
        "start_vs_stored_rel_diff_max": max(finite, default=None),
        "truth_present": len(truth_ratio),
        "truth_L_over_L_star_within_tau": sum(r <= 1 + TAU for r in truth_ratio),
        "truth_L_over_L_star_max": max(truth_ratio, default=None),
        "earlier_rule_verdict_differs_total": sum(r["earlier"]["differs"] for r in pairs),
        "earlier_rule_selected_complexity_differs_total": sum(r["earlier"]["selected_differs"]
                                                              for r in pairs),
    }
    passing = [r["config_id"] for r in rows if r["group"] in ("full-window", "early-window")
               and r["satisfies"]]
    doc = {
        "command": ".venv/bin/python -m srcontrol.perturb_d_v5lex score",
        "written_at_utc": now_utc(),
        "definitions": __doc__,
        "tau": TAU, "lm": LM, "criteria": {"mass_action_min": BARS["mass_action"],
                                          "saturating_min": BARS["saturating"],
                                          "denominator": DENOM},
        **rec1,
        "script_sha256": current_sha256(),
        "processes": processes,
        "n_rows": len(rows), "rows": rows,
        "checks": checks, "pairs_file": rel(PAIRS), "wall_s": time.time() - t0,
    }
    write_json(SUMMARY, doc)
    print(json.dumps(_clean(checks), indent=1), flush=True)
    for r in rows:
        v = r["v5lex"]["pooled"]
        s = r["earlier_rule"]["stored"]["pooled"]
        print(f"{r['config_id']:14s} {r['group']:7s} V5lex {v['mass_action']:2d}/{v['saturating']:2d}"
              f" stored {s['mass_action']:2d}/{s['saturating']:2d}"
              f" satisfies {r['satisfies']} earlier-differs {r['earlier_rule']['n_verdict_differs']}",
              flush=True)
    print(f"configurations satisfying the criteria: {len(passing)} {passing}; wrote {rel(SUMMARY)}, {rel(PAIRS)} "
          f"({time.time() - t0:.0f} s)", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
# Comparison with the V5lex prototype
# ---------------------------------------------------------------------------------------------


def compare() -> int:
    summ = json.loads(SUMMARY.read_text())
    ours = {(r["config_id"], r["pool"], r["model_id"], r["variable"]): r
            for r in map(json.loads, open(PAIRS))}
    w_sum = json.loads((PROTOTYPE / "whatif2_summary.json").read_text())["configurations"]
    w_pairs = {(r["config_id"], r["pool"], r["model_id"], r["variable"]): r
               for r in map(json.loads, open(PROTOTYPE / "whatif2_pairs.jsonl"))}
    w_class = {}
    with gzip.open(PROTOTYPE / "whatif2_refits.jsonl.gz", "rt") as fz:
        for line in fz:
            z = json.loads(line)
            k = tuple(z["key"])
            if k not in ours:
                continue
            wr = w_pairs[k]
            v = wr.get("V5lex_tol0.001") or {}
            refits = [{"skeleton": x["skeleton"], "n_params": x["n_params"],
                       "node_count": x["complexity_raw"], "loss": float(x["loss"]),
                       "is_deposited_skeleton": x["is_deposited_skeleton"]}
                      for x in (z["refits"] or [])]
            w_class[k] = outcome_class(bool(v.get("with")), bool(v.get("without")), refits,
                                       wr["deposited_n_params"], z["L_star"])[0]
    counts, cdiff = {}, []
    for r in summ["rows"]:
        cid = r["config_id"]
        w = w_sum.get(cid)
        ours_c = {"mass_action": r["v5lex"]["pooled"]["mass_action"],
                  "saturating": r["v5lex"]["pooled"]["saturating"]}
        w_c = None if w is None else {k: w["V5lex_tol0.001"][k] for k in ("mass_action",
                                                                           "saturating")}
        e_c = {k: r["earlier_rule"]["rederived"]["pooled"][k] for k in ("mass_action",
                                                                       "saturating")}
        w_v1 = None if w is None else {k: w["V1"][k] for k in ("mass_action", "saturating")}
        counts[cid] = {"v5lex": ours_c, "whatif2_V5lex_tol0.001": w_c, "equal": ours_c == w_c,
                       "earlier_rederived": e_c, "whatif2_V1": w_v1, "earlier_equal": e_c == w_v1}
        if ours_c != w_c or e_c != w_v1:
            cdiff.append(cid)
    verdict_d, skel_d, class_d, earlier_d, missing = [], [], [], [], []
    lstar = []
    for k, r in ours.items():
        wr = w_pairs.get(k)
        if wr is None:
            missing.append(list(k))
            continue
        v = wr.get("V5lex_tol0.001") or {}
        item = {"config_id": k[0], "pool": k[1], "model_id": k[2], "variable": k[3],
                "kinetic_class": r["kinetic_class"]}
        lstar.append(abs(float(r["L_star"]) - wr["L_star"]) / wr["L_star"])
        if bool(v.get("with")) != r["verdict"]:
            verdict_d.append({**item, "ours": r["verdict"], "whatif2": bool(v.get("with")),
                              "ours_skeleton": r["selected_skeleton"],
                              "whatif2_skeleton": v.get("skeleton")})
        if v.get("skeleton") != r["selected_skeleton"]:
            skel_d.append({**item, "ours": r["selected_skeleton"], "whatif2": v.get("skeleton")})
        if w_class.get(k) != r["class"]:
            class_d.append({**item, "ours": r["class"], "whatif2": w_class.get(k)})
        if bool(wr["V1"].get("with")) != r["earlier"]["verdict"]:
            earlier_d.append({**item, "ours": r["earlier"]["verdict"],
                              "whatif2_V1": bool(wr["V1"].get("with"))})
    doc = {
        "command": ".venv/bin/python -m srcontrol.perturb_d_v5lex compare",
        "written_at_utc": now_utc(),
        "inputs": {"ours": [rel(SUMMARY), rel(PAIRS)],
                   "whatif2": ["runs/perturb-d/v5lex-prototype/whatif2_summary.json",
                               "runs/perturb-d/v5lex-prototype/whatif2_pairs.jsonl",
                               "runs/perturb-d/v5lex-prototype/whatif2_refits.jsonl.gz"]},
        "note": ("whatif2 classes are recomputed here by outcome_class from whatif2_refits.jsonl.gz "
                 "(node count = complexity_raw) and the whatif2 V5lex_tol0.001 verdicts."),
        "n_configurations": len(counts), "configurations_with_count_difference": cdiff,
        "counts": counts,
        "pairs_compared": len(ours) - len(missing), "pairs_missing_in_whatif2": missing,
        "L_star_rel_diff_max": max(lstar, default=None),
        "n_verdict_differs": len(verdict_d), "verdict_differs": verdict_d,
        "n_selected_skeleton_differs": len(skel_d), "selected_skeleton_differs": skel_d,
        "n_class_differs": len(class_d), "class_differs": class_d,
        "n_earlier_rule_differs_from_V1": len(earlier_d), "earlier_rule_differs_from_V1": earlier_d,
    }
    write_json(COMPARE, doc)
    print(json.dumps({k: doc[k] for k in ("n_configurations", "configurations_with_count_difference",
                                          "pairs_compared", "L_star_rel_diff_max",
                                          "n_verdict_differs", "n_selected_skeleton_differs",
                                          "n_class_differs", "n_earlier_rule_differs_from_V1")},
                     indent=1, default=str), flush=True)
    print(f"wrote {rel(COMPARE)}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] not in ("score", "compare"):
        raise SystemExit("usage: .venv/bin/python -m srcontrol.perturb_d_v5lex "
                         "{score|compare}")
    if argv[0] == "score":
        return score()
    return compare()


if __name__ == "__main__":
    raise SystemExit(main())
