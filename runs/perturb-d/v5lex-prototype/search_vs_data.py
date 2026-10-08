"""Step 1: are unrecovered (sample, equation) pairs limited by the search or by the data?

    .venv/bin/python runs/perturb-d/v5lex-prototype/search_vs_data.py      (project venv, repository root)

Read only: the stored own-threshold pooled_score.json files (relative rule, k = 1) of perturb-c's
control, perturb-c's full-window M = 201/401/801 levels re-scored on their own thresholds,
the 36 screening configurations and the 2 early-window configurations; each pool's member hall-of-fame files;
each pool's sample; the deposited right-hand sides. No fit, no write outside runs/perturb-d/v5lex-prototype/.
The 10-model set only (8 data/models.json models, BIOMD0000001047 and 900).

Per (configuration, sample, equation), with var(y) and the selection floor F = max(1e-20, L_dep)
from the score file (L = loss / var(y) throughout):
  c_true   upper bound on the complexity of the deposited form, with free coefficients, as a PySR
           tree: D2 = srcontrol.gap_report.d2_complexity (smallest of many algebraically equal
           forms). Variant CTRUE=min: min(D2, c_obs), c_obs = the smallest complexity of a selected
           row whose skeleton equals the deposited skeleton (score verdict 'without' true) in any
           analysed pair; such a row can match the skeleton with a coefficient fixed at +-1 and then
           cannot reach L_star, so c_obs can understate the size of the free-coefficient form.
  L_star   srcontrol.gap_report.deposited_losses on the pair's own sample: min(L_dep, L_refit),
           L_refit the Levenberg-Marquardt refit of the deposited skeleton's coefficients.
  F_le     lowest L on the pooled front (srcontrol.pool.pooled_front over the member runs'
           stored fronts, rebuilt here) at complexity <= c_true.
  criterion (user's proposal): met when F_le <= L_star, i.e. the search holds a row at most as
           complex as the true form that fits at least as well as the refitted true form.

Class of each unrecovered pair (score verdict 'with' false), first match; sel = the selected row
(complexity c_s, L_s, branch):
  output_step         sel has the deposited skeleton ('without' true) and the output step lost it
  representation      c_true > maxsize (30)
  data:fits_as_well   witness: a pooled row at complexity <= c_true with L <= L_star whose skeleton
                      differs from the deposited one (checked with srcontrol.recovery.recovered);
                      a different form, no more complex, fits at least as well as the refitted
                      true form
  search:no_row       no witness; no pooled row with L <= F (pysr_best fallback)
  search:larger_only  no witness; the lowest-complexity row with L <= F has c_s > c_true
  search:equal_c      no witness; c_s == c_true (the true form would win on loss)
  rule:floor_loose    no witness; c_s < c_true with L_star < L_s <= F (a simpler different
                      form passes the floor F = L_dep although it fits worse than the refitted
                      true form; the true form would lose on complexity even if found)
The search classes need the true form at complexity c_true to exist (it does: L_star <= L_dep <=
F). c_true is an upper bound, so a pair in data:* or rule:* with c_s at or above the true minimal
complexity would belong to search:*; search counts are lower bounds, data and rule counts upper
bounds.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import numpy as np  # noqa: E402

from srcontrol.gap_report import d2_complexity, deposited_losses  # noqa: E402
from srcontrol.pool import pooled_front  # noqa: E402

OUT = REPO / "runs" / "perturb-d" / "v5lex-prototype"
# c_true = D2 (default): the deposited form with free coefficients; "min": min(D2, c_obs), where
# c_obs can come from a row whose skeleton matches only because a coefficient is fixed at +-1
CTRUE_MODE = os.environ.get("CTRUE", "D2")
SUFFIX = "" if CTRUE_MODE == "D2" else "-ctrue-min"
MAXSIZE = 30
DATA = ["BIOMD0000000156", "BIOMD0000000229", "BIOMD0000000275", "BIOMD0000000292",
        "BIOMD0000000413", "BIOMD0000001023", "BIOMD0000000891", "BIOMD0000000897"]
BM = ["BIOMD0000001047", "BIOMD0000000900"]
MODEL_SET = set(DATA + BM)
CONTROL = "runs/perturb-c/control/cd-p25-n10-m1601-no_t0_thin"


def configurations() -> list[dict]:
    out = [{"config_id": "control", "group": "perturb-c control", "M": 1601, "N": 10, "P": 25,
            "files": [f"{CONTROL}/score/rule-relative-k1/pooled_score.json",
                      f"{CONTROL}/score-bm/rule-relative-k1/pooled_score.json"]}]
    for m in (801, 401, 201):
        base = f"runs/perturb-d/m-own-thresholds/m{m}"
        out.append({"config_id": f"pc-m{m}", "group": "perturb-c m level, own thresholds",
                    "M": m, "N": 10, "P": 25,
                    "files": [f"{base}/score/rule-relative-k1/pooled_score.json",
                              f"{base}/score-bm/rule-relative-k1/pooled_score.json"]})
    screen = json.loads(Path("runs/perturb-d/screen/summary.json").read_text())
    for r in screen["rows"]:
        out.append({"config_id": r["config_id"], "group": "full-window", "M": r["M"], "N": r["N"],
                    "P": r["P"], "files": [r["own"]["source"]["a"], r["own"]["source"]["b"]]})
    early = json.loads(Path("runs/perturb-d/early/summary.json").read_text())
    for r in early["rows"]:
        out.append({"config_id": r["config_id"], "group": "early-window",
                    "M": r.get("M"), "N": r.get("N"), "P": r.get("P"),
                    "files": [r["own"]["source"]["a"], r["own"]["source"]["b"]]})
    return out


def model_records() -> dict:
    recs = {m["model_id"]: m for m in json.loads(Path("data/models.json").read_text())["models"]}
    gate = json.loads(Path("runs/perturb-c/models/candidates_gate.json").read_text())
    for mid in BM:
        recs[mid] = gate["models"][mid]["models_json_record"]
    return recs


def load_xy(sample: str, model: dict, variable: str):
    z = np.load(REPO / sample / f"{model['model_id']}.npz")
    species = [str(s) for s in z["species"]]
    assert species == list(model["dynamic_species"]), (sample, model["model_id"])
    Xa = np.asarray(z["X"], float)
    R, M, S = Xa.shape
    return species, Xa.reshape(R * M, S), np.asarray(z["dXdt"], float)[..., species.index(variable)].reshape(-1)


def front_of(pool: dict, mid: str, var: str) -> tuple[list[dict], dict | None]:
    fronts, vn = [], None
    for m in pool["members"]:
        p = REPO / m["run"] / "hof" / f"{mid}__{var}.json"
        if p.exists():
            h = json.loads(p.read_text())
            fronts.append((m["run"], h["hall_of_fame"]))
            vn = h["variable_names"]
    return pooled_front(fronts), vn


def analyse_config(cfg: dict) -> list[dict]:
    recs = model_records()
    rows = []
    for f in cfg["files"]:
        doc = json.loads((REPO / f).read_text())
        for pool in doc["pools"]:
            for e in pool["equations"]:
                mid, var = e["model_id"], e["variable"]
                if mid not in MODEL_SET:
                    continue
                model = recs[mid]
                ta = e["thresholds_applied"]
                var_y = float(e["target_variance"])
                species, X, y = load_xy(pool["sample_path"], model, var)
                dl = deposited_losses(model_eq(model, var), species, X, y, var_y)
                front, vn = front_of(pool, mid, var)
                sel = e["selected"]
                rows.append({
                    "config_id": cfg["config_id"], "group": cfg["group"], "M": cfg["M"],
                    "N": cfg["N"], "P": cfg["P"], "pool": pool["pool"], "model_id": mid,
                    "variable": var, "kinetic_class": e["kinetic_class"],
                    "floor": float(ta["selection_floor_rel_mse"]), "L_dep_file": float(ta["L_dep"]),
                    "e": float(ta["e"]), "L_dep": dl["L_dep"], "L_star": dl["L_star"],
                    "refit_status": dl["refit"]["status"],
                    "front": [(int(r["complexity"]), float(r["loss"]) / var_y, r["equation"])
                              for r in front],
                    "variable_names": vn, "species": species,
                    "pooled_front_size_file": e["pooled_front_size"],
                    "selected": None if sel is None else {
                        "complexity": int(sel["complexity"]), "L": float(sel["L"]),
                        "branch": sel["branch"], "equation_named": sel.get("equation_named")},
                    "with": bool(e["with"]["verdict"]), "without": bool(e["without"]["verdict"]),
                })
    return rows


def model_eq(model: dict, var: str) -> str:
    return next(q["deposited_rhs"] for q in model["equations"] if q["variable"] == var)


def witness(r: dict) -> dict | None:
    """Lowest-complexity pooled row at complexity <= c_true with L <= L_star whose skeleton differs
    from the deposited skeleton (srcontrol.recovery.recovered); rows with the deposited skeleton are
    skipped and counted."""
    from srcontrol.recovery import recovered
    from srcontrol.score import to_sympy
    model = model_records()[r["model_id"]]
    dep = model_eq(model, r["variable"])
    skipped = 0
    for c, L, eq in sorted(r["front"]):
        if c > r["c_true"] or L > r["L_star"]:
            continue
        try:
            same = recovered(to_sympy(eq, r["variable_names"]), dep, r["species"]).recovered
        except Exception as exc:
            return {"complexity": c, "L": L, "equation": eq, "error": repr(exc),
                    "deposited_skeleton_rows_skipped": skipped}
        if same:
            skipped += 1
            continue
        return {"complexity": c, "L": L, "equation": eq, "deposited_skeleton_rows_skipped": skipped}
    return None if not skipped else {"none": True, "deposited_skeleton_rows_skipped": skipped}


def witness_job(r: dict) -> dict | None:
    return witness(r)


def classify(r: dict, c_true: int) -> str:
    if r["with"]:
        return "recovered"
    sel = r["selected"]
    if sel is None:
        return "no_front"
    if r["without"]:
        return "output_step"
    if c_true > MAXSIZE:
        return "representation"
    w = r.get("witness")
    if w and not w.get("none"):
        # a different form, no more complex than the true form, fits at least as well as the
        # refitted true form: the true form cannot be preferred on loss and complexity
        return "data:fits_as_well"
    if sel["branch"] != "floor":
        return "search:no_row"
    cs = sel["complexity"]
    if cs > c_true:
        return "search:larger_only"
    if cs == c_true:
        return "search:equal_c"
    return "rule:floor_loose"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vm = subprocess.run([sys.executable, "-B", "data/verify_manifest.py"], capture_output=True,
                        text=True)
    from srcontrol.perturb_c_models_pin import verify as verify_models
    mm = verify_models()
    print(vm.stdout.strip().splitlines()[-1], "exit", vm.returncode, flush=True)
    if vm.returncode != 0:
        raise SystemExit("data/verify_manifest.py failed")
    cfgs = [c for c in configurations() if not sys.argv[1:] or c["config_id"] in sys.argv[1:]]
    print(f"{len(cfgs)} configurations", flush=True)

    # D2 per equation, on the control's s80007 sample (D2 does not depend on the data; the
    # sample is used only for the evaluation check inside d2_complexity)
    recs = model_records()
    cache = OUT / "d2_cache.json"
    d2 = json.loads(cache.read_text()) if cache.exists() else {}
    for mid in ([] if d2 else DATA + BM):
        sub = "data" if mid in DATA else "data-bm"
        for q in recs[mid]["equations"]:
            species, X, _ = load_xy(f"{CONTROL}/{sub}/s80007", recs[mid], q["variable"])
            try:
                res = d2_complexity(q["deposited_rhs"], species, X, MAXSIZE)
                d2[f"{mid}:{q['variable']}"] = {"D2": res["complexity"], "form": res["form"],
                                                "tree": res["tree"]}
            except Exception as exc:  # recorded; c_obs is used alone then
                d2[f"{mid}:{q['variable']}"] = {"D2": None, "error": repr(exc)}
    if not cache.exists():
        cache.write_text(json.dumps(d2, indent=1) + "\n")
    print(f"D2 done ({time.time() - t0:.0f} s)", flush=True)

    with Pool(10) as p:
        parts = p.map(analyse_config, cfgs, chunksize=1)
    rows = [r for part in parts for r in part]
    print(f"{len(rows)} pairs analysed ({time.time() - t0:.0f} s)", flush=True)

    c_obs: dict[str, int] = {}
    for r in rows:
        if r["without"] and r["selected"]:
            k = f"{r['model_id']}:{r['variable']}"
            c_obs[k] = min(c_obs.get(k, 99), r["selected"]["complexity"])
    for r in rows:
        k = f"{r['model_id']}:{r['variable']}"
        if CTRUE_MODE == "min":
            cands = [v for v in (d2[k].get("D2"), c_obs.get(k)) if v is not None]
        else:
            cands = [v for v in (d2[k].get("D2"),) if v is not None] or \
                [v for v in (c_obs.get(k),) if v is not None]
        r["c_true"] = min(cands) if cands else 99
        r["c_true_source"] = {"D2": d2[k].get("D2"), "c_obs": c_obs.get(k)}
        le = [L for c, L, _ in r["front"] if c <= r["c_true"]]
        r["F_le"] = min(le) if le else math.inf
        r["criterion_met"] = r["F_le"] <= r["L_star"]
        r["criterion_met_1pct"] = r["F_le"] <= 1.01 * r["L_star"]
    todo = [r for r in rows if not r["with"]]
    with Pool(10) as p:
        ws = p.map(witness_job, todo, chunksize=8)
    for r, w in zip(todo, ws):
        r["witness"] = w
    print(f"witness checks on {len(todo)} unrecovered pairs ({time.time() - t0:.0f} s)", flush=True)
    for r in rows:
        r["class"] = classify(r, r["c_true"])
        r["L_dep_rel_diff"] = abs(r["L_dep"] - r["L_dep_file"]) / r["L_dep_file"]
        r["front_size_matches_file"] = len(r["front"]) == r["pooled_front_size_file"]

    classes = ["recovered", "search:no_row", "search:larger_only", "search:equal_c",
               "data:fits_as_well", "rule:floor_loose", "output_step", "representation",
               "no_front"]
    summary = []
    for cfg in cfgs:
        cr = [r for r in rows if r["config_id"] == cfg["config_id"]]
        entry = {k: cfg[k] for k in ("config_id", "group", "M", "N", "P")}
        for cl in ("mass_action", "saturating", "all"):
            sub = [r for r in cr if cl == "all" or r["kinetic_class"] == cl]
            entry[cl] = {c: sum(r["class"] == c for r in sub) for c in classes}
            entry[cl]["n"] = len(sub)
            entry[cl]["criterion_met"] = sum(r["criterion_met"] for r in sub)
            entry[cl]["criterion_met_recovered"] = sum(r["criterion_met"] and r["with"] for r in sub)
            entry[cl]["criterion_met_1pct"] = sum(r["criterion_met_1pct"] for r in sub)
            entry[cl]["criterion_met_1pct_recovered"] = sum(r["criterion_met_1pct"] and r["with"]
                                                            for r in sub)
            entry[cl]["rule_truth_found"] = sum(r["class"] == "rule:floor_loose" and bool(
                (r.get("witness") or {}).get("deposited_skeleton_rows_skipped")) for r in sub)
        summary.append(entry)
    checks = {
        "pairs": len(rows),
        "front_size_mismatch": sum(not r["front_size_matches_file"] for r in rows),
        "L_dep_rel_diff_max": max(r["L_dep_rel_diff"] for r in rows),
        "refit_status_counts": {s: sum(r["refit_status"] == s for r in rows)
                                for s in sorted({r["refit_status"] for r in rows})},
        "L_star_lt_L_dep": sum(r["L_star"] < r["L_dep"] for r in rows),
    }
    doc = {"definitions": __doc__, "c_true_mode": CTRUE_MODE, "manifest_verify": vm.stdout.strip().splitlines()[-1],
           "models_manifest": mm, "c_true": {k: {**d2[k], "c_obs": c_obs.get(k)} for k in d2},
           "checks": checks, "configurations": summary, "wall_s": time.time() - t0}
    (OUT / f"summary{SUFFIX}.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    with open(OUT / f"pairs{SUFFIX}.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    print(json.dumps(checks, indent=1), flush=True)
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
