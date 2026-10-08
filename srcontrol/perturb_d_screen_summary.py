"""perturb-d screen summary (36 rows) of the 36-configuration screen.

    .venv/bin/python -m srcontrol.perturb_d_screen_summary

Reads runs/perturb-d/screen/generation-r1.json for the fixed list of 36 configurations (M in
{11, 51, 101} x N in {10, 50, 100} x d in {1, 2, 5, 10}); it never lists runs/perturb-d/screen/ to
discover configurations, so the 155 other configuration directories the generator wrote there
(outside the 36-configuration screen) are never read. For each configuration this module reads, if present:

  - <config>/score/rule-relative-k1/pooled_score.json and
    <config>/score-bm/rule-relative-k1/pooled_score.json (own-threshold score, the two scoring
    invocations: the 8 data/models.json models and BIOMD0000001047/BIOMD0000000900)
  - <config>/score-pc/rule-relative-k1/pooled_score.json and
    <config>/score-pc-bm/rule-relative-k1/pooled_score.json (perturb-c-threshold score, same two
    invocations, reported beside the own-threshold score; it does not decide the control criteria)
  - <config>/target_error_structure.json (111 (sample, equation) pairs;
    target-error structure)
  - <config>/level.json for a newly generated configuration, or <config>/reuse.json plus the level.json
    of the perturb-c m-axis level it references, for a reused configuration (the three n10-d1 rows)

A configuration without score/score-bm/score-pc/score-pc-bm has null score fields in its row.

This module re-runs no scorer, no fit and no target-error computation, and it never chooses or
ranks a control. It writes runs/perturb-d/screen/summary.json and
summary.md.

Data provenance: data/verify_manifest.py and runs/perturb-c/models/ (via srcontrol.perturb_d_target_error
.verify_manifests, imported unchanged) are checked against the expected hashes before any row is
read; both hashes are recorded in summary.json.

Script sha256: the sample generator (srcontrol/perturb_d_screen.py, srcontrol/perturb_d_screen_r1
.py), the estimator module (srcontrol/estimate.py), the target-error module(s)
(srcontrol/perturb_d_target_error.py, srcontrol/perturb_d_target_error_r1.py), the scorer
(srcontrol/pooled_score.py, srcontrol/perturb_c_bm_score.py) and this summary module have their sha256
recorded in summary.json.

Also checked, and recorded under "checks": the three n10-d1 perturb-c-threshold rows against
runs/perturb-d/screen/reuse_comparison.json, and the pooled median e of each against its own
target_error_check.json (recomputed and checked against perturb-c's recorded value); a
mismatch in either stops the module.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import srcontrol.perturb_d_target_error as te

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_d_screen_summary.py"
SCREEN = te.SCREEN_ROOT
GEN_R1 = SCREEN / "generation-r1.json"
REUSE_COMPARISON = SCREEN / "reuse_comparison.json"
SUMMARY_JSON = SCREEN / "summary.json"
SUMMARY_MD = SCREEN / "summary.md"

DATA_MANIFEST_EXPECTED = "593e745c4bed98659ea0a8b84efa70644ce796f19121e8d8102f99f5fa5668f4"
MODELS_MANIFEST_EXPECTED = "92c9a97d63fc5dfda553eadc37b3fb2d259dcfbdc61c8f60ece31eefb2590017"

M_SET = (11, 51, 101)
N_SET = (10, 50, 100)
D_SET = (1, 2, 5, 10)
SEEDS = ("s80007", "s80008", "s80009")
N_ROWS_EXPECTED = 36
MASS_ACTION_TOTAL = 69
SATURATING_TOTAL = 42
OVERALL_TOTAL = MASS_ACTION_TOTAL + SATURATING_TOTAL
MASS_ACTION_PASS = 52                   # ceil(0.75 * 69)
SATURATING_PASS = 32                    # ceil(0.75 * 42)
MARGIN_MASS_ACTION_BASE = 51
MARGIN_SATURATING_BASE = 31
CATEGORIES = ("overall", "mass_action", "saturating")

SCRIPT_MODULES = {
    "srcontrol/perturb_d_screen.py": "sample generator",
    "srcontrol/perturb_d_screen_r1.py": "sample generator (revised-set wrapper)",
    "srcontrol/perturb_d_target_error.py": "target-error module",
    "srcontrol/perturb_d_target_error_r1.py": "target-error module (revised-set wrapper)",
    "srcontrol/estimate.py": "estimator module",
    "srcontrol/pooled_score.py": "scorer",
    "srcontrol/perturb_c_bm_score.py": "scorer (BIOMD0000001047/900 wrapper)",
}


def provenance_record(vm: dict, mm: dict) -> dict:
    return {"manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
            "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
            "models_manifest_hash": mm["manifest_hash"],
            "models_manifest_verify_exit_code": mm["exit_code"]}


# ---------------------------------------------------------------------------------------------
# Script sha256: module provenance, recorded in summary.json
# ---------------------------------------------------------------------------------------------


def current_sha256() -> dict:
    current = {f: te.sha256_file(te.REPO_ROOT / f) for f in SCRIPT_MODULES}
    current[THIS_FILE] = te.sha256_file(te.REPO_ROOT / THIS_FILE)
    return current


# ---------------------------------------------------------------------------------------------
# Per-configuration readers
# ---------------------------------------------------------------------------------------------


def combine_score(doc_a: dict, doc_b: dict, path_a: Path, path_b: Path) -> dict:
    per_sample = {}
    for s in SEEDS:
        ca = doc_a["counts_per_pool"][s]["with"]
        cb = doc_b["counts_per_pool"][s]["with"]
        per_sample[s] = {k: ca[k] + cb[k] for k in CATEGORIES}
    sum_j = {k: sum(per_sample[s][k] for s in SEEDS) for k in CATEGORIES}
    denom_mass = (doc_a["models"]["equation_counts"]["mass_action"]
                 + doc_b["models"]["equation_counts"]["mass_action"]) * len(SEEDS)
    denom_sat = (doc_a["models"]["equation_counts"]["saturating"]
                + doc_b["models"]["equation_counts"]["saturating"]) * len(SEEDS)
    if denom_mass != MASS_ACTION_TOTAL or denom_sat != SATURATING_TOTAL:
        raise SystemExit(f"{path_a}: pooled denominators mass_action {denom_mass} saturating "
                         f"{denom_sat} differ from {MASS_ACTION_TOTAL}/{SATURATING_TOTAL}")
    fp = (sum(len(p.get("false_positive_flagged", [])) for p in doc_a["pools"])
         + sum(len(p.get("false_positive_flagged", [])) for p in doc_b["pools"]))
    return {
        "source": {"a": te.rel(path_a), "b": te.rel(path_b)},
        "per_sample": per_sample,
        "sum_j": sum_j,
        "denominator": {"mass_action": MASS_ACTION_TOTAL, "saturating": SATURATING_TOTAL,
                        "overall": OVERALL_TOTAL},
        "fraction": {"mass_action": sum_j["mass_action"] / MASS_ACTION_TOTAL,
                    "saturating": sum_j["saturating"] / SATURATING_TOTAL,
                    "overall": sum_j["overall"] / OVERALL_TOTAL},
        "false_positive_flag_count": fp,
    }


def load_paired(cfg_dir: Path, prefix_a: str, prefix_b: str) -> dict | None:
    pa = cfg_dir / prefix_a / "rule-relative-k1" / "pooled_score.json"
    pb = cfg_dir / prefix_b / "rule-relative-k1" / "pooled_score.json"
    ea, eb = pa.exists(), pb.exists()
    if not ea and not eb:
        return None
    if ea != eb:
        raise SystemExit(f"{cfg_dir}: {prefix_a} present={ea} but {prefix_b} present={eb}")
    return combine_score(json.loads(pa.read_text()), json.loads(pb.read_text()), pa, pb)


def read_level(cfg_id: str, fitted: bool) -> tuple[dict, str]:
    cfg_dir = SCREEN / cfg_id
    if fitted:
        path = cfg_dir / "level.json"
        return json.loads(path.read_text()), te.rel(path)
    reuse = json.loads((cfg_dir / "reuse.json").read_text())
    src = (te.REPO_ROOT / reuse["reused_from"].rstrip("/")).resolve()
    path = src / "level.json"
    return json.loads(path.read_text()), te.rel(path)


def failures_from_level(level: dict) -> list:
    out = []
    for grp in ("samples", "samples_bm"):
        for skey, s in level.get(grp, {}).items():
            for mid, pm in s.get("per_model", {}).items():
                if pm.get("failures"):
                    out.append({"sample": skey, "seed": s.get("seed"), "model_id": mid,
                               "draws": pm["draws"], "failures": pm["failures"],
                               "replicates": pm["replicates"]})
    return out


def read_target_error(cfg_id: str) -> dict:
    path = SCREEN / cfg_id / "target_error_structure.json"
    doc = json.loads(path.read_text())
    pooled = doc["pooled"]
    return {
        "source": te.rel(path), "n": pooled["n"],
        "median_e": pooled["median_e"], "count_e_le_0.05": pooled["count_e_le_0.05"],
        "count_lag1_neg": pooled["count_lag1_neg"],
        "count_lag1_available": pooled["count_lag1_available"],
        "median_share_first": pooled["median_share_first"],
        "share_first_available": pooled["share_first_available"],
        "median_share_last": pooled["median_share_last"],
        "share_last_available": pooled["share_last_available"],
        "even_spread_reference": pooled["even_spread_reference"],
    }


def build_row(cfg: dict) -> dict:
    cfg_id, M, N, d, fitted = cfg["config_id"], cfg["M"], cfg["N"], cfg["d"], cfg["fitted"]
    cfg_dir = SCREEN / cfg_id
    own = load_paired(cfg_dir, "score", "score-bm")
    pc = load_paired(cfg_dir, "score-pc", "score-pc-bm")
    level, level_source = read_level(cfg_id, fitted)
    level_d = level.get("d", 1)  # perturb-c's own m-axis level.json (reused rows) has no "d" key
    if int(level["M"]) != M or int(level["N"]) != N or int(level_d) != d or float(level["P"]) != 25.0 / d:
        raise SystemExit(f"{cfg_id}: level.json (M={level['M']}, N={level['N']}, d={level_d}, "
                         f"P={level['P']}) differs from generation-r1.json (M={M}, N={N}, d={d})")
    rows_per_equation = N * (M - 1)
    if cfg["rows_per_equation"] != rows_per_equation:
        raise SystemExit(f"{cfg_id}: N(M-1) = {rows_per_equation} differs from generation-r1.json "
                         f"rows_per_equation {cfg['rows_per_equation']}")
    satisfies = None
    criterion_margin = {"mass_action": None, "saturating": None}
    if own is not None:
        satisfies = bool(own["sum_j"]["mass_action"] >= MASS_ACTION_PASS
                         and own["sum_j"]["saturating"] >= SATURATING_PASS)
        criterion_margin = {"mass_action": own["sum_j"]["mass_action"] - MARGIN_MASS_ACTION_BASE,
                            "saturating": own["sum_j"]["saturating"] - MARGIN_SATURATING_BASE}
    return {
        "config_id": cfg_id, "M": M, "N": N, "d": d, "P": 25.0 / d,
        "rows_per_equation": rows_per_equation, "fitted": fitted, "status": cfg["status"],
        "level_source": level_source,
        "own": own, "perturb_c": pc, "satisfies": satisfies,
        "criterion_margin": criterion_margin,
        "target_error": read_target_error(cfg_id),
        "failures": failures_from_level(level),
    }


# ---------------------------------------------------------------------------------------------
# Top-level checks
# ---------------------------------------------------------------------------------------------


def reuse_check(rows_by_key: dict) -> dict:
    doc = json.loads(REUSE_COMPARISON.read_text())
    new_by_key = {(c["M"], c["sample"], c["invocation"]): c["new"]["with"]
                 for c in doc["comparisons"]}
    out, all_equal = [], True
    for M in M_SET:
        row = rows_by_key[(M, 10, 1)]
        pc = row["perturb_c"]
        if pc is None:
            out.append({"M": M, "config_id": row["config_id"], "available": False})
            all_equal = False
            continue
        for s in SEEDS:
            score_new = new_by_key.get((M, s, "score"))
            bm_new = new_by_key.get((M, s, "score-bm"))
            if score_new is None or bm_new is None:
                out.append({"M": M, "sample": s, "available": False})
                all_equal = False
                continue
            combined = {k: score_new[k] + bm_new[k] for k in CATEGORIES}
            mine = pc["per_sample"][s]
            equal = combined == mine
            all_equal = all_equal and equal
            out.append({"M": M, "config_id": row["config_id"], "sample": s,
                       "reuse_comparison_new_with": combined, "row_perturb_c_per_sample": mine,
                       "equal": equal})
    return {"source": te.rel(REUSE_COMPARISON), "rows": out, "all_equal": all_equal}


def median_e_check(rows_by_key: dict) -> dict:
    out, all_ok = [], True
    for M in M_SET:
        row = rows_by_key[(M, 10, 1)]
        path = SCREEN / row["config_id"] / "target_error_check.json"
        doc = json.loads(path.read_text())
        row_median = row["target_error"]["median_e"]
        check_median = doc["pooled_median_e_recomputed"]
        equal_here = row_median == check_median
        ok = bool(equal_here and doc["all_equal"] and doc["pooled_median_e_matches_recorded_4sig"])
        all_ok = all_ok and ok
        out.append({"config_id": row["config_id"], "source": te.rel(path),
                   "target_error_structure_median_e": row_median,
                   "target_error_check_recomputed_median_e": check_median,
                   "equal_to_target_error_structure": equal_here,
                   "all_111_pairs_equal_to_perturb_c": doc["all_equal"],
                   "matches_recorded_perturb_c_4sig": doc["pooled_median_e_matches_recorded_4sig"],
                   "ok": ok})
    if not all_ok:
        raise SystemExit(f"median e check failed: {out}")
    return {"rows": out, "all_ok": all_ok}


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv:
        raise SystemExit("no arguments are accepted")
    command = ".venv/bin/python -m srcontrol.perturb_d_screen_summary"

    script_rec = {"sha256": current_sha256()}
    vm, mm = te.verify_manifests()
    if vm["manifest_hash"] != DATA_MANIFEST_EXPECTED:
        raise SystemExit(f"data/ manifest_hash {vm['manifest_hash']} differs from "
                         f"{DATA_MANIFEST_EXPECTED}")
    if mm["manifest_hash"] != MODELS_MANIFEST_EXPECTED:
        raise SystemExit(f"runs/perturb-c/models/ manifest_hash {mm['manifest_hash']} differs "
                         f"from {MODELS_MANIFEST_EXPECTED}")
    print(f"manifest_hash {vm['manifest_hash']} models_manifest_hash {mm['manifest_hash']}",
         flush=True)


    gen = json.loads(GEN_R1.read_text())
    configs = gen["configurations"]
    if len(configs) != N_ROWS_EXPECTED:
        raise SystemExit(f"{len(configs)} configurations in {te.rel(GEN_R1)}, expected "
                         f"{N_ROWS_EXPECTED}")

    rows = [build_row(c) for c in configs]
    rows_by_key = {(r["M"], r["N"], r["d"]): r for r in rows}

    n_satisfies = sum(1 for r in rows if r["satisfies"] is True)
    checks = {"reuse_comparison": reuse_check(rows_by_key), "median_e": median_e_check(rows_by_key)}
    if not checks["reuse_comparison"]["all_equal"]:
        raise SystemExit(f"reuse_comparison check failed: {checks['reuse_comparison']}")

    doc = {
        "command": command,
        "design": {"M": list(M_SET), "N": list(N_SET), "d": list(D_SET), "P": "25/d",
                  "configurations": N_ROWS_EXPECTED},
        **provenance_record(vm, mm),
        "script_sha256": script_rec["sha256"],
        "rows": rows,
        "n_rows": len(rows),
        "checks": checks,
    }
    te.write_json(SUMMARY_JSON, doc)
    print(f"wrote {te.rel(SUMMARY_JSON)}: {len(rows)} rows, satisfies {n_satisfies}", flush=True)

    lines = ["# Screen summary", "",
            f"Data provenance: data/verify_manifest.py exit {vm['exit_code']}, manifest_hash "
            f"`{vm['manifest_hash']}`; runs/perturb-c/models/ manifest_hash `{mm['manifest_hash']}`.",
            "", f"Configurations satisfying the control criteria: {n_satisfies}.", "",
            "| config | M | N | d | P | rows/eq | own mass_action | own saturating | satisfies | "
            "pc mass_action | pc saturating | median e |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        om = r["own"]["sum_j"]["mass_action"] if r["own"] else None
        os_ = r["own"]["sum_j"]["saturating"] if r["own"] else None
        pm = r["perturb_c"]["sum_j"]["mass_action"] if r["perturb_c"] else None
        ps = r["perturb_c"]["sum_j"]["saturating"] if r["perturb_c"] else None
        lines.append(f"| {r['config_id']} | {r['M']} | {r['N']} | {r['d']} | {r['P']:g} | "
                    f"{r['rows_per_equation']} | {om} | {os_} | {r['satisfies']} | {pm} | {ps} | "
                    f"{r['target_error']['median_e']:.3e} |")
    lines += ["", f"reuse_comparison check: all_equal {checks['reuse_comparison']['all_equal']}.",
            f"median e check: all_ok {checks['median_e']['all_ok']}.", "",
            f"Script sha256: `{THIS_FILE}` `{script_rec['sha256'][THIS_FILE]}`.", ""]
    SUMMARY_MD.write_text("\n".join(lines))
    print(f"wrote {te.rel(SUMMARY_MD)}", flush=True)

    vm2, mm2 = te.verify_manifests()
    if vm2["manifest_hash"] != vm["manifest_hash"] or mm2["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    print(f"done: {len(rows)} rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
