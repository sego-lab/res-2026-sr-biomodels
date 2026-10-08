"""perturb-d: scoring driver and summary of the early-window configurations.

    .venv/bin/python -m srcontrol.perturb_d_early_summary score
    .venv/bin/python -m srcontrol.perturb_d_early_summary summarize

Configurations: m51-n80 and m101-n40 under runs/perturb-d/early/, each fitted with the
fixed pipeline (c13 unchanged, 4 restarts per sample, random_state j + 10r, samples s80007-s80009).

score      For each configuration, four invocations (score, score-bm, score-pc, score-pc-bm), each
           with --pool per sample of the 4 restarts, --selection-rule relative --k 1.0
           --thresholds-key-by-seed, into <config>/<dir>/rule-relative-k1 and <config>/<dir>.log.
summarize  Writes runs/perturb-d/early/summary.json and summary.md: one row per configuration with
           the screen row fields, satisfies (own pooled mass_action >= 52 of 69 and saturating
           >= 32 of 42) and the margins (mass_action - 51, saturating - 31).
           Imports srcontrol.perturb_d_screen_summary functions unchanged (combine_score,
           load_paired, failures_from_level, provenance_record).

No scorer, target-error or search behaviour is changed here; this module runs the frozen scorers
as subprocesses and reads their outputs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import srcontrol.perturb_d_screen_summary as ss
import srcontrol.perturb_d_target_error as te

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_d_early_summary.py"
EARLY = te.REPO_ROOT / "runs" / "perturb-d" / "early"
SUMMARY_JSON = EARLY / "summary.json"
SUMMARY_MD = EARLY / "summary.md"
PC_CONTROL = "runs/perturb-c/control/cd-p25-n10-m1601-no_t0_thin"
CONFIGS = ({"config_id": "m51-n80", "M": 51, "N": 80}, {"config_id": "m101-n40", "M": 101, "N": 40})
D = 1
P = 25.0
SEEDS = (80007, 80008, 80009)
RESTARTS = (0, 1, 2, 3)
DATA_MODELS = ["BIOMD0000000156", "BIOMD0000000229", "BIOMD0000000275", "BIOMD0000000292",
               "BIOMD0000000413", "BIOMD0000001023", "BIOMD0000000891", "BIOMD0000000897"]
BM_MODELS = ["BIOMD0000001047", "BIOMD0000000900"]
DATA_MANIFEST_EXPECTED = ss.DATA_MANIFEST_EXPECTED
MODELS_MANIFEST_EXPECTED = ss.MODELS_MANIFEST_EXPECTED

# Files whose sha256 is recorded in summary.json.
SCRIPT_FILES = {
    "srcontrol/perturb_d_early.py": "sample generator (early window)",
    "srcontrol/perturb_d_screen.py": "sample generator helpers",
    "srcontrol/estimate.py": "estimator module",
    "srcontrol/perturb_d_target_error.py": "target-error module",
    "srcontrol/perturb_c_target_error.py": "target-error module",
    "srcontrol/perturb_target_error.py": "target-error module",
    "srcontrol/perturb_c_bm_control.py": "target-error module (BIOMD0000001047/900)",
    "srcontrol/pooled_score.py": "scorer",
    "srcontrol/perturb_c_bm_score.py": "scorer (BIOMD0000001047/900 wrapper)",
}
SCORER_FILES = ("srcontrol/pooled_score.py", "srcontrol/perturb_c_bm_score.py",
                "srcontrol/estimate.py")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_manifests() -> tuple[dict, dict]:
    vm, mm = te.verify_manifests()
    if vm["manifest_hash"] != DATA_MANIFEST_EXPECTED or vm["exit_code"] != 0:
        raise SystemExit(f"data/ manifest check failed: {vm}")
    if mm["manifest_hash"] != MODELS_MANIFEST_EXPECTED or mm["exit_code"] != 0:
        raise SystemExit(f"runs/perturb-c/models/ manifest check failed: {mm}")
    return vm, mm


def current_sha256() -> dict:
    """sha256 of SCRIPT_FILES, this module and srcontrol/perturb_d_screen_summary.py."""
    files = list(SCRIPT_FILES) + [THIS_FILE, "srcontrol/perturb_d_screen_summary.py"]
    return {f: te.sha256_file(te.REPO_ROOT / f) for f in files}


# ---------------------------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------------------------


def pools(config_id: str, kind: str) -> list[list[str]]:
    out = []
    for s in SEEDS:
        j = s - 80000
        out.append([f"runs/perturb-d/early/{config_id}/{kind}/c13-rs{j + 10 * r}-s{s}"
                   for r in RESTARTS])
    return out


def invocation(config_id: str, dirname: str) -> dict:
    base = f"runs/perturb-d/early/{config_id}"
    if dirname == "score":
        module, kind, models = "srcontrol.pooled_score", "fits", DATA_MODELS
        thr = f"{base}/target_error.json"
    elif dirname == "score-bm":
        module, kind, models = "srcontrol.perturb_c_bm_score", "fits-bm", BM_MODELS
        thr = f"{base}/data-bm/target_error.json"
    elif dirname == "score-pc":
        module, kind, models = "srcontrol.pooled_score", "fits", DATA_MODELS
        thr = f"{PC_CONTROL}/target_error.json"
    elif dirname == "score-pc-bm":
        module, kind, models = "srcontrol.perturb_c_bm_score", "fits-bm", BM_MODELS
        thr = f"{PC_CONTROL}/data-bm/target_error.json"
    else:
        raise ValueError(dirname)
    cmd = [".venv/bin/python", "-m", module]
    for p in pools(config_id, kind):
        cmd += ["--pool"] + p
    cmd += ["--out", f"{base}/{dirname}/rule-relative-k1", "--thresholds", thr,
           "--selection-rule", "relative", "--k", "1.0", "--thresholds-key-by-seed",
           "--models"] + models
    return {"config_id": config_id, "dir": dirname, "cmd": cmd, "log": f"{base}/{dirname}.log"}


def run_invocation(inv: dict) -> dict:
    for pool in [a for a in inv["cmd"] if a.startswith("runs/perturb-d/early/") and "/c13-rs" in a]:
        if not (te.REPO_ROOT / pool / "run_meta.json").exists():
            raise SystemExit(f"missing run: {pool}")
    with open(te.REPO_ROOT / inv["log"], "w") as fh:
        proc = subprocess.run(inv["cmd"], cwd=te.REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT)
    return {"config_id": inv["config_id"], "dir": inv["dir"], "exit_code": proc.returncode}


def score_all() -> int:
    check_manifests()
    invs = [invocation(c["config_id"], d) for c in CONFIGS
           for d in ("score", "score-bm", "score-pc", "score-pc-bm")]
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(run_invocation, invs))
    for r in results:
        print(json.dumps(r), flush=True)
    return 0 if all(r["exit_code"] == 0 for r in results) else 1


# ---------------------------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------------------------


def read_target_error(cfg_id: str) -> dict:
    path = EARLY / cfg_id / "target_error_structure.json"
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


def fit_runs(cfg_id: str) -> dict:
    out = {}
    for kind in ("fits", "fits-bm"):
        runs = []
        for s in SEEDS:
            j = s - 80000
            for r in RESTARTS:
                d = EARLY / cfg_id / kind / f"c13-rs{j + 10 * r}-s{s}"
                meta = json.loads((d / "run_meta.json").read_text())
                runs.append({"run": te.rel(d), "root_seed": s, "pysr_random_state": j + 10 * r,
                            "recorded_random_state": meta.get("random_state"),
                            "status": meta.get("status"), "errors": meta.get("errors"),
                            "n_hof_json": len(list((d / "hof").glob("*.json")))})
        out[kind] = runs
    return out


def build_row(cfg: dict) -> dict:
    cfg_id, M, N = cfg["config_id"], cfg["M"], cfg["N"]
    cfg_dir = EARLY / cfg_id
    own = ss.load_paired(cfg_dir, "score", "score-bm")
    pc = ss.load_paired(cfg_dir, "score-pc", "score-pc-bm")
    level_path = cfg_dir / "level.json"
    level = json.loads(level_path.read_text())
    if (int(level["M"]) != M or int(level["N"]) != N or int(level["d"]) != D
            or float(level["P"]) != P):
        raise SystemExit(f"{cfg_id}: level.json (M={level['M']}, N={level['N']}, d={level['d']}, "
                         f"P={level['P']}) differs from the configuration ({M}, {N}, {D}, {P})")
    rows_per_equation = N * (M - 1)
    if level["rows_per_equation"] != rows_per_equation:
        raise SystemExit(f"{cfg_id}: N(M-1) = {rows_per_equation} differs from level.json "
                         f"rows_per_equation {level['rows_per_equation']}")
    satisfies = None
    margin = {"mass_action": None, "saturating": None}
    if own is not None:
        satisfies = bool(own["sum_j"]["mass_action"] >= ss.MASS_ACTION_PASS
                         and own["sum_j"]["saturating"] >= ss.SATURATING_PASS)
        margin = {"mass_action": own["sum_j"]["mass_action"] - ss.MARGIN_MASS_ACTION_BASE,
                  "saturating": own["sum_j"]["saturating"] - ss.MARGIN_SATURATING_BASE}
    return {
        "config_id": cfg_id, "M": M, "N": N, "d": D, "P": P,
        "window": level["window"], "value": level["value"],
        "rows_per_equation": rows_per_equation, "fitted": True, "status": "fitted",
        "level_source": te.rel(level_path),
        "own": own, "perturb_c": pc, "satisfies": satisfies, "criterion_margin": margin,
        "target_error": read_target_error(cfg_id),
        "failures": ss.failures_from_level(level),
        "seed_record": level["seed_record"],
        "fit_runs": fit_runs(cfg_id),
    }


def summarize() -> int:
    vm, mm = check_manifests()
    print(f"manifest_hash {vm['manifest_hash']} models_manifest_hash {mm['manifest_hash']}",
         flush=True)
    rows = [build_row(c) for c in CONFIGS]
    complete = [r for r in rows if r["own"] is not None and r["perturb_c"] is not None
                and r["satisfies"] is not None]
    for r in rows:
        for label in ("own", "perturb_c"):
            if r[label] is not None:
                for s in ss.SEEDS:
                    if r[label]["per_sample"].get(s) is None:
                        raise SystemExit(f"{r['config_id']} {label}: no count for {s}")
    n_sat = sum(1 for r in rows if r["satisfies"] is True)
    doc = {
        "command": ".venv/bin/python -m srcontrol.perturb_d_early_summary summarize",
        "design": {"M": [c["M"] for c in CONFIGS], "N": [c["N"] for c in CONFIGS], "d": D,
                  "P": P, "note": "stage (c) fitted configurations"},
        **ss.provenance_record(vm, mm),
        "script_sha256": current_sha256(),
        "rows": rows, "n_rows": len(rows),
        "n_satisfies_true": n_sat,
    }
    te.write_json(SUMMARY_JSON, doc)
    print(f"wrote {te.rel(SUMMARY_JSON)}: {len(rows)} rows, measured {len(complete)}, satisfies {n_sat}",
         flush=True)

    lines = ["# Early-window stage (c) summary", "",
            f"Data provenance: data/verify_manifest.py exit {vm['exit_code']}, manifest_hash "
            f"`{vm['manifest_hash']}`; runs/perturb-c/models/ manifest_hash `{mm['manifest_hash']}`.",
            "", f"Candidates measured: {len(complete)} of {len(rows)}.", "",
            f"Rows with satisfies true: {n_sat}.", "",
            "| config | M | N | P | rows/eq | own overall | own mass_action (of 69) | "
            "own saturating (of 42) | satisfies | criterion margin (mass_action, saturating) | "
            "pc overall | pc mass_action | pc saturating | median e | lag1<0 | FP own | FP pc |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        o, p = r["own"], r["perturb_c"]
        te_ = r["target_error"]
        lines.append(
            f"| {r['config_id']} | {r['M']} | {r['N']} | {r['P']:g} | {r['rows_per_equation']} | "
            f"{o['sum_j']['overall']} | {o['sum_j']['mass_action']} | {o['sum_j']['saturating']} | "
            f"{r['satisfies']} | {r['criterion_margin']['mass_action']}, "
            f"{r['criterion_margin']['saturating']} | "
            f"{p['sum_j']['overall']} | {p['sum_j']['mass_action']} | {p['sum_j']['saturating']} | "
            f"{te_['median_e']:.3e} | {te_['count_lag1_neg']}/{te_['count_lag1_available']} | "
            f"{o['false_positive_flag_count']} | {p['false_positive_flag_count']} |")
    lines += ["", "Per-sample counts R_j (overall / mass_action / saturating):", ""]
    for r in rows:
        for label in ("own", "perturb_c"):
            ps = r[label]["per_sample"]
            lines.append(f"- {r['config_id']} {label}: " + "; ".join(
                f"{s} {v['overall']}/{v['mass_action']}/{v['saturating']}" for s, v in ps.items()))
    lines += ["", f"Script sha256: `{THIS_FILE}` `{current_sha256()[THIS_FILE]}`.", ""]
    SUMMARY_MD.write_text("\n".join(lines))
    print(f"wrote {te.rel(SUMMARY_MD)}", flush=True)

    vm2, mm2 = te.verify_manifests()
    if vm2["manifest_hash"] != vm["manifest_hash"] or mm2["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    print(f"done: {len(rows)} rows", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] not in ("score", "summarize"):
        raise SystemExit("usage: python -m srcontrol.perturb_d_early_summary "
                         "{score|summarize}")
    if argv[0] == "score":
        return score_all()
    return summarize()


if __name__ == "__main__":
    raise SystemExit(main())
