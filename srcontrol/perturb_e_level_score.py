"""perturb-e level score: V5lex test of one level directory.

    .venv/bin/python -m srcontrol.perturb_e_level_score score --level <dir> [--out <dir>] [--processes n]

Port of srcontrol/perturb_d_level_score.py to perturb-e. A level directory has the layout of the
adopted control runs/perturb-e/control/fd8-m201: data/s8000j, data-bm/s8000j, target_error.json,
data-bm/target_error.json, fits/c13-rs<rs>-s<seed>, fits-bm/c13-rs<rs>-s<seed>, 4 restarts per
sample at random_state j + 10r (sample seed 8000j, j = 7, 8, 9, r = 0..3). --out (default: the level
directory) receives score/, score-bm/ and v5lex/; it must lie under runs/perturb-e/ and not under
runs/perturb-e/control/ (the adopted control's files are frozen).

score
  data provenance
        srcontrol.perturb_d_v5lex.data_provenance: data/verify_manifest.py and the
        runs/perturb-c/models/ manifest check.
  script sha256
        sha256 of the files of SCRIPT_FILES, recorded in summary.json.
  TAU_C the adopted control's frozen thresholds runs/perturb-e/control/fd8-m201/thresholds.json,
        refused if its sha256 differs from runs/perturb-e/control/adopted.json (config_id
        fd8-m201).
  own-threshold files
        srcontrol.pooled_score (the 8 data/models.json models) and srcontrol.perturb_c_bm_score
        (BIOMD0000001047, 900), pools s80007-s80009 x 4 restarts, --thresholds the level's own
        target_error.json and data-bm/target_error.json, --selection-rule relative --k 1.0
        --thresholds-key-by-seed, --out <out>/score/rule-relative-k1 and
        <out>/score-bm/rule-relative-k1. The V5lex unit reads from them the pools, the member runs
        and var(y) of each pair (srcontrol.score.target_variance of the level's sample). Their own
        verdicts (the earlier rule) decide nothing and are not reported.
  random seeds
        srcontrol.perturb_d_v5lex.build_tasks: random_state and root seed of every member run from
        run_meta.json, checked against the score file and the sample's meta.json; the member runs
        must be <level>/<fits>/c13-rs<j+10r>-s<seed>, r = 0..3 in order, and the sample
        <level>/<data>/s8000j.
  V5lex srcontrol.perturb_d_v5lex.unit, unchanged, on one-equation tasks whose
        thresholds_applied.tau is the control's TAU_C of the same (seed, model, variable) in place
        of the level's own TAU_L: every hall-of-fame row of the 4 member runs mapped to its
        canonical skeleton and refitted (Levenberg-Marquardt) on the level's own rows; L_dep and
        L_star from the level's own sample; floor (1 + 1e-3) L_star; lexicographic front and
        selection; canonical truncation at TAU_C; verdict srcontrol.recovery.recovered; class
        R/D/S/F/O (perturb_d_v5lex.outcome_class).
  outputs
        <out>/v5lex/pairs.jsonl, one row per pair with the gap-analysis quantities: L_dep, L_star,
        k_star, selected skeleton with free-coefficient count (selected_n_params) and L / L_star
        (selected_L_over_L_star), whether the deposited skeleton is among the candidates
        (deposited_skeleton_among_candidates) and its refitted L / L_star
        (deposited_skeleton_L_over_L_star), class, D witness (with L / L_star); tau_C is the
        truncation threshold used, tau_L_own the level's own TAU_L (recorded, not used). The
        earlier-rule fields of perturb_d_v5lex.score_pair are dropped.
        <out>/v5lex/summary.json: per-sample and pooled counts (overall / mass_action /
        saturating), classes per kinetic class, loss = 1 - pooled overall / 97 (97 the control's
        pooled V5lex count), equations lost and gained relative to the control's V5lex verdicts
        (runs/perturb-e/control/v5lex/m201/pairs.jsonl, config_id fd8-m201), data provenance,
        random seeds (members_by_sample), script sha256.

No fit is run; neither pysr nor roadrunner is imported.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Sequence

import srcontrol.perturb_d_v5lex as v5
from srcontrol.recovery import REPO_ROOT
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_e_level_score.py"
SCRIPT_FILES = {
    THIS_FILE: "level score driver (this file)",
    "srcontrol/perturb_d_v5lex.py": ("V5lex functions, imported unchanged (data_provenance, "
                                     "build_tasks, unit, _per_sample)"),
    "srcontrol/pooled_score.py": "own-threshold pooled_score.json; select_floor, truncate_expr, "
                                 "verify_manifest, sample_seed_from_meta",
    "srcontrol/perturb_c_bm_score.py": "own-threshold pooled_score.json for BIOMD0000001047, 900",
    "srcontrol/recovery.py": "skeleton, recovered",
    "srcontrol/score.py": "to_sympy, target_variance, _clean",
    "srcontrol/gap_report.py": "deposited_losses (L_dep, L_star)",
    "srcontrol/pool.py": "imported by perturb_d_v5lex and pooled_score",
    "srcontrol/identifiability.py": "imported by gap_report (TAU_DETECT, assess_equation)",
    "srcontrol/perturb_c_models_pin.py": "runs/perturb-c/models/ manifest check (data provenance)",
}
CONTROL_ID = "fd8-m201"
CONTROL_LEVEL = REPO_ROOT / "runs" / "perturb-e" / "control" / CONTROL_ID
THRESHOLDS = CONTROL_LEVEL / "thresholds.json"
ADOPTED = REPO_ROOT / "runs" / "perturb-e" / "control" / "adopted.json"
ADOPTED_THRESHOLDS_SHA256 = "ce46692e326392e2b6acf0a4f311ca120805dfeed1b4a8fcffd45c4353413482"
CONTROL_PAIRS = REPO_ROOT / "runs" / "perturb-e" / "control" / "v5lex" / "m201" / "pairs.jsonl"
OUT_ROOT = REPO_ROOT / "runs" / "perturb-e"
FROZEN_ROOT = REPO_ROOT / "runs" / "perturb-e" / "control"
DENOM_LOSS = 97
N_PAIRS = 111
PROCESSES = 10
RESTARTS = 4
# (source, data dir, fits dir, score dir, scoring module, models, own target_error.json)
PARTS = (("a", "data", "fits", "score", "srcontrol.pooled_score", v5.DATA_MODELS,
          "target_error.json"),
         ("b", "data-bm", "fits-bm", "score-bm", "srcontrol.perturb_c_bm_score", v5.BM_MODELS,
          "data-bm/target_error.json"))
RULE_DIR = "rule-relative-k1"
DROP = ("earlier", "floor_earlier")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_sha256() -> dict:
    return {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------


def load_thresholds() -> dict:
    """Frozen TAU_C of the control; refused if the file's sha256 differs from adopted.json
    (and from ADOPTED_THRESHOLDS_SHA256)."""
    adopted = json.loads(ADOPTED.read_text())
    rec = next(c for c in adopted["controls"] if c["config_id"] == CONTROL_ID)
    sha = sha256_file(THRESHOLDS)
    if sha != rec["thresholds_sha256"] or sha != ADOPTED_THRESHOLDS_SHA256:
        raise SystemExit(f"{v5.rel(THRESHOLDS)} sha256 {sha} != adopted.json "
                         f"{rec['thresholds_sha256']} / {ADOPTED_THRESHOLDS_SHA256}")
    doc = json.loads(THRESHOLDS.read_text())
    tau = {}
    for p in doc["pairs"]:
        key = (int(p["sample"][1:]), p["model_id"], p["variable"])
        if key in tau:
            raise SystemExit(f"duplicate thresholds pair {key}")
        tau[key] = float(p["TAU_C"])
    if len(tau) != N_PAIRS:
        raise SystemExit(f"{len(tau)} pairs in {v5.rel(THRESHOLDS)}, expected {N_PAIRS}")
    return {"sha256": sha, "tau_C": tau}


def resolve(arg: str | Path) -> Path:
    p = Path(arg)
    return (p if p.is_absolute() else REPO_ROOT / p).resolve()


def check_out(out: Path) -> None:
    if OUT_ROOT.resolve() not in out.parents:
        raise SystemExit(f"--out must be under {v5.rel(OUT_ROOT)}; got {out}")
    if out == FROZEN_ROOT.resolve() or FROZEN_ROOT.resolve() in out.parents:
        raise SystemExit(f"--out must not be under {v5.rel(FROZEN_ROOT)}; got {v5.rel(out)}")


def run_dirs(level: Path, fits: str, seed: int) -> list[Path]:
    j = seed - 80000
    return [level / fits / f"c13-rs{j + 10 * r}-s{seed}" for r in range(RESTARTS)]


def own_threshold_scores(level: Path, out: Path) -> dict:
    """Own-threshold pooled_score.json of the level (srcontrol.pooled_score 8 models,
    srcontrol.perturb_c_bm_score 1047/900; relative k 1; --thresholds-key-by-seed)."""
    res = {}
    out.mkdir(parents=True, exist_ok=True)
    for part, _data, fits, score_dir, module, models, te in PARTS:
        thr = level / te
        if not thr.is_file():
            raise SystemExit(f"no own target_error.json {v5.rel(thr)}")
        pools = []
        for seed in (int(s[1:]) for s in v5.SAMPLES):
            pools += ["--pool", *[v5.rel(r) for r in run_dirs(level, fits, seed)]]
        dest = out / score_dir / RULE_DIR
        cmd = [sys.executable, "-m", module, *pools, "--out", v5.rel(dest), "--thresholds",
               v5.rel(thr), "--selection-rule", "relative", "--k", "1.0",
               "--thresholds-key-by-seed", "--models", *models]
        log = out / f"{score_dir}.log"
        t0 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"{module} -> {v5.rel(dest)} exit {rc} ({time.time() - t0:.0f} s)", flush=True)
        if rc != 0:
            raise SystemExit(f"{module} failed; see {v5.rel(log)}")
        js = dest / "pooled_score.json"
        res[part] = {"module": module, "command": " ".join([".venv/bin/python", *cmd[1:]]),
                     "exit_code": rc, "log": v5.rel(log), "pooled_score_json": v5.rel(js),
                     "pooled_score_json_sha256": sha256_file(js),
                     "own_target_error": v5.rel(thr), "own_target_error_sha256": sha256_file(thr),
                     "wall_s": time.time() - t0}
    return res


def build_tasks(level: Path, own: dict, thr: dict) -> tuple[list[dict], dict, list[dict]]:
    """One-equation V5lex tasks with tau replaced by TAU_C; random seeds through v5.build_tasks."""
    cfg = {"config_id": f"level:{v5.rel(level)}", "group": "level-score", "label": v5.rel(level),
           "rows_per_equation": 0,
           "sources": {"a": own["a"]["pooled_score_json"], "b": own["b"]["pooled_score_json"]}}
    pool_tasks, members = v5.build_tasks([cfg])
    by_part = {p[0]: p for p in PARTS}
    tasks, seen, tau_rows = [], set(), []
    for pt in pool_tasks:
        part, data, fits = by_part[pt["source"]][:3]
        seed = int(pt["sample_seed"])
        if pt["pool"] != f"s{seed}" or pt["pool"] not in v5.SAMPLES:
            raise SystemExit(f"unexpected pool {pt['pool']} seed {seed}")
        want_sample = v5.rel(level / data / pt["pool"])
        if pt["sample_path"] != want_sample:
            raise SystemExit(f"pool {pt['pool']} ({part}): sample {pt['sample_path']} != "
                             f"{want_sample}")
        want_runs = [v5.rel(r) for r in run_dirs(level, fits, seed)]
        if pt["members"] != want_runs:
            raise SystemExit(f"pool {pt['pool']} ({part}): members {pt['members']} != {want_runs}")
        for e in pt["equations"]:
            key = (seed, e["model_id"], e["variable"])
            if key in seen:
                raise SystemExit(f"duplicate pair {key}")
            seen.add(key)
            if key not in thr["tau_C"]:
                raise SystemExit(f"pair {key} has no TAU_C in {v5.rel(THRESHOLDS)}")
            e2 = copy.deepcopy(e)
            tau_own = float(e2["thresholds_applied"]["tau"])
            tau_c = thr["tau_C"][key]
            e2["thresholds_applied"]["tau"] = tau_c
            tau_rows.append({"key": key, "tau_L_own": tau_own, "tau_C": tau_c})
            tasks.append({**{k: v for k, v in pt.items() if k != "equations"},
                          "index": len(tasks), "equations": [e2], "tau_L_own": tau_own})
    if seen != set(thr["tau_C"]):
        missing = sorted(set(thr["tau_C"]) - seen)
        raise SystemExit(f"{len(seen)} level pairs; thresholds pairs missing in the level: "
                         f"{missing[:5]}")
    return tasks, members[cfg["config_id"]], tau_rows


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------


def _ratio(a, b):
    if a is None or b is None or not (b > 0) or not math.isfinite(float(a)):
        return None
    return float(a) / float(b)


def pair_row(task: dict, rec: dict) -> dict:
    """Gap-analysis quantities of one pair from perturb_d_v5lex.score_pair's record."""
    r = {k: v for k, v in rec.items() if k not in DROP}
    r["tau_C"] = r.pop("tau_L")
    r["tau_L_own"] = task["tau_L_own"]
    r["tau_C_equals_tau_L_own"] = r["tau_C"] == task["tau_L_own"]
    L_star = r["L_star"]
    sel = r.get("selected") or {}
    r["selected_n_params"] = sel.get("n_params")
    r["selected_node_count"] = sel.get("node_count")
    r["selected_L"] = sel.get("L")
    r["selected_L_over_L_star"] = _ratio(sel.get("L"), L_star)
    r["deposited_skeleton_among_candidates"] = bool(r["truth_present"])
    r["deposited_skeleton_L_over_L_star"] = r["truth_L_over_L_star"]
    if r.get("d_witness") is not None:
        r["d_witness"] = {**r["d_witness"],
                          "L_over_L_star": _ratio(r["d_witness"]["L"], L_star)}
    return r


def run_tasks(tasks: list[dict], processes: int, t0: float) -> list[dict]:
    results: dict[int, dict] = {}
    by_index = {t["index"]: t for t in tasks}

    def take(n, i, res):
        if len(res) != 1:
            raise SystemExit(f"task {i}: {len(res)} rows")
        results[i] = pair_row(by_index[i], res[0])
        if n % 20 == 0 or n == len(tasks):
            print(f"{n}/{len(tasks)} pairs ({time.time() - t0:.0f} s)", flush=True)

    if processes <= 1:
        for n, t in enumerate(tasks, 1):
            take(n, *v5.unit(t))
    else:
        with Pool(processes) as p:
            for n, (i, res) in enumerate(p.imap_unordered(v5.unit, tasks, chunksize=1), 1):
                take(n, i, res)
    return [results[i] for i in sorted(results)]


def control_pairs() -> dict:
    return {(r["pool"], r["model_id"], r["variable"]): r
            for r in map(json.loads, open(CONTROL_PAIRS)) if r["config_id"] == CONTROL_ID}


def summarize(level: Path, rows: list[dict], members: dict) -> dict:
    if len(rows) != N_PAIRS or {r["pool"] for r in rows} != set(v5.SAMPLES):
        raise SystemExit(f"{len(rows)} pairs, samples {sorted({r['pool'] for r in rows})}")
    per, pool = v5._per_sample(rows, lambda r: r["verdict"])
    classes = {}
    for kc in ("mass_action", "saturating", "overall"):
        sub = [r for r in rows if kc == "overall" or r["kinetic_class"] == kc]
        classes[kc] = {c: sum(r["class"] == c for r in sub) for c in v5.CLASS_NAMES}
        classes[kc]["n"] = len(sub)
    ctrl = control_pairs()
    if len(ctrl) != N_PAIRS:
        raise SystemExit(f"{len(ctrl)} control V5lex pairs, expected {N_PAIRS}")
    lost, gained = [], []
    for r in rows:
        c = ctrl[(r["pool"], r["model_id"], r["variable"])]["verdict"]
        item = {"pool": r["pool"], "model_id": r["model_id"], "variable": r["variable"],
                "kinetic_class": r["kinetic_class"], "class": r["class"]}
        if c and not r["verdict"]:
            lost.append(item)
        if r["verdict"] and not c:
            gained.append(item)
    return {"level": v5.rel(level), "n_pairs": len(rows),
            "rows_per_equation": sorted({r["n_rows"] for r in rows}),
            "per_sample": per, "pooled": pool, "denominator_pairs": dict(v5.DENOM),
            "loss": 1 - pool["overall"] / DENOM_LOSS, "loss_denominator": DENOM_LOSS,
            "classes": classes,
            "control_v5lex_pairs": f"{v5.rel(CONTROL_PAIRS)} config_id {CONTROL_ID}",
            "equations_lost": lost, "equations_gained": gained,
            "n_lost": len(lost), "n_gained": len(gained),
            "tau_C_equals_tau_L_own": sum(r["tau_C_equals_tau_L_own"] for r in rows),
            "selection_errors": sum(1 for r in rows if (r.get("selected") or {}).get("error")),
            "conversion_errors": sum(r["conversion_errors"] for r in rows),
            "members_by_sample": members}


def score(level: Path, out: Path, processes: int = PROCESSES, command: str | None = None) -> dict:
    t0 = time.time()
    check_out(out)
    rec1 = v5.data_provenance()
    thr = load_thresholds()
    lj = level / "level.json"
    level_rows = json.loads(lj.read_text()).get("rows_per_equation") if lj.is_file() else None
    own = own_threshold_scores(level, out)
    tasks, members, tau_rows = build_tasks(level, own, thr)
    print(f"data provenance: data {rec1['manifest_hash'][:12]} models "
          f"{rec1['models_manifest_hash'][:12]}; {len(tasks)} pairs; {processes} processes",
          flush=True)
    rows = run_tasks(tasks, processes, t0)
    rows_eq = sorted({r["n_rows"] for r in rows})
    if level_rows is not None and rows_eq != [int(level_rows)]:
        raise SystemExit(f"rows per equation {rows_eq} != level.json {level_rows}")
    summ = summarize(level, rows, members)
    vdir = out / "v5lex"
    vdir.mkdir(parents=True, exist_ok=True)
    with open(vdir / "pairs.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(_clean(r)) + "\n")
    doc = {"written_at_utc": v5.now_utc(),
           "command": command or (f".venv/bin/python -m srcontrol.perturb_e_level_score score "
                                  f"--level {v5.rel(level)} --out {v5.rel(out)}"),
           "definitions": __doc__, "tau": v5.TAU, "lm": v5.LM, "data_provenance": rec1,
           "thresholds_file": v5.rel(THRESHOLDS), "thresholds_sha256": thr["sha256"],
           "adopted_file": v5.rel(ADOPTED),
           "level_json_rows_per_equation": level_rows,
           "own_threshold_scores": own,
           "script_sha256": current_sha256(),
           "processes": processes, "pairs_file": v5.rel(vdir / "pairs.jsonl"),
           "wall_s": time.time() - t0, **summ}
    v5.write_json(vdir / "summary.json", doc)
    print(f"pooled {doc['pooled']} loss {doc['loss']:.6f} lost {doc['n_lost']} gained "
          f"{doc['n_gained']} tau_C==tau_L_own {doc['tau_C_equals_tau_L_own']}/{len(rows)}; "
          f"wrote {v5.rel(vdir / 'summary.json')} ({time.time() - t0:.0f} s)", flush=True)
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_e_level_score")
    ap.add_argument("cmd", choices=("score",))
    ap.add_argument("--level")
    ap.add_argument("--out")
    ap.add_argument("--processes", type=int, default=PROCESSES)
    a = ap.parse_args(argv)
    if not a.level:
        ap.error("--level is required")
    level = resolve(a.level)
    out = resolve(a.out) if a.out else level
    score(level, out, a.processes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
