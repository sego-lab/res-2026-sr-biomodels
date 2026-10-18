"""perturb-e replicate score: the control's variance replicates under V5lex.

    .venv/bin/python -m srcontrol.perturb_e_replicate_score score --rep <1|2> [--processes n]
    .venv/bin/python -m srcontrol.perturb_e_replicate_score summary

Port of srcontrol/perturb_d_replicate_score.py to perturb-e. Replicate m in {1, 2} lives at
runs/perturb-e/control/fd8-m201/reps/m<m>/ (fits/, fits-bm/, c13-rs<j + 10r + 100m>-s8000j,
j = 7, 8, 9, r = 0..3) and is scored on the unchanged control samples
runs/perturb-e/control/fd8-m201/data/s8000j and data-bm/s8000j. Functions of
srcontrol.perturb_e_level_score (load_thresholds, run_tasks, summarize, own pooled-score command
pattern, CONTROL_LEVEL) and srcontrol.perturb_d_v5lex are imported unchanged; only the
member-run function (random_state j + 10r + 100m) and the task builder that uses it are new.
score    own-threshold pooled_score.json from the control's own target_error.json and
         data-bm/target_error.json (pools and target variance input to V5lex only; their verdicts
         are not reported), out reps/m<m>/score/rule-relative-k1, score-bm/rule-relative-k1; then
         V5lex with the control's frozen TAU_C, out reps/m<m>/v5lex/{pairs.jsonl,summary.json}.
summary  reps/summary.json: m = 0 (stored control V5lex rows), 1, 2; per-sample and pooled
         overall / mass_action / saturating, classes, verdict differences per pair relative to
         m = 0; sd (n - 1) of the pooled overall count over m in {0, 1, 2}.
Writes only under runs/perturb-e/control/fd8-m201/reps/.
Control replicates are never pooled into a reported front and never select a better-scoring run.
No fit is run; neither pysr nor roadrunner is imported.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import subprocess
import sys
import time
from typing import Sequence

import srcontrol.perturb_d_v5lex as v5
import srcontrol.perturb_e_level_score as ls
from srcontrol.recovery import REPO_ROOT
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_e_replicate_score.py"
LEVEL = ls.CONTROL_LEVEL
REPS = LEVEL / "reps"
SEEDS = tuple(int(s[1:]) for s in v5.SAMPLES)
PROCESSES = 5


def rep_dir(m: int):
    return REPS / f"m{m}"


def run_dirs_rep(m: int, fits: str, seed: int):
    j = seed - 80000
    return [rep_dir(m) / fits / f"c13-rs{j + 10 * r + 100 * m}-s{seed}" for r in range(ls.RESTARTS)]


def members_rep(m: int, fits: str, seed: int) -> list[dict]:
    """Member runs of a sample at random_state j + 10r + 100m, run_meta checked, sample path
    checked to be the control sample."""
    j = seed - 80000
    out = []
    for r, run in enumerate(run_dirs_rep(m, fits, seed)):
        rs = j + 10 * r + 100 * m
        meta = json.loads((run / "run_meta.json").read_text())
        if int(meta["random_state"]) != rs or int(meta["sample"]["seed"]) != seed:
            raise SystemExit(f"{run}: run_meta random_state {meta['random_state']} seed "
                             f"{meta['sample']['seed']} expected {rs}, {seed}")
        data = "data" if fits == "fits" else "data-bm"
        want = f"{v5.rel(LEVEL)}/{data}/s{seed}"
        got = str(meta["sample"].get("path") or meta["sample"].get("dir"))
        if got.rstrip("/") != want:
            raise SystemExit(f"{run}: sample path {got} != {want}")
        out.append({"run": v5.rel(run), "restart": r, "random_state": rs, "sample_seed": seed,
                    "root_seed": meta["sample"]["seed"]})
    return out


def own_scores_rep(m: int) -> dict:
    """Own-threshold pooled_score.json (control's own target_error files) over the replicate runs."""
    out = rep_dir(m)
    res = {}
    for part, _data, fits, score_dir, module, models, te in ls.PARTS:
        thr = LEVEL / te
        pools = []
        for seed in SEEDS:
            members_rep(m, fits, seed)  # random-seed check before scoring
            pools += ["--pool", *[v5.rel(r) for r in run_dirs_rep(m, fits, seed)]]
        dest = out / score_dir / ls.RULE_DIR
        cmd = [sys.executable, "-m", module, *pools, "--out", v5.rel(dest), "--thresholds",
               v5.rel(thr), "--selection-rule", "relative", "--k", "1.0",
               "--thresholds-key-by-seed", "--models", *models]
        out.mkdir(parents=True, exist_ok=True)
        log = out / f"{score_dir}.log"
        t0 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"m{m}: {module} -> {v5.rel(dest)} exit {rc} ({time.time() - t0:.0f} s)", flush=True)
        if rc != 0:
            raise SystemExit(f"{module} failed; see {v5.rel(log)}")
        js = dest / "pooled_score.json"
        res[part] = {"module": module, "command": " ".join([".venv/bin/python", *cmd[1:]]),
                     "exit_code": rc, "log": v5.rel(log), "pooled_score_json": v5.rel(js),
                     "pooled_score_json_sha256": ls.sha256_file(js),
                     "own_target_error": v5.rel(thr), "own_target_error_sha256": ls.sha256_file(thr),
                     "wall_s": time.time() - t0}
    return res


def build_tasks_rep(m: int, own: dict, thr: dict):
    """One-equation V5lex tasks with tau replaced by TAU_C (as ls.build_tasks), member runs at
    random_state j + 10r + 100m."""
    cfg = {"config_id": f"replicate:m{m}", "group": "replicate", "label": v5.rel(rep_dir(m)),
           "rows_per_equation": 0,
           "sources": {"a": own["a"]["pooled_score_json"], "b": own["b"]["pooled_score_json"]}}
    pool_tasks, members = v5.build_tasks([cfg])
    by_part = {p[0]: p for p in ls.PARTS}
    tasks, seen = [], set()
    for pt in pool_tasks:
        part, data, fits = by_part[pt["source"]][:3]
        seed = int(pt["sample_seed"])
        if pt["pool"] != f"s{seed}" or pt["pool"] not in v5.SAMPLES:
            raise SystemExit(f"unexpected pool {pt['pool']} seed {seed}")
        want_sample = v5.rel(LEVEL / data / pt["pool"])
        if pt["sample_path"] != want_sample:
            raise SystemExit(f"pool {pt['pool']} ({part}): sample {pt['sample_path']} != {want_sample}")
        want_runs = [x["run"] for x in members_rep(m, fits, seed)]
        if pt["members"] != want_runs:
            raise SystemExit(f"pool {pt['pool']} ({part}): members {pt['members']} != {want_runs}")
        for e in pt["equations"]:
            key = (seed, e["model_id"], e["variable"])
            if key in seen:
                raise SystemExit(f"duplicate pair {key}")
            seen.add(key)
            if key not in thr["tau_C"]:
                raise SystemExit(f"pair {key} has no TAU_C")
            e2 = copy.deepcopy(e)
            tau_own = float(e2["thresholds_applied"]["tau"])
            e2["thresholds_applied"]["tau"] = thr["tau_C"][key]
            tasks.append({**{k: v for k, v in pt.items() if k != "equations"},
                          "index": len(tasks), "equations": [e2], "tau_L_own": tau_own})
    if seen != set(thr["tau_C"]):
        raise SystemExit(f"{len(seen)} pairs; thresholds pairs missing: "
                         f"{sorted(set(thr['tau_C']) - seen)[:5]}")
    return tasks, members[cfg["config_id"]]


def current_sha256() -> dict:
    d = ls.current_sha256()
    d[THIS_FILE] = ls.sha256_file(REPO_ROOT / THIS_FILE)
    return d


def score_rep(m: int, processes: int = PROCESSES) -> dict:
    t0 = time.time()
    rec1 = v5.data_provenance()
    thr = ls.load_thresholds()
    out = rep_dir(m)
    own = own_scores_rep(m)
    tasks, members = build_tasks_rep(m, own, thr)
    if len(tasks) != ls.N_PAIRS:
        raise SystemExit(f"{len(tasks)} pairs, expected {ls.N_PAIRS}")
    rows = ls.run_tasks(tasks, processes, t0)
    summ = ls.summarize(out, rows, members)
    vdir = out / "v5lex"
    vdir.mkdir(parents=True, exist_ok=True)
    with open(vdir / "pairs.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(_clean(r)) + "\n")
    doc = {"replicate_m": m, "random_state": "j + 10r + %d" % (100 * m),
           "written_at_utc": v5.now_utc(),
           "command": f".venv/bin/python -m srcontrol.perturb_e_replicate_score score --rep {m}",
           "tau": v5.TAU, "lm": v5.LM, "data_provenance": rec1, "samples": v5.rel(LEVEL),
           "thresholds_file": v5.rel(ls.THRESHOLDS), "thresholds_sha256": thr["sha256"],
           "own_threshold_scores": own,
           "script_sha256": current_sha256(),
           "processes": processes, "pairs_file": v5.rel(vdir / "pairs.jsonl"),
           "wall_s": time.time() - t0, **summ}
    v5.write_json(vdir / "summary.json", doc)
    print(f"m{m}: pooled {doc['pooled']} lost {doc['n_lost']} gained {doc['n_gained']}; "
          f"wrote {v5.rel(vdir / 'summary.json')}", flush=True)
    return doc


def summary() -> int:
    data_provenance = v5.data_provenance()
    ctrl = list(ls.control_pairs().values())
    if len(ctrl) != ls.N_PAIRS:
        raise SystemExit(f"{len(ctrl)} control pairs")
    per0, pool0 = v5._per_sample(ctrl, lambda r: r["verdict"])
    classes0 = {}
    for kc in ("mass_action", "saturating", "overall"):
        sub = [r for r in ctrl if kc == "overall" or r["kinetic_class"] == kc]
        classes0[kc] = {c: sum(r["class"] == c for r in sub) for c in v5.CLASS_NAMES}
        classes0[kc]["n"] = len(sub)
    if (pool0["mass_action"], pool0["saturating"]) != (60, 37):
        raise SystemExit(f"stored control pooled {pool0}, expected 60/37")
    rows = [{"m": 0, "random_state": "j + 10r (stored control)",
             "v5lex": {"per_sample": per0, "pooled": pool0, "n_pairs": len(ctrl),
                       "classes": classes0, "equations_lost": [], "equations_gained": [],
                       "n_lost": 0, "n_gained": 0},
             "source": v5.rel(ls.CONTROL_PAIRS) + f" config_id {ls.CONTROL_ID}"}]
    for m in (1, 2):
        v = json.loads((rep_dir(m) / "v5lex" / "summary.json").read_text())
        if v["n_pairs"] != ls.N_PAIRS or v["replicate_m"] != m:
            raise SystemExit(f"m{m}: summary has {v['n_pairs']} pairs")
        rows.append({"m": m, "random_state": "j + 10r + %d" % (100 * m),
                     "v5lex": {"per_sample": v["per_sample"], "pooled": v["pooled"],
                               "n_pairs": v["n_pairs"], "classes": v["classes"],
                               "equations_lost": v["equations_lost"],
                               "equations_gained": v["equations_gained"],
                               "n_lost": v["n_lost"], "n_gained": v["n_gained"]},
                     "source": v5.rel(rep_dir(m) / "v5lex" / "summary.json")})
    vals = [r["v5lex"]["pooled"]["overall"] for r in rows]
    sd = {"values_m0_m1_m2": vals, "mean": statistics.mean(vals),
          "sd_n_minus_1": statistics.stdev(vals), "sd_population": statistics.pstdev(vals),
          "range": max(vals) - min(vals)}
    doc = {"written_at_utc": v5.now_utc(),
           "command": ".venv/bin/python -m srcontrol.perturb_e_replicate_score summary",
           "denominator": dict(v5.DENOM), "rows": rows, "sd_of_pooled_overall": sd,
           "verdict_differences_reference": "m = 0 stored control V5lex verdicts",
           "data_provenance": {k: data_provenance[k] for k in (
               "manifest_hash", "verify_manifest_exit_code", "models_manifest_hash",
               "models_manifest_verify_exit_code")},
           "sha256": current_sha256()}
    v5.write_json(REPS / "summary.json", doc)
    print(json.dumps({"pooled": [(r["m"], r["v5lex"]["pooled"]) for r in rows], "sd": sd}, indent=1),
          flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_e_replicate_score")
    ap.add_argument("cmd", choices=("score", "summary"))
    ap.add_argument("--rep", type=int, choices=(1, 2))
    ap.add_argument("--processes", type=int, default=PROCESSES)
    a = ap.parse_args(argv)
    if a.cmd == "summary":
        return summary()
    if not a.rep:
        ap.error("--rep is required")
    score_rep(a.rep, a.processes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
