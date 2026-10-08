"""perturb-d replicate score: the control's variance replicates under V5lex, earlier rule beside.

    .venv/bin/python -m srcontrol.perturb_d_replicate_score score --rep <1|2>
    .venv/bin/python -m srcontrol.perturb_d_replicate_score summary

Replicate m in {1, 2} lives at runs/perturb-d/control/m101-n40/reps/m<m>/ (fits/, fits-bm/,
c13-rs<j + 10r + 100m>-s8000j, j = 7, 8, 9, r = 0..3) and is scored on the unchanged control samples
runs/perturb-d/early/m101-n40/data and data-bm. Functions of srcontrol.perturb_d_level_score
(load_thresholds, unit, summarize) and srcontrol.perturb_d_v5lex are imported unchanged.
score    V5lex with the control's frozen TAU_C as the level score (out reps/m<m>/v5lex/), then the
         earlier rule beside: srcontrol.pooled_score and srcontrol.perturb_c_bm_score, relative,
         k = 1, output step, the control's own target_error.json files, --thresholds-key-by-seed
         (out reps/m<m>/score-own/, score-own-bm/). Decides nothing.
summary  reps/summary.json: m = 0 (stored control), 1, 2; per-sample and pooled overall /
         mass_action / saturating under V5lex and the earlier rule; sd (n - 1) of the pooled overall
         count over m in {0, 1, 2}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from multiprocessing import Pool
from typing import Sequence

import srcontrol.perturb_d_level_score as ls
import srcontrol.perturb_d_v5lex as v5
from srcontrol.recovery import REPO_ROOT
from srcontrol.score import _clean
from srcontrol.pooled_score import sample_seed_from_meta

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_d_replicate_score.py"
REPS = REPO_ROOT / ls.CONTROL_DIR / "reps"
LEVEL = REPO_ROOT / ls.CONTROL_LEVEL
SEEDS = (80007, 80008, 80009)


def rep_dir(m: int):
    return REPS / f"m{m}"


def members_rep(m: int, fits: str, seed: int) -> list[dict]:
    """Member runs of a sample at random_state j + 10r + 100m, run_meta checked, sample path
    checked to be the control sample."""
    j = seed - 80000
    out = []
    for r in range(ls.RESTARTS):
        rs = j + 10 * r + 100 * m
        run = rep_dir(m) / fits / f"c13-rs{rs}-s{seed}"
        meta = json.loads((run / "run_meta.json").read_text())
        if int(meta["random_state"]) != rs or int(meta["sample"]["seed"]) != seed:
            raise SystemExit(f"{run}: run_meta random_state {meta['random_state']} seed "
                             f"{meta['sample']['seed']} expected {rs}, {seed}")
        data = "data" if fits == "fits" else "data-bm"
        want = f"{ls.CONTROL_LEVEL}/{data}/s{seed}"
        got = str(meta["sample"].get("path") or meta["sample"].get("dir"))
        if got.rstrip("/") != want:
            raise SystemExit(f"{run}: sample path {got} != {want}")
        out.append({"run": v5.rel(run), "restart": r, "random_state": rs, "sample_seed": seed,
                    "root_seed": meta["sample"]["seed"]})
    return out


def build_tasks_rep(m: int, thr: dict) -> tuple[list[dict], dict]:
    tasks, members = [], {}
    for pair in thr["pairs"]:
        mid, var, smp = pair["model_id"], pair["variable"], pair["sample"]
        part, data, fits = ls.PARTS[1] if mid in v5.BM_MODELS else ls.PARTS[0]
        seed = int(smp[1:])
        sdir = LEVEL / data / smp
        if sample_seed_from_meta(sdir) != seed:
            raise SystemExit(f"{sdir}: meta seed differs from {seed}")
        key = (part, smp)
        if key not in members:
            members[key] = members_rep(m, fits, seed)
        tasks.append({"index": len(tasks), "source": part, "pool": smp, "sample_seed": seed,
                      "sample_path": v5.rel(sdir), "model_id": mid, "variable": var,
                      "kinetic_class": pair["kinetic_class"], "tau_C": float(pair["TAU_C"]),
                      "members": [x["run"] for x in members[key]]})
    return tasks, {f"{k[0]}:{k[1]}": v for k, v in members.items()}


def current_sha256() -> dict:
    d = ls.current_sha256()
    d[THIS_FILE] = ls.sha256_file(REPO_ROOT / THIS_FILE)
    return d


def score_v5lex(m: int, processes: int = ls.PROCESSES) -> dict:
    t0 = time.time()
    rec1 = v5.data_provenance()
    thr = ls.load_thresholds()
    tasks, members = build_tasks_rep(m, thr)
    if len(tasks) != 111:
        raise SystemExit(f"{len(tasks)} pairs, expected 111")
    results: dict = {}
    with Pool(processes) as p:
        for n, (i, res) in enumerate(p.imap_unordered(ls.unit, tasks, chunksize=1), 1):
            results[i] = res
            if n % 20 == 0 or n == len(tasks):
                print(f"m{m}: {n}/{len(tasks)} pairs ({time.time() - t0:.0f} s)", flush=True)
    rows = [results[i] for i in sorted(results)]
    out = rep_dir(m)
    vdir = out / "v5lex"
    vdir.mkdir(parents=True, exist_ok=True)
    with open(vdir / "pairs.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(_clean(r)) + "\n")
    doc = {"replicate_m": m, "written_at_utc": v5.now_utc(),
           "command": f".venv/bin/python -m srcontrol.perturb_d_replicate_score score --rep {m}",
           "tau": v5.TAU, "lm": v5.LM, **rec1, "samples": v5.rel(LEVEL),
           "thresholds_file": v5.rel(ls.THRESHOLDS), "thresholds_sha256": thr["sha256"],
           "script_sha256": current_sha256(),
           "processes": processes, "pairs_file": v5.rel(vdir / "pairs.jsonl"),
           "wall_s": time.time() - t0, **ls.summarize(out, rows, members)}
    v5.write_json(vdir / "summary.json", doc)
    print(f"m{m}: pooled {doc['pooled']} wrote {v5.rel(vdir / 'summary.json')}", flush=True)
    return doc


def score_own(m: int) -> None:
    out = rep_dir(m)
    for part, data, fits in ls.PARTS:
        pools = []
        for seed in SEEDS:
            pools += ["--pool", *[x["run"] for x in members_rep(m, fits, seed)]]
        if part == "a":
            module, models = "srcontrol.pooled_score", v5.DATA_MODELS
            thr, dest = LEVEL / "target_error.json", out / "score-own"
        else:
            module, models = "srcontrol.perturb_c_bm_score", v5.BM_MODELS
            thr, dest = LEVEL / "data-bm" / "target_error.json", out / "score-own-bm"
        cmd = [sys.executable, "-m", module, *pools, "--out", v5.rel(dest), "--thresholds",
               v5.rel(thr), "--selection-rule", "relative", "--k", "1.0",
               "--thresholds-key-by-seed", "--models", *models]
        log = out / (dest.name + ".log")
        with open(log, "w") as fh:
            fh.write(" ".join(cmd) + "\n")
            fh.flush()
            rc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"m{m}: {module} -> {v5.rel(dest)} exit {rc}", flush=True)
        if rc != 0:
            raise SystemExit(f"{module} failed; see {v5.rel(log)}")


def earlier_counts(base) -> dict:
    """Earlier rule (with-selection counts) summed over the 8-model and BIOMD1047/900 parts."""
    per = {}
    a = json.loads((base[0] / "pooled_score.json").read_text())["counts_per_pool"]
    b = json.loads((base[1] / "pooled_score.json").read_text())["counts_per_pool"]
    for s in SEEDS:
        k = f"s{s}"
        per[k] = {c: a[k]["with"][c] + b[k]["with"][c] for c in ("overall", "mass_action", "saturating")}
    pool = {c: sum(per[f"s{s}"][c] for s in SEEDS) for c in ("overall", "mass_action", "saturating")}
    return {"per_sample": per, "pooled": pool}


def summary() -> None:
    data_provenance = v5.data_provenance()
    rows = []
    s0 = json.loads((REPO_ROOT / "runs/perturb-d/v5lex/summary.json").read_text())
    c0 = next(r for r in s0["rows"] if r["config_id"] == ls.CONTROL_ID)
    e0 = earlier_counts((LEVEL / "score" / "rule-relative-k1", LEVEL / "score-bm" / "rule-relative-k1"))
    rows.append({"m": 0, "random_state": "j + 10r (stored control)",
                 "v5lex": {"per_sample": c0["v5lex"]["per_sample"], "pooled": c0["v5lex"]["pooled"]},
                 "earlier_rule": e0, "source": "runs/perturb-d/v5lex/summary.json (config_id "
                 "m101-n40); runs/perturb-d/early/m101-n40/score/, score-bm/ rule-relative-k1"})
    for m in (1, 2):
        v = json.loads((rep_dir(m) / "v5lex" / "summary.json").read_text())
        e = earlier_counts((rep_dir(m) / "score-own", rep_dir(m) / "score-own-bm"))
        rows.append({"m": m, "random_state": "j + 10r + %d" % (100 * m),
                     "v5lex": {"per_sample": v["per_sample"], "pooled": v["pooled"],
                               "n_pairs": v["n_pairs"], "n_lost": v["n_lost"],
                               "n_gained": v["n_gained"]},
                     "earlier_rule": e, "source": v5.rel(rep_dir(m) / "v5lex" / "summary.json")})
    sd = {}
    for name, get in (("v5lex", lambda r: r["v5lex"]["pooled"]["overall"]),
                      ("earlier_rule", lambda r: r["earlier_rule"]["pooled"]["overall"])):
        vals = [get(r) for r in rows]
        sd[name] = {"values_m0_m1_m2": vals, "mean": statistics.mean(vals),
                    "sd_n_minus_1": statistics.stdev(vals), "sd_population": statistics.pstdev(vals),
                    "range": max(vals) - min(vals)}
    doc = {"written_at_utc": v5.now_utc(),
           "command": ".venv/bin/python -m srcontrol.perturb_d_replicate_score summary",
           "denominator": dict(v5.DENOM), "rows": rows, "sd_of_pooled_overall": sd,
           "data_provenance": {k: data_provenance[k] for k in ("manifest_hash", "verify_manifest_exit_code",
                                     "models_manifest_hash", "models_manifest_verify_exit_code")},
           "sha256": current_sha256()}
    v5.write_json(REPS / "summary.json", doc)
    print(json.dumps({"rows": [(r["m"], r["v5lex"]["pooled"], r["earlier_rule"]["pooled"]) for r in rows],
                      "sd": sd}, indent=1), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("score", "summary"))
    ap.add_argument("--rep", type=int, choices=(1, 2))
    a = ap.parse_args(argv)
    if a.cmd == "summary":
        summary()
    else:
        if not a.rep:
            ap.error("--rep is required")
        score_v5lex(a.rep)
        score_own(a.rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
