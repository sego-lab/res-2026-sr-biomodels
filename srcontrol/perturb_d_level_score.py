"""perturb-d level score: V5lex test of one level directory.

    .venv/bin/python -m srcontrol.perturb_d_level_score score --level <dir> [--out <dir>]
    .venv/bin/python -m srcontrol.perturb_d_level_score score-ctrl --level <dir> [--out <dir>]

A level directory has the early-window layout (template runs/perturb-d/early/m101-n40): data/<sample>,
data-bm/<sample>, fits/c13-rs<rs>-s<seed>, fits-bm/c13-rs<rs>-s<seed>, 4 restarts per sample at
random_state j + 10r (sample seed 8000j, r = 0..3). --out (default: the level directory) receives
v5lex/ and score-ctrl*/.

score  The V5lex functions of srcontrol.perturb_d_v5lex are imported unchanged (deposited_losses,
       refit, lex_front, select_floor, evaluate, outcome_class). Per (sample, equation) pair of the
       control's frozen thresholds file: every hall-of-fame row of the 4 member runs is
       mapped to its canonical skeleton and refitted on the level's own rows; L_dep and L_star come
       from the level's own samples; the floor is (1 + 1e-3) L_star; canonical truncation uses the
       control's frozen TAU_C of the same (sample, model, equation)
       (runs/perturb-d/control/m101-n40/thresholds.json, refused if its sha256 differs from
       runs/perturb-d/control/adopted.json), not the level's own e. Verdict and class R/D/S/F/O as
       perturb_d_v5lex. var(y) is srcontrol.score.target_variance of the level's sample. Writes
       <out>/v5lex/summary.json and <out>/v5lex/pairs.jsonl. loss = 1 - pooled overall / 97.
score-ctrl  perturb-c's form beside the V5lex score: srcontrol.pooled_score (8 data/models.json
       models) and srcontrol.perturb_c_bm_score (BIOMD0000001047, 900), relative k = 1, output
       step, --thresholds the control's runs/perturb-d/early/m101-n40/target_error.json and
       data-bm/target_error.json, --thresholds-key-by-seed; into <out>/score-ctrl and
       <out>/score-ctrl-bm. Decides nothing.
"""

from __future__ import annotations

import argparse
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
from srcontrol.gap_report import deposited_losses
from srcontrol.pooled_score import sample_seed_from_meta, select_floor
from srcontrol.recovery import REPO_ROOT, skeleton
from srcontrol.score import _clean, target_variance, to_sympy

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_d_level_score.py"
SCRIPT_FILES = {
    THIS_FILE: "level score driver (this file)",
    "srcontrol/perturb_d_v5lex.py": "V5lex functions, imported unchanged",
    "srcontrol/pooled_score.py": "select_floor, verify_manifest, sample_seed_from_meta; perturb-c form",
    "srcontrol/perturb_c_bm_score.py": "perturb-c form for BIOMD0000001047 and 900",
    "srcontrol/recovery.py": "skeleton, recovered",
    "srcontrol/score.py": "to_sympy, target_variance",
    "srcontrol/gap_report.py": "deposited_losses",
    "srcontrol/pool.py": "imported by perturb_d_v5lex",
}
CONTROL_DIR = "runs/perturb-d/control/m101-n40"
THRESHOLDS = REPO_ROOT / CONTROL_DIR / "thresholds.json"
ADOPTED = REPO_ROOT / "runs" / "perturb-d" / "control" / "adopted.json"
CONTROL_LEVEL = "runs/perturb-d/early/m101-n40"
CONTROL_ID = "m101-n40"
CONTROL_PAIRS = REPO_ROOT / "runs" / "perturb-d" / "v5lex" / "pairs.jsonl"
DENOM_LOSS = 97
PROCESSES = 10
RESTARTS = 4
PARTS = (("a", "data", "fits"), ("b", "data-bm", "fits-bm"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_sha256() -> dict:
    return {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}


def load_thresholds() -> dict:
    """Frozen TAU_C of the control; refused if the file's sha256 differs from adopted.json."""
    adopted = json.loads(ADOPTED.read_text())
    rec = next(c for c in adopted["controls"] if c["config_id"] == CONTROL_ID)
    sha = sha256_file(THRESHOLDS)
    if sha != rec["thresholds_sha256"]:
        raise SystemExit(f"{v5.rel(THRESHOLDS)} sha256 {sha} != adopted.json {rec['thresholds_sha256']}")
    doc = json.loads(THRESHOLDS.read_text())
    return {"sha256": sha, "pairs": doc["pairs"]}


def level_path(arg: str) -> Path:
    p = Path(arg)
    return (p if p.is_absolute() else REPO_ROOT / p).resolve()


def members_of(level: Path, fits: str, seed: int) -> list[dict]:
    """The 4 member runs of a sample (random_state j + 10r) with run_meta checked."""
    j = seed - 80000
    out = []
    for r in range(RESTARTS):
        rs = j + 10 * r
        run = level / fits / f"c13-rs{rs}-s{seed}"
        meta = json.loads((run / "run_meta.json").read_text())
        if int(meta["random_state"]) != rs or int(meta["sample"]["seed"]) != seed:
            raise SystemExit(f"{run}: run_meta random_state {meta['random_state']} seed "
                             f"{meta['sample']['seed']} expected {rs}, {seed}")
        out.append({"run": v5.rel(run), "restart": r, "random_state": rs, "sample_seed": seed})
    return out


def build_tasks(level: Path, thr: dict) -> tuple[list[dict], dict]:
    tasks, members = [], {}
    for pair in thr["pairs"]:
        mid, var, smp = pair["model_id"], pair["variable"], pair["sample"]
        part, data, fits = PARTS[1] if mid in v5.BM_MODELS else PARTS[0]
        seed = int(smp[1:])
        sdir = level / data / smp
        if sample_seed_from_meta(sdir) != seed:
            raise SystemExit(f"{sdir}: meta seed differs from {seed}")
        key = (part, smp)
        if key not in members:
            members[key] = members_of(level, fits, seed)
        tasks.append({"index": len(tasks), "source": part, "pool": smp, "sample_seed": seed,
                      "sample_path": v5.rel(sdir), "model_id": mid, "variable": var,
                      "kinetic_class": pair["kinetic_class"], "tau_C": float(pair["TAU_C"]),
                      "members": [m["run"] for m in members[key]]})
    return tasks, {f"{k[0]}:{k[1]}": v for k, v in members.items()}


def score_pair(t: dict) -> dict:
    import sympy
    mid, var, tau = t["model_id"], t["variable"], t["tau_C"]
    model = v5.model_records()[mid]
    dep = v5.deposited(model, var)
    sdir = REPO_ROOT / t["sample_path"]
    var_y, n_rows = target_variance(sdir, model, var)
    species, X, y = v5.load_xy(t["sample_path"], model, var)
    dl = deposited_losses(dep, species, X, y, var_y)
    L_star = dl["L_star"]
    dep_sk = skeleton(dep, species)
    k_star = len(dep_sk.parameters)
    rec = {"source": t["source"], "pool": t["pool"], "sample_seed": t["sample_seed"],
           "sample_path": t["sample_path"], "model_id": mid, "variable": var,
           "kinetic_class": t["kinetic_class"], "n_rows": n_rows, "target_variance": var_y,
           "tau_C": tau, "L_dep": dl["L_dep"], "L_star": L_star, "k_star": k_star,
           "deposited_skeleton": dep_sk.text, "floor_v5lex": (1 + v5.TAU) * L_star}
    member_rows, vn = [], None
    for run in t["members"]:
        p = REPO_ROOT / run / "hof" / f"{mid}__{var}.json"
        if not p.exists():
            continue
        h = json.loads(p.read_text())
        vn = h["variable_names"]
        member_rows.append((run, h["hall_of_fame"]))
    rec["n_members_with_hof"] = len(member_rows)
    by_sk: dict = {}
    n_conv_err = 0
    for run, rows in member_rows:
        for r in rows:
            try:
                sk = skeleton(to_sympy(r["equation"], vn), species)
            except Exception:
                n_conv_err += 1
                continue
            L_row, c = float(r["loss"]) / var_y, int(r["complexity"])
            b = by_sk.get(sk.text)
            if b is None:
                by_sk[sk.text] = {"sk": sk, "c": c, "L_row": L_row}
            else:
                b["c"] = min(b["c"], c)
                if L_row < b["L_row"]:
                    b["sk"], b["L_row"] = sk, L_row
    refit_rows = []
    for text, b in by_sk.items():
        l0, l1, p, status = v5.refit(b["sk"], species, X, y, var_y)
        n_par = len(b["sk"].parameters)
        refit_rows.append({
            "skeleton": text, "n_params": n_par, "node_count": b["c"],
            "lex": n_par * v5.LEX + b["c"], "loss": l1, "status": status,
            "is_deposited_skeleton": text == dep_sk.text,
            "expr": b["sk"].expr.subs(dict(zip(b["sk"].parameters,
                                                [sympy.Float(v, 17) for v in p])))})
    truth = [r for r in refit_rows if r["is_deposited_skeleton"]]
    rec.update({"n_skeletons": len(by_sk), "conversion_errors": n_conv_err,
                "deposited_skeleton_among_candidates": bool(truth),
                "deposited_skeleton_L_over_L_star": (truth[0]["loss"] / L_star) if truth else None})
    front = v5.lex_front(refit_rows)
    rec["front_size"] = len(front)
    if not front:
        sel = {"error": "empty front" if member_rows else "no hall of fame", "without": False,
               "with": False}
        rec.update({"selected_skeleton": None, "selected_n_params": None,
                    "selected_L_over_L_star": None})
    else:
        i, branch = select_floor(front, 1.0, (1 + v5.TAU) * L_star)
        row = front[i]
        ev = v5.evaluate(row["expr"], dep, species, X, y, tau)
        sel = {"skeleton": row["skeleton"], "n_params": row["n_params"],
               "node_count": row["node_count"], "L": row["loss"], "branch": branch,
               **{k: v for k, v in ev.items() if k != "skeleton"}}
        rec.update({"selected_skeleton": row["skeleton"], "selected_n_params": row["n_params"],
                    "selected_node_count": row["node_count"], "selected_L": row["loss"],
                    "selected_L_over_L_star": row["loss"] / L_star, "branch": branch})
    rec["selected"] = sel
    rec["verdict"] = bool(sel["with"])
    cl, wit = v5.outcome_class(bool(sel["with"]), bool(sel["without"]), refit_rows, k_star, L_star)
    rec["class"] = cl
    rec["d_witness"] = (None if wit is None else
                        {**wit, "L_over_L_star": wit["L"] / L_star})
    return rec


def unit(task: dict) -> tuple[int, dict]:
    return task["index"], score_pair(task)


def pooled(rows: list[dict]) -> dict:
    return v5._per_sample(rows, lambda r: r["verdict"])


def summarize(level: Path, rows: list[dict], members: dict) -> dict:
    per, pool = pooled(rows)
    classes = {}
    for kc in ("mass_action", "saturating", "overall"):
        sub = [r for r in rows if kc == "overall" or r["kinetic_class"] == kc]
        classes[kc] = {c: sum(r["class"] == c for r in sub) for c in v5.CLASS_NAMES}
        classes[kc]["n"] = len(sub)
    ctrl = {(r["pool"], r["model_id"], r["variable"]): r["verdict"]
            for r in map(json.loads, open(CONTROL_PAIRS)) if r["config_id"] == CONTROL_ID}
    lost, gained = [], []
    for r in rows:
        c = ctrl[(r["pool"], r["model_id"], r["variable"])]
        item = {"pool": r["pool"], "model_id": r["model_id"], "variable": r["variable"],
                "kinetic_class": r["kinetic_class"], "class": r["class"]}
        if c and not r["verdict"]:
            lost.append(item)
        if r["verdict"] and not c:
            gained.append(item)
    return {"level": v5.rel(level), "n_pairs": len(rows),
            "per_sample": per, "pooled": pool, "denominator_pairs": dict(v5.DENOM),
            "loss": 1 - pool["overall"] / DENOM_LOSS, "loss_denominator": DENOM_LOSS,
            "classes": classes,
            "control_v5lex_pairs": f"{v5.rel(CONTROL_PAIRS)} config_id {CONTROL_ID}",
            "equations_lost": lost, "equations_gained": gained,
            "n_lost": len(lost), "n_gained": len(gained), "members": members}


def score(level: Path, out: Path, processes: int = PROCESSES) -> dict:
    t0 = time.time()
    rec1 = v5.data_provenance()
    thr = load_thresholds()
    tasks, members = build_tasks(level, thr)
    if len(tasks) != 111:
        raise SystemExit(f"{len(tasks)} pairs in the frozen thresholds, expected 111")
    import srcontrol.perturb_d_level_score as mod  # workers import the module, not __main__
    results: dict = {}
    with Pool(processes) as p:
        for n, (i, res) in enumerate(p.imap_unordered(mod.unit, tasks, chunksize=1), 1):
            results[i] = res
            if n % 20 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)} pairs ({time.time() - t0:.0f} s)", flush=True)
    rows = [results[i] for i in sorted(results)]
    vdir = out / "v5lex"
    vdir.mkdir(parents=True, exist_ok=True)
    with open(vdir / "pairs.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(_clean(r)) + "\n")
    doc = {"constraint": 25, "written_at_utc": v5.now_utc(),
           "command": f".venv/bin/python -m srcontrol.perturb_d_level_score score --level "
                      f"{v5.rel(level)} --out {v5.rel(out)}",
           "definitions": __doc__, "tau": v5.TAU, "lm": v5.LM, **rec1,
           "thresholds_file": v5.rel(THRESHOLDS), "thresholds_sha256": thr["sha256"],
           "script_sha256": current_sha256(),
           "processes": processes, "pairs_file": v5.rel(vdir / "pairs.jsonl"),
           "wall_s": time.time() - t0, **summarize(level, rows, members)}
    v5.write_json(vdir / "summary.json", doc)
    print(f"pooled {doc['pooled']} loss {doc['loss']:.6f} lost {doc['n_lost']} gained "
          f"{doc['n_gained']}; wrote {v5.rel(vdir / 'summary.json')} ({time.time() - t0:.0f} s)",
          flush=True)
    return doc


def score_ctrl(level: Path, out: Path) -> None:
    """perturb-c's form beside the V5lex score; decides nothing."""
    ctrl = REPO_ROOT / CONTROL_LEVEL
    for part, data, fits in PARTS:
        pools, cmd_models = [], None
        for seed in (80007, 80008, 80009):
            runs = [v5.rel(level / fits / f"c13-rs{seed - 80000 + 10 * r}-s{seed}")
                    for r in range(RESTARTS)]
            pools += ["--pool", *runs]
        if part == "a":
            module, models = "srcontrol.pooled_score", v5.DATA_MODELS
            thr = ctrl / "target_error.json"
            dest = out / "score-ctrl"
        else:
            module, models = "srcontrol.perturb_c_bm_score", v5.BM_MODELS
            thr = ctrl / "data-bm" / "target_error.json"
            dest = out / "score-ctrl-bm"
        cmd = [sys.executable, "-m", module, *pools, "--out", v5.rel(dest), "--thresholds",
               v5.rel(thr), "--selection-rule", "relative", "--k", "1.0",
               "--thresholds-key-by-seed", "--models", *models]
        log = out / (dest.name + ".log")
        out.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as fh:
            rc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"{module} -> {v5.rel(dest)} exit {rc}", flush=True)
        if rc != 0:
            raise SystemExit(f"{module} failed; see {v5.rel(log)}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("score", "score-ctrl"))
    ap.add_argument("--level")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if not a.level:
        ap.error("--level is required")
    level = level_path(a.level)
    out = level_path(a.out) if a.out else level
    if a.cmd == "score":
        score(level, out)
    else:
        score_ctrl(level, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
