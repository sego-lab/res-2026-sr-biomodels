"""perturb-e: V5lex scoring path for perturb-e.

    .venv/bin/python -m srcontrol.perturb_e_v5lex score
    .venv/bin/python -m srcontrol.perturb_e_v5lex score-m201

Calls srcontrol.perturb_d_v5lex functions unchanged (data_provenance, build_tasks, unit,
summarize_config) on a configuration list supplied here; perturb_d_v5lex.score() is hard-wired to
perturb-d's 39 configurations and its output paths, so it is not called.

score: the round-1 candidates fd2-t2, fd8-t2, fd6-t2, each from its own-threshold
pooled_score.json files (runs/perturb-e/control/<c>/score{,-bm}/rule-relative-k1). Writes
runs/perturb-e/control/v5lex/pairs.jsonl and scores.json. The earlier rule's fields that
perturb_d_v5lex computes are dropped from scores.json (the earlier rule decides nothing and is not
reported).

score-m201: the round-2 candidates fd8-m201, fd6-m201, each from its own-threshold
pooled_score.json files; M, N and rows per equation are read from the candidate's level.json (201,
20, 3980). Writes runs/perturb-e/control/v5lex/m201/pairs.jsonl and scores.json; the round-1
outputs of score are not touched.

Script sha256: this wrapper, the summary script (srcontrol/perturb_e_summary.py) and the files of
srcontrol.perturb_d_v5lex.SCRIPT_FILES (the V5lex module and the shared modules it calls),
recorded in scores.json.
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from typing import Sequence

import srcontrol.perturb_d_v5lex as v5
from srcontrol.recovery import REPO_ROOT

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_e_v5lex.py"
OUT = REPO_ROOT / "runs" / "perturb-e" / "control"
PROCESSES = 10
CANDIDATES = ("fd2-t2", "fd8-t2", "fd6-t2")
CANDIDATES_M201 = ("fd8-m201", "fd6-m201")
V5_OUT = OUT / "v5lex"
V5_OUT_M201 = V5_OUT / "m201"
SCRIPT_FILES = {
    THIS_FILE: "perturb-e V5lex wrapper (candidate scoring)",
    "srcontrol/perturb_e_summary.py": "candidate summary script (summary.json)",
    **v5.SCRIPT_FILES,
}


def current_sha256() -> dict:
    return {f: v5.sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}


def run_units(tasks: list[dict], processes: int) -> list[dict]:
    results: dict[int, list[dict]] = {}
    with Pool(processes) as p:
        for i, res in p.imap_unordered(v5.unit, tasks, chunksize=1):
            results[i] = res
    return [r for i in sorted(results) for r in results[i]]


def candidate_config(c: str) -> dict:
    lv = json.loads((OUT / c / "level.json").read_text())
    base = f"runs/perturb-e/control/{c}"
    return {"config_id": c, "group": "round1", "label": c, "M": 101, "N": 40, "P": 25.0, "d": 1,
            "rows_per_equation": 3960, "level_json_rows": lv.get("rows_per_equation"),
            "sources": {"a": f"{base}/score/rule-relative-k1/pooled_score.json",
                        "b": f"{base}/score-bm/rule-relative-k1/pooled_score.json"}}


def candidate_config_m201(c: str) -> dict:
    lv = json.loads((OUT / c / "level.json").read_text())
    base = f"runs/perturb-e/control/{c}"
    return {"config_id": c, "group": "round2", "label": c, "M": lv["M"], "N": lv["N"],
            "P": float(lv["P"]), "d": lv["d"], "rows_per_equation": lv["rows_per_equation"],
            "level_json_rows": lv["rows_per_equation"],
            "sources": {"a": f"{base}/score/rule-relative-k1/pooled_score.json",
                        "b": f"{base}/score-bm/rule-relative-k1/pooled_score.json"}}


def score(processes: int = PROCESSES) -> int:
    return _score([candidate_config(c) for c in CANDIDATES], V5_OUT,
                  ".venv/bin/python -m srcontrol.perturb_e_v5lex score", processes)


def score_m201(processes: int = PROCESSES) -> int:
    return _score([candidate_config_m201(c) for c in CANDIDATES_M201], V5_OUT_M201,
                  ".venv/bin/python -m srcontrol.perturb_e_v5lex score-m201", processes)


def _score(cfgs: list[dict], out_dir, command: str, processes: int) -> int:
    t0 = time.time()
    rec1 = v5.data_provenance()
    tasks, members = v5.build_tasks(cfgs)
    pairs = run_units(sorted(tasks, key=lambda t: t["index"]), processes)
    rows = []
    for cfg in cfgs:
        cfg_pairs = [r for r in pairs if r["config_id"] == cfg["config_id"]]
        rows_eq = {r["n_rows"] for r in cfg_pairs}
        if rows_eq != {cfg["rows_per_equation"]}:
            raise SystemExit(f"{cfg['config_id']}: rows per equation {sorted(rows_eq)}")
        row = v5.summarize_config(cfg, cfg_pairs, members[cfg["config_id"]])
        row.pop("earlier_rule")
        rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "pairs.jsonl", "w") as fh:
        for r in pairs:
            r = {k: v for k, v in r.items() if k not in ("earlier", "floor_earlier")}
            fh.write(json.dumps(v5._clean(r)) + "\n")
    passing = [r["config_id"] for r in rows if r["satisfies"]]
    doc = {
        "command": command,
        "written_at_utc": v5.now_utc(),
        "data_provenance": rec1,
        "script_sha256": current_sha256(),
        "tau": v5.TAU, "criteria": {"mass_action_min": v5.BARS["mass_action"],
                                    "saturating_min": v5.BARS["saturating"],
                                    "denominator": v5.DENOM},
        "rows": rows, "n_candidates_satisfying": len(passing), "candidates_satisfying": passing,
        "pairs_file": v5.rel(out_dir / "pairs.jsonl"), "processes": processes,
        "wall_s": time.time() - t0,
    }
    v5.write_json(out_dir / "scores.json", doc)
    for r in rows:
        v = r["v5lex"]["pooled"]
        print(f"{r['config_id']:8s} V5lex {v['mass_action']:2d}/{v['saturating']:2d} "
              f"per-sample {r['v5lex']['per_sample']} satisfies {r['satisfies']} "
              f"criterion margin {r['criterion_margin']}", flush=True)
    print(f"candidates satisfying the criteria: {len(passing)} {passing}; wrote "
          f"{v5.rel(out_dir / 'scores.json')} ({time.time() - t0:.0f} s)", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["score"]:
        return score()
    if argv[:1] == ["score-m201"]:
        return score_m201()
    raise SystemExit("usage: python -m srcontrol.perturb_e_v5lex score|score-m201")


if __name__ == "__main__":
    raise SystemExit(main())
