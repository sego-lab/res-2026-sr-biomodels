"""Run the c13 PySR fits of one (sample, restart) unit locally, in one Python process.

    .venv/bin/python scripts/fit_unit.py --config runs/g4/configs/c13.json --random-state RS \\
        [--data-sample S --data-out D [--data-equations TOKEN ...]] \\
        [--bm-sample SB --bm-out DB [--bm-equations TOKEN ...]] \\
        [--threads T] [--no-prune] [--status-file PATH]

The working directory is set to the archive root (the parent of scripts/), because srcontrol.fit
writes only under <root>/runs. The two fit groups run in this order and in this process:

  data     srcontrol.perturb_c_fit.main: srcontrol.fit over the data/models.json models present in
           the data sample (8 models, 30 equations in the archived plans).
  data-bm  srcontrol.perturb_c_bm_fit.main: srcontrol.fit over the BIOMD0000001047 and
           BIOMD0000000900 records of runs/perturb-c/models/ present in the data-bm sample
           (7 equations).

Each group receives the argument list --config, --sample, --random-state, --out and, when tokens
are given, --equations <model_id>:<variable> ...; without --*-equations the group fits every
equation of its model set present in the sample. A group whose sample is not given is skipped. The
second group runs even if the first failed. Running both groups in one process compiles Julia once.

--out is the fit run directory (for example runs/perturb-d/early/m101-n40/fits/c13-rs7-s80007).
srcontrol.fit refuses a directory that already holds run_meta.json.

--threads sets PYTHON_JULIACALL_THREADS before PySR is imported. The archived fits ran with 30
Julia threads (run_meta.json threads.julia_nthreads). PySR results are not bit-reproducible at a
fixed random_state, and the 180 s per-equation time budget makes the result depend on the thread
count and processor speed.

After the fits, pysr/<run_id>/checkpoint.pkl and pysr/<run_id>/hall_of_fame.csv.bak are deleted
from each group directory (the archived fits hold only run_meta.json, hof/*.json and
pysr/*/hall_of_fame.csv); --no-prune keeps them.

Exit code 0 only if every group that ran exited 0.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRUNE_NAMES = ("checkpoint.pkl", "hall_of_fame.csv.bak")


def call(fn, argv: list) -> int:
    try:
        code = fn(argv)
    except SystemExit as exc:
        code = exc.code
    except Exception:
        traceback.print_exc()
        return 1
    if code is None:
        return 0
    return code if isinstance(code, int) else 1


def prune(run_dir: Path) -> list:
    removed = []
    for name in PRUNE_NAMES:
        for path in sorted((run_dir / "pysr").glob("*/" + name)):
            path.unlink()
            removed.append(str(path.relative_to(ROOT)))
    return removed


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--random-state", required=True, type=int)
    ap.add_argument("--data-sample")
    ap.add_argument("--data-out")
    ap.add_argument("--data-equations", nargs="*", default=None)
    ap.add_argument("--bm-sample")
    ap.add_argument("--bm-out")
    ap.add_argument("--bm-equations", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--no-prune", action="store_true")
    ap.add_argument("--status-file")
    args = ap.parse_args(argv)
    for group in ("data", "bm"):
        if (getattr(args, group + "_sample") is None) != (getattr(args, group + "_out") is None):
            ap.error("--%s-sample and --%s-out are given together" % (group, group))
    if args.data_sample is None and args.bm_sample is None:
        ap.error("no fit group given")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if args.threads is not None:
        os.environ["PYTHON_JULIACALL_THREADS"] = str(args.threads)
    os.environ.setdefault("JULIA_NUM_GC_THREADS", "1")

    import srcontrol.perturb_c_bm_fit as bm_fit
    import srcontrol.perturb_c_fit as data_fit

    status = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "groups": []}
    groups = (("data", data_fit.main, args.data_sample, args.data_out, args.data_equations),
              ("data-bm", bm_fit.main, args.bm_sample, args.bm_out, args.bm_equations))
    codes = []
    for name, fn, sample, out, tokens in groups:
        if sample is None:
            status["groups"].append({"group": name, "skipped": True})
            continue
        argv_g = ["--config", args.config, "--sample", sample,
                  "--random-state", str(args.random_state), "--out", out]
        if tokens:
            argv_g += ["--equations"] + list(tokens)
        print("fit_unit: %s %s" % (name, " ".join(argv_g)), flush=True)
        t0 = time.perf_counter()
        code = call(fn, argv_g)
        wall = time.perf_counter() - t0
        codes.append(code)
        removed = [] if args.no_prune or not (ROOT / out).is_dir() else prune(ROOT / out)
        status["groups"].append({"group": name, "argv": argv_g, "exit_code": code,
                                 "wall_s": wall, "pruned": len(removed)})
        print("fit_unit: %s exit %d wall %.1f s" % (name, code, wall), flush=True)
    status["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if args.status_file:
        Path(args.status_file).write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return 0 if codes and all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
