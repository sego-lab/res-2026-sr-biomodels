"""Run the fit units of a fit plan (scripts/fit-plans/*.jsonl) with scripts/fit_unit.py.

    .venv/bin/python scripts/run_fit_plan.py --plan scripts/fit-plans/early.jsonl \\
        [--index N ...] [--threads T] [--skip-existing] [--dry-run]

Each plan line is one unit: one (configuration or level, sample, restart). Fields used here:
config (search configuration path), config_sha256, level_json, level_json_sha256, random_state,
sample_seed, sample_data / sample_bm (sample directories), equations_data / equations_bm
(<model_id>:<variable> tokens; null means every equation of the group's model set present in the
sample), out_data / out_bm (fit run directories). A group whose sample is null is not fitted.
A record without config that carries command and out (scripts/fit-plans/local-fits.jsonl: the
local pilot fits, originally run by the drivers under runs/perturb-d/*/local/) is run as that
command, with .venv/bin/python replaced by the running interpreter.

Before a unit is fitted, the sha256 of the configuration file and of level.json must equal the
plan's values (where the plan gives them), and each sample's meta.json seed must equal
sample_seed; a unit that fails a check is not fitted. Each unit runs in its own process
(fit_unit.py), so each unit pays one Julia compile.

--skip-existing skips a unit whose output directories all hold run_meta.json. Without it,
srcontrol.fit refuses an output directory that already holds run_meta.json; the archive ships the
fitted outputs, so re-running a plan in place requires moving those directories first.
--dry-run runs the checks and prints the command of each selected unit; it fits nothing.

Exit code 0 only if every selected unit that ran exited 0 and no unit failed a check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIT_UNIT = ROOT / "scripts" / "fit_unit.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_plan(path: Path) -> list:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def checks(rec: dict) -> list:
    problems = []
    if rec.get("config_sha256") and sha256(ROOT / rec["config"]) != rec["config_sha256"]:
        problems.append("config sha256 differs: %s" % rec["config"])
    if rec.get("level_json_sha256") and sha256(ROOT / rec["level_json"]) != rec["level_json_sha256"]:
        problems.append("level.json sha256 differs: %s" % rec["level_json"])
    for key in ("sample_data", "sample_bm"):
        if rec.get(key):
            meta = json.loads((ROOT / rec[key] / "meta.json").read_text())
            if meta.get("seed") != rec["sample_seed"]:
                problems.append("%s meta.json seed %r != %r" % (key, meta.get("seed"),
                                                                rec["sample_seed"]))
    return problems


def command(rec: dict, threads) -> list:
    if "config" not in rec:
        cmd = shlex.split(rec["command"])
        if cmd[0].endswith("python"):
            cmd = [sys.executable, "-u"] + cmd[1:]
        return cmd
    cmd = [sys.executable, "-u", str(FIT_UNIT), "--config", rec["config"],
           "--random-state", str(rec["random_state"])]
    for group, flag in (("data", "data"), ("bm", "bm")):
        if rec.get("sample_" + group):
            cmd += ["--%s-sample" % flag, rec["sample_" + group], "--%s-out" % flag, rec["out_" + group]]
            if rec.get("equations_" + group):
                cmd += ["--%s-equations" % flag] + list(rec["equations_" + group])
    if threads is not None:
        cmd += ["--threads", str(threads)]
    return cmd


def outputs_exist(rec: dict) -> bool:
    outs = ([rec["out"]] if "config" not in rec else
            [rec["out_" + g] for g in ("data", "bm") if rec.get("sample_" + g)])
    return all((ROOT / o / "run_meta.json").exists() for o in outs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--index", type=int, nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    plan = load_plan((ROOT / args.plan) if not Path(args.plan).is_absolute() else Path(args.plan))
    selected = plan if args.index is None else [plan[i] for i in args.index]
    failed = 0
    for rec in selected:
        tag = "unit %d %s rs%d s%d" % (rec["index"], rec.get("config_id") or rec.get("level")
                                       or rec.get("set"),
                                       rec["random_state"], rec["sample_seed"])
        if args.skip_existing and outputs_exist(rec):
            print("%s: outputs exist, skipped" % tag, flush=True)
            continue
        cmd = command(rec, args.threads)
        problems = checks(rec)
        if args.dry_run:
            print(" ".join(cmd) if not problems else "%s: check failed: %s" % (tag, "; ".join(problems)),
                  flush=True)
            failed += bool(problems)
            continue
        if problems:
            print("%s: not fitted: %s" % (tag, "; ".join(problems)), flush=True)
            failed += 1
            continue
        print("%s: %s" % (tag, " ".join(cmd)), flush=True)
        code = subprocess.run(cmd, cwd=str(ROOT)).returncode
        print("%s: exit %d" % (tag, code), flush=True)
        failed += code != 0
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
