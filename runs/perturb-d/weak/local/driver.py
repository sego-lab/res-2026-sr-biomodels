"""Driver: local weak-form fits of the 14 saturating equations.

    JULIA_NUM_GC_THREADS=1 .venv/bin/python -u runs/perturb-d/weak/local/driver.py fit m51-n80-h8
    JULIA_NUM_GC_THREADS=1 .venv/bin/python -u runs/perturb-d/weak/local/driver.py fit m101-n40-h8

fit <config>: one Python process (one Julia runtime) for one carried configuration; 3 runs
(s80007, s80008, s80009; random_state j = seed - 80000, r = 0), each the pair of calls
srcontrol.perturb_d_weak_fit fit --group data (7 saturating data/models.json equations) and
--group data-bm (7 saturating BIOMD0000001047/900 equations), --config runs/g4/configs/c13.json,
--out runs/perturb-d/weak/local/<config>/fits[-bm]/c13w-rs<j>-s<seed>. Julia threads from
os.cpu_count() (srcontrol.fit.thread_count; recorded in run_meta.json). Writes
runs/perturb-d/weak/local/<config>/driver_status.json after every call. Stops at the first call
that exits non-zero.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

CONFIG = "runs/g4/configs/c13.json"
OUT = "runs/perturb-d/weak/local"
PILOT = ROOT / "runs/perturb-d/weak/pilot-r1.json"
DATA_EQS = ["BIOMD0000000275:F", "BIOMD0000000275:M_C", "BIOMD0000001023:Immune_cells",
            "BIOMD0000000891:u", "BIOMD0000000891:v", "BIOMD0000000891:w",
            "BIOMD0000000897:E"]
BM_EQS = ["BIOMD0000001047:delta1", "BIOMD0000001047:delta2", "BIOMD0000001047:notch1",
          "BIOMD0000001047:notch2", "BIOMD0000000900:C", "BIOMD0000000900:B",
          "BIOMD0000000900:T"]
CONFIGS = {"m51-n80-h8": (51, 80, 8), "m101-n40-h8": (101, 40, 8)}
SEEDS = [80007, 80008, 80009]


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def carried() -> dict:
    pilot = json.loads(PILOT.read_text())
    out = {}
    for m in pilot["carried_M"]:
        s = pilot["selection"][f"m{m}"]
        out[s["config_id"]] = (m, s["N"], s["chosen_H"])
    return out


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


def run(cfg: str) -> int:
    if os.environ.get("JULIA_NUM_GC_THREADS") != "1":
        print("JULIA_NUM_GC_THREADS must be 1", file=sys.stderr)
        return 2
    if cfg not in CONFIGS or carried().get(cfg) != CONFIGS[cfg]:
        print(f"{cfg} is not a carried configuration", file=sys.stderr)
        return 2
    import srcontrol.perturb_d_weak_fit as wfit

    m, n, h = CONFIGS[cfg]
    status_path = ROOT / OUT / cfg / "driver_status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status = {"config": cfg, "driver": f"{OUT}/driver.py", "started_at": utc(),
              "env": {"JULIA_NUM_GC_THREADS": os.environ.get("JULIA_NUM_GC_THREADS"),
                      "os_cpu_count": os.cpu_count()},
              "calls": []}
    for seed in SEEDS:
        j = seed - 80000
        for group, sub, eqs in (("data", "fits", DATA_EQS), ("data-bm", "fits-bm", BM_EQS)):
            argv = ["--config", CONFIG, "--m", str(m), "--n", str(n), "--h", str(h),
                    "--seed", str(seed), "--group", group, "--random-state", str(j),
                    "--out", f"{OUT}/{cfg}/{sub}/c13w-rs{j}-s{seed}", "--equations"] + eqs
            command = " ".join([".venv/bin/python -m srcontrol.perturb_d_weak_fit fit"] + argv)
            print(f"driver: {utc()} start {cfg} s{seed} {group}: {command}", flush=True)
            r = {"seed": seed, "group": group, "random_state": j, "argv": argv,
                 "command_equivalent": command,
                 "executed_as": "srcontrol.perturb_d_weak_fit.run_fit(argv) in the driver process",
                 "started_at": utc()}
            t0 = time.perf_counter()
            code = call(wfit.run_fit, argv)
            r.update({"ended_at": utc(), "wall_s": time.perf_counter() - t0, "exit_code": code})
            status["calls"].append(r)
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            print(f"driver: {utc()} end {cfg} s{seed} {group}: exit {code} "
                  f"wall {r['wall_s']:.1f} s", flush=True)
            if code != 0:
                status["stopped"] = f"s{seed} {group} exit {code}"
                status["ended_at"] = utc()
                status_path.write_text(json.dumps(status, indent=2) + "\n")
                return 1
    status["ended_at"] = utc()
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    return 0


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "fit":
        return run(sys.argv[2])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
