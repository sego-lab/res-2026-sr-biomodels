"""Driver: local c13 fits of the 14 saturating equations for the early-window configurations.

    JULIA_NUM_GC_THREADS=1 .venv/bin/python -u runs/perturb-d/early/local/driver.py

Run from the repository root with the Bash sandbox disabled (pysr). Runs 9 runs in this order,
all in this one Python process (one Julia runtime; the first fit call pays the compile):
s80007 control, s80007 m51-n80, s80007 m101-n40, s80008 control, ..., s80009 m101-n40.

Each run is a pair of calls: srcontrol.perturb_c_fit.main on the configuration's data/s<seed> sample with the 7
saturating data/models.json equations, then srcontrol.perturb_c_bm_fit.main on data-bm/s<seed> with
the 7 saturating BIOMD0000001047/900 equations; --config runs/g4/configs/c13.json, --random-state j
(seed 8000j, r = 0), --out runs/perturb-d/early/local/<config>/fits[-bm]/c13-rs<j>-s<seed>.
Nothing in srcontrol is modified. srcontrol.fit takes the Julia thread count from os.cpu_count()
on macOS on the first call; later calls find PYTHON_JULIACALL_THREADS preset (run_meta.json
threads records both).

Writes runs/perturb-d/early/local/driver_status.json after every call (UTC start/end, wall s, exit
code, argv, equivalent command). Stops at the first call that exits non-zero.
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
CONTROL = "runs/perturb-c/control/cd-p25-n10-m1601-no_t0_thin"
EARLY = "runs/perturb-d/early"
OUT = "runs/perturb-d/early/local"
STATUS = ROOT / OUT / "driver_status.json"

DATA_EQS = ["BIOMD0000000275:F", "BIOMD0000000275:M_C", "BIOMD0000001023:Immune_cells",
            "BIOMD0000000891:u", "BIOMD0000000891:v", "BIOMD0000000891:w",
            "BIOMD0000000897:E"]
BM_EQS = ["BIOMD0000001047:delta1", "BIOMD0000001047:delta2", "BIOMD0000001047:notch1",
          "BIOMD0000001047:notch2", "BIOMD0000000900:C", "BIOMD0000000900:B",
          "BIOMD0000000900:T"]
CONFIGS = [("control", CONTROL), ("m51-n80", f"{EARLY}/m51-n80"),
           ("m101-n40", f"{EARLY}/m101-n40")]
SEEDS = [80007, 80008, 80009]


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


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


def main() -> int:
    if os.environ.get("JULIA_NUM_GC_THREADS") != "1":
        print("JULIA_NUM_GC_THREADS must be 1", file=sys.stderr)
        return 2

    import srcontrol.perturb_c_bm_fit as bm_fit
    import srcontrol.perturb_c_fit as data_fit

    status = {"driver": f"{OUT}/driver.py", "started_at": utc(),
              "env": {"JULIA_NUM_GC_THREADS": os.environ.get("JULIA_NUM_GC_THREADS"),
                      "os_cpu_count": os.cpu_count()},
              "order": [], "calls": []}
    for seed in SEEDS:
        for name, _ in CONFIGS:
            status["order"].append(f"s{seed} {name}")

    for seed in SEEDS:
        j = seed - 80000
        for name, cdir in CONFIGS:
            groups = (("data", "srcontrol.perturb_c_fit", data_fit.main, f"{cdir}/data/s{seed}",
                       f"{OUT}/{name}/fits/c13-rs{j}-s{seed}", DATA_EQS),
                      ("data-bm", "srcontrol.perturb_c_bm_fit", bm_fit.main,
                       f"{cdir}/data-bm/s{seed}", f"{OUT}/{name}/fits-bm/c13-rs{j}-s{seed}",
                       BM_EQS))
            for group, module, fn, sample, out, eqs in groups:
                argv = ["--config", CONFIG, "--sample", sample, "--random-state", str(j),
                        "--out", out, "--equations"] + eqs
                command = " ".join([f".venv/bin/python -m {module}"] + argv)
                print(f"driver: {utc()} start s{seed} {name} {group}: {command}", flush=True)
                rec = {"seed": seed, "config": name, "group": group, "random_state": j,
                       "argv": argv, "command_equivalent": command,
                       "executed_as": f"{module}.main(argv) in the driver process",
                       "started_at": utc()}
                t0 = time.perf_counter()
                code = call(fn, argv)
                rec.update({"ended_at": utc(), "wall_s": time.perf_counter() - t0,
                            "exit_code": code})
                status["calls"].append(rec)
                STATUS.write_text(json.dumps(status, indent=2) + "\n")
                print(f"driver: {utc()} end s{seed} {name} {group}: exit {code} "
                      f"wall {rec['wall_s']:.1f} s", flush=True)
                if code != 0:
                    status["stopped"] = f"s{seed} {name} {group} exit {code}"
                    status["ended_at"] = utc()
                    STATUS.write_text(json.dumps(status, indent=2) + "\n")
                    return 1
    status["ended_at"] = utc()
    STATUS.write_text(json.dumps(status, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
