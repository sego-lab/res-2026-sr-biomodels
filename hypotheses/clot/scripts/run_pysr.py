"""Run PySR on the clot records: the discovery arm (part 2) and the delay arm (part 1).

    <python> hypotheses/clot/scripts/run_pysr.py discovery [--seeds 20] [--workers 5]
    <python> hypotheses/clot/scripts/run_pysr.py delay [--workers 5]

<python> is the interpreter of the PySR environment described in hypotheses/clot/README.md
(PySR 1.5.10, SymbolicRegression.jl 1.11.3, Julia 1.12.6).

Each run fits one equation, v' = f(y, v, w), to the central-difference estimate of the second
derivative of a TEG record, where v is the central-difference estimate of dy/dt and w is a
thrombin column. y' = v holds by construction of v and is not searched. The search settings are
SEARCH below for every run: operators + - *, no unary operators, maxsize 30, 31 populations,
parsimony 0, 20 iterations, and PySR 1.5.10 defaults otherwise. Runs are serial and deterministic
(PySR deterministic=True, parallelism serial, random_state = seed), so a run repeats exactly.
The whole Pareto front of each run is kept.

  discovery  the measured record of each donor, w = u (the measured CAT curve), seeds 1..--seeds.
  delay      w = u(t - tau), tau = 0, 1, ..., 24 min, seed 1, on three records per donor:
             synthetic    the published model integrated with the donor's published k1, k2, k3
             synthetic_q  the same rounded to the TEG resolution of 1/64 mm
             measured     the measured record

Writes hypotheses/clot/data/pysr_<arm>.json: the settings, the versions, and per run the front
(complexity, loss, score, PySR equation, sympy expression) and the wall-clock time. Runs are first
appended to hypotheses/clot/data/.work-<arm>/worker-<k>.jsonl, so an interrupted arm resumes where
it stopped; the work directory is removed once the arm is complete and merged.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np

import clot_common as C

SEARCH = {
    "binary_operators": ["+", "-", "*"],
    "unary_operators": [],
    "maxsize": 30,
    "populations": 31,
    "parsimony": 0.0,
    "niterations": 20,
    "deterministic": True,
    "parallelism": "serial",
}
DELAYS = list(range(25))                         # tau, minutes
RECORDS = ("synthetic", "synthetic_q", "measured")
TEG_RESOLUTION = 1.0 / 64.0                      # mm; every measured amplitude is a multiple of it


def record(d: dict, donor: int, kind: str) -> np.ndarray:
    i = donor - 1
    if kind == "measured":
        return d["y"][i]
    y = C.simulate_published(d["k1"][i], d["k2"][i], d["k3"][i], d["t"], d["t"], d["u"][i])
    return np.round(y / TEG_RESOLUTION) * TEG_RESOLUTION if kind == "synthetic_q" else y


def tasks_for(arm: str, seeds: int) -> list[dict]:
    if arm == "discovery":
        return [{"id": f"discovery-d{n:02d}-s{s:02d}", "arm": arm, "record": "measured", "donor": n,
                 "seed": s, "tau": 0} for n in range(1, C.N_DONORS + 1) for s in range(1, seeds + 1)]
    return [{"id": f"delay-{k}-d{n:02d}-t{tau:02d}", "arm": arm, "record": k, "donor": n, "seed": 1,
             "tau": tau} for k in RECORDS for n in range(1, C.N_DONORS + 1) for tau in DELAYS]


def versions() -> dict:
    import platform

    import pysr
    from pysr.julia_import import SymbolicRegression, jl
    return {"python": platform.python_version(), "numpy": np.__version__, "pysr": pysr.__version__,
            "julia": str(jl.seval("string(VERSION)")),
            "SymbolicRegression_jl": str(jl.seval("pkgversion")(SymbolicRegression))}


def worker(tasks: list[dict], out: Path) -> None:
    from pysr import PySRRegressor

    d = C.load_data()
    t = d["t"]
    with out.open("a") as fh:
        for task in tasks:
            i = task["donor"] - 1
            y = record(d, task["donor"], task["record"])
            v, acc = C.rate_and_acceleration(t, y)
            w = C.Input(t, d["u"][i], delay=task["tau"]).sample(t)
            model = PySRRegressor(**SEARCH, random_state=task["seed"], progress=False, verbosity=0,
                                  temp_equation_file=True, delete_tempfiles=True)
            start = time.time()
            model.fit(np.column_stack([y, v, w]), acc, variable_names=list(C.VARS))
            front = [{"complexity": int(r.complexity), "loss": float(r.loss), "score": float(r.score),
                      "equation": str(r.equation), "sympy": str(r.sympy_format)}
                     for r in model.equations_.itertuples()]
            fh.write(json.dumps({**task, "seconds": round(time.time() - start, 2), "front": front}) + "\n")
            fh.flush()
            print(task["id"], len(front), "front members", f"{time.time() - start:.1f} s", flush=True)


def settings_record() -> dict:
    """SEARCH plus the PySR defaults it leaves in force, as PySRRegressor reports them."""
    from pysr import PySRRegressor
    params = PySRRegressor(**SEARCH).get_params()
    keep = (int, float, str, bool, type(None), list, tuple)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(params.items())
            if isinstance(v, keep) and k not in ("random_state",)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arm", choices=["discovery", "delay"])
    ap.add_argument("--seeds", type=int, default=20, help="discovery seeds per donor (default 20)")
    ap.add_argument("--workers", type=int, default=5, help="worker processes, one Julia each (default 5)")
    ap.add_argument("--only", nargs="+", help="run only these task ids (testing); nothing is merged")
    a = ap.parse_args()

    work = C.DATA / f".work-{a.arm}"
    work.mkdir(parents=True, exist_ok=True)
    tasks = tasks_for(a.arm, a.seeds)
    if a.only:
        tasks = [x for x in tasks if x["id"] in a.only]
    done = {json.loads(line)["id"] for f in work.glob("worker-*.jsonl") for line in f.open() if line.strip()}
    todo = [x for x in tasks if x["id"] not in done]
    print(f"{a.arm}: {len(tasks)} runs, {len(done)} already in {work.relative_to(C.ROOT)}, {len(todo)} to run")

    ctx = mp.get_context("spawn")
    n = min(a.workers, len(todo))
    base = len(list(work.glob("worker-*.jsonl")))
    procs = []
    for k in range(n):
        p = ctx.Process(target=worker, args=(todo[k::n], work / f"worker-{base + k:02d}.jsonl"))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    if any(p.exitcode != 0 for p in procs):
        print("a worker failed; rerun to resume")
        return 1
    if a.only:
        return 0

    runs = {}
    for f in work.glob("worker-*.jsonl"):
        for line in f.open():
            if line.strip():
                r = json.loads(line)
                runs[r["id"]] = r
    missing = [x["id"] for x in tasks if x["id"] not in runs]
    if missing:
        print(f"{len(missing)} runs missing, e.g. {missing[:3]}; rerun to resume")
        return 1
    with ctx.Pool(1) as pool:  # PySR and Julia are imported in a child, as in the workers
        meta = pool.apply(_meta)
    C.write_json(C.DATA / f"pysr_{a.arm}.json", {
        "arm": a.arm,
        "command": f"run_pysr.py {a.arm}" + (f" --seeds {a.seeds}" if a.arm == "discovery" else ""),
        "search": SEARCH, "pysr_parameters": meta["settings"], "versions": meta["versions"],
        "target": "central-difference second derivative of the record; features y, v (central difference), w",
        "delays": DELAYS if a.arm == "delay" else [0],
        "runs": [runs[x["id"]] for x in tasks],
    })
    shutil.rmtree(work)
    return 0


def _meta() -> dict:
    return {"settings": settings_record(), "versions": versions()}


if __name__ == "__main__":
    raise SystemExit(main())
